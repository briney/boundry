"""Structure loading, normalization, cropping, HetatmPolicy, covalent links, and WT validation."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from numbers import Real
from pathlib import Path

import biotite
import biotite.structure as struc
import numpy as np
import torch
from biotite.structure.io import pdbx
from biotite.structure.io.pdb import PDBFile

from boundry.core.errors import (
    InterfaceChainBreakError,
    InterfaceHetatmError,
    ValidationError,
    WildTypeMismatchError,
)
from boundry.core.numbering import NumberingMap, residue_starts
from boundry.core.types import (
    AA_1TO3,
    ComplexSpec,
    CovalentLink,
    HetatmPolicy,
    Mutation,
    MutationSet,
    ResidueId,
)

logger = logging.getLogger(__name__)

_WATER_NAMES = frozenset({"HOH", "WAT", "DOD", "SOL", "H2O", "TIP3", "TIP4", "TIP5"})
_DISULFIDE_CUTOFF_ANGSTROM = 2.3
_GLYCOSIDIC_CUTOFF_ANGSTROM = 1.8
_PEPTIDE_CN_BREAK_ANGSTROM = 1.8
_PEPTIDE_CACA_BREAK_ANGSTROM = 4.5
_GLYCOSIDIC_DONORS: dict[str, tuple[str, ...]] = {
    "ASN": ("ND2",),
    "SER": ("OG",),
    "THR": ("OG1", "OG"),
}
_SUGAR_LINK_OXYGENS = ("O2", "O3", "O4", "O6")
_AA_3TO1: dict[str, str] = {three: one for one, three in AA_1TO3.items()}
_PROTEIN_MAINCHAIN_ATOMS: tuple[str, ...] = ("N", "CA", "C")
_NA_MAINCHAIN_ATOMS: tuple[str, ...] = ("O5'", "C5'", "C4'", "C3'", "O3'")
_D_AA_NAME3S: tuple[str, ...] = (
    "DAL",
    "DAR",
    "DSG",
    "DAS",
    "DCY",
    "DGN",
    "DGL",
    "DHI",
    "DIL",
    "DLE",
    "DLY",
    "MED",
    "DPN",
    "DPR",
    "DSN",
    "DTH",
    "DTR",
    "DTY",
    "DVA",
)
_REQUIRED_MAINCHAIN_BY_RESNAME: dict[str, tuple[str, ...]] = {
    **{
        name3: _PROTEIN_MAINCHAIN_ATOMS
        for name3 in (*AA_1TO3.values(), "AIB", *_D_AA_NAME3S)
    },
    **{
        name3: _NA_MAINCHAIN_ATOMS
        for name3 in ("DA", "DC", "DG", "DT", "A", "C", "G", "U")
    },
}


@dataclass(frozen=True)
class PreparedComplex:
    """Validated, normalized antibody-antigen structure ready for shell and PoseStack prep."""

    atom_array: struc.AtomArray
    numbering_map: NumberingMap
    block_types: tuple[str, ...]
    is_polymer: np.ndarray
    paratope_block_indices: frozenset[int]
    antigen_block_indices: frozenset[int]
    covalent_links: tuple[CovalentLink, ...]
    chain_break_after_indices: frozenset[int]
    warnings: tuple[str, ...]
    artificial_cut_block_indices: frozenset[int] = frozenset()


def _emit_warning(warnings_list: list[str], message: str) -> None:
    warnings_list.append(message)
    logger.warning(message)


def _residue_spans(atom_array: struc.AtomArray) -> np.ndarray:
    return residue_starts(atom_array, add_exclusive_stop=True)


def _validate_finite_real(
    value: float,
    name: str,
    *,
    strictly_positive: bool,
    hint: str,
) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
        raise ValidationError(
            f"{name} must be a finite real number, got {value!r}.",
            hint=hint,
        )
    fval = float(value)
    if strictly_positive and fval <= 0.0:
        raise ValidationError(
            f"{name} must be positive, got {value}.",
            hint=hint,
        )
    if not strictly_positive and fval < 0.0:
        raise ValidationError(
            f"{name} must be non-negative, got {value}.",
            hint=hint,
        )
    return fval


def _heavy_atom_mask(atom_array: struc.AtomArray) -> np.ndarray:
    return ~np.isin(atom_array.element, ("H", "D"))


def _block_heavy_coords(atom_array: struc.AtomArray, start: int, stop: int) -> np.ndarray:
    block = atom_array[start:stop]
    heavy = block[_heavy_atom_mask(block)]
    coords = heavy.coord if heavy.array_length() > 0 else block.coord
    return np.asarray(coords, dtype=np.float64)


def _min_pairwise_distance(coords_a: np.ndarray, coords_b: np.ndarray) -> float:
    if coords_a.shape[0] == 0 or coords_b.shape[0] == 0:
        return float("inf")
    t_a = torch.as_tensor(coords_a, dtype=torch.float64)
    t_b = torch.as_tensor(coords_b, dtype=torch.float64)
    min_val = float("inf")
    chunk_size = 512
    for offset in range(0, t_a.shape[0], chunk_size):
        dists = torch.cdist(t_a[offset : offset + chunk_size], t_b)
        min_val = min(min_val, float(dists.min().item()))
    return min_val


def _atom_coord(
    atom_array: struc.AtomArray,
    start: int,
    stop: int,
    atom_name: str,
) -> np.ndarray | None:
    names = atom_array.atom_name[start:stop]
    matches = np.flatnonzero(names == atom_name)
    if matches.size == 0:
        return None
    return np.asarray(atom_array.coord[start + int(matches[0])], dtype=np.float64)


def _clean_string_annotations(atom_array: struc.AtomArray) -> struc.AtomArray:
    cleaned = atom_array.copy()
    cleaned.chain_id = np.char.strip(cleaned.chain_id.astype(str))
    cleaned.res_name = np.char.upper(np.char.strip(cleaned.res_name.astype(str)))
    cleaned.atom_name = np.char.strip(cleaned.atom_name.astype(str))
    cleaned.ins_code = np.char.strip(cleaned.ins_code.astype(str))
    cleaned.element = np.char.upper(np.char.strip(cleaned.element.astype(str)))
    return cleaned


def _load_structure(path: Path) -> struc.AtomArray:
    if not path.exists() or not path.is_file():
        raise ValidationError(
            f"Structure file not found: {path}",
            hint="Provide an existing .pdb, .cif, or .mmcif structure file.",
        )

    suffix = path.suffix.lower()
    if suffix not in {".pdb", ".cif", ".mmcif", ".pdbx", ".bcif"}:
        raise ValidationError(
            f"Unsupported structure format '{suffix}' for '{path}'.",
            hint="Supported formats are .pdb, .cif, .mmcif, .pdbx, and .bcif.",
        )

    try:
        if suffix == ".pdb":
            pdb_file = PDBFile.read(path)
            loaded = pdb_file.get_structure(model=1, altloc="occupancy")
        elif suffix in {".cif", ".mmcif", ".pdbx"}:
            cif_file = pdbx.CIFFile.read(path)
            loaded = pdbx.get_structure(
                cif_file,
                model=1,
                altloc="occupancy",
                use_author_fields=True,
            )
        else:
            bcif_file = pdbx.BinaryCIFFile.read(path)
            loaded = pdbx.get_structure(
                bcif_file,
                model=1,
                altloc="occupancy",
                use_author_fields=True,
            )
    except (
        biotite.InvalidFileError,
        biotite.DeserializationError,
        KeyError,
        ValueError,
        IndexError,
        UnicodeDecodeError,
    ) as exc:
        raise ValidationError(
            f"Failed to parse structure '{path}' ({suffix}): {exc}",
            hint=(
                "Verify that the file is a valid, non-empty PDB/mmCIF structure with "
                "properly formatted ATOM/HETATM records and coordinates."
            ),
        ) from exc

    atom_array = loaded[0] if isinstance(loaded, struc.AtomArrayStack) else loaded
    if atom_array.array_length() == 0:
        raise ValidationError(
            f"Structure '{path}' contains zero atoms.",
            hint="Verify that model 1 of the structure file contains ATOM/HETATM coordinates.",
        )
    return _clean_string_annotations(atom_array)


def _validate_partner_chains(
    spec: ComplexSpec,
    atom_array: struc.AtomArray,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if not spec.paratope_chains or any(not ch.strip() for ch in spec.paratope_chains):
        raise ValidationError(
            "paratope_chains must contain at least one non-empty chain ID.",
            hint="Specify paratope chains such as ('H', 'L').",
        )
    if not spec.antigen_chains or any(not ch.strip() for ch in spec.antigen_chains):
        raise ValidationError(
            "antigen_chains must contain at least one non-empty chain ID.",
            hint="Specify antigen chains such as ('A',).",
        )

    paratope = tuple(dict.fromkeys(ch.strip() for ch in spec.paratope_chains))
    antigen = tuple(dict.fromkeys(ch.strip() for ch in spec.antigen_chains))
    overlap = set(paratope) & set(antigen)
    if overlap:
        raise ValidationError(
            f"Paratope and antigen chains overlap: {sorted(overlap)}.",
            hint="Assign each chain exclusively to paratope_chains or antigen_chains.",
        )

    present = {str(ch) for ch in np.unique(atom_array.chain_id)}
    missing = [ch for ch in (*paratope, *antigen) if ch not in present]
    if missing:
        raise ValidationError(
            f"Requested chain(s) {missing} not found in '{spec.structure_path}'.",
            hint=f"Available non-water chains in structure: {sorted(present)}.",
        )
    return paratope, antigen


def _strip_waters_and_map_mse(
    atom_array: struc.AtomArray,
    warnings: list[str],
) -> struc.AtomArray:
    water_mask = np.isin(atom_array.res_name, tuple(_WATER_NAMES))
    if water_mask.any():
        water_atoms = atom_array[water_mask]
        n_water_blocks = len(residue_starts(water_atoms))
        n_water_atoms = int(np.count_nonzero(water_mask))
        _emit_warning(
            warnings,
            f"Stripped {n_water_blocks} crystallographic water block(s) ({n_water_atoms} atoms).",
        )
        atom_array = atom_array[~water_mask]

    if atom_array.array_length() == 0:
        raise ValidationError(
            "Structure contains no non-water atoms after stripping solvent.",
            hint="Provide a structure containing protein/complex coordinates.",
        )

    mse_mask = atom_array.res_name == "MSE"
    if mse_mask.any():
        atom_array = atom_array.copy()
        atom_array.res_name[mse_mask] = "MET"
        atom_array.hetero[mse_mask] = False
        se_mask = mse_mask & (atom_array.atom_name == "SE")
        atom_array.atom_name[se_mask] = "SD"
        atom_array.element[se_mask] = "S"

    return atom_array


def _strip_incomplete_polymer_blocks(
    atom_array: struc.AtomArray,
    warnings: list[str],
) -> struc.AtomArray:
    starts = _residue_spans(atom_array)
    n_blocks = len(starts) - 1
    keep_mask = np.ones(atom_array.array_length(), dtype=bool)
    dropped_labels: list[str] = []

    for b_idx in range(n_blocks):
        s, e = int(starts[b_idx]), int(starts[b_idx + 1])
        if bool(np.any(atom_array.hetero[s:e])):
            continue
        res_name = str(atom_array.res_name[s]).strip().upper()
        required = _REQUIRED_MAINCHAIN_BY_RESNAME.get(res_name)
        if required is None:
            continue
        finite_mask = np.isfinite(atom_array.coord[s:e]).all(axis=1)
        present = set(atom_array.atom_name[s:e][finite_mask].tolist())
        missing = [atom_name for atom_name in required if atom_name not in present]
        if missing:
            keep_mask[s:e] = False
            chain = str(atom_array.chain_id[s]).strip()
            resseq = int(atom_array.res_id[s])
            icode = str(atom_array.ins_code[s]).strip()
            dropped_labels.append(f"{chain}:{resseq}{icode} ({res_name}, missing {missing})")

    if not dropped_labels:
        return atom_array

    _emit_warning(
        warnings,
        f"Stripped {len(dropped_labels)} polymer block(s) missing required mainchain atoms: "
        f"{', '.join(dropped_labels)}.",
    )
    filtered = atom_array[keep_mask]
    if filtered.array_length() == 0:
        raise ValidationError(
            "Structure contains no complete residues after stripping polymer blocks missing mainchain atoms.",
            hint=(
                "Provide resolved mainchain coordinates (N, CA, C for proteins; "
                "O5', C5', C4', C3', O3' for nucleic acids), not a CA-only or P-only trace."
            ),
        )
    return filtered


def _is_peptide_connected(
    atom_array: struc.AtomArray,
    s_a: int,
    e_a: int,
    s_b: int,
    e_b: int,
) -> bool:
    """Return True when two adjacent polymer blocks share a chain with intact peptide geometry."""
    if np.any(atom_array.hetero[s_a:e_a]) or np.any(atom_array.hetero[s_b:e_b]):
        return False
    if str(atom_array.chain_id[s_a]) != str(atom_array.chain_id[s_b]):
        return False
    c_a = _atom_coord(atom_array, s_a, e_a, "C")
    n_b = _atom_coord(atom_array, s_b, e_b, "N")
    if (
        c_a is not None
        and n_b is not None
        and float(np.linalg.norm(c_a - n_b)) > _PEPTIDE_CN_BREAK_ANGSTROM
    ):
        return False
    ca_a = _atom_coord(atom_array, s_a, e_a, "CA")
    ca_b = _atom_coord(atom_array, s_b, e_b, "CA")
    return not (
        ca_a is not None
        and ca_b is not None
        and float(np.linalg.norm(ca_a - ca_b)) > _PEPTIDE_CACA_BREAK_ANGSTROM
    )


def _apply_cropping(
    atom_array: struc.AtomArray,
    spec: ComplexSpec,
    paratope_set: set[str],
    antigen_set: set[str],
) -> tuple[struc.AtomArray, frozenset[ResidueId]]:
    crop_radius = (
        _validate_finite_real(
            spec.crop_radius_angstrom,
            "crop_radius_angstrom",
            strictly_positive=True,
            hint="Provide a positive crop radius in Angstroms (e.g., 10.0 or 25.0).",
        )
        if spec.crop_radius_angstrom is not None
        else None
    )

    if spec.crop_mode == "none":
        return atom_array, frozenset()

    partner_mask = np.isin(atom_array.chain_id, tuple(paratope_set | antigen_set))
    if spec.crop_mode == "chains":
        return atom_array[partner_mask], frozenset()

    if spec.crop_mode == "domains":
        if crop_radius is None:
            raise ValidationError(
                "crop_radius_angstrom is required when crop_mode='domains'.",
                hint="Set crop_radius_angstrom > 0 (e.g., 10.0 or 25.0).",
            )
        radius = crop_radius
        cropped = atom_array[partner_mask]
        paratope_atoms = cropped[np.isin(cropped.chain_id, tuple(paratope_set))]
        paratope_heavy = paratope_atoms[_heavy_atom_mask(paratope_atoms)]
        paratope_coords = np.asarray(
            paratope_heavy.coord if paratope_heavy.array_length() > 0 else paratope_atoms.coord,
            dtype=np.float64,
        )

        starts = _residue_spans(cropped)
        n_blocks = len(starts) - 1
        chain_ids = [str(cropped.chain_id[int(starts[idx])]) for idx in range(n_blocks)]
        is_poly = np.array(
            [
                not bool(np.any(cropped.hetero[int(starts[idx]) : int(starts[idx + 1])]))
                for idx in range(n_blocks)
            ],
            dtype=bool,
        )
        dists = np.empty((n_blocks,), dtype=np.float64)
        keep_block = np.zeros((n_blocks,), dtype=bool)
        for idx in range(n_blocks):
            s, e = int(starts[idx]), int(starts[idx + 1])
            if chain_ids[idx] in paratope_set:
                dists[idx] = 0.0
                keep_block[idx] = True
                continue
            res_coords = _block_heavy_coords(cropped, s, e)
            d = _min_pairwise_distance(res_coords, paratope_coords)
            dists[idx] = d
            if d <= radius:
                keep_block[idx] = True

        # Stitch <=2-residue internal gaps and pad 1-residue islands on intact antigen polymer
        # runs so OpenMM never sees single-residue fragments across artificial domain cuts.
        antigen_runs: list[tuple[int, int]] = []
        b = 0
        while b < n_blocks:
            if not (is_poly[b] and chain_ids[b] in antigen_set):
                b += 1
                continue
            end = b
            while (
                end + 1 < n_blocks
                and is_poly[end + 1]
                and chain_ids[end + 1] in antigen_set
                and _is_peptide_connected(
                    cropped,
                    int(starts[end]),
                    int(starts[end + 1]),
                    int(starts[end + 1]),
                    int(starts[end + 2]),
                )
            ):
                end += 1
            antigen_runs.append((b, end))
            b = end + 1

        def _stitch_short_gaps(r_start: int, r_end: int) -> None:
            idx = r_start
            while idx <= r_end:
                if keep_block[idx]:
                    idx += 1
                    continue
                g_start = idx
                while idx <= r_end and not keep_block[idx]:
                    idx += 1
                g_end = idx - 1
                if (
                    g_start > r_start
                    and g_end < r_end
                    and keep_block[g_start - 1]
                    and keep_block[g_end + 1]
                    and (g_end - g_start + 1) <= 2
                ):
                    keep_block[g_start : g_end + 1] = True

        cut_rids: set[ResidueId] = set()
        for r_start, r_end in antigen_runs:
            # 1) Stitch short internal dropped gaps (<= 2 residues) flanked by kept residues.
            _stitch_short_gaps(r_start, r_end)

            # 2) Pad remaining isolated 1-residue polymer islands inside multi-residue runs.
            if r_end > r_start:
                for pos in range(r_start, r_end + 1):
                    if not keep_block[pos]:
                        continue
                    left_kept = pos > r_start and bool(keep_block[pos - 1])
                    right_kept = pos < r_end and bool(keep_block[pos + 1])
                    if not left_kept and not right_kept:
                        if pos == r_end:
                            nbr = pos - 1
                        elif pos == r_start:
                            nbr = pos + 1
                        else:
                            nbr = pos - 1 if dists[pos - 1] <= dists[pos + 1] else pos + 1
                        keep_block[nbr] = True

            # 3) Re-stitch any <= 2-residue gap newly narrowed by island padding (fixed point).
            _stitch_short_gaps(r_start, r_end)

            # 4) Record surviving polymer residues directly adjacent to a dropped in-run neighbor.
            for pos in range(r_start, r_end + 1):
                if not keep_block[pos]:
                    continue
                left_cut = pos > r_start and not bool(keep_block[pos - 1])
                right_cut = pos < r_end and not bool(keep_block[pos + 1])
                if left_cut or right_cut:
                    s_pos = int(starts[pos])
                    cut_rids.add(
                        ResidueId(
                            chain=chain_ids[pos],
                            resseq=int(cropped.res_id[s_pos]),
                            icode=str(cropped.ins_code[s_pos]),
                        )
                    )

        keep_atoms = np.zeros(cropped.array_length(), dtype=bool)
        for idx in range(n_blocks):
            if keep_block[idx]:
                keep_atoms[int(starts[idx]) : int(starts[idx + 1])] = True

        result = cropped[keep_atoms]
        if not np.any(np.isin(result.chain_id, tuple(antigen_set))):
            raise ValidationError(
                f"Domain cropping with crop_radius_angstrom={radius} removed all antigen atoms.",
                hint="Increase crop_radius_angstrom or use crop_mode='chains'.",
            )
        return result, frozenset(cut_rids)

    raise ValidationError(
        f"Unsupported crop_mode '{spec.crop_mode}'.",
        hint="Choose one of 'none', 'chains', or 'domains'.",
    )


def _enforce_hetatm_policy(
    atom_array: struc.AtomArray,
    paratope_set: set[str],
    antigen_set: set[str],
    hetatm_policy: HetatmPolicy,
    interface_hetatm_cutoff: float,
    warnings: list[str],
) -> struc.AtomArray:
    cutoff = _validate_finite_real(
        interface_hetatm_cutoff,
        "interface_hetatm_cutoff",
        strictly_positive=False,
        hint="Use a cutoff >= 0.0 A (default 5.0 A).",
    )
    if hetatm_policy == HetatmPolicy.PRESERVE:
        return atom_array

    starts = _residue_spans(atom_array)
    n_blocks = len(starts) - 1
    het_blocks: list[tuple[int, int, int, str, str, float, bool]] = []
    heavy_mask_all = _heavy_atom_mask(atom_array)
    all_indices = np.arange(atom_array.array_length())

    for b in range(n_blocks):
        s, e = int(starts[b]), int(starts[b + 1])
        if not np.any(atom_array.hetero[s:e]):
            continue

        chain = str(atom_array.chain_id[s])
        res_name = str(atom_array.res_name[s])
        icode = str(atom_array.ins_code[s])
        label = f"{chain}:{int(atom_array.res_id[s])}{icode}"

        if chain in paratope_set:
            opp_mask = np.isin(atom_array.chain_id, tuple(antigen_set))
        elif chain in antigen_set:
            opp_mask = np.isin(atom_array.chain_id, tuple(paratope_set))
        else:
            opp_mask = np.isin(atom_array.chain_id, tuple(paratope_set | antigen_set))

        opp_mask = opp_mask & ~((all_indices >= s) & (all_indices < e))
        opp_heavy = opp_mask & heavy_mask_all
        opp_coords = np.asarray(
            atom_array.coord[opp_heavy] if np.any(opp_heavy) else atom_array.coord[opp_mask],
            dtype=np.float64,
        )
        block_coords = _block_heavy_coords(atom_array, s, e)
        min_dist = _min_pairwise_distance(block_coords, opp_coords)
        is_interface = min_dist <= cutoff
        het_blocks.append((b, s, e, label, res_name, min_dist, is_interface))

    if not het_blocks:
        return atom_array

    iface = [item for item in het_blocks if item[6]]
    distal = [item for item in het_blocks if not item[6]]

    if hetatm_policy == HetatmPolicy.STRICT and iface:
        details = ", ".join(f"{lbl} ({resn}, {dist:.2f} A)" for _, _, _, lbl, resn, dist, _ in iface)
        raise InterfaceHetatmError(
            f"Interface non-water HETATM block(s) within {cutoff:.1f} A "
            f"of opposing partner: {details}.",
            hint=(
                "Re-run with '--hetatm-policy warn_and_strip' to strip interface HETATMs, "
                "or '--hetatm-policy preserve' to retain non-polymer blocks."
            ),
        )

    keep_atoms = np.ones(atom_array.array_length(), dtype=bool)
    to_strip = het_blocks if hetatm_policy == HetatmPolicy.WARN_AND_STRIP else distal
    for _, s, e, _, _, _, _ in to_strip:
        keep_atoms[s:e] = False

    if hetatm_policy == HetatmPolicy.WARN_AND_STRIP and iface:
        details = ", ".join(f"{lbl} ({resn}, {dist:.2f} A)" for _, _, _, lbl, resn, dist, _ in iface)
        _emit_warning(
            warnings,
            f"Stripped {len(iface)} interface non-water HETATM block(s): {details}.",
        )

    if distal:
        details = ", ".join(f"{lbl} ({resn}, {dist:.2f} A)" for _, _, _, lbl, resn, dist, _ in distal)
        _emit_warning(
            warnings,
            f"Stripped {len(distal)} distal non-water HETATM block(s): {details}.",
        )

    filtered = atom_array[keep_atoms]
    if not np.any(np.isin(filtered.chain_id, tuple(paratope_set))) or not np.any(
        np.isin(filtered.chain_id, tuple(antigen_set))
    ):
        raise ValidationError(
            "No atoms remain for one or both partners after HETATM stripping.",
            hint="Use '--hetatm-policy preserve' or check paratope/antigen chain assignments.",
        )
    return filtered


def _detect_covalent_links(
    atom_array: struc.AtomArray,
    starts: np.ndarray,
    block_types: tuple[str, ...],
    is_polymer: np.ndarray,
) -> tuple[CovalentLink, ...]:
    n_blocks = len(block_types)
    links: list[CovalentLink] = []

    sg_entries: list[tuple[int, np.ndarray]] = []
    sugar_c1_entries: list[tuple[int, np.ndarray]] = []
    for b in range(n_blocks):
        s, e = int(starts[b]), int(starts[b + 1])
        if is_polymer[b]:
            sg = _atom_coord(atom_array, s, e, "SG")
            if sg is not None:
                sg_entries.append((b, sg))
        else:
            c1 = _atom_coord(atom_array, s, e, "C1")
            if c1 is not None:
                sugar_c1_entries.append((b, c1))

    for i in range(len(sg_entries)):
        b_i, coord_i = sg_entries[i]
        for j in range(i + 1, len(sg_entries)):
            b_j, coord_j = sg_entries[j]
            if float(np.linalg.norm(coord_i - coord_j)) <= _DISULFIDE_CUTOFF_ANGSTROM:
                links.append(
                    CovalentLink(
                        block_a=b_i,
                        atom_a="SG",
                        block_b=b_j,
                        atom_b="SG",
                        link_type="disulfide",
                    )
                )

    if sugar_c1_entries:
        for b_donor in range(n_blocks):
            donor_names = (
                _GLYCOSIDIC_DONORS.get(block_types[b_donor], ())
                if is_polymer[b_donor]
                else _SUGAR_LINK_OXYGENS
            )
            if not donor_names:
                continue
            s, e = int(starts[b_donor]), int(starts[b_donor + 1])
            for donor_atom in donor_names:
                donor_coord = _atom_coord(atom_array, s, e, donor_atom)
                if donor_coord is None:
                    continue
                for b_sugar, c1_coord in sugar_c1_entries:
                    if b_donor == b_sugar:
                        continue
                    if float(np.linalg.norm(donor_coord - c1_coord)) <= _GLYCOSIDIC_CUTOFF_ANGSTROM:
                        links.append(
                            CovalentLink(
                                block_a=b_donor,
                                atom_a=donor_atom,
                                block_b=b_sugar,
                                atom_b="C1",
                                link_type="glycosidic",
                            )
                        )

    return tuple(links)


def _detect_chain_breaks(
    atom_array: struc.AtomArray,
    starts: np.ndarray,
    numbering_map: NumberingMap,
    is_polymer: np.ndarray,
    warnings: list[str],
) -> frozenset[int]:
    breaks: list[int] = []
    labels: list[str] = []

    for i in range(len(numbering_map) - 1):
        if not (is_polymer[i] and is_polymer[i + 1]):
            continue
        rid_i = numbering_map.to_residue_id(i)
        rid_next = numbering_map.to_residue_id(i + 1)
        if rid_i.chain != rid_next.chain:
            continue

        s_i, e_i = int(starts[i]), int(starts[i + 1])
        s_next, e_next = int(starts[i + 1]), int(starts[i + 2])

        c_i = _atom_coord(atom_array, s_i, e_i, "C")
        n_next = _atom_coord(atom_array, s_next, e_next, "N")
        ca_i = _atom_coord(atom_array, s_i, e_i, "CA")
        ca_next = _atom_coord(atom_array, s_next, e_next, "CA")

        cn_broken = (
            c_i is not None
            and n_next is not None
            and float(np.linalg.norm(c_i - n_next)) > _PEPTIDE_CN_BREAK_ANGSTROM
        )
        caca_broken = (
            ca_i is not None
            and ca_next is not None
            and float(np.linalg.norm(ca_i - ca_next)) > _PEPTIDE_CACA_BREAK_ANGSTROM
        )
        if cn_broken or caca_broken:
            breaks.append(i)
            labels.append(f"{rid_i.format()} -> {rid_next.format()}")

    if breaks:
        _emit_warning(
            warnings,
            f"Detected {len(breaks)} polymer chain break(s): {', '.join(labels)}.",
        )
    return frozenset(breaks)


def _format_suggested_mutation(mut: Mutation, actual_block: str) -> str:
    rid = mut.residue_id
    if actual_block in _AA_3TO1 and mut.mut_block in _AA_3TO1:
        return f"{rid.chain}:{_AA_3TO1[actual_block]}{rid.resseq}{rid.icode}{_AA_3TO1[mut.mut_block]}"
    return f"{rid.chain}:{actual_block}{rid.resseq}{rid.icode}{mut.mut_block}"


def prepare_complex(
    spec: ComplexSpec,
    hetatm_policy: HetatmPolicy = HetatmPolicy.STRICT,
    interface_hetatm_cutoff: float = 5.0,
) -> PreparedComplex:
    """Load, normalize, crop, and validate an antibody-antigen complex structure."""
    try:
        policy = HetatmPolicy(hetatm_policy)
    except ValueError as exc:
        raise ValidationError(
            f"Invalid hetatm_policy '{hetatm_policy}'.",
            hint="Choose one of 'strict', 'warn_and_strip', or 'preserve'.",
        ) from exc
    warnings: list[str] = []

    raw_array = _load_structure(spec.structure_path)
    no_water_array = _strip_waters_and_map_mse(raw_array, warnings)
    complete_array = _strip_incomplete_polymer_blocks(no_water_array, warnings)
    paratope_chains, antigen_chains = _validate_partner_chains(spec, complete_array)
    paratope_set = set(paratope_chains)
    antigen_set = set(antigen_chains)

    cropped, cut_rids = _apply_cropping(complete_array, spec, paratope_set, antigen_set)
    cleaned = _enforce_hetatm_policy(
        cropped,
        paratope_set=paratope_set,
        antigen_set=antigen_set,
        hetatm_policy=policy,
        interface_hetatm_cutoff=interface_hetatm_cutoff,
        warnings=warnings,
    )

    numbering_map = NumberingMap.from_atom_array(cleaned)
    block_types = numbering_map.block_types
    starts = _residue_spans(cleaned)
    n_blocks = len(block_types)

    is_polymer = np.array(
        [not bool(np.any(cleaned.hetero[int(starts[b]) : int(starts[b + 1])])) for b in range(n_blocks)],
        dtype=bool,
    )
    paratope_indices = frozenset(
        b for b in range(n_blocks) if numbering_map.to_residue_id(b).chain in paratope_set
    )
    antigen_indices = frozenset(
        b for b in range(n_blocks) if numbering_map.to_residue_id(b).chain in antigen_set
    )

    covalent_links = _detect_covalent_links(cleaned, starts, block_types, is_polymer)
    chain_breaks = _detect_chain_breaks(cleaned, starts, numbering_map, is_polymer, warnings)
    artificial_cuts = frozenset(
        numbering_map.to_index(rid) for rid in cut_rids if rid in numbering_map
    )

    return PreparedComplex(
        atom_array=cleaned,
        numbering_map=numbering_map,
        block_types=block_types,
        is_polymer=is_polymer,
        paratope_block_indices=paratope_indices,
        antigen_block_indices=antigen_indices,
        covalent_links=covalent_links,
        chain_break_after_indices=chain_breaks,
        warnings=tuple(warnings),
        artificial_cut_block_indices=artificial_cuts,
    )


def validate_mutation_set(
    prepared: PreparedComplex,
    mutation_set: MutationSet,
    allow_interface_breaks: bool = False,
    break_radius_angstrom: float = 8.0,
) -> None:
    """Validate target residue existence, WT block identity, and nearby chain breaks."""
    if not mutation_set.mutations:
        raise ValidationError(
            "MutationSet contains no mutations.",
            hint="Provide at least one target mutation.",
        )
    break_radius = _validate_finite_real(
        break_radius_angstrom,
        "break_radius_angstrom",
        strictly_positive=False,
        hint="Use a radius >= 0.0 A (default 8.0 A).",
    )

    target_indices: list[int] = []
    for mut in mutation_set.mutations:
        block_idx = prepared.numbering_map.to_index(mut.residue_id)
        actual_block = prepared.block_types[block_idx]
        expected_block = mut.wt_block.upper()
        if actual_block != expected_block:
            rid_str = mut.residue_id.format()
            suggested = _format_suggested_mutation(mut, actual_block)
            raise WildTypeMismatchError(
                f"Wild-type mismatch at {rid_str}: mutation specifies '{expected_block}', "
                f"but structure has '{actual_block}'.",
                hint=f"Residue {rid_str} is {actual_block} (not {expected_block}); update mutation to '{suggested}'.",
            )
        target_indices.append(block_idx)

    if not prepared.chain_break_after_indices:
        return

    starts = _residue_spans(prepared.atom_array)
    target_coords = np.vstack(
        [
            _block_heavy_coords(prepared.atom_array, int(starts[idx]), int(starts[idx + 1]))
            for idx in target_indices
        ]
    )

    near_breaks: list[str] = []
    for break_idx in sorted(prepared.chain_break_after_indices):
        flank_a = _block_heavy_coords(
            prepared.atom_array, int(starts[break_idx]), int(starts[break_idx + 1])
        )
        flank_b = _block_heavy_coords(
            prepared.atom_array, int(starts[break_idx + 1]), int(starts[break_idx + 2])
        )
        break_coords = np.vstack([flank_a, flank_b])
        dist = _min_pairwise_distance(target_coords, break_coords)
        if dist <= break_radius:
            rid_a = prepared.numbering_map.to_residue_id(break_idx).format()
            rid_b = prepared.numbering_map.to_residue_id(break_idx + 1).format()
            near_breaks.append(f"{rid_a} -> {rid_b} ({dist:.2f} A)")

    if near_breaks:
        if allow_interface_breaks:
            logger.warning(
                "Allowing %d polymer chain break(s) within %.1f A of target mutation(s): %s.",
                len(near_breaks),
                break_radius,
                ", ".join(near_breaks),
            )
            return
        raise InterfaceChainBreakError(
            f"Polymer chain break(s) within {break_radius:.1f} A of target mutation(s): "
            f"{', '.join(near_breaks)}.",
            hint=(
                "Repair missing backbone coordinates around the break, or pass "
                "'--allow-interface-breaks' (allow_interface_breaks=True) for diagnostic inspection."
            ),
        )
