"""Structure loading, normalization, cropping, HetatmPolicy, covalent links, and WT validation."""

from __future__ import annotations

import logging
import math
import warnings
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Literal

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
_GLYCOSIDIC_CUTOFF_ANGSTROM = 2.15
_LEAVING_H_CUTOFF_ANGSTROM = 1.25
_PEPTIDE_CN_BREAK_ANGSTROM = 1.8
_PEPTIDE_CACA_BREAK_ANGSTROM = 4.5
_KETOSE_RESNAMES = frozenset({"SIA", "SLB"})
_KETOSE_MARKER_ATOMS = frozenset({"C1", "O1A", "O1B", "C2", "O6"})
_GLYCOSIDIC_DONORS: dict[str, tuple[str, ...]] = {
    "ASN": ("ND2",),
    "SER": ("OG",),
    "THR": ("OG1", "OG"),
}
_SUGAR_LINK_OXYGENS = ("O1", "O2", "O3", "O4", "O6", "O7", "O8", "O9")
# Core heavy atoms per GLYCAM_06j-1 CCD in PDB atom naming (excluding leaving O1/O2).
_HEXNAC_CORE_HEAVY: frozenset[str] = frozenset(
    {"C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "N2", "O3", "O4", "O5", "O6", "O7"}
)
_HEXOSE_CORE_HEAVY: frozenset[str] = frozenset(
    {"C1", "C2", "C3", "C4", "C5", "C6", "O2", "O3", "O4", "O5", "O6"}
)
_FUCOSE_CORE_HEAVY: frozenset[str] = frozenset(
    {"C1", "C2", "C3", "C4", "C5", "C6", "O2", "O3", "O4", "O5"}
)
_XYLOSE_CORE_HEAVY: frozenset[str] = frozenset(
    {"C1", "C2", "C3", "C4", "C5", "O2", "O3", "O4", "O5"}
)
_SIALIC_CORE_HEAVY: frozenset[str] = frozenset(
    {
        "C1",
        "C2",
        "C3",
        "C4",
        "C5",
        "C6",
        "C7",
        "C8",
        "C9",
        "C10",
        "C11",
        "N5",
        "O1A",
        "O1B",
        "O4",
        "O6",
        "O7",
        "O8",
        "O9",
        "O10",
    }
)
GLYCAM_REQUIRED_HEAVY_ATOMS: dict[str, frozenset[str]] = {
    "NAG": _HEXNAC_CORE_HEAVY,
    "NDG": _HEXNAC_CORE_HEAVY,
    "NGA": _HEXNAC_CORE_HEAVY,
    "A2G": _HEXNAC_CORE_HEAVY,
    "BMA": _HEXOSE_CORE_HEAVY,
    "MAN": _HEXOSE_CORE_HEAVY,
    "GAL": _HEXOSE_CORE_HEAVY,
    "GLA": _HEXOSE_CORE_HEAVY,
    "BGC": _HEXOSE_CORE_HEAVY,
    "GLC": _HEXOSE_CORE_HEAVY,
    "FUC": _FUCOSE_CORE_HEAVY,
    "FUL": _FUCOSE_CORE_HEAVY,
    "XYP": _XYLOSE_CORE_HEAVY,
    "XYS": _XYLOSE_CORE_HEAVY,
    "SIA": _SIALIC_CORE_HEAVY,
    "SLB": _SIALIC_CORE_HEAVY,
}
_GLYCAM_MONOSACCHARIDES: frozenset[str] = frozenset(GLYCAM_REQUIRED_HEAVY_ATOMS)
_TRANSITION_METAL_ION_NAMES: frozenset[str] = frozenset(
    {"ZN", "CD", "CU", "NI", "CO", "FE", "FE2", "HG", "MN"}
)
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


def _block_metadata(
    atom_array: struc.AtomArray,
) -> tuple[np.ndarray, tuple[str, ...], np.ndarray]:
    starts = _residue_spans(atom_array)
    n_blocks = len(starts) - 1
    block_types = tuple(
        str(atom_array.res_name[int(starts[b])]).strip().upper()
        for b in range(n_blocks)
    )
    is_polymer = np.array(
        [
            not bool(np.any(atom_array.hetero[int(starts[b]) : int(starts[b + 1])]))
            for b in range(n_blocks)
        ],
        dtype=bool,
    )
    return starts, block_types, is_polymer


def _is_ketose_sugar_block(
    atom_array: struc.AtomArray,
    s: int,
    e: int,
    res_name: str,
) -> bool:
    if res_name in _KETOSE_RESNAMES:
        return True
    return _KETOSE_MARKER_ATOMS.issubset(atom_array.atom_name[s:e].tolist())


def _glycosidic_components(
    links: tuple[CovalentLink, ...],
    *,
    index_map: dict[int, int] | None = None,
) -> list[list[int]]:
    adj: dict[int, list[int]] = {}
    for link in links:
        if link.link_type != "glycosidic":
            continue
        if index_map is not None:
            if link.block_a not in index_map or link.block_b not in index_map:
                continue
            a, b = index_map[link.block_a], index_map[link.block_b]
        else:
            a, b = link.block_a, link.block_b
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)

    components: list[list[int]] = []
    visited: set[int] = set()
    for start_node in adj:
        if start_node in visited:
            continue
        comp: list[int] = []
        queue: deque[int] = deque([start_node])
        visited.add(start_node)
        while queue:
            curr = queue.popleft()
            comp.append(curr)
            for nbr in adj[curr]:
                if nbr not in visited:
                    visited.add(nbr)
                    queue.append(nbr)
        components.append(comp)
    return components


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


def _normalize_charge_annotation(atom_array: struc.AtomArray) -> None:
    """Ensure ``atom_array`` carries an integer ``charge`` annotation (absent/missing -> 0)."""
    n_atoms = atom_array.array_length()
    if "charge" not in atom_array.get_annotation_categories():
        atom_array.set_annotation("charge", np.zeros(n_atoms, dtype=np.int64))
        return
    raw = atom_array.get_annotation("charge")
    if isinstance(raw, np.ma.MaskedArray):
        raw = raw.filled(0)
    raw_arr = np.asarray(raw)
    if np.issubdtype(raw_arr.dtype, np.integer):
        normalized = raw_arr.astype(np.int64, copy=False)
    elif np.issubdtype(raw_arr.dtype, np.floating):
        normalized = np.where(np.isfinite(raw_arr), np.rint(raw_arr), 0).astype(np.int64)
    else:
        parsed = np.zeros(n_atoms, dtype=np.int64)
        for idx, val in enumerate(raw_arr.tolist()):
            if val is None:
                continue
            token = str(val).strip()
            if not token or token in {"?", "."}:
                continue
            try:
                parsed[idx] = int(token)
            except ValueError:
                parsed[idx] = 0
        normalized = parsed
    atom_array.set_annotation("charge", normalized)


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
            try:
                loaded = pdb_file.get_structure(
                    model=1,
                    altloc="occupancy",
                    extra_fields=["charge"],
                )
            except (biotite.InvalidFileError, ValueError):
                loaded = pdb_file.get_structure(model=1, altloc="occupancy")
        elif suffix in {".cif", ".mmcif", ".pdbx"}:
            cif_file = pdbx.CIFFile.read(path)
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=r"Missing 'pdbx_formal_charge'.*",
                    category=UserWarning,
                )
                try:
                    loaded = pdbx.get_structure(
                        cif_file,
                        model=1,
                        altloc="occupancy",
                        use_author_fields=True,
                        extra_fields=["charge"],
                    )
                except (biotite.InvalidFileError, biotite.DeserializationError, ValueError):
                    loaded = pdbx.get_structure(
                        cif_file,
                        model=1,
                        altloc="occupancy",
                        use_author_fields=True,
                    )
        else:
            bcif_file = pdbx.BinaryCIFFile.read(path)
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=r"Missing 'pdbx_formal_charge'.*",
                    category=UserWarning,
                )
                try:
                    loaded = pdbx.get_structure(
                        bcif_file,
                        model=1,
                        altloc="occupancy",
                        use_author_fields=True,
                        extra_fields=["charge"],
                    )
                except (biotite.InvalidFileError, biotite.DeserializationError, ValueError):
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
    cleaned = _clean_string_annotations(atom_array)
    _normalize_charge_annotation(cleaned)
    return cleaned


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
    unrecognized_labels: list[str] = []

    for b_idx in range(n_blocks):
        s, e = int(starts[b_idx]), int(starts[b_idx + 1])
        if bool(np.any(atom_array.hetero[s:e])):
            continue
        res_name = str(atom_array.res_name[s]).strip().upper()
        chain = str(atom_array.chain_id[s]).strip()
        resseq = int(atom_array.res_id[s])
        icode = str(atom_array.ins_code[s]).strip()
        required = _REQUIRED_MAINCHAIN_BY_RESNAME.get(res_name)
        if required is None:
            keep_mask[s:e] = False
            unrecognized_labels.append(f"{chain}:{resseq}{icode} ({res_name})")
            continue
        finite_mask = np.isfinite(atom_array.coord[s:e]).all(axis=1)
        present = set(atom_array.atom_name[s:e][finite_mask].tolist())
        missing = [atom_name for atom_name in required if atom_name not in present]
        if missing:
            keep_mask[s:e] = False
            dropped_labels.append(f"{chain}:{resseq}{icode} ({res_name}, missing {missing})")

    if not dropped_labels and not unrecognized_labels:
        return atom_array

    if unrecognized_labels:
        _emit_warning(
            warnings,
            f"Stripped {len(unrecognized_labels)} unrecognized polymer block(s): "
            f"{', '.join(unrecognized_labels)}.",
        )
    if dropped_labels:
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


def _strip_superimposed_hetatm_blocks(
    atom_array: struc.AtomArray,
    warnings: list[str],
) -> struc.AtomArray:
    """Drop alternate-res_id HETATM conformers superimposed on an earlier HETATM block."""
    starts = _residue_spans(atom_array)
    n_blocks = len(starts) - 1
    het_indices = [
        b_idx
        for b_idx in range(n_blocks)
        if bool(np.any(atom_array.hetero[int(starts[b_idx]) : int(starts[b_idx + 1])]))
    ]
    if len(het_indices) < 2:
        return atom_array

    keep_mask = np.ones(atom_array.array_length(), dtype=bool)
    kept_blocks: list[tuple[str, np.ndarray, np.ndarray]] = []
    dropped_labels: list[str] = []

    for b_idx in het_indices:
        s, e = int(starts[b_idx]), int(starts[b_idx + 1])
        hcoords = _block_heavy_coords(atom_array, s, e)
        if hcoords.shape[0] == 0:
            continue
        centroid = hcoords.mean(axis=0)
        chain = str(atom_array.chain_id[s]).strip()
        resseq = int(atom_array.res_id[s])
        icode = str(atom_array.ins_code[s]).strip()
        res_name = str(atom_array.res_name[s]).strip().upper()
        label = f"{chain}:{resseq}{icode} ({res_name})"

        overlaps_label: str | None = None
        for prev_label, prev_centroid, prev_hcoords in kept_blocks:
            if float(np.linalg.norm(centroid - prev_centroid)) >= 1.8:
                continue
            min_heavy_dist = float(
                np.min(np.linalg.norm(hcoords[:, None, :] - prev_hcoords[None, :, :], axis=2))
            )
            if min_heavy_dist < 1.1:
                overlaps_label = prev_label
                break

        if overlaps_label is not None:
            keep_mask[s:e] = False
            dropped_labels.append(f"{label}, overlaps {overlaps_label}")
        else:
            kept_blocks.append((label, centroid, hcoords))

    if not dropped_labels:
        return atom_array

    _emit_warning(
        warnings,
        f"Stripped {len(dropped_labels)} superimposed duplicate HETATM block(s): "
        f"{'; '.join(dropped_labels)}.",
    )
    return atom_array[keep_mask]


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
    block_partners: dict[int, Literal["paratope", "antigen"]],
    covalent_links: tuple[CovalentLink, ...],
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

    starts = _residue_spans(atom_array)
    n_blocks_all = len(starts) - 1
    kept_old_blocks = [b for b in range(n_blocks_all) if b in block_partners]
    partner_mask = np.zeros(atom_array.array_length(), dtype=bool)
    for b in kept_old_blocks:
        partner_mask[int(starts[b]) : int(starts[b + 1])] = True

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
        c_starts = _residue_spans(cropped)
        n_blocks = len(c_starts) - 1
        old_to_new = {old_b: new_b for new_b, old_b in enumerate(kept_old_blocks)}
        cropped_partners = [block_partners[old_b] for old_b in kept_old_blocks]

        paratope_atom_mask = np.zeros(cropped.array_length(), dtype=bool)
        for idx in range(n_blocks):
            if cropped_partners[idx] == "paratope":
                paratope_atom_mask[int(c_starts[idx]) : int(c_starts[idx + 1])] = True
        paratope_atoms = cropped[paratope_atom_mask]
        paratope_heavy = paratope_atoms[_heavy_atom_mask(paratope_atoms)]
        paratope_coords = np.asarray(
            paratope_heavy.coord if paratope_heavy.array_length() > 0 else paratope_atoms.coord,
            dtype=np.float64,
        )

        chain_ids = [str(cropped.chain_id[int(c_starts[idx])]) for idx in range(n_blocks)]
        is_poly = np.array(
            [
                not bool(np.any(cropped.hetero[int(c_starts[idx]) : int(c_starts[idx + 1])]))
                for idx in range(n_blocks)
            ],
            dtype=bool,
        )
        dists = np.empty((n_blocks,), dtype=np.float64)
        keep_block = np.zeros((n_blocks,), dtype=bool)
        for idx in range(n_blocks):
            s, e = int(c_starts[idx]), int(c_starts[idx + 1])
            if cropped_partners[idx] == "paratope":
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
            if not (is_poly[b] and cropped_partners[b] == "antigen"):
                b += 1
                continue
            end = b
            while (
                end + 1 < n_blocks
                and is_poly[end + 1]
                and cropped_partners[end + 1] == "antigen"
                and _is_peptide_connected(
                    cropped,
                    int(c_starts[end]),
                    int(c_starts[end + 1]),
                    int(c_starts[end + 1]),
                    int(c_starts[end + 2]),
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

        def _pad_single_islands(r_start: int, r_end: int) -> None:
            if r_end <= r_start:
                return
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

        # Initial polymer stitch -> pad -> stitch pass across intact antigen runs.
        for r_start, r_end in antigen_runs:
            _stitch_short_gaps(r_start, r_end)
            _pad_single_islands(r_start, r_end)
            _stitch_short_gaps(r_start, r_end)

        # Build glycosidic connected components for atomic covalent-tree retention.
        glyc_components = _glycosidic_components(covalent_links, index_map=old_to_new)

        # Expand keep_block atomically across any glycosidic component with >= 1 kept block,
        # then re-pad/re-stitch antigen polymer runs until fixed point so neither severed
        # glycosidic bonds nor 1-residue rescued host polymer islands remain.
        while glyc_components:
            rescued_any = False
            rescued_antigen_polymer = False
            for comp in glyc_components:
                if any(bool(keep_block[node]) for node in comp):
                    for node in comp:
                        if not keep_block[node]:
                            keep_block[node] = True
                            rescued_any = True
                            if is_poly[node] and cropped_partners[node] == "antigen":
                                rescued_antigen_polymer = True
            if not rescued_any or not rescued_antigen_polymer:
                break
            for r_start, r_end in antigen_runs:
                _stitch_short_gaps(r_start, r_end)
                _pad_single_islands(r_start, r_end)
                _stitch_short_gaps(r_start, r_end)

        cut_rids: set[ResidueId] = set()
        for r_start, r_end in antigen_runs:
            # Record surviving polymer residues directly adjacent to a dropped in-run neighbor.
            for pos in range(r_start, r_end + 1):
                if not keep_block[pos]:
                    continue
                left_cut = pos > r_start and not bool(keep_block[pos - 1])
                right_cut = pos < r_end and not bool(keep_block[pos + 1])
                if left_cut or right_cut:
                    s_pos = int(c_starts[pos])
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
                keep_atoms[int(c_starts[idx]) : int(c_starts[idx + 1])] = True

        result = cropped[keep_atoms]
        if not any(
            bool(keep_block[idx]) and cropped_partners[idx] == "antigen"
            for idx in range(n_blocks)
        ):
            raise ValidationError(
                f"Domain cropping with crop_radius_angstrom={radius} removed all antigen atoms.",
                hint="Increase crop_radius_angstrom or use crop_mode='chains'.",
            )
        return result, frozenset(cut_rids)

    raise ValidationError(
        f"Unsupported crop_mode '{spec.crop_mode}'.",
        hint="Choose one of 'none', 'chains', or 'domains'.",
    )


def _classify_preserve_glycans_hetatms(
    atom_array: struc.AtomArray,
    starts: np.ndarray,
    block_types: tuple[str, ...],
    is_polymer: np.ndarray,
    links: tuple[CovalentLink, ...],
) -> tuple[
    frozenset[int],
    list[tuple[int, int, int, str, str]],
    list[tuple[int, int, int, str, str]],
]:
    """Partition non-polymer HETATMs into retained glycans, non-glycans, and invalid glycan stubs."""
    n_blocks = len(block_types)
    stripped_non_glycans: list[tuple[int, int, int, str, str]] = []
    glycan_entries: dict[int, tuple[int, int, str, str, frozenset[str], str]] = {}
    surviving_glycans: set[int] = set()

    for b in range(n_blocks):
        if bool(is_polymer[b]):
            continue
        s, e = int(starts[b]), int(starts[b + 1])
        chain = str(atom_array.chain_id[s])
        res_name = block_types[b]
        icode = str(atom_array.ins_code[s])
        label = f"{chain}:{int(atom_array.res_id[s])}{icode}"
        if res_name not in _GLYCAM_MONOSACCHARIDES:
            stripped_non_glycans.append((b, s, e, label, res_name))
            continue

        block = atom_array[s:e]
        heavy_names = frozenset(
            str(name) for name in block.atom_name[_heavy_atom_mask(block)].tolist()
        )
        reducing_o = "O2" if _is_ketose_sugar_block(atom_array, s, e, res_name) else "O1"
        glycan_entries[b] = (s, e, label, res_name, heavy_names, reducing_o)
        core_heavy = GLYCAM_REQUIRED_HEAVY_ATOMS[res_name]
        if core_heavy.issubset(heavy_names) and heavy_names.issubset(core_heavy | {reducing_o}):
            surviving_glycans.add(b)

    incoming_parents: dict[int, list[int]] = {}
    for link in links:
        if link.link_type == "glycosidic":
            incoming_parents.setdefault(link.block_b, []).append(link.block_a)

    while surviving_glycans:
        dropped_round: set[int] = set()
        for b in surviving_glycans:
            _, _, _, _, heavy_names, reducing_o = glycan_entries[b]
            parents = incoming_parents.get(b, ())
            has_surviving_parent = any(
                bool(is_polymer[parent]) or parent in surviving_glycans for parent in parents
            )
            if not has_surviving_parent and reducing_o not in heavy_names:
                dropped_round.add(b)
        if not dropped_round:
            break
        surviving_glycans.difference_update(dropped_round)

    stripped_invalid_glycans: list[tuple[int, int, int, str, str]] = []
    for b in sorted(glycan_entries):
        if b not in surviving_glycans:
            s, e, label, res_name, _, _ = glycan_entries[b]
            stripped_invalid_glycans.append((b, s, e, label, res_name))

    return frozenset(surviving_glycans), stripped_non_glycans, stripped_invalid_glycans


def _enforce_hetatm_policy(
    atom_array: struc.AtomArray,
    block_partners: dict[int, Literal["paratope", "antigen"]],
    hetatm_policy: HetatmPolicy,
    interface_hetatm_cutoff: float,
    warnings: list[str],
    *,
    starts: np.ndarray | None = None,
    block_types: tuple[str, ...] | None = None,
    is_polymer: np.ndarray | None = None,
    covalent_links: tuple[CovalentLink, ...] | None = None,
) -> struc.AtomArray:
    cutoff = _validate_finite_real(
        interface_hetatm_cutoff,
        "interface_hetatm_cutoff",
        strictly_positive=False,
        hint="Use a cutoff >= 0.0 A (default 5.0 A).",
    )
    if hetatm_policy == HetatmPolicy.PRESERVE:
        return atom_array

    if starts is None or block_types is None or is_polymer is None:
        starts, block_types, is_polymer = _block_metadata(atom_array)
    n_blocks = len(starts) - 1
    paratope_atom_mask = np.zeros(atom_array.array_length(), dtype=bool)
    antigen_atom_mask = np.zeros(atom_array.array_length(), dtype=bool)
    for b in range(n_blocks):
        partner = block_partners.get(b)
        if partner == "paratope":
            paratope_atom_mask[int(starts[b]) : int(starts[b + 1])] = True
        elif partner == "antigen":
            antigen_atom_mask[int(starts[b]) : int(starts[b + 1])] = True

    if hetatm_policy == HetatmPolicy.PRESERVE_GLYCANS:
        links = (
            covalent_links
            if covalent_links is not None
            else _detect_covalent_links(atom_array, starts, block_types, is_polymer)
        )
        _, stripped_non_glycans, stripped_invalid_glycans = _classify_preserve_glycans_hetatms(
            atom_array, starts, block_types, is_polymer, links
        )
        if not stripped_non_glycans and not stripped_invalid_glycans:
            return atom_array

        keep_atoms = np.ones(atom_array.array_length(), dtype=bool)
        for _, s, e, _, _ in (*stripped_non_glycans, *stripped_invalid_glycans):
            keep_atoms[s:e] = False

        if stripped_non_glycans:
            details = ", ".join(f"{lbl} ({resn})" for _, _, _, lbl, resn in stripped_non_glycans)
            _emit_warning(
                warnings,
                f"Stripped {len(stripped_non_glycans)} non-glycan HETATM block(s) under "
                f"hetatm_policy='preserve_glycans': {details}.",
            )
        if stripped_invalid_glycans:
            details = ", ".join(
                f"{lbl} ({resn})" for _, _, _, lbl, resn in stripped_invalid_glycans
            )
            _emit_warning(
                warnings,
                f"Stripped {len(stripped_invalid_glycans)} severed or incomplete glycan HETATM "
                f"block(s) under hetatm_policy='preserve_glycans': {details}.",
            )

        filtered = atom_array[keep_atoms]
        if not np.any(paratope_atom_mask & keep_atoms) or not np.any(
            antigen_atom_mask & keep_atoms
        ):
            raise ValidationError(
                "No atoms remain for one or both partners after HETATM stripping.",
                hint="Use '--hetatm-policy preserve' or check paratope/antigen chain assignments.",
            )
        return filtered

    both_partners_atom_mask = paratope_atom_mask | antigen_atom_mask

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

        partner = block_partners.get(b)
        if partner == "paratope":
            opp_mask = antigen_atom_mask
        elif partner == "antigen":
            opp_mask = paratope_atom_mask
        else:
            opp_mask = both_partners_atom_mask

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
                "Re-run with '--hetatm-policy preserve_glycans' to retain glycans while stripping "
                "other HETATMs, '--hetatm-policy warn_and_strip' to strip all HETATMs, "
                "or '--hetatm-policy preserve' to retain all non-polymer blocks."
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
    if not np.any(paratope_atom_mask & keep_atoms) or not np.any(
        antigen_atom_mask & keep_atoms
    ):
        raise ValidationError(
            "No atoms remain for one or both partners after HETATM stripping.",
            hint="Use '--hetatm-policy preserve_glycans' or '--hetatm-policy preserve', or check paratope/antigen chain assignments.",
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
    anomeric_entries: list[tuple[int, str, np.ndarray]] = []
    is_ketose: list[bool] = [False] * n_blocks

    for b in range(n_blocks):
        s, e = int(starts[b]), int(starts[b + 1])
        if is_polymer[b]:
            sg = _atom_coord(atom_array, s, e, "SG")
            if sg is not None:
                sg_entries.append((b, sg))
        else:
            ketose = _is_ketose_sugar_block(atom_array, s, e, block_types[b])
            is_ketose[b] = ketose
            anomeric_atom = "C2" if ketose else "C1"
            anomeric_coord = _atom_coord(atom_array, s, e, anomeric_atom)
            if anomeric_coord is not None:
                anomeric_entries.append((b, anomeric_atom, anomeric_coord))

    sg_candidates: list[tuple[float, int, int]] = []
    for i in range(len(sg_entries)):
        b_i, coord_i = sg_entries[i]
        for j in range(i + 1, len(sg_entries)):
            b_j, coord_j = sg_entries[j]
            dist = float(np.linalg.norm(coord_i - coord_j))
            if dist <= _DISULFIDE_CUTOFF_ANGSTROM:
                sg_candidates.append((dist, b_i, b_j))

    sg_candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    paired_sg: set[int] = set()
    accepted_disulfides: list[CovalentLink] = []
    for _dist, b_i, b_j in sg_candidates:
        if b_i in paired_sg or b_j in paired_sg:
            continue
        paired_sg.add(b_i)
        paired_sg.add(b_j)
        accepted_disulfides.append(
            CovalentLink(
                block_a=b_i,
                atom_a="SG",
                block_b=b_j,
                atom_b="SG",
                link_type="disulfide",
            )
        )
    accepted_disulfides.sort(key=lambda lk: (lk.block_a, lk.block_b))
    links.extend(accepted_disulfides)

    if anomeric_entries:
        donor_entries: list[tuple[int, str, np.ndarray]] = []
        for b_donor in range(n_blocks):
            if is_polymer[b_donor]:
                donor_names: tuple[str, ...] = _GLYCOSIDIC_DONORS.get(block_types[b_donor], ())
            else:
                ring_oxygen = "O6" if is_ketose[b_donor] else "O5"
                donor_names = tuple(o for o in _SUGAR_LINK_OXYGENS if o != ring_oxygen)
            if not donor_names:
                continue
            s, e = int(starts[b_donor]), int(starts[b_donor + 1])
            for donor_atom in donor_names:
                donor_coord = _atom_coord(atom_array, s, e, donor_atom)
                if donor_coord is not None:
                    donor_entries.append((b_donor, donor_atom, donor_coord))

        glyco_candidates: list[tuple[float, int, int, str, str]] = []
        for b_sugar, anomeric_atom, anomeric_coord in anomeric_entries:
            for b_donor, donor_atom, donor_coord in donor_entries:
                if b_donor == b_sugar:
                    continue
                dist = float(np.linalg.norm(donor_coord - anomeric_coord))
                if dist <= _GLYCOSIDIC_CUTOFF_ANGSTROM:
                    glyco_candidates.append(
                        (dist, b_sugar, b_donor, donor_atom, anomeric_atom)
                    )

        glyco_candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
        paired_sugars: set[int] = set()
        paired_donors: set[tuple[int, str]] = set()
        accepted_glycosidic: list[CovalentLink] = []
        for _dist, b_sugar, b_donor, donor_atom, anomeric_atom in glyco_candidates:
            if b_sugar in paired_sugars or (b_donor, donor_atom) in paired_donors:
                continue
            paired_sugars.add(b_sugar)
            paired_donors.add((b_donor, donor_atom))
            accepted_glycosidic.append(
                CovalentLink(
                    block_a=b_donor,
                    atom_a=donor_atom,
                    block_b=b_sugar,
                    atom_b=anomeric_atom,
                    link_type="glycosidic",
                )
            )
        accepted_glycosidic.sort(key=lambda lk: lk.block_b)
        links.extend(accepted_glycosidic)

    return tuple(links)


def _strip_linked_sugar_leaving_atoms(
    atom_array: struc.AtomArray,
    starts: np.ndarray,
    block_types: tuple[str, ...],
    is_polymer: np.ndarray,
    links: tuple[CovalentLink, ...],
    warnings: list[str],
) -> struc.AtomArray:
    outgoing_donors = {
        (link.block_a, link.atom_a)
        for link in links
        if link.link_type == "glycosidic"
    }
    keep_mask = np.ones(atom_array.array_length(), dtype=bool)
    stripped_labels: list[str] = []
    seen_children: set[int] = set()

    for link in links:
        if link.link_type != "glycosidic":
            continue
        b_child = link.block_b
        if b_child in seen_children or is_polymer[b_child]:
            continue
        seen_children.add(b_child)

        s, e = int(starts[b_child]), int(starts[b_child + 1])
        leaving_o = (
            "O2"
            if _is_ketose_sugar_block(atom_array, s, e, block_types[b_child])
            else "O1"
        )
        if (b_child, leaving_o) in outgoing_donors:
            continue

        names = atom_array.atom_name[s:e]
        o_matches = np.flatnonzero(names == leaving_o)
        if o_matches.size == 0:
            continue

        stripped_names: list[str] = []
        for local_o in o_matches:
            g_o = s + int(local_o)
            keep_mask[g_o] = False
            stripped_names.append(str(atom_array.atom_name[g_o]))
            o_coord = np.asarray(atom_array.coord[g_o], dtype=np.float64)
            for local_idx in range(e - s):
                g_idx = s + local_idx
                if not keep_mask[g_idx]:
                    continue
                if str(atom_array.element[g_idx]) not in ("H", "D"):
                    continue
                h_coord = np.asarray(atom_array.coord[g_idx], dtype=np.float64)
                if float(np.linalg.norm(h_coord - o_coord)) <= _LEAVING_H_CUTOFF_ANGSTROM:
                    keep_mask[g_idx] = False
                    stripped_names.append(str(atom_array.atom_name[g_idx]))

        chain = str(atom_array.chain_id[s])
        resseq = int(atom_array.res_id[s])
        icode = str(atom_array.ins_code[s])
        stripped_labels.append(
            f"{chain}:{resseq}{icode} ({block_types[b_child]}: {', '.join(stripped_names)})"
        )

    if not stripped_labels:
        return atom_array

    _emit_warning(
        warnings,
        f"Stripped residual glycosidic leaving atom(s) from {len(stripped_labels)} "
        f"linked sugar block(s): {', '.join(stripped_labels)}.",
    )
    return atom_array[keep_mask]


def _resolve_block_partners(
    atom_array: struc.AtomArray,
    starts: np.ndarray,
    links: tuple[CovalentLink, ...],
    paratope_set: set[str],
    antigen_set: set[str],
) -> dict[int, Literal["paratope", "antigen"]]:
    n_blocks = len(starts) - 1
    seeded: dict[int, Literal["paratope", "antigen"]] = {}
    for b in range(n_blocks):
        ch = str(atom_array.chain_id[int(starts[b])])
        if ch in paratope_set:
            seeded[b] = "paratope"
        elif ch in antigen_set:
            seeded[b] = "antigen"

    resolved: dict[int, Literal["paratope", "antigen"]] = dict(seeded)
    for component in _glycosidic_components(links):
        partners_in_comp = {seeded[b] for b in component if b in seeded}
        if len(partners_in_comp) > 1:
            labels = []
            for b in sorted(component):
                s = int(starts[b])
                ch = str(atom_array.chain_id[s])
                resseq = int(atom_array.res_id[s])
                icode = str(atom_array.ins_code[s])
                res_name = str(atom_array.res_name[s])
                labels.append(f"{ch}:{resseq}{icode} ({res_name})")
            raise ValidationError(
                "Inter-partner glycosidic covalent linkage bridges paratope and antigen "
                f"blocks: {', '.join(labels)}.",
                hint=(
                    "Inter-partner glycosidic cross-links cannot undergo rigid-body unbinding; "
                    "assign covalently linked blocks to the same partner or inspect the input structure."
                ),
            )
        if len(partners_in_comp) == 1:
            partner = next(iter(partners_in_comp))
            for b in component:
                resolved[b] = partner

    return resolved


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
            hint="Choose one of 'strict', 'warn_and_strip', 'preserve_glycans', or 'preserve'.",
        ) from exc
    warnings: list[str] = []

    raw_array = _load_structure(spec.structure_path)
    no_water_array = _strip_waters_and_map_mse(raw_array, warnings)
    complete_array = _strip_incomplete_polymer_blocks(no_water_array, warnings)
    complete_array = _strip_superimposed_hetatm_blocks(complete_array, warnings)
    paratope_chains, antigen_chains = _validate_partner_chains(spec, complete_array)
    paratope_set = set(paratope_chains)
    antigen_set = set(antigen_chains)

    pre_starts, pre_block_types, pre_is_polymer = _block_metadata(complete_array)
    pre_links = _detect_covalent_links(
        complete_array, pre_starts, pre_block_types, pre_is_polymer
    )
    complete_array = _strip_linked_sugar_leaving_atoms(
        complete_array,
        pre_starts,
        pre_block_types,
        pre_is_polymer,
        pre_links,
        warnings,
    )
    pre_starts = _residue_spans(complete_array)
    pre_partners = _resolve_block_partners(
        complete_array,
        pre_starts,
        pre_links,
        paratope_set,
        antigen_set,
    )

    cropped, cut_rids = _apply_cropping(
        complete_array,
        spec,
        pre_partners,
        pre_links,
    )

    if policy == HetatmPolicy.PRESERVE:
        cleaned = _enforce_hetatm_policy(
            cropped,
            block_partners={},
            hetatm_policy=policy,
            interface_hetatm_cutoff=interface_hetatm_cutoff,
            warnings=warnings,
        )
    else:
        crop_starts, crop_block_types, crop_is_polymer = _block_metadata(cropped)
        crop_links = _detect_covalent_links(
            cropped, crop_starts, crop_block_types, crop_is_polymer
        )
        crop_partners = _resolve_block_partners(
            cropped,
            crop_starts,
            crop_links,
            paratope_set,
            antigen_set,
        )
        cleaned = _enforce_hetatm_policy(
            cropped,
            block_partners=crop_partners,
            hetatm_policy=policy,
            interface_hetatm_cutoff=interface_hetatm_cutoff,
            warnings=warnings,
            starts=crop_starts,
            block_types=crop_block_types,
            is_polymer=crop_is_polymer,
            covalent_links=crop_links,
        )

    numbering_map = NumberingMap.from_atom_array(cleaned)
    block_types = numbering_map.block_types
    starts = _residue_spans(cleaned)
    n_blocks = len(block_types)

    is_polymer = np.array(
        [not bool(np.any(cleaned.hetero[int(starts[b]) : int(starts[b + 1])])) for b in range(n_blocks)],
        dtype=bool,
    )
    covalent_links = _detect_covalent_links(cleaned, starts, block_types, is_polymer)
    final_partners = _resolve_block_partners(
        cleaned,
        starts,
        covalent_links,
        paratope_set,
        antigen_set,
    )
    if spec.crop_mode == "none" and policy in (
        HetatmPolicy.PRESERVE,
        HetatmPolicy.PRESERVE_GLYCANS,
    ):
        unpartitioned_hetatms: list[str] = []
        unpartitioned_chains: list[str] = []
        for b in range(n_blocks):
            if not is_polymer[b] and b not in final_partners:
                s = int(starts[b])
                ch = str(cleaned.chain_id[s])
                resseq = int(cleaned.res_id[s])
                icode = str(cleaned.ins_code[s])
                unpartitioned_hetatms.append(f"{ch}:{resseq}{icode} ({block_types[b]})")
                if ch not in unpartitioned_chains:
                    unpartitioned_chains.append(ch)
        if unpartitioned_hetatms:
            raise ValidationError(
                "Unpartitioned non-polymer HETATM block(s) under crop_mode='none' and "
                f"hetatm_policy='{policy.value}' on chain(s) {unpartitioned_chains}: "
                f"{', '.join(unpartitioned_hetatms)}.",
                hint=(
                    f"Include chain(s) {unpartitioned_chains} in paratope_chains / antigen_chains "
                    "(--paratope / --antigen), or switch to crop_mode='chains' (--crop-mode chains)."
                ),
            )
    paratope_indices = frozenset(
        b for b, partner in final_partners.items() if partner == "paratope"
    )
    antigen_indices = frozenset(
        b for b, partner in final_partners.items() if partner == "antigen"
    )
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


def warn_transition_metal_contact_mutations(
    prepared: PreparedComplex,
    mutation_sets: Sequence[MutationSet],
    *,
    cutoff_angstrom: float = 2.6,
) -> tuple[str, ...]:
    """Warn when target mutations directly coordinate a preserved transition-metal ion."""
    cutoff = _validate_finite_real(
        cutoff_angstrom,
        "cutoff_angstrom",
        strictly_positive=False,
        hint="Use a cutoff >= 0.0 A (default 2.6 A).",
    )
    metal_blocks = [
        b
        for b in range(len(prepared.block_types))
        if not bool(prepared.is_polymer[b])
        and prepared.block_types[b] in _TRANSITION_METAL_ION_NAMES
    ]
    if not metal_blocks or not mutation_sets:
        return ()

    target_blocks: list[int] = []
    seen_targets: set[int] = set()
    for mut_set in mutation_sets:
        for mut in mut_set.mutations:
            b_idx = prepared.numbering_map.to_index(mut.residue_id)
            if b_idx not in seen_targets:
                seen_targets.add(b_idx)
                target_blocks.append(b_idx)

    starts = _residue_spans(prepared.atom_array)
    metal_coords = [
        (
            m_idx,
            prepared.numbering_map.to_residue_id(m_idx).format(),
            prepared.block_types[m_idx],
            _block_heavy_coords(prepared.atom_array, int(starts[m_idx]), int(starts[m_idx + 1])),
        )
        for m_idx in metal_blocks
    ]

    emitted: list[str] = []
    for t_idx in target_blocks:
        t_coords = _block_heavy_coords(
            prepared.atom_array, int(starts[t_idx]), int(starts[t_idx + 1])
        )
        if t_coords.shape[0] == 0:
            continue
        t_rid = prepared.numbering_map.to_residue_id(t_idx).format()
        t_wt = prepared.block_types[t_idx]
        for _m_idx, m_rid, m_name, m_coords in metal_coords:
            if m_coords.shape[0] == 0:
                continue
            dist = float(
                np.min(np.linalg.norm(t_coords[:, None, :] - m_coords[None, :, :], axis=2))
            )
            if dist <= cutoff:
                msg = (
                    f"Target residue {t_rid} ({t_wt}) lies within {dist:.2f} A of preserved "
                    f"transition-metal ion {m_rid} ({m_name}); non-bonded beta2016 electrostatics "
                    "can over-penalize charge-changing first-shell metal mutations. Consider "
                    "--hetatm-policy preserve_glycans or warn_and_strip if this ion is a "
                    "crystallization salt."
                )
                _emit_warning(emitted, msg)
    return tuple(emitted)
