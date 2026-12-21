"""GLYCAM_06j-1 carbohydrate and Amber monatomic ion bridge for OpenMM MD.

This module intentionally keeps zero top-level OpenMM/PDBFixer imports so
``validate_openmm_nonpolymers`` runs in pure Python (<1 ms) during CLI
preflight and dry checks even when OpenMM MD extras are not imported.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from boundry.core.errors import ValidationError
from boundry.core.prep import (
    PreparedComplex,
    _glycosidic_components,
    _heavy_atom_mask,
    _residue_spans,
)

# 16 eukaryotic/viral PDB CCD monosaccharides mapped to 2-char GLYCAM_06j-1 suffixes.
GLYCAM_CCD_SUFFIXES: dict[str, str] = {
    "NAG": "YB",
    "NDG": "YA",
    "NGA": "VB",
    "A2G": "VA",
    "BMA": "MB",
    "MAN": "MA",
    "GAL": "LB",
    "GLA": "LA",
    "BGC": "GB",
    "GLC": "GA",
    "FUC": "fA",
    "FUL": "fB",
    "XYP": "XB",
    "XYS": "XA",
    "SIA": "SA",
    "SLB": "SB",
}

GLYCAM_KETOSE_RESNAMES: frozenset[str] = frozenset({"SIA", "SLB"})
GLYCAM_RING_ATOMS_ALDOSE: frozenset[str] = frozenset({"C1", "C2", "C3", "C4", "C5", "O5"})
GLYCAM_RING_ATOMS_KETOSE: frozenset[str] = frozenset({"C2", "C3", "C4", "C5", "C6", "O6"})

_HEXNAC_TO_OPENMM: dict[str, str] = {"C7": "C2N", "O7": "O2N", "C8": "CME"}
_SIALIC_TO_OPENMM: dict[str, str] = {"C10": "C5N", "O10": "O5N", "C11": "CME"}

GLYCAM_ACETYL_TO_OPENMM: dict[str, dict[str, str]] = {
    "NAG": dict(_HEXNAC_TO_OPENMM),
    "NDG": dict(_HEXNAC_TO_OPENMM),
    "NGA": dict(_HEXNAC_TO_OPENMM),
    "A2G": dict(_HEXNAC_TO_OPENMM),
    "SIA": dict(_SIALIC_TO_OPENMM),
    "SLB": dict(_SIALIC_TO_OPENMM),
}

GLYCAM_ACETYL_FROM_OPENMM: dict[str, dict[str, str]] = {
    ccd: {omm: pdb for pdb, omm in mapping.items()}
    for ccd, mapping in GLYCAM_ACETYL_TO_OPENMM.items()
}

GLYCAM_ALDOSE_LINKAGE_PREFIX: dict[tuple[str, ...], str] = {
    (): "0",
    ("O1",): "1",
    ("O2",): "2",
    ("O3",): "3",
    ("O4",): "4",
    ("O6",): "6",
    ("O2", "O3"): "Z",
    ("O2", "O4"): "Y",
    ("O2", "O6"): "X",
    ("O3", "O4"): "W",
    ("O3", "O6"): "V",
    ("O4", "O6"): "U",
    ("O2", "O3", "O4"): "T",
    ("O2", "O3", "O6"): "S",
    ("O2", "O4", "O6"): "R",
    ("O3", "O4", "O6"): "Q",
    ("O2", "O3", "O4", "O6"): "P",
}

# Verified directly against OpenMM amber14/GLYCAM_06j-1.xml (*SA / *SB templates).
GLYCAM_SIALIC_LINKAGE_PREFIX: dict[tuple[str, ...], str] = {
    (): "0",
    ("O4",): "4",
    ("O7",): "7",
    ("O8",): "8",
    ("O9",): "9",
    ("O4", "O7", "O8", "O9"): "A",
    ("O7", "O8", "O9"): "B",
    ("O4", "O8", "O9"): "C",
    ("O4", "O7", "O9"): "D",
    ("O4", "O7", "O8"): "E",
    ("O8", "O9"): "F",
    ("O7", "O9"): "G",
    ("O7", "O8"): "H",
    ("O4", "O9"): "I",
    ("O4", "O8"): "J",
    ("O4", "O7"): "K",
}

_HEXNAC_PREFIXES: frozenset[str] = frozenset({"0", "1", "3", "4", "6", "Q", "U", "V", "W"})
_HEXOSE_PREFIXES: frozenset[str] = frozenset(
    {"0", "1", "2", "3", "4", "6", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z"}
)
_FUCOSE_PREFIXES: frozenset[str] = frozenset({"0", "1", "2", "3", "4", "T", "W", "Y"})
_XYLOSE_PREFIXES: frozenset[str] = frozenset({"0", "1", "2", "3", "4", "T", "W", "Y", "Z"})
_SIALIC_PREFIXES: frozenset[str] = frozenset(
    {"0", "4", "7", "8", "9", "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K"}
)

_VALID_PREFIXES_BY_SUFFIX: dict[str, frozenset[str]] = {
    "YB": _HEXNAC_PREFIXES,
    "YA": _HEXNAC_PREFIXES,
    "VB": _HEXNAC_PREFIXES,
    "VA": _HEXNAC_PREFIXES,
    "MB": _HEXOSE_PREFIXES,
    "MA": _HEXOSE_PREFIXES,
    "LB": _HEXOSE_PREFIXES,
    "LA": _HEXOSE_PREFIXES,
    "GB": _HEXOSE_PREFIXES,
    "GA": _HEXOSE_PREFIXES,
    "fA": _FUCOSE_PREFIXES,
    "fB": _FUCOSE_PREFIXES,
    "XB": _XYLOSE_PREFIXES,
    "XA": _XYLOSE_PREFIXES,
    "SA": _SIALIC_PREFIXES,
    "SB": _SIALIC_PREFIXES,
}

# Core heavy atoms per CCD in PDB atom naming (excluding leaving O1 on aldoses / O2 on ketoses).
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

_GLYCOSYLATED_HOST_BASE: dict[str, str] = {
    "ASN": "NLN",
    "SER": "OLS",
    "THR": "OLT",
}

# Exact 57 1-atom ion templates present in OpenMM amber14/tip3pfb.xml.
# Mixed-case oxidation-state templates ("Ce" Ce4+, "Cr" Cr2+, "Sm" Sm2+) share uppercased
# residue names with "CE" (Ce3+), "CR" (Cr3+), and "SM" (Sm3+); uppercase PDB residue names
# map to the uppercase templates below, while exact-case lookup also recognizes the 3 variants.
AMBER_TIP3PFB_ION_TEMPLATE_NAMES: frozenset[str] = frozenset(
    {
        "AL",
        "Ag",
        "BA",
        "BR",
        "Be",
        "CA",
        "CD",
        "CE",
        "CL",
        "CO",
        "CR",
        "CS",
        "CU",
        "Ce",
        "Cr",
        "Dy",
        "EU",
        "EU3",
        "Er",
        "F",
        "FE",
        "FE2",
        "GD3",
        "HG",
        "Hf",
        "IN",
        "IOD",
        "K",
        "LA",
        "LI",
        "LU",
        "MG",
        "MN",
        "NA",
        "NI",
        "Nd",
        "PB",
        "PD",
        "PR",
        "PT",
        "Pu",
        "RB",
        "Ra",
        "SM",
        "SR",
        "Sm",
        "Sn",
        "TB",
        "Th",
        "Tl",
        "Tm",
        "U4+",
        "V2+",
        "Y",
        "YB2",
        "ZN",
        "Zr",
    }
)

_EXACT_CASE_ION_TEMPLATES: dict[tuple[str, str], str] = {
    ("Ce", "CE"): "Ce",
    ("Cr", "CR"): "Cr",
    ("Sm", "SM"): "Sm",
}

AMBER_TIP3PFB_ION_TEMPLATES: dict[tuple[str, str], str] = {
    ("AL", "AL"): "AL",
    ("AG", "AG"): "Ag",
    ("BA", "BA"): "BA",
    ("BR", "BR"): "BR",
    ("BE", "BE"): "Be",
    ("CA", "CA"): "CA",
    ("CD", "CD"): "CD",
    ("CE", "CE"): "CE",
    ("CL", "CL"): "CL",
    ("CO", "CO"): "CO",
    ("CR", "CR"): "CR",
    ("CS", "CS"): "CS",
    ("CU", "CU"): "CU",
    ("DY", "DY"): "Dy",
    ("EU", "EU"): "EU",
    ("EU3", "EU"): "EU3",
    ("ER", "ER"): "Er",
    ("F", "F"): "F",
    ("FE", "FE"): "FE",
    ("FE2", "FE"): "FE2",
    ("GD3", "GD"): "GD3",
    ("HG", "HG"): "HG",
    ("HF", "HF"): "Hf",
    ("IN", "IN"): "IN",
    ("IOD", "I"): "IOD",
    ("K", "K"): "K",
    ("LA", "LA"): "LA",
    ("LI", "LI"): "LI",
    ("LU", "LU"): "LU",
    ("MG", "MG"): "MG",
    ("MN", "MN"): "MN",
    ("NA", "NA"): "NA",
    ("NI", "NI"): "NI",
    ("ND", "ND"): "Nd",
    ("PB", "PB"): "PB",
    ("PD", "PD"): "PD",
    ("PR", "PR"): "PR",
    ("PT", "PT"): "PT",
    ("PU", "PU"): "Pu",
    ("RB", "RB"): "RB",
    ("RA", "RA"): "Ra",
    ("SM", "SM"): "SM",
    ("SR", "SR"): "SR",
    ("SN", "SN"): "Sn",
    ("TB", "TB"): "TB",
    ("TH", "TH"): "Th",
    ("TL", "TL"): "Tl",
    ("TM", "TM"): "Tm",
    ("U4+", "U"): "U4+",
    ("V2+", "V"): "V2+",
    ("Y", "Y"): "Y",
    ("YB2", "YB"): "YB2",
    ("ZN", "ZN"): "ZN",
    ("ZR", "ZR"): "Zr",
}

# Exact 17 monatomic ions supported end-to-end by both OpenMM (amber14/tip3pfb.xml) and tmol
# (13 built-in metal block types + 4 halide anions with automatic -1 formal charge).
TMOL_SUPPORTED_MONATOMIC_IONS: frozenset[str] = frozenset(
    {
        "CA",
        "CD",
        "CO",
        "CU",
        "FE",
        "FE2",
        "HG",
        "K",
        "MG",
        "MN",
        "NA",
        "NI",
        "ZN",
        "CL",
        "BR",
        "F",
        "IOD",
    }
)
_SUPPORTED_MONATOMIC_IONS_DISPLAY: str = ", ".join(sorted(TMOL_SUPPORTED_MONATOMIC_IONS))


@dataclass(frozen=True)
class _SugarPlan:
    template_name: str
    needs_roh: bool
    anomeric_carbon: str
    reducing_oxygen: str
    expected_heavy: frozenset[str]


@dataclass(frozen=True)
class OpenMMGlycamSetup:
    """Prepared OpenMM Topology, template/variant assignments, and block-level extraction metadata."""

    topology: Any
    positions: Any
    block_res_indices: tuple[tuple[int, ...], ...]
    block_omm_residues: list[list[Any]]
    variants: list[str | list[tuple[str, str]] | None]
    residue_templates: dict[Any, str]
    template_by_res_index: dict[int, str]
    reverse_acetyl_by_block: dict[int, dict[str, str]]
    roh_oxygen_restore_by_block: dict[int, str]
    glycam_sugar_blocks: frozenset[int]
    ion_blocks: frozenset[int]


def is_glycam_monosaccharide(res_name: str) -> bool:
    """Return True if ``res_name`` is one of the 16 supported GLYCAM_06j-1 CCD monosaccharides."""
    return res_name.strip().upper() in GLYCAM_CCD_SUFFIXES


def resolve_amber_ion_template(res_name: str, element: str) -> str | None:
    """Resolve an Amber tip3pfb.xml 1-atom ion template name from ``(res_name, element)``."""
    r_strip = res_name.strip()
    e_upper = element.strip().upper()
    exact = _EXACT_CASE_ION_TEMPLATES.get((r_strip, e_upper))
    if exact is not None:
        return exact
    return AMBER_TIP3PFB_ION_TEMPLATES.get((r_strip.upper(), e_upper))


def is_supported_amber_ion_block(prepared: PreparedComplex, block_idx: int) -> bool:
    """Return True if non-polymer ``block_idx`` is one of the 17 end-to-end supported ions."""
    if bool(prepared.is_polymer[block_idx]):
        return False
    spans = _residue_spans(prepared.atom_array)
    s, e = int(spans[block_idx]), int(spans[block_idx + 1])
    if e - s != 1:
        return False
    res_name = prepared.block_types[block_idx]
    elem = str(prepared.atom_array.element[s]).strip().upper()
    tmpl = resolve_amber_ion_template(res_name, elem)
    return tmpl is not None and tmpl in TMOL_SUPPORTED_MONATOMIC_IONS


def unanchored_active_sugar_blocks(
    prepared: PreparedComplex,
    active_region: frozenset[int],
) -> frozenset[int]:
    """Return non-covalent free carbohydrate blocks whose full component lies inside ``active_region``."""
    n_blocks = len(prepared.numbering_map)
    comp_by_block: dict[int, list[int]] = {}
    for comp in _glycosidic_components(prepared.covalent_links):
        for member in comp:
            comp_by_block[member] = comp

    target: set[int] = set()
    for b_idx in range(n_blocks):
        if bool(prepared.is_polymer[b_idx]) or not is_glycam_monosaccharide(
            prepared.block_types[b_idx]
        ):
            continue
        if b_idx not in active_region:
            continue
        comp = comp_by_block.get(b_idx)
        if comp is None:
            target.add(b_idx)
            continue
        if any(bool(prepared.is_polymer[m]) for m in comp):
            continue
        if all(m in active_region for m in comp):
            target.add(b_idx)
    return frozenset(target)


def _raise_unsupported_tmol_ions_error(
    prepared: PreparedComplex,
    unsupported_blocks: Sequence[int],
) -> None:
    labels = [
        f"{prepared.numbering_map.to_residue_id(b_idx).format()} ({prepared.block_types[b_idx]})"
        for b_idx in unsupported_blocks
    ]
    raise ValidationError(
        "Monatomic ion block(s) are not supported end-to-end by OpenMM MD + tmol scoring: "
        f"{', '.join(labels)}.",
        hint=(
            f"End-to-end OpenMM + tmol scoring supports the 17 monatomic metal/halide ions "
            f"({_SUPPORTED_MONATOMIC_IONS_DISPLAY}). Pass --hetatm-policy warn_and_strip to "
            "strip unsupported ions before scoring."
        ),
    )


def _raise_unmatched_small_molecules_error(
    prepared: PreparedComplex,
    unmatched_blocks: Sequence[int],
) -> None:
    labels = [
        f"{prepared.numbering_map.to_residue_id(b_idx).format()} ({prepared.block_types[b_idx]})"
        for b_idx in unmatched_blocks
    ]
    raise ValidationError(
        "OpenMM MD cannot parameterize unsupported non-polymer block(s): "
        f"{', '.join(labels)}.",
        hint=(
            "OpenMM MD natively supports GLYCAM_06j-1 carbohydrates and the 17 end-to-end "
            f"monatomic structural ions ({_SUPPORTED_MONATOMIC_IONS_DISPLAY}). For organic "
            "small-molecule ligands or cofactors, use --mode default or --mode fast "
            "(pure-tmol scoring), or pass --hetatm-policy warn_and_strip to strip unsupported HETATMs."
        ),
    )


def _register_small_molecule_templates(
    forcefield: Any,
    prepared: PreparedComplex,
    unmatched_blocks: Sequence[int],
) -> dict[Any, str]:
    """Extension seam for Issue #12 (openmmforcefields GAFF2/OpenFF small-molecule templates)."""
    _ = forcefield
    if not unmatched_blocks:
        return {}
    _raise_unmatched_small_molecules_error(prepared, unmatched_blocks)
    return {}  # pragma: no cover


def _collect_glycosidic_adjacencies(
    prepared: PreparedComplex,
) -> tuple[dict[int, list[str]], dict[int, list[str]]]:
    incoming_by_block: dict[int, list[str]] = {}
    outgoing_by_block: dict[int, list[str]] = {}
    for link in prepared.covalent_links:
        if link.link_type != "glycosidic":
            continue
        outgoing_by_block.setdefault(link.block_a, []).append(link.atom_a)
        incoming_by_block.setdefault(link.block_b, []).append(link.atom_b)
    return incoming_by_block, outgoing_by_block


def _resolve_sugar_plan(
    prepared: PreparedComplex,
    block_idx: int,
    actual_heavy: frozenset[str],
    incoming_atoms: Sequence[str],
    outgoing_atoms_raw: Sequence[str],
) -> _SugarPlan:
    res_name = prepared.block_types[block_idx]
    rid = prepared.numbering_map.to_residue_id(block_idx)
    suffix = GLYCAM_CCD_SUFFIXES[res_name]
    is_ketose = res_name in GLYCAM_KETOSE_RESNAMES
    anomeric_c = "C2" if is_ketose else "C1"
    reducing_o = "O2" if is_ketose else "O1"

    if len(incoming_atoms) > 1:
        raise ValidationError(
            f"GLYCAM monosaccharide {rid.format()} ({res_name}) has multiple incoming "
            f"glycosidic links ({len(incoming_atoms)}) at anomeric carbon {anomeric_c}.",
            hint="Inspect input geometry for overlapping covalent bonds around the anomeric carbon.",
        )

    outgoing_sorted = tuple(sorted(set(outgoing_atoms_raw)))
    if len(outgoing_sorted) != len(outgoing_atoms_raw):
        raise ValidationError(
            f"GLYCAM monosaccharide {rid.format()} ({res_name}) has duplicate outgoing "
            f"glycosidic links on the same donor oxygen ({sorted(outgoing_atoms_raw)}).",
            hint="Inspect input geometry for clashing sugars sharing one donor oxygen.",
        )

    has_incoming = len(incoming_atoms) > 0
    core_heavy = GLYCAM_REQUIRED_HEAVY_ATOMS[res_name]
    valid_prefixes = _VALID_PREFIXES_BY_SUFFIX[suffix]

    if is_ketose:
        prefix = GLYCAM_SIALIC_LINKAGE_PREFIX.get(outgoing_sorted)
        if prefix is None or prefix not in valid_prefixes:
            raise ValidationError(
                f"Unsupported glycosidic linkage pattern {outgoing_sorted} on "
                f"{rid.format()} ({res_name}) in GLYCAM_06j-1.",
                hint=(
                    "Use --mode default or --mode fast for pure-tmol scoring, or "
                    "--hetatm-policy warn_and_strip to strip unsupported glycans."
                ),
            )
        tmpl_name = f"{prefix}{suffix}"
        needs_roh = not has_incoming
        if needs_roh and reducing_o not in actual_heavy:
            raise ValidationError(
                f"Unlinked GLYCAM monosaccharide {rid.format()} ({res_name}) has a "
                f"broken/unattached anomeric carbon {anomeric_c}: missing free reducing "
                f"hydroxyl oxygen {reducing_o}.",
                hint=(
                    "Verify the glycosidic bond geometry (within 1.85 A of its donor atom) "
                    "or restore the free reducing O2 atom, or pass --hetatm-policy warn_and_strip."
                ),
            )
        expected_heavy = core_heavy | ({reducing_o} if needs_roh else frozenset())
    else:
        if not has_incoming and outgoing_sorted == ("O1",):
            prefix = "1"
            tmpl_name = f"1{suffix}"
            needs_roh = False
            expected_heavy = core_heavy | frozenset({"O1"})
        else:
            if "O1" in outgoing_sorted:
                raise ValidationError(
                    f"Unsupported glycosidic linkage pattern {outgoing_sorted} on "
                    f"{rid.format()} ({res_name}) in GLYCAM_06j-1.",
                    hint=(
                        "Use --mode default or --mode fast for pure-tmol scoring, or "
                        "--hetatm-policy warn_and_strip to strip unsupported glycans."
                    ),
                )
            prefix = GLYCAM_ALDOSE_LINKAGE_PREFIX.get(outgoing_sorted)
            if prefix is None or prefix not in valid_prefixes:
                raise ValidationError(
                    f"Unsupported glycosidic linkage pattern {outgoing_sorted} on "
                    f"{rid.format()} ({res_name}) in GLYCAM_06j-1.",
                    hint=(
                        "Use --mode default or --mode fast for pure-tmol scoring, or "
                        "--hetatm-policy warn_and_strip to strip unsupported glycans."
                    ),
                )
            tmpl_name = f"{prefix}{suffix}"
            needs_roh = not has_incoming
            if needs_roh and reducing_o not in actual_heavy:
                raise ValidationError(
                    f"Unlinked GLYCAM monosaccharide {rid.format()} ({res_name}) has a "
                    f"broken/unattached anomeric carbon {anomeric_c}: missing free reducing "
                    f"hydroxyl oxygen {reducing_o}.",
                    hint=(
                        "Verify the glycosidic bond geometry (within 1.85 A of its donor atom) "
                        "or restore the free reducing O1 atom, or pass --hetatm-policy warn_and_strip."
                    ),
                )
            expected_heavy = core_heavy | ({reducing_o} if needs_roh else frozenset())

    missing_heavy = sorted(expected_heavy - actual_heavy)
    if missing_heavy:
        raise ValidationError(
            f"Truncated GLYCAM monosaccharide {rid.format()} ({res_name}) is missing "
            f"required heavy atom(s) for template {tmpl_name}: {', '.join(missing_heavy)}.",
            hint=(
                "Rebuild missing carbohydrate atoms before OpenMM MD, use --mode default or "
                "--mode fast, or pass --hetatm-policy warn_and_strip."
            ),
        )

    extra_heavy = sorted(actual_heavy - expected_heavy)
    if extra_heavy:
        raise ValidationError(
            f"GLYCAM monosaccharide {rid.format()} ({res_name}) contains unexpected extra "
            f"heavy atom(s) not in template {tmpl_name}: {', '.join(extra_heavy)}.",
            hint=(
                "For modified carbohydrates outside GLYCAM_06j-1, use --mode default or "
                "--mode fast, or pass --hetatm-policy warn_and_strip."
            ),
        )

    return _SugarPlan(
        template_name=tmpl_name,
        needs_roh=needs_roh,
        anomeric_carbon=anomeric_c,
        reducing_oxygen=reducing_o,
        expected_heavy=expected_heavy,
    )


def _validate_glycosylated_hosts(
    prepared: PreparedComplex,
    outgoing_by_block: dict[int, list[str]],
) -> None:
    n_blocks = len(prepared.numbering_map)
    chains = [prepared.numbering_map.to_residue_id(b).chain for b in range(n_blocks)]
    for b_idx, donor_atoms in outgoing_by_block.items():
        if not bool(prepared.is_polymer[b_idx]):
            continue
        rid = prepared.numbering_map.to_residue_id(b_idx)
        res_name = prepared.block_types[b_idx]
        if res_name not in _GLYCOSYLATED_HOST_BASE:
            raise ValidationError(
                f"Glycosylated polymer residue {rid.format()} ({res_name}) is not supported "
                "by GLYCAM_06j-1 (expected ASN, SER, or THR).",
                hint=(
                    "Use --mode default or --mode fast for pure-tmol scoring, or "
                    "--hetatm-policy warn_and_strip."
                ),
            )
        if len(donor_atoms) > 1:
            raise ValidationError(
                f"Glycosylated polymer residue {rid.format()} ({res_name}) has multiple "
                f"outgoing glycosidic links ({len(donor_atoms)}); GLYCAM_06j-1 supports at most one.",
                hint="Inspect input geometry for clashing sugars near the glycosylation site.",
            )
        has_prev = (
            b_idx > 0
            and bool(prepared.is_polymer[b_idx - 1])
            and chains[b_idx - 1] == chains[b_idx]
        )
        has_next = (
            b_idx + 1 < n_blocks
            and bool(prepared.is_polymer[b_idx + 1])
            and chains[b_idx + 1] == chains[b_idx]
        )
        if not has_prev and not has_next:
            raise ValidationError(
                f"Glycosylated polymer residue {rid.format()} ({res_name}) forms a 1-residue "
                "peptide chain; GLYCAM_06j-1 requires glycosylated host peptides of length >= 2.",
                hint=(
                    "Include flanking polymer residues in the structure/crop, use --mode default "
                    "or --mode fast, or pass --hetatm-policy warn_and_strip."
                ),
            )


def validate_openmm_nonpolymers(prepared: PreparedComplex) -> None:
    """Pure-Python (<1 ms, zero OpenMM imports) preflight for OpenMM MD non-polymers & glycans."""
    has_nonpolymers = not bool(np.all(prepared.is_polymer))
    has_glycosidic = any(link.link_type == "glycosidic" for link in prepared.covalent_links)
    if not has_nonpolymers and not has_glycosidic:
        return

    incoming_by_block, outgoing_by_block = _collect_glycosidic_adjacencies(prepared)
    _validate_glycosylated_hosts(prepared, outgoing_by_block)

    spans = _residue_spans(prepared.atom_array)
    heavy = _heavy_atom_mask(prepared.atom_array)
    n_blocks = len(prepared.numbering_map)
    unsupported_ion_blocks: list[int] = []
    unmatched_blocks: list[int] = []

    for b_idx in range(n_blocks):
        if bool(prepared.is_polymer[b_idx]):
            continue
        res_name = prepared.block_types[b_idx]
        s, e = int(spans[b_idx]), int(spans[b_idx + 1])

        if is_glycam_monosaccharide(res_name):
            heavy_names = frozenset(
                str(name).strip() for name in prepared.atom_array.atom_name[s:e][heavy[s:e]]
            )
            _resolve_sugar_plan(
                prepared,
                b_idx,
                heavy_names,
                incoming_by_block.get(b_idx, ()),
                outgoing_by_block.get(b_idx, ()),
            )
            continue

        if e - s == 1:
            elem = str(prepared.atom_array.element[s]).strip().upper()
            ion_tmpl = resolve_amber_ion_template(res_name, elem)
            if ion_tmpl is not None:
                if ion_tmpl in TMOL_SUPPORTED_MONATOMIC_IONS:
                    continue
                unsupported_ion_blocks.append(b_idx)
                continue

        unmatched_blocks.append(b_idx)

    if unsupported_ion_blocks:
        _raise_unsupported_tmol_ions_error(prepared, unsupported_ion_blocks)
    if unmatched_blocks:
        _raise_unmatched_small_molecules_error(prepared, unmatched_blocks)


def _extract_template_hydrogens(forcefield: Any, tmpl_name: str) -> list[tuple[str, str]]:
    """Extract ``[(h_name, parent_heavy_name), ...]`` pairs from an OpenMM ForceField template."""
    tmpl = forcefield._templates[tmpl_name]
    pairs: list[tuple[str, str]] = []
    for i, j in tmpl.bonds:
        ai, aj = tmpl.atoms[i], tmpl.atoms[j]
        ei = ai.element.symbol if ai.element is not None else ""
        ej = aj.element.symbol if aj.element is not None else ""
        if ei == "H" and ej != "H":
            pairs.append((ai.name, aj.name))
        elif ej == "H" and ei != "H":
            pairs.append((aj.name, ai.name))
    return pairs


def _require_template(forcefield: Any, tmpl_name: str, context_label: str) -> Any:
    tmpl = forcefield._templates.get(tmpl_name)
    if tmpl is None:
        raise ValidationError(
            f"OpenMM ForceField is missing expected template '{tmpl_name}' for {context_label}.",
            hint="Verify amber14/GLYCAM_06j-1.xml and amber14/tip3pfb.xml are loaded.",
        )
    return tmpl


def prepare_openmm_glycam_and_ions(
    prepared: PreparedComplex,
    forcefield: Any,
    fixer_topology: Any,
    fixer_positions: Any,
) -> OpenMMGlycamSetup:
    """Prepare OpenMM Topology, positions, variants, and residueTemplates for glycans & ions."""
    from openmm import app
    from openmm import unit as openmm_unit

    unit_mod: Any = openmm_unit

    n_blocks = len(prepared.numbering_map)
    orig_residues = list(fixer_topology.residues())
    if len(orig_residues) != n_blocks:
        raise RuntimeError(
            f"PDBFixer residue count ({len(orig_residues)}) does not match "
            f"prepared.numbering_map ({n_blocks})."
        )

    incoming_by_block, outgoing_by_block = _collect_glycosidic_adjacencies(prepared)
    _validate_glycosylated_hosts(prepared, outgoing_by_block)

    # Precompute polymer neighbor connectivity on fixer_topology for N/C-terminal host variants.
    bonded_neighbors: dict[int, list[Any]] = {}
    for atom_a, atom_b in fixer_topology.bonds():
        bonded_neighbors.setdefault(atom_a.index, []).append(atom_b)
        bonded_neighbors.setdefault(atom_b.index, []).append(atom_a)

    pos_nm = fixer_positions.value_in_unit(unit_mod.nanometer)

    new_topology = app.Topology()
    box_vectors = fixer_topology.getPeriodicBoxVectors()
    if box_vectors is not None:
        new_topology.setPeriodicBoxVectors(box_vectors)
    new_positions_nm: list[Any] = []

    old_to_new_atom: dict[Any, Any] = {}
    block_res_indices: list[tuple[int, ...]] = []
    block_omm_residues: list[list[Any]] = []
    primary_atoms_by_block: list[dict[str, Any]] = []
    variants: list[str | list[tuple[str, str]] | None] = []
    residue_templates: dict[Any, str] = {}
    template_by_res_index: dict[int, str] = {}
    reverse_acetyl_by_block: dict[int, dict[str, str]] = {}
    roh_oxygen_restore_by_block: dict[int, str] = {}
    glycam_sugar_blocks: set[int] = set()
    ion_blocks: set[int] = set()
    unsupported_ion_blocks: list[int] = []
    unmatched_blocks: list[int] = []
    prepared_spans: np.ndarray | None = None

    added_bonds: set[tuple[int, int]] = set()
    roh_bonds_to_add: list[tuple[Any, Any]] = []

    def _add_bond_once(atom_a: Any, atom_b: Any) -> None:
        key = (atom_a.index, atom_b.index) if atom_a.index < atom_b.index else (atom_b.index, atom_a.index)
        if key not in added_bonds:
            added_bonds.add(key)
            new_topology.addBond(atom_a, atom_b)

    for chain in fixer_topology.chains():
        new_chain = new_topology.addChain(chain.id)
        for orig_res in chain.residues():
            b_idx = orig_res.index
            res_name = prepared.block_types[b_idx]
            rid = prepared.numbering_map.to_residue_id(b_idx)
            is_poly = bool(prepared.is_polymer[b_idx])

            new_res = new_topology.addResidue(
                orig_res.name, new_chain, orig_res.id, orig_res.insertionCode
            )
            res_atoms_by_name: dict[str, Any] = {}

            if not is_poly and is_glycam_monosaccharide(res_name):
                glycam_sugar_blocks.add(b_idx)
                orig_heavy_atoms = [
                    atom
                    for atom in orig_res.atoms()
                    if atom.element is None or atom.element.symbol != "H"
                ]
                actual_heavy = frozenset(atom.name.strip() for atom in orig_heavy_atoms)
                plan = _resolve_sugar_plan(
                    prepared,
                    b_idx,
                    actual_heavy,
                    incoming_by_block.get(b_idx, ()),
                    outgoing_by_block.get(b_idx, ()),
                )
                tmpl = _require_template(forcefield, plan.template_name, f"{rid.format()} ({res_name})")
                to_omm = GLYCAM_ACETYL_TO_OPENMM.get(res_name, {})
                if to_omm:
                    reverse_acetyl_by_block[b_idx] = dict(GLYCAM_ACETYL_FROM_OPENMM[res_name])

                roh_o_orig: Any | None = None
                for atom in orig_heavy_atoms:
                    aname = atom.name.strip()
                    if plan.needs_roh and aname == plan.reducing_oxygen:
                        roh_o_orig = atom
                        continue
                    mapped_name = to_omm.get(aname, aname)
                    new_atom = new_topology.addAtom(mapped_name, atom.element, new_res)
                    old_to_new_atom[atom] = new_atom
                    res_atoms_by_name[mapped_name] = new_atom
                    new_positions_nm.append(pos_nm[atom.index])

                # Add intra-residue heavy-atom bonds from GLYCAM template.
                for i, j in tmpl.bonds:
                    ai, aj = tmpl.atoms[i], tmpl.atoms[j]
                    if (
                        ai.element is not None
                        and ai.element.symbol != "H"
                        and aj.element is not None
                        and aj.element.symbol != "H"
                    ):
                        _add_bond_once(res_atoms_by_name[ai.name], res_atoms_by_name[aj.name])

                residue_templates[new_res] = plan.template_name
                template_by_res_index[new_res.index] = plan.template_name
                variants.append(_extract_template_hydrogens(forcefield, plan.template_name))

                if plan.needs_roh:
                    assert roh_o_orig is not None
                    _require_template(forcefield, "ROH", f"{rid.format()} ({res_name}) ROH cap")
                    roh_res = new_topology.addResidue(
                        "ROH", new_chain, orig_res.id, orig_res.insertionCode
                    )
                    roh_o_elem = (
                        roh_o_orig.element if roh_o_orig.element is not None else app.element.oxygen
                    )
                    roh_o_atom = new_topology.addAtom("O1", roh_o_elem, roh_res)
                    old_to_new_atom[roh_o_orig] = roh_o_atom
                    new_positions_nm.append(pos_nm[roh_o_orig.index])
                    roh_bonds_to_add.append((res_atoms_by_name[plan.anomeric_carbon], roh_o_atom))

                    residue_templates[roh_res] = "ROH"
                    template_by_res_index[roh_res.index] = "ROH"
                    variants.append(_extract_template_hydrogens(forcefield, "ROH"))
                    roh_oxygen_restore_by_block[b_idx] = plan.reducing_oxygen

                    block_res_indices.append((new_res.index, roh_res.index))
                    block_omm_residues.append([new_res, roh_res])
                else:
                    block_res_indices.append((new_res.index,))
                    block_omm_residues.append([new_res])

                primary_atoms_by_block.append(res_atoms_by_name)
                continue

            # Copy atoms verbatim for polymers, monatomic ions, and unmatched non-polymers.
            for atom in orig_res.atoms():
                new_atom = new_topology.addAtom(atom.name, atom.element, new_res)
                old_to_new_atom[atom] = new_atom
                res_atoms_by_name[atom.name.strip()] = new_atom
                new_positions_nm.append(pos_nm[atom.index])

            block_res_indices.append((new_res.index,))
            block_omm_residues.append([new_res])
            primary_atoms_by_block.append(res_atoms_by_name)

            if is_poly:
                if b_idx in outgoing_by_block:
                    base_host = _GLYCOSYLATED_HOST_BASE[res_name]
                    n_atom = next((a for a in orig_res.atoms() if a.name.strip() == "N"), None)
                    c_atom = next((a for a in orig_res.atoms() if a.name.strip() == "C"), None)
                    has_prev_bond = n_atom is not None and any(
                        nbr.residue != orig_res for nbr in bonded_neighbors.get(n_atom.index, ())
                    )
                    has_next_bond = c_atom is not None and any(
                        nbr.residue != orig_res for nbr in bonded_neighbors.get(c_atom.index, ())
                    )
                    if not has_prev_bond and not has_next_bond:
                        raise ValidationError(
                            f"Glycosylated polymer residue {rid.format()} ({res_name}) forms a "
                            "1-residue peptide chain in OpenMM topology; GLYCAM_06j-1 requires "
                            "host peptides of length >= 2.",
                            hint=(
                                "Include flanking polymer residues in the structure/crop, use "
                                "--mode default or --mode fast, or pass --hetatm-policy warn_and_strip."
                            ),
                        )
                    if not has_prev_bond:
                        host_tmpl = f"N{base_host}"
                    elif not has_next_bond:
                        host_tmpl = f"C{base_host}"
                    else:
                        host_tmpl = base_host
                    _require_template(forcefield, host_tmpl, f"{rid.format()} ({res_name})")
                    residue_templates[new_res] = host_tmpl
                    template_by_res_index[new_res.index] = host_tmpl
                    variants.append(_extract_template_hydrogens(forcefield, host_tmpl))
                else:
                    variants.append(None)
                continue

            # Non-polymer, non-GLYCAM block: check end-to-end supported Amber monatomic ions.
            orig_atoms = list(orig_res.atoms())
            if len(orig_atoms) == 1:
                if orig_atoms[0].element is not None:
                    elem_sym = orig_atoms[0].element.symbol
                else:
                    if prepared_spans is None:
                        prepared_spans = _residue_spans(prepared.atom_array)
                    elem_sym = str(prepared.atom_array.element[int(prepared_spans[b_idx])]).strip()
                ion_tmpl = resolve_amber_ion_template(res_name, elem_sym)
                if ion_tmpl is not None:
                    if ion_tmpl not in TMOL_SUPPORTED_MONATOMIC_IONS:
                        unsupported_ion_blocks.append(b_idx)
                        variants.append(None)
                        continue
                    tmpl = _require_template(
                        forcefield, ion_tmpl, f"{rid.format()} ({res_name})"
                    )
                    if orig_atoms[0].element is None:
                        old_to_new_atom[orig_atoms[0]].element = tmpl.atoms[0].element
                    ion_blocks.add(b_idx)
                    residue_templates[new_res] = ion_tmpl
                    template_by_res_index[new_res.index] = ion_tmpl
                    variants.append(None)
                    continue

            unmatched_blocks.append(b_idx)
            variants.append(None)

    if unsupported_ion_blocks:
        _raise_unsupported_tmol_ions_error(prepared, unsupported_ion_blocks)
    if unmatched_blocks:
        extra_templates = _register_small_molecule_templates(
            forcefield, prepared, unmatched_blocks
        )
        for res_obj, tmpl_name in extra_templates.items():
            residue_templates[res_obj] = tmpl_name
            template_by_res_index[res_obj.index] = tmpl_name

    # Preserve existing topology bonds outside GLYCAM intra-sugar bonds (which came from templates).
    for atom_a, atom_b in fixer_topology.bonds():
        if atom_a not in old_to_new_atom or atom_b not in old_to_new_atom:
            continue
        if atom_a.residue == atom_b.residue and atom_a.residue.index in glycam_sugar_blocks:
            continue
        _add_bond_once(old_to_new_atom[atom_a], old_to_new_atom[atom_b])

    # Add ephemeral ROH anomeric bonds (C1-O1 or C2-O1).
    for anomeric_atom, roh_o_atom in roh_bonds_to_add:
        _add_bond_once(anomeric_atom, roh_o_atom)

    # Add inter-residue glycosidic and disulfide links from prepared.covalent_links.
    for link in prepared.covalent_links:
        if link.link_type not in {"glycosidic", "disulfide"}:
            continue
        atoms_a = primary_atoms_by_block[link.block_a]
        atoms_b = primary_atoms_by_block[link.block_b]
        to_omm_a = GLYCAM_ACETYL_TO_OPENMM.get(prepared.block_types[link.block_a], {})
        to_omm_b = GLYCAM_ACETYL_TO_OPENMM.get(prepared.block_types[link.block_b], {})
        name_a = to_omm_a.get(link.atom_a, link.atom_a)
        name_b = to_omm_b.get(link.atom_b, link.atom_b)
        if name_a not in atoms_a and name_a == "OG" and "OG1" in atoms_a:
            name_a = "OG1"
        if name_a in atoms_a and name_b in atoms_b:
            _add_bond_once(atoms_a[name_a], atoms_b[name_b])
        elif link.link_type == "glycosidic":
            rid_a = prepared.numbering_map.to_residue_id(link.block_a).format()
            rid_b = prepared.numbering_map.to_residue_id(link.block_b).format()
            missing_parts: list[str] = []
            if name_a not in atoms_a:
                missing_parts.append(f"{rid_a}.{name_a}")
            if name_b not in atoms_b:
                missing_parts.append(f"{rid_b}.{name_b}")
            raise ValidationError(
                f"Glycosidic link {rid_a}.{link.atom_a} -> {rid_b}.{link.atom_b} is missing "
                f"endpoint atom(s) in OpenMM topology: {', '.join(missing_parts)}.",
                hint=(
                    "Verify carbohydrate and host-residue atom names in the input structure, "
                    "use --mode default or --mode fast, or pass --hetatm-policy warn_and_strip."
                ),
            )

    return OpenMMGlycamSetup(
        topology=new_topology,
        positions=unit_mod.Quantity(new_positions_nm, unit_mod.nanometer),
        block_res_indices=tuple(block_res_indices),
        block_omm_residues=block_omm_residues,
        variants=variants,
        residue_templates=residue_templates,
        template_by_res_index=template_by_res_index,
        reverse_acetyl_by_block=reverse_acetyl_by_block,
        roh_oxygen_restore_by_block=roh_oxygen_restore_by_block,
        glycam_sugar_blocks=frozenset(glycam_sugar_blocks),
        ion_blocks=frozenset(ion_blocks),
    )


__all__ = [
    "AMBER_TIP3PFB_ION_TEMPLATES",
    "AMBER_TIP3PFB_ION_TEMPLATE_NAMES",
    "GLYCAM_ACETYL_FROM_OPENMM",
    "GLYCAM_ACETYL_TO_OPENMM",
    "GLYCAM_ALDOSE_LINKAGE_PREFIX",
    "GLYCAM_CCD_SUFFIXES",
    "GLYCAM_KETOSE_RESNAMES",
    "GLYCAM_REQUIRED_HEAVY_ATOMS",
    "GLYCAM_RING_ATOMS_ALDOSE",
    "GLYCAM_RING_ATOMS_KETOSE",
    "GLYCAM_SIALIC_LINKAGE_PREFIX",
    "TMOL_SUPPORTED_MONATOMIC_IONS",
    "OpenMMGlycamSetup",
    "_register_small_molecule_templates",
    "is_glycam_monosaccharide",
    "is_supported_amber_ion_block",
    "prepare_openmm_glycam_and_ions",
    "resolve_amber_ion_template",
    "unanchored_active_sugar_blocks",
    "validate_openmm_nonpolymers",
]
