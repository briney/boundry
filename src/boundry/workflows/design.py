"""Antibody designable-position selection, sequence-liability filtering, and lossless lead PDB materialization."""

from __future__ import annotations

import math
import os
import re
import tempfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Literal

import biotite.structure as struc
import numpy as np
import tmol
import torch
from biotite.structure.error import BadStructureError
from biotite.structure.io import pdbx
from biotite.structure.io.pdb import PDBFile

from boundry.core.errors import InterfaceChainBreakError, ValidationError
from boundry.core.prep import (
    PreparedComplex,
    _heavy_atom_mask,
    _min_pairwise_distance,
    _residue_spans,
    validate_mutation_set,
)
from boundry.core.types import AA_1TO3, Mutation, MutationSet, ResidueId
from boundry.scoring.phase2 import (
    Phase2Config,
    _build_block_type_metadata,
    _build_packer_task_for_chunk,
    _coerce_device,
    _effective_shell_phase2_config,
    _extract_ca_anchors,
    _map_pose_atoms_to_blocks,
    _minimize_pose_stack_restrained,
    _pack_poses_deterministically,
    _pose_ca_atom_indices,
    _score_function_for_pbt,
    build_pose_stack_from_prepared,
    validate_phase2_mutation_targets,
)
from boundry.scoring.restraints import CaPairRestraints
from boundry.scoring.shell import resolve_shell

STANDARD_AMINO_ACIDS_3: tuple[str, ...] = tuple(sorted(AA_1TO3.values()))
_STANDARD_AA_SET: frozenset[str] = frozenset(STANDARD_AMINO_ACIDS_3)

LeadMaterializationMode = Literal["parent_backbone_relax", "medoid_frame"]

_VALID_LEAD_MODES: frozenset[str] = frozenset(("parent_backbone_relax", "medoid_frame"))
_VALID_PARTNERS: frozenset[str] = frozenset(("paratope", "interface"))
_RESIDUE_ID_RE = re.compile(r"^([^:]+):(-?\d+)([A-Za-z]?)$")

_HELIX_PHI_MIN_DEG: float = -100.0
_HELIX_PHI_MAX_DEG: float = -30.0
_HELIX_PSI_MIN_DEG: float = -70.0
_HELIX_PSI_MAX_DEG: float = -10.0


@dataclass(frozen=True)
class LiabilityFilterConfig:
    """Boolean switches controlling emergent sequence-liability filtering."""

    exclude_unpaired_cys: bool = True
    exclude_n_glycan_motif: bool = True
    exclude_pro_in_helix: bool = False

    def __post_init__(self) -> None:
        for field_name in (
            "exclude_unpaired_cys",
            "exclude_n_glycan_motif",
            "exclude_pro_in_helix",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, bool):
                raise TypeError(
                    f"{field_name} must be a bool, got {type(value).__name__}."
                )


_DEFAULT_LIABILITY_CONFIG = LiabilityFilterConfig()


def _validate_positive_radius(value: float, name: str, *, hint: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
        raise ValidationError(
            f"{name} must be a finite positive number, got {value!r}.",
            hint=hint,
        )
    fval = float(value)
    if fval <= 0.0:
        raise ValidationError(
            f"{name} must be positive, got {fval!r}.",
            hint=hint,
        )
    return fval


def _block_heavy_coords(
    atom_array: struc.AtomArray,
    spans: np.ndarray,
    heavy_mask: np.ndarray,
    block_idx: int,
) -> np.ndarray:
    start, stop = int(spans[block_idx]), int(spans[block_idx + 1])
    block_heavy = heavy_mask[start:stop]
    if np.any(block_heavy):
        return np.asarray(atom_array.coord[start:stop][block_heavy], dtype=np.float64)
    return np.asarray(atom_array.coord[start:stop], dtype=np.float64)


def _partner_heavy_coords_and_blocks(
    prepared: PreparedComplex,
    block_indices: frozenset[int],
    spans: np.ndarray,
    heavy_mask: np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor]:
    coords_chunks: list[np.ndarray] = []
    block_chunks: list[np.ndarray] = []
    atom_array = prepared.atom_array

    for b_idx in sorted(block_indices):
        coords = _block_heavy_coords(atom_array, spans, heavy_mask, b_idx)
        if coords.shape[0] == 0:
            continue
        coords_chunks.append(coords)
        block_chunks.append(np.full((coords.shape[0],), b_idx, dtype=np.int64))

    if not coords_chunks:
        return (
            torch.empty((0, 3), dtype=torch.float64),
            torch.empty((0,), dtype=torch.long),
        )
    return (
        torch.as_tensor(np.vstack(coords_chunks), dtype=torch.float64),
        torch.as_tensor(np.concatenate(block_chunks), dtype=torch.long),
    )


def _contiguous_polymer_segments(prepared: PreparedComplex) -> list[list[int]]:
    """Split polymer blocks into unbroken single-chain contiguous index runs."""
    segments: list[list[int]] = []
    current: list[int] = []
    prev_chain: str | None = None

    for b_idx in range(len(prepared.numbering_map)):
        if not bool(prepared.is_polymer[b_idx]):
            if current:
                segments.append(current)
                current = []
                prev_chain = None
            continue

        chain = prepared.numbering_map.to_residue_id(b_idx).chain
        if current and (
            chain != prev_chain or (b_idx - 1) in prepared.chain_break_after_indices
        ):
            segments.append(current)
            current = [b_idx]
        else:
            current.append(b_idx)
        prev_chain = chain

    if current:
        segments.append(current)
    return segments


def _find_n_glycan_sequons(
    block_types: Sequence[str],
    segments: Sequence[Sequence[int]],
) -> set[tuple[int, int, int]]:
    """Return all (b0, b1, b2) N-X-[S/T] (X != PRO) sequon triples within unbroken segments."""
    sequons: set[tuple[int, int, int]] = set()
    for seg in segments:
        for pos in range(len(seg) - 2):
            b0, b1, b2 = seg[pos], seg[pos + 1], seg[pos + 2]
            if (
                block_types[b0] == "ASN"
                and block_types[b1] != "PRO"
                and block_types[b2] in ("SER", "THR")
            ):
                sequons.add((b0, b1, b2))
    return sequons


def parse_residue_id(spec: ResidueId | str) -> ResidueId:
    """Parse '<chain>:<resseq>[<icode>]' into a lossless ResidueId."""
    if isinstance(spec, ResidueId):
        if not spec.chain:
            raise ValidationError(
                "ResidueId chain cannot be empty.",
                hint="Provide a non-empty chain identifier such as 'H:100A'.",
            )
        return spec
    if not isinstance(spec, str):
        raise TypeError(
            f"spec must be a ResidueId or str, got {type(spec).__name__}."
        )

    cleaned = spec.strip()
    match = _RESIDUE_ID_RE.fullmatch(cleaned)
    if match is None:
        raise ValidationError(
            f"Invalid residue identifier '{spec}'.",
            hint="Use '<chain>:<resseq>[<icode>]', e.g. 'H:100A', 'H:100a', or 'H:-2'.",
        )
    chain_raw, resseq_raw, icode = match.groups()
    chain = chain_raw.strip()
    if not chain or any(ch.isspace() for ch in chain):
        raise ValidationError(
            f"Invalid chain identifier in residue specification '{spec}'.",
            hint="Use '<chain>:<resseq>[<icode>]' with a non-empty, whitespace-free chain ID.",
        )
    return ResidueId(chain=chain, resseq=int(resseq_raw), icode=icode)


def normalize_allowed_amino_acids(amino_acids: Sequence[str]) -> tuple[str, ...]:
    """Normalize 1-letter or 3-letter canonical AA tokens into a sorted 3-letter tuple."""
    if isinstance(amino_acids, (str, bytes)):
        raise ValidationError(
            "amino_acids must be a sequence of 1-letter or 3-letter amino-acid tokens, not a bare string.",
            hint="Pass a sequence such as ('A', 'W', 'TYR') instead of a single string.",
        )
    if not isinstance(amino_acids, Iterable):
        raise TypeError(
            f"amino_acids must be a sequence of str, got {type(amino_acids).__name__}."
        )

    resolved: set[str] = set()
    for token in amino_acids:
        if not isinstance(token, str):
            raise TypeError(
                f"amino_acids entries must be str, got {type(token).__name__}."
            )
        cleaned = token.strip().upper()
        if len(cleaned) == 1 and cleaned in AA_1TO3:
            resolved.add(AA_1TO3[cleaned])
        elif len(cleaned) == 3 and cleaned in _STANDARD_AA_SET:
            resolved.add(cleaned)
        else:
            raise ValidationError(
                f"Unsupported canonical amino-acid token {token!r}.",
                hint=(
                    "Use canonical 1-letter (ACDEFGHIKLMNPQRSTVWY) or 3-letter "
                    "standard amino-acid codes."
                ),
            )

    if not resolved:
        raise ValidationError(
            "amino_acids must contain at least one canonical amino acid.",
            hint="Provide at least one standard amino acid such as ('ALA',) or STANDARD_AMINO_ACIDS_3.",
        )
    return tuple(sorted(resolved))


def resolve_designable_positions(
    prepared: PreparedComplex,
    *,
    explicit_positions: Sequence[ResidueId | str] | None = None,
    partner: Literal["paratope", "interface"] = "paratope",
    design_radius_angstrom: float = 6.0,
    shell_radius_angstrom: float = 8.0,
    allow_interface_breaks: bool = False,
) -> tuple[ResidueId, ...]:
    """Resolve designable antibody/interface positions with covalent and break filtering."""
    if not isinstance(prepared, PreparedComplex):
        raise TypeError(
            f"prepared must be a PreparedComplex, got {type(prepared).__name__}."
        )
    if partner not in _VALID_PARTNERS:
        raise ValidationError(
            f"Unsupported partner selection '{partner}'.",
            hint="Choose 'paratope' or 'interface'.",
        )
    design_radius = _validate_positive_radius(
        design_radius_angstrom,
        "design_radius_angstrom",
        hint="Use a positive distance cutoff in Angstroms (default 6.0).",
    )
    shell_radius = _validate_positive_radius(
        shell_radius_angstrom,
        "shell_radius_angstrom",
        hint="Use a positive shell radius in Angstroms (default 8.0).",
    )
    if not isinstance(allow_interface_breaks, bool):
        raise TypeError(
            f"allow_interface_breaks must be a bool, got {type(allow_interface_breaks).__name__}."
        )

    disulfide_blocks = {
        b_idx
        for link in prepared.covalent_links
        if link.link_type == "disulfide"
        for b_idx in (link.block_a, link.block_b)
    }
    glycosidic_blocks = {
        b_idx
        for link in prepared.covalent_links
        if link.link_type == "glycosidic"
        for b_idx in (link.block_a, link.block_b)
    }
    other_covalent_blocks = {
        b_idx
        for link in prepared.covalent_links
        if link.link_type not in ("disulfide", "glycosidic")
        for b_idx in (link.block_a, link.block_b)
    }
    excluded_covalent = disulfide_blocks | glycosidic_blocks | other_covalent_blocks

    spans = _residue_spans(prepared.atom_array)
    heavy_mask = _heavy_atom_mask(prepared.atom_array)

    break_flanks: list[tuple[int, np.ndarray]] = []
    if not allow_interface_breaks and prepared.chain_break_after_indices:
        for break_idx in sorted(prepared.chain_break_after_indices):
            flank_a = _block_heavy_coords(prepared.atom_array, spans, heavy_mask, break_idx)
            flank_b = _block_heavy_coords(prepared.atom_array, spans, heavy_mask, break_idx + 1)
            break_flanks.append((break_idx, np.vstack([flank_a, flank_b])))

    if explicit_positions is not None:
        if isinstance(explicit_positions, (str, bytes)):
            raise ValidationError(
                "explicit_positions must be a sequence of ResidueId or str, not a bare string.",
                hint="Pass a sequence such as ['H:100A'] instead of 'H:100A'.",
            )
        if not isinstance(explicit_positions, Sequence):
            raise TypeError(
                f"explicit_positions must be a sequence or None, got {type(explicit_positions).__name__}."
            )

        selected_rids: list[ResidueId] = []
        seen_blocks: set[int] = set()
        for raw_pos in explicit_positions:
            rid = parse_residue_id(raw_pos)
            b_idx = prepared.numbering_map.to_index(rid)
            if b_idx in seen_blocks:
                continue
            seen_blocks.add(b_idx)

            rid_str = rid.format()
            actual_block = prepared.block_types[b_idx]
            if not bool(prepared.is_polymer[b_idx]):
                raise ValidationError(
                    f"Cannot design non-polymer block {rid_str} ('{actual_block}').",
                    hint="Select canonical polymer amino-acid residues for design.",
                )
            if actual_block not in _STANDARD_AA_SET:
                raise ValidationError(
                    f"Cannot design non-standard residue {rid_str} ('{actual_block}').",
                    hint="Select residues belonging to the 20 standard L-amino acids.",
                )
            if b_idx in disulfide_blocks:
                raise ValidationError(
                    f"Cannot design disulfide-bonded cysteine {rid_str}.",
                    hint="Disulfide-bonded cysteines participate in covalent bonds and must remain fixed.",
                )
            if b_idx in glycosidic_blocks or b_idx in other_covalent_blocks:
                raise ValidationError(
                    f"Cannot design covalently conjugated block {rid_str} ('{actual_block}').",
                    hint="Exclude covalently linked residues from designable positions.",
                )

            if break_flanks:
                cand_coords = _block_heavy_coords(prepared.atom_array, spans, heavy_mask, b_idx)
                near_breaks: list[str] = []
                for break_idx, flank_coords in break_flanks:
                    dist = _min_pairwise_distance(cand_coords, flank_coords)
                    if dist <= shell_radius:
                        rid_a = prepared.numbering_map.to_residue_id(break_idx).format()
                        rid_b = prepared.numbering_map.to_residue_id(break_idx + 1).format()
                        near_breaks.append(f"{rid_a} -> {rid_b} ({dist:.2f} A)")
                if near_breaks:
                    raise InterfaceChainBreakError(
                        f"Designable position {rid_str} lies within {shell_radius:.1f} A of "
                        f"polymer chain break(s): {', '.join(near_breaks)}.",
                        hint=(
                            "Repair missing backbone coordinates around the break or pass "
                            "allow_interface_breaks=True."
                        ),
                    )
            selected_rids.append(rid)

        return tuple(selected_rids)

    if not prepared.paratope_block_indices or not prepared.antigen_block_indices:
        return ()

    para_coords, para_blocks = _partner_heavy_coords_and_blocks(
        prepared, prepared.paratope_block_indices, spans, heavy_mask
    )
    anti_coords, anti_blocks = _partner_heavy_coords_and_blocks(
        prepared, prepared.antigen_block_indices, spans, heavy_mask
    )
    if para_coords.shape[0] == 0 or anti_coords.shape[0] == 0:
        return ()

    para_hit = torch.zeros((para_coords.shape[0],), dtype=torch.bool)
    anti_hit = torch.zeros((anti_coords.shape[0],), dtype=torch.bool)

    chunk_size = 2048
    for offset in range(0, para_coords.shape[0], chunk_size):
        stop = min(offset + chunk_size, para_coords.shape[0])
        dists = torch.cdist(
            para_coords[offset:stop],
            anti_coords,
            compute_mode="donot_use_mm_for_euclid_dist",
        )
        in_cutoff = dists <= design_radius
        para_hit[offset:stop] |= in_cutoff.any(dim=1)
        anti_hit |= in_cutoff.any(dim=0)

    selected_para = frozenset(int(idx) for idx in torch.unique(para_blocks[para_hit]).tolist())
    if partner == "paratope":
        candidates = sorted(selected_para)
    else:
        selected_anti = frozenset(int(idx) for idx in torch.unique(anti_blocks[anti_hit]).tolist())
        candidates = sorted(selected_para | selected_anti)

    all_break_coords = (
        np.vstack([coords for _, coords in break_flanks]) if break_flanks else None
    )

    kept_rids: list[ResidueId] = []
    for b_idx in candidates:
        if not bool(prepared.is_polymer[b_idx]):
            continue
        if prepared.block_types[b_idx] not in _STANDARD_AA_SET:
            continue
        if b_idx in excluded_covalent:
            continue
        if all_break_coords is not None:
            cand_coords = _block_heavy_coords(prepared.atom_array, spans, heavy_mask, b_idx)
            if _min_pairwise_distance(cand_coords, all_break_coords) <= shell_radius:
                continue
        kept_rids.append(prepared.numbering_map.to_residue_id(b_idx))

    return tuple(kept_rids)


def detect_helical_block_indices(prepared: PreparedComplex) -> frozenset[int]:
    """Identify polymer block indices whose backbone (phi, psi) lies in the alpha-helix region."""
    if not isinstance(prepared, PreparedComplex):
        raise TypeError(
            f"prepared must be a PreparedComplex, got {type(prepared).__name__}."
        )

    spans = _residue_spans(prepared.atom_array)
    helical: set[int] = set()

    for segment in _contiguous_polymer_segments(prepared):
        if len(segment) < 3:
            continue
        seg_array = prepared.atom_array[int(spans[segment[0]]) : int(spans[segment[-1] + 1])]
        phi, psi, _ = struc.dihedral_backbone(seg_array)
        for b_idx, phi_rad, psi_rad in zip(segment, phi, psi, strict=True):
            phi_f = float(phi_rad)
            psi_f = float(psi_rad)
            if not (math.isfinite(phi_f) and math.isfinite(psi_f)):
                continue
            phi_deg = math.degrees(phi_f)
            psi_deg = math.degrees(psi_f)
            if (
                _HELIX_PHI_MIN_DEG <= phi_deg <= _HELIX_PHI_MAX_DEG
                and _HELIX_PSI_MIN_DEG <= psi_deg <= _HELIX_PSI_MAX_DEG
            ):
                helical.add(b_idx)

    return frozenset(helical)


def check_sequence_liabilities(
    prepared: PreparedComplex,
    mutation_set: MutationSet,
    config: LiabilityFilterConfig = _DEFAULT_LIABILITY_CONFIG,
    *,
    helical_blocks: frozenset[int] | None = None,
) -> tuple[str, ...]:
    """Check a MutationSet for emergent sequence liabilities without flagging pre-existing motifs."""
    if not isinstance(prepared, PreparedComplex):
        raise TypeError(
            f"prepared must be a PreparedComplex, got {type(prepared).__name__}."
        )
    if not isinstance(mutation_set, MutationSet):
        raise TypeError(
            f"mutation_set must be a MutationSet, got {type(mutation_set).__name__}."
        )
    if not isinstance(config, LiabilityFilterConfig):
        raise TypeError(
            f"config must be a LiabilityFilterConfig, got {type(config).__name__}."
        )
    if helical_blocks is not None and not isinstance(helical_blocks, (frozenset, set)):
        raise TypeError(
            f"helical_blocks must be a frozenset[int] or None, got {type(helical_blocks).__name__}."
        )

    if not mutation_set.mutations:
        return ()

    resolved_muts: list[tuple[Mutation, int, str]] = [
        (mut, prepared.numbering_map.to_index(mut.residue_id), mut.mut_block.upper())
        for mut in mutation_set.mutations
    ]
    violations: list[str] = []

    if config.exclude_unpaired_cys:
        for mut, b_idx, target_block in resolved_muts:
            if target_block == "CYS" and prepared.block_types[b_idx] != "CYS":
                violations.append(f"unpaired_cys:{mut.residue_id.format()}")

    if config.exclude_n_glycan_motif:
        segments = _contiguous_polymer_segments(prepared)
        pre_sequons = _find_n_glycan_sequons(prepared.block_types, segments)
        post_blocks = list(prepared.block_types)
        for _, b_idx, target_block in resolved_muts:
            post_blocks[b_idx] = target_block
        post_sequons = _find_n_glycan_sequons(post_blocks, segments)
        for b0, b1, b2 in sorted(post_sequons - pre_sequons):
            rid0 = prepared.numbering_map.to_residue_id(b0).format()
            rid1 = prepared.numbering_map.to_residue_id(b1).format()
            rid2 = prepared.numbering_map.to_residue_id(b2).format()
            violations.append(
                f"n_glycan_motif:{rid0}-{rid1}-{rid2}"
                f"({post_blocks[b0]}-{post_blocks[b1]}-{post_blocks[b2]})"
            )

    if config.exclude_pro_in_helix:
        pro_muts = [
            (mut, b_idx)
            for mut, b_idx, target_block in resolved_muts
            if target_block == "PRO" and prepared.block_types[b_idx] != "PRO"
        ]
        if pro_muts:
            resolved_helical = (
                detect_helical_block_indices(prepared)
                if helical_blocks is None
                else helical_blocks
            )
            for mut, b_idx in pro_muts:
                if b_idx in resolved_helical:
                    violations.append(f"pro_in_helix:{mut.residue_id.format()}")

    return tuple(violations)


def enumerate_single_site_mutations(
    prepared: PreparedComplex,
    positions: Sequence[ResidueId],
    *,
    allowed_amino_acids: Sequence[str] = STANDARD_AMINO_ACIDS_3,
    liability_config: LiabilityFilterConfig | None = None,
) -> tuple[list[MutationSet], int]:
    """Enumerate single-site non-WT mutations across positions with optional liability filtering."""
    if not isinstance(prepared, PreparedComplex):
        raise TypeError(
            f"prepared must be a PreparedComplex, got {type(prepared).__name__}."
        )
    if isinstance(positions, (str, bytes)):
        raise ValidationError(
            "positions must be a sequence of ResidueId objects, not a bare string.",
            hint="Pass a sequence such as [ResidueId('H', 100, 'A')].",
        )
    if not isinstance(positions, Sequence):
        raise TypeError(
            f"positions must be a sequence of ResidueId, got {type(positions).__name__}."
        )
    if liability_config is not None and not isinstance(liability_config, LiabilityFilterConfig):
        raise TypeError(
            f"liability_config must be a LiabilityFilterConfig or None, got {type(liability_config).__name__}."
        )

    allowed_aa = normalize_allowed_amino_acids(allowed_amino_acids)
    helical_blocks = (
        detect_helical_block_indices(prepared)
        if (
            liability_config is not None
            and liability_config.exclude_pro_in_helix
            and "PRO" in allowed_aa
        )
        else None
    )

    mutation_sets: list[MutationSet] = []
    n_filtered = 0
    seen_blocks: set[int] = set()

    for raw_pos in positions:
        rid = parse_residue_id(raw_pos)
        b_idx = prepared.numbering_map.to_index(rid)
        if b_idx in seen_blocks:
            continue
        seen_blocks.add(b_idx)

        wt_block = prepared.block_types[b_idx]
        for mut_aa in allowed_aa:
            if mut_aa == wt_block:
                continue
            mut_set = MutationSet(
                mutations=(Mutation(residue_id=rid, wt_block=wt_block, mut_block=mut_aa),)
            )
            if liability_config is not None:
                violations = check_sequence_liabilities(
                    prepared,
                    mut_set,
                    liability_config,
                    helical_blocks=helical_blocks,
                )
                if violations:
                    n_filtered += 1
                    continue
            mutation_sets.append(mut_set)

    return mutation_sets, n_filtered


def select_medoid_frame_index(
    ensemble_pose_stack: Any,
    active_block_indices: frozenset[int],
) -> int:
    """Select the deterministic SE(3)-invariant C-alpha distance-matrix medoid frame index."""
    n_poses = int(getattr(ensemble_pose_stack, "n_poses", 0))
    if n_poses < 1:
        raise ValueError("ensemble_pose_stack must contain at least one frame (n_poses >= 1).")
    if isinstance(active_block_indices, (str, bytes)) or not isinstance(
        active_block_indices, Iterable
    ):
        raise TypeError(
            f"active_block_indices must be an iterable of block indices, got {type(active_block_indices).__name__}."
        )

    max_n_blocks = int(ensemble_pose_stack.max_n_blocks)
    validated_active: list[int] = []
    for raw_idx in active_block_indices:
        if isinstance(raw_idx, bool) or not isinstance(raw_idx, Integral):
            raise TypeError(
                f"active_block_indices entries must be integers, got {type(raw_idx).__name__}."
            )
        idx = int(raw_idx)
        if not (0 <= idx < max_n_blocks):
            raise ValueError(
                f"active_block_indices entry {idx} out of valid block range [0, {max_n_blocks})."
            )
        validated_active.append(idx)

    if n_poses == 1:
        return 0

    device = ensemble_pose_stack.device
    pbt = ensemble_pose_stack.packed_block_types
    bt_meta = _build_block_type_metadata(pbt, device)
    bt_all = ensemble_pose_stack.block_type_ind64
    is_poly_bt = torch.tensor(
        [bool(bt.properties.polymer.is_polymer) for bt in pbt.active_block_types],
        dtype=torch.bool,
        device=device,
    )

    def _valid_ca_blocks(candidates: Sequence[int]) -> torch.Tensor:
        if not candidates:
            return torch.empty((0,), dtype=torch.long, device=device)
        cand_t = torch.tensor(candidates, dtype=torch.long, device=device)
        bt_cand = bt_all[:, cand_t]
        valid_bt = (bt_cand >= 0).all(dim=0)
        safe_bt = bt_cand.clamp_min(0)
        is_poly = is_poly_bt[safe_bt].all(dim=0)
        has_ca = (bt_meta.ca_local_atom[safe_bt] >= 0).all(dim=0)
        return cand_t[valid_bt & is_poly & has_ca]

    ca_blocks = _valid_ca_blocks(sorted(set(validated_active)))
    if ca_blocks.numel() < 2:
        ca_blocks = _valid_ca_blocks(range(max_n_blocks))

    if ca_blocks.numel() < 2:
        return 0

    ca_atom_indices_2d = _pose_ca_atom_indices(ensemble_pose_stack, ca_blocks, bt_meta)
    batch_rows = torch.arange(n_poses, dtype=torch.long, device=device).unsqueeze(1)
    ca_coords = (
        ensemble_pose_stack.coords[batch_rows, ca_atom_indices_2d]
        .detach()
        .to(dtype=torch.float64)
    )
    if not bool(torch.isfinite(ca_coords).all().item()):
        raise ValueError("ensemble_pose_stack contains non-finite C-alpha coordinates.")

    dist_mats = torch.cdist(
        ca_coords,
        ca_coords,
        compute_mode="donot_use_mm_for_euclid_dist",
    )
    flat_mats = dist_mats.reshape(n_poses, -1)
    frob_dists = torch.cdist(
        flat_mats,
        flat_mats,
        compute_mode="donot_use_mm_for_euclid_dist",
    )
    mean_dists = frob_dists.mean(dim=1).detach().to(device="cpu").tolist()
    return int(min(range(n_poses), key=lambda idx: mean_dists[idx]))


def pose_to_atom_array_preserving_numbering(
    pose_stack_1: Any,
    prepared: PreparedComplex,
) -> struc.AtomArray:
    """Convert a 1-pose PoseStack to a Biotite AtomArray preserving exact numbering and HETATMs."""
    if not isinstance(prepared, PreparedComplex):
        raise TypeError(
            f"prepared must be a PreparedComplex, got {type(prepared).__name__}."
        )
    if int(getattr(pose_stack_1, "n_poses", 0)) != 1:
        raise ValueError(
            f"pose_stack_1 must contain exactly 1 pose, got {getattr(pose_stack_1, 'n_poses', None)}."
        )
    n_blocks = len(prepared.numbering_map)
    if int(pose_stack_1.max_n_blocks) != n_blocks:
        raise ValueError(
            f"pose_stack_1 block count ({pose_stack_1.max_n_blocks}) does not match "
            f"PreparedComplex block count ({n_blocks})."
        )

    pbt = pose_stack_1.packed_block_types
    element_by_type = {at.name: (at.element or "").upper() for at in pbt.chem_db.atom_types}
    coords_np = np.asarray(
        pose_stack_1.coords[0].detach().to(device="cpu", dtype=torch.float32).numpy(),
        dtype=np.float32,
    )
    bt_indices = pose_stack_1.block_type_ind64[0].detach().to(device="cpu").tolist()
    offsets = pose_stack_1.block_coord_offset64[0].detach().to(device="cpu").tolist()

    chain_ids: list[str] = []
    res_ids: list[int] = []
    ins_codes: list[str] = []
    res_names: list[str] = []
    atom_names: list[str] = []
    elements: list[str] = []
    heteros: list[bool] = []
    coords: list[np.ndarray] = []

    for b_idx in range(n_blocks):
        bt_idx = int(bt_indices[b_idx])
        if bt_idx < 0:
            raise ValueError(f"Encountered padding block type at block index {b_idx}.")
        bt = pbt.active_block_types[bt_idx]
        rid = prepared.numbering_map.to_residue_id(b_idx)
        offset = int(offsets[b_idx])
        is_hetero = not bool(prepared.is_polymer[b_idx])
        res_name = prepared.block_types[b_idx] if is_hetero else str(bt.name3).strip().upper()

        virtual_names = frozenset(getattr(bt.properties, "virtual", ()) or ())

        for local_idx, atom in enumerate(bt.atoms):
            atom_name = str(atom.name).strip()
            if (
                atom.name in virtual_names
                or atom_name in virtual_names
                or atom.atom_type.upper().startswith(("VIRT", "VRT"))
                or element_by_type.get(atom.atom_type) == "VR"
            ):
                continue
            elem = (element_by_type.get(atom.atom_type) or atom_name[0]).upper()
            chain_ids.append(rid.chain)
            res_ids.append(rid.resseq)
            ins_codes.append(rid.icode)
            res_names.append(res_name)
            atom_names.append(atom_name)
            elements.append(elem)
            heteros.append(is_hetero)
            coords.append(coords_np[offset + local_idx])

    atom_array = struc.AtomArray(len(coords))
    if coords:
        atom_array.chain_id = np.array(chain_ids, dtype=str)
        atom_array.res_id = np.array(res_ids, dtype=int)
        atom_array.ins_code = np.array(ins_codes, dtype=str)
        atom_array.res_name = np.array(res_names, dtype=str)
        atom_array.atom_name = np.array(atom_names, dtype=str)
        atom_array.element = np.array(elements, dtype=str)
        atom_array.hetero = np.array(heteros, dtype=bool)
        atom_array.coord = np.asarray(coords, dtype=np.float32)
    else:
        atom_array.coord = np.empty((0, 3), dtype=np.float32)
    return atom_array


def _pdb_export_validation_error(output_path: Path, exc: BadStructureError) -> ValidationError:
    return ValidationError(
        f"Cannot write PDB file '{output_path}': {exc}",
        hint=(
            "PDB format limits structures to 1-character chain IDs, <=3-character "
            "residue names, <=4-character atom names, and finite coordinates in "
            "(-1000, 10000) A."
        ),
    )


def _write_pdb_atomically(atom_array: struc.AtomArray, output_path: Path) -> Path:
    pdb_file = PDBFile()
    try:
        pdb_file.set_structure(atom_array)
    except BadStructureError as exc:
        raise _pdb_export_validation_error(output_path, exc) from exc

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{output_path.stem}.",
        suffix=".tmp",
        dir=output_path.parent,
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            pdb_file.write(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, output_path)
    except BadStructureError as exc:
        tmp_path.unlink(missing_ok=True)
        raise _pdb_export_validation_error(output_path, exc) from exc
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return output_path


def _cif_export_validation_error(output_path: Path, exc: Exception) -> ValidationError:
    return ValidationError(
        f"Cannot write mmCIF file '{output_path}': {exc}",
        hint=(
            "Verify that structure annotations and coordinates are finite and valid "
            "for mmCIF serialization."
        ),
    )


def _write_cif_atomically(atom_array: struc.AtomArray, output_path: Path) -> Path:
    if atom_array.array_length() > 0 and not bool(np.all(np.isfinite(atom_array.coord))):
        raise ValidationError(
            f"Cannot write mmCIF file '{output_path}': coordinates contain non-finite values.",
            hint="Ensure all atomic coordinates are finite before mmCIF export.",
        )
    cif_file = pdbx.CIFFile()
    try:
        pdbx.set_structure(cif_file, atom_array)
    except (BadStructureError, ValueError) as exc:
        raise _cif_export_validation_error(output_path, exc) from exc

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{output_path.stem}.",
        suffix=".tmp",
        dir=output_path.parent,
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            cif_file.write(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, output_path)
    except (BadStructureError, ValueError) as exc:
        tmp_path.unlink(missing_ok=True)
        raise _cif_export_validation_error(output_path, exc) from exc
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return output_path


def materialize_lead_pdb(
    prepared: PreparedComplex,
    mutation_set: MutationSet | None,
    output_path: Path | str,
    *,
    mode: LeadMaterializationMode = "parent_backbone_relax",
    ensemble_pose_stack: Any = None,
    active_block_indices: frozenset[int] | None = None,
    phase2_config: Phase2Config | None = None,
    device: str | torch.device = "cpu",
    allow_interface_breaks: bool = False,
) -> Path:
    """Materialize a lossless mutant or parent lead .pdb/.cif/.mmcif with 8.0 A shell-isolated relaxation."""
    if not isinstance(prepared, PreparedComplex):
        raise TypeError(
            f"prepared must be a PreparedComplex, got {type(prepared).__name__}."
        )
    if mode not in _VALID_LEAD_MODES:
        raise ValidationError(
            f"Unsupported lead materialization mode '{mode}'.",
            hint="Choose 'parent_backbone_relax' or 'medoid_frame'.",
        )
    if not isinstance(allow_interface_breaks, bool):
        raise TypeError(
            f"allow_interface_breaks must be a bool, got {type(allow_interface_breaks).__name__}."
        )
    if isinstance(output_path, str):
        if not output_path.strip():
            raise ValidationError(
                "output_path cannot be empty.",
                hint="Provide a writable destination .pdb, .cif, or .mmcif file path.",
            )
        out_path = Path(output_path)
    elif isinstance(output_path, Path):
        out_path = output_path
    else:
        raise TypeError(
            f"output_path must be a Path or str, got {type(output_path).__name__}."
        )

    config = Phase2Config() if phase2_config is None else phase2_config
    if not isinstance(config, Phase2Config):
        raise TypeError(
            f"phase2_config must be a Phase2Config or None, got {type(phase2_config).__name__}."
        )
    target_device = _coerce_device(device)

    has_mutations = False
    if mutation_set is not None:
        if not isinstance(mutation_set, MutationSet):
            raise TypeError(
                f"mutation_set must be a MutationSet or None, got {type(mutation_set).__name__}."
            )
        if mutation_set.mutations:
            has_mutations = True
            validate_mutation_set(
                prepared,
                mutation_set,
                allow_interface_breaks=allow_interface_breaks,
                break_radius_angstrom=config.shell_radius,
            )
            validate_phase2_mutation_targets(prepared, [mutation_set])

    if mode == "parent_backbone_relax":
        coords = torch.as_tensor(prepared.atom_array.coord, dtype=torch.float32)
        start_ps = build_pose_stack_from_prepared(prepared, coords, target_device)
        selected_frame_idx = 0
    else:
        if ensemble_pose_stack is None:
            raise ValidationError(
                "ensemble_pose_stack is required when mode='medoid_frame'.",
                hint="Pass the Phase-1 ensemble PoseStack or use mode='parent_backbone_relax'.",
            )
        if getattr(ensemble_pose_stack, "device", None) != target_device:
            raise ValueError(
                f"ensemble_pose_stack is on {getattr(ensemble_pose_stack, 'device', None)}, "
                f"expected {target_device}."
            )
        if int(getattr(ensemble_pose_stack, "n_poses", 0)) < 1:
            raise ValueError(
                "ensemble_pose_stack must contain at least one frame (n_poses >= 1)."
            )
        if int(ensemble_pose_stack.max_n_blocks) != len(prepared.numbering_map):
            raise ValueError(
                f"ensemble_pose_stack block count ({ensemble_pose_stack.max_n_blocks}) does not "
                f"match PreparedComplex block count ({len(prepared.numbering_map)})."
            )
        medoid_blocks = frozenset() if active_block_indices is None else active_block_indices
        selected_frame_idx = select_medoid_frame_index(ensemble_pose_stack, medoid_blocks)
        start_ps = ensemble_pose_stack.split(selected_frame_idx)

    if has_mutations:
        assert mutation_set is not None
        pbt = start_ps.packed_block_types
        sfxn = _score_function_for_pbt(pbt, target_device)
        bt_meta = _build_block_type_metadata(pbt, target_device)
        atom_block_idx, is_heavy = _map_pose_atoms_to_blocks(start_ps, bt_meta)

        heavy_mask_0 = is_heavy[0]
        target_block_indices = tuple(
            prepared.numbering_map.to_index(mut.residue_id) for mut in mutation_set.mutations
        )
        shell_indices = resolve_shell(
            heavy_coords=start_ps.coords[0, heavy_mask_0, :],
            heavy_block_idx=atom_block_idx[0, heavy_mask_0],
            target_block_indices=target_block_indices,
            radius_angstrom=config.shell_radius,
            covalent_links=prepared.covalent_links,
        )

        n_blocks = int(start_ps.max_n_blocks)
        shell_block_mask = torch.zeros((n_blocks,), dtype=torch.bool, device=target_device)
        if shell_indices:
            shell_block_mask[sorted(shell_indices)] = True

        ca_block_indices, wt_ca_atom_indices = _extract_ca_anchors(start_ps, prepared, bt_meta)
        restraints = CaPairRestraints.from_reference_coords(
            ref_coords=start_ps.coords,
            ca_atom_indices=wt_ca_atom_indices,
            ca_block_indices=ca_block_indices,
            shell_indices=shell_indices,
            max_distance=config.restraint_max_distance,
            coord_dev=config.restraint_coord_dev,
            weight=config.restraint_weight,
        )

        has_nucleic_acids = any(
            bt.properties.polymer.polymer_type in ("rna", "dna") for bt in pbt.active_block_types
        )
        shell_cfg = _effective_shell_phase2_config(prepared, shell_indices, config)
        fa_rep_start = float(sfxn.get_weight(tmol.ScoreType.fa_ljrep).item())
        adjust_fa_rep = len(shell_cfg.fa_rep_ramp) > 1 or shell_cfg.fa_rep_ramp[0] != 1.0
        frame_tensor = torch.zeros((1,), dtype=torch.long, device=target_device)

        current_ps = start_ps
        try:
            for stage_idx, frac in enumerate(shell_cfg.fa_rep_ramp):
                if adjust_fa_rep:
                    sfxn.set_weight(tmol.ScoreType.fa_ljrep, fa_rep_start * frac)
                stage_mut_sets: Sequence[MutationSet | None] = (
                    [mutation_set] if stage_idx == 0 else [None]
                )
                stage_seed = shell_cfg.seed + stage_idx * 10_007
                packer_task = _build_packer_task_for_chunk(
                    chunk_init_ps=current_ps,
                    sfxn=sfxn,
                    prepared=prepared,
                    shell_block_mask=shell_block_mask,
                    chunk_mut_sets=stage_mut_sets,
                    has_nucleic_acids=has_nucleic_acids,
                )
                packed_ps = _pack_poses_deterministically(
                    current_ps,
                    sfxn,
                    packer_task,
                    base_seed=stage_seed,
                    frame_indices=[selected_frame_idx],
                )
                pack_bt_meta = (
                    bt_meta
                    if packed_ps.packed_block_types is pbt
                    else _build_block_type_metadata(packed_ps.packed_block_types, target_device)
                )
                packed_atom_block_idx, _ = _map_pose_atoms_to_blocks(packed_ps, pack_bt_meta)
                coord_mask = (packed_atom_block_idx >= 0) & shell_block_mask[
                    packed_atom_block_idx.clamp_min(0)
                ]
                if shell_cfg.max_min_iter > 0 and bool(coord_mask.any().item()):
                    ca_atom_indices_2d = _pose_ca_atom_indices(
                        packed_ps, ca_block_indices, pack_bt_meta
                    )
                    current_ps = _minimize_pose_stack_restrained(
                        sfxn=sfxn,
                        pose_stack=packed_ps,
                        coord_mask=coord_mask,
                        restraints=restraints,
                        frame_indices=frame_tensor,
                        ca_atom_indices_2d=ca_atom_indices_2d,
                        config=shell_cfg,
                    )
                else:
                    current_ps = packed_ps
        finally:
            if adjust_fa_rep:
                sfxn.set_weight(tmol.ScoreType.fa_ljrep, fa_rep_start)
        final_ps = current_ps
    else:
        final_ps = start_ps

    atom_array = pose_to_atom_array_preserving_numbering(final_ps, prepared)
    if out_path.suffix.lower() in {".cif", ".mmcif"}:
        return _write_cif_atomically(atom_array, out_path)
    return _write_pdb_atomically(atom_array, out_path)
