"""Batched tmol Phase-2 packer, shell-masked Cartesian L-BFGS, and dual interface/stability engine."""

from __future__ import annotations

import inspect
import logging
import math
import traceback
import weakref
from collections import defaultdict, deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from numbers import Integral
from typing import Any, cast

import attr
import biotite.structure as struc
import numpy as np
import tmol
import torch
from biotite.structure.segments import get_segment_starts
from tmol.database import ParameterDatabase
from tmol.database.chemical import DEPROTONATED_STATE
from tmol.database.scoring import ScoringDatabase
from tmol.optimization._lbfgs_armijo import LBFGS_Armijo
from tmol.optimization._minimizers import _run_min
from tmol.pack._impose_rotamers import (
    _chosen_rotamer_for_block,
    _impose_top_rotamer_assignments,
)
from tmol.pack._pack_rotamers import (
    _anneal_on,
    _calculate_packer_energies,
    _max_poses_per_packing_chunk,
    _slice_packer_task,
    _slice_pose_stack_for_packing,
)
from tmol.pack._packer_task import PackerPalette, PackerTask, SetPackerTask
from tmol.pack._simulated_annealing import DEFAULT_ANNEAL_TRAJECTORIES
from tmol.pack.rotamer._build_rotamers import build_rotamers
from tmol.pack.rotamer._conjugated_groups import (
    _add_conjugated_group_sampler,
    _write_group_members,
)
from tmol.pack.rotamer._fixed_aa_chi_sampler import FixedAAChiSampler
from tmol.pack.rotamer._include_current_sampler import IncludeCurrentSampler
from tmol.pack.rotamer._na_chi_sampler import NaChiRotamerSampler
from tmol.pack.rotamer.dunbrack._dunbrack_chi_sampler import (
    create_dunbrack_sampler_from_database,
)
from tmol.pose._pose_stack_builder import PoseStackBuilder

from boundry.core.errors import ValidationError
from boundry.core.prep import (
    GLYCAM_REQUIRED_HEAVY_ATOMS,
    PreparedComplex,
    _heavy_atom_mask,
    _residue_spans,
    validate_mutation_set,
)
from boundry.core.runtime import recommend_max_poses_per_batch
from boundry.core.types import AA_1TO3, CovalentLink, DdGResult, MutationSet
from boundry.scoring.restraints import CaPairRestraints
from boundry.scoring.shell import ShellGroup, group_mutations_by_shell, resolve_shell

_STANDARD_AA_NAME3S: frozenset[str] = frozenset(AA_1TO3.values())
_DNA_NAME3S: frozenset[str] = frozenset({"DA", "DC", "DG", "DT"})
_RNA_NAME3S: frozenset[str] = frozenset({"A", "C", "G", "U"})

logger = logging.getLogger(__name__)

# Strictly intra-molecular, bonded, or 1-body beta2016 terms in tmol.
# Rigidly translating the antigen leaves these invariant between bound and unbound
# poses, so they are excluded from per_term_interface_deltas while retained in
# per_term_stability_deltas. Restraint / constraint terms are excluded from both.
_INTRA_ONLY_SCORE_TYPES: frozenset[str] = frozenset(
    {
        "cart_lengths",
        "cart_angles",
        "cart_torsions",
        "cart_impropers",
        "cart_hxltorsions",
        "disulfide",
        "omega",
        "rama",
        "dunbrack_rot",
        "dunbrack_rotdev",
        "dunbrack_semirot",
        "ref",
        "gen_torsions",
        "na_torsion",
        "na_torsion_well",
        "constraint",
    }
)

# Preserve ligand-extended ParameterDatabase objects alongside PackedBlockTypes without
# mutating tmol attributes tracked by ScoreFunction.pre_work_initialization.
# PackedBlockTypes is unhashable (@attr.s with eq=True), so key by id() + weakref.finalize.
_PARAM_DB_BY_PBT_ID: dict[int, Any] = {}
_PARAM_DB_BY_CHEMDB_ID: dict[int, Any] = {}
_POSE_BUILD_CONTEXT_BY_PREPARED: dict[tuple[int, torch.device], Any] = {}
_TMOL_RESNAME_OVERRIDES_BY_PREPARED: dict[int, dict[int, str]] = {}
_CCD_RESNAME_SET: frozenset[str] | None = None
_INCOMPATIBLE_CONJUGATE_MARKERS: tuple[str, ...] = (
    "Incompatible conjugate chemistry",
    "Incompatible attachment geometry",
    "Incompatible declared leaving groups",
)
_ORIG_BIOTITE_GET_RESIDUE_STARTS = (
    struc.get_residue_starts
    if "extra_categories" in inspect.signature(struc.get_residue_starts).parameters
    else None
)


def _register_param_db(pbt: Any, param_db: Any) -> None:
    pbt_id = id(pbt)
    if pbt_id not in _PARAM_DB_BY_PBT_ID:
        weakref.finalize(pbt, _PARAM_DB_BY_PBT_ID.pop, pbt_id, None)
    _PARAM_DB_BY_PBT_ID[pbt_id] = param_db

    chem_db = getattr(pbt, "chem_db", None)
    if chem_db is not None:
        chem_db_id = id(chem_db)
        if chem_db_id not in _PARAM_DB_BY_CHEMDB_ID:
            weakref.finalize(chem_db, _PARAM_DB_BY_CHEMDB_ID.pop, chem_db_id, None)
        # Store ScoringDatabase rather than ParameterDatabase when chem_db matches
        # param_db.chemical so the global registry never creates a reference cycle.
        if (
            isinstance(param_db, ParameterDatabase)
            and getattr(param_db, "chemical", None) is chem_db
        ):
            _PARAM_DB_BY_CHEMDB_ID[chem_db_id] = param_db.scoring
        else:
            _PARAM_DB_BY_CHEMDB_ID[chem_db_id] = param_db


def _lookup_param_db(pbt: Any) -> Any | None:
    param_db = _PARAM_DB_BY_PBT_ID.get(id(pbt))
    if param_db is not None:
        return param_db
    chem_db = getattr(pbt, "chem_db", None)
    if chem_db is None:
        return None
    entry = _PARAM_DB_BY_CHEMDB_ID.get(id(chem_db))
    if entry is None:
        return None
    param_db = (
        ParameterDatabase(scoring=entry, chemical=chem_db)
        if isinstance(entry, ScoringDatabase)
        else entry
    )
    pbt_id = id(pbt)
    if pbt_id not in _PARAM_DB_BY_PBT_ID:
        weakref.finalize(pbt, _PARAM_DB_BY_PBT_ID.pop, pbt_id, None)
    _PARAM_DB_BY_PBT_ID[pbt_id] = param_db
    return param_db


def _score_function_for_pbt(pbt: Any, device: torch.device) -> Any:
    param_db = _lookup_param_db(pbt)
    return (
        tmol.beta2016_score_function(param_db=param_db, device=device)
        if param_db is not None
        else tmol.beta2016_score_function(device=device)
    )


def _ensure_biotite_get_residue_starts_compat() -> None:
    """Restore Biotite's extra_categories and sym_id support after atomworks monkey-patches Biotite."""
    current = struc.get_residue_starts
    residues_current = struc.residues.get_residue_starts
    if (
        "extra_categories" in inspect.signature(current).parameters
        and "extra_categories" in inspect.signature(residues_current).parameters
    ):
        return

    def _compat_get_residue_starts(
        atom_array: struc.AtomArray | struc.AtomArrayStack,
        add_exclusive_stop: bool = False,
        extra_categories: Sequence[str] = (),
    ) -> np.ndarray:
        existing = atom_array.get_annotation_categories()
        if (
            _ORIG_BIOTITE_GET_RESIDUE_STARTS is not None
            and "transformation_id" not in existing
        ):
            return _ORIG_BIOTITE_GET_RESIDUE_STARTS(
                atom_array,
                add_exclusive_stop=add_exclusive_stop,
                extra_categories=extra_categories,
            )
        base = ["chain_id", "res_id", "ins_code", "transformation_id", "sym_id"]
        annots = [a for a in base if a in existing]
        for extra in extra_categories:
            if extra in existing and extra not in annots:
                annots.append(extra)
        return get_segment_starts(
            atom_array,
            add_exclusive_stop=add_exclusive_stop,
            equal_categories=annots,
        )

    struc.get_residue_starts = _compat_get_residue_starts  # ty: ignore[invalid-assignment]
    struc.residues.get_residue_starts = _compat_get_residue_starts  # ty: ignore[invalid-assignment]


def _validate_positive_float(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    if value <= 0.0:
        raise ValueError(f"{name} must be positive, got {value!r}.")
    return float(value)


def _validate_non_negative_float(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    if value < 0.0:
        raise ValueError(f"{name} must be non-negative, got {value!r}.")
    return float(value)


def _validate_int(value: int, name: str, *, min_val: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}.")
    ival = int(value)
    if ival < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {ival}.")
    return ival


def _coerce_device(device: str | torch.device) -> torch.device:
    if isinstance(device, torch.device):
        dev = device
    elif isinstance(device, str):
        dev = torch.device(device)
    else:
        raise TypeError(f"device must be a torch.device or str, got {type(device).__name__}.")

    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"CUDA device '{dev}' requested, but CUDA is not available in this environment."
            )
        index = dev.index if dev.index is not None else torch.cuda.current_device()
        return torch.device("cuda", index)

    if dev.type == "cpu":
        return torch.device("cpu")

    raise ValueError(f"Unsupported device type '{dev.type}'; expected 'cpu' or 'cuda'.")


def _validate_phase2_ramp(raw_ramp: Sequence[float], name: str) -> tuple[float, ...]:
    if isinstance(raw_ramp, (str, bytes)) or not isinstance(raw_ramp, Sequence):
        raise TypeError(
            f"{name} must be a non-empty sequence of floats, got {type(raw_ramp).__name__}."
        )
    ramp: list[float] = []
    for idx, raw_val in enumerate(raw_ramp):
        if (
            isinstance(raw_val, bool)
            or not isinstance(raw_val, (int, float))
            or not math.isfinite(raw_val)
        ):
            raise ValueError(f"{name}[{idx}] must be a finite number, got {raw_val!r}.")
        fval = float(raw_val)
        if not (0.0 < fval <= 1.0):
            raise ValueError(f"{name}[{idx}] must be in (0.0, 1.0], got {fval!r}.")
        ramp.append(fval)
    if not ramp:
        raise ValueError(f"{name} must be non-empty.")
    if abs(ramp[-1] - 1.0) > 1e-6:
        raise ValueError(
            f"{name} final entry must be 1.0 (within 1e-6), got {ramp[-1]!r}."
        )
    return tuple(ramp)


@dataclass(frozen=True)
class Phase2Config:
    """Hyperparameters controlling batched Phase-2 packing, minimization, and scoring."""

    shell_radius: float = 8.0
    max_min_iter: int = 200
    convergence_tol: float = 1.0
    restraint_max_distance: float = 9.0
    restraint_coord_dev: float = 0.5
    restraint_weight: float = 1.0
    unbound_translation_angstrom: float = 10_000.0
    max_poses_per_batch: int | None = None
    seed: int = 0
    fa_rep_ramp: tuple[float, ...] = (1.0,)
    perturbation_sigma_angstrom: float = 0.0
    glycan_shell_fa_rep_ramp: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "shell_radius", _validate_positive_float(self.shell_radius, "shell_radius")
        )
        object.__setattr__(
            self, "max_min_iter", _validate_int(self.max_min_iter, "max_min_iter", min_val=0)
        )
        object.__setattr__(
            self,
            "convergence_tol",
            _validate_non_negative_float(self.convergence_tol, "convergence_tol"),
        )
        object.__setattr__(
            self,
            "restraint_max_distance",
            _validate_positive_float(self.restraint_max_distance, "restraint_max_distance"),
        )
        object.__setattr__(
            self,
            "restraint_coord_dev",
            _validate_positive_float(self.restraint_coord_dev, "restraint_coord_dev"),
        )
        object.__setattr__(
            self,
            "restraint_weight",
            _validate_non_negative_float(self.restraint_weight, "restraint_weight"),
        )
        object.__setattr__(
            self,
            "unbound_translation_angstrom",
            _validate_positive_float(
                self.unbound_translation_angstrom, "unbound_translation_angstrom"
            ),
        )
        if self.max_poses_per_batch is not None:
            object.__setattr__(
                self,
                "max_poses_per_batch",
                _validate_int(self.max_poses_per_batch, "max_poses_per_batch", min_val=1),
            )
        if isinstance(self.seed, bool) or not isinstance(self.seed, Integral):
            raise TypeError(f"seed must be an integer, got {type(self.seed).__name__}.")
        object.__setattr__(self, "seed", int(self.seed))
        object.__setattr__(
            self,
            "fa_rep_ramp",
            _validate_phase2_ramp(self.fa_rep_ramp, "fa_rep_ramp"),
        )
        object.__setattr__(
            self,
            "perturbation_sigma_angstrom",
            _validate_non_negative_float(
                self.perturbation_sigma_angstrom, "perturbation_sigma_angstrom"
            ),
        )
        if self.glycan_shell_fa_rep_ramp is not None:
            object.__setattr__(
                self,
                "glycan_shell_fa_rep_ramp",
                _validate_phase2_ramp(
                    self.glycan_shell_fa_rep_ramp, "glycan_shell_fa_rep_ramp"
                ),
            )


def _effective_shell_phase2_config(
    prepared: PreparedComplex,
    shell_indices: Iterable[int],
    config: Phase2Config,
) -> Phase2Config:
    """Apply glycan_shell_fa_rep_ramp to un-ramped shells containing preserved GLYCAM sugars."""
    if config.glycan_shell_fa_rep_ramp is None or config.fa_rep_ramp != (1.0,):
        return config
    n_blocks = len(prepared.block_types)
    has_glycan = any(
        0 <= b < n_blocks
        and (not bool(prepared.is_polymer[b]))
        and (prepared.block_types[b] in GLYCAM_REQUIRED_HEAVY_ATOMS)
        for b in shell_indices
    )
    return replace(config, fa_rep_ramp=config.glycan_shell_fa_rep_ramp) if has_glycan else config


@dataclass(frozen=True)
class Phase2Stats:
    """Execution telemetry returned alongside Phase-2 ddG results."""

    wt_shell_evaluations: int
    max_abs_exterior_drift: float


def _add_covalent_links_to_bond_list(
    atom_array: struc.AtomArray,
    covalent_links: tuple[CovalentLink, ...],
) -> None:
    if not covalent_links or atom_array.bonds is None:
        return
    starts = _residue_spans(atom_array)
    n_blocks = len(starts) - 1
    for link in covalent_links:
        if not (0 <= link.block_a < n_blocks and 0 <= link.block_b < n_blocks):
            continue
        s_a, e_a = int(starts[link.block_a]), int(starts[link.block_a + 1])
        s_b, e_b = int(starts[link.block_b]), int(starts[link.block_b + 1])
        matches_a = np.flatnonzero(atom_array.atom_name[s_a:e_a] == link.atom_a)
        matches_b = np.flatnonzero(atom_array.atom_name[s_b:e_b] == link.atom_b)
        if matches_a.size > 0 and matches_b.size > 0:
            atom_array.bonds.add_bond(
                s_a + int(matches_a[0]),
                s_b + int(matches_b[0]),
                struc.BondType.SINGLE,
            )


def _sanitize_polymer_protonation_mask(
    prepared: PreparedComplex,
    atom_array: struc.AtomArray,
) -> np.ndarray:
    """Strip only polymer hydrogens that trigger non-packable tmol protonation variants."""
    heavy = _heavy_atom_mask(atom_array)
    keep = np.ones(atom_array.array_length(), dtype=bool)
    spans = _residue_spans(atom_array)
    n_blocks = min(len(spans) - 1, len(prepared.is_polymer))
    dslf_blocks = {
        link.block_a for link in prepared.covalent_links if link.link_type == "disulfide"
    } | {
        link.block_b for link in prepared.covalent_links if link.link_type == "disulfide"
    }
    chains = [prepared.numbering_map.to_residue_id(b).chain for b in range(n_blocks)]

    for b_idx in range(n_blocks):
        if not bool(prepared.is_polymer[b_idx]):
            continue
        s, e = int(spans[b_idx]), int(spans[b_idx + 1])
        if bool(np.all(heavy[s:e])):
            continue
        rname = str(atom_array.res_name[s]).strip().upper()
        bnames = atom_array.atom_name[s:e]
        names_set = set(bnames.tolist())

        is_chain_nterm = (
            b_idx == 0
            or not bool(prepared.is_polymer[b_idx - 1])
            or chains[b_idx] != chains[b_idx - 1]
        )
        has_nterm_h = bool(names_set & {"H1", "H2", "H3"})
        if is_chain_nterm or has_nterm_h:
            req_nterm = {"H2", "H3"} if rname in {"PRO", "DPR"} else {"H1", "H2", "H3"}
            forbid_nterm = {"H", "H1"} if rname in {"PRO", "DPR"} else {"H"}
            if not req_nterm.issubset(names_set) or bool(names_set & forbid_nterm):
                keep[s:e] = heavy[s:e]
                if rname in {"HIS", "DHI"} and (("HD1" in names_set) ^ ("HE2" in names_set)):
                    tautomer_atom = "HD1" if "HD1" in names_set else "HE2"
                    keep[s:e] |= bnames == tautomer_atom
                continue

        if rname in {"HIS", "DHI"}:
            has_hd1 = "HD1" in names_set
            has_he2 = "HE2" in names_set
            if has_hd1 and has_he2:
                keep[s:e] &= bnames != "HD1"
            elif not has_hd1 and not has_he2:
                keep[s:e] = heavy[s:e]
        elif (
            (rname in {"TYR", "DTY"} and "HH" not in names_set)
            or (rname in {"LYS", "DLY"} and not {"HZ1", "HZ2", "HZ3"}.issubset(names_set))
            or (rname in {"CYS", "DCY"} and b_idx not in dslf_blocks and "HG" not in names_set)
        ):
            keep[s:e] = heavy[s:e]

    return keep


_MONATOMIC_HALIDE_RES_ELEMENTS: frozenset[tuple[str, str]] = frozenset(
    {
        ("CL", "CL"),
        ("BR", "BR"),
        ("F", "F"),
        ("IOD", "I"),
    }
)


def _ensure_monatomic_halide_charges(
    atom_array: struc.AtomArray,
    is_polymer: np.ndarray,
) -> None:
    """Ensure integer ``charge`` exists and assign -1 to uncharged isolated halide anions."""
    n_atoms = atom_array.array_length()
    if "charge" in atom_array.get_annotation_categories():
        raw_charge = atom_array.get_annotation("charge")
        if isinstance(raw_charge, np.ma.MaskedArray):
            raw_charge = raw_charge.filled(0)
        charges = np.asarray(raw_charge, dtype=np.int64).copy()
    else:
        charges = np.zeros(n_atoms, dtype=np.int64)

    spans = _residue_spans(atom_array)
    n_blocks = min(len(spans) - 1, len(is_polymer))
    bonds = atom_array.bonds
    for b_idx in range(n_blocks):
        if bool(is_polymer[b_idx]):
            continue
        s, e = int(spans[b_idx]), int(spans[b_idx + 1])
        if e - s != 1:
            continue
        res_upper = str(atom_array.res_name[s]).strip().upper()
        elem_upper = str(atom_array.element[s]).strip().upper()
        if (res_upper, elem_upper) not in _MONATOMIC_HALIDE_RES_ELEMENTS:
            continue
        if bonds is not None and bonds.get_bonds(s)[0].size > 0:
            continue
        if int(charges[s]) == 0:
            charges[s] = -1

    atom_array.set_annotation("charge", charges)


def _populate_nonpolymer_bonds(
    atom_array: struc.AtomArray,
    is_polymer: np.ndarray,
    covalent_links: tuple[CovalentLink, ...],
) -> None:
    """Populate intra-residue bonds (with distance fallback for non-CCD HETATMs), covalent links, and halide charges."""
    ccd_bonds = struc.connect_via_residue_names(atom_array, inter_residue=False)
    if atom_array.bonds is None or atom_array.bonds.get_bond_count() == 0:
        atom_array.bonds = ccd_bonds
    else:
        # Preserve existing explicit bond orders while merging any missing CCD bonds per block.
        atom_array.bonds = ccd_bonds.merge(atom_array.bonds)
    bonds = atom_array.bonds
    assert bonds is not None
    starts = _residue_spans(atom_array)
    n_blocks = min(len(starts) - 1, len(is_polymer))
    existing_bonds = bonds.as_array()
    for b_idx in range(n_blocks):
        if bool(is_polymer[b_idx]):
            continue
        s, e = int(starts[b_idx]), int(starts[b_idx + 1])
        if e - s <= 1:
            continue
        has_intra = bool(
            existing_bonds.shape[0] > 0
            and np.any(
                (existing_bonds[:, 0] >= s)
                & (existing_bonds[:, 0] < e)
                & (existing_bonds[:, 1] >= s)
                & (existing_bonds[:, 1] < e)
            )
        )
        if not has_intra:
            inferred = struc.connect_via_distances(
                atom_array[s:e],
                default_bond_type=struc.BondType.SINGLE,
            )
            for atom_i, atom_j, _ in inferred.as_array():
                bonds.add_bond(
                    s + int(atom_i),
                    s + int(atom_j),
                    struc.BondType.SINGLE,
                )
    _add_covalent_links_to_bond_list(atom_array, covalent_links)
    _ensure_monatomic_halide_charges(atom_array, is_polymer)


def _all_ccd_resnames() -> frozenset[str]:
    global _CCD_RESNAME_SET
    if _CCD_RESNAME_SET is None:
        import biotite.structure.info as struc_info

        _CCD_RESNAME_SET = frozenset(str(name).upper() for name in struc_info.all_residues())
    return _CCD_RESNAME_SET


def _compute_tmol_surrogate_overrides(prepared: PreparedComplex) -> dict[int, str]:
    """Assign deterministic non-CCD 4+ char surrogate names to duplicate multi-atom HETATM blocks."""
    starts = _residue_spans(prepared.atom_array)
    n_blocks = len(prepared.block_types)
    by_resname: dict[str, list[int]] = defaultdict(list)
    for b_idx in range(n_blocks):
        if bool(prepared.is_polymer[b_idx]):
            continue
        if int(starts[b_idx + 1]) - int(starts[b_idx]) <= 1:
            continue
        by_resname[prepared.block_types[b_idx]].append(b_idx)

    used: set[str] = set(prepared.block_types) | set(_all_ccd_resnames())
    overrides: dict[int, str] = {}
    for orig, b_indices in sorted(by_resname.items()):
        if len(b_indices) <= 1:
            continue
        prefix = (orig[:2] if len(orig) >= 2 else f"{orig}X"[:2]).upper()
        for dup_idx, b_idx in enumerate(b_indices[1:], start=1):
            cand = f"{prefix}_{dup_idx}"
            if cand in used:
                suffix = 1
                while f"{prefix}_{dup_idx}_{suffix}" in used:
                    suffix += 1
                cand = f"{prefix}_{dup_idx}_{suffix}"
            used.add(cand)
            overrides[b_idx] = cand
    return overrides


def _get_tmol_resname_overrides(prepared: PreparedComplex) -> dict[int, str]:
    return _TMOL_RESNAME_OVERRIDES_BY_PREPARED.get(id(prepared), {})


def _apply_tmol_resname_overrides(
    atom_array: struc.AtomArray,
    is_polymer: np.ndarray,
    overrides: Mapping[int, str],
) -> None:
    """Apply surrogate residue names for tmol context/pose alignment without <U3 truncation."""
    if not overrides:
        return
    starts = _residue_spans(atom_array)
    n_blocks = len(starts) - 1
    if n_blocks != len(is_polymer):
        raise RuntimeError(
            f"Block count mismatch while applying tmol residue overrides: "
            f"{n_blocks} vs {len(is_polymer)}."
        )
    res_names = atom_array.res_name.astype(object).tolist()
    for b_idx, new_name in overrides.items():
        s, e = int(starts[b_idx]), int(starts[b_idx + 1])
        for a_idx in range(s, e):
            res_names[a_idx] = new_name
    width = max(5, max((len(str(name)) for name in res_names), default=3))
    atom_array.set_annotation("res_name", np.asarray(res_names, dtype=f"<U{width}"))


def _validate_pose_stack_block_alignment(
    pose_stack: Any,
    prepared: PreparedComplex,
) -> None:
    """Ensure tmol retained and typed every block from ``prepared`` without silent drops."""
    expected_blocks = len(prepared.numbering_map)
    actual_blocks = int(pose_stack.max_n_blocks)
    has_unassigned = bool((pose_stack.block_type_ind64 < 0).any().item())
    if actual_blocks == expected_blocks and not has_unassigned:
        return
    nonpoly_names = sorted(
        {
            prepared.block_types[b_idx]
            for b_idx in range(len(prepared.block_types))
            if not bool(prepared.is_polymer[b_idx])
        }
    )
    nonpoly_note = (
        f" Non-polymer block type(s) present: {', '.join(nonpoly_names)}."
        if nonpoly_names
        else ""
    )
    raise ValidationError(
        f"tmol PoseStack block alignment mismatch: expected {expected_blocks} block(s) "
        f"from prepared complex, got {actual_blocks} "
        f"(unassigned_blocks={has_unassigned}).{nonpoly_note}",
        hint=(
            "Re-run with --hetatm-policy warn_and_strip to strip unsupported "
            "cofactors/HETATMs, or inspect non-standard residue chemistry."
        ),
    )


def _get_or_build_pose_context(
    prepared: PreparedComplex,
    target_device: torch.device,
) -> Any:
    """Return a cached deterministic tmol PoseBuildContext for ``(prepared, target_device)``."""
    resolved_device = _coerce_device(target_device)
    cache_key = (id(prepared), resolved_device)
    cached = _POSE_BUILD_CONTEXT_BY_PREPARED.get(cache_key)
    if cached is not None:
        return cached

    sample_array = prepared.atom_array.copy()
    _ensure_biotite_get_residue_starts_compat()
    keep_mask = _sanitize_polymer_protonation_mask(prepared, sample_array)
    if not bool(np.all(keep_mask)):
        sample_array = sample_array[keep_mask]
    _populate_nonpolymer_bonds(sample_array, prepared.is_polymer, prepared.covalent_links)

    import tmol.io
    from tmol.ligand import LigandPreparationError

    prepared_id = id(prepared)
    existing_overrides = _TMOL_RESNAME_OVERRIDES_BY_PREPARED.get(prepared_id)
    overrides: dict[int, str] = (
        dict(existing_overrides) if existing_overrides is not None else {}
    )
    if overrides:
        _apply_tmol_resname_overrides(sample_array, prepared.is_polymer, overrides)

    try:
        try:
            ctx = tmol.io.build_context_from_atom_array(
                sample_array,
                prepare_ligands=True,
                ligand_seed=0,
                device=resolved_device,
            )
        except ValueError as exc:
            if existing_overrides is not None or not any(
                marker in str(exc) for marker in _INCOMPATIBLE_CONJUGATE_MARKERS
            ):
                raise
            candidate_overrides = _compute_tmol_surrogate_overrides(prepared)
            if not candidate_overrides:
                raise ValidationError(
                    f"Failed to prepare non-polymer HETATM ligand(s) in tmol: {exc}",
                    hint=(
                        "Verify ligand geometry and bond chemistry, or re-run with "
                        "--hetatm-policy warn_and_strip to exclude unsupported HETATMs."
                    ),
                ) from exc
            _apply_tmol_resname_overrides(
                sample_array, prepared.is_polymer, candidate_overrides
            )
            try:
                ctx = tmol.io.build_context_from_atom_array(
                    sample_array,
                    prepare_ligands=True,
                    ligand_seed=0,
                    device=resolved_device,
                )
            except (LigandPreparationError, ValueError) as retry_exc:
                raise ValidationError(
                    f"Failed to prepare non-polymer HETATM ligand(s) in tmol: {retry_exc}",
                    hint=(
                        "Verify ligand geometry and bond chemistry, or re-run with "
                        "--hetatm-policy warn_and_strip to exclude unsupported HETATMs."
                    ),
                ) from retry_exc
            overrides = candidate_overrides
    except LigandPreparationError as exc:
        raise ValidationError(
            f"Failed to prepare non-polymer HETATM ligand(s) in tmol: {exc}",
            hint=(
                "Verify ligand geometry and bond chemistry, or re-run with "
                "--hetatm-policy warn_and_strip to exclude unsupported HETATMs."
            ),
        ) from exc
    finally:
        _ensure_biotite_get_residue_starts_compat()

    if prepared_id not in _TMOL_RESNAME_OVERRIDES_BY_PREPARED:
        weakref.finalize(
            prepared, _TMOL_RESNAME_OVERRIDES_BY_PREPARED.pop, prepared_id, None
        )
    _TMOL_RESNAME_OVERRIDES_BY_PREPARED[prepared_id] = overrides

    _register_param_db(ctx.packed_block_types, ctx.parameter_database)
    if cache_key not in _POSE_BUILD_CONTEXT_BY_PREPARED:
        weakref.finalize(
            prepared, _POSE_BUILD_CONTEXT_BY_PREPARED.pop, cache_key, None
        )
    _POSE_BUILD_CONTEXT_BY_PREPARED[cache_key] = ctx
    return ctx


def build_pose_stack_from_prepared(
    prepared: PreparedComplex,
    coords: torch.Tensor,
    device: torch.device,
):
    """Construct a batched tmol PoseStack from a PreparedComplex and [A, 3] or [N, A, 3] coords."""
    if not isinstance(prepared, PreparedComplex):
        raise TypeError(
            f"prepared must be a PreparedComplex, got {type(prepared).__name__}."
        )
    target_device = _coerce_device(device)
    if not isinstance(coords, torch.Tensor):
        raise TypeError(f"coords must be a torch.Tensor, got {type(coords).__name__}.")

    if coords.ndim == 2:
        coords_3d = coords.unsqueeze(0)
    elif coords.ndim == 3:
        coords_3d = coords
    else:
        raise ValueError(
            f"coords must have shape [A, 3] or [N, A, 3], got {tuple(coords.shape)}."
        )

    expected_atoms = prepared.atom_array.array_length()
    if coords_3d.shape[0] == 0:
        raise ValueError("coords must contain at least one frame (N >= 1).")
    if coords_3d.shape[1:] != (expected_atoms, 3):
        raise ValueError(
            f"coords atom dimensions {tuple(coords_3d.shape[1:])} do not match "
            f"prepared.atom_array shape ({expected_atoms}, 3)."
        )
    if not coords_3d.is_floating_point():
        raise ValueError(f"coords must have a floating-point dtype, got {coords_3d.dtype}.")
    if coords_3d.numel() > 0 and not bool(torch.isfinite(coords_3d).all().item()):
        raise ValueError("coords must contain only finite coordinates.")

    coords_np = np.asarray(
        coords_3d.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy(),
        dtype=np.float32,
    )

    needs_ligand_prep = not bool(np.all(prepared.is_polymer))
    base_array = prepared.atom_array.copy()
    _ensure_biotite_get_residue_starts_compat()
    keep_mask = _sanitize_polymer_protonation_mask(prepared, base_array)
    if not bool(np.all(keep_mask)):
        base_array = base_array[keep_mask]
        coords_np = coords_np[:, keep_mask, :]
    build_context: Any | None = None
    if needs_ligand_prep:
        build_context = _get_or_build_pose_context(prepared, target_device)
        _populate_nonpolymer_bonds(base_array, prepared.is_polymer, prepared.covalent_links)
        _apply_tmol_resname_overrides(
            base_array, prepared.is_polymer, _get_tmol_resname_overrides(prepared)
        )

    if coords_np.shape[0] == 1:
        frame_array = base_array.copy()
        frame_array.coord = coords_np[0]
        biotite_struct: struc.AtomArray | struc.AtomArrayStack = frame_array
    else:
        frames = []
        for frame_coords in coords_np:
            frame_array = base_array.copy()
            frame_array.coord = frame_coords
            frames.append(frame_array)
        stacked = struc.stack(frames)
        if base_array.bonds is not None:
            stacked.bonds = base_array.bonds.copy()
        biotite_struct = stacked

    try:
        if needs_ligand_prep:
            assert build_context is not None
            pose_stack = tmol.pose_stack_from_atom_array(
                biotite_struct,
                optimize_hydrogens=False,
                context=build_context,
                find_additional_metal_coordination=False,
                device=target_device,
            )
            _register_param_db(
                pose_stack.packed_block_types, build_context.parameter_database
            )
            _validate_pose_stack_block_alignment(pose_stack, prepared)
            return pose_stack

        pose_stack = tmol.pose_stack_from_atom_array(
            biotite_struct,
            optimize_hydrogens=False,
            find_additional_metal_coordination=False,
            device=target_device,
        )
        _validate_pose_stack_block_alignment(pose_stack, prepared)
        return pose_stack
    finally:
        _ensure_biotite_get_residue_starts_compat()


@dataclass(frozen=True)
class _BlockTypeMetadata:
    is_heavy_atom: torch.Tensor
    ca_local_atom: torch.Tensor


def _build_block_type_metadata(pbt: Any, device: torch.device) -> _BlockTypeMetadata:
    element_by_type = {at.name: (at.element or "").upper() for at in pbt.chem_db.atom_types}
    is_heavy = torch.zeros((pbt.n_types, pbt.max_n_atoms), dtype=torch.bool, device=device)
    ca_local = torch.full((pbt.n_types,), -1, dtype=torch.long, device=device)

    for bt_idx, bt in enumerate(pbt.active_block_types):
        for atom_idx, atom in enumerate(bt.atoms):
            elem = element_by_type.get(atom.atom_type, "")
            if (
                elem not in ("", "H", "D")
                and not atom.atom_type.startswith("VIRT")
                and int(pbt.atom_is_hydrogen[bt_idx, atom_idx].item()) == 0
            ):
                is_heavy[bt_idx, atom_idx] = True
            if atom.name == "CA":
                ca_local[bt_idx] = atom_idx

    return _BlockTypeMetadata(is_heavy_atom=is_heavy, ca_local_atom=ca_local)


def _map_pose_atoms_to_blocks(
    pose_stack: Any,
    bt_meta: _BlockTypeMetadata,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-pose [P, A_pose] tensors of owning block index (-1 for pad) and heavy mask."""
    n_poses = pose_stack.n_poses
    max_n_atoms = pose_stack.max_n_pose_atoms
    device = pose_stack.device

    atom_block_idx = torch.full((n_poses, max_n_atoms), -1, dtype=torch.long, device=device)
    is_heavy = torch.zeros((n_poses, max_n_atoms), dtype=torch.bool, device=device)

    local_a = torch.arange(
        pose_stack.packed_block_types.max_n_atoms, dtype=torch.long, device=device
    ).view(1, 1, -1)
    real_block_atom = (pose_stack.block_type_ind64 >= 0).unsqueeze(-1) & (
        local_a < pose_stack.n_ats_per_block.unsqueeze(-1)
    )
    p_idx, b_idx, l_idx = torch.nonzero(real_block_atom, as_tuple=True)
    if p_idx.numel() == 0:
        return atom_block_idx, is_heavy

    a_idx = pose_stack.block_coord_offset64[p_idx, b_idx] + l_idx
    atom_block_idx[p_idx, a_idx] = b_idx
    bt_safe = pose_stack.block_type_ind64[p_idx, b_idx]
    is_heavy[p_idx, a_idx] = bt_meta.is_heavy_atom[bt_safe, l_idx]
    return atom_block_idx, is_heavy


def _extract_ca_anchors(
    pose_stack: Any,
    prepared: PreparedComplex,
    bt_meta: _BlockTypeMetadata,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = pose_stack.device
    is_poly = torch.as_tensor(prepared.is_polymer, dtype=torch.bool, device=device)
    bt0 = pose_stack.block_type_ind64[0]
    wt_ca_local = bt_meta.ca_local_atom[bt0.clamp_min(0)]
    has_ca = is_poly & (bt0 >= 0) & (wt_ca_local >= 0)
    ca_block_indices = torch.nonzero(has_ca, as_tuple=False).squeeze(-1)
    if ca_block_indices.numel() == 0:
        empty = torch.empty((0,), dtype=torch.long, device=device)
        return empty, empty

    wt_ca_atom_indices = (
        pose_stack.block_coord_offset64[0, ca_block_indices]
        + bt_meta.ca_local_atom[bt0[ca_block_indices]]
    )
    return ca_block_indices, wt_ca_atom_indices


def _pose_ca_atom_indices(
    pose_stack: Any,
    ca_block_indices: torch.Tensor,
    bt_meta: _BlockTypeMetadata,
) -> torch.Tensor:
    if ca_block_indices.numel() == 0:
        return torch.empty((pose_stack.n_poses, 0), dtype=torch.long, device=pose_stack.device)
    bt_for_ca = pose_stack.block_type_ind64[:, ca_block_indices]
    if bool((bt_for_ca < 0).any().item()):
        raise ValueError("Encountered padding block type at anchored C-alpha index.")
    local_ca = bt_meta.ca_local_atom[bt_for_ca]
    if bool((local_ca < 0).any().item()):
        raise ValueError("Mutated residue lacks backbone CA atom required for pair restraints.")
    return pose_stack.block_coord_offset64[:, ca_block_indices] + local_ca


def _slice_single_pose_tables(tables: Any, pose_idx: int) -> Any:
    """Extract an independent single-pose PackerEnergyTables slice for deterministic annealing."""
    n_poses = int(tables.pose_n_res.shape[0])
    n_res = int(tables.pose_n_res[pose_idx].item())
    n_rots = int(tables.pose_n_rotamers[pose_idx].item())
    rot_off = int(tables.pose_rotamer_offset[pose_idx].item())

    row_stride = (int(tables.neighbor_row_offsets.shape[0]) - 1) // n_poses
    row_base = pose_idx * row_stride
    row_slice = tables.neighbor_row_offsets[row_base : row_base + row_stride + 1]
    e_start = int(row_slice[0].item())
    e_end = int(row_slice[-1].item())

    oneb_offsets_p = tables.oneb_offsets[pose_idx : pose_idx + 1].clone()
    oneb_offsets_p[:, :n_res] -= rot_off

    if e_start == e_end:
        nco_p = tables.neighbor_chunk_offset_offsets[0:0]
        chunk_offsets_p = tables.chunk_offsets[0:0]
        energy2b_p = tables.energy2b[0:0]
    else:
        nco_slice = tables.neighbor_chunk_offset_offsets[e_start:e_end]
        co_start = int(nco_slice[0].item())
        if e_end < int(tables.neighbor_chunk_offset_offsets.shape[0]):
            co_end = int(tables.neighbor_chunk_offset_offsets[e_end].item())
        else:
            co_end = int(tables.chunk_offsets.shape[0])
        nco_p = nco_slice - co_start

        ch_slice = tables.chunk_offsets[co_start:co_end]
        valid_ch = ch_slice >= 0
        if bool(valid_ch.any().item()):
            e2_start = int(ch_slice[valid_ch].min().item())
            e2_bound = int(ch_slice[valid_ch].max().item()) + (
                tables.chunk_size * tables.chunk_size
            )
            e2_end = min(e2_bound, int(tables.energy2b.shape[0]))
            chunk_offsets_p = torch.where(valid_ch, ch_slice - e2_start, ch_slice)
            energy2b_p = tables.energy2b[e2_start:e2_end]
        else:
            chunk_offsets_p = ch_slice
            energy2b_p = tables.energy2b[0:0]

    return attr.evolve(
        tables,
        max_n_rotamers_per_pose=n_rots,
        pose_n_res=tables.pose_n_res[pose_idx : pose_idx + 1],
        pose_n_rotamers=tables.pose_n_rotamers[pose_idx : pose_idx + 1],
        pose_rotamer_offset=torch.zeros_like(tables.pose_rotamer_offset[pose_idx : pose_idx + 1]),
        nrotamers_for_res=tables.nrotamers_for_res[pose_idx : pose_idx + 1],
        oneb_offsets=oneb_offsets_p,
        res_for_rot=tables.res_for_rot[rot_off : rot_off + n_rots],
        neighbor_row_offsets=row_slice - e_start,
        neighbor_blocks=tables.neighbor_blocks[e_start:e_end],
        neighbor_chunk_offset_offsets=nco_p,
        chunk_offsets=chunk_offsets_p,
        energy1b=tables.energy1b[rot_off : rot_off + n_rots],
        energy2b=energy2b_p,
    )


def _pack_poses_deterministically(
    pose_stack: Any,
    sfxn: Any,
    task: PackerTask,
    *,
    base_seed: int,
    frame_indices: Sequence[int],
    n_anneal_trajectories: int = DEFAULT_ANNEAL_TRAJECTORIES,
) -> Any:
    """Pack a PoseStack sub-batch using independent per-pose RNG seeds matching frame indices."""
    device = pose_stack.device
    max_pack_chunk = _max_poses_per_packing_chunk(pose_stack)
    if pose_stack.n_poses > max_pack_chunk:
        packed_chunks = []
        for start in range(0, pose_stack.n_poses, max_pack_chunk):
            stop = min(start + max_pack_chunk, pose_stack.n_poses)
            sub_ps = _slice_pose_stack_for_packing(pose_stack, start, stop)
            sub_task = _slice_packer_task(task, start, stop)
            packed_chunks.append(
                _pack_poses_deterministically(
                    sub_ps,
                    sfxn,
                    sub_task,
                    base_seed=base_seed,
                    frame_indices=frame_indices[start:stop],
                    n_anneal_trajectories=n_anneal_trajectories,
                )
            )
        combined = PoseStackBuilder.from_poses(packed_chunks, device=device)
        if combined.coords.dtype == pose_stack.coords.dtype:
            return combined
        return attr.evolve(combined, coords=combined.coords.to(pose_stack.coords.dtype))

    set_task = SetPackerTask.from_packer_task(task)
    pbt = pose_stack.packed_block_types
    work_ps, rotamer_set = build_rotamers(pose_stack, set_task, pbt.chem_db)

    (
        energy_tables,
        rotamer_for_nonmolten_block,
        n_molten_blocks_per_pose,
        bc_rot_offset_for_molten_block,
        bc_rot_to_orig_rot,
        collapse,
        _bg_bg_energies,
        _end_time2,
        _end_time3,
    ) = _calculate_packer_energies(work_ps, sfxn, rotamer_set, set_task)

    max_n_molten = int(n_molten_blocks_per_pose.max().item()) if work_ps.n_poses > 0 else 0
    if max_n_molten == 0:
        rotamer_assignments = torch.empty(
            (work_ps.n_poses, 1, 0), dtype=torch.int32, device=device
        )
    else:
        max_table_res = int(energy_tables.nrotamers_for_res.shape[1])
        rotamer_assignments = torch.zeros(
            (work_ps.n_poses, 1, max_table_res), dtype=torch.int32, device=device
        )
        cuda = device.type == "cuda"
        devices_to_fork = [device] if cuda else []
        for p_idx in range(work_ps.n_poses):
            if int(energy_tables.pose_n_res[p_idx].item()) == 0:
                continue
            single_table = _slice_single_pose_tables(energy_tables, p_idx)
            pose_seed = int(base_seed) + int(frame_indices[p_idx])
            with torch.random.fork_rng(devices=devices_to_fork):
                torch.random.default_generator.manual_seed(pose_seed)
                if cuda:
                    with torch.cuda.device(device):
                        torch.cuda.manual_seed(pose_seed)
                _, single_assign = _anneal_on(
                    single_table,
                    device,
                    device,
                    n_anneal_trajectories,
                )
            rotamer_assignments[p_idx, 0, :] = single_assign[0, 0, :]

    packed_ps = _impose_top_rotamer_assignments(
        work_ps,
        rotamer_set,
        rotamer_for_nonmolten_block,
        n_molten_blocks_per_pose,
        bc_rot_offset_for_molten_block,
        bc_rot_to_orig_rot,
        rotamer_assignments,
    )

    if collapse is not None:
        assignment = _chosen_rotamer_for_block(
            work_ps,
            rotamer_for_nonmolten_block,
            n_molten_blocks_per_pose,
            bc_rot_offset_for_molten_block,
            bc_rot_to_orig_rot,
            rotamer_assignments[:, 0, :],
        )
        packed_ps = _write_group_members(packed_ps, rotamer_set, collapse, assignment)

    if packed_ps.coords.dtype == pose_stack.coords.dtype:
        return packed_ps
    return attr.evolve(packed_ps, coords=packed_ps.coords.to(pose_stack.coords.dtype))


class _RestrainedCartesianSfxnNetwork(torch.nn.Module):
    """Shell-masked Cartesian scoring module adding SE(3)-invariant CaPairRestraints."""

    def __init__(
        self,
        sfxn: Any,
        pose_stack: Any,
        coord_mask: torch.Tensor,
        restraints: CaPairRestraints,
        frame_indices: torch.Tensor,
        ca_atom_indices: torch.Tensor,
    ) -> None:
        super().__init__()
        # Omit constant frozen-exterior pair offset so CPU L-BFGS runs identically across chunk sizes.
        wpsm = sfxn.render_whole_pose_scoring_module(
            pose_stack,
            cuda_graph=False,
            movable_blocks=coord_mask,
            include_frozen_energy=False,
        )
        if hasattr(wpsm, "_cpu_pair_shards"):
            wpsm._cpu_pair_shards = 0
        self.whole_pose_scoring_module = wpsm

        self.pose_stack = pose_stack
        self.full_coords = pose_stack.coords.clone().detach()
        self.coord_mask = coord_mask.clone()
        self._coord_flat_idx = self.coord_mask.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
        self._all_coords_movable = self._coord_flat_idx.numel() == self.coord_mask.numel()

        self.masked_coords = torch.nn.Parameter(
            self.full_coords.view(-1, 3)[self._coord_flat_idx]
        )
        if self._all_coords_movable:
            self.full_coords = self.masked_coords.view_as(self.full_coords)

        pose_for_atom = torch.div(
            self._coord_flat_idx, self.full_coords.shape[1], rounding_mode="floor"
        )
        self.segment_ids = pose_for_atom.repeat_interleave(3)

        _, validated_frame_indices, validated_ca_atom_indices = restraints.validate_call_inputs(
            self.full_coords,
            frame_indices=frame_indices,
            ca_atom_indices=ca_atom_indices,
        )
        self._restraints = restraints
        self._frame_indices = validated_frame_indices
        self._ca_atom_indices = validated_ca_atom_indices

    def forward(self) -> torch.Tensor:
        if not self._all_coords_movable:
            self.full_coords = self.full_coords.detach()
            self.full_coords.view(-1, 3)[self._coord_flat_idx] = self.masked_coords

        energies = self.whole_pose_scoring_module(self.full_coords)
        if self._restraints.num_pairs > 0 and self._restraints.weight != 0.0:
            energies = energies + self._restraints(
                self.full_coords,
                frame_indices=self._frame_indices,
                ca_atom_indices=self._ca_atom_indices,
                validate=False,
            )
        return energies

    def pose_stack_from_dofs(self) -> Any:
        if self._all_coords_movable:
            coords = self.masked_coords.detach().view_as(self.full_coords).clone()
            return attr.evolve(self.pose_stack, coords=coords)
        coords = self.full_coords.detach().clone()
        coords.view(-1, 3)[self._coord_flat_idx] = self.masked_coords.detach()
        return attr.evolve(self.pose_stack, coords=coords)


def _minimize_pose_stack_restrained(
    *,
    sfxn: Any,
    pose_stack: Any,
    coord_mask: torch.Tensor,
    restraints: CaPairRestraints,
    frame_indices: torch.Tensor,
    ca_atom_indices_2d: torch.Tensor,
    config: Phase2Config,
) -> Any:
    network = _RestrainedCartesianSfxnNetwork(
        sfxn=sfxn,
        pose_stack=pose_stack,
        coord_mask=coord_mask,
        restraints=restraints,
        frame_indices=frame_indices,
        ca_atom_indices=ca_atom_indices_2d,
    )
    return _run_min(
        cast(Any, network),
        optimizer_cls=LBFGS_Armijo,
        optimizer_kwargs={
            "max_iter": config.max_min_iter,
            "atol": config.convergence_tol,
        },
        per_pose=True,
    )


def _is_cuda_oom(exc: BaseException, device: torch.device) -> bool:
    """Return True when ``exc`` is a CUDA out-of-memory error on a CUDA device."""
    if device.type != "cuda":
        return False
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def _recover_cuda_oom_and_halve(
    attempted_batch: int,
    device: torch.device,
    *,
    context: str,
) -> int | None:
    """Clear CUDA cache and return halved batch size, or None when already at batch_size == 1."""
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    if attempted_batch <= 1:
        return None
    next_batch = max(1, attempted_batch // 2)
    logger.warning(
        "CUDA out of memory during %s at batch_size=%d; retrying with batch_size=%d.",
        context,
        attempted_batch,
        next_batch,
    )
    return next_batch


def _resolve_batch_size(
    *,
    max_n_pose_atoms: int,
    config: Phase2Config,
    target_device: torch.device,
) -> int:
    if config.max_poses_per_batch is not None:
        return config.max_poses_per_batch
    vram_bytes: int | None = None
    if target_device.type == "cuda":
        vram_bytes = int(torch.cuda.get_device_properties(target_device).total_memory)
    return recommend_max_poses_per_batch(
        n_atoms=max(1, max_n_pose_atoms),
        vram_bytes=vram_bytes,
    )


def evaluate_pose_stack_energies(
    pose_stack: Any,
    device: torch.device,
    *,
    sfxn: Any = None,
    batch_size: int | None = None,
) -> tuple[float, ...]:
    """Evaluate unmasked full-weight beta2016 energies in float64 across pose chunks."""
    target_device = _coerce_device(device)
    if getattr(pose_stack, "device", None) != target_device:
        raise ValueError(
            f"pose_stack is on {getattr(pose_stack, 'device', None)}, expected {target_device}."
        )
    n_frames = int(pose_stack.n_poses)
    if n_frames < 1:
        raise ValueError("pose_stack must contain at least one pose (n_poses >= 1).")

    chunk_size = (
        _validate_int(batch_size, "batch_size", min_val=1)
        if batch_size is not None
        else _resolve_batch_size(
            max_n_pose_atoms=int(pose_stack.max_n_pose_atoms),
            config=Phase2Config(),
            target_device=target_device,
        )
    )
    eval_sfxn = (
        sfxn
        if sfxn is not None
        else _score_function_for_pbt(pose_stack.packed_block_types, target_device)
    )

    def _score_sub_stack(sub_ps: Any) -> list[float]:
        wpsm = eval_sfxn.render_whole_pose_scoring_module(sub_ps, cuda_graph=False)
        if hasattr(wpsm, "_cpu_pair_shards"):
            wpsm._cpu_pair_shards = 0
        with torch.no_grad():
            energies = wpsm(sub_ps.coords.detach().to(dtype=torch.float64)).detach()
        return [float(val) for val in energies.tolist()]

    def _run_eval_chunk(chunk_start: int, chunk_batch: int) -> list[float]:
        if chunk_start == 0 and chunk_batch == n_frames:
            sub_ps = pose_stack
        elif chunk_batch == 1:
            sub_ps = pose_stack.split(chunk_start)
        else:
            sub_ps = PoseStackBuilder.from_poses(
                [pose_stack.split(idx) for idx in range(chunk_start, chunk_start + chunk_batch)],
                device=target_device,
            )
        return _score_sub_stack(sub_ps)

    all_energies: list[float] = []
    current_chunk_size = max(1, chunk_size)
    start = 0
    while start < n_frames:
        cur_batch = min(current_chunk_size, n_frames - start)
        oom_hit = False
        try:
            chunk_energies = _run_eval_chunk(start, cur_batch)
        except RuntimeError as exc:
            if not _is_cuda_oom(exc, target_device) or cur_batch <= 1:
                raise
            traceback.clear_frames(exc.__traceback__)
            oom_hit = True
        if oom_hit:
            next_batch = _recover_cuda_oom_and_halve(
                cur_batch,
                target_device,
                context="evaluate_pose_stack_energies",
            )
            assert next_batch is not None
            current_chunk_size = next_batch
            continue
        all_energies.extend(chunk_energies)
        start += cur_batch
    return tuple(all_energies)


def settle_pose_stack(
    prepared: PreparedComplex,
    coords: torch.Tensor,
    config: Phase2Config,
    device: torch.device,
) -> Any:
    """Build a PoseStack from [A, 3] or [N, A, 3] coords and run Ca-Ca-restrained minimization."""
    if not isinstance(config, Phase2Config):
        raise TypeError(f"config must be a Phase2Config, got {type(config).__name__}.")
    target_device = _coerce_device(device)
    init_ps = build_pose_stack_from_prepared(prepared, coords, target_device)
    if config.max_min_iter <= 0:
        return init_ps

    pbt = init_ps.packed_block_types
    sfxn = _score_function_for_pbt(pbt, target_device)
    bt_meta = _build_block_type_metadata(pbt, target_device)
    atom_block_idx, _ = _map_pose_atoms_to_blocks(init_ps, bt_meta)
    coord_mask = atom_block_idx >= 0
    if not bool(coord_mask.any().item()):
        return init_ps

    ca_block_indices, wt_ca_atom_indices = _extract_ca_anchors(init_ps, prepared, bt_meta)
    all_blocks = frozenset(range(init_ps.max_n_blocks))
    restraints = CaPairRestraints.from_reference_coords(
        ref_coords=init_ps.coords,
        ca_atom_indices=wt_ca_atom_indices,
        ca_block_indices=ca_block_indices,
        shell_indices=all_blocks,
        max_distance=config.restraint_max_distance,
        coord_dev=config.restraint_coord_dev,
        weight=config.restraint_weight,
    )
    frame_tensor = torch.arange(init_ps.n_poses, dtype=torch.long, device=target_device)
    batch_size = _resolve_batch_size(
        max_n_pose_atoms=init_ps.max_n_pose_atoms,
        config=config,
        target_device=target_device,
    )
    def _run_settle_chunk(chunk_start: int, chunk_batch: int) -> Any:
        chunk_stop = chunk_start + chunk_batch
        if chunk_start == 0 and chunk_batch == init_ps.n_poses:
            sub_ps = init_ps
            sub_coord_mask = coord_mask
        else:
            sub_ps = (
                init_ps.split(chunk_start)
                if chunk_batch == 1
                else PoseStackBuilder.from_poses(
                    [init_ps.split(idx) for idx in range(chunk_start, chunk_stop)],
                    device=target_device,
                )
            )
            sub_atom_block_idx, _ = _map_pose_atoms_to_blocks(sub_ps, bt_meta)
            sub_coord_mask = sub_atom_block_idx >= 0
        sub_ca_atom_indices_2d = _pose_ca_atom_indices(sub_ps, ca_block_indices, bt_meta)
        return _minimize_pose_stack_restrained(
            sfxn=sfxn,
            pose_stack=sub_ps,
            coord_mask=sub_coord_mask,
            restraints=restraints,
            frame_indices=frame_tensor[chunk_start:chunk_stop],
            ca_atom_indices_2d=sub_ca_atom_indices_2d,
            config=config,
        )

    settled_chunks = []
    current_batch_size = max(1, batch_size)
    start = 0
    while start < init_ps.n_poses:
        cur_batch = min(current_batch_size, init_ps.n_poses - start)
        oom_hit = False
        try:
            settled_chunk = _run_settle_chunk(start, cur_batch)
        except RuntimeError as exc:
            if not _is_cuda_oom(exc, target_device) or cur_batch <= 1:
                raise
            traceback.clear_frames(exc.__traceback__)
            oom_hit = True
        if oom_hit:
            next_batch = _recover_cuda_oom_and_halve(
                cur_batch,
                target_device,
                context="settle_pose_stack",
            )
            assert next_batch is not None
            current_batch_size = next_batch
            continue
        settled_chunks.append(settled_chunk)
        start += cur_batch
    if len(settled_chunks) == 1:
        return settled_chunks[0]
    return PoseStackBuilder.from_poses(settled_chunks, device=target_device)


def _compute_exterior_drift(
    min_pose_stack: Any,
    wt_pose_stack: Any,
    frame_indices_tensor: torch.Tensor,
    ext_block_indices: torch.Tensor,
    max_ext_atoms_per_block: int,
    valid_ext_atom_mask: torch.Tensor,
) -> float:
    if ext_block_indices.numel() == 0:
        return 0.0
    device = min_pose_stack.device
    batch_size = min_pose_stack.n_poses
    local_a = torch.arange(max_ext_atoms_per_block, dtype=torch.long, device=device)

    frame_valid_mask = (
        valid_ext_atom_mask.unsqueeze(0).expand(batch_size, -1, -1)
        if valid_ext_atom_mask.ndim == 2
        else valid_ext_atom_mask[frame_indices_tensor]
    )
    mut_offsets = min_pose_stack.block_coord_offset64[:, ext_block_indices]
    mut_atom_ids_3d = mut_offsets.unsqueeze(-1) + local_a.view(1, 1, -1)
    wt_offsets = wt_pose_stack.block_coord_offset64[frame_indices_tensor][:, ext_block_indices]
    wt_atom_ids_3d = wt_offsets.unsqueeze(-1) + local_a.view(1, 1, -1)

    batch_idx, _, _ = torch.nonzero(frame_valid_mask, as_tuple=True)
    if batch_idx.numel() == 0:
        return 0.0
    mut_ext_coords = min_pose_stack.coords[batch_idx, mut_atom_ids_3d[frame_valid_mask]]
    wt_ext_coords = wt_pose_stack.coords[
        frame_indices_tensor[batch_idx], wt_atom_ids_3d[frame_valid_mask]
    ]
    return float((mut_ext_coords - wt_ext_coords).abs().max().item())


def _build_packer_task_for_chunk(
    chunk_init_ps: Any,
    sfxn: Any,
    prepared: PreparedComplex,
    shell_block_mask: torch.Tensor,
    chunk_mut_sets: Sequence[MutationSet | None],
    *,
    has_nucleic_acids: bool,
) -> PackerTask:
    device = chunk_init_ps.device
    batch_size = chunk_init_ps.n_poses
    real_blocks = chunk_init_ps.block_type_ind64 >= 0
    shell_mask_2d = shell_block_mask.unsqueeze(0).expand(batch_size, -1) & real_blocks

    task = PackerTask(chunk_init_ps, PackerPalette())
    task.disable_packing_by_block_mask(~shell_mask_2d)

    repack_mask = shell_mask_2d.clone()
    for p_idx, mut_set in enumerate(chunk_mut_sets):
        if mut_set is None:
            continue
        for mut in mut_set.mutations:
            b_idx = prepared.numbering_map.to_index(mut.residue_id)
            target_block = mut.mut_block.upper()
            if target_block == prepared.block_types[b_idx]:
                continue
            repack_mask[p_idx, b_idx] = False
            single_mask = torch.zeros_like(shell_mask_2d)
            single_mask[p_idx, b_idx] = True
            task.restrict_absent_name3s({target_block}, single_mask)

    task.restrict_to_repacking(repack_mask)

    param_db: ParameterDatabase = getattr(sfxn, "_param_db", None) or ParameterDatabase.get_default()
    task.add_conformer_sampler(
        create_dunbrack_sampler_from_database(param_db, device=device)
    )
    task.add_conformer_sampler(FixedAAChiSampler())
    task.add_conformer_sampler(IncludeCurrentSampler())
    if has_nucleic_acids:
        task.add_conformer_sampler(
            NaChiRotamerSampler.from_database(param_db, device=device)
        )
    _add_conjugated_group_sampler(task, chunk_init_ps)
    return task


def _perturb_shell_atoms(
    pose_stack: Any,
    bt_meta: _BlockTypeMetadata,
    shell_block_mask: torch.Tensor,
    frame_indices: Sequence[int],
    *,
    seed: int,
    sigma_angstrom: float,
) -> Any:
    """Add deterministic per-frame Gaussian noise strictly to shell real atoms."""
    device = pose_stack.device
    atom_block_idx, _ = _map_pose_atoms_to_blocks(pose_stack, bt_meta)
    shell_atom_mask = (atom_block_idx >= 0) & shell_block_mask[atom_block_idx.clamp_min(0)]
    perturbed_coords = pose_stack.coords.clone()
    for p_idx, frame_idx in enumerate(frame_indices):
        shell_atoms_p = torch.nonzero(shell_atom_mask[p_idx], as_tuple=False).squeeze(-1)
        if shell_atoms_p.numel() == 0:
            continue
        gen = torch.Generator(device=device).manual_seed(int(seed) + int(frame_idx))
        noise = (
            torch.randn(
                (shell_atoms_p.numel(), 3),
                generator=gen,
                device=device,
                dtype=perturbed_coords.dtype,
            )
            * sigma_angstrom
        )
        perturbed_coords[p_idx, shell_atoms_p] = (
            perturbed_coords[p_idx, shell_atoms_p] + noise
        )
    return attr.evolve(pose_stack, coords=perturbed_coords)


def _evaluate_branch_chunks(
    tasks: Sequence[tuple[int, MutationSet | None]],
    *,
    wt_split_frames: Sequence[Any],
    ensemble_pose_stack: Any,
    prepared: PreparedComplex,
    sfxn: Any,
    bt_meta: _BlockTypeMetadata,
    restraints: CaPairRestraints,
    shell_block_mask: torch.Tensor,
    antigen_block_mask: torch.Tensor,
    ca_block_indices: torch.Tensor,
    ext_block_indices: torch.Tensor,
    max_ext_atoms_per_block: int,
    valid_ext_atom_mask: torch.Tensor,
    config: Phase2Config,
    batch_size: int,
    has_nucleic_acids: bool,
) -> tuple[torch.Tensor, torch.Tensor, float, int]:
    """Pack, shell-restrained minimize, measure drift, and score bound/unbound in f64."""
    device = ensemble_pose_stack.device
    bound_chunks: list[torch.Tensor] = []
    unbound_chunks: list[torch.Tensor] = []
    max_drift = 0.0
    fa_rep_start = float(sfxn.get_weight(tmol.ScoreType.fa_ljrep).item())
    adjust_fa_rep = len(config.fa_rep_ramp) > 1 or config.fa_rep_ramp[0] != 1.0

    def _run_branch_chunk(
        slice_tasks: Sequence[tuple[int, MutationSet | None]],
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        chunk_frame_indices = [frame_idx for frame_idx, _ in slice_tasks]
        chunk_mut_sets = [mut_set for _, mut_set in slice_tasks]

        chunk_init_ps = PoseStackBuilder.from_poses(
            [wt_split_frames[f_idx] for f_idx in chunk_frame_indices],
            device=device,
        )
        if config.perturbation_sigma_angstrom > 0.0:
            init_bt_meta = (
                bt_meta
                if chunk_init_ps.packed_block_types is ensemble_pose_stack.packed_block_types
                else _build_block_type_metadata(chunk_init_ps.packed_block_types, device)
            )
            chunk_init_ps = _perturb_shell_atoms(
                chunk_init_ps,
                init_bt_meta,
                shell_block_mask,
                chunk_frame_indices,
                seed=config.seed,
                sigma_angstrom=config.perturbation_sigma_angstrom,
            )

        frame_tensor = torch.tensor(chunk_frame_indices, dtype=torch.long, device=device)
        current_ps = chunk_init_ps
        real_atom_mask: torch.Tensor | None = None
        safe_block_idx: torch.Tensor | None = None
        try:
            for stage_idx, frac in enumerate(config.fa_rep_ramp):
                if adjust_fa_rep:
                    sfxn.set_weight(tmol.ScoreType.fa_ljrep, fa_rep_start * frac)
                stage_mut_sets: Sequence[MutationSet | None] = (
                    chunk_mut_sets
                    if stage_idx == 0
                    else [None] * len(chunk_frame_indices)
                )
                stage_seed = config.seed + stage_idx * 10_007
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
                    frame_indices=chunk_frame_indices,
                )

                pack_bt_meta = (
                    bt_meta
                    if packed_ps.packed_block_types is ensemble_pose_stack.packed_block_types
                    else _build_block_type_metadata(packed_ps.packed_block_types, device)
                )
                atom_block_idx, _ = _map_pose_atoms_to_blocks(packed_ps, pack_bt_meta)
                real_atom_mask = atom_block_idx >= 0
                safe_block_idx = atom_block_idx.clamp_min(0)
                coord_mask = real_atom_mask & shell_block_mask[safe_block_idx]

                if config.max_min_iter > 0 and bool(coord_mask.any().item()):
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
                        config=config,
                    )
                else:
                    current_ps = packed_ps
        finally:
            if adjust_fa_rep:
                sfxn.set_weight(tmol.ScoreType.fa_ljrep, fa_rep_start)

        min_ps = current_ps
        assert real_atom_mask is not None and safe_block_idx is not None

        drift = _compute_exterior_drift(
            min_pose_stack=min_ps,
            wt_pose_stack=ensemble_pose_stack,
            frame_indices_tensor=frame_tensor,
            ext_block_indices=ext_block_indices,
            max_ext_atoms_per_block=max_ext_atoms_per_block,
            valid_ext_atom_mask=valid_ext_atom_mask,
        )

        # Evaluate unrestrained bound and rigid-translated unbound energies in float64 so
        # +10,000 A shifts do not introduce float32 cancellation inside intra-only terms.
        bound_coords_f64 = min_ps.coords.detach().to(dtype=torch.float64)
        antigen_atom_mask = real_atom_mask & antigen_block_mask[safe_block_idx]
        unbound_coords_f64 = bound_coords_f64.clone()
        unbound_coords_f64[:, :, 0] = torch.where(
            antigen_atom_mask,
            unbound_coords_f64[:, :, 0] + config.unbound_translation_angstrom,
            unbound_coords_f64[:, :, 0],
        )

        wpsm = sfxn.render_whole_pose_scoring_module(min_ps, cuda_graph=False)
        if hasattr(wpsm, "_cpu_pair_shards"):
            wpsm._cpu_pair_shards = 0

        with torch.no_grad():
            e_bound_terms = (
                wpsm(bound_coords_f64, sum_terms=False, apply_weights=True).detach().T
            )
            e_unbound_terms = (
                wpsm(unbound_coords_f64, sum_terms=False, apply_weights=True).detach().T
            )
        return e_bound_terms, e_unbound_terms, drift

    current_batch_size = max(1, batch_size)
    start = 0
    while start < len(tasks):
        cur_batch = min(current_batch_size, len(tasks) - start)
        stop = start + cur_batch
        oom_hit = False
        try:
            e_bound_terms, e_unbound_terms, drift = _run_branch_chunk(tasks[start:stop])
        except RuntimeError as exc:
            if not _is_cuda_oom(exc, device) or cur_batch <= 1:
                raise
            traceback.clear_frames(exc.__traceback__)
            oom_hit = True
        if oom_hit:
            next_batch = _recover_cuda_oom_and_halve(
                cur_batch,
                device,
                context="Phase-2 scoring",
            )
            assert next_batch is not None
            current_batch_size = next_batch
            continue

        max_drift = max(max_drift, drift)
        bound_chunks.append(e_bound_terms)
        unbound_chunks.append(e_unbound_terms)
        start = stop

    return torch.cat(bound_chunks, dim=0), torch.cat(unbound_chunks, dim=0), max_drift, current_batch_size


def _is_compatible_default_db_target(actual_block: str, target_name3: str) -> bool:
    """Check default PackerPalette exchange compatibility for non-standard polymer blocks."""
    chem_db = ParameterDatabase.get_default().chemical
    orig_types = [
        rt
        for rt in chem_db.residues
        if rt.name3 == actual_block
        and rt.properties.polymer.is_polymer
        and rt.properties.protonation.protonation_state != DEPROTONATED_STATE
    ]
    target_types = [
        rt
        for rt in chem_db.residues
        if rt.name3 == target_name3
        and rt.properties.is_canonical
        and rt.properties.polymer.is_polymer
        and rt.properties.protonation.protonation_state != DEPROTONATED_STATE
    ]
    for orig_rt in orig_types:
        orig_poly = orig_rt.properties.polymer
        orig_conns = tuple(c.name for c in orig_rt.connections)
        for alt_rt in target_types:
            alt_poly = alt_rt.properties.polymer
            alt_conns = tuple(c.name for c in alt_rt.connections)
            if (
                alt_poly.polymer_type != orig_poly.polymer_type
                or alt_poly.backbone_type != orig_poly.backbone_type
                or alt_conns != orig_conns
            ):
                continue
            if alt_poly.sidechain_chirality == orig_poly.sidechain_chirality:
                return True
            if orig_poly.polymer_type == "amino_acid" and (
                (orig_poly.sidechain_chirality == "l" and alt_poly.sidechain_chirality == "achiral")
                or (orig_poly.sidechain_chirality == "achiral" and alt_poly.sidechain_chirality == "l")
                or (orig_poly.sidechain_chirality == "d" and alt_poly.sidechain_chirality == "achiral")
            ):
                return True
    return False


def validate_phase2_mutation_targets(
    prepared: PreparedComplex,
    mutation_sets: Sequence[MutationSet],
) -> None:
    """Validate that mutant targets are packable and respect covalent links before settle/packing."""
    if not mutation_sets:
        return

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

    for mut_set in mutation_sets:
        for mut in mut_set.mutations:
            b_idx = prepared.numbering_map.to_index(mut.residue_id)
            actual_block = prepared.block_types[b_idx]
            target_name3 = mut.mut_block.upper()
            rid_str = mut.residue_id.format()

            if b_idx in disulfide_blocks and target_name3 != actual_block:
                raise ValidationError(
                    f"Cannot mutate disulfide-bonded cysteine {rid_str} from '{actual_block}' to '{target_name3}'.",
                    hint=(
                        "Disulfide-bonded cysteines (CYD) participate in an inter-residue covalent bond "
                        "and cannot be mutated to another residue type under the default PackerPalette."
                    ),
                )
            if b_idx in glycosidic_blocks and target_name3 != actual_block:
                raise ValidationError(
                    f"Cannot mutate covalently conjugated residue {rid_str} from '{actual_block}' to '{target_name3}'.",
                    hint="Covalently glycosylated blocks cannot be mutated to another chemical block.",
                )
            if target_name3 == actual_block:
                continue
            if not prepared.is_polymer[b_idx]:
                raise ValidationError(
                    f"Cannot mutate non-polymer block {rid_str} ('{actual_block}') to '{target_name3}'.",
                    hint="Phase-2 packing only supports identity mutations on polymer residues.",
                )

            if actual_block in _STANDARD_AA_NAME3S:
                compatible = target_name3 in _STANDARD_AA_NAME3S
            elif actual_block in _DNA_NAME3S:
                compatible = target_name3 in _DNA_NAME3S
            elif actual_block in _RNA_NAME3S:
                compatible = target_name3 in _RNA_NAME3S
            else:
                compatible = _is_compatible_default_db_target(actual_block, target_name3)

            if not compatible:
                raise ValidationError(
                    f"Unsupported or non-packable mutant block '{target_name3}' at {rid_str} "
                    f"(wild-type '{actual_block}').",
                    hint=(
                        "Specify a canonical packable target compatible with the default PackerPalette "
                        "(e.g., one of the 20 standard L-amino acids for protein positions)."
                    ),
                )


def _validate_inputs(
    prepared: PreparedComplex,
    ensemble_pose_stack: Any,
    mutation_sets: Sequence[MutationSet],
    config: Phase2Config,
    target_device: torch.device,
    *,
    allow_interface_breaks: bool,
) -> None:
    if not isinstance(prepared, PreparedComplex):
        raise TypeError(
            f"prepared must be a PreparedComplex, got {type(prepared).__name__}."
        )
    if not isinstance(config, Phase2Config):
        raise TypeError(f"config must be a Phase2Config, got {type(config).__name__}.")
    if getattr(ensemble_pose_stack, "device", None) != target_device:
        raise ValueError(
            f"ensemble_pose_stack is on {getattr(ensemble_pose_stack, 'device', None)}, "
            f"expected {target_device}."
        )
    if ensemble_pose_stack.n_poses < 1:
        raise ValueError("ensemble_pose_stack must contain at least one frame (n_poses >= 1).")
    if ensemble_pose_stack.max_n_blocks != len(prepared.numbering_map):
        raise ValueError(
            f"ensemble_pose_stack block count ({ensemble_pose_stack.max_n_blocks}) does not "
            f"match PreparedComplex block count ({len(prepared.numbering_map)})."
        )
    if ensemble_pose_stack.n_poses > 1:
        bt_ind = ensemble_pose_stack.block_type_ind64
        first_bt = bt_ind[0:1].expand_as(bt_ind)
        if not torch.equal(bt_ind, first_bt):
            if not torch.equal(bt_ind >= 0, first_bt >= 0):
                raise ValueError(
                    "All frames in ensemble_pose_stack must share identical per-block chemical name3 topology."
                )
            pbt = ensemble_pose_stack.packed_block_types
            active_bts = pbt.active_block_types
            bt_ind_cpu = bt_ind.detach().to(device="cpu").tolist()
            ref_name3 = [
                None if idx < 0 else active_bts[idx].name3 for idx in bt_ind_cpu[0]
            ]
            for frame_row in bt_ind_cpu[1:]:
                frame_name3 = [
                    None if idx < 0 else active_bts[idx].name3 for idx in frame_row
                ]
                if frame_name3 != ref_name3:
                    raise ValueError(
                        "All frames in ensemble_pose_stack must share identical per-block chemical name3 topology."
                    )
    if not prepared.paratope_block_indices or not prepared.antigen_block_indices:
        raise ValidationError(
            "PreparedComplex must contain non-empty paratope and antigen block sets.",
            hint="Assign distinct non-empty paratope_chains and antigen_chains in ComplexSpec.",
        )

    for mut_set in mutation_sets:
        if not isinstance(mut_set, MutationSet):
            raise TypeError(
                f"mutation_sets entries must be MutationSet, got {type(mut_set).__name__}."
            )
        validate_mutation_set(
            prepared,
            mut_set,
            allow_interface_breaks=allow_interface_breaks,
            break_radius_angstrom=config.shell_radius,
        )

    validate_phase2_mutation_targets(prepared, mutation_sets)
    if not mutation_sets:
        return

    pbt = ensemble_pose_stack.packed_block_types
    supported_name3 = {bt.name3 for bt in pbt.active_block_types}
    n_allowed, allowed_bts, _ = PackerPalette().block_types_from_original(
        pbt,
        ensemble_pose_stack.block_type_ind64,
    )
    n_allowed_cpu = n_allowed.detach().to(device="cpu").tolist()
    allowed_bts_cpu = allowed_bts.detach().to(device="cpu").tolist()
    bt_ind_cpu = ensemble_pose_stack.block_type_ind64.detach().to(device="cpu").tolist()
    active_bts = pbt.active_block_types
    n_poses = ensemble_pose_stack.n_poses

    checked_targets: set[tuple[int, str]] = set()
    for mut_set in mutation_sets:
        for mut in mut_set.mutations:
            b_idx = prepared.numbering_map.to_index(mut.residue_id)
            target_name3 = mut.mut_block.upper()
            check_key = (b_idx, target_name3)
            if check_key in checked_targets:
                continue
            checked_targets.add(check_key)

            rid_str = mut.residue_id.format()
            if target_name3 not in supported_name3:
                raise ValidationError(
                    f"Unsupported mutant block '{target_name3}' at {rid_str}.",
                    hint="Specify a standard amino-acid or database-supported chemical block.",
                )
            for p_idx in range(n_poses):
                n_choices = max(0, int(n_allowed_cpu[p_idx][b_idx]))
                allowed_indices = allowed_bts_cpu[p_idx][b_idx][:n_choices]
                allowed_name3s = {
                    active_bts[idx].name3 for idx in allowed_indices if idx >= 0
                }
                if target_name3 not in allowed_name3s:
                    orig_bt_idx = int(bt_ind_cpu[p_idx][b_idx])
                    orig_name = (
                        active_bts[orig_bt_idx].name
                        if orig_bt_idx >= 0
                        else prepared.block_types[b_idx]
                    )
                    raise ValidationError(
                        f"Target mutant block '{target_name3}' is not packable at {rid_str} ({orig_name}).",
                        hint=f"Allowed packable block types at {rid_str}: {sorted(allowed_name3s)}.",
                    )


def _resolve_shell_groups_for_ensemble(
    *,
    ensemble_pose_stack: Any,
    prepared: PreparedComplex,
    mutation_sets: Sequence[MutationSet],
    atom_block_idx: torch.Tensor,
    is_heavy: torch.Tensor,
    shell_radius: float,
) -> list[ShellGroup]:
    """Group mutations by shared neighborhood shell across potentially tautomer-varying frames."""
    n_frames = ensemble_pose_stack.n_poses
    heavy_mask_0 = is_heavy[0]
    heavy_block_idx_0 = atom_block_idx[0, heavy_mask_0]

    heavy_coords: torch.Tensor | None = None
    if n_frames == 1 or bool(
        (is_heavy == heavy_mask_0.unsqueeze(0)).all().item()
        and (atom_block_idx == atom_block_idx[0:1]).all().item()
    ):
        heavy_coords = ensemble_pose_stack.coords[:, heavy_mask_0, :]
    else:
        per_frame_heavy_coords: list[torch.Tensor] = []
        for f_idx in range(n_frames):
            f_mask = is_heavy[f_idx]
            if not torch.equal(atom_block_idx[f_idx, f_mask], heavy_block_idx_0):
                per_frame_heavy_coords = []
                break
            per_frame_heavy_coords.append(ensemble_pose_stack.coords[f_idx, f_mask, :])
        if per_frame_heavy_coords:
            heavy_coords = torch.stack(per_frame_heavy_coords, dim=0)

    if heavy_coords is not None:
        return group_mutations_by_shell(
            mutation_sets=mutation_sets,
            numbering_map=prepared.numbering_map,
            heavy_coords=heavy_coords,
            heavy_block_idx=heavy_block_idx_0,
            radius_angstrom=shell_radius,
            covalent_links=prepared.covalent_links,
        )

    per_frame_data = [
        (
            ensemble_pose_stack.coords[f_idx, is_heavy[f_idx], :],
            atom_block_idx[f_idx, is_heavy[f_idx]],
        )
        for f_idx in range(n_frames)
    ]
    shell_cache: dict[frozenset[int], frozenset[int]] = {}
    grouped: dict[frozenset[int], list[MutationSet]] = {}
    for mut_set in mutation_sets:
        target_indices = tuple(
            prepared.numbering_map.to_index(mut.residue_id) for mut in mut_set.mutations
        )
        target_key = frozenset(target_indices)
        shell = shell_cache.get(target_key)
        if shell is None:
            union_blocks: set[int] = set()
            for f_coords, f_block_idx in per_frame_data:
                union_blocks |= resolve_shell(
                    heavy_coords=f_coords,
                    heavy_block_idx=f_block_idx,
                    target_block_indices=target_indices,
                    radius_angstrom=shell_radius,
                    covalent_links=prepared.covalent_links,
                )
            shell = frozenset(union_blocks)
            shell_cache[target_key] = shell
        grouped.setdefault(shell, []).append(mut_set)
    return [
        ShellGroup(shell_indices=shell, mutation_sets=tuple(items))
        for shell, items in grouped.items()
    ]


def score_phase2_ensemble(
    prepared: PreparedComplex,
    ensemble_pose_stack,
    mutation_sets: Sequence[MutationSet],
    config: Phase2Config,
    device: torch.device | str,
    *,
    allow_interface_breaks: bool = False,
) -> tuple[list[DdGResult], Phase2Stats]:
    """Pack, shell-restrained minimize, and score WT + mutant ensembles in tmol beta2016."""
    target_device = _coerce_device(device)
    _validate_inputs(
        prepared=prepared,
        ensemble_pose_stack=ensemble_pose_stack,
        mutation_sets=mutation_sets,
        config=config,
        target_device=target_device,
        allow_interface_breaks=allow_interface_breaks,
    )

    if not mutation_sets:
        return [], Phase2Stats(wt_shell_evaluations=0, max_abs_exterior_drift=0.0)

    pbt = ensemble_pose_stack.packed_block_types
    sfxn = _score_function_for_pbt(pbt, target_device)
    score_type_names = [st.name for st in sfxn.all_score_types()]
    active_term_indices = [
        idx for idx, name in enumerate(score_type_names) if name != "constraint"
    ]
    inter_term_indices = [
        idx for idx in active_term_indices if score_type_names[idx] not in _INTRA_ONLY_SCORE_TYPES
    ]

    batch_size = _resolve_batch_size(
        max_n_pose_atoms=ensemble_pose_stack.max_n_pose_atoms,
        config=config,
        target_device=target_device,
    )

    n_frames = ensemble_pose_stack.n_poses
    n_blocks = ensemble_pose_stack.max_n_blocks
    bt_meta = _build_block_type_metadata(pbt, target_device)
    atom_block_idx, is_heavy = _map_pose_atoms_to_blocks(ensemble_pose_stack, bt_meta)
    shell_groups = _resolve_shell_groups_for_ensemble(
        ensemble_pose_stack=ensemble_pose_stack,
        prepared=prepared,
        mutation_sets=mutation_sets,
        atom_block_idx=atom_block_idx,
        is_heavy=is_heavy,
        shell_radius=config.shell_radius,
    )

    ca_block_indices, wt_ca_atom_indices = _extract_ca_anchors(
        ensemble_pose_stack, prepared, bt_meta
    )
    wt_ca_atom_indices_2d = _pose_ca_atom_indices(
        ensemble_pose_stack, ca_block_indices, bt_meta
    )
    if bool((wt_ca_atom_indices_2d == wt_ca_atom_indices.unsqueeze(0)).all().item()):
        restraint_ref_coords = ensemble_pose_stack.coords
        restraint_ca_atom_indices = wt_ca_atom_indices
    else:
        batch_rows = torch.arange(n_frames, dtype=torch.long, device=target_device).unsqueeze(1)
        restraint_ref_coords = ensemble_pose_stack.coords[batch_rows, wt_ca_atom_indices_2d]
        restraint_ca_atom_indices = torch.arange(
            ca_block_indices.numel(), dtype=torch.long, device=target_device
        )

    antigen_block_mask = torch.zeros((n_blocks,), dtype=torch.bool, device=target_device)
    if prepared.antigen_block_indices:
        antigen_block_mask[sorted(prepared.antigen_block_indices)] = True

    has_nucleic_acids = any(
        bt.properties.polymer.polymer_type in ("rna", "dna") for bt in pbt.active_block_types
    )
    wt_split_frames = [ensemble_pose_stack.split(f_idx) for f_idx in range(n_frames)]

    # Track output positions across equal MutationSet instances cleanly in original input order.
    positions_by_mut: dict[MutationSet, deque[int]] = defaultdict(deque)
    for out_idx, mut_set in enumerate(mutation_sets):
        positions_by_mut[mut_set].append(out_idx)
    ordered_results: list[DdGResult | None] = [None] * len(mutation_sets)

    wt_shell_evaluations = 0
    max_abs_exterior_drift = 0.0

    for shell_group in shell_groups:
        wt_shell_evaluations += 1
        shell_block_mask = torch.zeros((n_blocks,), dtype=torch.bool, device=target_device)
        if shell_group.shell_indices:
            shell_block_mask[sorted(shell_group.shell_indices)] = True

        ext_blocks = ~shell_block_mask & (ensemble_pose_stack.block_type_ind64[0] >= 0)
        ext_block_indices = torch.nonzero(ext_blocks, as_tuple=False).squeeze(-1)
        if ext_block_indices.numel() > 0:
            n_at_ext = ensemble_pose_stack.n_ats_per_block[:, ext_block_indices]
            max_ext_atoms_per_block = int(n_at_ext.max().item())
            local_a = torch.arange(max_ext_atoms_per_block, dtype=torch.long, device=target_device)
            valid_ext_atom_mask = local_a.view(1, 1, -1) < n_at_ext.unsqueeze(-1)
        else:
            max_ext_atoms_per_block = 0
            valid_ext_atom_mask = torch.empty(
                (n_frames, 0, 0), dtype=torch.bool, device=target_device
            )

        restraints = CaPairRestraints.from_reference_coords(
            ref_coords=restraint_ref_coords,
            ca_atom_indices=restraint_ca_atom_indices,
            ca_block_indices=ca_block_indices,
            shell_indices=shell_group.shell_indices,
            max_distance=config.restraint_max_distance,
            coord_dev=config.restraint_coord_dev,
            weight=config.restraint_weight,
        )

        shell_cfg = _effective_shell_phase2_config(
            prepared, shell_group.shell_indices, config
        )

        # Evaluate WT branch once for this shared shell across all ensemble frames.
        wt_tasks = [(f_idx, None) for f_idx in range(n_frames)]
        wt_bound_terms, wt_unbound_terms, wt_drift, batch_size = _evaluate_branch_chunks(
            wt_tasks,
            wt_split_frames=wt_split_frames,
            ensemble_pose_stack=ensemble_pose_stack,
            prepared=prepared,
            sfxn=sfxn,
            bt_meta=bt_meta,
            restraints=restraints,
            shell_block_mask=shell_block_mask,
            antigen_block_mask=antigen_block_mask,
            ca_block_indices=ca_block_indices,
            ext_block_indices=ext_block_indices,
            max_ext_atoms_per_block=max_ext_atoms_per_block,
            valid_ext_atom_mask=valid_ext_atom_mask,
            config=shell_cfg,
            batch_size=batch_size,
            has_nucleic_acids=has_nucleic_acids,
        )
        max_abs_exterior_drift = max(max_abs_exterior_drift, wt_drift)

        # Evaluate all Mutant poses belonging to this shared shell in batched PoseStack chunks.
        mut_tasks: list[tuple[int, MutationSet | None]] = [
            (f_idx, mut_set)
            for mut_set in shell_group.mutation_sets
            for f_idx in range(n_frames)
        ]
        mut_bound_terms, mut_unbound_terms, mut_drift, batch_size = _evaluate_branch_chunks(
            mut_tasks,
            wt_split_frames=wt_split_frames,
            ensemble_pose_stack=ensemble_pose_stack,
            prepared=prepared,
            sfxn=sfxn,
            bt_meta=bt_meta,
            restraints=restraints,
            shell_block_mask=shell_block_mask,
            antigen_block_mask=antigen_block_mask,
            ca_block_indices=ca_block_indices,
            ext_block_indices=ext_block_indices,
            max_ext_atoms_per_block=max_ext_atoms_per_block,
            valid_ext_atom_mask=valid_ext_atom_mask,
            config=shell_cfg,
            batch_size=batch_size,
            has_nucleic_acids=has_nucleic_acids,
        )
        max_abs_exterior_drift = max(max_abs_exterior_drift, mut_drift)

        wt_dg_bind_terms = wt_bound_terms - wt_unbound_terms
        mut_dg_bind_terms = mut_bound_terms - mut_unbound_terms

        for m_idx, mut_set in enumerate(shell_group.mutation_sets):
            row_start = m_idx * n_frames
            row_stop = row_start + n_frames
            m_dg_bind = mut_dg_bind_terms[row_start:row_stop]
            m_unbound = mut_unbound_terms[row_start:row_stop]

            ddg_terms_per_frame = m_dg_bind - wt_dg_bind_terms
            stab_terms_per_frame = m_unbound - wt_unbound_terms

            per_frame_ddg = ddg_terms_per_frame[:, inter_term_indices].sum(dim=1).tolist()
            per_frame_ddg_float = [float(val) for val in per_frame_ddg]
            per_frame_stab = stab_terms_per_frame[:, active_term_indices].sum(dim=1)

            ddg_raw = float(sum(per_frame_ddg_float) / n_frames)
            ddg_stability_raw = float(per_frame_stab.mean().item())
            ddg_median = float(np.median(per_frame_ddg_float))
            if n_frames > 1:
                ddg_std = float(np.std(per_frame_ddg_float, ddof=1))
                ddg_sem = float(ddg_std / math.sqrt(n_frames))
            else:
                ddg_std = 0.0
                ddg_sem = 0.0

            mean_iface_deltas = ddg_terms_per_frame.mean(dim=0)
            mean_stab_deltas = stab_terms_per_frame.mean(dim=0)
            per_term_interface_deltas = {
                score_type_names[idx]: float(mean_iface_deltas[idx].item())
                for idx in inter_term_indices
            }
            per_term_stability_deltas = {
                score_type_names[idx]: float(mean_stab_deltas[idx].item())
                for idx in active_term_indices
            }

            result = DdGResult(
                mutation_set=mut_set,
                ddg_raw=ddg_raw,
                ddg_stability_raw=ddg_stability_raw,
                ddg_std=ddg_std,
                ddg_sem=ddg_sem,
                ddg_median=ddg_median,
                per_frame_ddg=per_frame_ddg_float,
                per_term_interface_deltas=per_term_interface_deltas,
                per_term_stability_deltas=per_term_stability_deltas,
            )
            out_pos = positions_by_mut[mut_set].popleft()
            ordered_results[out_pos] = result

    final_results = [res for res in ordered_results if res is not None]
    stats = Phase2Stats(
        wt_shell_evaluations=wt_shell_evaluations,
        max_abs_exterior_drift=max_abs_exterior_drift,
    )
    return final_results, stats
