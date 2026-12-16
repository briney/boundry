"""Mode 2 iterative beam-search affinity optimization with two-stage epistasis and stability guard."""

from __future__ import annotations

import csv
import io
import itertools
import json
import logging
import math
import os
import tempfile
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import torch

from boundry.core.cache import EnsembleCache
from boundry.core.errors import (
    RuntimeEnvironmentError,
    ValidationError,
    WildTypeMismatchError,
)
from boundry.core.prep import PreparedComplex, prepare_complex, validate_mutation_set
from boundry.core.runtime import recommend_max_poses_per_batch
from boundry.core.types import (
    ComplexSpec,
    DdGResult,
    HetatmPolicy,
    Mutation,
    MutationSet,
    ResidueId,
)
from boundry.ensembles.base import EnsembleResult, ProtocolConfig, parse_protocol_config
from boundry.scoring.gam import GamModel, normalize_gam_split
from boundry.scoring.phase2 import (
    Phase2Config,
    score_phase2_ensemble,
    validate_phase2_mutation_targets,
)
from boundry.scoring.shell import group_mutations_by_shell
from boundry.workflows.design import (
    STANDARD_AMINO_ACIDS_3,
    LeadMaterializationMode,
    LiabilityFilterConfig,
    check_sequence_liabilities,
    detect_helical_block_indices,
    enumerate_single_site_mutations,
    materialize_lead_pdb,
    normalize_allowed_amino_acids,
    parse_residue_id,
    resolve_designable_positions,
)
from boundry.workflows.score import (
    _detect_runtime_or_raise,
    _extract_heavy_coords_and_blocks,
    _generate_from_prepared,
    _merge_phase2_config,
    _normalize_mutation_sets,
    _require_tmol_runtime,
    _resolve_gam_model,
)

_GAM_LOGGER = logging.getLogger("boundry.scoring.gam")
_VALID_LEAD_MODES: frozenset[str] = frozenset(("parent_backbone_relax", "medoid_frame"))

_CANDIDATE_RECORD_FIELDS: tuple[str, ...] = (
    "round_idx",
    "parent_lead_id",
    "incremental_mutations",
    "cumulative_mutations",
    "ddg_raw",
    "ddg_gam",
    "ddg_stability_raw",
    "ddg_std",
    "ddg_sem",
    "ddg_median",
    "incremental_objective",
    "cumulative_ddg",
    "ranking_score",
    "passed_stability",
    "selected_for_beam",
)


def _validate_positive_int(value: Any, *, name: str, min_val: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValidationError(
            f"{name} must be an integer, got {type(value).__name__}.",
            hint=f"Specify an integer >= {min_val} for {name}.",
        )
    ival = int(value)
    if ival < min_val:
        raise ValidationError(
            f"{name} must be >= {min_val}, got {ival}.",
            hint=f"Specify an integer >= {min_val} for {name}.",
        )
    return ival


def _validate_finite_float(
    value: Any,
    *,
    name: str,
    strictly_positive: bool = False,
    non_negative: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
        raise ValidationError(
            f"{name} must be a finite real number, got {value!r}.",
            hint=f"Provide a finite number for {name}.",
        )
    fval = float(value)
    if strictly_positive and fval <= 0.0:
        raise ValidationError(
            f"{name} must be positive, got {fval!r}.",
            hint=f"Provide a value > 0.0 for {name}.",
        )
    if non_negative and fval < 0.0:
        raise ValidationError(
            f"{name} must be non-negative, got {fval!r}.",
            hint=f"Provide a value >= 0.0 for {name}.",
        )
    return fval


def _validate_optional_path(value: Path | str | None, *, name: str) -> Path | None:
    if value is None:
        return None
    if isinstance(value, Path):
        return value
    if isinstance(value, str):
        if not value.strip():
            raise ValidationError(
                f"{name} cannot be an empty string.",
                hint=f"Pass a valid directory path or None for {name}.",
            )
        return Path(value)
    raise TypeError(f"{name} must be a Path, str, or None, got {type(value).__name__}.")


def _mutation_sort_key(mut: Mutation) -> tuple[str, int, str, str, str]:
    rid = mut.residue_id
    return (rid.chain, rid.resseq, rid.icode, mut.wt_block.upper(), mut.mut_block.upper())


def _format_mutation_set(mut_set: MutationSet) -> str:
    return ",".join(
        f"{m.residue_id.format()}:{m.wt_block.upper()}->{m.mut_block.upper()}"
        for m in mut_set.mutations
    )


def _complex_spec_to_dict(spec: ComplexSpec) -> dict[str, Any]:
    return {
        "structure_path": str(spec.structure_path),
        "paratope_chains": list(spec.paratope_chains),
        "antigen_chains": list(spec.antigen_chains),
        "crop_mode": spec.crop_mode,
        "crop_radius_angstrom": spec.crop_radius_angstrom,
    }


@dataclass(frozen=True)
class BeamLead:
    """Single active or completed affinity-optimization lead along a beam trajectory.

    ``structure_path`` holds the Round-0 input structure path when ``round_idx == 0``
    or the materialized mutant PDB path when ``OptimizeConfig.output_dir`` is set.
    Whenever ``structure_path`` is ``None`` (mutated leads when ``OptimizeConfig.output_dir``
    is ``None``), ``complex_spec`` references the Round-0 WT ``ComplexSpec``; set
    ``OptimizeConfig.output_dir`` to persist materialized mutant lead PDBs on disk.
    """

    lead_id: str
    round_idx: int
    parent_lead_id: str | None
    complex_spec: ComplexSpec
    cumulative_mutations: MutationSet
    incremental_mutations: MutationSet | None
    cumulative_ddg: float
    incremental_ddg: float
    ranking_score: float
    ddg_raw: float
    ddg_gam: float | None
    ddg_stability_raw: float
    ddg_std: float
    ddg_sem: float
    reanchored_ddg: float | None
    structure_path: Path | None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "lead_id": self.lead_id,
            "round_idx": int(self.round_idx),
            "parent_lead_id": self.parent_lead_id,
            "complex_spec": _complex_spec_to_dict(self.complex_spec),
            "cumulative_mutations": self.cumulative_mutations.to_dict(),
            "incremental_mutations": (
                None
                if self.incremental_mutations is None
                else self.incremental_mutations.to_dict()
            ),
            "cumulative_ddg": float(self.cumulative_ddg),
            "incremental_ddg": float(self.incremental_ddg),
            "ranking_score": float(self.ranking_score),
            "ddg_raw": float(self.ddg_raw),
            "ddg_gam": None if self.ddg_gam is None else float(self.ddg_gam),
            "ddg_stability_raw": float(self.ddg_stability_raw),
            "ddg_std": float(self.ddg_std),
            "ddg_sem": float(self.ddg_sem),
            "reanchored_ddg": (
                None if self.reanchored_ddg is None else float(self.reanchored_ddg)
            ),
            "structure_path": (
                None if self.structure_path is None else str(self.structure_path)
            ),
        }


@dataclass(frozen=True)
class CandidateRecord:
    """Flat tabular record of a single scored candidate in an optimization round."""

    round_idx: int
    parent_lead_id: str
    incremental_mutations: str
    cumulative_mutations: str
    ddg_raw: float
    ddg_gam: float | None
    ddg_stability_raw: float
    ddg_std: float
    ddg_sem: float
    ddg_median: float
    incremental_objective: float
    cumulative_ddg: float
    ranking_score: float
    passed_stability: bool
    selected_for_beam: bool

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "round_idx": int(self.round_idx),
            "parent_lead_id": self.parent_lead_id,
            "incremental_mutations": self.incremental_mutations,
            "cumulative_mutations": self.cumulative_mutations,
            "ddg_raw": float(self.ddg_raw),
            "ddg_gam": None if self.ddg_gam is None else float(self.ddg_gam),
            "ddg_stability_raw": float(self.ddg_stability_raw),
            "ddg_std": float(self.ddg_std),
            "ddg_sem": float(self.ddg_sem),
            "ddg_median": float(self.ddg_median),
            "incremental_objective": float(self.incremental_objective),
            "cumulative_ddg": float(self.cumulative_ddg),
            "ranking_score": float(self.ranking_score),
            "passed_stability": bool(self.passed_stability),
            "selected_for_beam": bool(self.selected_for_beam),
        }


@dataclass(frozen=True)
class RoundSummary:
    """Per-round filtering, scoring, deduplication, and beam-selection counts."""

    round_idx: int
    num_active_leads: int
    num_proposed: int
    num_liability_filtered: int
    num_scored: int
    num_stability_filtered: int
    num_deduplicated: int
    selected_leads: tuple[BeamLead, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "round_idx": int(self.round_idx),
            "num_active_leads": int(self.num_active_leads),
            "num_proposed": int(self.num_proposed),
            "num_liability_filtered": int(self.num_liability_filtered),
            "num_scored": int(self.num_scored),
            "num_stability_filtered": int(self.num_stability_filtered),
            "num_deduplicated": int(self.num_deduplicated),
            "selected_leads": [lead.to_dict() for lead in self.selected_leads],
        }


@dataclass(frozen=True)
class RoundHistory:
    """Cumulative multi-round summaries and flat candidate evaluation records."""

    rounds: tuple[RoundSummary, ...]
    records: tuple[CandidateRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "rounds": [summary.to_dict() for summary in self.rounds],
            "records": [record.to_dict() for record in self.records],
        }


@runtime_checkable
class ProposalGenerator(Protocol):
    """Plugin interface for external mutation proposers in Mode 2 optimization."""

    def propose(
        self,
        lead: BeamLead,
        round_history: RoundHistory,
    ) -> Sequence[MutationSet | str]:
        """Propose incremental mutations to score on ``lead``."""
        ...


@dataclass(frozen=True)
class OptimizeConfig:
    """Hyperparameters governing Mode 2 iterative beam-search affinity optimization."""

    designable_positions: tuple[ResidueId | str, ...] | None = None
    design_radius_angstrom: float = 6.0
    allowed_amino_acids: tuple[str, ...] = STANDARD_AMINO_ACIDS_3
    rounds: int = 3
    beam_width: int = 4
    mutations_per_round: int = 1
    top_k_singles: int = 15
    max_combinations_per_lead: int = 256
    max_stability_ddg: float = 2.5
    ucb_lambda: float = 0.0
    require_improvement: bool = True
    improvement_margin: float = 0.0
    reanchor_every_n_rounds: int | None = None
    lead_materialization: LeadMaterializationMode = "parent_backbone_relax"
    liability_filter: LiabilityFilterConfig = field(default_factory=LiabilityFilterConfig)
    protocol: ProtocolConfig | str = "single_frame"
    phase2_config: Phase2Config | None = None
    cache_dir: Path | str | None = None
    output_dir: Path | str | None = None
    gam: GamModel | Path | str | None = "auto"
    gam_split: str = "ab_bind"
    hetatm_policy: HetatmPolicy = HetatmPolicy.STRICT
    allow_interface_breaks: bool = False
    device: str | torch.device | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        if self.designable_positions is not None:
            if isinstance(self.designable_positions, (str, bytes)):
                raise ValidationError(
                    "designable_positions must be a sequence of ResidueId or str, not a bare string.",
                    hint="Pass a sequence such as ('H:100A',) instead of 'H:100A'.",
                )
            if not isinstance(self.designable_positions, Sequence):
                raise TypeError(
                    "designable_positions must be a sequence or None, "
                    f"got {type(self.designable_positions).__name__}."
                )
            parsed_positions = tuple(parse_residue_id(pos) for pos in self.designable_positions)
            if not parsed_positions:
                raise ValidationError(
                    "designable_positions cannot be empty when explicitly specified.",
                    hint="Provide at least one residue identifier or leave designable_positions=None.",
                )
            object.__setattr__(self, "designable_positions", parsed_positions)

        object.__setattr__(
            self,
            "design_radius_angstrom",
            _validate_finite_float(
                self.design_radius_angstrom,
                name="design_radius_angstrom",
                strictly_positive=True,
            ),
        )
        object.__setattr__(
            self,
            "allowed_amino_acids",
            normalize_allowed_amino_acids(self.allowed_amino_acids),
        )
        object.__setattr__(self, "rounds", _validate_positive_int(self.rounds, name="rounds"))
        object.__setattr__(
            self, "beam_width", _validate_positive_int(self.beam_width, name="beam_width")
        )
        object.__setattr__(
            self,
            "mutations_per_round",
            _validate_positive_int(self.mutations_per_round, name="mutations_per_round"),
        )
        object.__setattr__(
            self,
            "top_k_singles",
            _validate_positive_int(self.top_k_singles, name="top_k_singles"),
        )
        object.__setattr__(
            self,
            "max_combinations_per_lead",
            _validate_positive_int(
                self.max_combinations_per_lead, name="max_combinations_per_lead"
            ),
        )
        object.__setattr__(
            self,
            "max_stability_ddg",
            _validate_finite_float(self.max_stability_ddg, name="max_stability_ddg"),
        )
        object.__setattr__(
            self,
            "ucb_lambda",
            _validate_finite_float(self.ucb_lambda, name="ucb_lambda", non_negative=True),
        )
        if not isinstance(self.require_improvement, bool):
            raise TypeError(
                f"require_improvement must be a bool, got {type(self.require_improvement).__name__}."
            )
        object.__setattr__(
            self,
            "improvement_margin",
            _validate_finite_float(
                self.improvement_margin, name="improvement_margin", non_negative=True
            ),
        )
        if self.reanchor_every_n_rounds is not None:
            object.__setattr__(
                self,
                "reanchor_every_n_rounds",
                _validate_positive_int(
                    self.reanchor_every_n_rounds, name="reanchor_every_n_rounds"
                ),
            )
        if self.lead_materialization not in _VALID_LEAD_MODES:
            raise ValidationError(
                f"Unsupported lead_materialization mode '{self.lead_materialization}'.",
                hint="Choose 'parent_backbone_relax' or 'medoid_frame'.",
            )
        if not isinstance(self.liability_filter, LiabilityFilterConfig):
            raise TypeError(
                f"liability_filter must be a LiabilityFilterConfig, got {type(self.liability_filter).__name__}."
            )
        parse_protocol_config(self.protocol)
        if self.phase2_config is not None and not isinstance(self.phase2_config, Phase2Config):
            raise TypeError(
                f"phase2_config must be a Phase2Config or None, got {type(self.phase2_config).__name__}."
            )
        _validate_optional_path(self.cache_dir, name="cache_dir")
        _validate_optional_path(self.output_dir, name="output_dir")
        if self.gam is not None and not isinstance(self.gam, (GamModel, Path, str)):
            raise TypeError(
                f"gam must be a GamModel, Path, str, or None, got {type(self.gam).__name__}."
            )
        if isinstance(self.gam, str) and not self.gam.strip():
            raise ValidationError(
                "gam specification cannot be empty.",
                hint="Pass 'auto', 'none', or a path to a calibrated GAM JSON artifact.",
            )
        object.__setattr__(self, "gam_split", normalize_gam_split(self.gam_split))
        try:
            policy = HetatmPolicy(self.hetatm_policy)
        except ValueError as exc:
            raise ValidationError(
                f"Unsupported hetatm_policy '{self.hetatm_policy}'.",
                hint="Choose 'strict', 'warn_and_strip', or 'preserve'.",
            ) from exc
        object.__setattr__(self, "hetatm_policy", policy)
        if not isinstance(self.allow_interface_breaks, bool):
            raise TypeError(
                "allow_interface_breaks must be a bool, "
                f"got {type(self.allow_interface_breaks).__name__}."
            )
        if self.device is not None and not isinstance(self.device, (str, torch.device)):
            raise TypeError(
                f"device must be a str, torch.device, or None, got {type(self.device).__name__}."
            )
        if isinstance(self.seed, bool) or not isinstance(self.seed, Integral):
            raise ValidationError(
                f"seed must be an integer, got {type(self.seed).__name__}.",
                hint="Specify an integer RNG seed.",
            )
        object.__setattr__(self, "seed", int(self.seed))


@dataclass(frozen=True)
class OptimizePreflightReport:
    """Fast CPU preflight summary before launching Mode 2 beam-search optimization."""

    structure_path: str
    designable_positions: tuple[str, ...]
    first_round_single_candidates: int
    first_round_liability_filtered: int
    unique_shells: int
    rounds: int
    beam_width: int
    mutations_per_round: int
    recommended_max_poses_per_batch: int
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "structure_path": self.structure_path,
            "designable_positions": list(self.designable_positions),
            "first_round_single_candidates": int(self.first_round_single_candidates),
            "first_round_liability_filtered": int(self.first_round_liability_filtered),
            "unique_shells": int(self.unique_shells),
            "rounds": int(self.rounds),
            "beam_width": int(self.beam_width),
            "mutations_per_round": int(self.mutations_per_round),
            "recommended_max_poses_per_batch": int(self.recommended_max_poses_per_batch),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class OptimizeResult:
    """Final Mode 2 affinity-optimization beam, full candidate history, and artifact paths."""

    best_lead: BeamLead
    final_beam: tuple[BeamLead, ...]
    history: RoundHistory
    scoring_metric: Literal["ddg_gam", "ddg_raw"]
    halted_early: bool
    halt_reason: str | None
    round_history_parquet_path: Path | None
    round_history_csv_path: Path | None
    summary_json_path: Path | None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "best_lead": self.best_lead.to_dict(),
            "final_beam": [lead.to_dict() for lead in self.final_beam],
            "history": self.history.to_dict(),
            "scoring_metric": self.scoring_metric,
            "halted_early": bool(self.halted_early),
            "halt_reason": self.halt_reason,
            "round_history_parquet_path": (
                None
                if self.round_history_parquet_path is None
                else str(self.round_history_parquet_path)
            ),
            "round_history_csv_path": (
                None
                if self.round_history_csv_path is None
                else str(self.round_history_csv_path)
            ),
            "summary_json_path": (
                None if self.summary_json_path is None else str(self.summary_json_path)
            ),
        }


def compose_cumulative_mutations(
    round0_prepared: PreparedComplex,
    parent_cumulative: MutationSet,
    incremental: MutationSet,
) -> MutationSet:
    """Compose incremental mutations onto parent_cumulative relative to Round-0 WT blocks."""
    if not isinstance(round0_prepared, PreparedComplex):
        raise TypeError(
            f"round0_prepared must be a PreparedComplex, got {type(round0_prepared).__name__}."
        )
    if not isinstance(parent_cumulative, MutationSet):
        raise TypeError(
            f"parent_cumulative must be a MutationSet, got {type(parent_cumulative).__name__}."
        )
    if not isinstance(incremental, MutationSet):
        raise TypeError(
            f"incremental must be a MutationSet, got {type(incremental).__name__}."
        )

    mut_by_block: dict[int, Mutation] = {}
    seen_parent_blocks: set[int] = set()
    for mut in parent_cumulative.mutations:
        b_idx = round0_prepared.numbering_map.to_index(mut.residue_id)
        if b_idx in seen_parent_blocks:
            raise ValidationError(
                f"Duplicate target residue {mut.residue_id.format()} in parent_cumulative.",
                hint="Each residue may appear at most once in a MutationSet.",
            )
        seen_parent_blocks.add(b_idx)
        round0_wt = round0_prepared.block_types[b_idx]
        wt_upper = mut.wt_block.upper()
        mut_upper = mut.mut_block.upper()
        if wt_upper != round0_wt:
            raise WildTypeMismatchError(
                f"Wild-type mismatch at {mut.residue_id.format()} in parent_cumulative: "
                f"specified '{wt_upper}', but Round-0 structure has '{round0_wt}'.",
                hint="Ensure parent_cumulative mutations are anchored to the Round-0 wild-type structure.",
            )
        if mut_upper != round0_wt:
            canon_rid = round0_prepared.numbering_map.to_residue_id(b_idx)
            mut_by_block[b_idx] = Mutation(
                residue_id=canon_rid,
                wt_block=round0_wt,
                mut_block=mut_upper,
            )

    seen_inc_blocks: set[int] = set()
    for mut in incremental.mutations:
        b_idx = round0_prepared.numbering_map.to_index(mut.residue_id)
        if b_idx in seen_inc_blocks:
            raise ValidationError(
                f"Duplicate target residue {mut.residue_id.format()} in incremental mutations.",
                hint="Each residue may appear at most once in a MutationSet.",
            )
        seen_inc_blocks.add(b_idx)
        round0_wt = round0_prepared.block_types[b_idx]
        current_block = (
            mut_by_block[b_idx].mut_block if b_idx in mut_by_block else round0_wt
        )
        inc_wt = mut.wt_block.upper()
        inc_mut = mut.mut_block.upper()
        if inc_wt != current_block:
            raise WildTypeMismatchError(
                f"Wild-type mismatch at {mut.residue_id.format()} in incremental mutation: "
                f"specified '{inc_wt}', but parent lead has '{current_block}'.",
                hint="Incremental mutations must specify the current parent lead's residue identity as wild-type.",
            )
        if inc_mut == round0_wt:
            mut_by_block.pop(b_idx, None)
        else:
            canon_rid = round0_prepared.numbering_map.to_residue_id(b_idx)
            mut_by_block[b_idx] = Mutation(
                residue_id=canon_rid,
                wt_block=round0_wt,
                mut_block=inc_mut,
            )

    sorted_mutations = tuple(sorted(mut_by_block.values(), key=_mutation_sort_key))
    return MutationSet(mutations=sorted_mutations)


def _atomic_write_text(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return path


def _write_round_history_csv(records: Sequence[CandidateRecord], path: Path) -> Path:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(_CANDIDATE_RECORD_FIELDS), lineterminator="\n")
    writer.writeheader()
    for rec in records:
        row = rec.to_dict()
        if row["ddg_gam"] is None:
            row["ddg_gam"] = ""
        writer.writerow(row)
    return _atomic_write_text(path, buf.getvalue())


def _write_round_history_parquet(records: Sequence[CandidateRecord], path: Path) -> Path:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeEnvironmentError(
            "pyarrow is required to write round_history.parquet, but it is not installed.",
            hint="Install pyarrow in the active Python environment (e.g., pip install pyarrow).",
        ) from exc

    schema = pa.schema(
        [
            pa.field("round_idx", pa.int64()),
            pa.field("parent_lead_id", pa.string()),
            pa.field("incremental_mutations", pa.string()),
            pa.field("cumulative_mutations", pa.string()),
            pa.field("ddg_raw", pa.float64()),
            pa.field("ddg_gam", pa.float64()),
            pa.field("ddg_stability_raw", pa.float64()),
            pa.field("ddg_std", pa.float64()),
            pa.field("ddg_sem", pa.float64()),
            pa.field("ddg_median", pa.float64()),
            pa.field("incremental_objective", pa.float64()),
            pa.field("cumulative_ddg", pa.float64()),
            pa.field("ranking_score", pa.float64()),
            pa.field("passed_stability", pa.bool_()),
            pa.field("selected_for_beam", pa.bool_()),
        ]
    )
    columns = {
        field_name: [getattr(rec, field_name) for rec in records]
        for field_name in _CANDIDATE_RECORD_FIELDS
    }
    table = pa.table(columns, schema=schema)

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        pq.write_table(table, tmp_path)
        with tmp_path.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return path


def _write_summary_json(result: OptimizeResult, path: Path) -> Path:
    content = json.dumps(result.to_dict(), indent=2, allow_nan=False) + "\n"
    return _atomic_write_text(path, content)


def _resolve_protocol_and_phase2_bases(
    cfg: OptimizeConfig,
) -> tuple[ProtocolConfig, Phase2Config]:
    proto_cfg = parse_protocol_config(cfg.protocol)
    if cfg.seed != 0 and proto_cfg.seed == 0:
        proto_cfg = parse_protocol_config(proto_cfg, seed=cfg.seed)

    base_phase2 = Phase2Config() if cfg.phase2_config is None else cfg.phase2_config
    if cfg.seed != 0 and base_phase2.seed == Phase2Config().seed:
        base_phase2 = replace(base_phase2, seed=cfg.seed)
    return proto_cfg, base_phase2


def _validate_lead_pdb_chain_ids(prepared: PreparedComplex, cfg: OptimizeConfig) -> None:
    """Fail fast on multi-character chain IDs when lead PDB materialization will occur."""
    if cfg.rounds <= 1 and cfg.output_dir is None:
        return
    bad_chains = sorted(
        {
            rid.chain
            for rid in prepared.numbering_map.residue_ids
            if len(rid.chain) > 1
        }
    )
    if bad_chains:
        raise ValidationError(
            f"Cannot materialize lead PDB files for multi-character chain ID(s) {bad_chains}.",
            hint=(
                "PDB format only supports 1-character chain IDs. Rename multi-character mmCIF "
                "chains to single characters, or run with rounds=1 and output_dir=None."
            ),
        )


def check_optimize(
    complex_spec: ComplexSpec,
    config: OptimizeConfig | None = None,
) -> OptimizePreflightReport:
    """Validate inputs, designable positions, liabilities, shells, and batching on CPU."""
    if not isinstance(complex_spec, ComplexSpec):
        raise TypeError(
            f"complex_spec must be a ComplexSpec, got {type(complex_spec).__name__}."
        )
    cfg = OptimizeConfig() if config is None else config
    if not isinstance(cfg, OptimizeConfig):
        raise TypeError(
            f"config must be an OptimizeConfig or None, got {type(cfg).__name__}."
        )

    proto_cfg, base_phase2 = _resolve_protocol_and_phase2_bases(cfg)
    _, missing_auto_gam = _resolve_gam_model(
        cfg.gam,
        proto_cfg=proto_cfg,
        gam_split=cfg.gam_split,
    )
    runtime = _detect_runtime_or_raise(cfg.device)
    prepared = prepare_complex(complex_spec, hetatm_policy=cfg.hetatm_policy)
    _validate_lead_pdb_chain_ids(prepared, cfg)

    positions = resolve_designable_positions(
        prepared,
        explicit_positions=cfg.designable_positions,
        partner="paratope",
        design_radius_angstrom=cfg.design_radius_angstrom,
        shell_radius_angstrom=base_phase2.shell_radius,
        allow_interface_breaks=cfg.allow_interface_breaks,
    )
    single_mut_sets, n_filtered = enumerate_single_site_mutations(
        prepared,
        positions,
        allowed_amino_acids=cfg.allowed_amino_acids,
        liability_config=cfg.liability_filter,
    )

    if single_mut_sets:
        for mut_set in single_mut_sets:
            validate_mutation_set(
                prepared,
                mut_set,
                allow_interface_breaks=cfg.allow_interface_breaks,
                break_radius_angstrom=base_phase2.shell_radius,
            )
        validate_phase2_mutation_targets(prepared, single_mut_sets)
        heavy_coords, heavy_block_idx = _extract_heavy_coords_and_blocks(prepared)
        shell_groups = group_mutations_by_shell(
            mutation_sets=single_mut_sets,
            numbering_map=prepared.numbering_map,
            heavy_coords=heavy_coords,
            heavy_block_idx=heavy_block_idx,
            radius_angstrom=base_phase2.shell_radius,
        )
        unique_shells = len(shell_groups)
    else:
        unique_shells = 0

    warnings_list = list(prepared.warnings)
    if missing_auto_gam is not None:
        proto_id, split_id = missing_auto_gam
        warnings_list.append(
            f"No calibrated GAM artifact found for protocol '{proto_id}' and split "
            f"'{split_id}'; optimization will fall back to ddg_raw."
        )

    recommended_batch = recommend_max_poses_per_batch(
        n_atoms=prepared.atom_array.array_length(),
        vram_bytes=runtime.vram_bytes,
    )
    return OptimizePreflightReport(
        structure_path=str(complex_spec.structure_path),
        designable_positions=tuple(rid.format() for rid in positions),
        first_round_single_candidates=len(single_mut_sets),
        first_round_liability_filtered=n_filtered,
        unique_shells=unique_shells,
        rounds=cfg.rounds,
        beam_width=cfg.beam_width,
        mutations_per_round=cfg.mutations_per_round,
        recommended_max_poses_per_batch=recommended_batch,
        warnings=tuple(warnings_list),
    )


@dataclass(frozen=True)
class _ScoredCandidate:
    """Lightweight scalar candidate record retained in memory during round selection."""

    record_idx: int
    parent_lead: BeamLead
    incremental_mutations: MutationSet
    cumulative_mutations: MutationSet
    incremental_str: str
    cumulative_str: str
    ddg_raw: float
    ddg_gam: float | None
    ddg_stability_raw: float
    ddg_std: float
    ddg_sem: float
    ddg_median: float
    incremental_objective: float
    cumulative_ddg: float
    ranking_score: float
    passed_stability: bool
    passed_improvement: bool


def _candidate_rank_key(
    cand: _ScoredCandidate,
) -> tuple[float, float, float, str, str, str]:
    return (
        cand.ranking_score,
        cand.cumulative_ddg,
        cand.ddg_raw,
        cand.cumulative_str,
        cand.parent_lead.lead_id,
        cand.incremental_str,
    )


def _score_batch_with_gam(
    *,
    prepared: PreparedComplex,
    ensemble_pose_stack: Any,
    mutation_sets: Sequence[MutationSet],
    phase2_config: Phase2Config,
    device: torch.device,
    allow_interface_breaks: bool,
    gam_model: GamModel | None,
) -> list[DdGResult]:
    results, _ = score_phase2_ensemble(
        prepared=prepared,
        ensemble_pose_stack=ensemble_pose_stack,
        mutation_sets=mutation_sets,
        config=phase2_config,
        device=device,
        allow_interface_breaks=allow_interface_breaks,
    )
    if len(results) != len(mutation_sets):
        raise RuntimeError(
            f"score_phase2_ensemble returned {len(results)} results for {len(mutation_sets)} mutations."
        )
    if gam_model is not None:
        results = gam_model.apply_to_results(results)
    return results


def _build_stage2_combinations(
    *,
    lead_prepared: PreparedComplex,
    single_results: Sequence[DdGResult],
    cfg: OptimizeConfig,
    helical_blocks: frozenset[int] | None,
) -> tuple[list[MutationSet], int, int]:
    """Generate position-disjoint 2..m-tuples from top-K stability-passing singles."""
    stable_singles = [
        res for res in single_results if res.ddg_stability_raw <= cfg.max_stability_ddg
    ]
    if len(stable_singles) < 2:
        return [], 0, 0

    def _single_key(res: DdGResult) -> tuple[float, float, float, str]:
        inc_obj = res.ddg_gam if res.ddg_gam is not None else res.ddg_raw
        return (
            inc_obj + cfg.ucb_lambda * res.ddg_sem,
            inc_obj,
            res.ddg_raw,
            _format_mutation_set(res.mutation_set),
        )

    sorted_stable = sorted(stable_singles, key=_single_key)
    distinct_positions = {res.mutation_set.mutations[0].residue_id for res in sorted_stable}
    if len(distinct_positions) < 2:
        return [], 0, 0

    # Seed top-K with the best single from up to min(top_k_singles, mutations_per_round,
    # num_positions) distinct positions so one permissive site cannot starve multi-site pairs,
    # then fill remaining slots up to top_k_singles in pure global rank order.
    target_seed_positions = min(
        cfg.top_k_singles,
        cfg.mutations_per_round,
        len(distinct_positions),
    )
    seed_indices: list[int] = []
    seeded_positions: set[ResidueId] = set()
    for idx, res in enumerate(sorted_stable):
        rid = res.mutation_set.mutations[0].residue_id
        if rid not in seeded_positions:
            seeded_positions.add(rid)
            seed_indices.append(idx)
            if len(seed_indices) >= target_seed_positions:
                break

    seed_index_set = set(seed_indices)
    top_singles: list[DdGResult] = [sorted_stable[idx] for idx in seed_indices]
    for idx, res in enumerate(sorted_stable):
        if len(top_singles) >= cfg.top_k_singles:
            break
        if idx not in seed_index_set:
            top_singles.append(res)
    top_singles.sort(key=_single_key)

    unique_positions = {res.mutation_set.mutations[0].residue_id for res in top_singles}
    max_arity = min(cfg.mutations_per_round, len(unique_positions))
    if max_arity < 2:
        return [], 0, 0

    accepted: list[MutationSet] = []
    seen_combo_keys: set[tuple[Mutation, ...]] = set()
    n_proposed = 0
    n_liability_filtered = 0

    for arity in range(2, max_arity + 1):
        for combo in itertools.combinations(top_singles, arity):
            muts = tuple(res.mutation_set.mutations[0] for res in combo)
            if len({m.residue_id for m in muts}) != arity:
                continue
            canon_muts = tuple(sorted(muts, key=_mutation_sort_key))
            if canon_muts in seen_combo_keys:
                continue
            seen_combo_keys.add(canon_muts)

            combo_set = MutationSet(mutations=canon_muts)
            n_proposed += 1
            violations = check_sequence_liabilities(
                lead_prepared,
                combo_set,
                cfg.liability_filter,
                helical_blocks=helical_blocks,
            )
            if violations:
                n_liability_filtered += 1
                continue

            accepted.append(combo_set)
            if len(accepted) >= cfg.max_combinations_per_lead:
                return accepted, n_proposed, n_liability_filtered

    return accepted, n_proposed, n_liability_filtered


def _validate_unique_target_residues(mut_set: MutationSet) -> None:
    """Fail fast if a single MutationSet targets the same ResidueId more than once."""
    seen: set[ResidueId] = set()
    for mut in mut_set.mutations:
        if mut.residue_id in seen:
            raise ValidationError(
                f"Duplicate target residue {mut.residue_id.format()} in proposed MutationSet.",
                hint="Each residue may appear at most once in a single MutationSet.",
            )
        seen.add(mut.residue_id)


def _clear_ephemeral_structure_path(
    lead: BeamLead,
    round0_spec: ComplexSpec,
) -> BeamLead:
    """Clear ephemeral mutant PDB paths and restore the Round-0 WT ComplexSpec."""
    if lead.round_idx == 0:
        return lead
    if lead.structure_path is None and lead.complex_spec == round0_spec:
        return lead
    return replace(lead, complex_spec=round0_spec, structure_path=None)


def optimize_interface(
    complex_spec: ComplexSpec,
    config: OptimizeConfig | None = None,
    *,
    proposal_generator: ProposalGenerator | None = None,
) -> OptimizeResult:
    """Run Mode 2 multi-round beam-search affinity optimization on an antibody-antigen complex.

    Set ``config.output_dir`` to persist materialized mutant lead PDBs (and
    ``round_history.parquet`` / ``round_history.csv`` / ``summary.json``) on disk.
    When ``config.output_dir`` is ``None``, intermediate multi-round PDBs are stored
    only inside an ephemeral temporary directory and returned mutated leads have
    ``structure_path=None`` (while the Round-0 WT lead retains ``complex_spec.structure_path``).
    """
    if not isinstance(complex_spec, ComplexSpec):
        raise TypeError(
            f"complex_spec must be a ComplexSpec, got {type(complex_spec).__name__}."
        )
    cfg = OptimizeConfig() if config is None else config
    if not isinstance(cfg, OptimizeConfig):
        raise TypeError(
            f"config must be an OptimizeConfig or None, got {type(cfg).__name__}."
        )
    if proposal_generator is not None and not isinstance(proposal_generator, ProposalGenerator):
        raise TypeError(
            "proposal_generator must implement ProposalGenerator (a .propose(lead, round_history) method), "
            f"got {type(proposal_generator).__name__}."
        )

    proto_cfg, base_phase2 = _resolve_protocol_and_phase2_bases(cfg)
    gam_model, missing_auto_gam = _resolve_gam_model(
        cfg.gam,
        proto_cfg=proto_cfg,
        gam_split=cfg.gam_split,
    )
    scoring_metric: Literal["ddg_gam", "ddg_raw"] = (
        "ddg_gam" if gam_model is not None else "ddg_raw"
    )

    runtime = _detect_runtime_or_raise(cfg.device)
    _require_tmol_runtime(runtime, caller="optimize_interface")

    round0_prepared = prepare_complex(complex_spec, hetatm_policy=cfg.hetatm_policy)
    _validate_lead_pdb_chain_ids(round0_prepared, cfg)

    if missing_auto_gam is not None:
        proto_id, split_id = missing_auto_gam
        _GAM_LOGGER.warning(
            "No calibrated GAM artifact found for protocol '%s' and split '%s'; "
            "falling back to ddg_raw. Pass --gam none (gam='none') to suppress this warning.",
            proto_id,
            split_id,
        )

    cache = EnsembleCache(Path(cfg.cache_dir)) if cfg.cache_dir is not None else None
    persistent_out_dir = Path(cfg.output_dir) if cfg.output_dir is not None else None

    round0_lead = BeamLead(
        lead_id="round_0_wt",
        round_idx=0,
        parent_lead_id=None,
        complex_spec=complex_spec,
        cumulative_mutations=MutationSet(mutations=()),
        incremental_mutations=None,
        cumulative_ddg=0.0,
        incremental_ddg=0.0,
        ranking_score=0.0,
        ddg_raw=0.0,
        ddg_gam=0.0 if gam_model is not None else None,
        ddg_stability_raw=0.0,
        ddg_std=0.0,
        ddg_sem=0.0,
        reanchored_ddg=None,
        structure_path=complex_spec.structure_path,
    )

    active_beam: list[BeamLead] = [round0_lead]
    round0_wt_ensemble: EnsembleResult | None = None
    round0_effective_phase2: Phase2Config = base_phase2

    round_summaries: list[RoundSummary] = []
    all_records: list[CandidateRecord] = []
    halted_early = False
    halt_reason: str | None = None

    with ExitStack() as stack:
        if persistent_out_dir is not None:
            persistent_out_dir.mkdir(parents=True, exist_ok=True)
            workdir: Path | None = persistent_out_dir
        elif cfg.rounds > 1:
            workdir = Path(
                stack.enter_context(tempfile.TemporaryDirectory(prefix="boundry_optimize_"))
            )
        else:
            workdir = None

        for round_idx in range(1, cfg.rounds + 1):
            num_active_leads = len(active_beam)
            num_proposed = 0
            num_liability_filtered = 0
            num_scored = 0
            num_deduplicated = 0

            round_candidates: list[_ScoredCandidate] = []
            parent_prepared_by_id: dict[str, PreparedComplex] = {}
            parent_phase2_by_id: dict[str, Phase2Config] = {}
            parent_ensemble_by_id: dict[str, EnsembleResult] = {}

            current_history = RoundHistory(
                rounds=tuple(round_summaries),
                records=tuple(all_records),
            )

            for lead in active_beam:
                lead_prepared = (
                    round0_prepared
                    if lead.round_idx == 0
                    else prepare_complex(lead.complex_spec, hetatm_policy=cfg.hetatm_policy)
                )
                parent_prepared_by_id[lead.lead_id] = lead_prepared
                helical_blocks = (
                    detect_helical_block_indices(lead_prepared)
                    if cfg.liability_filter.exclude_pro_in_helix
                    else None
                )

                lead_results: list[DdGResult] = []
                lead_ensemble: EnsembleResult | None = None
                effective_phase2 = base_phase2

                if proposal_generator is not None:
                    raw_proposals = proposal_generator.propose(lead, current_history)
                    normalized = _normalize_mutation_sets(raw_proposals)
                    num_proposed += len(normalized)

                    for mut_set in normalized:
                        _validate_unique_target_residues(mut_set)
                        validate_mutation_set(
                            lead_prepared,
                            mut_set,
                            allow_interface_breaks=cfg.allow_interface_breaks,
                            break_radius_angstrom=base_phase2.shell_radius,
                        )
                    validate_phase2_mutation_targets(lead_prepared, normalized)

                    filtered_proposals: list[MutationSet] = []
                    seen_lead_inc: set[tuple[Mutation, ...]] = set()
                    for mut_set in normalized:
                        violations = check_sequence_liabilities(
                            lead_prepared,
                            mut_set,
                            cfg.liability_filter,
                            helical_blocks=helical_blocks,
                        )
                        if violations:
                            num_liability_filtered += 1
                            continue
                        inc_key = tuple(sorted(mut_set.mutations, key=_mutation_sort_key))
                        if inc_key in seen_lead_inc:
                            num_deduplicated += 1
                            continue
                        seen_lead_inc.add(inc_key)
                        filtered_proposals.append(mut_set)

                    if filtered_proposals:
                        lead_ensemble = _generate_from_prepared(
                            lead_prepared,
                            proto_cfg,
                            runtime.device,
                            active_region=None,
                            cache=cache,
                        )
                        effective_phase2 = _merge_phase2_config(
                            base_phase2, lead_ensemble.phase2_override, proto_cfg
                        )
                        if lead.round_idx == 0 and cfg.reanchor_every_n_rounds is not None:
                            round0_wt_ensemble = lead_ensemble
                            round0_effective_phase2 = effective_phase2

                        lead_results = _score_batch_with_gam(
                            prepared=lead_prepared,
                            ensemble_pose_stack=lead_ensemble.pose_stack,
                            mutation_sets=filtered_proposals,
                            phase2_config=effective_phase2,
                            device=runtime.device,
                            allow_interface_breaks=cfg.allow_interface_breaks,
                            gam_model=gam_model,
                        )
                        num_scored += len(lead_results)
                else:
                    positions = resolve_designable_positions(
                        lead_prepared,
                        explicit_positions=cfg.designable_positions,
                        partner="paratope",
                        design_radius_angstrom=cfg.design_radius_angstrom,
                        shell_radius_angstrom=base_phase2.shell_radius,
                        allow_interface_breaks=cfg.allow_interface_breaks,
                    )
                    single_mut_sets, n_single_filtered = enumerate_single_site_mutations(
                        lead_prepared,
                        positions,
                        allowed_amino_acids=cfg.allowed_amino_acids,
                        liability_config=cfg.liability_filter,
                    )
                    num_proposed += len(single_mut_sets) + n_single_filtered
                    num_liability_filtered += n_single_filtered

                    if single_mut_sets:
                        validate_phase2_mutation_targets(lead_prepared, single_mut_sets)
                        lead_ensemble = _generate_from_prepared(
                            lead_prepared,
                            proto_cfg,
                            runtime.device,
                            active_region=None,
                            cache=cache,
                        )
                        effective_phase2 = _merge_phase2_config(
                            base_phase2, lead_ensemble.phase2_override, proto_cfg
                        )
                        if lead.round_idx == 0 and cfg.reanchor_every_n_rounds is not None:
                            round0_wt_ensemble = lead_ensemble
                            round0_effective_phase2 = effective_phase2

                        single_results = _score_batch_with_gam(
                            prepared=lead_prepared,
                            ensemble_pose_stack=lead_ensemble.pose_stack,
                            mutation_sets=single_mut_sets,
                            phase2_config=effective_phase2,
                            device=runtime.device,
                            allow_interface_breaks=cfg.allow_interface_breaks,
                            gam_model=gam_model,
                        )
                        lead_results.extend(single_results)
                        num_scored += len(single_results)

                        if cfg.mutations_per_round > 1 and single_results:
                            stage2_sets, n_s2_proposed, n_s2_filtered = (
                                _build_stage2_combinations(
                                    lead_prepared=lead_prepared,
                                    single_results=single_results,
                                    cfg=cfg,
                                    helical_blocks=helical_blocks,
                                )
                            )
                            num_proposed += n_s2_proposed
                            num_liability_filtered += n_s2_filtered
                            if stage2_sets:
                                validate_phase2_mutation_targets(lead_prepared, stage2_sets)
                                stage2_results = _score_batch_with_gam(
                                    prepared=lead_prepared,
                                    ensemble_pose_stack=lead_ensemble.pose_stack,
                                    mutation_sets=stage2_sets,
                                    phase2_config=effective_phase2,
                                    device=runtime.device,
                                    allow_interface_breaks=cfg.allow_interface_breaks,
                                    gam_model=gam_model,
                                )
                                lead_results.extend(stage2_results)
                                num_scored += len(stage2_results)

                parent_phase2_by_id[lead.lead_id] = effective_phase2
                if (
                    lead_ensemble is not None
                    and cfg.lead_materialization == "medoid_frame"
                ):
                    parent_ensemble_by_id[lead.lead_id] = lead_ensemble

                for res in lead_results:
                    inc_mut_set = res.mutation_set
                    cum_mut_set = compose_cumulative_mutations(
                        round0_prepared,
                        lead.cumulative_mutations,
                        inc_mut_set,
                    )
                    inc_obj = float(res.ddg_gam if res.ddg_gam is not None else res.ddg_raw)
                    cum_ddg = float(lead.cumulative_ddg + inc_obj)
                    rank_score = float(cum_ddg + cfg.ucb_lambda * res.ddg_sem)
                    passed_stab = bool(res.ddg_stability_raw <= cfg.max_stability_ddg)
                    passed_imp = (not cfg.require_improvement) or (
                        (inc_obj + cfg.ucb_lambda * res.ddg_sem) < -cfg.improvement_margin
                    )
                    round_candidates.append(
                        _ScoredCandidate(
                            record_idx=len(round_candidates),
                            parent_lead=lead,
                            incremental_mutations=inc_mut_set,
                            cumulative_mutations=cum_mut_set,
                            incremental_str=_format_mutation_set(inc_mut_set),
                            cumulative_str=_format_mutation_set(cum_mut_set),
                            ddg_raw=float(res.ddg_raw),
                            ddg_gam=None if res.ddg_gam is None else float(res.ddg_gam),
                            ddg_stability_raw=float(res.ddg_stability_raw),
                            ddg_std=float(res.ddg_std),
                            ddg_sem=float(res.ddg_sem),
                            ddg_median=float(res.ddg_median),
                            incremental_objective=inc_obj,
                            cumulative_ddg=cum_ddg,
                            ranking_score=rank_score,
                            passed_stability=passed_stab,
                            passed_improvement=passed_imp,
                        )
                    )
                # Drop full DdGResult list promptly to keep memory bounded during scanning.
                lead_results.clear()

            num_stability_filtered = sum(
                1 for cand in round_candidates if not cand.passed_stability
            )

            best_by_cum_key: dict[tuple[Mutation, ...], _ScoredCandidate] = {}
            for cand in round_candidates:
                if not (cand.passed_stability and cand.passed_improvement):
                    continue
                cum_key = cand.cumulative_mutations.mutations
                existing = best_by_cum_key.get(cum_key)
                if existing is None:
                    best_by_cum_key[cum_key] = cand
                else:
                    num_deduplicated += 1
                    if _candidate_rank_key(cand) < _candidate_rank_key(existing):
                        best_by_cum_key[cum_key] = cand

            ranked_passing = sorted(best_by_cum_key.values(), key=_candidate_rank_key)
            selected_candidates = ranked_passing[: cfg.beam_width]
            selected_record_indices = {cand.record_idx for cand in selected_candidates}

            for cand in round_candidates:
                all_records.append(
                    CandidateRecord(
                        round_idx=round_idx,
                        parent_lead_id=cand.parent_lead.lead_id,
                        incremental_mutations=cand.incremental_str,
                        cumulative_mutations=cand.cumulative_str,
                        ddg_raw=cand.ddg_raw,
                        ddg_gam=cand.ddg_gam,
                        ddg_stability_raw=cand.ddg_stability_raw,
                        ddg_std=cand.ddg_std,
                        ddg_sem=cand.ddg_sem,
                        ddg_median=cand.ddg_median,
                        incremental_objective=cand.incremental_objective,
                        cumulative_ddg=cand.cumulative_ddg,
                        ranking_score=cand.ranking_score,
                        passed_stability=cand.passed_stability,
                        selected_for_beam=cand.record_idx in selected_record_indices,
                    )
                )

            if not selected_candidates:
                round_summaries.append(
                    RoundSummary(
                        round_idx=round_idx,
                        num_active_leads=num_active_leads,
                        num_proposed=num_proposed,
                        num_liability_filtered=num_liability_filtered,
                        num_scored=num_scored,
                        num_stability_filtered=num_stability_filtered,
                        num_deduplicated=num_deduplicated,
                        selected_leads=(),
                    )
                )
                halted_early = True
                halt_reason = "no_improving_candidates"
                parent_ensemble_by_id.clear()
                break

            reanchored_by_pos: dict[int, float] = {}
            if (
                cfg.reanchor_every_n_rounds is not None
                and round_idx % cfg.reanchor_every_n_rounds == 0
            ):
                reanchor_positions: list[int] = []
                for pos, cand in enumerate(selected_candidates):
                    if not cand.cumulative_mutations.mutations:
                        continue
                    if (
                        cand.parent_lead.round_idx == 0
                        and len(cand.cumulative_mutations.mutations)
                        == len(cand.incremental_mutations.mutations)
                    ):
                        # Already scored directly against Round-0 WT ensemble in Round 1.
                        reanchored_by_pos[pos] = cand.incremental_objective
                    else:
                        reanchor_positions.append(pos)
                if reanchor_positions:
                    if round0_wt_ensemble is None:
                        round0_wt_ensemble = _generate_from_prepared(
                            round0_prepared,
                            proto_cfg,
                            runtime.device,
                            active_region=None,
                            cache=cache,
                        )
                        round0_effective_phase2 = _merge_phase2_config(
                            base_phase2, round0_wt_ensemble.phase2_override, proto_cfg
                        )
                    reanchor_mut_sets = [
                        selected_candidates[pos].cumulative_mutations
                        for pos in reanchor_positions
                    ]
                    for mut_set in reanchor_mut_sets:
                        validate_mutation_set(
                            round0_prepared,
                            mut_set,
                            allow_interface_breaks=cfg.allow_interface_breaks,
                            break_radius_angstrom=round0_effective_phase2.shell_radius,
                        )
                    validate_phase2_mutation_targets(round0_prepared, reanchor_mut_sets)
                    reanchor_results = _score_batch_with_gam(
                        prepared=round0_prepared,
                        ensemble_pose_stack=round0_wt_ensemble.pose_stack,
                        mutation_sets=reanchor_mut_sets,
                        phase2_config=round0_effective_phase2,
                        device=runtime.device,
                        allow_interface_breaks=cfg.allow_interface_breaks,
                        gam_model=gam_model,
                    )
                    for pos, r_res in zip(reanchor_positions, reanchor_results, strict=True):
                        reanchored_by_pos[pos] = float(
                            r_res.ddg_gam if r_res.ddg_gam is not None else r_res.ddg_raw
                        )

            should_materialize = persistent_out_dir is not None or round_idx < cfg.rounds
            next_beam: list[BeamLead] = []
            for pos, cand in enumerate(selected_candidates):
                rank = pos + 1
                lead_id = f"round_{round_idx}_lead_{rank}"
                if should_materialize:
                    assert workdir is not None
                    pdb_path = workdir / f"round_{round_idx}" / f"lead_{rank}.pdb"
                    parent_prepared = parent_prepared_by_id[cand.parent_lead.lead_id]
                    parent_phase2 = parent_phase2_by_id[cand.parent_lead.lead_id]
                    parent_ens = parent_ensemble_by_id.get(cand.parent_lead.lead_id)
                    materialize_lead_pdb(
                        parent_prepared,
                        cand.incremental_mutations,
                        pdb_path,
                        mode=cfg.lead_materialization,
                        ensemble_pose_stack=(
                            parent_ens.pose_stack if parent_ens is not None else None
                        ),
                        active_block_indices=(
                            parent_ens.active_region_indices
                            if parent_ens is not None
                            else None
                        ),
                        phase2_config=parent_phase2,
                        device=runtime.device,
                        allow_interface_breaks=cfg.allow_interface_breaks,
                    )
                    lead_spec = ComplexSpec(
                        structure_path=pdb_path,
                        paratope_chains=complex_spec.paratope_chains,
                        antigen_chains=complex_spec.antigen_chains,
                        crop_mode="none",
                        crop_radius_angstrom=None,
                    )
                    structure_path: Path | None = pdb_path
                else:
                    lead_spec = complex_spec
                    structure_path = None

                next_beam.append(
                    BeamLead(
                        lead_id=lead_id,
                        round_idx=round_idx,
                        parent_lead_id=cand.parent_lead.lead_id,
                        complex_spec=lead_spec,
                        cumulative_mutations=cand.cumulative_mutations,
                        incremental_mutations=cand.incremental_mutations,
                        cumulative_ddg=cand.cumulative_ddg,
                        incremental_ddg=cand.incremental_objective,
                        ranking_score=cand.ranking_score,
                        ddg_raw=cand.ddg_raw,
                        ddg_gam=cand.ddg_gam,
                        ddg_stability_raw=cand.ddg_stability_raw,
                        ddg_std=cand.ddg_std,
                        ddg_sem=cand.ddg_sem,
                        reanchored_ddg=reanchored_by_pos.get(pos),
                        structure_path=structure_path,
                    )
                )

            parent_ensemble_by_id.clear()
            parent_prepared_by_id.clear()

            selected_tuple = tuple(next_beam)
            round_summaries.append(
                RoundSummary(
                    round_idx=round_idx,
                    num_active_leads=num_active_leads,
                    num_proposed=num_proposed,
                    num_liability_filtered=num_liability_filtered,
                    num_scored=num_scored,
                    num_stability_filtered=num_stability_filtered,
                    num_deduplicated=num_deduplicated,
                    selected_leads=selected_tuple,
                )
            )
            active_beam = next_beam

    if persistent_out_dir is None:
        active_beam = [
            _clear_ephemeral_structure_path(lead, complex_spec) for lead in active_beam
        ]
        round_summaries = [
            replace(
                summary,
                selected_leads=tuple(
                    _clear_ephemeral_structure_path(lead, complex_spec)
                    for lead in summary.selected_leads
                ),
            )
            for summary in round_summaries
        ]

    final_beam = tuple(active_beam)
    best_lead = final_beam[0]
    history = RoundHistory(rounds=tuple(round_summaries), records=tuple(all_records))

    parquet_path: Path | None = None
    csv_path: Path | None = None
    summary_path: Path | None = None
    if persistent_out_dir is not None:
        parquet_path = persistent_out_dir / "round_history.parquet"
        csv_path = persistent_out_dir / "round_history.csv"
        summary_path = persistent_out_dir / "summary.json"

    result = OptimizeResult(
        best_lead=best_lead,
        final_beam=final_beam,
        history=history,
        scoring_metric=scoring_metric,
        halted_early=halted_early,
        halt_reason=halt_reason,
        round_history_parquet_path=parquet_path,
        round_history_csv_path=csv_path,
        summary_json_path=summary_path,
    )

    if persistent_out_dir is not None:
        assert parquet_path is not None
        assert csv_path is not None
        assert summary_path is not None
        _write_round_history_parquet(history.records, parquet_path)
        _write_round_history_csv(history.records, csv_path)
        _write_summary_json(result, summary_path)

    return result
