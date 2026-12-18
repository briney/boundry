"""Stateless sharded head-to-head benchmark runner, atomic checkpointing, and GAM aggregator."""

from __future__ import annotations

import csv
import io
import json
import math
import os
import re
import tempfile
import time
from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

from boundry.benchmarks.metrics import (
    ComplexTiming,
    ProtocolLeaderboardRow,
    ScoringHead,
    SplitMetrics,
    ThroughputMetrics,
    compute_pareto_frontier,
    evaluate_stratified_predictions,
    summarize_throughput,
)
from boundry.benchmarks.skempi import (
    BenchmarkEntry,
    BenchmarkSplit,
    load_benchmark_entries,
)
from boundry.core.cache import EnsembleCache
from boundry.core.errors import BoundryError, RuntimeEnvironmentError, ValidationError
from boundry.core.prep import prepare_complex, validate_mutation_set
from boundry.core.types import ComplexSpec, DdGResult, HetatmPolicy, MutationSet
from boundry.ensembles.base import (
    ProtocolConfig,
    TmolBackrubConfig,
    parse_protocol_config,
)
from boundry.scoring.gam import (
    GamFeatureSet,
    GamFitConfig,
    GamModel,
    GamObservation,
    load_gam_artifact,
    nested_cv_gam,
    normalize_gam_protocol_id,
    normalize_gam_split,
    save_gam_artifact,
)
from boundry.scoring.phase2 import (
    Phase2Config,
    score_phase2_ensemble,
    validate_phase2_mutation_targets,
)
from boundry.scoring.shell import group_mutations_by_shell
from boundry.workflows.score import (
    _detect_runtime_or_raise,
    _extract_heavy_coords_and_blocks,
    _generate_from_prepared,
    _merge_phase2_config,
    _require_tmol_runtime,
)

BENCHMARK_CHECKPOINT_SCHEMA_VERSION = "1.0"
BENCHMARK_SUMMARY_SCHEMA_VERSION = "1.0"

_VALID_SPLITS: frozenset[str] = frozenset(
    {"ab_ag", "ab_bind_homology", "zemu", "skempi_all"}
)
_VALID_ERROR_POLICIES: frozenset[str] = frozenset({"record", "raise"})
_STRATIFICATION_ORDER: tuple[str, ...] = (
    "overall",
    "single_point",
    "multi_point",
    "small_to_large",
    "affinity_improving",
)


def _validate_bool(value: Any, *, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValidationError(
            f"{name} must be a bool, got {type(value).__name__}.",
            hint=f"Pass True or False for {name}.",
        )
    return value


def _validate_int_bound(value: Any, *, name: str, min_val: int) -> int:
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


def _validate_finite_float(value: Any, *, name: str) -> float:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not math.isfinite(float(value))
    ):
        raise ValidationError(
            f"{name} must be a finite real number, got {value!r}.",
            hint=f"Ensure {name} does not contain NaN, Inf, or non-numeric values.",
        )
    return float(value)


def _validate_non_empty_path(value: Any, *, name: str) -> Path:
    if isinstance(value, Path):
        return value
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            raise ValidationError(
                f"{name} cannot be empty.",
                hint=f"Provide a valid filesystem path for {name}.",
            )
        return Path(cleaned)
    raise ValidationError(
        f"{name} must be a Path or str, got {type(value).__name__}.",
        hint=f"Provide a valid filesystem path for {name}.",
    )


def _ensure_writable_dir(path: Path, *, name: str) -> Path:
    if path.exists() and not path.is_dir():
        raise ValidationError(
            f"{name} path '{path}' exists and is not a directory.",
            hint=f"Specify a writable directory path for {name}.",
        )
    return path


def _validate_existing_dir(path: Path, *, name: str, hint: str) -> Path:
    if not path.exists() or not path.is_dir():
        raise ValidationError(
            f"{name} '{path}' does not exist or is not a directory.",
            error_code="BENCHMARK_DATA_MISSING",
            hint=hint,
        )
    return path


def _coerce_hetatm_policy(value: Any) -> HetatmPolicy:
    if isinstance(value, HetatmPolicy):
        return value
    if isinstance(value, str):
        try:
            return HetatmPolicy(value.strip().lower())
        except ValueError as exc:
            raise ValidationError(
                f"Invalid hetatm_policy {value!r}.",
                hint="Choose one of: strict, warn_and_strip, preserve.",
            ) from exc
    raise ValidationError(
        f"hetatm_policy must be a HetatmPolicy or str, got {type(value).__name__}.",
        hint="Choose one of: strict, warn_and_strip, preserve.",
    )


def _reject_json_constant(token: str) -> Any:
    raise ValidationError(
        f"Invalid non-finite JSON constant {token!r} in benchmark artifact.",
        hint="Benchmark checkpoint and summary JSON files must contain only finite numbers.",
    )


def _atomic_write_text(path: Path, content: str, *, newline: str | None = None) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=str(target.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline=newline) as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def _atomic_write_json(path: Path, payload: Any) -> Path:
    try:
        serialized = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    except (TypeError, ValueError) as exc:
        raise ValidationError(
            f"Cannot serialize JSON payload for '{path}': {exc}",
            hint="Ensure all recorded benchmark fields and metrics are finite JSON values.",
        ) from exc
    return _atomic_write_text(path, serialized)


def _sanitize_filename_token(value: str) -> str:
    replaced = value.replace("+", "_plus_")
    sanitized = re.sub(r"[^A-Za-z0-9_-]+", "_", replaced).strip("_")
    return sanitized or "item"


def _complex_key_for_entry(entry: BenchmarkEntry) -> str:
    return f"{entry.pdb_id.upper()}_{''.join(entry.paratope_chains)}_{''.join(entry.antigen_chains)}"


def _format_mutation_set(mut_set: MutationSet) -> str:
    return ",".join(
        f"{m.residue_id.format()}:{m.wt_block}->{m.mut_block}" for m in mut_set.mutations
    )


def _resolve_protocol_descriptor(
    spec: ProtocolConfig | str,
    *,
    num_frames: int,
    seed: int,
    per_site_shell: bool,
) -> tuple[ProtocolConfig, str, str, bool]:
    proto_cfg = parse_protocol_config(spec, num_frames=num_frames, seed=seed)
    protocol_id = normalize_gam_protocol_id(proto_cfg)
    is_per_site = bool(per_site_shell and isinstance(proto_cfg, TmolBackrubConfig))
    protocol_label = f"{protocol_id}+per_site_shell" if is_per_site else protocol_id
    return proto_cfg, protocol_id, protocol_label, is_per_site


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _partition_entries_by_complex(
    entries: Sequence[BenchmarkEntry],
    *,
    shard_index: int,
    num_shards: int,
) -> tuple[dict[str, list[BenchmarkEntry]], list[str], list[str]]:
    raw_grouped: dict[str, list[BenchmarkEntry]] = {}
    for entry in entries:
        ckey = _complex_key_for_entry(entry)
        raw_grouped.setdefault(ckey, []).append(entry)

    grouped: dict[str, list[BenchmarkEntry]] = {}
    for ckey, group in raw_grouped.items():
        distinct_paths = {e.structure_path for e in group}
        if len(distinct_paths) <= 1:
            grouped[ckey] = group
        else:
            for entry in group:
                sub_key = f"{ckey}__{entry.source_dataset}"
                grouped.setdefault(sub_key, []).append(entry)

    sorted_keys = sorted(grouped)
    shard_keys = [
        key for idx, key in enumerate(sorted_keys) if idx % num_shards == shard_index
    ]
    return grouped, sorted_keys, shard_keys


def _split_metrics_to_dict(metrics: SplitMetrics) -> dict[str, Any]:
    return {
        "num_mutations": metrics.num_mutations,
        "num_complexes": metrics.num_complexes,
        "num_evaluated_complexes": metrics.num_evaluated_complexes,
        "per_complex_mean_pearson_r": metrics.per_complex_mean_pearson_r,
        "per_complex_mean_spearman_rho": metrics.per_complex_mean_spearman_rho,
        "global_pearson_r": metrics.global_pearson_r,
        "global_spearman_rho": metrics.global_spearman_rho,
        "mae": metrics.mae,
        "rmse": metrics.rmse,
        "stabilizing_auroc": metrics.stabilizing_auroc,
        "precision_at_top_10pct": metrics.precision_at_top_10pct,
    }


def _throughput_metrics_to_dict(metrics: ThroughputMetrics) -> dict[str, Any]:
    return {
        "num_complexes": metrics.num_complexes,
        "num_mutations": metrics.num_mutations,
        "total_phase1_seconds": metrics.total_phase1_seconds,
        "total_phase2_seconds": metrics.total_phase2_seconds,
        "cold_seconds_per_mutation": metrics.cold_seconds_per_mutation,
        "warm_100_seconds_per_mutation": metrics.warm_100_seconds_per_mutation,
        "warm_1000_seconds_per_mutation": metrics.warm_1000_seconds_per_mutation,
    }


def _leaderboard_row_to_dict(row: ProtocolLeaderboardRow) -> dict[str, Any]:
    return {
        "protocol_label": row.protocol_label,
        "num_frames": row.num_frames,
        "scoring_head": row.scoring_head,
        "split": row.split,
        "on_pareto_frontier": row.on_pareto_frontier,
        "overall": _split_metrics_to_dict(row.overall),
        "stratified": {
            key: _split_metrics_to_dict(row.stratified[key])
            for key in _STRATIFICATION_ORDER
            if key in row.stratified
        },
        "throughput": _throughput_metrics_to_dict(row.throughput),
    }


@dataclass(frozen=True)
class BenchmarkRunConfig:
    """Configuration for a deterministic, complex-sharded benchmark sweep."""

    data_dir: Path | str | None
    output_dir: Path | str
    split: BenchmarkSplit = "ab_ag"
    protocols: tuple[ProtocolConfig | str, ...] = ("C-pre",)
    num_frames_list: tuple[int, ...] = (35,)
    cache_dir: Path | str | None = None
    shard_index: int = 0
    num_shards: int = 1
    per_site_shell: bool = False
    hetatm_policy: HetatmPolicy = HetatmPolicy.WARN_AND_STRIP
    allow_interface_breaks: bool = False
    on_complex_error: Literal["record", "raise"] = "record"
    resume: bool = True
    max_min_iter: int = 200
    seed: int = 0
    device: str | torch.device | None = None

    def __post_init__(self) -> None:
        if self.data_dir is not None:
            object.__setattr__(
                self, "data_dir", _validate_non_empty_path(self.data_dir, name="data_dir")
            )
        object.__setattr__(
            self, "output_dir", _validate_non_empty_path(self.output_dir, name="output_dir")
        )
        if self.cache_dir is not None:
            object.__setattr__(
                self, "cache_dir", _validate_non_empty_path(self.cache_dir, name="cache_dir")
            )

        if self.split not in _VALID_SPLITS:
            raise ValidationError(
                f"Unsupported benchmark split {self.split!r}.",
                hint=f"Choose one of: {', '.join(sorted(_VALID_SPLITS))}.",
            )

        if isinstance(self.protocols, (str, bytes)) or not isinstance(self.protocols, Sequence):
            raise ValidationError(
                "protocols must be a non-empty sequence of protocol names or ProtocolConfig objects.",
                hint="Pass e.g. ('C-pre',) instead of a bare string.",
            )
        if not self.protocols:
            raise ValidationError(
                "protocols must be non-empty.",
                hint="Provide at least one protocol (e.g. ('C-pre',)).",
            )
        validated_protocols: list[ProtocolConfig | str] = []
        for idx, proto in enumerate(self.protocols):
            try:
                parse_protocol_config(proto)
            except TypeError as exc:
                raise ValidationError(
                    f"protocols[{idx}] must be a ProtocolConfig or str: {exc}",
                    hint="Use preset strings like 'C-pre' or ProtocolConfig instances.",
                ) from exc
            validated_protocols.append(proto)
        object.__setattr__(self, "protocols", tuple(validated_protocols))

        if isinstance(self.num_frames_list, (str, bytes)) or not isinstance(
            self.num_frames_list, Sequence
        ):
            raise ValidationError(
                "num_frames_list must be a non-empty sequence of positive integers.",
                hint="Pass e.g. (35,) or (5, 15, 35).",
            )
        if not self.num_frames_list:
            raise ValidationError(
                "num_frames_list must be non-empty.",
                hint="Provide at least one positive frame count (e.g. (35,)).",
            )
        seen_frames: list[int] = []
        for idx, nf in enumerate(self.num_frames_list):
            validated_nf = _validate_int_bound(nf, name=f"num_frames_list[{idx}]", min_val=1)
            if validated_nf not in seen_frames:
                seen_frames.append(validated_nf)
        object.__setattr__(self, "num_frames_list", tuple(seen_frames))

        num_shards = _validate_int_bound(self.num_shards, name="num_shards", min_val=1)
        shard_index = _validate_int_bound(self.shard_index, name="shard_index", min_val=0)
        if shard_index >= num_shards:
            raise ValidationError(
                f"shard_index ({shard_index}) must satisfy 0 <= shard_index < num_shards ({num_shards}).",
                hint=f"Specify shard_index in [0, {num_shards - 1}].",
            )
        object.__setattr__(self, "num_shards", num_shards)
        object.__setattr__(self, "shard_index", shard_index)

        object.__setattr__(
            self,
            "per_site_shell",
            _validate_bool(self.per_site_shell, name="per_site_shell"),
        )
        object.__setattr__(
            self,
            "hetatm_policy",
            _coerce_hetatm_policy(self.hetatm_policy),
        )
        object.__setattr__(
            self,
            "allow_interface_breaks",
            _validate_bool(self.allow_interface_breaks, name="allow_interface_breaks"),
        )
        if self.on_complex_error not in _VALID_ERROR_POLICIES:
            raise ValidationError(
                f"Invalid on_complex_error {self.on_complex_error!r}.",
                hint="Choose 'record' or 'raise'.",
            )
        object.__setattr__(self, "resume", _validate_bool(self.resume, name="resume"))
        object.__setattr__(
            self,
            "max_min_iter",
            _validate_int_bound(self.max_min_iter, name="max_min_iter", min_val=0),
        )
        if isinstance(self.seed, bool) or not isinstance(self.seed, Integral):
            raise ValidationError(
                f"seed must be an integer, got {type(self.seed).__name__}.",
                hint="Specify an integer RNG seed.",
            )
        object.__setattr__(self, "seed", int(self.seed))


@dataclass(frozen=True)
class BenchmarkShardPreflight:
    """Fast CPU preflight report summarizing a benchmark shard's complex/mutation counts."""

    split: str
    total_complexes: int
    shard_complexes: int
    shard_mutations: int
    protocols: tuple[str, ...]
    num_frames_list: tuple[int, ...]
    shard_index: int
    num_shards: int

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable preflight dictionary."""
        return {
            "split": self.split,
            "total_complexes": self.total_complexes,
            "shard_complexes": self.shard_complexes,
            "shard_mutations": self.shard_mutations,
            "protocols": list(self.protocols),
            "num_frames_list": list(self.num_frames_list),
            "shard_index": self.shard_index,
            "num_shards": self.num_shards,
        }


@dataclass(frozen=True)
class BenchmarkShardSummary:
    """Execution summary returned by run_benchmark_shard."""

    output_dir: Path
    shard_index: int
    num_shards: int
    completed_checkpoints: int
    skipped_checkpoints: int
    failed_complexes: int
    checkpoint_paths: tuple[Path, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable shard execution summary."""
        return {
            "output_dir": str(self.output_dir),
            "shard_index": self.shard_index,
            "num_shards": self.num_shards,
            "completed_checkpoints": self.completed_checkpoints,
            "skipped_checkpoints": self.skipped_checkpoints,
            "failed_complexes": self.failed_complexes,
            "checkpoint_paths": [str(p) for p in self.checkpoint_paths],
        }


@dataclass(frozen=True)
class BenchmarkSummaryReport:
    """Aggregated leaderboard, Pareto frontier, and exported artifact paths."""

    rows: tuple[ProtocolLeaderboardRow, ...]
    pareto_rows: tuple[ProtocolLeaderboardRow, ...]
    leaderboard_md_path: Path
    leaderboard_csv_path: Path
    predictions_csv_path: Path
    summary_json_path: Path
    exported_gam_paths: tuple[Path, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary report dictionary."""
        return {
            "rows": [_leaderboard_row_to_dict(r) for r in self.rows],
            "pareto_rows": [_leaderboard_row_to_dict(r) for r in self.pareto_rows],
            "leaderboard_md_path": str(self.leaderboard_md_path),
            "leaderboard_csv_path": str(self.leaderboard_csv_path),
            "predictions_csv_path": str(self.predictions_csv_path),
            "summary_json_path": str(self.summary_json_path),
            "exported_gam_paths": [str(p) for p in self.exported_gam_paths],
        }


def _check_or_register_protocol_config(
    seen: dict[tuple[str, int], ProtocolConfig],
    *,
    protocol_label: str,
    num_frames: int,
    proto_cfg: ProtocolConfig,
) -> bool:
    key = (protocol_label, num_frames)
    prev_cfg = seen.get(key)
    if prev_cfg is None:
        seen[key] = proto_cfg
        return True
    if prev_cfg != proto_cfg:
        raise ValidationError(
            f"Protocol configurations collide on label {protocol_label!r} "
            f"(num_frames={num_frames}) with distinct settings.",
            hint=(
                "Pass distinct protocol presets or run colliding custom ProtocolConfig "
                "settings in separate output directories."
            ),
        )
    return False


def _resolve_unique_protocol_specs(config: BenchmarkRunConfig) -> list[tuple[ProtocolConfig | str, str]]:
    """Resolve and preserve unique protocol labels in input order."""
    seen: dict[tuple[str, int], ProtocolConfig] = {}
    resolved: list[tuple[ProtocolConfig | str, str]] = []
    first_nf = config.num_frames_list[0]
    for spec in config.protocols:
        proto_cfg, _pid, label, _is_ps = _resolve_protocol_descriptor(
            spec,
            num_frames=first_nf,
            seed=config.seed,
            per_site_shell=config.per_site_shell,
        )
        if _check_or_register_protocol_config(
            seen,
            protocol_label=label,
            num_frames=first_nf,
            proto_cfg=proto_cfg,
        ):
            resolved.append((spec, label))
    return resolved


def check_benchmark_shard(config: BenchmarkRunConfig) -> BenchmarkShardPreflight:
    """Validate benchmark data and compute complex-sharded preflight counts without tmol."""
    if not isinstance(config, BenchmarkRunConfig):
        raise TypeError(
            f"config must be a BenchmarkRunConfig, got {type(config).__name__}."
        )
    entries = load_benchmark_entries(config.data_dir, split=config.split)
    grouped, sorted_keys, shard_keys = _partition_entries_by_complex(
        entries,
        shard_index=config.shard_index,
        num_shards=config.num_shards,
    )
    shard_mutations = sum(len(grouped[key]) for key in shard_keys)
    protocol_labels = tuple(label for _spec, label in _resolve_unique_protocol_specs(config))
    return BenchmarkShardPreflight(
        split=config.split,
        total_complexes=len(sorted_keys),
        shard_complexes=len(shard_keys),
        shard_mutations=shard_mutations,
        protocols=protocol_labels,
        num_frames_list=config.num_frames_list,
        shard_index=config.shard_index,
        num_shards=config.num_shards,
    )


def _checkpoint_filename(protocol_label: str, num_frames: int, complex_key: str) -> str:
    safe_protocol = _sanitize_filename_token(protocol_label)
    safe_complex = _sanitize_filename_token(complex_key)
    return f"{safe_protocol}__n{num_frames}__{safe_complex}.json"


def _should_skip_existing_checkpoint(
    ckpt_path: Path,
    *,
    resume: bool,
    split: str,
    protocol_label: str,
    num_frames: int,
    complex_key: str,
    per_site_shell: bool,
    expected_entry_ids: Sequence[str],
) -> bool:
    if not ckpt_path.is_file() or ckpt_path.suffix != ".json" or ckpt_path.name.startswith("."):
        return False
    try:
        ckpt = _load_checkpoint_payload(ckpt_path)
    except ValidationError:
        return False

    if ckpt.split != split:
        raise ValidationError(
            f"Existing checkpoint '{ckpt_path}' belongs to split '{ckpt.split}', "
            f"which conflicts with configured split '{split}'.",
            hint=(
                "Use a separate --output-dir per benchmark split so splits never mix "
                "or overwrite checkpoints."
            ),
        )

    if not resume:
        return False

    actual_ids = sorted(rec["entry_id"] for rec in ckpt.records)
    expected_ids = sorted(expected_entry_ids)
    return (
        ckpt.protocol_label == protocol_label
        and ckpt.num_frames == num_frames
        and ckpt.complex_key == complex_key
        and ckpt.per_site_shell == per_site_shell
        and actual_ids == expected_ids
    )


def _append_shard_error(
    errors_path: Path,
    *,
    complex_key: str,
    entries: Sequence[BenchmarkEntry],
    split: str,
    shard_index: int,
    protocol_label: str | None,
    num_frames: int | None,
    exc: Exception,
) -> None:
    errors_path.parent.mkdir(parents=True, exist_ok=True)
    rep = entries[0]
    record: dict[str, Any] = {
        "complex_key": complex_key,
        "pdb_id": rep.pdb_id,
        "paratope_chains": list(rep.paratope_chains),
        "antigen_chains": list(rep.antigen_chains),
        "structure_path": str(rep.structure_path),
        "split": split,
        "shard_index": shard_index,
        "protocol_label": protocol_label,
        "num_frames": num_frames,
        "error_type": type(exc).__name__,
        "error_code": getattr(exc, "error_code", None),
        "message": str(exc),
        "hint": getattr(exc, "hint", ""),
    }
    line = json.dumps(record, sort_keys=True) + "\n"
    with errors_path.open("a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def _score_complex_task(
    *,
    prepared: Any,
    complex_entries: Sequence[BenchmarkEntry],
    proto_cfg: ProtocolConfig,
    is_per_site: bool,
    base_p2_config: Phase2Config,
    allow_interface_breaks: bool,
    device: torch.device,
    cache: EnsembleCache | None,
) -> tuple[list[DdGResult], float, float, bool]:
    mutation_sets = [entry.mutation_set for entry in complex_entries]

    if is_per_site:
        heavy_coords, heavy_block_idx = _extract_heavy_coords_and_blocks(prepared)
        shell_groups = group_mutations_by_shell(
            mutation_sets=mutation_sets,
            numbering_map=prepared.numbering_map,
            heavy_coords=heavy_coords,
            heavy_block_idx=heavy_block_idx,
            radius_angstrom=base_p2_config.shell_radius,
        )
        indices_by_mut: dict[MutationSet, deque[int]] = defaultdict(deque)
        for idx, mut_set in enumerate(mutation_sets):
            indices_by_mut[mut_set].append(idx)

        ordered_results: list[DdGResult | None] = [None] * len(complex_entries)
        total_p1 = 0.0
        total_p2 = 0.0
        cache_hits: list[bool] = []

        for shell_group in shell_groups:
            _sync_device(device)
            t0 = time.perf_counter()
            ensemble_res = _generate_from_prepared(
                prepared,
                proto_cfg,
                device,
                active_region=shell_group.shell_indices,
                cache=cache,
            )
            _sync_device(device)
            total_p1 += time.perf_counter() - t0
            cache_hits.append(bool(ensemble_res.cache_hit))

            eff_p2_cfg = _merge_phase2_config(
                base_p2_config, ensemble_res.phase2_override, proto_cfg
            )
            _sync_device(device)
            t1 = time.perf_counter()
            shell_results, _ = score_phase2_ensemble(
                prepared=prepared,
                ensemble_pose_stack=ensemble_res.pose_stack,
                mutation_sets=shell_group.mutation_sets,
                config=eff_p2_cfg,
                device=device,
                allow_interface_breaks=allow_interface_breaks,
            )
            _sync_device(device)
            total_p2 += time.perf_counter() - t1

            for res in shell_results:
                out_pos = indices_by_mut[res.mutation_set].popleft()
                ordered_results[out_pos] = res

        final_results = [res for res in ordered_results if res is not None]
        if len(final_results) != len(complex_entries):
            raise ValidationError(
                f"Expected {len(complex_entries)} scored results across per-site shells, got {len(final_results)}.",
                hint="Verify all mutations mapped uniquely back from shell groups.",
            )
        all_hits = bool(cache_hits) and all(cache_hits)
        return final_results, total_p1, total_p2, all_hits

    _sync_device(device)
    t0 = time.perf_counter()
    ensemble_res = _generate_from_prepared(
        prepared,
        proto_cfg,
        device,
        active_region=None,
        cache=cache,
    )
    _sync_device(device)
    p1_seconds = time.perf_counter() - t0

    eff_p2_cfg = _merge_phase2_config(base_p2_config, ensemble_res.phase2_override, proto_cfg)
    _sync_device(device)
    t1 = time.perf_counter()
    results, _ = score_phase2_ensemble(
        prepared=prepared,
        ensemble_pose_stack=ensemble_res.pose_stack,
        mutation_sets=mutation_sets,
        config=eff_p2_cfg,
        device=device,
        allow_interface_breaks=allow_interface_breaks,
    )
    _sync_device(device)
    p2_seconds = time.perf_counter() - t1
    return results, p1_seconds, p2_seconds, bool(ensemble_res.cache_hit)


def _build_checkpoint_payload(
    *,
    split: str,
    protocol_label: str,
    protocol_id: str,
    num_frames: int,
    complex_key: str,
    phase1_seconds: float,
    phase2_seconds: float,
    cache_hit: bool,
    per_site_shell: bool,
    entries: Sequence[BenchmarkEntry],
    results: Sequence[DdGResult],
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for entry, res in zip(entries, results, strict=True):
        records.append(
            {
                "entry_id": entry.entry_id,
                "pdb_id": entry.pdb_id,
                "paratope_chains": list(entry.paratope_chains),
                "antigen_chains": list(entry.antigen_chains),
                "cluster_id": entry.cluster_id,
                "mutations": _format_mutation_set(entry.mutation_set),
                "ddg_exp": float(entry.ddg_exp),
                "is_censored": bool(entry.is_censored),
                "censor_direction": entry.censor_direction,
                "is_single_point": bool(entry.is_single_point),
                "is_multi_point": bool(entry.is_multi_point),
                "is_small_to_large": bool(entry.is_small_to_large),
                "is_affinity_improving": bool(entry.is_affinity_improving),
                "ddg_raw": float(res.ddg_raw),
                "ddg_stability_raw": float(res.ddg_stability_raw),
                "ddg_std": float(res.ddg_std),
                "ddg_sem": float(res.ddg_sem),
                "ddg_median": float(res.ddg_median),
                "per_term_interface_deltas": {
                    str(k): float(v) for k, v in res.per_term_interface_deltas.items()
                },
                "per_term_stability_deltas": {
                    str(k): float(v) for k, v in res.per_term_stability_deltas.items()
                },
            }
        )

    return {
        "schema_version": BENCHMARK_CHECKPOINT_SCHEMA_VERSION,
        "split": split,
        "protocol_label": protocol_label,
        "protocol_id": protocol_id,
        "num_frames": int(num_frames),
        "complex_key": complex_key,
        "phase1_seconds": float(phase1_seconds),
        "phase2_seconds": float(phase2_seconds),
        "cache_hit": bool(cache_hit),
        "per_site_shell": bool(per_site_shell),
        "records": records,
    }


def _is_per_complex_failure(exc: Exception) -> bool:
    if isinstance(exc, RuntimeEnvironmentError):
        return False
    if isinstance(exc, (BoundryError, OSError, ValueError, RuntimeError)):
        return True
    cls = exc.__class__
    return cls.__name__ == "OpenMMException" or cls.__module__.startswith("openmm")


def run_benchmark_shard(config: BenchmarkRunConfig) -> BenchmarkShardSummary:
    """Execute one deterministic complex shard and write atomic per-complex checkpoints."""
    if not isinstance(config, BenchmarkRunConfig):
        raise TypeError(
            f"config must be a BenchmarkRunConfig, got {type(config).__name__}."
        )

    runtime = _detect_runtime_or_raise(config.device)
    _require_tmol_runtime(runtime, caller="run_benchmark_shard")

    entries = load_benchmark_entries(config.data_dir, split=config.split)
    grouped, _sorted_keys, shard_keys = _partition_entries_by_complex(
        entries,
        shard_index=config.shard_index,
        num_shards=config.num_shards,
    )

    output_dir = _ensure_writable_dir(Path(config.output_dir), name="output_dir")
    checkpoints_dir = output_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    errors_path = output_dir / f"errors_shard_{config.shard_index}.jsonl"
    cache = (
        EnsembleCache(_ensure_writable_dir(Path(config.cache_dir), name="cache_dir"))
        if config.cache_dir is not None
        else None
    )

    unique_protocols = _resolve_protocol_specs_with_frames(config)
    base_p2_config = Phase2Config(max_min_iter=config.max_min_iter, seed=config.seed)

    completed_checkpoints = 0
    skipped_checkpoints = 0
    failed_complex_keys: set[str] = set()
    checkpoint_paths: list[Path] = []

    for complex_key in shard_keys:
        complex_entries = grouped[complex_key]
        expected_entry_ids = [entry.entry_id for entry in complex_entries]
        pending_tasks: list[tuple[ProtocolConfig, str, str, int, bool, Path]] = []

        for proto_cfg, protocol_id, protocol_label, num_frames, is_per_site in unique_protocols:
            ckpt_path = checkpoints_dir / _checkpoint_filename(
                protocol_label, num_frames, complex_key
            )
            if _should_skip_existing_checkpoint(
                ckpt_path,
                resume=config.resume,
                split=config.split,
                protocol_label=protocol_label,
                num_frames=num_frames,
                complex_key=complex_key,
                per_site_shell=is_per_site,
                expected_entry_ids=expected_entry_ids,
            ):
                skipped_checkpoints += 1
                checkpoint_paths.append(ckpt_path)
            else:
                pending_tasks.append(
                    (proto_cfg, protocol_id, protocol_label, num_frames, is_per_site, ckpt_path)
                )

        if not pending_tasks:
            continue

        rep = complex_entries[0]
        complex_spec = ComplexSpec(
            structure_path=rep.structure_path,
            paratope_chains=rep.paratope_chains,
            antigen_chains=rep.antigen_chains,
        )
        try:
            prepared = prepare_complex(complex_spec, hetatm_policy=config.hetatm_policy)
        except RuntimeEnvironmentError:
            raise
        except Exception as exc:
            if not _is_per_complex_failure(exc) or config.on_complex_error == "raise":
                raise
            failed_complex_keys.add(complex_key)
            _append_shard_error(
                errors_path,
                complex_key=complex_key,
                entries=complex_entries,
                split=config.split,
                shard_index=config.shard_index,
                protocol_label=None,
                num_frames=None,
                exc=exc,
            )
            continue

        valid_entries: list[BenchmarkEntry] = []
        for entry in complex_entries:
            try:
                validate_mutation_set(
                    prepared,
                    entry.mutation_set,
                    allow_interface_breaks=config.allow_interface_breaks,
                    break_radius_angstrom=base_p2_config.shell_radius,
                )
                validate_phase2_mutation_targets(prepared, [entry.mutation_set])
            except RuntimeEnvironmentError:
                raise
            except Exception as exc:
                if not _is_per_complex_failure(exc) or config.on_complex_error == "raise":
                    raise
                _append_shard_error(
                    errors_path,
                    complex_key=complex_key,
                    entries=[entry],
                    split=config.split,
                    shard_index=config.shard_index,
                    protocol_label=None,
                    num_frames=None,
                    exc=exc,
                )
            else:
                valid_entries.append(entry)

        if not valid_entries:
            failed_complex_keys.add(complex_key)
            continue

        if len(valid_entries) < len(complex_entries):
            valid_entry_ids = [entry.entry_id for entry in valid_entries]
            filtered_pending: list[tuple[ProtocolConfig, str, str, int, bool, Path]] = []
            for task in pending_tasks:
                _pc, _pid, p_label, nf, is_ps, ckpt_path = task
                if _should_skip_existing_checkpoint(
                    ckpt_path,
                    resume=config.resume,
                    split=config.split,
                    protocol_label=p_label,
                    num_frames=nf,
                    complex_key=complex_key,
                    per_site_shell=is_ps,
                    expected_entry_ids=valid_entry_ids,
                ):
                    skipped_checkpoints += 1
                    checkpoint_paths.append(ckpt_path)
                else:
                    filtered_pending.append(task)
            pending_tasks = filtered_pending
            if not pending_tasks:
                continue

        for proto_cfg, protocol_id, protocol_label, num_frames, is_per_site, ckpt_path in pending_tasks:
            try:
                results, p1_sec, p2_sec, cache_hit = _score_complex_task(
                    prepared=prepared,
                    complex_entries=valid_entries,
                    proto_cfg=proto_cfg,
                    is_per_site=is_per_site,
                    base_p2_config=base_p2_config,
                    allow_interface_breaks=config.allow_interface_breaks,
                    device=runtime.device,
                    cache=cache,
                )
                payload = _build_checkpoint_payload(
                    split=config.split,
                    protocol_label=protocol_label,
                    protocol_id=protocol_id,
                    num_frames=num_frames,
                    complex_key=complex_key,
                    phase1_seconds=p1_sec,
                    phase2_seconds=p2_sec,
                    cache_hit=cache_hit,
                    per_site_shell=is_per_site,
                    entries=valid_entries,
                    results=results,
                )
                _atomic_write_json(ckpt_path, payload)
                completed_checkpoints += 1
                checkpoint_paths.append(ckpt_path)
            except RuntimeEnvironmentError:
                raise
            except Exception as exc:
                if not _is_per_complex_failure(exc) or config.on_complex_error == "raise":
                    raise
                failed_complex_keys.add(complex_key)
                _append_shard_error(
                    errors_path,
                    complex_key=complex_key,
                    entries=valid_entries,
                    split=config.split,
                    shard_index=config.shard_index,
                    protocol_label=protocol_label,
                    num_frames=num_frames,
                    exc=exc,
                )

    return BenchmarkShardSummary(
        output_dir=output_dir,
        shard_index=config.shard_index,
        num_shards=config.num_shards,
        completed_checkpoints=completed_checkpoints,
        skipped_checkpoints=skipped_checkpoints,
        failed_complexes=len(failed_complex_keys),
        checkpoint_paths=tuple(checkpoint_paths),
    )


def _resolve_protocol_specs_with_frames(
    config: BenchmarkRunConfig,
) -> list[tuple[ProtocolConfig, str, str, int, bool]]:
    resolved: list[tuple[ProtocolConfig, str, str, int, bool]] = []
    seen_configs: dict[tuple[str, int], ProtocolConfig] = {}
    for spec in config.protocols:
        for num_frames in config.num_frames_list:
            proto_cfg, protocol_id, protocol_label, is_per_site = _resolve_protocol_descriptor(
                spec,
                num_frames=num_frames,
                seed=config.seed,
                per_site_shell=config.per_site_shell,
            )
            if _check_or_register_protocol_config(
                seen_configs,
                protocol_label=protocol_label,
                num_frames=num_frames,
                proto_cfg=proto_cfg,
            ):
                resolved.append(
                    (proto_cfg, protocol_id, protocol_label, num_frames, is_per_site)
                )
    return resolved


@dataclass(frozen=True)
class _LoadedCheckpoint:
    path: Path
    split: str
    protocol_label: str
    protocol_id: str
    num_frames: int
    complex_key: str
    phase1_seconds: float
    phase2_seconds: float
    cache_hit: bool
    per_site_shell: bool
    records: tuple[dict[str, Any], ...]


def _parse_delta_map(raw: Any, *, name: str) -> dict[str, float]:
    if not isinstance(raw, Mapping):
        raise ValidationError(
            f"{name} must be a JSON object mapping score terms to floats.",
            hint="Verify benchmark checkpoints were written by run_benchmark_shard().",
        )
    parsed: dict[str, float] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or not k:
            raise ValidationError(
                f"{name} keys must be non-empty strings, got {k!r}.",
                hint="Verify benchmark checkpoints contain valid term names.",
            )
        parsed[k] = _validate_finite_float(v, name=f"{name}[{k!r}]")
    return parsed


def _parse_chain_sequence(
    raw: Any,
    *,
    field_name: str,
    path_name: str,
    idx: int,
) -> tuple[str, ...]:
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise ValidationError(
            f"Malformed benchmark checkpoint '{path_name}': records[{idx}].{field_name} must be a list of non-empty strings.",
            hint="Regenerate the checkpoint file with run_benchmark_shard().",
        )
    chains: list[str] = []
    for elem_idx, ch in enumerate(raw):
        if not isinstance(ch, str) or not ch.strip():
            raise ValidationError(
                f"Malformed benchmark checkpoint '{path_name}': records[{idx}].{field_name}[{elem_idx}] must be a non-empty string.",
                hint="Regenerate the checkpoint file with run_benchmark_shard().",
            )
        chains.append(ch.strip())
    if not chains:
        raise ValidationError(
            f"Malformed benchmark checkpoint '{path_name}': empty {field_name} in records[{idx}].",
            hint="Regenerate the checkpoint file with run_benchmark_shard().",
        )
    return tuple(chains)


def _parse_checkpoint_record(
    raw_rec: Any,
    *,
    path_name: str,
    idx: int,
) -> dict[str, Any]:
    if not isinstance(raw_rec, Mapping):
        raise ValidationError(
            f"Malformed benchmark checkpoint '{path_name}': records[{idx}] must be an object.",
            hint="Regenerate the checkpoint file with run_benchmark_shard().",
        )
    for req_rec_key in (
        "entry_id",
        "pdb_id",
        "paratope_chains",
        "antigen_chains",
        "cluster_id",
        "ddg_exp",
        "ddg_raw",
        "per_term_interface_deltas",
    ):
        if req_rec_key not in raw_rec:
            raise ValidationError(
                f"Malformed benchmark checkpoint '{path_name}': records[{idx}] missing {req_rec_key!r}.",
                hint="Regenerate the checkpoint file with run_benchmark_shard().",
            )

    para_chains = _parse_chain_sequence(
        raw_rec["paratope_chains"],
        field_name="paratope_chains",
        path_name=path_name,
        idx=idx,
    )
    anti_chains = _parse_chain_sequence(
        raw_rec["antigen_chains"],
        field_name="antigen_chains",
        path_name=path_name,
        idx=idx,
    )

    ddg_exp = _validate_finite_float(raw_rec["ddg_exp"], name=f"{path_name}.records[{idx}].ddg_exp")
    ddg_raw = _validate_finite_float(raw_rec["ddg_raw"], name=f"{path_name}.records[{idx}].ddg_raw")
    ddg_stab = _validate_finite_float(
        raw_rec.get("ddg_stability_raw", 0.0),
        name=f"{path_name}.records[{idx}].ddg_stability_raw",
    )
    ddg_std = _validate_finite_float(
        raw_rec.get("ddg_std", 0.0),
        name=f"{path_name}.records[{idx}].ddg_std",
    )
    ddg_sem = _validate_finite_float(
        raw_rec.get("ddg_sem", 0.0),
        name=f"{path_name}.records[{idx}].ddg_sem",
    )
    ddg_median = _validate_finite_float(
        raw_rec.get("ddg_median", ddg_raw),
        name=f"{path_name}.records[{idx}].ddg_median",
    )
    censor_dir_raw = raw_rec.get("censor_direction")
    censor_dir: Literal["gt", "lt"] | None = (
        censor_dir_raw if censor_dir_raw in ("gt", "lt") else None
    )

    rec_prefix = f"{path_name}.records[{idx}]"
    return {
        "entry_id": str(raw_rec["entry_id"]),
        "pdb_id": str(raw_rec["pdb_id"]),
        "paratope_chains": para_chains,
        "antigen_chains": anti_chains,
        "cluster_id": str(raw_rec["cluster_id"]),
        "mutations": str(raw_rec.get("mutations", "")),
        "ddg_exp": ddg_exp,
        "is_censored": _validate_bool(
            raw_rec.get("is_censored", False), name=f"{rec_prefix}.is_censored"
        ),
        "censor_direction": censor_dir,
        "is_single_point": _validate_bool(
            raw_rec.get("is_single_point", True), name=f"{rec_prefix}.is_single_point"
        ),
        "is_multi_point": _validate_bool(
            raw_rec.get("is_multi_point", False), name=f"{rec_prefix}.is_multi_point"
        ),
        "is_small_to_large": _validate_bool(
            raw_rec.get("is_small_to_large", False), name=f"{rec_prefix}.is_small_to_large"
        ),
        "is_affinity_improving": _validate_bool(
            raw_rec.get("is_affinity_improving", ddg_exp <= -1.0),
            name=f"{rec_prefix}.is_affinity_improving",
        ),
        "ddg_raw": ddg_raw,
        "ddg_stability_raw": ddg_stab,
        "ddg_std": ddg_std,
        "ddg_sem": ddg_sem,
        "ddg_median": ddg_median,
        "per_term_interface_deltas": _parse_delta_map(
            raw_rec["per_term_interface_deltas"],
            name=f"{path_name}.records[{idx}].per_term_interface_deltas",
        ),
        "per_term_stability_deltas": _parse_delta_map(
            raw_rec.get("per_term_stability_deltas", {}),
            name=f"{path_name}.records[{idx}].per_term_stability_deltas",
        ),
    }


def _load_checkpoint_payload(path: Path) -> _LoadedCheckpoint:
    try:
        raw_text = path.read_text(encoding="utf-8")
        payload = json.loads(raw_text, parse_constant=_reject_json_constant)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValidationError(
            f"Failed to read benchmark checkpoint '{path}': {exc}",
            hint="Remove or regenerate the corrupt checkpoint JSON file.",
        ) from exc

    if not isinstance(payload, Mapping):
        raise ValidationError(
            f"Malformed benchmark checkpoint '{path}': expected JSON object.",
            hint="Regenerate the checkpoint file with run_benchmark_shard().",
        )

    for req_key in (
        "split",
        "protocol_label",
        "num_frames",
        "complex_key",
        "phase1_seconds",
        "phase2_seconds",
    ):
        if req_key not in payload:
            raise ValidationError(
                f"Malformed benchmark checkpoint '{path}': missing {req_key!r}.",
                hint="Regenerate the checkpoint file with run_benchmark_shard().",
            )

    split = str(payload["split"]).strip()
    protocol_label = str(payload["protocol_label"]).strip()
    if not split or not protocol_label:
        raise ValidationError(
            f"Malformed benchmark checkpoint '{path}': empty split or protocol_label.",
            hint="Regenerate the checkpoint file with run_benchmark_shard().",
        )
    raw_pid = payload.get("protocol_id")
    if isinstance(raw_pid, str) and raw_pid.strip():
        protocol_id = normalize_gam_protocol_id(raw_pid.strip())
    else:
        base_label = protocol_label.removesuffix("+per_site_shell")
        protocol_id = normalize_gam_protocol_id(base_label)

    num_frames = _validate_int_bound(
        payload["num_frames"], name=f"{path.name}.num_frames", min_val=1
    )
    complex_key = str(payload["complex_key"]).strip()
    if not complex_key:
        raise ValidationError(
            f"Malformed benchmark checkpoint '{path}': empty complex_key.",
            hint="Regenerate the checkpoint file with run_benchmark_shard().",
        )

    p1_sec = _validate_finite_float(payload["phase1_seconds"], name=f"{path.name}.phase1_seconds")
    p2_sec = _validate_finite_float(payload["phase2_seconds"], name=f"{path.name}.phase2_seconds")
    if p1_sec < 0.0 or p2_sec < 0.0:
        raise ValidationError(
            f"Malformed benchmark checkpoint '{path}': negative phase timing.",
            hint="Checkpoint phase timings must be >= 0.0.",
        )

    raw_records = payload.get("records")
    if raw_records is None:
        raw_records = payload.get("entries")
    if not isinstance(raw_records, Sequence) or isinstance(raw_records, (str, bytes)):
        raise ValidationError(
            f"Malformed benchmark checkpoint '{path}': 'records' must be a list.",
            hint="Regenerate the checkpoint file with run_benchmark_shard().",
        )

    parsed_records = [
        _parse_checkpoint_record(raw_rec, path_name=path.name, idx=idx)
        for idx, raw_rec in enumerate(raw_records)
    ]

    return _LoadedCheckpoint(
        path=path,
        split=split,
        protocol_label=protocol_label,
        protocol_id=protocol_id,
        num_frames=num_frames,
        complex_key=complex_key,
        phase1_seconds=p1_sec,
        phase2_seconds=p2_sec,
        cache_hit=_validate_bool(payload.get("cache_hit", False), name=f"{path.name}.cache_hit"),
        per_site_shell=_validate_bool(
            payload.get("per_site_shell", False), name=f"{path.name}.per_site_shell"
        ),
        records=tuple(parsed_records),
    )


def _entry_from_checkpoint_record(rec: Mapping[str, Any]) -> BenchmarkEntry:
    pdb_id = str(rec["pdb_id"])
    return BenchmarkEntry(
        entry_id=str(rec["entry_id"]),
        pdb_id=pdb_id,
        structure_path=Path(f"{pdb_id}.pdb"),
        paratope_chains=tuple(rec["paratope_chains"]),
        antigen_chains=tuple(rec["antigen_chains"]),
        mutation_set=MutationSet(mutations=()),
        ddg_exp=float(rec["ddg_exp"]),
        temperature_kelvin=298.15,
        replicate_count=1,
        replicate_std=0.0,
        is_censored=bool(rec["is_censored"]),
        censor_direction=rec["censor_direction"],
        cluster_id=str(rec["cluster_id"]),
        source_dataset="skempi_v2",
        is_antibody=True,
        is_homology_model=pdb_id.lower().startswith("hm_"),
        delta_sidechain_volume_a3=0.0,
        is_single_point=bool(rec["is_single_point"]),
        is_multi_point=bool(rec["is_multi_point"]),
        is_small_to_large=bool(rec["is_small_to_large"]),
        is_affinity_improving=bool(rec["is_affinity_improving"]),
    )


def _discover_checkpoint_files(runs_dir: Path) -> list[Path]:
    ckpt_subdir = runs_dir / "checkpoints"
    if ckpt_subdir.is_dir():
        scan_dir = ckpt_subdir
        exclude_summary = False
    else:
        scan_dir = runs_dir
        exclude_summary = True

    paths: list[Path] = []
    for candidate in sorted(scan_dir.iterdir()):
        if not candidate.is_file():
            continue
        if candidate.name.startswith(".") or ".tmp" in candidate.name:
            continue
        if candidate.suffix != ".json":
            continue
        if exclude_summary and candidate.name == "summary.json":
            continue
        paths.append(candidate)
    return paths


def _format_opt_float(value: float | None, *, fmt: str = ".4f") -> str:
    if value is None:
        return "NA"
    return format(value, fmt)


def _format_csv_float(value: float | None) -> str | float:
    if value is None:
        return ""
    return float(value)


def _render_leaderboard_csv(rows: Sequence[ProtocolLeaderboardRow]) -> str:
    buf = io.StringIO()
    fieldnames = [
        "split",
        "protocol_label",
        "num_frames",
        "scoring_head",
        "on_pareto_frontier",
        "num_mutations",
        "num_complexes",
        "num_evaluated_complexes",
        "per_complex_mean_pearson_r",
        "per_complex_mean_spearman_rho",
        "global_pearson_r",
        "global_spearman_rho",
        "mae",
        "rmse",
        "stabilizing_auroc",
        "precision_at_top_10pct",
        "total_phase1_seconds",
        "total_phase2_seconds",
        "cold_seconds_per_mutation",
        "warm_100_seconds_per_mutation",
        "warm_1000_seconds_per_mutation",
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for row in rows:
        ov = row.overall
        tp = row.throughput
        writer.writerow(
            {
                "split": row.split,
                "protocol_label": row.protocol_label,
                "num_frames": row.num_frames,
                "scoring_head": row.scoring_head,
                "on_pareto_frontier": row.on_pareto_frontier,
                "num_mutations": ov.num_mutations,
                "num_complexes": ov.num_complexes,
                "num_evaluated_complexes": ov.num_evaluated_complexes,
                "per_complex_mean_pearson_r": _format_csv_float(ov.per_complex_mean_pearson_r),
                "per_complex_mean_spearman_rho": _format_csv_float(ov.per_complex_mean_spearman_rho),
                "global_pearson_r": _format_csv_float(ov.global_pearson_r),
                "global_spearman_rho": _format_csv_float(ov.global_spearman_rho),
                "mae": _format_csv_float(ov.mae),
                "rmse": _format_csv_float(ov.rmse),
                "stabilizing_auroc": _format_csv_float(ov.stabilizing_auroc),
                "precision_at_top_10pct": _format_csv_float(ov.precision_at_top_10pct),
                "total_phase1_seconds": float(tp.total_phase1_seconds),
                "total_phase2_seconds": float(tp.total_phase2_seconds),
                "cold_seconds_per_mutation": float(tp.cold_seconds_per_mutation),
                "warm_100_seconds_per_mutation": float(tp.warm_100_seconds_per_mutation),
                "warm_1000_seconds_per_mutation": float(tp.warm_1000_seconds_per_mutation),
            }
        )
    return buf.getvalue()


def _render_leaderboard_markdown(rows: Sequence[ProtocolLeaderboardRow]) -> str:
    lines = [
        "# Boundry Benchmark Leaderboard",
        "",
        "| Split | Protocol | Frames | Head | Pareto | r (complex) | rho (complex) | Global r | MAE | RMSE | AUROC | P@10% | Cold s/mut | Warm-100 s/mut | Warm-1000 s/mut |",
        "| :--- | :--- | ---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        ov = row.overall
        tp = row.throughput
        pareto_mark = "Yes" if row.on_pareto_frontier else "No"
        lines.append(
            f"| {row.split} | {row.protocol_label} | {row.num_frames} | {row.scoring_head} | {pareto_mark} | "
            f"{_format_opt_float(ov.per_complex_mean_pearson_r)} | "
            f"{_format_opt_float(ov.per_complex_mean_spearman_rho)} | "
            f"{_format_opt_float(ov.global_pearson_r)} | "
            f"{_format_opt_float(ov.mae)} | "
            f"{_format_opt_float(ov.rmse)} | "
            f"{_format_opt_float(ov.stabilizing_auroc)} | "
            f"{_format_opt_float(ov.precision_at_top_10pct)} | "
            f"{tp.cold_seconds_per_mutation:.4f} | "
            f"{tp.warm_100_seconds_per_mutation:.4f} | "
            f"{tp.warm_1000_seconds_per_mutation:.4f} |"
        )

    lines.extend(["", "## Diagnostic Stratifications", ""])
    lines.append(
        "| Split | Protocol | Frames | Head | Stratum | N | r (complex) | Global r | MAE | RMSE | AUROC |"
    )
    lines.append(
        "| :--- | :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    for row in rows:
        for stratum in _STRATIFICATION_ORDER:
            metrics = row.stratified.get(stratum)
            if metrics is None:
                continue
            lines.append(
                f"| {row.split} | {row.protocol_label} | {row.num_frames} | {row.scoring_head} | {stratum} | "
                f"{metrics.num_mutations} | "
                f"{_format_opt_float(metrics.per_complex_mean_pearson_r)} | "
                f"{_format_opt_float(metrics.global_pearson_r)} | "
                f"{_format_opt_float(metrics.mae)} | "
                f"{_format_opt_float(metrics.rmse)} | "
                f"{_format_opt_float(metrics.stabilizing_auroc)} |"
            )

    return "\n".join(lines) + "\n"


def _render_predictions_csv(prediction_rows: Sequence[Mapping[str, Any]]) -> str:
    buf = io.StringIO()
    fieldnames = [
        "split",
        "protocol_label",
        "protocol_id",
        "num_frames",
        "complex_key",
        "entry_id",
        "pdb_id",
        "cluster_id",
        "ddg_exp",
        "is_censored",
        "is_single_point",
        "is_multi_point",
        "is_small_to_large",
        "is_affinity_improving",
        "ddg_raw",
        "ddg_stability_raw",
        "ddg_std",
        "ddg_sem",
        "ddg_median",
        "ddg_gam_interface",
        "ddg_gam_interface_stability",
        "gam_outer_fold",
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for row in prediction_rows:
        writer.writerow(row)
    return buf.getvalue()


def _export_candidate_rank(
    row: ProtocolLeaderboardRow, *, per_site_shell: bool
) -> tuple[float, float, int, int, str]:
    r = row.overall.per_complex_mean_pearson_r
    r_score = float(r) if r is not None and math.isfinite(r) else -math.inf
    rmse = row.overall.rmse
    rmse_score = -float(rmse) if rmse is not None and math.isfinite(rmse) else -math.inf
    return (r_score, rmse_score, row.num_frames, 0 if per_site_shell else 1, row.protocol_label)


def _evaluate_gam_heads_for_group(
    *,
    entries: Sequence[BenchmarkEntry],
    records: Sequence[Mapping[str, Any]],
    base_gam_cfg: GamFitConfig,
    protocol_id: str,
    protocol_label: str,
    num_frames: int,
    split: str,
    throughput: ThroughputMetrics,
    parent_dir_path: Path | None,
    min_complex_mutations: int,
) -> tuple[
    list[ProtocolLeaderboardRow],
    list[float | None],
    list[float | None],
    list[int | None],
    GamModel | None,
    ProtocolLeaderboardRow | None,
]:
    gam_iface_preds: list[float | None] = [None] * len(entries)
    gam_stab_preds: list[float | None] = [None] * len(entries)
    outer_folds: list[int | None] = [None] * len(entries)

    fit_indices = [
        idx
        for idx, entry in enumerate(entries)
        if not entry.is_censored and math.isfinite(entry.ddg_exp)
    ]
    fit_clusters = {entries[idx].cluster_id for idx in fit_indices}
    if len(fit_clusters) < 2:
        return [], gam_iface_preds, gam_stab_preds, outer_folds, None, None

    obs_list = [
        GamObservation(
            entry_id=entries[idx].entry_id,
            cluster_id=entries[idx].cluster_id,
            ddg_exp=entries[idx].ddg_exp,
            interface_deltas=records[idx]["per_term_interface_deltas"],
            stability_deltas=records[idx]["per_term_stability_deltas"],
        )
        for idx in fit_indices
    ]
    loaded_parent = (
        load_gam_artifact(protocol_id, "skempi_all", gam_dir=parent_dir_path)
        if parent_dir_path is not None
        else None
    )

    gam_rows: list[ProtocolLeaderboardRow] = []
    final_iface_model: GamModel | None = None
    final_iface_row: ProtocolLeaderboardRow | None = None
    fit_pos_by_idx = {orig_idx: pos for pos, orig_idx in enumerate(fit_indices)}

    head_specs: tuple[tuple[ScoringHead, GamFeatureSet], ...] = (
        ("gam_interface", "interface_only"),
        ("gam_interface_stability", "interface_plus_stability"),
    )
    for head_name, feature_set in head_specs:
        cfg_head = replace(base_gam_cfg, feature_set=feature_set)
        effective_parent = (
            loaded_parent
            if loaded_parent is not None and loaded_parent.feature_set == feature_set
            else None
        )
        cv_res = nested_cv_gam(
            obs_list,
            cfg_head,
            protocol_id=protocol_id,
            split=split,
            parent_model=effective_parent,
        )

        pred_vector: list[float] = [0.0] * len(entries)
        for idx, rec in enumerate(records):
            pos = fit_pos_by_idx.get(idx)
            if pos is not None:
                val = float(cv_res.oof_predictions[pos])
                if head_name == "gam_interface":
                    gam_iface_preds[idx] = val
                    outer_folds[idx] = int(cv_res.outer_fold_ids[pos])
                else:
                    gam_stab_preds[idx] = val
            else:
                val = float(
                    cv_res.final_model.predict_one(
                        rec["per_term_interface_deltas"],
                        rec["per_term_stability_deltas"],
                    )
                )
                if head_name == "gam_interface":
                    gam_iface_preds[idx] = val
                else:
                    gam_stab_preds[idx] = val
            pred_vector[idx] = val

        head_strat = evaluate_stratified_predictions(
            entries,
            pred_vector,
            min_complex_mutations=min_complex_mutations,
        )
        head_row = ProtocolLeaderboardRow(
            protocol_label=protocol_label,
            num_frames=num_frames,
            scoring_head=head_name,
            split=split,
            overall=head_strat["overall"],
            stratified=head_strat,
            throughput=throughput,
            on_pareto_frontier=False,
        )
        gam_rows.append(head_row)
        if head_name == "gam_interface":
            final_iface_model = cv_res.final_model
            final_iface_row = head_row

    return (
        gam_rows,
        gam_iface_preds,
        gam_stab_preds,
        outer_folds,
        final_iface_model,
        final_iface_row,
    )


def summarize_benchmark_runs(
    runs_dir: Path | str,
    output_dir: Path | str,
    *,
    fit_gam_models: bool = True,
    export_gam_dir: Path | str | None = None,
    parent_gam_dir: Path | str | None = None,
    gam_config: GamFitConfig | None = None,
    min_complex_mutations: int = 3,
) -> BenchmarkSummaryReport:
    """Aggregate sharded checkpoints, run nested-CV GAM calibration, and write leaderboards."""
    runs_path = _validate_existing_dir(
        _validate_non_empty_path(runs_dir, name="runs_dir"),
        name="runs_dir",
        hint="Pass a directory created by run_benchmark_shard() containing checkpoints/.",
    )
    out_path = _ensure_writable_dir(
        _validate_non_empty_path(output_dir, name="output_dir"),
        name="output_dir",
    )
    _validate_bool(fit_gam_models, name="fit_gam_models")
    min_muts = _validate_int_bound(
        min_complex_mutations, name="min_complex_mutations", min_val=1
    )

    if gam_config is not None and not isinstance(gam_config, GamFitConfig):
        raise TypeError(f"gam_config must be a GamFitConfig or None, got {type(gam_config).__name__}.")
    base_gam_cfg = GamFitConfig() if gam_config is None else gam_config

    export_dir_path = (
        _ensure_writable_dir(
            _validate_non_empty_path(export_gam_dir, name="export_gam_dir"),
            name="export_gam_dir",
        )
        if export_gam_dir is not None
        else None
    )
    parent_dir_path = (
        _validate_existing_dir(
            _validate_non_empty_path(parent_gam_dir, name="parent_gam_dir"),
            name="parent_gam_dir",
            hint="Pass an existing directory containing exported parent GAM JSON artifacts.",
        )
        if parent_gam_dir is not None
        else None
    )

    ckpt_files = _discover_checkpoint_files(runs_path)
    if not ckpt_files:
        raise ValidationError(
            f"No benchmark checkpoint JSON files found under '{runs_path}'.",
            hint="Run run_benchmark_shard() before calling summarize_benchmark_runs().",
        )

    grouped_ckpts: dict[tuple[str, str, int], list[_LoadedCheckpoint]] = {}
    seen_complexes_per_group: dict[tuple[str, str, int], set[str]] = defaultdict(set)
    for ckpt_file in ckpt_files:
        ckpt = _load_checkpoint_payload(ckpt_file)
        gkey = (ckpt.split, ckpt.protocol_label, ckpt.num_frames)
        if ckpt.complex_key in seen_complexes_per_group[gkey]:
            raise ValidationError(
                f"Duplicate checkpoint for {ckpt.complex_key!r} in group {gkey}.",
                hint="Remove duplicate checkpoint JSON files before summarizing.",
            )
        seen_complexes_per_group[gkey].add(ckpt.complex_key)
        grouped_ckpts.setdefault(gkey, []).append(ckpt)

    raw_rows: list[ProtocolLeaderboardRow] = []
    prediction_rows: list[dict[str, Any]] = []
    export_candidates: dict[
        tuple[str, str], tuple[tuple[float, float, int, int, str], GamModel]
    ] = {}

    for split, protocol_label, num_frames in sorted(grouped_ckpts):
        ckpts = sorted(grouped_ckpts[(split, protocol_label, num_frames)], key=lambda c: c.complex_key)
        protocol_id = ckpts[0].protocol_id
        group_per_site = any(c.per_site_shell for c in ckpts)

        entries: list[BenchmarkEntry] = []
        records: list[dict[str, Any]] = []
        record_complex_keys: list[str] = []
        timings: list[ComplexTiming] = []

        for ckpt in ckpts:
            timings.append(
                ComplexTiming(
                    complex_key=ckpt.complex_key,
                    num_mutations=len(ckpt.records),
                    phase1_seconds=ckpt.phase1_seconds,
                    phase2_seconds=ckpt.phase2_seconds,
                    cache_hit=ckpt.cache_hit,
                )
            )
            sorted_recs = sorted(ckpt.records, key=lambda r: r["entry_id"])
            for rec in sorted_recs:
                entries.append(_entry_from_checkpoint_record(rec))
                records.append(rec)
                record_complex_keys.append(ckpt.complex_key)

        if not entries:
            continue

        throughput = summarize_throughput(timings)
        raw_preds = [float(rec["ddg_raw"]) for rec in records]
        raw_strat = evaluate_stratified_predictions(
            entries,
            raw_preds,
            min_complex_mutations=min_muts,
        )
        raw_rows.append(
            ProtocolLeaderboardRow(
                protocol_label=protocol_label,
                num_frames=num_frames,
                scoring_head="raw",
                split=split,
                overall=raw_strat["overall"],
                stratified=raw_strat,
                throughput=throughput,
                on_pareto_frontier=False,
            )
        )

        gam_iface_preds: list[float | None] = [None] * len(entries)
        gam_stab_preds: list[float | None] = [None] * len(entries)
        outer_folds: list[int | None] = [None] * len(entries)

        if fit_gam_models:
            (
                gam_rows,
                gam_iface_preds,
                gam_stab_preds,
                outer_folds,
                iface_model,
                iface_row,
            ) = _evaluate_gam_heads_for_group(
                entries=entries,
                records=records,
                base_gam_cfg=base_gam_cfg,
                protocol_id=protocol_id,
                protocol_label=protocol_label,
                num_frames=num_frames,
                split=split,
                throughput=throughput,
                parent_dir_path=parent_dir_path,
                min_complex_mutations=min_muts,
            )
            raw_rows.extend(gam_rows)
            if export_dir_path is not None and iface_model is not None and iface_row is not None:
                norm_pid = normalize_gam_protocol_id(protocol_id)
                norm_split = normalize_gam_split(split)
                export_key = (norm_pid, norm_split)
                rank = _export_candidate_rank(iface_row, per_site_shell=group_per_site)
                prev = export_candidates.get(export_key)
                if prev is None or rank > prev[0]:
                    export_candidates[export_key] = (rank, iface_model)

        for idx, (entry, rec, ckey) in enumerate(
            zip(entries, records, record_complex_keys, strict=True)
        ):
            prediction_rows.append(
                {
                    "split": split,
                    "protocol_label": protocol_label,
                    "protocol_id": protocol_id,
                    "num_frames": num_frames,
                    "complex_key": ckey,
                    "entry_id": entry.entry_id,
                    "pdb_id": entry.pdb_id,
                    "cluster_id": entry.cluster_id,
                    "ddg_exp": float(entry.ddg_exp),
                    "is_censored": bool(entry.is_censored),
                    "is_single_point": bool(entry.is_single_point),
                    "is_multi_point": bool(entry.is_multi_point),
                    "is_small_to_large": bool(entry.is_small_to_large),
                    "is_affinity_improving": bool(entry.is_affinity_improving),
                    "ddg_raw": float(rec["ddg_raw"]),
                    "ddg_stability_raw": float(rec["ddg_stability_raw"]),
                    "ddg_std": float(rec["ddg_std"]),
                    "ddg_sem": float(rec["ddg_sem"]),
                    "ddg_median": float(rec["ddg_median"]),
                    "ddg_gam_interface": _format_csv_float(gam_iface_preds[idx]),
                    "ddg_gam_interface_stability": _format_csv_float(gam_stab_preds[idx]),
                    "gam_outer_fold": "" if outer_folds[idx] is None else int(outer_folds[idx]),
                }
            )

    rows_by_split: dict[str, list[ProtocolLeaderboardRow]] = defaultdict(list)
    for row in raw_rows:
        rows_by_split[row.split].append(row)

    pareto_list: list[ProtocolLeaderboardRow] = []
    for split_name in sorted(rows_by_split):
        pareto_list.extend(compute_pareto_frontier(rows_by_split[split_name]))

    pareto_keys = {
        (row.protocol_label, row.num_frames, row.scoring_head, row.split)
        for row in pareto_list
    }
    flagged_rows = tuple(
        replace(
            row,
            on_pareto_frontier=(
                (row.protocol_label, row.num_frames, row.scoring_head, row.split)
                in pareto_keys
            ),
        )
        for row in raw_rows
    )
    pareto_rows = tuple(pareto_list)

    exported_paths: list[Path] = []
    if export_dir_path is not None:
        for (norm_pid, norm_split), (_rank, model) in sorted(export_candidates.items()):
            dest = export_dir_path / norm_pid / f"{norm_split}.json"
            exported_paths.append(save_gam_artifact(model, dest))

    out_path.mkdir(parents=True, exist_ok=True)
    leaderboard_md_path = _atomic_write_text(
        out_path / "leaderboard.md", _render_leaderboard_markdown(flagged_rows)
    )
    leaderboard_csv_path = _atomic_write_text(
        out_path / "leaderboard.csv", _render_leaderboard_csv(flagged_rows), newline=""
    )
    predictions_csv_path = _atomic_write_text(
        out_path / "predictions.csv", _render_predictions_csv(prediction_rows), newline=""
    )
    summary_payload = {
        "schema_version": BENCHMARK_SUMMARY_SCHEMA_VERSION,
        "runs_dir": str(runs_path),
        "output_dir": str(out_path),
        "min_complex_mutations": min_muts,
        "fit_gam_models": fit_gam_models,
        "leaderboard": [_leaderboard_row_to_dict(row) for row in flagged_rows],
        "pareto_frontier": [_leaderboard_row_to_dict(row) for row in pareto_rows],
        "exported_gam_paths": [str(p) for p in exported_paths],
    }
    summary_json_path = _atomic_write_json(out_path / "summary.json", summary_payload)

    return BenchmarkSummaryReport(
        rows=flagged_rows,
        pareto_rows=pareto_rows,
        leaderboard_md_path=leaderboard_md_path,
        leaderboard_csv_path=leaderboard_csv_path,
        predictions_csv_path=predictions_csv_path,
        summary_json_path=summary_json_path,
        exported_gam_paths=tuple(exported_paths),
    )


__all__ = [
    "BenchmarkRunConfig",
    "BenchmarkShardPreflight",
    "BenchmarkShardSummary",
    "BenchmarkSummaryReport",
    "check_benchmark_shard",
    "run_benchmark_shard",
    "summarize_benchmark_runs",
]
