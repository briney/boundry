"""Leaderboard metrics, diagnostic stratifications, throughput summaries, and Pareto frontier."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from numbers import Integral, Real
from typing import Any, Literal

import numpy as np

from boundry.benchmarks.skempi import BenchmarkEntry
from boundry.core.errors import ValidationError

ScoringHead = Literal["raw"]

_STRATIFICATION_KEYS: tuple[str, ...] = (
    "overall",
    "single_point",
    "multi_point",
    "small_to_large",
    "affinity_improving",
)


@dataclass(frozen=True)
class ComplexTiming:
    """Per-complex Phase-1 and Phase-2 wall-clock timing record."""

    complex_key: str
    num_mutations: int
    phase1_seconds: float
    phase2_seconds: float
    cache_hit: bool = False


@dataclass(frozen=True)
class SplitMetrics:
    """Accuracy and stabilizing-enrichment summary metrics for a benchmark split or stratum."""

    num_mutations: int
    num_complexes: int
    num_evaluated_complexes: int
    per_complex_mean_pearson_r: float | None
    per_complex_mean_spearman_rho: float | None
    global_pearson_r: float | None
    global_spearman_rho: float | None
    mae: float | None
    rmse: float | None
    stabilizing_auroc: float | None
    precision_at_top_10pct: float | None


@dataclass(frozen=True)
class ThroughputMetrics:
    """Cold and warm-amortized GPU throughput summary across complexes."""

    num_complexes: int
    num_mutations: int
    total_phase1_seconds: float
    total_phase2_seconds: float
    cold_seconds_per_mutation: float
    warm_100_seconds_per_mutation: float
    warm_1000_seconds_per_mutation: float


@dataclass(frozen=True)
class ProtocolLeaderboardRow:
    """Aggregated protocol/head evaluation row for leaderboard ranking and Pareto selection."""

    protocol_label: str
    num_frames: int
    scoring_head: ScoringHead
    split: str
    overall: SplitMetrics
    stratified: dict[str, SplitMetrics]
    throughput: ThroughputMetrics
    on_pareto_frontier: bool = False


def _clean_zero(value: float) -> float:
    return 0.0 if value == 0.0 else float(value)


def _validate_finite_float(value: Any, *, name: str) -> float:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not math.isfinite(float(value))
    ):
        raise ValidationError(
            f"{name} must be a finite real number, got {value!r}.",
            hint=f"Ensure {name} does not contain NaN, Inf, booleans, or non-numeric values.",
        )
    return float(value)


def _validate_non_negative_float(value: Any, *, name: str) -> float:
    fval = _validate_finite_float(value, name=name)
    if fval < 0.0:
        raise ValidationError(
            f"{name} must be non-negative, got {fval!r}.",
            hint=f"Specify {name} >= 0.0.",
        )
    return fval


def _validate_positive_int(value: Any, *, name: str, min_val: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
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


def _reject_bool_elements(seq: Any, *, name: str) -> None:
    if isinstance(seq, np.ndarray):
        if np.issubdtype(seq.dtype, np.bool_) or (
            seq.dtype == object and any(isinstance(v, (bool, np.bool_)) for v in seq.flat)
        ):
            raise ValidationError(
                f"{name} must contain numeric values, not booleans.",
                hint=f"Pass numeric values (not bool/np.bool_) for {name}.",
            )
        return
    if isinstance(seq, Iterable):
        for item in seq:
            if isinstance(item, (bool, np.bool_)):
                raise ValidationError(
                    f"{name} must contain numeric values, not booleans.",
                    hint=f"Pass numeric values (not bool/np.bool_) for {name}.",
                )


def _coerce_finite_pair_arrays(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    *,
    x_name: str = "x",
    y_name: str = "y",
) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(x, (str, bytes)) or isinstance(y, (str, bytes)):
        raise ValidationError(
            f"{x_name} and {y_name} must be numeric sequences, not strings or bytes.",
            hint=f"Pass sequences of numeric values for {x_name} and {y_name}.",
        )
    _reject_bool_elements(x, name=x_name)
    _reject_bool_elements(y, name=y_name)
    try:
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValidationError(
            f"Failed to convert {x_name}/{y_name} to float64 arrays: {exc}",
            hint=f"Ensure {x_name} and {y_name} contain numeric values (or None/NaN).",
        ) from exc

    if x_arr.ndim != 1 or y_arr.ndim != 1:
        raise ValidationError(
            f"{x_name} and {y_name} must be 1D sequences, got shapes {x_arr.shape} and {y_arr.shape}.",
            hint=f"Provide 1D sequences of equal length for {x_name} and {y_name}.",
        )
    if x_arr.shape[0] != y_arr.shape[0]:
        raise ValidationError(
            f"Length mismatch between {x_name} ({x_arr.shape[0]}) and {y_name} ({y_arr.shape[0]}).",
            hint=f"Ensure {x_name} and {y_name} have identical lengths.",
        )

    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    return x_arr[mask], y_arr[mask]


def _average_ranks(arr: np.ndarray) -> np.ndarray:
    """Compute 1-based tie-averaged midranks in pure float64 numpy."""
    n = arr.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if n == 1:
        return np.array([1.0], dtype=np.float64)

    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]

    diff_mask = np.empty(n, dtype=bool)
    diff_mask[0] = True
    diff_mask[1:] = sorted_vals[1:] != sorted_vals[:-1]
    starts = np.flatnonzero(diff_mask)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = n

    avg_ranks = 0.5 * (starts.astype(np.float64) + 1.0 + ends.astype(np.float64))
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.repeat(avg_ranks, ends - starts)
    return ranks


def _centered_unit_vector(arr: np.ndarray) -> np.ndarray | None:
    if arr.size < 2 or bool(np.all(arr == arr[0])):
        return None
    with np.errstate(over="ignore", invalid="ignore"):
        shifted = arr - arr[0]
        mean_shifted = float(np.mean(shifted))
    if not bool(np.all(np.isfinite(shifted))) or not math.isfinite(mean_shifted):
        scale = float(np.max(np.abs(arr)))
        if not math.isfinite(scale) or scale <= 0.0:
            return None
        norm_arr = arr / scale
        shifted = norm_arr - float(norm_arr[0])
        mean_shifted = float(np.mean(shifted))
    centered = shifted - mean_shifted
    max_abs = float(np.max(np.abs(centered)))
    if not math.isfinite(max_abs) or max_abs <= 0.0:
        return None
    scaled = centered / max_abs
    norm = float(np.linalg.norm(scaled))
    if not math.isfinite(norm) or norm <= 0.0:
        return None
    return scaled / norm


def _pearson_from_arrays(x_valid: np.ndarray, y_valid: np.ndarray) -> float | None:
    ux = _centered_unit_vector(x_valid)
    uy = _centered_unit_vector(y_valid)
    if ux is None or uy is None:
        return None
    r = float(np.dot(ux, uy))
    if not math.isfinite(r):
        return None
    return _clean_zero(max(-1.0, min(1.0, r)))


def _spearman_from_arrays(x_valid: np.ndarray, y_valid: np.ndarray) -> float | None:
    if x_valid.size < 2:
        return None
    return _pearson_from_arrays(_average_ranks(x_valid), _average_ranks(y_valid))


def _binary_auroc(labels: np.ndarray, pred_valid: np.ndarray) -> float | None:
    n_pos = int(np.count_nonzero(labels))
    n_neg = int(labels.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None

    # Lower predicted ddG indicates stronger predicted stabilization -> higher score.
    scores = -pred_valid
    ranks = _average_ranks(scores)
    rank_sum_pos = float(np.sum(ranks[labels]))
    u_pos = rank_sum_pos - (n_pos * (n_pos + 1)) / 2.0
    auroc = u_pos / (n_pos * n_neg)
    if not math.isfinite(auroc):
        return None
    return _clean_zero(max(0.0, min(1.0, auroc)))


def _binary_precision_at_top_k(
    labels: np.ndarray,
    pred_valid: np.ndarray,
    *,
    top_fraction: float,
) -> float | None:
    n = labels.size
    if n == 0:
        return None
    k = max(1, min(n, math.ceil(top_fraction * n)))
    order = np.argsort(pred_valid, kind="mergesort")
    cutoff = pred_valid[order[k - 1]]

    strict_mask = pred_valid < cutoff
    tied_mask = pred_valid == cutoff
    n_strict = int(np.count_nonzero(strict_mask))
    tp_strict = int(np.count_nonzero(labels & strict_mask))
    n_tied = int(np.count_nonzero(tied_mask))
    tp_tied = int(np.count_nonzero(labels & tied_mask))
    remaining = k - n_strict
    tied_credit = remaining * (tp_tied / n_tied) if n_tied > 0 and remaining > 0 else 0.0
    precision = (tp_strict + tied_credit) / k
    return _clean_zero(max(0.0, min(1.0, precision)))


def pearson_r(
    x: Sequence[float] | np.ndarray, y: Sequence[float] | np.ndarray
) -> float | None:
    """Compute Pearson correlation coefficient, returning None when undefined."""
    x_valid, y_valid = _coerce_finite_pair_arrays(x, y)
    return _pearson_from_arrays(x_valid, y_valid)


def spearman_rho(
    x: Sequence[float] | np.ndarray, y: Sequence[float] | np.ndarray
) -> float | None:
    """Compute exact tie-aware Spearman rank correlation, returning None when undefined."""
    x_valid, y_valid = _coerce_finite_pair_arrays(x, y)
    return _spearman_from_arrays(x_valid, y_valid)


def stabilizing_auroc(
    ddg_exp: Sequence[float] | np.ndarray,
    ddg_pred: Sequence[float] | np.ndarray,
    *,
    threshold_kcal: float = -1.0,
) -> float | None:
    """Compute Mann-Whitney U AUROC for identifying stabilizing mutations (ddg_exp <= threshold)."""
    thresh = _validate_finite_float(threshold_kcal, name="threshold_kcal")
    exp_valid, pred_valid = _coerce_finite_pair_arrays(
        ddg_exp, ddg_pred, x_name="ddg_exp", y_name="ddg_pred"
    )
    labels = exp_valid <= thresh
    return _binary_auroc(labels, pred_valid)


def precision_at_top_k_fraction(
    ddg_exp: Sequence[float] | np.ndarray,
    ddg_pred: Sequence[float] | np.ndarray,
    *,
    top_fraction: float = 0.10,
    threshold_kcal: float = -1.0,
) -> float | None:
    """Compute Precision@Top-k fraction (k = max(1, ceil(top_fraction * N))) for stabilizing calls."""
    frac = _validate_finite_float(top_fraction, name="top_fraction")
    if frac <= 0.0 or frac > 1.0:
        raise ValidationError(
            f"top_fraction must be in (0, 1], got {top_fraction!r}.",
            hint="Specify top_fraction such that 0 < top_fraction <= 1.0 (e.g., 0.10).",
        )
    thresh = _validate_finite_float(threshold_kcal, name="threshold_kcal")
    exp_valid, pred_valid = _coerce_finite_pair_arrays(
        ddg_exp, ddg_pred, x_name="ddg_exp", y_name="ddg_pred"
    )
    labels = exp_valid <= thresh
    return _binary_precision_at_top_k(labels, pred_valid, top_fraction=frac)


def _complex_key(entry: BenchmarkEntry) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    return (entry.pdb_id.upper(), entry.paratope_chains, entry.antigen_chains)


def _coerce_single_prediction(raw_pred: Any, index: int) -> float:
    if raw_pred is None:
        return math.nan
    if isinstance(raw_pred, (bool, np.bool_)) or not isinstance(raw_pred, Real):
        raise ValidationError(
            f"predicted_ddg[{index}] must be a numeric value or None, got {type(raw_pred).__name__}.",
            hint="Provide floating-point predicted ddG values matching entries in length.",
        )
    return float(raw_pred)


def _resolve_stabilizing_label(entry: BenchmarkEntry, threshold_kcal: float) -> bool | None:
    if not entry.is_censored:
        return entry.ddg_exp <= threshold_kcal
    if entry.censor_direction == "gt" and entry.ddg_exp >= threshold_kcal:
        return False
    if entry.censor_direction == "lt" and entry.ddg_exp <= threshold_kcal:
        return True
    return None


def evaluate_predictions(
    entries: Sequence[BenchmarkEntry],
    predicted_ddg: Sequence[float | None] | np.ndarray,
    *,
    min_complex_mutations: int = 3,
    stabilizing_threshold_kcal: float = -1.0,
) -> SplitMetrics:
    """Compute per-complex, global continuous, error, and stabilizing enrichment metrics."""
    min_muts = _validate_positive_int(
        min_complex_mutations, name="min_complex_mutations", min_val=1
    )
    thresh = _validate_finite_float(
        stabilizing_threshold_kcal, name="stabilizing_threshold_kcal"
    )
    if isinstance(entries, (str, bytes)) or isinstance(predicted_ddg, (str, bytes)):
        raise ValidationError(
            "entries and predicted_ddg must be sequences, not strings or bytes.",
            hint="Pass a sequence of BenchmarkEntry objects and a matching sequence of predictions.",
        )
    if len(entries) != len(predicted_ddg):
        raise ValidationError(
            f"Length mismatch between entries ({len(entries)}) and predicted_ddg ({len(predicted_ddg)}).",
            hint="Ensure predicted_ddg contains one prediction per BenchmarkEntry.",
        )

    complex_keys: set[tuple[str, tuple[str, ...], tuple[str, ...]]] = set()
    complex_groups: dict[
        tuple[str, tuple[str, ...], tuple[str, ...]], tuple[list[float], list[float]]
    ] = {}
    cont_exp: list[float] = []
    cont_pred: list[float] = []
    cls_labels: list[bool] = []
    cls_preds: list[float] = []

    for idx, (entry, raw_pred) in enumerate(zip(entries, predicted_ddg, strict=True)):
        ckey = _complex_key(entry)
        complex_keys.add(ckey)

        exp_val = float(entry.ddg_exp)
        pred_val = _coerce_single_prediction(raw_pred, idx)
        if not (math.isfinite(exp_val) and math.isfinite(pred_val)):
            continue

        if not entry.is_censored:
            cont_exp.append(exp_val)
            cont_pred.append(pred_val)
            grp_exp, grp_pred = complex_groups.setdefault(ckey, ([], []))
            grp_exp.append(exp_val)
            grp_pred.append(pred_val)

        label = _resolve_stabilizing_label(entry, thresh)
        if label is not None:
            cls_labels.append(label)
            cls_preds.append(pred_val)

    exp_arr = np.asarray(cont_exp, dtype=np.float64)
    pred_arr = np.asarray(cont_pred, dtype=np.float64)

    if exp_arr.size > 0:
        diffs = pred_arr - exp_arr
        mae: float | None = _clean_zero(float(np.mean(np.abs(diffs))))
        rmse: float | None = _clean_zero(float(np.sqrt(np.mean(diffs * diffs))))
    else:
        mae = None
        rmse = None

    global_r = _pearson_from_arrays(exp_arr, pred_arr)
    global_rho = _spearman_from_arrays(exp_arr, pred_arr)

    per_complex_r: list[float] = []
    per_complex_rho: list[float] = []
    for grp_exp, grp_pred in complex_groups.values():
        if len(grp_exp) < min_muts:
            continue
        c_exp = np.asarray(grp_exp, dtype=np.float64)
        c_pred = np.asarray(grp_pred, dtype=np.float64)
        c_r = _pearson_from_arrays(c_exp, c_pred)
        c_rho = _spearman_from_arrays(c_exp, c_pred)
        if c_r is not None:
            per_complex_r.append(c_r)
        if c_rho is not None:
            per_complex_rho.append(c_rho)

    per_complex_mean_r = _clean_zero(float(np.mean(per_complex_r))) if per_complex_r else None
    per_complex_mean_rho = (
        _clean_zero(float(np.mean(per_complex_rho))) if per_complex_rho else None
    )

    label_arr = np.asarray(cls_labels, dtype=bool)
    cls_pred_arr = np.asarray(cls_preds, dtype=np.float64)

    return SplitMetrics(
        num_mutations=len(entries),
        num_complexes=len(complex_keys),
        num_evaluated_complexes=len(per_complex_r),
        per_complex_mean_pearson_r=per_complex_mean_r,
        per_complex_mean_spearman_rho=per_complex_mean_rho,
        global_pearson_r=global_r,
        global_spearman_rho=global_rho,
        mae=mae,
        rmse=rmse,
        stabilizing_auroc=_binary_auroc(label_arr, cls_pred_arr),
        precision_at_top_10pct=_binary_precision_at_top_k(
            label_arr, cls_pred_arr, top_fraction=0.10
        ),
    )


def evaluate_stratified_predictions(
    entries: Sequence[BenchmarkEntry],
    predicted_ddg: Sequence[float],
    *,
    min_complex_mutations: int = 3,
    stabilizing_threshold_kcal: float = -1.0,
) -> dict[str, SplitMetrics]:
    """Evaluate predictions overall and across all diagnostic stratifications."""
    overall = evaluate_predictions(
        entries,
        predicted_ddg,
        min_complex_mutations=min_complex_mutations,
        stabilizing_threshold_kcal=stabilizing_threshold_kcal,
    )

    stratum_predicates = {
        "single_point": lambda e: e.is_single_point,
        "multi_point": lambda e: e.is_multi_point,
        "small_to_large": lambda e: e.is_small_to_large,
        "affinity_improving": lambda e: e.is_affinity_improving,
    }
    results: dict[str, SplitMetrics] = {"overall": overall}
    for key in _STRATIFICATION_KEYS[1:]:
        predicate = stratum_predicates[key]
        sub_entries: list[BenchmarkEntry] = []
        sub_preds: list[float] = []
        for entry, pred in zip(entries, predicted_ddg, strict=True):
            if predicate(entry):
                sub_entries.append(entry)
                sub_preds.append(pred)
        results[key] = evaluate_predictions(
            sub_entries,
            sub_preds,
            min_complex_mutations=min_complex_mutations,
            stabilizing_threshold_kcal=stabilizing_threshold_kcal,
        )
    return results


def summarize_throughput(timings: Sequence[ComplexTiming]) -> ThroughputMetrics:
    """Summarize cold and warm-amortized (100- and 1000-mutation) GPU throughput."""
    if not timings:
        return ThroughputMetrics(
            num_complexes=0,
            num_mutations=0,
            total_phase1_seconds=0.0,
            total_phase2_seconds=0.0,
            cold_seconds_per_mutation=0.0,
            warm_100_seconds_per_mutation=0.0,
            warm_1000_seconds_per_mutation=0.0,
        )

    total_p1 = 0.0
    total_p2 = 0.0
    total_muts = 0
    for idx, timing in enumerate(timings):
        n_muts = _validate_positive_int(
            timing.num_mutations, name=f"timings[{idx}].num_mutations", min_val=0
        )
        p1 = _validate_non_negative_float(
            timing.phase1_seconds, name=f"timings[{idx}].phase1_seconds"
        )
        p2 = _validate_non_negative_float(
            timing.phase2_seconds, name=f"timings[{idx}].phase2_seconds"
        )
        total_muts += n_muts
        total_p1 += p1
        total_p2 += p2

    if total_muts <= 0:
        raise ValidationError(
            "Cannot summarize throughput when total_mutations <= 0.",
            hint="Ensure ComplexTiming records cover at least one scored mutation.",
        )

    num_complexes = len(timings)
    mean_p1 = total_p1 / num_complexes
    p2_per_mut = total_p2 / total_muts
    cold = (total_p1 + total_p2) / total_muts
    warm_100 = mean_p1 / 100.0 + p2_per_mut
    warm_1000 = mean_p1 / 1000.0 + p2_per_mut

    return ThroughputMetrics(
        num_complexes=num_complexes,
        num_mutations=total_muts,
        total_phase1_seconds=_clean_zero(total_p1),
        total_phase2_seconds=_clean_zero(total_p2),
        cold_seconds_per_mutation=_clean_zero(cold),
        warm_100_seconds_per_mutation=_clean_zero(warm_100),
        warm_1000_seconds_per_mutation=_clean_zero(warm_1000),
    )


def compute_pareto_frontier(
    rows: Sequence[ProtocolLeaderboardRow],
) -> list[ProtocolLeaderboardRow]:
    """Select strictly non-dominated rows minimizing warm-100 s/mut and maximizing per-complex r."""
    candidates: list[tuple[float, float, ProtocolLeaderboardRow]] = []
    for row in rows:
        r = row.overall.per_complex_mean_pearson_r
        warm_100 = row.throughput.warm_100_seconds_per_mutation
        if r is None or not math.isfinite(r) or not math.isfinite(warm_100):
            continue
        candidates.append((float(warm_100), float(r), row))

    if not candidates:
        return []

    candidates.sort(
        key=lambda item: (
            item[0],
            -item[1],
            item[2].protocol_label,
            item[2].num_frames,
            item[2].scoring_head,
            item[2].split,
        )
    )

    frontier: list[ProtocolLeaderboardRow] = []
    best_r = -math.inf
    best_time_at_best_r = math.inf
    for warm_100, r, row in candidates:
        if r > best_r:
            frontier.append(replace(row, on_pareto_frontier=True))
            best_r = r
            best_time_at_best_r = warm_100
        elif r == best_r and warm_100 == best_time_at_best_r:
            frontier.append(replace(row, on_pareto_frontier=True))

    return frontier
