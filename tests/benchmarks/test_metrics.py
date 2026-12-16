from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from boundry.benchmarks.metrics import (
    ComplexTiming,
    ProtocolLeaderboardRow,
    SplitMetrics,
    ThroughputMetrics,
    compute_pareto_frontier,
    evaluate_predictions,
    evaluate_stratified_predictions,
    pearson_r,
    precision_at_top_k_fraction,
    spearman_rho,
    stabilizing_auroc,
    summarize_throughput,
)
from boundry.benchmarks.skempi import BenchmarkEntry
from boundry.core.errors import ValidationError
from boundry.core.types import Mutation, MutationSet, ResidueId


def _make_entry(
    *,
    pdb_id: str,
    resseq: int,
    ddg_exp: float,
    paratope_chains: tuple[str, ...] = ("H", "L"),
    antigen_chains: tuple[str, ...] = ("A",),
    is_censored: bool = False,
    censor_direction: str | None = None,
    is_multi_point: bool = False,
    is_small_to_large: bool = False,
) -> BenchmarkEntry:
    mut1 = Mutation(ResidueId("H", resseq, ""), "ALA", "TRP" if is_small_to_large else "GLY")
    if is_multi_point:
        mut2 = Mutation(ResidueId("L", resseq + 100, ""), "SER", "ALA")
        mut_set = MutationSet(mutations=(mut1, mut2))
    else:
        mut_set = MutationSet(mutations=(mut1,))
    delta_vol = 139.2 if is_small_to_large else -28.5
    return BenchmarkEntry(
        entry_id=f"skempi_v2:{pdb_id}:HL_A:H:{resseq}",
        pdb_id=pdb_id,
        structure_path=Path(f"/tmp/{pdb_id}.pdb"),
        paratope_chains=paratope_chains,
        antigen_chains=antigen_chains,
        mutation_set=mut_set,
        ddg_exp=ddg_exp,
        temperature_kelvin=298.15,
        replicate_count=1,
        replicate_std=0.0,
        is_censored=is_censored,
        censor_direction=censor_direction,  # type: ignore[arg-type]
        cluster_id=f"cluster_{pdb_id}",
        source_dataset="skempi_v2",
        is_antibody=True,
        is_homology_model=False,
        delta_sidechain_volume_a3=delta_vol,
        is_single_point=not is_multi_point,
        is_multi_point=is_multi_point,
        is_small_to_large=is_small_to_large,
        is_affinity_improving=(math.isfinite(ddg_exp) and ddg_exp <= -1.0),
    )


def test_pearson_spearman_midranks_and_constant_vector_safety():
    # Exact linear and inverted Pearson r
    assert pearson_r([1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0]) == pytest.approx(1.0)
    assert pearson_r([1.0, 2.0, 3.0, 4.0], [8.0, 6.0, 4.0, 2.0]) == pytest.approx(-1.0)
    assert pearson_r([1e12 + 1.0, 1e12 + 2.0, 1e12 + 3.0], [10.0, 20.0, 30.0]) == pytest.approx(1.0)

    # Analytical Spearman rho with tied ranks:
    # x = [1, 2, 2, 4] -> midranks [1.0, 2.5, 2.5, 4.0] (sum dx^2 = 4.5)
    # y = [10, 30, 20, 40] -> midranks [1.0, 3.0, 2.0, 4.0] (sum dy^2 = 5.0)
    # sum(dx * dy) = 4.5 -> rho = 4.5 / sqrt(4.5 * 5.0) = sqrt(0.9)
    expected_tied_rho = math.sqrt(0.9)
    assert spearman_rho([1.0, 2.0, 2.0, 4.0], [10.0, 30.0, 20.0, 40.0]) == pytest.approx(
        expected_tied_rho, rel=1e-12
    )

    # Monotone non-linear gives Spearman == 1.0 even when Pearson < 1.0
    x_nl = [1.0, 2.0, 3.0, 4.0, 5.0]
    y_nl = [math.exp(v) for v in x_nl]
    assert spearman_rho(x_nl, y_nl) == pytest.approx(1.0)
    r_nl = pearson_r(x_nl, y_nl)
    assert r_nl is not None and 0.7 < r_nl < 1.0

    # Length < 2 and zero-variance constant vectors (including 0.3 mean rounding trap) -> None
    assert pearson_r([], []) is None
    assert pearson_r([1.0], [2.0]) is None
    assert spearman_rho([], []) is None
    assert spearman_rho([1.0], [2.0]) is None
    assert pearson_r([0.3, 0.3, 0.3], [1.0, 2.0, 3.0]) is None
    assert spearman_rho([0.3, 0.3, 0.3], [1.0, 2.0, 3.0]) is None
    assert pearson_r([1.0, 2.0, 3.0], [5.0, 5.0, 5.0]) is None
    assert spearman_rho([1.0, 2.0, 3.0], [5.0, 5.0, 5.0]) is None

    # Non-finite pairs are filtered cleanly; remaining pairs determine result
    assert pearson_r([1.0, float("nan"), 2.0, 3.0], [2.0, 9.0, 4.0, 6.0]) == pytest.approx(1.0)
    assert spearman_rho([1.0, float("inf"), 2.0, 3.0], [2.0, 9.0, 4.0, 6.0]) == pytest.approx(1.0)
    assert pearson_r([1.0, float("nan"), float("inf")], [2.0, 3.0, 4.0]) is None

    with pytest.raises(ValidationError):
        pearson_r([1.0, 2.0], [1.0])
    with pytest.raises(ValidationError):
        spearman_rho([1.0, 2.0], [1.0])


def test_stabilizing_auroc_tied_scores_and_precision_at_top_10pct():
    # Lower predicted ddG ranks stabilizing mutations (ddg_exp <= -1.0) first -> AUROC == 1.0
    ddg_exp = [-2.5, -1.0, 0.2, 1.5]
    ddg_pred_perfect = [-3.0, -1.2, 0.1, 2.0]
    ddg_pred_inverted = [3.0, 1.2, -0.1, -2.0]

    assert stabilizing_auroc(ddg_exp, ddg_pred_perfect) == pytest.approx(1.0)
    assert stabilizing_auroc(ddg_exp, ddg_pred_inverted) == pytest.approx(0.0)

    # Tied-score exact 0.5 Mann-Whitney credit:
    # Pos scores (-pred): [2.0, 1.0]; Neg scores (-pred): [1.0, 0.0] -> (1 + 1 + 0.5 + 1) / 4 = 0.875
    assert stabilizing_auroc([-2.0, -1.5, 0.5, 1.0], [-2.0, -1.0, -1.0, 0.0]) == pytest.approx(
        0.875
    )
    # Exact tie across all predictions -> 0.5
    assert stabilizing_auroc([-2.0, 1.0], [0.0, 0.0]) == pytest.approx(0.5)

    # Single-class labels or empty -> None
    assert stabilizing_auroc([-2.0, -1.5, -1.1], [-2.0, -1.0, 0.0]) is None
    assert stabilizing_auroc([0.0, 1.0, 2.0], [-2.0, -1.0, 0.0]) is None
    assert stabilizing_auroc([], []) is None
    assert stabilizing_auroc([-2.0, float("nan")], [-1.0, 1.0]) is None

    # Precision@Top-10%: k = max(1, ceil(0.10 * N))
    # N = 11 -> k = ceil(1.1) = 2. Top-2 lowest predictions should check label <= -1.0.
    exp_11 = [-2.0, 0.5, -1.2, 0.0, 0.3, 0.8, 1.1, 1.4, 1.9, 2.2, 2.5]
    pred_11 = [-3.0, -2.5, -1.0, 0.1, 0.2, 0.5, 1.0, 1.2, 1.5, 2.0, 2.4]
    # Top 2 by lowest pred are indices 0 (ddg_exp=-2.0 <= -1.0 -> TP) and 1 (ddg_exp=0.5 > -1.0 -> FP)
    assert precision_at_top_k_fraction(exp_11, pred_11, top_fraction=0.10) == pytest.approx(0.5)

    # N = 5 -> k = max(1, ceil(0.5)) = 1
    assert precision_at_top_k_fraction(
        [-2.0, 0.0, 1.0, 2.0, 3.0],
        [-1.5, -0.1, 0.5, 1.0, 2.0],
        top_fraction=0.10,
    ) == pytest.approx(1.0)
    assert precision_at_top_k_fraction([], []) is None
    assert precision_at_top_k_fraction([float("nan")], [0.0]) is None

    # Permutation-invariant tie credit at top-k boundary
    assert precision_at_top_k_fraction([-2.0, 1.0, 2.0, 3.0], [0.0, 0.0, 1.0, 2.0]) == pytest.approx(
        0.5
    )

    with pytest.raises(ValidationError):
        precision_at_top_k_fraction([1.0], [1.0], top_fraction=0.0)
    with pytest.raises(ValidationError):
        precision_at_top_k_fraction([1.0], [1.0], top_fraction=1.5)
    with pytest.raises(ValidationError):
        stabilizing_auroc([1.0], [1.0, 2.0])


def test_per_complex_mean_metrics_and_diagnostic_stratifications():
    # Complex 1 ("1AAA"): 4 uncensored mutations with r = 1.0, plus 1 censored outlier row
    # Complex 2 ("1BBB"): 4 uncensored mutations with r = 0.0 (symmetric parabola)
    # Complex 3 ("1CCC"): 2 uncensored mutations (< min_complex_mutations=3), ignored in per-complex mean
    entries = [
        # Complex 1: r = 1.0 (mix of single/multi, small-to-large, stabilizing)
        _make_entry(pdb_id="1AAA", resseq=1, ddg_exp=-2.0, is_multi_point=False, is_small_to_large=True),
        _make_entry(pdb_id="1AAA", resseq=2, ddg_exp=-1.0, is_multi_point=True, is_small_to_large=True),
        _make_entry(pdb_id="1AAA", resseq=3, ddg_exp=1.0, is_multi_point=False, is_small_to_large=False),
        _make_entry(pdb_id="1AAA", resseq=4, ddg_exp=2.0, is_multi_point=True, is_small_to_large=False),
        # Censored row with wild prediction — must be excluded from continuous r/rho/MAE/RMSE
        _make_entry(
            pdb_id="1AAA",
            resseq=5,
            ddg_exp=5.0,
            is_censored=True,
            censor_direction="gt",
            is_multi_point=False,
            is_small_to_large=True,
        ),
        # Complex 2: r = 0.0 (x = [-2, -1, 1, 2], y = [4, 1, 1, 4] -> cov = 0)
        _make_entry(pdb_id="1BBB", resseq=10, ddg_exp=-2.0, is_multi_point=True, is_small_to_large=True),
        _make_entry(pdb_id="1BBB", resseq=11, ddg_exp=-1.0, is_multi_point=False, is_small_to_large=False),
        _make_entry(pdb_id="1BBB", resseq=12, ddg_exp=1.0, is_multi_point=True, is_small_to_large=False),
        _make_entry(pdb_id="1BBB", resseq=13, ddg_exp=2.0, is_multi_point=False, is_small_to_large=True),
        # Complex 3: only 2 mutations -> below min_complex_mutations=3
        _make_entry(pdb_id="1CCC", resseq=20, ddg_exp=-1.5, is_multi_point=False, is_small_to_large=True),
        _make_entry(pdb_id="1CCC", resseq=21, ddg_exp=1.5, is_multi_point=False, is_small_to_large=False),
    ]
    preds = [
        -2.0,
        -1.0,
        1.0,
        2.0,
        1000.0,  # censored row with huge error (consistent gt direction >= -1.0)
        4.0,
        1.0,
        1.0,
        4.0,
        -1.5,
        1.5,
    ]

    overall = evaluate_predictions(entries, preds, min_complex_mutations=3)
    assert isinstance(overall, SplitMetrics)
    assert overall.num_mutations == 11
    assert overall.num_complexes == 3
    assert overall.num_evaluated_complexes == 2
    assert overall.per_complex_mean_pearson_r == pytest.approx(0.5)
    assert overall.per_complex_mean_spearman_rho == pytest.approx(0.5)

    # Continuous global metrics must exclude the censored row (index 4 with pred=1000.0)
    uncensored_exp = [-2.0, -1.0, 1.0, 2.0, -2.0, -1.0, 1.0, 2.0, -1.5, 1.5]
    uncensored_pred = [-2.0, -1.0, 1.0, 2.0, 4.0, 1.0, 1.0, 4.0, -1.5, 1.5]
    expected_mae = sum(abs(a - b) for a, b in zip(uncensored_exp, uncensored_pred, strict=True)) / 10.0
    expected_rmse = math.sqrt(
        sum((a - b) ** 2 for a, b in zip(uncensored_exp, uncensored_pred, strict=True)) / 10.0
    )
    assert overall.mae == pytest.approx(expected_mae)
    assert overall.rmse == pytest.approx(expected_rmse)
    assert overall.global_pearson_r == pytest.approx(pearson_r(uncensored_exp, uncensored_pred))
    assert overall.global_spearman_rho == pytest.approx(spearman_rho(uncensored_exp, uncensored_pred))
    assert overall.stabilizing_auroc is not None
    assert overall.precision_at_top_10pct is not None

    stratified = evaluate_stratified_predictions(entries, preds, min_complex_mutations=3)
    assert set(stratified.keys()) == {
        "overall",
        "single_point",
        "multi_point",
        "small_to_large",
        "affinity_improving",
    }
    assert stratified["overall"] == overall
    assert stratified["single_point"].num_mutations == 7
    assert stratified["multi_point"].num_mutations == 4
    assert stratified["small_to_large"].num_mutations == 6
    assert stratified["affinity_improving"].num_mutations == 5
    # Single-class subset has undefined AUROC (None), never NaN
    assert stratified["affinity_improving"].stabilizing_auroc is None

    # Regression: case-insensitive pdb_id grouping merges "1VFB" + "1vfb" into one complex
    shared_entries = [
        _make_entry(pdb_id="1VFB", resseq=1, ddg_exp=-2.0),
        _make_entry(pdb_id="1VFB", resseq=2, ddg_exp=-1.0),
        _make_entry(pdb_id="1vfb", resseq=3, ddg_exp=1.0),
        _make_entry(pdb_id="1vfb", resseq=4, ddg_exp=2.0),
    ]
    shared_preds = [-2.0, -1.0, 1.0, 2.0]
    shared_metrics = evaluate_predictions(shared_entries, shared_preds, min_complex_mutations=3)
    assert shared_metrics.num_mutations == 4
    assert shared_metrics.num_complexes == 1
    assert shared_metrics.num_evaluated_complexes == 1
    assert shared_metrics.per_complex_mean_pearson_r == pytest.approx(1.0)
    assert shared_entries[0].pdb_id == "1VFB"
    assert shared_entries[2].pdb_id == "1vfb"

    # Empty split safety
    empty_strat = evaluate_stratified_predictions([], [])
    assert empty_strat["overall"].num_mutations == 0
    assert empty_strat["overall"].mae is None
    assert empty_strat["overall"].per_complex_mean_pearson_r is None


def test_throughput_amortization_and_pareto_frontier_dominance():
    timings = [
        ComplexTiming(complex_key="1AAA_HL_A", num_mutations=10, phase1_seconds=20.0, phase2_seconds=5.0),
        ComplexTiming(complex_key="1BBB_HL_A", num_mutations=30, phase1_seconds=40.0, phase2_seconds=15.0, cache_hit=True),
    ]
    tp = summarize_throughput(timings)
    assert isinstance(tp, ThroughputMetrics)
    assert tp.num_complexes == 2
    assert tp.num_mutations == 40
    assert tp.total_phase1_seconds == pytest.approx(60.0)
    assert tp.total_phase2_seconds == pytest.approx(20.0)
    # cold = (60 + 20) / 40 = 2.0
    assert tp.cold_seconds_per_mutation == pytest.approx(2.0)
    # mean_p1 = 30.0, p2_per_mut = 20 / 40 = 0.5
    assert tp.warm_100_seconds_per_mutation == pytest.approx(30.0 / 100.0 + 0.5)
    assert tp.warm_1000_seconds_per_mutation == pytest.approx(30.0 / 1000.0 + 0.5)

    def _row(label: str, warm_100: float, r: float | None) -> ProtocolLeaderboardRow:
        metrics = SplitMetrics(
            num_mutations=10,
            num_complexes=2,
            num_evaluated_complexes=2 if r is not None else 0,
            per_complex_mean_pearson_r=r,
            per_complex_mean_spearman_rho=r,
            global_pearson_r=r,
            global_spearman_rho=r,
            mae=1.0 if r is not None else None,
            rmse=1.2 if r is not None else None,
            stabilizing_auroc=0.8 if r is not None else None,
            precision_at_top_10pct=0.5 if r is not None else None,
        )
        row_tp = ThroughputMetrics(
            num_complexes=2,
            num_mutations=10,
            total_phase1_seconds=10.0,
            total_phase2_seconds=5.0,
            cold_seconds_per_mutation=1.5,
            warm_100_seconds_per_mutation=warm_100,
            warm_1000_seconds_per_mutation=warm_100 * 0.8,
        )
        return ProtocolLeaderboardRow(
            protocol_label=label,
            num_frames=35,
            scoring_head="raw",
            split="ab_ag",
            overall=metrics,
            stratified={"overall": metrics},
            throughput=row_tp,
            on_pareto_frontier=False,
        )

    fast_frontier = _row("single_frame", warm_100=0.20, r=0.45)
    accurate_frontier = _row("D-gbn2", warm_100=1.20, r=0.72)
    dominated_row = _row("A-tip3p", warm_100=1.50, r=0.60)  # slower and lower r than D-gbn2
    none_corr_row = _row("broken", warm_100=0.05, r=None)  # undefined correlation excluded

    frontier = compute_pareto_frontier([dominated_row, accurate_frontier, none_corr_row, fast_frontier])
    assert [r.protocol_label for r in frontier] == ["single_frame", "D-gbn2"]
    assert all(r.on_pareto_frontier is True for r in frontier)
    # Original input rows remain immutable with on_pareto_frontier=False
    assert fast_frontier.on_pareto_frontier is False
    assert compute_pareto_frontier([]) == []


def test_metrics_validation_censored_boundaries_and_pareto_ties():
    # Numpy array inputs and non-finite prediction filtering
    entries = [
        _make_entry(pdb_id="1AAA", resseq=1, ddg_exp=-2.0),
        _make_entry(pdb_id="1AAA", resseq=2, ddg_exp=0.0),
        _make_entry(pdb_id="1AAA", resseq=3, ddg_exp=2.0),
        # Unambiguous censored "lt" at exact threshold (-1.0 -> strictly < -1.0 -> positive)
        _make_entry(pdb_id="1AAA", resseq=4, ddg_exp=-1.0, is_censored=True, censor_direction="lt"),
        # Unambiguous censored "gt" at exact threshold (-1.0 -> strictly > -1.0 -> negative)
        _make_entry(pdb_id="1AAA", resseq=5, ddg_exp=-1.0, is_censored=True, censor_direction="gt"),
        # Ambiguous censored ("gt" below threshold) and missing direction -> excluded from AUROC
        _make_entry(pdb_id="1AAA", resseq=6, ddg_exp=-3.0, is_censored=True, censor_direction="gt"),
        _make_entry(pdb_id="1AAA", resseq=7, ddg_exp=-3.0, is_censored=True, censor_direction=None),
        # Uncensored entry with NaN prediction -> excluded without emitting NaN
        _make_entry(pdb_id="1AAA", resseq=8, ddg_exp=3.0),
    ]
    preds = np.array([-2.5, 0.5, 2.0, -2.0, 1.0, 100.0, 100.0, float("nan")], dtype=np.float64)
    res = evaluate_predictions(entries, preds, min_complex_mutations=3)
    assert res.num_mutations == 8
    assert res.num_complexes == 1
    assert res.num_evaluated_complexes == 1
    assert res.per_complex_mean_pearson_r == pytest.approx(
        pearson_r([-2.0, 0.0, 2.0], [-2.5, 0.5, 2.0])
    )
    # 5 unambiguous binary labels: [-2.0(True, -2.5), 0.0(False, 0.5), 2.0(False, 2.0),
    # lt@-1.0(True, -2.0), gt@-1.0(False, 1.0)] -> perfect AUROC 1.0
    assert res.stabilizing_auroc == pytest.approx(1.0)
    assert res.precision_at_top_10pct == pytest.approx(1.0)

    assert pearson_r(np.array([1.0, 2.0, 3.0]), np.array([2.0, 4.0, 6.0])) == pytest.approx(1.0)
    assert spearman_rho(np.array([1.0, 2.0, 3.0]), np.array([2.0, 4.0, 6.0])) == pytest.approx(1.0)

    # Empty throughput -> finite zeros; invalid timings -> ValidationError
    empty_tp = summarize_throughput([])
    assert empty_tp.cold_seconds_per_mutation == 0.0
    with pytest.raises(ValidationError):
        summarize_throughput([ComplexTiming("1AAA_H_A", 0, 1.0, 0.0)])
    with pytest.raises(ValidationError):
        summarize_throughput([ComplexTiming("1AAA_H_A", 2, -1.0, 0.0)])
    with pytest.raises(ValidationError):
        summarize_throughput([ComplexTiming("1AAA_H_A", 2, 1.0, float("nan"))])

    # ValidationError checks on evaluate_predictions & correlation helpers
    with pytest.raises(ValidationError):
        evaluate_predictions(entries, [0.0])
    with pytest.raises(ValidationError):
        evaluate_predictions(entries, preds, min_complex_mutations=0)
    with pytest.raises(ValidationError):
        evaluate_predictions(entries, preds, min_complex_mutations=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        evaluate_predictions(entries, preds, stabilizing_threshold_kcal=float("nan"))
    with pytest.raises(ValidationError):
        evaluate_predictions(entries[:1], ["bad"])  # type: ignore[list-item]
    with pytest.raises(ValidationError):
        pearson_r("123", "456")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        evaluate_predictions("", "")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        evaluate_predictions(b"", b"")  # type: ignore[arg-type]
    for bad_bool_seq in (
        [True, False],
        [True, 1.0],
        [np.bool_(True), np.bool_(False)],
        np.array([True, False], dtype=bool),
        np.array([True, 1.0], dtype=object),
    ):
        with pytest.raises(ValidationError):
            pearson_r(bad_bool_seq, [1.0, 2.0])  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            spearman_rho([1.0, 2.0], bad_bool_seq)  # type: ignore[arg-type]

    # Huge-magnitude arrays where shifted.mean() would overflow ~1e308 without rescaling
    assert pearson_r([0.0, 1e308, 1e308], [0.0, 1.0, 1.0]) == pytest.approx(1.0)
    assert pearson_r([0.0, 0.5e308, 1e308], [0.0, 1.0, 2.0]) == pytest.approx(1.0)

    # Pareto tie-breaking: same warm_100 drops lower r, same r drops slower warm_100, exact tie keeps both
    def _simple_row(label: str, warm_100: float, r: float) -> ProtocolLeaderboardRow:
        sm = SplitMetrics(1, 1, 1, r, r, r, r, 0.5, 0.5, 0.8, 0.5)
        tp = ThroughputMetrics(1, 1, 1.0, 1.0, 2.0, warm_100, warm_100)
        return ProtocolLeaderboardRow(label, 10, "raw", "ab_ag", sm, {"overall": sm}, tp)

    tie_rows = [
        _simple_row("a_tie1", 0.5, 0.6),
        _simple_row("b_tie2", 0.5, 0.6),
        _simple_row("c_dominated_same_t", 0.5, 0.5),
        _simple_row("d_dominated_same_r", 0.8, 0.6),
        _simple_row("e_nan_r", 0.1, float("nan")),
    ]
    tie_frontier = compute_pareto_frontier(tie_rows)
    assert [r.protocol_label for r in tie_frontier] == ["a_tie1", "b_tie2"]

