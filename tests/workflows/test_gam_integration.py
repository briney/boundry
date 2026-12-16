from __future__ import annotations

import logging
import warnings
from pathlib import Path

import numpy as np
import pytest

import boundry
import boundry.workflows.score as score_module
from boundry.benchmarks.runner import (
    BenchmarkRunConfig,
    run_benchmark_shard,
    summarize_benchmark_runs,
)
from boundry.core.errors import ValidationError
from boundry.core.types import ComplexSpec, DdGResult
from boundry.scoring.gam import (
    GamFitConfig,
    GamModel,
    GamObservation,
    fit_gam,
    load_gam_artifact,
    save_gam_artifact,
)


def _fit_demo_gam(
    observations: list[GamObservation],
    *,
    feature_set: str = "interface_only",
    protocol_id: str = "single_frame",
    split: str = "ab_bind",
) -> GamModel:
    cfg = GamFitConfig(
        n_knots=4,
        feature_set=feature_set,  # type: ignore[arg-type]
        ridge_grid=(1e-2,),
        outer_folds=2,
        inner_folds=2,
    )
    return fit_gam(
        observations,
        cfg,
        protocol_id=protocol_id,
        split=split,
        ridge_alpha=1e-2,
    )


def test_public_m3_reexports() -> None:
    expected = {
        "GamFitConfig": GamFitConfig,
        "GamModel": GamModel,
        "load_gam_artifact": load_gam_artifact,
        "BenchmarkRunConfig": BenchmarkRunConfig,
        "run_benchmark_shard": run_benchmark_shard,
        "summarize_benchmark_runs": summarize_benchmark_runs,
    }
    for name, obj in expected.items():
        assert hasattr(boundry, name), f"Missing boundry.{name}"
        assert getattr(boundry, name) is obj
        assert name in boundry.__all__


def test_score_mutations_gam_auto_missing_warns_once_and_preserves_none(
    mini_interface_pdb: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    spec = ComplexSpec(
        structure_path=mini_interface_pdb,
        paratope_chains=("H",),
        antigen_chains=("A",),
    )

    caplog.clear()
    with (
        caplog.at_level(logging.WARNING, logger="boundry.scoring.gam"),
        warnings.catch_warnings(record=True) as py_warnings,
    ):
        warnings.simplefilter("always")
        results_auto = boundry.score_mutations(
            spec,
            ["H:A3A", "H:A3W"],
            protocol="single_frame",
            gam="auto",
            device="cpu",
        )

    assert len(results_auto) == 2
    assert all(isinstance(r, DdGResult) for r in results_auto)
    assert all(r.ddg_gam is None for r in results_auto)
    assert abs(results_auto[0].ddg_raw) < 1e-4

    gam_warnings = [
        rec
        for rec in caplog.records
        if rec.name == "boundry.scoring.gam" and rec.levelno == logging.WARNING
    ]
    assert len(gam_warnings) == 1
    assert "single_frame" in gam_warnings[0].getMessage()
    boundry_py_warnings = [
        w for w in py_warnings if "boundry" in str(getattr(w, "filename", ""))
    ]
    assert boundry_py_warnings == []

    for disabled_mode in ("none", None):
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="boundry.scoring.gam"):
            results_disabled = boundry.score_mutations(
                spec,
                ["H:A3A", "H:A3W"],
                protocol="single_frame",
                gam=disabled_mode,
                device="cpu",
            )
        assert len(results_disabled) == 2
        assert all(r.ddg_gam is None for r in results_disabled)
        assert results_disabled[1].ddg_raw == pytest.approx(results_auto[1].ddg_raw)
        disabled_warnings = [
            rec
            for rec in caplog.records
            if rec.name == "boundry.scoring.gam" and rec.levelno == logging.WARNING
        ]
        assert disabled_warnings == []


def test_score_mutations_applies_explicit_gam_model_and_json_path(
    mini_interface_pdb: Path,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = ComplexSpec(
        structure_path=mini_interface_pdb,
        paratope_chains=("H",),
        antigen_chains=("A",),
    )

    baseline = boundry.score_mutations(
        spec,
        ["H:A3A", "H:A3W"],
        protocol="single_frame",
        gam="none",
        device="cpu",
    )

    rng = np.random.default_rng(17)
    base_iface = baseline[1].per_term_interface_deltas
    base_stab = baseline[1].per_term_stability_deltas
    obs: list[GamObservation] = []
    for idx in range(30):
        scale = float(rng.uniform(-1.5, 2.0))
        iface = {k: float(v * scale + rng.normal(0.0, 0.2)) for k, v in base_iface.items()}
        stab = {k: float(v * scale + rng.normal(0.0, 0.2)) for k, v in base_stab.items()}
        ddg_exp = (
            0.75 * iface.get("fa_ljatr", 0.0)
            + 0.35 * iface.get("fa_ljrep", 0.0)
            + 0.25 * stab.get("dunbrack_rot", 0.0)
            - 0.4
        )
        obs.append(
            GamObservation(
                entry_id=f"obs_{idx}",
                cluster_id=f"c_{idx % 4}",
                ddg_exp=float(ddg_exp),
                interface_deltas=iface,
                stability_deltas=stab,
            )
        )

    model = _fit_demo_gam(obs, feature_set="interface_plus_stability")
    gam_path = tmp_path / "single_frame" / "ab_bind.json"
    save_gam_artifact(model, gam_path)

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="boundry.scoring.gam"):
        res_from_obj = boundry.score_mutations(
            spec,
            ["H:A3A", "H:A3W"],
            protocol="single_frame",
            gam=model,
            device="cpu",
        )
        res_from_path = boundry.score_mutations(
            spec,
            ["H:A3A", "H:A3W"],
            protocol="single_frame",
            gam=gam_path,
            device="cpu",
        )
        res_from_str = boundry.score_mutations(
            spec,
            ["H:A3A", "H:A3W"],
            protocol="single_frame",
            gam=str(gam_path),
            device="cpu",
        )

    assert [r for r in caplog.records if r.name == "boundry.scoring.gam"] == []

    for res_list in (res_from_obj, res_from_path, res_from_str):
        assert len(res_list) == 2
        for base_res, cal_res in zip(baseline, res_list, strict=True):
            assert cal_res.ddg_raw == pytest.approx(base_res.ddg_raw)
            expected_gam = model.predict_one(
                cal_res.per_term_interface_deltas,
                cal_res.per_term_stability_deltas,
            )
            assert cal_res.ddg_gam is not None
            assert cal_res.ddg_gam == pytest.approx(expected_gam)

    # Also verify gam="auto" applies a resolved artifact with zero warnings.
    monkeypatch.setattr(
        score_module,
        "load_gam_artifact",
        lambda proto_id, split="ab_bind": model
        if proto_id == "single_frame" and split == "ab_bind"
        else None,
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="boundry.scoring.gam"):
        res_auto_hit = boundry.score_mutations(
            spec,
            ["H:A3A", "H:A3W"],
            protocol="single_frame",
            gam="auto",
            gam_split="ab_ag",
            device="cpu",
        )
    assert [r for r in caplog.records if r.name == "boundry.scoring.gam"] == []
    assert res_auto_hit[1].ddg_gam == pytest.approx(res_from_obj[1].ddg_gam)

    # Nonexistent or corrupt explicit GAM JSON path must fast-fail with ValidationError before Phase 1.
    def _forbid_phase1(*_args, **_kwargs):
        raise AssertionError("Phase 1 must not execute when explicit GAM artifact is invalid.")

    monkeypatch.setattr(score_module, "_settle_initial_pose_stack", _forbid_phase1)
    monkeypatch.setattr(score_module, "_generate_from_prepared", _forbid_phase1)

    with pytest.raises(ValidationError) as exc_missing:
        boundry.score_mutations(
            spec,
            ["H:A3W"],
            protocol="single_frame",
            gam=tmp_path / "does_not_exist.json",
            device="cpu",
        )
    assert exc_missing.value.exit_code == 3

    corrupt_path = tmp_path / "corrupt_gam.json"
    corrupt_path.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValidationError) as exc_corrupt:
        boundry.score_mutations(
            spec,
            ["H:A3W"],
            protocol="single_frame",
            gam=str(corrupt_path),
            device="cpu",
        )
    assert exc_corrupt.value.exit_code == 3
