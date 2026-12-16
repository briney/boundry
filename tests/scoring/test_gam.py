from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from boundry.core.errors import ValidationError
from boundry.core.types import DdGResult, parse_mutation_set
from boundry.ensembles.base import (
    OpenMMMdConfig,
    OpenMMMdFastRelaxConfig,
    SingleFrameConfig,
    TmolBackrubConfig,
    TmolFastRelaxConfig,
)
from boundry.scoring.gam import (
    GamFitConfig,
    GamModel,
    GamObservation,
    NestedCvGamResult,
    fit_gam,
    group_kfold_indices,
    load_gam_artifact,
    load_gam_from_path,
    nested_cv_gam,
    normalize_gam_protocol_id,
    normalize_gam_split,
    save_gam_artifact,
)


def _make_nonlinear_observations(
    n_obs: int,
    *,
    seed: int = 0,
    n_clusters: int = 6,
) -> list[GamObservation]:
    rng = np.random.default_rng(seed)
    observations: list[GamObservation] = []
    for idx in range(n_obs):
        fa_ljatr = float(rng.uniform(-4.0, 4.0))
        fa_ljrep = float(rng.uniform(-3.5, 3.5))
        fa_elec = float(rng.uniform(-3.0, 3.0))
        hbond_sc = float(rng.integers(0, 2))
        y = 0.8 * fa_ljatr + 0.3 * float(np.tanh(fa_ljrep)) - 0.5 * fa_elec + 0.25 * hbond_sc
        observations.append(
            GamObservation(
                entry_id=f"entry_{idx}",
                cluster_id=f"cluster_{idx % n_clusters}",
                ddg_exp=y,
                interface_deltas={
                    "fa_ljatr": fa_ljatr,
                    "fa_ljrep": fa_ljrep,
                    "fa_elec": fa_elec,
                    "lk_ball_bridge": 0.0,
                    "hbond_sc": hbond_sc,
                },
            )
        )
    return observations


def test_spline_gam_fits_nonlinear_terms_clamps_extreme_steric_outliers_and_drops_constant_features() -> (
    None
):
    train_obs = _make_nonlinear_observations(160, seed=11)
    test_obs = _make_nonlinear_observations(60, seed=99)

    config = GamFitConfig(
        n_knots=5,
        clamp_quantiles=(0.01, 0.99),
        feature_set="interface_only",
    )
    model = fit_gam(
        train_obs,
        config,
        protocol_id="C-pre",
        split="skempi_all",
        ridge_alpha=1e-3,
    )

    assert isinstance(model, GamModel)
    y_true = np.array([obs.ddg_exp for obs in test_obs], dtype=np.float64)
    y_pred = model.predict_batch(test_obs)
    assert np.all(np.isfinite(y_pred))

    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot
    assert r2 > 0.95

    # Strict tail clamping on extreme steric clash outliers
    clash_500 = model.predict_one(
        {
            "fa_ljatr": 0.0,
            "fa_ljrep": 500.0,
            "fa_elec": 0.0,
            "lk_ball_bridge": 0.0,
            "hbond_sc": 0.0,
        }
    )
    clash_5000 = model.predict_one(
        {
            "fa_ljatr": 0.0,
            "fa_ljrep": 5000.0,
            "fa_elec": 0.0,
            "lk_ball_bridge": 0.0,
            "hbond_sc": 0.0,
        }
    )
    assert np.isfinite(clash_500)
    assert clash_500 == clash_5000

    # Zero-variance feature omitted/zeroed and 2-value binary feature collapses cleanly to linear
    feat_by_name = {feat.name: feat for feat in model.features}
    assert feat_by_name["lk_ball_bridge"].coef == ()
    assert feat_by_name["lk_ball_bridge"].basis_means == ()
    assert len(feat_by_name["hbond_sc"].knots) == 2
    assert len(feat_by_name["hbond_sc"].coef) == 1


def test_monotone_increasing_spline_enforces_nondecreasing_curve_over_domain() -> None:
    rng = np.random.default_rng(42)
    observations: list[GamObservation] = []
    for idx in range(180):
        x = float(rng.uniform(-3.0, 5.0))
        # Deliberately non-monotone synthetic signal with noise
        y = -0.6 * x + 1.4 * float(np.cos(x)) + float(rng.normal(0.0, 0.4))
        observations.append(
            GamObservation(
                entry_id=f"mono_{idx}",
                cluster_id=f"c_{idx % 5}",
                ddg_exp=y,
                interface_deltas={"fa_ljrep": x},
            )
        )

    unconstrained = fit_gam(
        observations,
        GamFitConfig(n_knots=6, monotone_increasing_terms=()),
        ridge_alpha=1e-3,
    )
    constrained = fit_gam(
        observations,
        GamFitConfig(n_knots=6, monotone_increasing_terms=("fa_ljrep",)),
        ridge_alpha=1e-3,
    )

    feat = constrained.features[0]
    assert feat.monotone_increasing is True

    grid = np.linspace(feat.clamp_min, feat.clamp_max, 200)
    unc_vals = np.array([unconstrained.predict_one({"fa_ljrep": float(x)}) for x in grid])
    con_vals = np.array([constrained.predict_one({"fa_ljrep": float(x)}) for x in grid])

    # Confirm the unconstrained curve actually violated monotonicity, so QP was exercised
    assert float(np.diff(unc_vals).min()) < -1e-2
    assert float(np.diff(con_vals).min()) >= -1e-6


def test_hierarchical_shrinkage_pulls_small_target_toward_parent_model() -> None:
    rng = np.random.default_rng(7)
    parent_obs: list[GamObservation] = []
    for idx in range(160):
        atr = float(rng.uniform(-2.0, 2.0))
        rep = float(rng.uniform(-2.0, 2.0))
        y = 0.9 * atr + 0.5 * float(np.tanh(rep)) - 0.3
        parent_obs.append(
            GamObservation(
                entry_id=f"p_{idx}",
                cluster_id=f"pc_{idx % 8}",
                ddg_exp=y,
                interface_deltas={"fa_ljatr": atr, "fa_ljrep": rep},
            )
        )

    cfg = GamFitConfig(n_knots=5, feature_set="interface_only")
    parent = fit_gam(
        parent_obs,
        cfg,
        protocol_id="C-pre",
        split="skempi_all",
        ridge_alpha=1e-2,
    )

    # Shifted small child dataset with opposite correlation and non-zero basis mean
    child_obs: list[GamObservation] = []
    for idx in range(12):
        atr = float(rng.uniform(-0.5, 1.8))
        rep = float(rng.uniform(-0.5, 1.8))
        y = -1.2 * atr - 0.8 * rep + 2.5
        child_obs.append(
            GamObservation(
                entry_id=f"c_{idx}",
                cluster_id=f"cc_{idx % 3}",
                ddg_exp=y,
                interface_deltas={"fa_ljatr": atr, "fa_ljrep": rep},
            )
        )

    child_weak = fit_gam(
        child_obs,
        cfg,
        protocol_id="C-pre",
        split="ab_bind",
        ridge_alpha=1e-2,
        shrink_alpha=1e-4,
        parent_model=parent,
    )
    child_strong = fit_gam(
        child_obs,
        cfg,
        protocol_id="C-pre",
        split="ab_bind",
        ridge_alpha=1e-2,
        shrink_alpha=1e4,
        parent_model=parent,
    )

    assert [f.knots for f in child_weak.features] == [f.knots for f in parent.features]
    assert [f.knots for f in child_strong.features] == [f.knots for f in parent.features]

    eval_obs = parent_obs[:40]
    pred_parent = parent.predict_batch(eval_obs)
    pred_weak = child_weak.predict_batch(eval_obs)
    pred_strong = child_strong.predict_batch(eval_obs)

    mae_strong = float(np.mean(np.abs(pred_strong - pred_parent)))
    mae_weak = float(np.mean(np.abs(pred_weak - pred_parent)))
    assert mae_strong < 1e-2
    assert mae_strong < mae_weak * 0.1

    with pytest.raises(ValidationError):
        fit_gam(
            child_obs,
            GamFitConfig(feature_set="interface_plus_stability"),
            parent_model=parent,
        )


def test_group_kfold_and_nested_cv_zero_cluster_leakage_and_small_cluster_clamp() -> None:
    # 6 clusters of uneven sizes: 10, 7, 5, 4, 3, 2 (total N = 31)
    cluster_sizes = {"clu_A": 10, "clu_B": 7, "clu_C": 5, "clu_D": 4, "clu_E": 3, "clu_F": 2}
    rng = np.random.default_rng(123)
    observations: list[GamObservation] = []
    for cid, size in cluster_sizes.items():
        for k in range(size):
            atr = float(rng.uniform(-3.0, 3.0))
            rep = float(rng.uniform(-1.0, 3.0))
            observations.append(
                GamObservation(
                    entry_id=f"{cid}_{k}",
                    cluster_id=cid,
                    ddg_exp=0.7 * atr + 0.2 * rep + float(rng.normal(0.0, 0.1)),
                    interface_deltas={"fa_ljatr": atr, "fa_ljrep": rep},
                )
            )

    cluster_ids = [obs.cluster_id for obs in observations]
    folds = group_kfold_indices(cluster_ids, n_splits=4)
    assert len(folds) == 4

    seen_test_indices: list[int] = []
    for train_idx, test_idx in folds:
        train_clusters = {cluster_ids[i] for i in train_idx}
        test_clusters = {cluster_ids[i] for i in test_idx}
        assert train_clusters.isdisjoint(test_clusters)
        assert len(train_idx) > 0 and len(test_idx) > 0
        seen_test_indices.extend(test_idx.tolist())
    assert sorted(seen_test_indices) == list(range(len(observations)))

    cfg = GamFitConfig(
        n_knots=4,
        ridge_grid=(1e-2, 1e-1, 1.0),
        outer_folds=5,
        inner_folds=4,
    )
    cv_res = nested_cv_gam(observations, cfg, protocol_id="B-35k", split="ab_ag")
    assert isinstance(cv_res, NestedCvGamResult)
    assert cv_res.oof_predictions.shape == (len(observations),)
    assert np.all(np.isfinite(cv_res.oof_predictions))
    assert cv_res.outer_fold_ids.shape == (len(observations),)
    assert len(cv_res.selected_ridge) == 5
    assert cv_res.selected_shrink == (None,) * 5
    assert cv_res.final_model.split == "ab_bind"

    # Clamp outer_folds when n_clusters < config.outer_folds (3 clusters, outer_folds=5)
    three_cluster_obs = [
        obs for obs in observations if obs.cluster_id in ("clu_A", "clu_B", "clu_C")
    ]
    clamped_res = nested_cv_gam(three_cluster_obs, cfg, protocol_id="B-35k", split="ab_bind")
    assert clamped_res.oof_predictions.shape == (len(three_cluster_obs),)
    assert np.all(np.isfinite(clamped_res.oof_predictions))
    assert len(clamped_res.selected_ridge) == 3

    # Edge case: exactly 2 clusters (outer_folds=2 -> inner train has 1 cluster)
    two_cluster_obs = [obs for obs in observations if obs.cluster_id in ("clu_A", "clu_B")]
    two_res = nested_cv_gam(two_cluster_obs, cfg)
    assert two_res.oof_predictions.shape == (len(two_cluster_obs),)
    assert np.all(np.isfinite(two_res.oof_predictions))
    assert len(two_res.selected_ridge) == 2

    # Error when < 2 unique clusters
    one_cluster_obs = [obs for obs in observations if obs.cluster_id == "clu_A"]
    with pytest.raises(ValidationError):
        group_kfold_indices([o.cluster_id for o in one_cluster_obs], n_splits=3)
    with pytest.raises(ValidationError):
        nested_cv_gam(one_cluster_obs, cfg)


def test_gam_json_artifact_roundtrip_registry_lookup_and_protocol_id_normalization(
    tmp_path: Path,
) -> None:
    obs = _make_nonlinear_observations(80, seed=5)
    model = fit_gam(
        obs,
        GamFitConfig(n_knots=5),
        protocol_id="D-gbn2",
        split="ab_ag",
        ridge_alpha=1e-2,
    )
    assert model.protocol_id == "D-gbn2"
    assert model.split == "ab_bind"

    artifact_path = tmp_path / "D-gbn2" / "ab_bind.json"
    saved = save_gam_artifact(model, artifact_path)
    assert saved == artifact_path
    assert artifact_path.is_file()

    # Check valid JSON (no NaN/Infinity) and roundtrip parity
    payload = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert payload["protocol_id"] == "D-gbn2"
    assert payload["split"] == "ab_bind"

    reloaded_direct = load_gam_from_path(artifact_path)
    reloaded_registry = load_gam_artifact("D-gbn2", "ab_bind", gam_dir=tmp_path)
    reloaded_alias = load_gam_artifact("openmm_md_fastrelax", "ab_ag", gam_dir=tmp_path)
    assert reloaded_registry is not None
    assert reloaded_alias is not None

    probe = {
        "fa_ljatr": -1.4,
        "fa_ljrep": 0.9,
        "fa_elec": -0.5,
        "lk_ball_bridge": 0.0,
        "hbond_sc": 1.0,
    }
    expected_pred = model.predict_one(probe)
    assert reloaded_direct.predict_one(probe) == expected_pred
    assert reloaded_registry.predict_one(probe) == expected_pred
    assert reloaded_alias.predict_one(probe) == expected_pred

    # apply_to_results sets ddg_gam without mutating ddg_raw or original object
    ddg_res = DdGResult(
        mutation_set=parse_mutation_set("H:Y100AW"),
        ddg_raw=-2.15,
        ddg_gam=None,
        ddg_stability_raw=0.4,
        ddg_std=0.1,
        ddg_sem=0.05,
        ddg_median=-2.15,
        per_frame_ddg=[-2.15],
        per_term_interface_deltas=probe,
        per_term_stability_deltas={"dunbrack_rot": 0.3},
    )
    applied = reloaded_registry.apply_to_results([ddg_res])
    assert len(applied) == 1
    assert ddg_res.ddg_gam is None
    assert applied[0].ddg_raw == -2.15
    assert applied[0].ddg_gam == expected_pred

    # Protocol ID normalization across aliases & config dataclasses
    assert normalize_gam_protocol_id("single_frame") == "single_frame"
    assert normalize_gam_protocol_id(SingleFrameConfig()) == "single_frame"
    assert normalize_gam_protocol_id("openmm_md") == "A-gbn2"
    assert normalize_gam_protocol_id("A-gbn2") == "A-gbn2"
    assert normalize_gam_protocol_id(OpenMMMdConfig(solvent="gbn2")) == "A-gbn2"
    assert normalize_gam_protocol_id("A-tip3p") == "A-tip3p"
    assert normalize_gam_protocol_id(OpenMMMdConfig(solvent="tip3pfb")) == "A-tip3p"
    assert normalize_gam_protocol_id("tmol_backrub") == "tmol_backrub"
    assert normalize_gam_protocol_id(TmolBackrubConfig()) == "tmol_backrub"
    assert normalize_gam_protocol_id("B-35k") == "B-35k"
    assert normalize_gam_protocol_id(TmolBackrubConfig(sampler="mc", num_steps=35_000)) == "B-35k"
    assert normalize_gam_protocol_id("B-short") == "B-short"
    assert (
        normalize_gam_protocol_id(TmolBackrubConfig(sampler="mc", num_steps=10_000)) == "B-short"
    )
    assert normalize_gam_protocol_id("B-mala") == "B-mala"
    assert normalize_gam_protocol_id(TmolBackrubConfig(sampler="mala")) == "B-mala"
    assert normalize_gam_protocol_id("tmol_fastrelax") == "C-pre"
    assert normalize_gam_protocol_id("C-pre") == "C-pre"
    assert normalize_gam_protocol_id(TmolFastRelaxConfig(mode="pre")) == "C-pre"
    assert normalize_gam_protocol_id("C-post") == "C-post"
    assert normalize_gam_protocol_id(TmolFastRelaxConfig(mode="post")) == "C-post"
    assert normalize_gam_protocol_id("openmm_md_fastrelax") == "D-gbn2"
    assert normalize_gam_protocol_id("D-gbn2") == "D-gbn2"
    assert normalize_gam_protocol_id("D-tip3p") == "D-tip3p"
    assert (
        normalize_gam_protocol_id(
            OpenMMMdFastRelaxConfig(md_config=OpenMMMdConfig(solvent="tip3pfb"))
        )
        == "D-tip3p"
    )
    assert normalize_gam_protocol_id("custom_protocol-v1") == "custom_protocol-v1"
    assert normalize_gam_split("ab_ag") == "ab_bind"
    assert normalize_gam_split("skempi_all") == "skempi_all"

    # Path traversal and invalid IDs rejected
    for bad in ("../escape", "a/b", "a\\b", "..", "", "  "):
        with pytest.raises(ValidationError):
            normalize_gam_protocol_id(bad)
        with pytest.raises(ValidationError):
            normalize_gam_split(bad)
        with pytest.raises(ValidationError):
            load_gam_artifact(bad, "ab_bind", gam_dir=tmp_path)
        with pytest.raises(ValidationError):
            load_gam_artifact("D-gbn2", bad, gam_dir=tmp_path)

    # Missing artifact returns None; missing explicit path raises ValidationError
    assert load_gam_artifact("C-pre", "ab_bind", gam_dir=tmp_path) is None
    assert load_gam_artifact("D-gbn2", "ab_bind") is None
    with pytest.raises(ValidationError):
        load_gam_from_path(tmp_path / "does_not_exist.json")


def test_interface_plus_stability_nested_cv_with_parent_and_zero_active_features() -> None:
    rng = np.random.default_rng(321)
    parent_obs: list[GamObservation] = []
    for idx in range(90):
        iface_atr = float(rng.uniform(-3.0, 3.0))
        stab_atr = float(rng.uniform(-2.0, 2.0))
        dun = float(rng.uniform(-1.5, 2.5))
        y = 0.8 * iface_atr + 0.3 * stab_atr + 0.4 * dun
        parent_obs.append(
            GamObservation(
                entry_id=f"sp_{idx}",
                cluster_id=f"sc_{idx % 6}",
                ddg_exp=y,
                interface_deltas={"fa_ljatr": iface_atr},
                stability_deltas={"fa_ljatr": stab_atr, "dunbrack_rot": dun},
            )
        )

    cfg = GamFitConfig(
        n_knots=4,
        feature_set="interface_plus_stability",
        ridge_grid=(1e-2, 1e-1),
        shrink_grid=(0.1, 1.0, 10.0),
        outer_folds=4,
        inner_folds=3,
    )
    parent = fit_gam(parent_obs, cfg, protocol_id="C-pre", split="skempi_all", ridge_alpha=1e-2)
    assert any(f.source == "interface" and f.name == "fa_ljatr" for f in parent.features)
    assert any(f.source == "stability" and f.name == "fa_ljatr" for f in parent.features)

    child_obs = parent_obs[:30]
    cv_child = nested_cv_gam(
        child_obs,
        cfg,
        protocol_id="C-pre",
        split="ab_ag",
        parent_model=parent,
    )
    assert np.all(np.isfinite(cv_child.oof_predictions))
    assert all(s in cfg.shrink_grid for s in cv_child.selected_shrink)

    # All-constant features (P == 0) remains strictly positive-definite and finite
    const_obs = [
        GamObservation(
            entry_id=f"const_{idx}",
            cluster_id=f"cc_{idx % 3}",
            ddg_exp=float(idx),
            interface_deltas={"fa_ljatr": 1.0},
        )
        for idx in range(6)
    ]
    const_model = fit_gam(const_obs, GamFitConfig(), ridge_alpha=1e-1)
    assert const_model.features[0].coef == ()
    assert const_model.intercept == pytest.approx(2.5)
    assert const_model.predict_one({"fa_ljatr": 999.0}) == pytest.approx(2.5)
    assert const_model.predict_batch([]).shape == (0,)


def test_gam_validation_and_malformed_json_rejection(tmp_path: Path) -> None:
    obs = _make_nonlinear_observations(40, seed=19)
    model = fit_gam(
        obs,
        GamFitConfig(n_knots=4, monotone_increasing_terms=("fa_ljrep", "hbond_sc")),
        ridge_alpha=1e-2,
    )
    hbond_feat = next(f for f in model.features if f.name == "hbond_sc")
    assert hbond_feat.monotone_increasing is True
    assert hbond_feat.coef[0] >= -1e-9

    # Reject NaN JSON constants
    nan_path = tmp_path / "C-pre" / "ab_bind.json"
    nan_path.parent.mkdir(parents=True, exist_ok=True)
    raw = model.to_dict()
    nan_json = json.dumps(raw).replace(f'"intercept": {raw["intercept"]}', '"intercept": NaN')
    nan_path.write_text(nan_json, encoding="utf-8")
    with pytest.raises(ValidationError):
        load_gam_from_path(nan_path)
    with pytest.raises(ValidationError):
        load_gam_artifact("C-pre", "ab_bind", gam_dir=tmp_path)

    # Reject non-string protocol_id / non-bool monotone_increasing / bad schema_version
    bad_proto = model.to_dict()
    bad_proto["protocol_id"] = None
    with pytest.raises(ValidationError):
        GamModel.from_dict(bad_proto)

    bad_schema = model.to_dict()
    bad_schema["schema_version"] = "99.0"
    with pytest.raises(ValidationError):
        GamModel.from_dict(bad_schema)

    bad_mono = model.to_dict()
    bad_mono["features"][0]["monotone_increasing"] = "false"
    with pytest.raises(ValidationError):
        GamModel.from_dict(bad_mono)


def test_wide_range_beta2016_terms_shrink_strongly_within_shrink_grid_and_enforce_monotonicity() -> (
    None
):
    rng = np.random.default_rng(7)
    parent_obs: list[GamObservation] = []
    for idx in range(180):
        rep = float(rng.uniform(-20.0, 20.0))
        y = 0.15 * rep + 1.5 * float(np.tanh(rep / 4.0))
        parent_obs.append(
            GamObservation(
                entry_id=f"wp_{idx}",
                cluster_id=f"wpc_{idx % 6}",
                ddg_exp=y,
                interface_deltas={"fa_ljrep": rep},
            )
        )

    cfg = GamFitConfig(n_knots=5, feature_set="interface_only")
    parent = fit_gam(
        parent_obs,
        cfg,
        protocol_id="D-gbn2",
        split="skempi_all",
        ridge_alpha=1e-3,
    )
    y_parent_true = np.array([obs.ddg_exp for obs in parent_obs], dtype=np.float64)
    y_parent_pred = parent.predict_batch(parent_obs)
    ss_res = float(np.sum((y_parent_true - y_parent_pred) ** 2))
    ss_tot = float(np.sum((y_parent_true - np.mean(y_parent_true)) ** 2))
    assert (1.0 - ss_res / ss_tot) > 0.95

    child_obs: list[GamObservation] = []
    for idx in range(15):
        rep = float(rng.uniform(-5.0, 15.0))
        y = -0.3 * rep + 3.0
        child_obs.append(
            GamObservation(
                entry_id=f"wc_{idx}",
                cluster_id=f"wcc_{idx % 3}",
                ddg_exp=y,
                interface_deltas={"fa_ljrep": rep},
            )
        )

    child_weak = fit_gam(
        child_obs,
        cfg,
        protocol_id="D-gbn2",
        split="ab_bind",
        ridge_alpha=1e-2,
        shrink_alpha=0.1,
        parent_model=parent,
    )
    child_strong = fit_gam(
        child_obs,
        cfg,
        protocol_id="D-gbn2",
        split="ab_bind",
        ridge_alpha=1e-2,
        shrink_alpha=10.0,
        parent_model=parent,
    )

    pred_parent = parent.predict_batch(parent_obs)
    pred_weak = child_weak.predict_batch(parent_obs)
    pred_strong = child_strong.predict_batch(parent_obs)

    mae_strong = float(np.mean(np.abs(pred_strong - pred_parent)))
    mae_weak = float(np.mean(np.abs(pred_weak - pred_parent)))
    shape_mae_strong = float(
        np.mean(
            np.abs((pred_strong - child_strong.intercept) - (pred_parent - parent.intercept))
        )
    )
    assert mae_strong < 0.15
    assert shape_mae_strong < 0.05
    assert mae_weak > 1.0
    assert mae_strong < mae_weak * 0.1

    # Wide-range [-20, 20] monotone constraint check
    mono_obs: list[GamObservation] = []
    for idx in range(180):
        rep = float(rng.uniform(-20.0, 20.0))
        y = -0.3 * rep + 2.5 * float(np.cos(rep / 3.0)) + float(rng.normal(0.0, 0.5))
        mono_obs.append(
            GamObservation(
                entry_id=f"wm_{idx}",
                cluster_id=f"wmc_{idx % 5}",
                ddg_exp=y,
                interface_deltas={"fa_ljrep": rep},
            )
        )

    unc_wide = fit_gam(
        mono_obs,
        GamFitConfig(n_knots=6, monotone_increasing_terms=()),
        ridge_alpha=1e-3,
    )
    con_wide = fit_gam(
        mono_obs,
        GamFitConfig(n_knots=6, monotone_increasing_terms=("fa_ljrep",)),
        ridge_alpha=1e-3,
    )
    feat = con_wide.features[0]
    grid = np.linspace(feat.clamp_min, feat.clamp_max, 200)
    unc_vals = np.array([unc_wide.predict_one({"fa_ljrep": float(x)}) for x in grid])
    con_vals = np.array([con_wide.predict_one({"fa_ljrep": float(x)}) for x in grid])
    assert float(np.diff(unc_vals).min()) < -1e-2
    assert float(np.diff(con_vals).min()) >= -1e-6


def test_zero_ridge_wide_range_collinear_monotone_and_input_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import boundry.scoring.gam as gam_mod

    rng = np.random.default_rng(17)
    xs = rng.uniform(-50.0, 50.0, 180)
    observations: list[GamObservation] = []
    for idx, x in enumerate(xs):
        y = float(-0.4 * x + 3.0 * np.cos(x / 8.0) + rng.normal(0.0, 0.2))
        observations.append(
            GamObservation(
                entry_id=f"col_{idx}",
                cluster_id=f"c_{idx % 5}",
                ddg_exp=y,
                interface_deltas={
                    "fa_ljrep": float(x),
                    "fa_ljatr": float(2.0 * x + 1.0),
                },
            )
        )

    model = fit_gam(
        observations,
        GamFitConfig(
            n_knots=6,
            monotone_increasing_terms=("fa_ljrep", "fa_ljatr"),
        ),
        ridge_alpha=0.0,
    )
    preds = model.predict_batch(observations)
    assert np.all(np.isfinite(preds))

    feat_map = {f.name: f for f in model.features}
    assert feat_map["fa_ljrep"].monotone_increasing is True
    assert feat_map["fa_ljatr"].monotone_increasing is True

    rep_grid = np.linspace(feat_map["fa_ljrep"].clamp_min, feat_map["fa_ljrep"].clamp_max, 200)
    rep_vals = np.array([model.predict_one({"fa_ljrep": float(v), "fa_ljatr": 0.0}) for v in rep_grid])
    assert float(np.diff(rep_vals).min()) >= -1e-6

    atr_grid = np.linspace(feat_map["fa_ljatr"].clamp_min, feat_map["fa_ljatr"].clamp_max, 200)
    atr_vals = np.array([model.predict_one({"fa_ljrep": 0.0, "fa_ljatr": float(v)}) for v in atr_grid])
    assert float(np.diff(atr_vals).min()) >= -1e-6

    # Numpy array grids accepted without truth-value error; empty grids/observations/keys rejected.
    arr_cfg = GamFitConfig(
        ridge_grid=np.array([0.0, 1e-1]),  # type: ignore[arg-type]
        shrink_grid=np.array([1.0]),  # type: ignore[arg-type]
    )
    assert arr_cfg.ridge_grid == (0.0, 0.1)
    assert arr_cfg.shrink_grid == (1.0,)

    with pytest.raises(ValidationError):
        GamFitConfig(ridge_grid=())
    with pytest.raises(ValidationError):
        GamFitConfig(shrink_grid=())
    with pytest.raises(ValidationError):
        group_kfold_indices([], n_splits=2)
    with pytest.raises(ValidationError):
        fit_gam([], GamFitConfig())
    with pytest.raises(ValidationError):
        fit_gam(
            [GamObservation("e0", "c0", 1.0, {"": 1.0})],
            GamFitConfig(),
        )
    with pytest.raises(ValidationError):
        fit_gam(
            [GamObservation("e0", "c0", 1.0, {"fa_ljatr": 1.0}, stability_deltas={"  ": 0.5})],
            GamFitConfig(feature_set="interface_plus_stability"),
        )

    # Packaged GAM lookup uses files("boundry.data").joinpath("gam", norm_protocol, f"{norm_split}.json")
    pkg_root = tmp_path / "pkg_data"
    pkg_gam = pkg_root / "gam" / "C-pre" / "ab_bind.json"
    save_gam_artifact(
        fit_gam(observations, GamFitConfig(n_knots=4), protocol_id="C-pre", split="ab_ag"),
        pkg_gam,
    )
    monkeypatch.setattr(gam_mod, "files", lambda pkg: pkg_root if pkg == "boundry.data" else None)
    loaded_pkg = load_gam_artifact("C-pre", "ab_ag")
    assert loaded_pkg is not None
    assert loaded_pkg.protocol_id == "C-pre"
    assert loaded_pkg.split == "ab_bind"

    # Infeasible exit check must raise ValidationError if constraints remain violated
    monkeypatch.setattr(gam_mod, "_FISTA_MAX_ITER", 0)
    monkeypatch.setattr(
        gam_mod,
        "_solve_monotone_ldp_qp",
        lambda **_kwargs: np.zeros((3,), dtype=np.float64) - 10.0,
    )
    with pytest.raises(ValidationError, match="feasible|feasibility"):
        gam_mod._solve_joint_spline_qp(
            np.eye(2, dtype=np.float64),
            np.array([0.0, -5.0], dtype=np.float64),
            ridge_alpha=0.0,
            shrink_alpha=None,
            parent_intercept=0.0,
            parent_theta=np.zeros((2,), dtype=np.float64),
            penalty_scales=np.ones((2,), dtype=np.float64),
            constraint_g=np.eye(2, dtype=np.float64),
        )


