from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import boundry
import boundry.workflows.score as score_module
from boundry.core.cache import EnsembleCache
from boundry.core.errors import RuntimeEnvironmentError, ValidationError
from boundry.core.runtime import RuntimeInfo
from boundry.core.types import ComplexSpec, DdGResult, ResidueId
from boundry.ensembles import (
    EnsembleResult,
    OpenMMMdConfig,
    OpenMMMdFastRelaxConfig,
    ProtocolName,
    SingleFrameConfig,
    TmolBackrubConfig,
    TmolFastRelaxConfig,
    parse_protocol_config,
)
from boundry.scoring.phase2 import Phase2Config


def test_public_m2_reexports():
    expected_boundry = (
        "EnsembleCache",
        "EnsembleResult",
        "ProtocolName",
        "SingleFrameConfig",
        "OpenMMMdConfig",
        "TmolBackrubConfig",
        "TmolFastRelaxConfig",
        "OpenMMMdFastRelaxConfig",
        "parse_protocol_config",
        "generate_ensemble",
    )
    for symbol in expected_boundry:
        assert hasattr(boundry, symbol), f"Missing boundry.{symbol}"

    assert boundry.EnsembleCache is EnsembleCache
    assert boundry.EnsembleResult is EnsembleResult
    assert boundry.ProtocolName is ProtocolName
    assert boundry.SingleFrameConfig is SingleFrameConfig
    assert boundry.OpenMMMdConfig is OpenMMMdConfig
    assert boundry.TmolBackrubConfig is TmolBackrubConfig
    assert boundry.TmolFastRelaxConfig is TmolFastRelaxConfig
    assert boundry.OpenMMMdFastRelaxConfig is OpenMMMdFastRelaxConfig
    assert boundry.parse_protocol_config is parse_protocol_config

    import boundry.ensembles as ensembles_mod

    for gen_name in (
        "OpenMMMdGenerator",
        "OpenMMMdFastRelaxGenerator",
        "TmolBackrubGenerator",
        "TmolFastRelaxGenerator",
    ):
        assert hasattr(ensembles_mod, gen_name), f"Missing boundry.ensembles.{gen_name}"

    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, boundry, boundry.ensembles; "
                "assert 'openmm' not in sys.modules; "
                "assert 'pdbfixer' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0, probe.stderr


def _assert_protocol_results(results: list[DdGResult], *, expected_frames: int) -> None:
    assert len(results) == 2
    assert all(isinstance(r, DdGResult) for r in results)
    for res in results:
        assert math.isfinite(res.ddg_raw)
        assert math.isfinite(res.ddg_stability_raw)
        assert len(res.per_frame_ddg) == expected_frames
    null_result = results[0]
    assert abs(null_result.ddg_raw) < 1e-3


def test_tmol_protocols_b_c_end_to_end_cpu_smoke(mini_interface_pdb: Path, tmp_path: Path):
    spec = ComplexSpec(
        structure_path=mini_interface_pdb,
        paratope_chains=("H",),
        antigen_chains=("A",),
    )
    cache_dir = tmp_path / "tmol_cache"
    configs = (
        TmolBackrubConfig(num_frames=2, num_steps=15, settle_max_iter=10),
        TmolFastRelaxConfig(mode="pre", num_frames=2, max_min_iter=10, settle_max_iter=10),
        TmolFastRelaxConfig(mode="post", num_frames=2, max_min_iter=10, settle_max_iter=10),
    )
    for cfg in configs:
        results = boundry.score_mutations(
            spec,
            ["H:A3A", "H:A3W"],
            protocol=cfg,
            cache_dir=cache_dir,
            device="cpu",
        )
        _assert_protocol_results(results, expected_frames=2)


def test_all_four_protocols_end_to_end_cpu_smoke(
    mini_interface_pdb: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    spec = ComplexSpec(
        structure_path=mini_interface_pdb,
        paratope_chains=("H",),
        antigen_chains=("A",),
    )
    cache_dir = tmp_path / "cache"

    # Pure-tmol protocols (B, C-pre, C-post) run regardless of OpenMM availability.
    tmol_configs = (
        TmolBackrubConfig(num_frames=2, num_steps=15, settle_max_iter=10),
        TmolFastRelaxConfig(mode="pre", num_frames=2, max_min_iter=10, settle_max_iter=10),
        TmolFastRelaxConfig(mode="post", num_frames=2, max_min_iter=10, settle_max_iter=10),
    )
    for cfg in tmol_configs:
        results = boundry.score_mutations(
            spec,
            ["H:A3A", "H:A3W"],
            protocol=cfg,
            cache_dir=cache_dir,
            device="cpu",
        )
        _assert_protocol_results(results, expected_frames=2)

    # Gate OpenMM-backed Protocols A and D when openmm/pdbfixer are absent.
    pytest.importorskip("openmm")
    pytest.importorskip("pdbfixer")

    md_cfg = OpenMMMdConfig(
        solvent="gbn2",
        num_frames=2,
        equilibration_steps=5,
        production_steps=10,
        settle_max_iter=10,
    )
    res_a = boundry.score_mutations(
        spec,
        ["H:A3A", "H:A3W"],
        protocol=md_cfg,
        cache_dir=cache_dir,
        device="cpu",
    )
    _assert_protocol_results(res_a, expected_frames=2)

    # Verify Protocol D hits Protocol A's cached ensemble without invoking OpenMM again.
    import boundry.ensembles.openmm_md as openmm_md_mod

    def _forbid_openmm(*_args, **_kwargs):
        raise AssertionError("Protocol D must hit Protocol A's cached MD ensemble!")

    monkeypatch.setattr(openmm_md_mod, "_import_openmm", _forbid_openmm)
    d_cfg = OpenMMMdFastRelaxConfig(
        md_config=md_cfg,
        fa_rep_ramp=(0.10, 0.55, 1.0),
    )
    res_d = boundry.score_mutations(
        spec,
        ["H:A3A", "H:A3W"],
        protocol=d_cfg,
        cache_dir=cache_dir,
        device="cpu",
    )
    _assert_protocol_results(res_d, expected_frames=2)


def test_generate_ensemble_caching_active_residues_and_cuda_guard(
    mini_interface_pdb: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    spec = ComplexSpec(
        structure_path=mini_interface_pdb,
        paratope_chains=("H",),
        antigen_chains=("A",),
    )
    cache_dir = tmp_path / "gen_cache"

    # Single-frame generate_ensemble + cache hit.
    sf_res1 = boundry.generate_ensemble(
        spec,
        "single_frame",
        cache_dir=cache_dir,
        device="cpu",
        active_residues=[ResidueId("H", 3)],
    )
    assert isinstance(sf_res1, EnsembleResult)
    assert sf_res1.pose_stack.n_poses == 1
    assert sf_res1.cache_hit is False
    assert sf_res1.cache_key is not None
    assert sf_res1.active_region_indices == frozenset({2})

    sf_res2 = boundry.generate_ensemble(
        spec,
        "single_frame",
        cache_dir=cache_dir,
        device="cpu",
        active_residues=[ResidueId("H", 3)],
    )
    assert sf_res2.cache_hit is True
    assert sf_res2.cache_key == sf_res1.cache_key

    # CUDA requested without tmol CUDA support raises RuntimeEnvironmentError (exit 4).
    monkeypatch.setattr(
        score_module,
        "detect_runtime",
        lambda _dev=None: RuntimeInfo(
            device=torch.device("cuda:0"),
            device_name="Mock NVIDIA GPU",
            vram_bytes=24 * 1024**3,
            sm_arch="sm_89",
            has_cuda=True,
            has_tmol=True,
            has_openmm=True,
            has_tmol_cuda=False,
        ),
    )
    with pytest.raises(RuntimeEnvironmentError) as exc_info:
        boundry.generate_ensemble(spec, "C-pre", device="cuda:0")
    assert exc_info.value.exit_code == 4
    assert "tmol[cu" in exc_info.value.hint


def test_score_mutations_merges_phase2_override_preserving_caller_fields_and_validates_protocol(
    mini_interface_pdb: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    spec = ComplexSpec(
        structure_path=mini_interface_pdb,
        paratope_chains=("H",),
        antigen_chains=("A",),
    )

    with pytest.raises(ValidationError) as exc_check:
        boundry.check_mutations(spec, ["H:A3W"], protocol="invalid_proto", device="cpu")
    assert exc_check.value.exit_code == 3

    with pytest.raises(ValidationError) as exc_score:
        boundry.score_mutations(spec, ["H:A3W"], protocol="invalid_proto", device="cpu")
    assert exc_score.value.exit_code == 3

    captured_configs: list[Phase2Config] = []
    orig_score_p2 = score_module.score_phase2_ensemble

    def _spy_score_phase2(*, prepared, ensemble_pose_stack, mutation_sets, config, device, allow_interface_breaks=False):
        captured_configs.append(config)
        return orig_score_p2(
            prepared=prepared,
            ensemble_pose_stack=ensemble_pose_stack,
            mutation_sets=mutation_sets,
            config=config,
            device=device,
            allow_interface_breaks=allow_interface_breaks,
        )

    monkeypatch.setattr(score_module, "score_phase2_ensemble", _spy_score_phase2)

    c_post_cfg = TmolFastRelaxConfig(
        mode="post",
        num_frames=2,
        fa_rep_ramp=(0.10, 0.55, 1.0),
        perturbation_sigma_angstrom=0.15,
        max_min_iter=12,
        settle_max_iter=10,
        seed=5,
    )
    custom_p2 = Phase2Config(max_min_iter=6, max_poses_per_batch=2)
    results = boundry.score_mutations(
        spec,
        ["H:A3A"],
        protocol=c_post_cfg,
        phase2_config=custom_p2,
        device="cpu",
    )
    assert len(results) == 1
    assert len(captured_configs) == 1
    merged = captured_configs[0]
    # Caller's explicit non-default fields preserved:
    assert merged.max_min_iter == 6
    assert merged.max_poses_per_batch == 2
    # Default fields overridden by C-post's phase2_override and protocol seed:
    assert merged.fa_rep_ramp == (0.10, 0.55, 1.0)
    assert merged.perturbation_sigma_angstrom == 0.15
    assert merged.seed == 5


def test_score_mutations_single_frame_honors_settle_max_iter_with_non_default_batch(
    mini_interface_pdb: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    spec = ComplexSpec(
        structure_path=mini_interface_pdb,
        paratope_chains=("H",),
        antigen_chains=("A",),
    )
    captured_settle_iters: list[int] = []
    orig_settle = score_module._settle_initial_pose_stack

    def _spy_settle(prepared, config, device):
        captured_settle_iters.append(config.max_min_iter)
        return orig_settle(prepared, config, device)

    monkeypatch.setattr(score_module, "_settle_initial_pose_stack", _spy_settle)

    # SingleFrameConfig(settle_max_iter=50) honored when Phase2Config leaves max_min_iter at default.
    res1 = boundry.score_mutations(
        spec,
        ["H:A3A"],
        protocol=SingleFrameConfig(settle_max_iter=50),
        phase2_config=Phase2Config(max_poses_per_batch=2),
        device="cpu",
    )
    assert len(res1) == 1
    assert captured_settle_iters[-1] == 50

    # Explicit non-default Phase2Config(max_min_iter=15) still governs initial settle (M1 compat).
    res2 = boundry.score_mutations(
        spec,
        ["H:A3A"],
        protocol=SingleFrameConfig(settle_max_iter=50),
        phase2_config=Phase2Config(max_min_iter=15, max_poses_per_batch=2),
        device="cpu",
    )
    assert len(res2) == 1
    assert captured_settle_iters[-1] == 15
