from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tmol
import torch

from boundry.core.cache import EnsembleCache
from boundry.core.prep import prepare_complex
from boundry.core.types import ComplexSpec, parse_mutation_set
from boundry.ensembles.base import (
    EnsembleGenerator,
    TmolFastRelaxConfig,
)
from boundry.ensembles.tmol_fastrelax import TmolFastRelaxGenerator
from boundry.scoring.phase2 import (
    Phase2Config,
    _build_block_type_metadata,
    _map_pose_atoms_to_blocks,
    _score_function_for_pbt,
    score_phase2_ensemble,
    settle_pose_stack,
)
from boundry.scoring.restraints import CaPairRestraints


def _active_and_exterior_atom_masks(
    pose_stack,
    active_region: frozenset[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    bt_meta = _build_block_type_metadata(pose_stack.packed_block_types, pose_stack.device)
    atom_block_idx, _ = _map_pose_atoms_to_blocks(pose_stack, bt_meta)
    real_mask = atom_block_idx >= 0
    active_block_mask = torch.zeros(
        (pose_stack.max_n_blocks,), dtype=torch.bool, device=pose_stack.device
    )
    if active_region:
        active_block_mask[sorted(active_region)] = True
    is_active = real_mask & active_block_mask[atom_block_idx.clamp_min(0)]
    is_exterior = real_mask & ~is_active
    return is_active, is_exterior


def test_c_pre_generates_diverse_ensemble_with_zero_exterior_drift_and_cache_hit(
    mini_interface_pdb: Path,
    tmp_path: Path,
):
    prepared = prepare_complex(
        ComplexSpec(
            structure_path=mini_interface_pdb,
            paratope_chains=("H",),
            antigen_chains=("A",),
        )
    )
    device = torch.device("cpu")
    restricted_active = frozenset({1, 2, 3, 4})

    base_coords = torch.as_tensor(prepared.atom_array.coord, dtype=torch.float32)
    settled_ref = settle_pose_stack(
        prepared, base_coords, Phase2Config(max_min_iter=15), device
    )

    cfg = TmolFastRelaxConfig(
        mode="pre",
        num_frames=4,
        max_min_iter=15,
        settle_max_iter=15,
        seed=3,
    )
    gen = TmolFastRelaxGenerator(cfg)
    assert isinstance(gen, EnsembleGenerator)

    cache = EnsembleCache(tmp_path / "c_pre_cache")
    res = gen.generate(prepared, device, active_region=restricted_active, cache=cache)

    assert res.cache_hit is False
    assert res.cache_key is not None
    assert res.pose_stack.n_poses == 4
    assert res.active_region_indices == restricted_active
    assert res.phase2_override == {}
    assert len(res.frame_energies) == 4
    assert all(np.isfinite(e) for e in res.frame_energies)
    assert not res.pose_stack.coords.requires_grad

    # Exact zero drift outside active_region relative to settled_ref and across frames.
    is_active, is_exterior = _active_and_exterior_atom_masks(
        res.pose_stack, restricted_active
    )
    assert (
        float(
            (res.pose_stack.coords[:, is_exterior[0]] - settled_ref.coords[:, is_exterior[0]])
            .abs()
            .max()
            .item()
        )
        == 0.0
    )
    assert (
        float(
            (
                res.pose_stack.coords[:, is_exterior[0]]
                - res.pose_stack.coords[0:1, is_exterior[0]]
            )
            .abs()
            .max()
            .item()
        )
        == 0.0
    )

    # Non-zero inter-frame diversity and motion inside active_region.
    active_disp = (
        res.pose_stack.coords[:, is_active[0]] - settled_ref.coords[:, is_active[0]]
    ).abs()
    assert float(active_disp.max().item()) > 1e-4
    active_coords = res.pose_stack.coords[:, is_active[0], :]
    interframe_diffs = (active_coords.unsqueeze(1) - active_coords.unsqueeze(0)).abs()
    assert float(interframe_diffs.max().item()) > 1e-4

    # EnsembleCache warm hit on repeat.
    res_cached = gen.generate(prepared, device, active_region=restricted_active, cache=cache)
    assert res_cached.cache_hit is True
    assert res_cached.cache_key == res.cache_key
    assert res_cached.phase2_override == {}
    assert torch.equal(res_cached.pose_stack.coords, res.pose_stack.coords)
    assert res_cached.frame_energies == res.frame_energies

    # Default active_region=None + full Phase-2 scoring compatibility.
    res_default = gen.generate(prepared, device)
    assert res_default.pose_stack.n_poses == 4
    assert res_default.phase2_override == {}
    assert all(np.isfinite(e) for e in res_default.frame_energies)

    p2_results, p2_stats = score_phase2_ensemble(
        prepared=prepared,
        ensemble_pose_stack=res_default.pose_stack,
        mutation_sets=[parse_mutation_set("H:A3A"), parse_mutation_set("H:A3W")],
        config=Phase2Config(max_min_iter=15, seed=3),
        device=device,
    )
    assert len(p2_results) == 2
    assert p2_stats.wt_shell_evaluations == 1
    assert p2_stats.max_abs_exterior_drift == 0.0
    assert abs(p2_results[0].ddg_raw) < 1e-3
    assert np.isfinite(p2_results[1].ddg_raw)
    assert len(p2_results[1].per_frame_ddg) == 4


def test_c_post_returns_settled_replicas_and_phase2_override(
    mini_interface_pdb: Path,
    tmp_path: Path,
):
    prepared = prepare_complex(
        ComplexSpec(
            structure_path=mini_interface_pdb,
            paratope_chains=("H",),
            antigen_chains=("A",),
        )
    )
    device = torch.device("cpu")

    base_coords = torch.as_tensor(prepared.atom_array.coord, dtype=torch.float32)
    settled_ref = settle_pose_stack(
        prepared, base_coords, Phase2Config(max_min_iter=15), device
    )

    cfg = TmolFastRelaxConfig(
        mode="post",
        num_frames=3,
        perturbation_sigma_angstrom=0.20,
        fa_rep_ramp=(0.02, 0.25, 0.55, 1.0),
        settle_max_iter=15,
        seed=5,
    )
    gen = TmolFastRelaxGenerator(cfg)
    cache = EnsembleCache(tmp_path / "c_post_cache")

    res = gen.generate(prepared, device, cache=cache)
    assert res.cache_hit is False
    assert res.cache_key is not None
    assert res.pose_stack.n_poses == 3
    assert len(res.frame_energies) == 3
    assert all(np.isfinite(e) for e in res.frame_energies)
    assert torch.equal(res.pose_stack.coords, settled_ref.coords.expand(3, -1, -1))
    assert res.phase2_override["fa_rep_ramp"] == (0.02, 0.25, 0.55, 1.0)
    assert res.phase2_override["perturbation_sigma_angstrom"] == 0.20
    assert res.phase2_override["max_min_iter"] == cfg.max_min_iter

    # Cache hit preserves phase2_override.
    res_cached = gen.generate(prepared, device, cache=cache)
    assert res_cached.cache_hit is True
    assert res_cached.cache_key == res.cache_key
    assert res_cached.phase2_override == res.phase2_override
    assert torch.equal(res_cached.pose_stack.coords, res.pose_stack.coords)

    # Score H:A3A and bulky H:A3W through Phase 2 using C-post overrides.
    p2_cfg = Phase2Config(**res.phase2_override, seed=cfg.seed)
    p2_results, p2_stats = score_phase2_ensemble(
        prepared=prepared,
        ensemble_pose_stack=res.pose_stack,
        mutation_sets=[parse_mutation_set("H:A3A"), parse_mutation_set("H:A3W")],
        config=p2_cfg,
        device=device,
    )
    assert len(p2_results) == 2
    assert p2_stats.wt_shell_evaluations == 1
    assert p2_stats.max_abs_exterior_drift == 0.0

    null_res, bulky_res = p2_results
    assert np.isfinite(null_res.ddg_raw)
    assert abs(null_res.ddg_raw) < 1e-3
    assert np.isfinite(bulky_res.ddg_raw)
    assert len(bulky_res.per_frame_ddg) == 3
    assert bulky_res.ddg_std > 0.0


def test_c_pre_reproducible_for_same_seed(mini_interface_pdb: Path):
    prepared = prepare_complex(
        ComplexSpec(
            structure_path=mini_interface_pdb,
            paratope_chains=("H",),
            antigen_chains=("A",),
        )
    )
    device = torch.device("cpu")

    cfg = TmolFastRelaxConfig(
        mode="pre",
        num_frames=3,
        max_min_iter=15,
        settle_max_iter=15,
        seed=3,
    )
    res_a = TmolFastRelaxGenerator(cfg).generate(prepared, device)
    res_b = TmolFastRelaxGenerator(cfg).generate(prepared, device)

    max_coord_diff = float(
        (res_a.pose_stack.coords - res_b.pose_stack.coords).abs().max().item()
    )
    max_energy_diff = max(
        abs(e_a - e_b)
        for e_a, e_b in zip(res_a.frame_energies, res_b.frame_energies, strict=True)
    )
    assert max_coord_diff < 1e-5
    assert max_energy_diff < 1e-5

    # Different seed produces distinct ensemble coordinates.
    cfg_other = TmolFastRelaxConfig(
        mode="pre",
        num_frames=3,
        max_min_iter=15,
        settle_max_iter=15,
        seed=9,
    )
    res_other = TmolFastRelaxGenerator(cfg_other).generate(prepared, device)
    assert float((res_a.pose_stack.coords - res_other.pose_stack.coords).abs().max().item()) > 1e-4


def test_c_pre_anchors_restraints_restores_fa_rep_and_no_openmm_imports(
    mini_interface_pdb: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    prepared = prepare_complex(
        ComplexSpec(
            structure_path=mini_interface_pdb,
            paratope_chains=("H",),
            antigen_chains=("A",),
        )
    )
    device = torch.device("cpu")
    base_coords = torch.as_tensor(prepared.atom_array.coord, dtype=torch.float32)
    settled_ref = settle_pose_stack(
        prepared, base_coords, Phase2Config(max_min_iter=10), device
    )

    # Verify CaPairRestraints anchors to unperturbed settled_1 coordinates and fa_ljrep is restored.
    captured_ref_coords: list[torch.Tensor] = []
    orig_from_ref = CaPairRestraints.from_reference_coords

    def _spy_from_ref(*args, **kwargs):
        ref = kwargs["ref_coords"] if "ref_coords" in kwargs else args[0]
        captured_ref_coords.append(ref.detach().clone())
        return orig_from_ref(*args, **kwargs)

    import boundry.ensembles.tmol_fastrelax as fastrelax_mod

    created_sfxns: list[Any] = []

    def _spy_score_function_for_pbt(pbt, dev):
        sfxn = _score_function_for_pbt(pbt, dev)
        created_sfxns.append(sfxn)
        return sfxn

    monkeypatch.setattr(fastrelax_mod.CaPairRestraints, "from_reference_coords", _spy_from_ref)
    monkeypatch.setattr(fastrelax_mod, "_score_function_for_pbt", _spy_score_function_for_pbt)

    res_single = TmolFastRelaxGenerator(
        TmolFastRelaxConfig(
            mode="pre",
            num_frames=1,
            max_min_iter=5,
            settle_max_iter=10,
            seed=2,
        )
    ).generate(prepared, device)
    assert res_single.pose_stack.n_poses == 1
    assert len(captured_ref_coords) == 2
    assert torch.equal(captured_ref_coords[1], settled_ref.coords)

    expected_sfxn = _score_function_for_pbt(res_single.pose_stack.packed_block_types, device)
    expected_fa_rep = float(expected_sfxn.get_weight(tmol.ScoreType.fa_ljrep).item())
    assert len(created_sfxns) >= 1
    for sfxn in created_sfxns:
        assert float(sfxn.get_weight(tmol.ScoreType.fa_ljrep).item()) == pytest.approx(
            expected_fa_rep, abs=1e-7
        )

    # Verify chunked execution (batch_size=2 with num_frames=3) matches unchunked execution.
    chunk_cfg = TmolFastRelaxConfig(
        mode="pre", num_frames=3, max_min_iter=5, settle_max_iter=10, seed=6
    )
    res_unchunked = TmolFastRelaxGenerator(chunk_cfg).generate(prepared, device)
    monkeypatch.setattr(fastrelax_mod, "_resolve_batch_size", lambda **kwargs: 2)
    res_chunked = TmolFastRelaxGenerator(chunk_cfg).generate(prepared, device)
    assert torch.allclose(res_chunked.pose_stack.coords, res_unchunked.pose_stack.coords, atol=1e-5)
    assert res_chunked.frame_energies == pytest.approx(res_unchunked.frame_energies, abs=1e-5)

    # Verify fa_ljrep weight is restored even if minimization raises mid-ramp.
    def _failing_min(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(fastrelax_mod, "_minimize_pose_stack_restrained", _failing_min)
    with pytest.raises(RuntimeError, match="boom"):
        TmolFastRelaxGenerator(
            TmolFastRelaxConfig(mode="pre", num_frames=1, max_min_iter=5, settle_max_iter=10, seed=2)
        ).generate(prepared, device)
    assert float(created_sfxns[-1].get_weight(tmol.ScoreType.fa_ljrep).item()) == pytest.approx(
        expected_fa_rep, abs=1e-7
    )
    monkeypatch.undo()

    # Empty active_region preserves settled_ref with exact 0.0 drift.
    res_empty = TmolFastRelaxGenerator(
        TmolFastRelaxConfig(mode="pre", num_frames=2, max_min_iter=5, settle_max_iter=10, seed=4)
    ).generate(prepared, device, active_region=frozenset())
    assert res_empty.pose_stack.n_poses == 2
    assert torch.equal(res_empty.pose_stack.coords, settled_ref.coords.expand(2, -1, -1))
    assert all(np.isfinite(e) for e in res_empty.frame_energies)

    # Verify tmol_fastrelax module never imports optional openmm/pdbfixer dependencies.
    module_path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "boundry"
        / "ensembles"
        / "tmol_fastrelax.py"
    )
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])
    assert "openmm" not in imported_roots
    assert "pdbfixer" not in imported_roots
