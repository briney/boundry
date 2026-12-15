from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace

import boundry.scoring as scoring_pkg
import pytest
import torch
from boundry.core.errors import (
    InterfaceChainBreakError,
    InterfaceHetatmError,
    ValidationError,
    WildTypeMismatchError,
)
from boundry.core.prep import prepare_complex
from boundry.core.types import (
    AA_1TO3,
    ComplexSpec,
    HetatmPolicy,
    parse_mutation_set,
)
from boundry.scoring.phase2 import (
    Phase2Config,
    Phase2Stats,
    _coerce_device,
    build_pose_stack_from_prepared,
    score_phase2_ensemble,
)

_EXPECTED_INTRA_ONLY_TERMS = (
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
)

_EXPECTED_INTER_PARTNER_TERMS = (
    "fa_ljatr",
    "fa_ljrep",
    "fa_lk",
    "fa_elec",
    "hbond",
    "lk_ball_iso",
    "lk_ball",
    "lk_bridge",
    "lk_bridge_uncpl",
)


def _prepare_mini_complex(pdb_path: Path, hetatm_policy: HetatmPolicy = HetatmPolicy.STRICT):
    return prepare_complex(
        ComplexSpec(
            structure_path=pdb_path,
            paratope_chains=("H",),
            antigen_chains=("A",),
        ),
        hetatm_policy=hetatm_policy,
    )


def _two_frame_coords(prepared, *, seed: int = 123) -> torch.Tensor:
    base = torch.as_tensor(prepared.atom_array.coord, dtype=torch.float32)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    jitter = 0.03 * torch.randn(base.shape, generator=gen, dtype=torch.float32)
    return torch.stack([base, base + jitter], dim=0)


def test_null_mutation_zero_ddg_and_zero_exterior_drift(mini_interface_pdb: Path):
    prepared = _prepare_mini_complex(mini_interface_pdb)
    coords = _two_frame_coords(prepared)
    device = torch.device("cpu")
    pose_stack = build_pose_stack_from_prepared(prepared, coords, device)

    results, stats = score_phase2_ensemble(
        prepared=prepared,
        ensemble_pose_stack=pose_stack,
        mutation_sets=[parse_mutation_set("H:A3A")],
        config=Phase2Config(max_min_iter=50),
        device=device,
    )

    assert len(results) == 1
    assert isinstance(stats, Phase2Stats)
    assert stats.wt_shell_evaluations == 1
    assert stats.max_abs_exterior_drift == 0.0

    res = results[0]
    assert res.ddg_gam is None
    assert len(res.per_frame_ddg) == 2
    assert abs(res.ddg_raw) < 1e-4
    assert abs(res.ddg_stability_raw) < 1e-4
    assert all(abs(frame_val) < 1e-4 for frame_val in res.per_frame_ddg)
    assert abs(res.ddg_std) < 1e-4
    assert abs(res.ddg_sem) < 1e-4
    assert abs(res.ddg_median) < 1e-4


def test_dual_interface_and_stability_term_separation(mini_interface_pdb: Path):
    prepared = _prepare_mini_complex(mini_interface_pdb)
    coords = torch.as_tensor(prepared.atom_array.coord, dtype=torch.float32)
    device = torch.device("cpu")
    pose_stack = build_pose_stack_from_prepared(prepared, coords, device)

    results, stats = score_phase2_ensemble(
        prepared=prepared,
        ensemble_pose_stack=pose_stack,
        mutation_sets=[parse_mutation_set("H:A3W")],
        config=Phase2Config(max_min_iter=80),
        device=device,
    )

    assert len(results) == 1
    assert stats.wt_shell_evaluations == 1
    assert stats.max_abs_exterior_drift == 0.0

    res = results[0]
    assert res.ddg_gam is None
    assert len(res.per_frame_ddg) == 1
    assert res.ddg_std == 0.0
    assert res.ddg_sem == 0.0
    assert res.ddg_median == pytest.approx(res.ddg_raw, abs=1e-12)

    assert "constraint" not in res.per_term_interface_deltas
    assert "constraint" not in res.per_term_stability_deltas

    for term_name in _EXPECTED_INTRA_ONLY_TERMS:
        assert term_name not in res.per_term_interface_deltas
        assert term_name in res.per_term_stability_deltas

    for term_name in _EXPECTED_INTER_PARTNER_TERMS:
        assert term_name in res.per_term_interface_deltas
        assert term_name in res.per_term_stability_deltas

    # ALA -> TRP introduces steric/rotameric/bonded monomer changes and new interface contacts.
    assert abs(res.per_term_stability_deltas["dunbrack_rot"]) > 1e-4
    assert abs(res.per_term_stability_deltas["cart_lengths"]) > 1e-4
    assert abs(res.per_term_stability_deltas["ref"]) > 1e-4
    assert abs(res.per_term_interface_deltas["fa_ljatr"]) > 1e-2

    assert sum(res.per_term_interface_deltas.values()) == pytest.approx(res.ddg_raw, abs=1e-4)
    assert sum(res.per_term_stability_deltas.values()) == pytest.approx(
        res.ddg_stability_raw, abs=1e-4
    )


def test_shared_shell_runs_wt_branch_once_across_all_19_substitutions(
    mini_interface_pdb: Path,
):
    prepared = _prepare_mini_complex(mini_interface_pdb)
    coords = torch.as_tensor(prepared.atom_array.coord, dtype=torch.float32)
    device = torch.device("cpu")
    pose_stack = build_pose_stack_from_prepared(prepared, coords, device)

    mutation_sets = [
        parse_mutation_set(f"H:A3{aa}")
        for aa in sorted(AA_1TO3)
        if aa != "A"
    ]
    assert len(mutation_sets) == 19

    results, stats = score_phase2_ensemble(
        prepared=prepared,
        ensemble_pose_stack=pose_stack,
        mutation_sets=mutation_sets,
        config=Phase2Config(max_min_iter=30),
        device=device,
    )

    assert stats.wt_shell_evaluations == 1
    assert stats.max_abs_exterior_drift == 0.0
    assert len(results) == 19
    assert [res.mutation_set for res in results] == mutation_sets


def test_chunked_posestack_matches_unchunked_exactly(mini_interface_pdb: Path):
    prepared = _prepare_mini_complex(mini_interface_pdb)
    coords = _two_frame_coords(prepared)
    device = torch.device("cpu")
    pose_stack = build_pose_stack_from_prepared(prepared, coords, device)

    # Heterogeneous mutants (GLY has fewer atoms than ALA; TRP has more) in the same batch.
    mutation_sets = [parse_mutation_set("H:A3G"), parse_mutation_set("H:A3W")]
    base_cfg = Phase2Config(max_min_iter=60, seed=7)

    results_chunk2, stats_chunk2 = score_phase2_ensemble(
        prepared=prepared,
        ensemble_pose_stack=pose_stack,
        mutation_sets=mutation_sets,
        config=dataclasses.replace(base_cfg, max_poses_per_batch=2),
        device=device,
    )
    results_chunk3, stats_chunk3 = score_phase2_ensemble(
        prepared=prepared,
        ensemble_pose_stack=pose_stack,
        mutation_sets=mutation_sets,
        config=dataclasses.replace(base_cfg, max_poses_per_batch=3),
        device=device,
    )
    results_unchunked, stats_unchunked = score_phase2_ensemble(
        prepared=prepared,
        ensemble_pose_stack=pose_stack,
        mutation_sets=mutation_sets,
        config=dataclasses.replace(base_cfg, max_poses_per_batch=64),
        device=device,
    )

    assert stats_chunk2.wt_shell_evaluations == 1
    assert stats_chunk3.wt_shell_evaluations == 1
    assert stats_unchunked.wt_shell_evaluations == 1
    assert stats_chunk2.max_abs_exterior_drift == 0.0
    assert stats_chunk3.max_abs_exterior_drift == 0.0
    assert stats_unchunked.max_abs_exterior_drift == 0.0

    for chunk_results in (results_chunk2, results_chunk3):
        assert len(chunk_results) == len(results_unchunked)
        for chunk_res, full_res in zip(chunk_results, results_unchunked, strict=True):
            assert chunk_res.mutation_set == full_res.mutation_set
            assert chunk_res.ddg_raw == pytest.approx(full_res.ddg_raw, abs=1e-5)
            assert chunk_res.ddg_stability_raw == pytest.approx(
                full_res.ddg_stability_raw, abs=1e-5
            )
            assert chunk_res.per_frame_ddg == pytest.approx(
                full_res.per_frame_ddg, abs=1e-5
            )
            assert set(chunk_res.per_term_interface_deltas) == set(
                full_res.per_term_interface_deltas
            )
            for term, val in full_res.per_term_interface_deltas.items():
                assert chunk_res.per_term_interface_deltas[term] == pytest.approx(val, abs=1e-5)
            assert set(chunk_res.per_term_stability_deltas) == set(
                full_res.per_term_stability_deltas
            )
            for term, val in full_res.per_term_stability_deltas.items():
                assert chunk_res.per_term_stability_deltas[term] == pytest.approx(val, abs=1e-5)


def test_interleaved_distinct_shells_multi_site_and_empty_inputs(mini_interface_pdb: Path):
    prepared = _prepare_mini_complex(mini_interface_pdb)
    coords = torch.as_tensor(prepared.atom_array.coord, dtype=torch.float32)
    device = torch.device("cpu")
    pose_stack = build_pose_stack_from_prepared(prepared, coords, device)

    empty_res, empty_stats = score_phase2_ensemble(
        prepared=prepared,
        ensemble_pose_stack=pose_stack,
        mutation_sets=[],
        config=Phase2Config(),
        device=device,
    )
    assert empty_res == []
    assert empty_stats == Phase2Stats(wt_shell_evaluations=0, max_abs_exterior_drift=0.0)

    # Interleave H:3, distal A:8, a multi-site mutation, and a duplicate H:A3W entry.
    m_h3w = parse_mutation_set("H:A3W")
    m_a8y = parse_mutation_set("A:A8Y")
    m_double = parse_mutation_set("H:A3Y,A:L3A")
    ordered_sets = [m_h3w, m_a8y, m_double, m_h3w]

    results, stats = score_phase2_ensemble(
        prepared=prepared,
        ensemble_pose_stack=pose_stack,
        mutation_sets=ordered_sets,
        config=Phase2Config(max_min_iter=20),
        device=device,
    )

    assert [r.mutation_set for r in results] == ordered_sets
    # Expect at least 2 distinct shells (H:3 site vs distal A:8 site; multi-site may form a 3rd)
    assert stats.wt_shell_evaluations >= 2
    assert stats.max_abs_exterior_drift == 0.0
    assert results[0].ddg_raw == pytest.approx(results[3].ddg_raw, abs=1e-6)


def test_preserved_interface_hetatm_nag_scores_cleanly(mini_interface_with_hetatm_pdb: Path):
    with pytest.raises(InterfaceHetatmError):
        _prepare_mini_complex(mini_interface_with_hetatm_pdb, hetatm_policy=HetatmPolicy.STRICT)

    prepared = _prepare_mini_complex(
        mini_interface_with_hetatm_pdb, hetatm_policy=HetatmPolicy.PRESERVE
    )
    assert not bool(prepared.is_polymer.all())
    assert prepared.block_types[-1] == "NAG"

    coords = torch.as_tensor(prepared.atom_array.coord, dtype=torch.float32)
    device = torch.device("cpu")
    pose_stack = build_pose_stack_from_prepared(prepared, coords, device)

    results, stats = score_phase2_ensemble(
        prepared=prepared,
        ensemble_pose_stack=pose_stack,
        mutation_sets=[parse_mutation_set("H:A3W")],
        config=Phase2Config(max_min_iter=30),
        device=device,
    )

    assert len(results) == 1
    assert stats.wt_shell_evaluations == 1
    assert stats.max_abs_exterior_drift == 0.0
    res = results[0]
    assert sum(res.per_term_interface_deltas.values()) == pytest.approx(res.ddg_raw, abs=1e-4)
    assert sum(res.per_term_stability_deltas.values()) == pytest.approx(
        res.ddg_stability_raw, abs=1e-4
    )
    assert "gen_torsions" in res.per_term_stability_deltas
    assert "gen_torsions" not in res.per_term_interface_deltas


def test_chain_break_enforcement_and_validation_errors(mini_interface_pdb: Path, tmp_path: Path):
    assert scoring_pkg.Phase2Config is Phase2Config
    assert scoring_pkg.Phase2Stats is Phase2Stats
    assert scoring_pkg.build_pose_stack_from_prepared is build_pose_stack_from_prepared
    assert scoring_pkg.score_phase2_ensemble is score_phase2_ensemble

    prepared = _prepare_mini_complex(mini_interface_pdb)
    coords = torch.as_tensor(prepared.atom_array.coord, dtype=torch.float32)
    device = torch.device("cpu")
    pose_stack = build_pose_stack_from_prepared(prepared, coords, device)

    with pytest.raises(WildTypeMismatchError):
        score_phase2_ensemble(
            prepared,
            pose_stack,
            [parse_mutation_set("H:W3A")],
            Phase2Config(max_min_iter=5),
            device,
        )

    with pytest.raises(ValidationError):
        score_phase2_ensemble(
            prepared,
            pose_stack,
            [parse_mutation_set("H:A3XYZ")],
            Phase2Config(max_min_iter=5),
            device,
        )

    with pytest.raises((ValueError, TypeError)):
        Phase2Config(shell_radius=0.0)
    with pytest.raises((ValueError, TypeError)):
        Phase2Config(max_min_iter=-1)
    with pytest.raises((ValueError, TypeError)):
        Phase2Config(max_poses_per_batch=0)
    with pytest.raises(ValueError):
        build_pose_stack_from_prepared(prepared, coords[:-1], device)
    with pytest.raises(ValueError):
        bad = coords.clone()
        bad[0, 0] = float("nan")
        build_pose_stack_from_prepared(prepared, bad, device)

    # Create a PDB copy with a chain break (shift residues H:4..8 by 10 A? Better: delete H:4!)
    pdb_text = mini_interface_pdb.read_text()
    broken_lines = [
        line for line in pdb_text.splitlines() if not line[17:27].startswith("ASP H   4")
    ]
    broken_pdb = tmp_path / "broken.pdb"
    broken_pdb.write_text("\n".join(broken_lines) + "\n")
    broken_prep = _prepare_mini_complex(broken_pdb)
    assert len(broken_prep.chain_break_after_indices) > 0
    broken_coords = torch.as_tensor(broken_prep.atom_array.coord, dtype=torch.float32)
    broken_ps = build_pose_stack_from_prepared(broken_prep, broken_coords, device)

    with pytest.raises(InterfaceChainBreakError):
        score_phase2_ensemble(
            broken_prep,
            broken_ps,
            [parse_mutation_set("H:A3W")],
            Phase2Config(max_min_iter=10),
            device,
        )

    res_allowed, _ = score_phase2_ensemble(
        broken_prep,
        broken_ps,
        [parse_mutation_set("H:A3W")],
        Phase2Config(max_min_iter=10),
        device,
        allow_interface_breaks=True,
    )
    assert len(res_allowed) == 1


def test_coerce_device_resolves_unindexed_cuda_to_current_device(
    mini_interface_pdb: Path, monkeypatch
):
    prepared = _prepare_mini_complex(mini_interface_pdb)
    coords = torch.as_tensor(prepared.atom_array.coord, dtype=torch.float32)
    cpu_ps = build_pose_stack_from_prepared(prepared, coords, torch.device("cpu"))

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        _coerce_device("cuda")
    with pytest.raises(RuntimeError, match="CUDA"):
        _coerce_device(torch.device("cuda"))

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    assert _coerce_device("cuda") == torch.device("cuda", 0)
    assert _coerce_device(torch.device("cuda")) == torch.device("cuda", 0)
    assert _coerce_device(torch.device("cuda:1")) == torch.device("cuda", 1)

    mock_gpu_ps = SimpleNamespace(
        device=torch.device("cuda", 0),
        n_poses=1,
        max_n_blocks=len(prepared.numbering_map),
        packed_block_types=cpu_ps.packed_block_types,
    )
    for req_device in ("cuda", torch.device("cuda"), torch.device("cuda", 0)):
        results, stats = score_phase2_ensemble(
            prepared=prepared,
            ensemble_pose_stack=mock_gpu_ps,
            mutation_sets=[],
            config=Phase2Config(),
            device=req_device,  # type: ignore[arg-type]
        )
        assert results == []
        assert stats == Phase2Stats(wt_shell_evaluations=0, max_abs_exterior_drift=0.0)

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    assert _coerce_device("cuda") == torch.device("cuda", 2)


def test_preserved_hetatm_with_geometric_polymer_chain_break_builds_pose_stack(
    mini_interface_with_hetatm_pdb: Path, tmp_path: Path
):
    # Create a consecutive-numbering polymer chain break (> 2.4 A between H:3 and H:4)
    # while keeping the interface NAG A:301 HETATM.
    base_prep = _prepare_mini_complex(
        mini_interface_with_hetatm_pdb, hetatm_policy=HetatmPolicy.PRESERVE
    )
    shifted_coords = base_prep.atom_array.coord.copy()
    mask_h_tail = (base_prep.atom_array.chain_id == "H") & (
        base_prep.atom_array.res_id >= 4
    )
    shifted_coords[mask_h_tail, 0] += 5.0

    broken_het_pdb = tmp_path / "broken_hetatm.pdb"
    base_prep.numbering_map.write_pdb(base_prep.atom_array, shifted_coords, broken_het_pdb)

    broken_het_prep = _prepare_mini_complex(
        broken_het_pdb, hetatm_policy=HetatmPolicy.PRESERVE
    )
    assert not bool(broken_het_prep.is_polymer.all())
    assert len(broken_het_prep.chain_break_after_indices) > 0

    device = torch.device("cpu")
    coords = torch.as_tensor(broken_het_prep.atom_array.coord, dtype=torch.float32)
    pose_stack = build_pose_stack_from_prepared(broken_het_prep, coords, device)
    assert pose_stack.n_poses == 1

    with pytest.raises(InterfaceChainBreakError):
        score_phase2_ensemble(
            broken_het_prep,
            pose_stack,
            [parse_mutation_set("H:A3W")],
            Phase2Config(max_min_iter=10),
            device,
        )

    results, stats = score_phase2_ensemble(
        broken_het_prep,
        pose_stack,
        [parse_mutation_set("H:A3W")],
        Phase2Config(max_min_iter=10),
        device,
        allow_interface_breaks=True,
    )
    assert len(results) == 1
    assert stats.max_abs_exterior_drift == 0.0

