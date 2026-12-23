from __future__ import annotations

import dataclasses
import inspect
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import biotite.structure as struc
import numpy as np
import pytest
import tmol
import torch

import boundry.scoring as scoring_pkg
from boundry.core.cache import EnsembleCache
from boundry.core.errors import (
    InterfaceChainBreakError,
    InterfaceHetatmError,
    ValidationError,
    WildTypeMismatchError,
)
from boundry.core.numbering import NumberingMap
from boundry.core.prep import prepare_complex
from boundry.core.types import (
    AA_1TO3,
    ComplexSpec,
    CovalentLink,
    HetatmPolicy,
    parse_mutation_set,
)
from boundry.scoring.phase2 import (
    _INTRA_ONLY_SCORE_TYPES,
    _PARAM_DB_BY_CHEMDB_ID,
    _PARAM_DB_BY_PBT_ID,
    _POSE_BUILD_CONTEXT_BY_PREPARED,
    Phase2Config,
    Phase2Stats,
    _build_block_type_metadata,
    _coerce_device,
    _get_or_build_pose_context,
    _map_pose_atoms_to_blocks,
    _resolve_shell_groups_for_ensemble,
    build_pose_stack_from_prepared,
    score_phase2_ensemble,
    settle_pose_stack,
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

    assert sum(res.per_term_interface_deltas.values()) == pytest.approx(res.ddg_raw, abs=1e-10)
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
    assert sum(res.per_term_interface_deltas.values()) == pytest.approx(res.ddg_raw, abs=1e-10)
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
            device=req_device,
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


def test_biotite_monkeypatch_preserves_numbering_prep_and_posestack(
    mini_interface_pdb: Path,
    mini_interface_with_hetatm_pdb: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    orig_get_residue_starts = struc.get_residue_starts

    def _no_extra_categories(atom_array, add_exclusive_stop=False):
        return orig_get_residue_starts(atom_array, add_exclusive_stop=add_exclusive_stop)

    monkeypatch.setattr(struc, "get_residue_starts", _no_extra_categories)
    monkeypatch.setattr(struc.residues, "get_residue_starts", _no_extra_categories)

    # NumberingMap.from_atom_array works even when Biotite get_residue_starts lacks extra_categories.
    split_arr = struc.array(
        [
            struc.Atom([0.0, 0.0, 0.0], chain_id="H", res_id=1, ins_code="", res_name="ALA", atom_name="CA", element="C"),
            struc.Atom([3.8, 0.0, 0.0], chain_id="H", res_id=1, ins_code="", res_name="GLY", atom_name="CA", element="C"),
        ]
    )
    with pytest.raises(ValidationError, match="Duplicate residue identifier"):
        NumberingMap.from_atom_array(split_arr)

    device = torch.device("cpu")
    prepared_poly = _prepare_mini_complex(mini_interface_pdb)
    coords_poly = torch.as_tensor(prepared_poly.atom_array.coord, dtype=torch.float32)
    ps_poly = build_pose_stack_from_prepared(prepared_poly, coords_poly, device)
    assert ps_poly.n_poses == 1

    # Re-apply monkeypatch before testing ligand-prep path as well.
    monkeypatch.setattr(struc, "get_residue_starts", _no_extra_categories)
    monkeypatch.setattr(struc.residues, "get_residue_starts", _no_extra_categories)

    prepared_het = _prepare_mini_complex(
        mini_interface_with_hetatm_pdb, hetatm_policy=HetatmPolicy.PRESERVE
    )
    coords_het = torch.as_tensor(prepared_het.atom_array.coord, dtype=torch.float32)
    ps_het = build_pose_stack_from_prepared(prepared_het, coords_het, device)
    assert ps_het.n_poses == 1
    assert "extra_categories" in inspect.signature(struc.get_residue_starts).parameters
    assert "extra_categories" in inspect.signature(struc.residues.get_residue_starts).parameters

    # Verify sym_id parity is preserved on restored get_residue_starts.
    sym_arr = split_arr.copy()
    sym_arr.res_name[:] = "ALA"
    sym_arr.set_annotation("sym_id", np.array([0, 1], dtype=int))
    assert struc.get_residue_starts(sym_arr).tolist() == [0, 1]


def test_disulfide_and_nonpackable_mutation_targets_raise_validation_error(
    mini_interface_pdb: Path,
    mini_interface_with_hetatm_pdb: Path,
    tmp_path: Path,
):
    dslf_pdb = tmp_path / "disulfide.pdb"
    dslf_pdb.write_text(
        """\
ATOM      1  N   CYS H   1       0.000   0.000   0.000  1.00  0.00           N  
ATOM      2  CA  CYS H   1       1.458   0.000   0.000  1.00  0.00           C  
ATOM      3  C   CYS H   1       2.009   1.420   0.000  1.00  0.00           C  
ATOM      4  O   CYS H   1       1.540   2.278  -0.748  1.00  0.00           O  
ATOM      5  CB  CYS H   1       1.980  -0.754  -1.207  1.00  0.00           C  
ATOM      6  SG  CYS H   1       1.800   0.000  -2.800  1.00  0.00           S  
ATOM      7  N   ALA H   2       3.007   1.662   0.843  1.00  0.00           N  
ATOM      8  CA  ALA H   2       3.624   2.980   0.942  1.00  0.00           C  
ATOM      9  C   ALA H   2       5.143   2.875   0.976  1.00  0.00           C  
ATOM     10  O   ALA H   2       5.702   2.041   1.688  1.00  0.00           O  
ATOM     11  CB  ALA H   2       3.115   3.717   2.182  1.00  0.00           C  
ATOM     12  N   CYS A   1       1.800   3.000  -5.000  1.00  0.00           N  
ATOM     13  CA  CYS A   1       1.800   1.542  -5.000  1.00  0.00           C  
ATOM     14  C   CYS A   1       3.220   1.000  -5.000  1.00  0.00           C  
ATOM     15  O   CYS A   1       4.078   1.469  -4.252  1.00  0.00           O  
ATOM     16  CB  CYS A   1       1.800   0.754  -3.793  1.00  0.00           C  
ATOM     17  SG  CYS A   1       1.800   1.900  -2.200  1.00  0.00           S  
END
"""
    )
    dslf_prep = _prepare_mini_complex(dslf_pdb)
    assert CovalentLink(0, "SG", 2, "SG", "disulfide") in dslf_prep.covalent_links
    device = torch.device("cpu")
    dslf_ps = build_pose_stack_from_prepared(
        dslf_prep,
        torch.as_tensor(dslf_prep.atom_array.coord, dtype=torch.float32),
        device,
    )

    for bad_dslf in ("H:C1A", "H:C1W"):
        with pytest.raises(ValidationError) as exc_info:
            score_phase2_ensemble(
                dslf_prep,
                dslf_ps,
                [parse_mutation_set(bad_dslf)],
                Phase2Config(max_min_iter=5),
                device,
            )
        assert exc_info.value.exit_code == 3
        assert "disulfide" in exc_info.value.message.lower()
        assert exc_info.value.hint != ""

    wt_dslf_res, _ = score_phase2_ensemble(
        dslf_prep,
        dslf_ps,
        [parse_mutation_set("H:C1C")],
        Phase2Config(max_min_iter=2),
        device,
    )
    assert abs(wt_dslf_res[0].ddg_raw) < 1e-4

    prepared = _prepare_mini_complex(mini_interface_pdb)
    ps = build_pose_stack_from_prepared(
        prepared,
        torch.as_tensor(prepared.atom_array.coord, dtype=torch.float32),
        device,
    )
    for non_packable in ("H:A3HOH", "H:A3VRT", "H:A3AIB", "H:A3DAL", "H:A3XYZ"):
        with pytest.raises(ValidationError) as np_exc:
            score_phase2_ensemble(
                prepared,
                ps,
                [parse_mutation_set(non_packable)],
                Phase2Config(max_min_iter=5),
                device,
            )
        assert np_exc.value.exit_code == 3
        assert np_exc.value.hint != ""

    het_prep = _prepare_mini_complex(
        mini_interface_with_hetatm_pdb, hetatm_policy=HetatmPolicy.PRESERVE
    )
    het_ps = build_pose_stack_from_prepared(
        het_prep,
        torch.as_tensor(het_prep.atom_array.coord, dtype=torch.float32),
        device,
    )
    with pytest.raises(ValidationError) as het_mut_exc:
        score_phase2_ensemble(
            het_prep,
            het_ps,
            [parse_mutation_set("A:NAG301ALA")],
            Phase2Config(max_min_iter=5),
            device,
        )
    assert het_mut_exc.value.exit_code == 3


def test_unbound_rigid_translation_matches_separate_chain_posestacks(
    mini_interface_pdb: Path,
):
    prepared = _prepare_mini_complex(mini_interface_pdb)
    device = torch.device("cpu")
    coords = torch.as_tensor(prepared.atom_array.coord, dtype=torch.float32)
    complex_ps = build_pose_stack_from_prepared(prepared, coords, device)

    sfxn = tmol.beta2016_score_function(device=device)
    wpsm = sfxn.render_whole_pose_scoring_module(complex_ps, cuda_graph=False)
    if hasattr(wpsm, "_cpu_pair_shards"):
        wpsm._cpu_pair_shards = 0

    bt_meta = _build_block_type_metadata(complex_ps.packed_block_types, device)
    atom_block_idx, _ = _map_pose_atoms_to_blocks(complex_ps, bt_meta)
    ag_mask = torch.zeros((complex_ps.max_n_blocks,), dtype=torch.bool, device=device)
    ag_mask[sorted(prepared.antigen_block_indices)] = True
    ag_atom_mask = (atom_block_idx >= 0) & ag_mask[atom_block_idx.clamp_min(0)]

    shift = Phase2Config().unbound_translation_angstrom
    unbound_coords_f64 = complex_ps.coords.detach().to(dtype=torch.float64).clone()
    unbound_coords_f64[:, :, 0] = torch.where(
        ag_atom_mask,
        unbound_coords_f64[:, :, 0] + shift,
        unbound_coords_f64[:, :, 0],
    )
    e_shifted = wpsm(unbound_coords_f64, sum_terms=False, apply_weights=True).detach()[:, 0]

    h_arr = prepared.atom_array[prepared.atom_array.chain_id == "H"].copy()
    a_arr = prepared.atom_array[prepared.atom_array.chain_id == "A"].copy()
    ps_h = tmol.pose_stack_from_atom_array(h_arr, optimize_hydrogens=False, device=device)
    ps_a = tmol.pose_stack_from_atom_array(a_arr, optimize_hydrogens=False, device=device)

    e_h = (
        sfxn.render_whole_pose_scoring_module(ps_h, cuda_graph=False)(
            ps_h.coords.detach().to(dtype=torch.float64),
            sum_terms=False,
            apply_weights=True,
        )
        .detach()[:, 0]
    )
    e_a = (
        sfxn.render_whole_pose_scoring_module(ps_a, cuda_graph=False)(
            ps_a.coords.detach().to(dtype=torch.float64),
            sum_terms=False,
            apply_weights=True,
        )
        .detach()[:, 0]
    )

    score_names = [st.name for st in sfxn.all_score_types()]
    active_idx = [i for i, name in enumerate(score_names) if name != "constraint"]
    e_separate = e_h + e_a

    assert float(e_shifted[active_idx].sum().item()) == pytest.approx(
        float(e_separate[active_idx].sum().item()),
        abs=1e-6,
    )
    for idx in active_idx:
        assert float(e_shifted[idx].item()) == pytest.approx(
            float(e_separate[idx].item()),
            abs=1e-6,
        )


def test_explicit_restraint_exclusion_in_final_scoring(mini_interface_pdb: Path):
    prepared = _prepare_mini_complex(mini_interface_pdb)
    coords = _two_frame_coords(prepared)
    device = torch.device("cpu")
    pose_stack = build_pose_stack_from_prepared(prepared, coords, device)
    mut_sets = [parse_mutation_set("H:A3W"), parse_mutation_set("A:A8Y")]

    res_heavy_restraint, _ = score_phase2_ensemble(
        prepared=prepared,
        ensemble_pose_stack=pose_stack,
        mutation_sets=mut_sets,
        config=Phase2Config(max_min_iter=0, restraint_weight=100.0, seed=11),
        device=device,
    )
    res_zero_restraint, _ = score_phase2_ensemble(
        prepared=prepared,
        ensemble_pose_stack=pose_stack,
        mutation_sets=mut_sets,
        config=Phase2Config(max_min_iter=0, restraint_weight=0.0, seed=11),
        device=device,
    )

    assert len(res_heavy_restraint) == len(res_zero_restraint) == 2
    for r_heavy, r_zero in zip(res_heavy_restraint, res_zero_restraint, strict=True):
        assert r_heavy.ddg_raw == pytest.approx(r_zero.ddg_raw, abs=1e-6)
        assert r_heavy.ddg_stability_raw == pytest.approx(
            r_zero.ddg_stability_raw, abs=1e-6
        )
        assert r_heavy.per_frame_ddg == pytest.approx(r_zero.per_frame_ddg, abs=1e-6)


def test_recursive_packer_chunking_over_25_poses(mini_interface_pdb: Path):
    prepared = _prepare_mini_complex(mini_interface_pdb)
    coords = _two_frame_coords(prepared)
    device = torch.device("cpu")
    pose_stack = build_pose_stack_from_prepared(prepared, coords, device)

    # 2 frames x 14 mutants = 28 poses (>25 native packer chunk limit) sharing H:3 shell.
    mut_sets = [parse_mutation_set(f"H:A3{aa}") for aa in "ACDEFGHIKLMNPQ"]
    assert len(mut_sets) * pose_stack.n_poses == 28

    results_64, stats_64 = score_phase2_ensemble(
        prepared=prepared,
        ensemble_pose_stack=pose_stack,
        mutation_sets=mut_sets,
        config=Phase2Config(max_min_iter=5, max_poses_per_batch=64, seed=7),
        device=device,
    )
    results_10, stats_10 = score_phase2_ensemble(
        prepared=prepared,
        ensemble_pose_stack=pose_stack,
        mutation_sets=mut_sets,
        config=Phase2Config(max_min_iter=5, max_poses_per_batch=10, seed=7),
        device=device,
    )

    assert stats_64.wt_shell_evaluations == 1
    assert stats_10.wt_shell_evaluations == 1
    assert stats_64.max_abs_exterior_drift == 0.0
    assert stats_10.max_abs_exterior_drift == 0.0
    for r64, r10 in zip(results_64, results_10, strict=True):
        assert r64.mutation_set == r10.mutation_set
        assert r64.ddg_raw == pytest.approx(r10.ddg_raw, abs=1e-5)
        assert r64.ddg_stability_raw == pytest.approx(r10.ddg_stability_raw, abs=1e-5)
        assert sum(r64.per_term_interface_deltas.values()) == pytest.approx(
            r64.ddg_raw, abs=1e-10
        )
        assert not set(r64.per_term_interface_deltas) & _INTRA_ONLY_SCORE_TYPES


def test_settle_pose_stack_handles_single_and_multiframe_coords(mini_interface_pdb: Path):
    prepared = _prepare_mini_complex(mini_interface_pdb)
    device = torch.device("cpu")
    coords_2d = torch.as_tensor(prepared.atom_array.coord, dtype=torch.float32)
    coords_3d_2frames = _two_frame_coords(prepared, seed=19)
    cfg = Phase2Config(max_min_iter=15)

    settled_1 = settle_pose_stack(prepared, coords_2d, cfg, device)
    settled_2 = settle_pose_stack(prepared, coords_3d_2frames, cfg, device)

    assert settled_1.n_poses == 1
    assert settled_2.n_poses == 2
    assert settled_1.max_n_blocks == len(prepared.numbering_map)
    assert settled_2.max_n_blocks == len(prepared.numbering_map)
    assert torch.equal(
        settled_2.block_type_ind64[0], settled_2.block_type_ind64[1]
    )

    sfxn = tmol.beta2016_score_function(device=device)
    wpsm_1 = sfxn.render_whole_pose_scoring_module(settled_1, cuda_graph=False)
    wpsm_2 = sfxn.render_whole_pose_scoring_module(settled_2, cuda_graph=False)
    e1 = wpsm_1(settled_1.coords.detach().to(torch.float64)).detach()
    e2 = wpsm_2(settled_2.coords.detach().to(torch.float64)).detach()
    assert bool(torch.isfinite(e1).all().item())
    assert bool(torch.isfinite(e2).all().item())


def test_phase2_fa_rep_ramp_and_perturbation_zero_exterior_drift(
    mini_interface_pdb: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    import boundry.scoring.phase2 as phase2_module

    prepared = _prepare_mini_complex(mini_interface_pdb)
    device = torch.device("cpu")
    base = torch.as_tensor(prepared.atom_array.coord, dtype=torch.float32)
    coords = torch.stack([base, base.clone()], dim=0)
    pose_stack = build_pose_stack_from_prepared(prepared, coords, device)

    captured_sfxns: list[Any] = []
    spied_sfxn_ids: set[int] = set()
    recorded_fa_rep_weights: list[float] = []
    orig_score_fn_for_pbt = phase2_module._score_function_for_pbt

    def _spy_score_fn_for_pbt(pbt, dev):
        sfxn = orig_score_fn_for_pbt(pbt, dev)
        if id(sfxn) not in spied_sfxn_ids:
            spied_sfxn_ids.add(id(sfxn))
            captured_sfxns.append(sfxn)
            orig_set_weight = sfxn.set_weight

            def _spy_set_weight(score_type, weight):
                if score_type == tmol.ScoreType.fa_ljrep:
                    recorded_fa_rep_weights.append(float(weight))
                return orig_set_weight(score_type, weight)

            monkeypatch.setattr(sfxn, "set_weight", _spy_set_weight)
        return sfxn

    monkeypatch.setattr(phase2_module, "_score_function_for_pbt", _spy_score_fn_for_pbt)

    cfg = Phase2Config(
        max_min_iter=15,
        fa_rep_ramp=(0.02, 0.25, 0.55, 1.0),
        perturbation_sigma_angstrom=0.15,
        seed=7,
    )
    results, stats = score_phase2_ensemble(
        prepared=prepared,
        ensemble_pose_stack=pose_stack,
        mutation_sets=[parse_mutation_set("H:A3A"), parse_mutation_set("H:A3W")],
        config=cfg,
        device=device,
    )

    assert len(captured_sfxns) == 1
    captured_sfxn = captured_sfxns[0]
    orig_fa_rep_weight = float(captured_sfxn.get_weight(tmol.ScoreType.fa_ljrep).item())

    # 2 branch calls (WT + Mutant), each executing 4 ramp stages + 1 finally restore.
    expected_cycle = [
        orig_fa_rep_weight * 0.02,
        orig_fa_rep_weight * 0.25,
        orig_fa_rep_weight * 0.55,
        orig_fa_rep_weight * 1.0,
        orig_fa_rep_weight,
    ]
    assert len(recorded_fa_rep_weights) == 10
    assert recorded_fa_rep_weights == pytest.approx(expected_cycle * 2, abs=1e-6)
    assert float(captured_sfxn.get_weight(tmol.ScoreType.fa_ljrep).item()) == pytest.approx(
        orig_fa_rep_weight, abs=1e-12
    )

    assert len(results) == 2
    assert stats.wt_shell_evaluations == 1
    assert stats.max_abs_exterior_drift == 0.0
    for res in results:
        assert np.isfinite(res.ddg_raw)
        assert np.isfinite(res.ddg_stability_raw)
        assert len(res.per_frame_ddg) == 2
        assert all(np.isfinite(val) for val in res.per_frame_ddg)

    # Identical starting frames with nonzero perturbation_sigma_angstrom diversify via seed + frame_idx.
    assert results[1].per_frame_ddg[0] != pytest.approx(results[1].per_frame_ddg[1], abs=1e-9)

    # Verify finally restores fa_ljrep even if minimization raises mid-ramp (during stage 0.25).
    recorded_fa_rep_weights.clear()
    min_calls = 0
    orig_minimize = phase2_module._minimize_pose_stack_restrained

    def _fail_second_min(**kwargs):
        nonlocal min_calls
        min_calls += 1
        if min_calls == 2:
            raise RuntimeError("injected failure mid-ramp")
        return orig_minimize(**kwargs)

    monkeypatch.setattr(phase2_module, "_minimize_pose_stack_restrained", _fail_second_min)
    with pytest.raises(RuntimeError, match="injected failure mid-ramp"):
        score_phase2_ensemble(
            prepared=prepared,
            ensemble_pose_stack=pose_stack,
            mutation_sets=[parse_mutation_set("H:A3W")],
            config=cfg,
            device=device,
        )
    assert recorded_fa_rep_weights == pytest.approx(
        [
            orig_fa_rep_weight * 0.02,
            orig_fa_rep_weight * 0.25,
            orig_fa_rep_weight,
        ],
        abs=1e-6,
    )
    assert float(captured_sfxns[-1].get_weight(tmol.ScoreType.fa_ljrep).item()) == pytest.approx(
        orig_fa_rep_weight, abs=1e-12
    )

    with pytest.raises(TypeError):
        Phase2Config(fa_rep_ramp=cast(Any, {0.5, 1.0}))
    with pytest.raises(ValueError, match="1.0"):
        Phase2Config(fa_rep_ramp=(0.2, 0.5))
    with pytest.raises(ValueError):
        Phase2Config(fa_rep_ramp=())
    with pytest.raises(ValueError):
        Phase2Config(fa_rep_ramp=(0.0, 1.0))
    with pytest.raises(ValueError):
        Phase2Config(fa_rep_ramp=(1.2, 1.0))
    with pytest.raises(ValueError):
        Phase2Config(perturbation_sigma_angstrom=-0.1)


def test_phase2_supports_per_frame_histidine_tautomer_variation(tmp_path: Path):
    from tmol.pose._pose_stack_builder import PoseStackBuilder

    his_pdb = tmp_path / "his_interface.pdb"
    his_pdb.write_text(
        """\
ATOM      1  N   SER H   1       0.000  -0.000   0.000  1.00  0.00           N  
ATOM      2  CA  SER H   1       1.458   0.000   0.000  1.00  0.00           C  
ATOM      3  C   SER H   1       2.009   1.420   0.000  1.00  0.00           C  
ATOM      4  O   SER H   1       1.540   2.278  -0.748  1.00  0.00           O  
ATOM      5  CB  SER H   1       1.980  -0.754  -1.207  1.00  0.00           C  
ATOM      6  OG  SER H   1       0.925  -1.243  -1.989  1.00  0.00           O  
ATOM      7  N   ALA H   2       3.007   1.662   0.843  1.00  0.00           N  
ATOM      8  CA  ALA H   2       3.624   2.980   0.942  1.00  0.00           C  
ATOM      9  C   ALA H   2       5.143   2.875   0.976  1.00  0.00           C  
ATOM     10  O   ALA H   2       5.702   2.041   1.688  1.00  0.00           O  
ATOM     11  CB  ALA H   2       3.115   3.717   2.182  1.00  0.00           C  
ATOM     12  N   HIS H   3       5.807   3.727   0.202  1.00  0.00           N  
ATOM     13  CA  HIS H   3       7.264   3.732   0.142  1.00  0.00           C  
ATOM     14  C   HIS H   3       7.813   5.151   0.211  1.00  0.00           C  
ATOM     15  O   HIS H   3       7.313   6.054  -0.459  1.00  0.00           O  
ATOM     16  CB  HIS H   3       7.745   3.040  -1.125  1.00  0.00           C  
ATOM     17  CG  HIS H   3       7.200   1.650  -1.350  1.00  0.00           C  
ATOM     18  ND1 HIS H   3       5.920   1.270  -1.600  1.00  0.00           N  
ATOM     19  CD2 HIS H   3       7.890   0.480  -1.360  1.00  0.00           C  
ATOM     20  CE1 HIS H   3       5.850  -0.050  -1.750  1.00  0.00           C  
ATOM     21  NE2 HIS H   3       7.050  -0.570  -1.600  1.00  0.00           N  
ATOM     22  N   ALA H   4       8.845   5.342   1.027  1.00  0.00           N  
ATOM     23  CA  ALA H   4       9.464   6.652   1.185  1.00  0.00           C  
ATOM     24  C   ALA H   4      10.984   6.551   1.150  1.00  0.00           C  
ATOM     25  O   ALA H   4      11.572   5.674   1.783  1.00  0.00           O  
ATOM     26  CB  ALA H   4       9.020   7.300   2.499  1.00  0.00           C  
ATOM     27  N   HIS H   5      18.000  12.000   1.000  1.00  0.00           N  
ATOM     28  CA  HIS H   5      19.458  12.000   1.000  1.00  0.00           C  
ATOM     29  C   HIS H   5      20.009  13.420   1.000  1.00  0.00           C  
ATOM     30  O   HIS H   5      19.540  14.278   0.252  1.00  0.00           O  
ATOM     31  CB  HIS H   5      19.980  11.246  -0.207  1.00  0.00           C  
ATOM     32  CG  HIS H   5      19.500   9.830  -0.300  1.00  0.00           C  
ATOM     33  ND1 HIS H   5      18.200   9.450  -0.500  1.00  0.00           N  
ATOM     34  CD2 HIS H   5      20.200   8.680  -0.200  1.00  0.00           C  
ATOM     35  CE1 HIS H   5      18.120   8.130  -0.520  1.00  0.00           C  
ATOM     36  NE2 HIS H   5      19.330   7.630  -0.340  1.00  0.00           N  
ATOM     37  N   GLY H   6      21.100  13.650   1.740  1.00  0.00           N  
ATOM     38  CA  GLY H   6      21.730  14.950   1.850  1.00  0.00           C  
ATOM     39  C   GLY H   6      23.240  14.870   1.700  1.00  0.00           C  
ATOM     40  O   GLY H   6      23.750  14.950   0.600  1.00  0.00           O  
TER
ATOM     41  N   ALA A   1       6.000   4.500  -4.000  1.00  0.00           N  
ATOM     42  CA  ALA A   1       7.458   4.500  -4.000  1.00  0.00           C  
ATOM     43  C   ALA A   1       8.009   5.920  -4.000  1.00  0.00           C  
ATOM     44  O   ALA A   1       7.540   6.778  -4.748  1.00  0.00           O  
ATOM     45  CB  ALA A   1       7.980   3.746  -5.207  1.00  0.00           C  
END
"""
    )
    prepared = _prepare_mini_complex(his_pdb)
    device = torch.device("cpu")
    base_coords = torch.as_tensor(prepared.atom_array.coord, dtype=torch.float32)
    ps_his = build_pose_stack_from_prepared(prepared, base_coords, device)

    # Build a genuine HIS_D frame via tmol using HD1 atoms on H:3 (shell) and H:5 (exterior).
    arr_d = prepared.atom_array.copy()
    hd1_h3 = struc.Atom(
        [5.170, 1.920, -1.700],
        chain_id="H",
        res_id=3,
        ins_code="",
        res_name="HIS",
        atom_name="HD1",
        element="H",
    )
    hd1_h5 = struc.Atom(
        [17.450, 10.100, -0.600],
        chain_id="H",
        res_id=5,
        ins_code="",
        res_name="HIS",
        atom_name="HD1",
        element="H",
    )
    insert_h3 = int(np.flatnonzero((arr_d.chain_id == "H") & (arr_d.res_id == 3))[-1]) + 1
    arr_with_h3 = struc.concatenate([arr_d[:insert_h3], struc.array([hd1_h3]), arr_d[insert_h3:]])
    insert_h5 = int(np.flatnonzero((arr_with_h3.chain_id == "H") & (arr_with_h3.res_id == 5))[-1]) + 1
    arr_his_d = struc.concatenate(
        [arr_with_h3[:insert_h5], struc.array([hd1_h5]), arr_with_h3[insert_h5:]]
    )
    ps_his_d = tmol.pose_stack_from_atom_array(arr_his_d, optimize_hydrogens=False, device=device)

    two_frame_ps = PoseStackBuilder.from_poses([ps_his, ps_his_d], device=device)
    pbt = two_frame_ps.packed_block_types
    f0_h3 = pbt.active_block_types[int(two_frame_ps.block_type_ind64[0, 2].item())].name
    f1_h3 = pbt.active_block_types[int(two_frame_ps.block_type_ind64[1, 2].item())].name
    f0_h5 = pbt.active_block_types[int(two_frame_ps.block_type_ind64[0, 4].item())].name
    f1_h5 = pbt.active_block_types[int(two_frame_ps.block_type_ind64[1, 4].item())].name
    assert f0_h3 == "HIS" and f1_h3 == "HIS_D"
    assert f0_h5 == "HIS" and f1_h5 == "HIS_D"

    results, stats = score_phase2_ensemble(
        prepared=prepared,
        ensemble_pose_stack=two_frame_ps,
        mutation_sets=[parse_mutation_set("H:A2W"), parse_mutation_set("H:H3W")],
        config=Phase2Config(max_min_iter=10, seed=3),
        device=device,
        allow_interface_breaks=True,
    )
    assert len(results) == 2
    assert stats.max_abs_exterior_drift == 0.0
    for res in results:
        assert np.isfinite(res.ddg_raw)
        assert len(res.per_frame_ddg) == 2

    # Also test varying n_ats_per_block across frames (HIS=17 vs exterior HIS_POS=18 shifting H:6).
    he2_h5 = struc.Atom(
        [19.700, 6.720, -0.300],
        chain_id="H",
        res_id=5,
        ins_code="",
        res_name="HIS",
        atom_name="HE2",
        element="H",
    )
    insert_h5_orig = int(np.flatnonzero((arr_d.chain_id == "H") & (arr_d.res_id == 5))[-1]) + 1
    arr_his_pos = struc.concatenate(
        [arr_d[:insert_h5_orig], struc.array([hd1_h5, he2_h5]), arr_d[insert_h5_orig:]]
    )
    ps_his_pos = tmol.pose_stack_from_atom_array(arr_his_pos, optimize_hydrogens=False, device=device)
    shifted_ps = PoseStackBuilder.from_poses([ps_his, ps_his_pos], device=device)
    assert int(shifted_ps.n_ats_per_block[0, 4].item()) != int(shifted_ps.n_ats_per_block[1, 4].item())

    shifted_results, shifted_stats = score_phase2_ensemble(
        prepared=prepared,
        ensemble_pose_stack=shifted_ps,
        mutation_sets=[parse_mutation_set("H:A2W")],
        config=Phase2Config(max_min_iter=8, seed=5),
        device=device,
        allow_interface_breaks=True,
    )
    assert len(shifted_results) == 1
    assert shifted_stats.max_abs_exterior_drift == 0.0
    assert np.isfinite(shifted_results[0].ddg_raw)

    # Different chemical name3 across frames must still be rejected.
    bt_names = [bt.name for bt in pbt.active_block_types]
    ala_idx = bt_names.index("ALA")
    ps_wrong = two_frame_ps.split(0)
    ps_wrong.block_type_ind64[0, 2] = ala_idx
    ps_wrong.block_type_ind[0, 2] = ala_idx
    mismatched_ps = PoseStackBuilder.from_poses([ps_his, ps_wrong], device=device)
    with pytest.raises(ValueError, match="name3"):
        score_phase2_ensemble(
            prepared=prepared,
            ensemble_pose_stack=mismatched_ps,
            mutation_sets=[parse_mutation_set("H:A2W")],
            config=Phase2Config(max_min_iter=5),
            device=device,
            allow_interface_breaks=True,
        )


def test_param_db_chemdb_fallback_preserves_ligand_db_across_repacked_pbt(
    mini_interface_with_hetatm_pdb: Path,
):
    import gc

    import attr
    from tmol.pose._packed_block_types import PackedBlockTypes

    orig_prepared = _prepare_mini_complex(
        mini_interface_with_hetatm_pdb, hetatm_policy=HetatmPolicy.PRESERVE
    )
    orig_prepared_id = id(orig_prepared)
    device = torch.device("cpu")
    coords = torch.as_tensor(orig_prepared.atom_array.coord, dtype=torch.float32)
    orig_ps = build_pose_stack_from_prepared(orig_prepared, coords, device)
    orig_pbt = orig_ps.packed_block_types
    orig_pbt_id = id(orig_pbt)
    chem_db_id = id(orig_pbt.chem_db)

    assert (orig_prepared_id, device) in _POSE_BUILD_CONTEXT_BY_PREPARED
    assert orig_pbt_id in _PARAM_DB_BY_PBT_ID
    assert chem_db_id in _PARAM_DB_BY_CHEMDB_ID

    # Mimic PoseStack.to(device) constructing a brand new PackedBlockTypes sharing chem_db.
    repacked_pbt = PackedBlockTypes.from_restype_list(
        orig_pbt.chem_db,
        orig_pbt.restype_set,
        orig_pbt.active_block_types,
        device=device,
    )
    repacked_ps = attr.evolve(orig_ps, packed_block_types=repacked_pbt)
    del orig_ps, orig_pbt, orig_prepared
    gc.collect()

    repacked_pbt_id = id(repacked_pbt)
    assert (orig_prepared_id, device) not in _POSE_BUILD_CONTEXT_BY_PREPARED
    assert orig_pbt_id not in _PARAM_DB_BY_PBT_ID
    assert repacked_pbt_id not in _PARAM_DB_BY_PBT_ID
    assert chem_db_id in _PARAM_DB_BY_CHEMDB_ID

    scoring_prepared = _prepare_mini_complex(
        mini_interface_with_hetatm_pdb, hetatm_policy=HetatmPolicy.PRESERVE
    )
    results, stats = score_phase2_ensemble(
        prepared=scoring_prepared,
        ensemble_pose_stack=repacked_ps,
        mutation_sets=[parse_mutation_set("H:A3W")],
        config=Phase2Config(max_min_iter=10),
        device=device,
    )
    assert len(results) == 1
    assert stats.max_abs_exterior_drift == 0.0
    assert "gen_torsions" in results[0].per_term_stability_deltas

    del repacked_ps, repacked_pbt, results
    gc.collect()
    assert repacked_pbt_id not in _PARAM_DB_BY_PBT_ID


def test_evaluate_pose_stack_energies_chunked_matches_unchunked_and_dedup_validate(
    mini_interface_pdb: Path,
):
    from boundry.scoring.phase2 import evaluate_pose_stack_energies

    prepared = _prepare_mini_complex(mini_interface_pdb)
    device = torch.device("cpu")
    base = torch.as_tensor(prepared.atom_array.coord, dtype=torch.float32)
    gen = torch.Generator(device="cpu").manual_seed(17)
    coords = torch.stack(
        [base + 0.03 * torch.randn(base.shape, generator=gen) for _ in range(5)],
        dim=0,
    )
    pose_stack = build_pose_stack_from_prepared(prepared, coords, device)

    unchunked = evaluate_pose_stack_energies(pose_stack, device, batch_size=8)
    chunked_1 = evaluate_pose_stack_energies(pose_stack, device, batch_size=1)
    chunked_2 = evaluate_pose_stack_energies(pose_stack, device, batch_size=2)
    assert len(unchunked) == 5
    assert all(np.isfinite(e) for e in unchunked)
    assert chunked_1 == pytest.approx(unchunked, rel=1e-12, abs=1e-12)
    assert chunked_2 == pytest.approx(unchunked, rel=1e-12, abs=1e-12)

    # Deduplicated _validate_inputs checks identical target once across multiple MutationSets.
    res_dup, _ = score_phase2_ensemble(
        prepared=prepared,
        ensemble_pose_stack=pose_stack,
        mutation_sets=[
            parse_mutation_set("H:A3W"),
            parse_mutation_set("H:A3W,H:Y2F"),
        ],
        config=Phase2Config(max_min_iter=5, seed=0),
        device=device,
    )
    assert len(res_dup) == 2
    assert all(np.isfinite(r.ddg_raw) for r in res_dup)


def test_build_pose_stack_sanitizes_partial_nterm_and_his_protonation(
    mini_interface_pdb: Path,
    tmp_path: Path,
):
    base_lines = [
        "ATOM      1  N   ALA H   1       0.000   0.000   0.000  1.00  0.00           N  ",
        "ATOM      2  CA  ALA H   1       1.458   0.000   0.000  1.00  0.00           C  ",
        "ATOM      3  C   ALA H   1       2.009   1.420   0.000  1.00  0.00           C  ",
        "ATOM      4  O   ALA H   1       1.540   2.278  -0.748  1.00  0.00           O  ",
        "ATOM      5  CB  ALA H   1       1.980  -0.754  -1.207  1.00  0.00           C  ",
        # Neutral 2-H N-terminus (H1, H2 without H3) like Rosetta-protonated AB-Bind PDBs.
        "ATOM      6  H1  ALA H   1      -0.334  -0.943   0.000  1.00  0.00           H  ",
        "ATOM      7  H2  ALA H   1      -0.334   0.471   0.816  1.00  0.00           H  ",
        "ATOM      8  N   HIS H   2       3.007   1.662   0.843  1.00  0.00           N  ",
        "ATOM      9  CA  HIS H   2       3.624   2.980   0.942  1.00  0.00           C  ",
        "ATOM     10  C   HIS H   2       5.143   2.875   0.976  1.00  0.00           C  ",
        "ATOM     11  O   HIS H   2       5.702   2.041   1.688  1.00  0.00           O  ",
        "ATOM     12  CB  HIS H   2       3.115   3.717   2.182  1.00  0.00           C  ",
        "ATOM     13  CG  HIS H   2       2.115   2.926   2.996  1.00  0.00           C  ",
        "ATOM     14  ND1 HIS H   2       1.743   1.653   2.589  1.00  0.00           N  ",
        "ATOM     15  CD2 HIS H   2       1.570   3.473   4.148  1.00  0.00           C  ",
        "ATOM     16  CE1 HIS H   2       0.829   0.930   3.332  1.00  0.00           C  ",
        "ATOM     17  NE2 HIS H   2       0.657   2.751   4.891  1.00  0.00           N  ",
        "ATOM     18  HA  HIS H   2       3.352   3.556   0.057  1.00  0.00           H  ",
        "ATOM     19  HD1 HIS H   2       2.120   1.220   1.760  1.00  0.00           H  ",
        "ATOM     20  HE2 HIS H   2       0.120   3.180   5.620  1.00  0.00           H  ",
        "ATOM     21  N   ALA H   3       5.807   3.727   0.202  1.00  0.00           N  ",
        "ATOM     22  CA  ALA H   3       7.264   3.732   0.142  1.00  0.00           C  ",
        "ATOM     23  C   ALA H   3       7.813   5.151   0.211  1.00  0.00           C  ",
        "ATOM     24  O   ALA H   3       7.313   6.054  -0.459  1.00  0.00           O  ",
        "ATOM     25  CB  ALA H   3       7.745   3.040  -1.125  1.00  0.00           C  ",
        "TER",
        "ATOM     26  N   ALA A   1       6.000   0.000  -4.000  1.00  0.00           N  ",
        "ATOM     27  CA  ALA A   1       7.458   0.000  -4.000  1.00  0.00           C  ",
        "ATOM     28  C   ALA A   1       8.009   1.420  -4.000  1.00  0.00           C  ",
        "ATOM     29  O   ALA A   1       7.540   2.278  -4.748  1.00  0.00           O  ",
        "ATOM     30  CB  ALA A   1       7.980  -0.754  -5.207  1.00  0.00           C  ",
        "ATOM     31  N   ALA A   2       9.007   1.662  -3.157  1.00  0.00           N  ",
        "ATOM     32  CA  ALA A   2       9.624   2.980  -3.058  1.00  0.00           C  ",
        "ATOM     33  C   ALA A   2      11.143   2.875  -3.024  1.00  0.00           C  ",
        "ATOM     34  O   ALA A   2      11.702   2.041  -2.312  1.00  0.00           O  ",
        "ATOM     35  CB  ALA A   2       9.115   3.717  -1.818  1.00  0.00           C  ",
        "END",
    ]
    device = torch.device("cpu")

    # Case 1: 2-H N-terminus + doubly protonated HIS (HD1 + HE2) -> canonical packable ALA:nterm & HIS.
    both_pdb = tmp_path / "partial_nterm_and_hip.pdb"
    both_pdb.write_text("\n".join(base_lines) + "\n")
    prep_both = _prepare_mini_complex(both_pdb)
    coords_both = torch.as_tensor(prep_both.atom_array.coord, dtype=torch.float32)
    ps_both = build_pose_stack_from_prepared(prep_both, coords_both, device)
    bt_names_both = [
        ps_both.packed_block_types.active_block_types[int(i)].name
        for i in ps_both.block_type_ind64[0].tolist()
    ]
    assert bt_names_both[0] == "ALA:nterm"
    assert bt_names_both[1] == "HIS"

    res_both, stats_both = score_phase2_ensemble(
        prepared=prep_both,
        ensemble_pose_stack=ps_both,
        mutation_sets=[parse_mutation_set("H:A1D"), parse_mutation_set("H:H2A")],
        config=Phase2Config(max_min_iter=5, seed=0),
        device=device,
    )
    assert len(res_both) == 2
    assert all(np.isfinite(r.ddg_raw) for r in res_both)
    assert stats_both.max_abs_exterior_drift == 0.0

    # Case 2: Unambiguous HD1-only HIS preserves HIS_D while still sanitizing N-term hydrogens.
    hd1_only_pdb = tmp_path / "his_d_only.pdb"
    hd1_lines = [line for line in base_lines if " HE2 HIS H   2" not in line]
    hd1_only_pdb.write_text("\n".join(hd1_lines) + "\n")
    prep_hd1 = _prepare_mini_complex(hd1_only_pdb)
    coords_hd1 = torch.as_tensor(prep_hd1.atom_array.coord, dtype=torch.float32)
    ps_hd1 = build_pose_stack_from_prepared(prep_hd1, coords_hd1, device)
    bt_names_hd1 = [
        ps_hd1.packed_block_types.active_block_types[int(i)].name
        for i in ps_hd1.block_type_ind64[0].tolist()
    ]
    assert bt_names_hd1[0] == "ALA:nterm"
    assert bt_names_hd1[1] == "HIS_D"

    res_hd1, _ = score_phase2_ensemble(
        prepared=prep_hd1,
        ensemble_pose_stack=ps_hd1,
        mutation_sets=[parse_mutation_set("H:H2A")],
        config=Phase2Config(max_min_iter=5, seed=0),
        device=device,
    )
    assert len(res_hd1) == 1
    assert np.isfinite(res_hd1[0].ddg_raw)

    # Case 3: Partial polar-H TYR (missing HH) and LYS (HZ1, HZ2 without HZ3) resolve to
    # canonical packable TYR and LYS rather than non-packable TYR_DEP / LYS_DEP.
    dep_lines = [
        line
        for line in mini_interface_pdb.read_text(encoding="utf-8").splitlines()
        if " HH  TYR H   2" not in line and " HZ3 LYS H   6" not in line
    ]
    dep_pdb = tmp_path / "partial_polar_dep.pdb"
    dep_pdb.write_text("\n".join(dep_lines) + "\n")
    prep_dep = _prepare_mini_complex(dep_pdb)
    coords_dep = torch.as_tensor(prep_dep.atom_array.coord, dtype=torch.float32)
    ps_dep = build_pose_stack_from_prepared(prep_dep, coords_dep, device)
    bt_names_dep = [
        ps_dep.packed_block_types.active_block_types[int(i)].name
        for i in ps_dep.block_type_ind64[0].tolist()
    ]
    assert bt_names_dep[1] == "TYR"
    assert bt_names_dep[5] == "LYS"

    res_dep, _ = score_phase2_ensemble(
        prepared=prep_dep,
        ensemble_pose_stack=ps_dep,
        mutation_sets=[parse_mutation_set("H:Y2A"), parse_mutation_set("H:K6A")],
        config=Phase2Config(max_min_iter=5, seed=0),
        device=device,
    )
    assert len(res_dep) == 2
    assert all(np.isfinite(r.ddg_raw) for r in res_dep)


def test_phase2_and_cpre_cuda_oom_backoff_halves_batch_and_preserves_results(
    mini_interface_pdb: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    import logging

    import boundry.ensembles.tmol_fastrelax as fastrelax_mod
    import boundry.scoring.phase2 as phase2_mod
    from boundry.ensembles.base import TmolFastRelaxConfig
    from boundry.ensembles.tmol_fastrelax import TmolFastRelaxGenerator
    from boundry.scoring.phase2 import evaluate_pose_stack_energies

    prepared = _prepare_mini_complex(mini_interface_pdb)
    device = torch.device("cpu")
    base = torch.as_tensor(prepared.atom_array.coord, dtype=torch.float32)
    gen = torch.Generator(device="cpu").manual_seed(42)
    coords_4 = torch.stack(
        [base + 0.02 * i * torch.randn(base.shape, generator=gen, dtype=torch.float32) for i in range(4)],
        dim=0,
    )

    def _sim_oom_predicate(exc: BaseException, _dev: torch.device) -> bool:
        return isinstance(exc, RuntimeError) and "cuda out of memory" in str(exc).lower()

    # 1. settle_pose_stack halves 4 -> 2 on simulated OOM and matches direct batch_size=2.
    ref_settled = settle_pose_stack(
        prepared, coords_4, Phase2Config(max_min_iter=10, max_poses_per_batch=2, seed=0), device
    )
    orig_min = phase2_mod._minimize_pose_stack_restrained
    settle_seen_batches: list[int] = []

    def _oom_settle_min(*, pose_stack, **kwargs):
        settle_seen_batches.append(int(pose_stack.n_poses))
        if int(pose_stack.n_poses) > 2:
            raise RuntimeError("CUDA out of memory (simulated settle)")
        return orig_min(pose_stack=pose_stack, **kwargs)

    with monkeypatch.context() as mp, caplog.at_level(logging.WARNING, logger="boundry.scoring.phase2"):
        mp.setattr(phase2_mod, "_is_cuda_oom", _sim_oom_predicate)
        mp.setattr(phase2_mod, "_minimize_pose_stack_restrained", _oom_settle_min)
        oom_settled = settle_pose_stack(
            prepared, coords_4, Phase2Config(max_min_iter=10, max_poses_per_batch=4, seed=0), device
        )
    assert settle_seen_batches == [4, 2, 2]
    assert torch.allclose(oom_settled.coords, ref_settled.coords, atol=1e-5)
    assert any("settle_pose_stack" in rec.message for rec in caplog.records)

    # 2. evaluate_pose_stack_energies halves 4 -> 2 and matches direct batch_size=2.
    ref_energies = evaluate_pose_stack_energies(ref_settled, device, batch_size=2)
    eval_sfxn = phase2_mod._score_function_for_pbt(ref_settled.packed_block_types, device)
    orig_render = eval_sfxn.render_whole_pose_scoring_module
    eval_seen_batches: list[int] = []

    def _oom_render(ps, *args, **kwargs):
        eval_seen_batches.append(int(ps.n_poses))
        if int(ps.n_poses) > 2:
            raise RuntimeError("CUDA out of memory (simulated eval)")
        return orig_render(ps, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(phase2_mod, "_is_cuda_oom", _sim_oom_predicate)
        mp.setattr(eval_sfxn, "render_whole_pose_scoring_module", _oom_render)
        oom_energies = evaluate_pose_stack_energies(ref_settled, device, sfxn=eval_sfxn, batch_size=4)
    assert eval_seen_batches == [4, 2, 2]
    assert oom_energies == pytest.approx(ref_energies, abs=1e-6)

    # 3. score_phase2_ensemble halves 4 -> 2 and carries reduced batch size across shells/branches.
    mut_sets = [parse_mutation_set("H:A3G"), parse_mutation_set("H:A3W")]
    ref_res, _ = score_phase2_ensemble(
        prepared=prepared,
        ensemble_pose_stack=ref_settled,
        mutation_sets=mut_sets,
        config=Phase2Config(max_min_iter=10, max_poses_per_batch=2, seed=7),
        device=device,
    )
    orig_pack = phase2_mod._pack_poses_deterministically
    p2_seen_batches: list[int] = []

    def _oom_pack(ps, *args, **kwargs):
        p2_seen_batches.append(int(ps.n_poses))
        if int(ps.n_poses) > 2:
            raise RuntimeError("CUDA out of memory (simulated phase2 pack)")
        return orig_pack(ps, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(phase2_mod, "_is_cuda_oom", _sim_oom_predicate)
        mp.setattr(phase2_mod, "_pack_poses_deterministically", _oom_pack)
        oom_res, _ = score_phase2_ensemble(
            prepared=prepared,
            ensemble_pose_stack=ref_settled,
            mutation_sets=mut_sets,
            config=Phase2Config(max_min_iter=10, max_poses_per_batch=4, seed=7),
            device=device,
        )
    # First WT chunk hits OOM at 4 -> halves to 2; remaining WT + all mutant chunks immediately run at 2.
    assert p2_seen_batches[0] == 4
    assert all(b == 2 for b in p2_seen_batches[1:])
    for r_oom, r_ref in zip(oom_res, ref_res, strict=True):
        assert r_oom.ddg_raw == pytest.approx(r_ref.ddg_raw, abs=1e-5)
        assert r_oom.per_frame_ddg == pytest.approx(r_ref.per_frame_ddg, abs=1e-5)

    # 4. OOM at batch_size == 1 must re-raise cleanly AND restore fa_ljrep under a ramp.
    def _always_oom_pack(ps, *args, **kwargs):
        raise RuntimeError("CUDA out of memory (batch=1)")

    ramp_sfxn = phase2_mod._score_function_for_pbt(ref_settled.packed_block_types, device)
    orig_fa_rep = float(ramp_sfxn.get_weight(tmol.ScoreType.fa_ljrep).item())
    with monkeypatch.context() as mp:
        mp.setattr(phase2_mod, "_score_function_for_pbt", lambda _pbt, _dev: ramp_sfxn)
        mp.setattr(phase2_mod, "_is_cuda_oom", _sim_oom_predicate)
        mp.setattr(phase2_mod, "_pack_poses_deterministically", _always_oom_pack)
        with pytest.raises(RuntimeError, match="CUDA out of memory"):
            score_phase2_ensemble(
                prepared=prepared,
                ensemble_pose_stack=ref_settled,
                mutation_sets=[parse_mutation_set("H:A3G")],
                config=Phase2Config(
                    max_min_iter=5,
                    max_poses_per_batch=1,
                    fa_rep_ramp=(0.25, 1.0),
                    seed=7,
                ),
                device=device,
            )
    assert float(ramp_sfxn.get_weight(tmol.ScoreType.fa_ljrep).item()) == pytest.approx(orig_fa_rep)

    # 5. C-pre FastRelax halves 4 -> 2 on simulated OOM and matches direct batch_size=2.
    cpre_cfg = TmolFastRelaxConfig(
        mode="pre",
        num_frames=4,
        fa_rep_ramp=(0.25, 1.0),
        max_min_iter=5,
        settle_max_iter=5,
        seed=3,
    )
    with monkeypatch.context() as mp:
        mp.setattr(fastrelax_mod, "_resolve_batch_size", lambda **kwargs: 2)
        ref_cpre = TmolFastRelaxGenerator(cpre_cfg).generate(prepared, device)

    cpre_seen_batches: list[int] = []

    def _oom_cpre_pack(ps, *args, **kwargs):
        cpre_seen_batches.append(int(ps.n_poses))
        if int(ps.n_poses) > 2:
            raise RuntimeError("CUDA out of memory (simulated cpre)")
        return orig_pack(ps, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(fastrelax_mod, "_resolve_batch_size", lambda **kwargs: 4)
        mp.setattr(fastrelax_mod, "_is_cuda_oom", _sim_oom_predicate)
        mp.setattr(fastrelax_mod, "_pack_poses_deterministically", _oom_cpre_pack)
        oom_cpre = TmolFastRelaxGenerator(cpre_cfg).generate(prepared, device)
    assert cpre_seen_batches[0] == 4
    assert all(b == 2 for b in cpre_seen_batches[1:])
    assert oom_cpre.frame_energies == pytest.approx(ref_cpre.frame_energies, abs=1e-4)
    assert torch.allclose(oom_cpre.pose_stack.coords, ref_cpre.pose_stack.coords, atol=1e-4)

    # 6. C-pre active_count > 48 scales initial batch size down quadratically (e.g. 96 -> //4: 8 -> 2).
    scaled_batches: list[int] = []

    def _record_cpre_pack(ps, *args, **kwargs):
        scaled_batches.append(int(ps.n_poses))
        return orig_pack(ps, *args, **kwargs)

    class _LargeActiveSet(frozenset):
        def __len__(self) -> int:
            return 96

    with monkeypatch.context() as mp:
        mp.setattr(fastrelax_mod, "_resolve_batch_size", lambda **kwargs: 8)
        mp.setattr(
            fastrelax_mod,
            "normalize_active_region",
            lambda _prep, _ar, **_kw: _LargeActiveSet(range(len(prepared.numbering_map))),
        )
        mp.setattr(fastrelax_mod, "_pack_poses_deterministically", _record_cpre_pack)
        scaled_cpre = TmolFastRelaxGenerator(cpre_cfg).generate(prepared, device)
    assert scaled_cpre.pose_stack.n_poses == 4
    assert scaled_batches and all(b == 2 for b in scaled_batches)


def test_multi_frame_custom_non_ccd_organic_ligand_distance_bond_fallback(
    mini_interface_pdb: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tmol.ligand import LigandPreparationError

    # 6-atom non-CCD organic ligand (1-pentanol heavy atoms, res_name="ZQX" absent from CCD)
    # on chain A inside the 8.0 A interface of H:3.
    zqx_lines = [
        "HETATM  301  C1  ZQX A 501       5.000   0.000   4.000  1.00  0.00           C  ",
        "HETATM  302  C2  ZQX A 501       6.250  -0.883   4.000  1.00  0.00           C  ",
        "HETATM  303  C3  ZQX A 501       7.500   0.000   4.000  1.00  0.00           C  ",
        "HETATM  304  C4  ZQX A 501       8.750  -0.883   4.000  1.00  0.00           C  ",
        "HETATM  305  C5  ZQX A 501      10.000   0.000   4.000  1.00  0.00           C  ",
        "HETATM  306  O1  ZQX A 501      11.168  -0.826   4.000  1.00  0.00           O  ",
    ]
    base_lines = [
        line
        for line in mini_interface_pdb.read_text(encoding="utf-8").splitlines()
        if not line.startswith("END")
    ]
    ligand_pdb = tmp_path / "mini_with_zqx_ligand.pdb"
    ligand_pdb.write_text("\n".join([*base_lines, *zqx_lines, "END", ""]), encoding="utf-8")

    prepared = _prepare_mini_complex(ligand_pdb, hetatm_policy=HetatmPolicy.PRESERVE)
    assert prepared.block_types[-1] == "ZQX"
    assert not bool(prepared.is_polymer[-1])

    device = torch.device("cpu")
    coords_2frames = _two_frame_coords(prepared, seed=77)
    pose_stack = build_pose_stack_from_prepared(prepared, coords_2frames, device)
    assert pose_stack.n_poses == 2

    ctx1 = _get_or_build_pose_context(prepared, device)
    ctx2 = _get_or_build_pose_context(prepared, device)
    assert ctx1 is ctx2

    results, stats = score_phase2_ensemble(
        prepared=prepared,
        ensemble_pose_stack=pose_stack,
        mutation_sets=[parse_mutation_set("H:A3W")],
        config=Phase2Config(max_min_iter=15, seed=0),
        device=device,
    )
    assert len(results) == 1
    assert np.isfinite(results[0].ddg_raw)
    assert np.isfinite(results[0].ddg_stability_raw)
    assert stats.max_abs_exterior_drift == 0.0

    # Verify LigandPreparationError is wrapped in ValidationError with actionable hint.
    fresh_prepared = _prepare_mini_complex(ligand_pdb, hetatm_policy=HetatmPolicy.PRESERVE)

    def _raise_lig_err(*_args, **_kwargs):
        raise LigandPreparationError("ZQX: invalid valence")

    monkeypatch.setattr(tmol.io, "build_context_from_atom_array", _raise_lig_err)
    with pytest.raises(ValidationError) as exc_info:
        _get_or_build_pose_context(fresh_prepared, device)
    assert exc_info.value.exit_code == 3
    assert "ZQX" in exc_info.value.message
    assert "--hetatm-policy warn_and_strip" in exc_info.value.hint


def test_cross_interface_calcium_bridge_allows_cdr_mutation_without_unbound_explosion(
    mini_interface_pdb: Path,
    tmp_path: Path,
) -> None:
    # Place antigen CA ion 2.25 A from paratope ASP H:4 OD2 (7.646, 6.844, 4.351) so default
    # tmol metal perception would attach :metal_* cross-interface coordination bonds.
    ca_line = "HETATM  300 CA    CA A 401       6.874   7.620   6.318  1.00  0.00          CA  "
    base_lines = [
        line
        for line in mini_interface_pdb.read_text(encoding="utf-8").splitlines()
        if not line.startswith("END")
    ]
    ca_pdb = tmp_path / "mini_with_ca_bridge.pdb"
    ca_pdb.write_text("\n".join([*base_lines, ca_line, "END", ""]), encoding="utf-8")

    prepared = _prepare_mini_complex(ca_pdb, hetatm_policy=HetatmPolicy.PRESERVE)
    device = torch.device("cpu")
    coords = torch.as_tensor(prepared.atom_array.coord, dtype=torch.float32)
    pose_stack = build_pose_stack_from_prepared(prepared, coords, device)

    # 1) Pose block types contain no ":metal_" variants and CA has no inter_residue_connections.
    pbt = pose_stack.packed_block_types
    assigned_bt_names = [
        pbt.active_block_types[int(bt_idx)].name
        for bt_idx in pose_stack.block_type_ind64[0].tolist()
        if int(bt_idx) >= 0
    ]
    assert not any(":metal_" in name for name in assigned_bt_names)

    ca_idx = len(prepared.numbering_map) - 1
    assert prepared.block_types[ca_idx] == "CA"
    ca_conns = pose_stack.inter_residue_connections[0, ca_idx, :, 0]
    assert bool((ca_conns == -1).all().item())

    # 2) Mutating coordinating CDR residue H:4 (ASP -> ALA) succeeds cleanly with no unbound explosion.
    results, stats = score_phase2_ensemble(
        prepared=prepared,
        ensemble_pose_stack=pose_stack,
        mutation_sets=[parse_mutation_set("H:D4A")],
        config=Phase2Config(max_min_iter=15, seed=0),
        device=device,
    )
    assert len(results) == 1
    assert np.isfinite(results[0].ddg_raw)
    assert np.isfinite(results[0].ddg_stability_raw)
    assert abs(results[0].ddg_stability_raw) < 50.0
    assert stats.max_abs_exterior_drift == 0.0

    # 3) Store and reload pose_stack through EnsembleCache and verify warm cache hit + identical coords.
    cache = EnsembleCache(tmp_path / "ca_cache")
    key = cache.compute_key(prepared, {"tag": "ca_bridge"}, frozenset({3, ca_idx}))
    cache.put(key, prepared, pose_stack, (-10.0,), metadata={"test": True})
    loaded = cache.get(key, prepared, device)
    assert loaded is not None
    loaded_ps, loaded_energies = loaded
    assert loaded_energies == (-10.0,)
    assert torch.equal(loaded_ps.coords, pose_stack.coords)


def test_resolve_shell_groups_for_ensemble_propagates_glycosidic_links_on_both_paths(
    mini_interface_pdb: Path,
) -> None:
    prepared = _prepare_mini_complex(mini_interface_pdb)
    device = torch.device("cpu")
    coords = torch.as_tensor(prepared.atom_array.coord, dtype=torch.float32)
    pose_stack = build_pose_stack_from_prepared(prepared, coords, device)
    bt_meta = _build_block_type_metadata(pose_stack.packed_block_types, device)
    atom_block_idx, is_heavy = _map_pose_atoms_to_blocks(pose_stack, bt_meta)

    # Distal block 15 (A:8) is outside H:3's 8.0 A shell; link H:4 (index 3, inside shell)
    # glycosidically to block 15 so both fast and per-frame paths must include block 15.
    muts = [parse_mutation_set("H:A3W")]
    base_groups = _resolve_shell_groups_for_ensemble(
        ensemble_pose_stack=pose_stack,
        prepared=prepared,
        mutation_sets=muts,
        atom_block_idx=atom_block_idx,
        is_heavy=is_heavy,
        shell_radius=8.0,
    )
    assert 3 in base_groups[0].shell_indices
    assert 15 not in base_groups[0].shell_indices

    linked_prepared = dataclasses.replace(
        prepared,
        covalent_links=(CovalentLink(3, "ND2", 15, "C1", "glycosidic"),),
    )
    fast_groups = _resolve_shell_groups_for_ensemble(
        ensemble_pose_stack=pose_stack,
        prepared=linked_prepared,
        mutation_sets=muts,
        atom_block_idx=atom_block_idx,
        is_heavy=is_heavy,
        shell_radius=8.0,
    )
    assert 15 in fast_groups[0].shell_indices

    # Force per-frame tautomer-varying fallback path by making is_heavy differ across 2 frames.
    two_frame_ps = SimpleNamespace(
        n_poses=2,
        coords=pose_stack.coords.expand(2, -1, -1).clone(),
    )
    atom_block_idx_2 = atom_block_idx.expand(2, -1).clone()
    is_heavy_2 = is_heavy.expand(2, -1).clone()
    first_heavy = int(torch.nonzero(is_heavy_2[1], as_tuple=False)[0].item())
    is_heavy_2[1, first_heavy] = False
    fallback_groups = _resolve_shell_groups_for_ensemble(
        ensemble_pose_stack=two_frame_ps,
        prepared=linked_prepared,
        mutation_sets=muts,
        atom_block_idx=atom_block_idx_2,
        is_heavy=is_heavy_2,
        shell_radius=8.0,
    )
    assert fallback_groups[0].shell_indices == fast_groups[0].shell_indices


def test_raw_halide_pdb_without_charge_column_and_partial_bond_ccd_merge(
    mini_interface_pdb: Path,
    mini_interface_with_hetatm_pdb: Path,
    tmp_path: Path,
) -> None:
    from biotite.structure.io import pdbx

    from boundry.scoring.phase2 import _populate_nonpolymer_bonds

    base_lines = [
        line
        for line in mini_interface_pdb.read_text(encoding="utf-8").splitlines()
        if not line.startswith("END")
    ]

    # 1) Raw PDB with CL (blank formal charge columns 79-80) prepares and scores cleanly in pure-tmol.
    cl_line = "HETATM  300 CL    CL A 401       6.874   7.620   6.318  1.00  0.00          CL  "
    cl_pdb = tmp_path / "mini_with_raw_cl.pdb"
    cl_pdb.write_text("\n".join([*base_lines, cl_line, "END", ""]), encoding="utf-8")

    prepared_cl = _prepare_mini_complex(cl_pdb, hetatm_policy=HetatmPolicy.PRESERVE)
    assert "charge" in prepared_cl.atom_array.get_annotation_categories()
    assert int(prepared_cl.atom_array.get_annotation("charge")[-1]) == 0

    device = torch.device("cpu")
    coords = torch.as_tensor(prepared_cl.atom_array.coord, dtype=torch.float32)
    pose_stack = build_pose_stack_from_prepared(prepared_cl, coords, device)
    results, stats = score_phase2_ensemble(
        prepared=prepared_cl,
        ensemble_pose_stack=pose_stack,
        mutation_sets=[parse_mutation_set("H:A3W")],
        config=Phase2Config(max_min_iter=10, seed=0),
        device=device,
    )
    assert len(results) == 1
    assert np.isfinite(results[0].ddg_raw)
    assert np.isfinite(results[0].ddg_stability_raw)
    assert stats.max_abs_exterior_drift == 0.0

    # 2) All 4 uncharged monatomic halides (CL, BR, F, IOD) build cleanly without explicit charge.
    for res_name, atom_name, elem in (
        ("BR", "BR", "BR"),
        ("F", "F", "F"),
        ("IOD", "I", "I"),
    ):
        hal_line = (
            f"HETATM  300 {atom_name:<4s} {res_name:>3s} A 401"
            f"       6.874   7.620   6.318  1.00  0.00          {elem:>2s}  "
        )
        hal_pdb = tmp_path / f"mini_with_raw_{res_name.lower()}.pdb"
        hal_pdb.write_text("\n".join([*base_lines, hal_line, "END", ""]), encoding="utf-8")
        prep_hal = _prepare_mini_complex(hal_pdb, hetatm_policy=HetatmPolicy.PRESERVE)
        ps_hal = build_pose_stack_from_prepared(
            prep_hal,
            torch.as_tensor(prep_hal.atom_array.coord, dtype=torch.float32),
            device,
        )
        assert ps_hal.max_n_blocks == len(prep_hal.numbering_map)

    # 3) Explicit formal charges in PDB & mmCIF survive _load_structure into prepared.atom_array.charge.
    charged_cl_line = (
        "HETATM  300 CL    CL A 401       6.874   7.620   6.318  1.00  0.00          CL1-"
    )
    charged_pdb = tmp_path / "mini_with_charged_cl.pdb"
    charged_pdb.write_text(
        "\n".join([*base_lines, charged_cl_line, "END", ""]), encoding="utf-8"
    )
    prep_charged_pdb = _prepare_mini_complex(charged_pdb, hetatm_policy=HetatmPolicy.PRESERVE)
    assert int(prep_charged_pdb.atom_array.get_annotation("charge")[-1]) == -1

    charged_cif = tmp_path / "mini_with_charged_cl.cif"
    cf = pdbx.CIFFile()
    pdbx.set_structure(cf, prep_charged_pdb.atom_array)
    cf.write(charged_cif)
    prep_charged_cif = _prepare_mini_complex(charged_cif, hetatm_policy=HetatmPolicy.PRESERVE)
    assert int(prep_charged_cif.atom_array.get_annotation("charge")[-1]) == -1

    # 4) Minor #1: _populate_nonpolymer_bonds merges missing CCD bonds (preserving non-single orders)
    #    even when atom_array.bonds already carries partial bonds on another block.
    prep_nag = _prepare_mini_complex(
        mini_interface_with_hetatm_pdb, hetatm_policy=HetatmPolicy.PRESERVE
    )
    partial_arr = prep_nag.atom_array.copy()
    partial_bonds = struc.BondList(partial_arr.array_length())
    partial_bonds.add_bond(0, 1, struc.BondType.SINGLE)
    partial_arr.bonds = partial_bonds
    _populate_nonpolymer_bonds(partial_arr, prep_nag.is_polymer, prep_nag.covalent_links)
    assert partial_arr.bonds is not None
    nag_indices = np.flatnonzero(partial_arr.res_name == "NAG")
    c7_idx = int(nag_indices[partial_arr.atom_name[nag_indices] == "C7"][0])
    o7_idx = int(nag_indices[partial_arr.atom_name[nag_indices] == "O7"][0])
    bond_arr = partial_arr.bonds.as_array()
    c7_o7_rows = bond_arr[
        ((bond_arr[:, 0] == c7_idx) & (bond_arr[:, 1] == o7_idx))
        | ((bond_arr[:, 0] == o7_idx) & (bond_arr[:, 1] == c7_idx))
    ]
    assert c7_o7_rows.shape[0] == 1
    assert int(c7_o7_rows[0, 2]) == int(struc.BondType.DOUBLE)


def test_multi_nag_opposing_chirality_surrogate_disambiguation_and_cache_roundtrip(
    mini_interface_with_hetatm_pdb: Path,
    tmp_path: Path,
) -> None:
    from boundry.scoring.phase2 import (
        _get_tmol_resname_overrides,
        _validate_pose_stack_block_alignment,
    )

    # Extract clean NAG template (heavy atoms minus leaving O1) from fixture.
    raw_lines = [
        line
        for line in mini_interface_with_hetatm_pdb.read_text(encoding="utf-8").splitlines()
        if not line.startswith("END")
    ]
    protein_lines = [line for line in raw_lines if not line.startswith("HETATM")]
    nag_template: list[tuple[str, str, np.ndarray]] = []
    for line in raw_lines:
        if not line.startswith("HETATM"):
            continue
        aname = line[12:16].strip()
        elem = line[76:78].strip().upper()
        if elem == "H" or aname == "O1":
            continue
        xyz = np.array(
            [float(line[30:38]), float(line[38:46]), float(line[46:54])],
            dtype=np.float64,
        )
        nag_template.append((aname, elem, xyz))

    c1_coord = next(xyz for aname, _, xyz in nag_template if aname == "C1")

    def _fmt_atom(
        rec: str,
        serial: int,
        aname: str,
        resn: str,
        chain: str,
        resseq: int,
        xyz: np.ndarray,
        elem: str,
    ) -> str:
        name_field = f" {aname:<3s}" if len(aname) < 4 else f"{aname:<4s}"
        return (
            f"{rec:<6s}{serial:5d} {name_field} {resn:>3s} {chain:1s}{resseq:4d}    "
            f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00          {elem:>2s}  "
        )

    def _asn_lines(serial_start: int, resseq: int, origin: np.ndarray) -> tuple[list[str], int, np.ndarray]:
        asn_rel = [
            ("N", "N", np.array([-1.20, 0.00, 0.00])),
            ("CA", "C", np.array([0.00, 0.00, 0.00])),
            ("C", "C", np.array([1.20, 0.00, 0.00])),
            ("O", "O", np.array([1.80, -1.00, 0.00])),
            ("CB", "C", np.array([0.00, 1.52, 0.00])),
            ("CG", "C", np.array([0.00, 2.25, 1.32])),
            ("OD1", "O", np.array([0.00, 1.60, 2.36])),
            ("ND2", "N", np.array([0.00, 3.58, 1.30])),
        ]
        out: list[str] = []
        s = serial_start
        nd2 = origin + asn_rel[-1][2]
        for aname, elem, rel in asn_rel:
            out.append(_fmt_atom("ATOM", s, aname, "ASN", "A", resseq, origin + rel, elem))
            s += 1
        return out, s, nd2

    # Add two well-separated ASN residues on chain A carrying opposite-chirality NAG conjugates
    # (NAG 301 canonical D-enantiomer, NAG 302 mirror-reflected enantiomer at C1/ring centers).
    extra_lines: list[str] = []
    serial = 500
    asn1_lines, serial, nd2_1 = _asn_lines(serial, 20, np.array([40.0, 0.0, 0.0]))
    extra_lines.extend(asn1_lines)
    asn2_lines, serial, nd2_2 = _asn_lines(serial, 21, np.array([65.0, 0.0, 0.0]))
    extra_lines.extend(asn2_lines)

    # NAG 301: canonical orientation, C1 placed 1.45 A along +Y from ASN A:20 ND2.
    shift1 = (nd2_1 + np.array([0.0, 1.45, 0.0])) - c1_coord
    for aname, elem, xyz in nag_template:
        extra_lines.append(_fmt_atom("HETATM", serial, aname, "NAG", "A", 301, xyz + shift1, elem))
        serial += 1

    # NAG 302: mirror-reflected across X (flips tetrahedral chirality at C1..C5), C1 at 1.45 A from A:21 ND2.
    c1_mir = np.array([-c1_coord[0], c1_coord[1], c1_coord[2]])
    shift2 = (nd2_2 + np.array([0.0, 1.45, 0.0])) - c1_mir
    for aname, elem, xyz in nag_template:
        mir = np.array([-xyz[0], xyz[1], xyz[2]])
        extra_lines.append(_fmt_atom("HETATM", serial, aname, "NAG", "A", 302, mir + shift2, elem))
        serial += 1

    pdb_path = tmp_path / "dual_nag_opposing_chirality.pdb"
    pdb_path.write_text("\n".join([*protein_lines, *extra_lines, "END", ""]), encoding="utf-8")

    prepared = _prepare_mini_complex(pdb_path, hetatm_policy=HetatmPolicy.PRESERVE)
    glyco_links = [lk for lk in prepared.covalent_links if lk.link_type == "glycosidic"]
    assert len(glyco_links) == 2

    device = torch.device("cpu")
    coords = torch.as_tensor(prepared.atom_array.coord, dtype=torch.float32)
    pose_stack = build_pose_stack_from_prepared(prepared, coords, device)
    assert pose_stack.max_n_blocks == len(prepared.numbering_map)

    overrides = _get_tmol_resname_overrides(prepared)
    assert len(overrides) == 1
    surrogate_name = next(iter(overrides.values()))
    assert len(surrogate_name) >= 4
    # PreparedComplex itself remains canonical NAG (so OpenMM GLYCAM is unaffected).
    assert prepared.block_types[next(iter(overrides.keys()))] == "NAG"

    # Cache round-trip succeeds with deterministic block types and identical coordinates.
    cache = EnsembleCache(tmp_path / "dual_nag_cache")
    key = cache.compute_key(prepared, {"tag": "dual_nag"}, frozenset({0, 1}))
    cache.put(key, prepared, pose_stack, (-5.0,), metadata={"test": True})
    loaded = cache.get(key, prepared, device)
    assert loaded is not None
    loaded_ps, loaded_energies = loaded
    assert loaded_energies == (-5.0,)
    assert torch.equal(loaded_ps.coords, pose_stack.coords)

    # Full Phase-2 scoring runs cleanly on the surrogate-disambiguated PoseStack.
    results, stats = score_phase2_ensemble(
        prepared=prepared,
        ensemble_pose_stack=pose_stack,
        mutation_sets=[parse_mutation_set("H:A3W")],
        config=Phase2Config(max_min_iter=10, seed=0),
        device=device,
    )
    assert len(results) == 1
    assert np.isfinite(results[0].ddg_raw)
    assert stats.max_abs_exterior_drift == 0.0

    # Block alignment validator raises ValidationError when tmol drops or leaves blocks unassigned.
    dropped_ps = SimpleNamespace(
        max_n_blocks=len(prepared.numbering_map) - 1,
        block_type_ind64=torch.zeros((1, len(prepared.numbering_map) - 1), dtype=torch.int64),
    )
    with pytest.raises(ValidationError) as drop_exc:
        _validate_pose_stack_block_alignment(dropped_ps, prepared)
    assert drop_exc.value.exit_code == 3
    assert "--hetatm-policy warn_and_strip" in drop_exc.value.hint

    unassigned_bt = torch.zeros((1, len(prepared.numbering_map)), dtype=torch.int64)
    unassigned_bt[0, -1] = -1
    unassigned_ps = SimpleNamespace(
        max_n_blocks=len(prepared.numbering_map),
        block_type_ind64=unassigned_bt,
    )
    with pytest.raises(ValidationError) as unassigned_exc:
        _validate_pose_stack_block_alignment(unassigned_ps, prepared)
    assert unassigned_exc.value.exit_code == 3
    assert "--hetatm-policy warn_and_strip" in unassigned_exc.value.hint


def test_phase2_glycan_shell_fa_rep_ramp_validation_and_shell_targeting(
    mini_interface_with_hetatm_pdb: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import boundry.scoring.phase2 as phase2_mod

    # Validation & normalization
    assert Phase2Config(glycan_shell_fa_rep_ramp=None).glycan_shell_fa_rep_ramp is None
    assert Phase2Config(glycan_shell_fa_rep_ramp=(1.0,)).glycan_shell_fa_rep_ramp == (1.0,)
    assert Phase2Config(
        glycan_shell_fa_rep_ramp=cast(Any, [0.25, 1.0])
    ).glycan_shell_fa_rep_ramp == (0.25, 1.0)

    with pytest.raises(TypeError, match="glycan_shell_fa_rep_ramp"):
        Phase2Config(glycan_shell_fa_rep_ramp=cast(Any, "0.25,1.0"))
    for bad_ramp in ((), (0.0, 1.0), (1.2, 1.0), (0.25, 0.8), (True, 1.0)):
        with pytest.raises(ValueError, match="glycan_shell_fa_rep_ramp"):
            Phase2Config(glycan_shell_fa_rep_ramp=cast(Any, bad_ramp))

    device = torch.device("cpu")
    prep_gly = _prepare_mini_complex(
        mini_interface_with_hetatm_pdb, hetatm_policy=HetatmPolicy.PRESERVE_GLYCANS
    )
    ps_gly = build_pose_stack_from_prepared(
        prep_gly, torch.as_tensor(prep_gly.atom_array.coord, dtype=torch.float32), device
    )

    prep_strip = _prepare_mini_complex(
        mini_interface_with_hetatm_pdb, hetatm_policy=HetatmPolicy.WARN_AND_STRIP
    )
    ps_strip = build_pose_stack_from_prepared(
        prep_strip, torch.as_tensor(prep_strip.atom_array.coord, dtype=torch.float32), device
    )

    observed_ramps: list[tuple[float, ...]] = []
    real_eval = phase2_mod._evaluate_branch_chunks

    def _spy_eval(*args: Any, **kwargs: Any) -> Any:
        observed_ramps.append(kwargs["config"].fa_rep_ramp)
        return real_eval(*args, **kwargs)

    monkeypatch.setattr(phase2_mod, "_evaluate_branch_chunks", _spy_eval)

    # 1) Glycan inside shell + fa_rep_ramp=(1.0,) -> WT & Mutant both use (0.25, 1.0)
    res_gly, stats_gly = score_phase2_ensemble(
        prepared=prep_gly,
        ensemble_pose_stack=ps_gly,
        mutation_sets=[parse_mutation_set("H:A3W")],
        config=Phase2Config(max_min_iter=5, seed=0, glycan_shell_fa_rep_ramp=(0.25, 1.0)),
        device=device,
    )
    assert observed_ramps == [(0.25, 1.0), (0.25, 1.0)]
    assert np.isfinite(res_gly[0].ddg_raw)
    assert stats_gly.max_abs_exterior_drift == 0.0

    # 2) Already-ramped fa_rep_ramp=(0.02, 0.25, 0.55, 1.0) is NOT overridden
    observed_ramps.clear()
    score_phase2_ensemble(
        prepared=prep_gly,
        ensemble_pose_stack=ps_gly,
        mutation_sets=[parse_mutation_set("H:A3W")],
        config=Phase2Config(
            max_min_iter=2,
            seed=0,
            fa_rep_ramp=(0.02, 0.25, 0.55, 1.0),
            glycan_shell_fa_rep_ramp=(0.25, 1.0),
        ),
        device=device,
    )
    assert observed_ramps == [(0.02, 0.25, 0.55, 1.0), (0.02, 0.25, 0.55, 1.0)]

    # 3) Protein-only shell (no glycan) keeps fa_rep_ramp=(1.0,)
    observed_ramps.clear()
    score_phase2_ensemble(
        prepared=prep_strip,
        ensemble_pose_stack=ps_strip,
        mutation_sets=[parse_mutation_set("H:A3W")],
        config=Phase2Config(max_min_iter=2, seed=0, glycan_shell_fa_rep_ramp=(0.25, 1.0)),
        device=device,
    )
    assert observed_ramps == [(1.0,), (1.0,)]


