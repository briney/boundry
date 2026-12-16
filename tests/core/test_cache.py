from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import biotite.structure as struc
import numpy as np
import pytest
import tmol
import torch
from tmol.pose._pose_stack_builder import PoseStackBuilder

from boundry.core.cache import EnsembleCache
from boundry.core.prep import prepare_complex
from boundry.core.types import ComplexSpec, CovalentLink, HetatmPolicy
from boundry.ensembles import (
    OpenMMMdConfig,
    OpenMMMdFastRelaxConfig,
    parse_protocol_config,
    resolve_interface_active_region,
)
from boundry.scoring.phase2 import build_pose_stack_from_prepared


def _make_histidine_interface_pdb(path: Path) -> Path:
    path.write_text(
        """\
ATOM      1  N   SER H   1       0.000  -0.000   0.000  1.00  0.00           N  
ATOM      2  CA  SER H   1       1.458   0.000   0.000  1.00  0.00           C  
ATOM      3  C   SER H   1       2.009   1.420   0.000  1.00  0.00           C  
ATOM      4  O   SER H   1       1.540   2.278  -0.748  1.00  0.00           O  
ATOM      5  CB  SER H   1       1.980  -0.754  -1.207  1.00  0.00           C  
ATOM      6  OG  SER H   1       0.925  -1.243  -1.989  1.00  0.00           O  
ATOM      7  N   HIS H   2       3.007   1.662   0.843  1.00  0.00           N  
ATOM      8  CA  HIS H   2       3.624   2.980   0.942  1.00  0.00           C  
ATOM      9  C   HIS H   2       5.143   2.875   0.976  1.00  0.00           C  
ATOM     10  O   HIS H   2       5.702   2.041   1.688  1.00  0.00           O  
ATOM     11  CB  HIS H   2       3.115   3.717   2.182  1.00  0.00           C  
ATOM     12  CG  HIS H   2       2.115   2.926   2.996  1.00  0.00           C  
ATOM     13  ND1 HIS H   2       1.743   1.653   2.589  1.00  0.00           N  
ATOM     14  CD2 HIS H   2       1.570   3.473   4.148  1.00  0.00           C  
ATOM     15  CE1 HIS H   2       0.829   0.930   3.332  1.00  0.00           C  
ATOM     16  NE2 HIS H   2       0.657   2.751   4.891  1.00  0.00           N  
ATOM     17  N   ALA H   3       5.807   3.727   0.202  1.00  0.00           N  
ATOM     18  CA  ALA H   3       7.264   3.732   0.142  1.00  0.00           C  
ATOM     19  C   ALA H   3       7.813   5.151   0.211  1.00  0.00           C  
ATOM     20  O   ALA H   3       7.313   6.054  -0.459  1.00  0.00           O  
ATOM     21  CB  ALA H   3       7.745   3.040  -1.125  1.00  0.00           C  
TER
ATOM     22  N   ALA A   1       5.500   3.200  -3.500  1.00  0.00           N  
ATOM     23  CA  ALA A   1       6.958   3.200  -3.500  1.00  0.00           C  
ATOM     24  C   ALA A   1       7.509   4.620  -3.500  1.00  0.00           C  
ATOM     25  O   ALA A   1       7.040   5.478  -4.248  1.00  0.00           O  
ATOM     26  CB  ALA A   1       7.480   2.446  -4.707  1.00  0.00           C  
END
"""
    )
    return path


def test_ensemble_cache_roundtrip_bit_exact_and_tautomer_safe(tmp_path: Path):
    pdb_path = _make_histidine_interface_pdb(tmp_path / "his_complex.pdb")
    prepared = prepare_complex(
        ComplexSpec(structure_path=pdb_path, paratope_chains=("H",), antigen_chains=("A",))
    )
    device = torch.device("cpu")
    base_coords = torch.as_tensor(prepared.atom_array.coord, dtype=torch.float32)
    ps_his = build_pose_stack_from_prepared(prepared, base_coords, device)

    # Frame 1 uses HIS_D (HD1 instead of HE2), frame 2 uses HIS_POS (both HD1 and HE2, larger atom width).
    arr = prepared.atom_array.copy()
    hd1 = struc.Atom(
        [2.05, 1.25, 1.75],
        chain_id="H",
        res_id=2,
        ins_code="",
        res_name="HIS",
        atom_name="HD1",
        element="H",
    )
    he2 = struc.Atom(
        [0.05, 3.05, 5.65],
        chain_id="H",
        res_id=2,
        ins_code="",
        res_name="HIS",
        atom_name="HE2",
        element="H",
    )
    insert_pos = int(np.flatnonzero((arr.chain_id == "H") & (arr.res_id == 2))[-1]) + 1
    arr_his_d = struc.concatenate([arr[:insert_pos], struc.array([hd1]), arr[insert_pos:]])
    arr_his_pos = struc.concatenate([arr[:insert_pos], struc.array([hd1, he2]), arr[insert_pos:]])

    ps_his_d = tmol.pose_stack_from_atom_array(arr_his_d, optimize_hydrogens=False, device=device)
    ps_his_pos = tmol.pose_stack_from_atom_array(arr_his_pos, optimize_hydrogens=False, device=device)

    his_d_stack = PoseStackBuilder.from_poses([ps_his, ps_his_d], device=device)
    pbt = his_d_stack.packed_block_types
    assert pbt.active_block_types[int(his_d_stack.block_type_ind64[0, 1].item())].name == "HIS"
    assert pbt.active_block_types[int(his_d_stack.block_type_ind64[1, 1].item())].name == "HIS_D"

    sfxn = tmol.beta2016_score_function(device=device)
    orig_energies = tuple(
        float(val)
        for val in sfxn.render_whole_pose_scoring_module(his_d_stack, cuda_graph=False)(
            his_d_stack.coords.detach().to(torch.float64)
        )
        .detach()
        .tolist()
    )

    cache_dir = tmp_path / "cache"
    cache = EnsembleCache(cache_dir)
    active = resolve_interface_active_region(prepared, radius_angstrom=12.0)
    cfg = OpenMMMdConfig(solvent="gbn2", num_frames=2, seed=5)
    key = cache.compute_key(prepared, cfg.cache_config_dict(), active)

    out_path = cache.put(
        key,
        prepared,
        his_d_stack,
        orig_energies,
        metadata={"protocol": cfg.protocol.value},
    )
    assert out_path.exists()
    assert list(cache_dir.glob("*.tmp*")) == []

    loaded = cache.get(key, prepared, device)
    assert loaded is not None
    loaded_ps, loaded_energies = loaded
    assert loaded_energies == orig_energies
    assert torch.equal(loaded_ps.coords, his_d_stack.coords)
    assert torch.equal(loaded_ps.block_type_ind64, his_d_stack.block_type_ind64)
    assert torch.equal(loaded_ps.block_coord_offset64, his_d_stack.block_coord_offset64)
    assert loaded_ps.pdb_info.atom_occupancy.shape == (
        his_d_stack.n_poses,
        his_d_stack.coords.shape[1],
    )
    assert loaded_ps.pdb_info.atom_b_factor.shape == (
        his_d_stack.n_poses,
        his_d_stack.coords.shape[1],
    )

    reloaded_energies = (
        sfxn.render_whole_pose_scoring_module(loaded_ps, cuda_graph=False)(
            loaded_ps.coords.detach().to(torch.float64)
        )
        .detach()
        .tolist()
    )
    assert reloaded_energies == pytest.approx(list(orig_energies), abs=1e-6)

    # Also verify restoring a PoseStack whose max_n_pose_atoms differs from base_ps (HIS vs HIS_POS).
    pos_stack = PoseStackBuilder.from_poses([ps_his, ps_his_pos], device=device)
    assert pos_stack.coords.shape[1] != ps_his.coords.shape[1]
    pos_energies = tuple(
        float(val)
        for val in sfxn.render_whole_pose_scoring_module(pos_stack, cuda_graph=False)(
            pos_stack.coords.detach().to(torch.float64)
        )
        .detach()
        .tolist()
    )
    pos_key = cache.compute_key(prepared, {"tag": "his_pos"}, active)
    cache.put(pos_key, prepared, pos_stack, pos_energies, metadata={})
    loaded_pos = cache.get(pos_key, prepared, device)
    assert loaded_pos is not None
    loaded_pos_ps, _ = loaded_pos
    assert torch.equal(loaded_pos_ps.coords, pos_stack.coords)
    assert torch.equal(loaded_pos_ps.block_type_ind64, pos_stack.block_type_ind64)
    assert loaded_pos_ps.pdb_info.atom_occupancy.shape == (
        pos_stack.n_poses,
        pos_stack.coords.shape[1],
    )
    assert loaded_pos_ps.pdb_info.atom_b_factor.shape == (
        pos_stack.n_poses,
        pos_stack.coords.shape[1],
    )
    pos_reloaded_energies = (
        sfxn.render_whole_pose_scoring_module(loaded_pos_ps, cuda_graph=False)(
            loaded_pos_ps.coords.detach().to(torch.float64)
        )
        .detach()
        .tolist()
    )
    assert pos_reloaded_energies == pytest.approx(list(pos_energies), abs=1e-6)


def test_ensemble_cache_key_invariance_and_invalidation(
    tmp_path: Path,
    mini_interface_with_hetatm_pdb: Path,
):
    prepared = prepare_complex(
        ComplexSpec(
            structure_path=mini_interface_with_hetatm_pdb,
            paratope_chains=("H",),
            antigen_chains=("A",),
        ),
        hetatm_policy=HetatmPolicy.PRESERVE,
    )
    cache = EnsembleCache(tmp_path / "cache")
    active = resolve_interface_active_region(prepared, radius_angstrom=12.0)

    cfg_a = parse_protocol_config("A-gbn2")
    cfg_d = parse_protocol_config("D-gbn2")
    assert isinstance(cfg_a, OpenMMMdConfig)
    assert isinstance(cfg_d, OpenMMMdFastRelaxConfig)

    key_a_1 = cache.compute_key(prepared, cfg_a.cache_config_dict(), active)
    key_a_2 = cache.compute_key(prepared, cfg_a.cache_config_dict(), active)
    key_d = cache.compute_key(prepared, cfg_d.cache_config_dict(), active)
    assert len(key_a_1) == 64
    assert key_a_1 == key_a_2
    assert key_a_1 == key_d

    # Distinct keys when active_region_indices, seed, solvent, coords, or covalent_links change.
    assert cache.compute_key(prepared, cfg_a.cache_config_dict(), active - {0}) != key_a_1
    assert (
        cache.compute_key(
            prepared,
            parse_protocol_config("A-gbn2", seed=123).cache_config_dict(),
            active,
        )
        != key_a_1
    )
    assert (
        cache.compute_key(
            prepared,
            parse_protocol_config("A-tip3p").cache_config_dict(),
            active,
        )
        != key_a_1
    )

    perturbed_arr = prepared.atom_array.copy()
    perturbed_arr.coord[0, 0] += 0.05
    prepared_shifted = replace(prepared, atom_array=perturbed_arr)
    assert cache.compute_key(prepared_shifted, cfg_a.cache_config_dict(), active) != key_a_1

    prepared_linked = replace(
        prepared,
        covalent_links=(CovalentLink(0, "OG", 1, "CB", "test"),),
    )
    assert cache.compute_key(prepared_linked, cfg_a.cache_config_dict(), active) != key_a_1

    # Cache miss and corruption resilience (must return None, never raise pickle errors).
    device = torch.device("cpu")
    assert cache.get(key_a_1, prepared, device) is None

    coords = torch.as_tensor(prepared.atom_array.coord, dtype=torch.float32)
    ps = build_pose_stack_from_prepared(prepared, coords, device)
    cache.put(key_a_1, prepared, ps, (-1.5,), metadata={"ok": True})
    assert cache.get(key_a_1, prepared, device) is not None

    # Mismatched structure against same key triggers miss.
    diff_prep = replace(
        prepared,
        block_types=("GLY", *prepared.block_types[1:]),
    )
    assert cache.get(key_a_1, diff_prep, device) is None

    # Missing .meta.json returns None.
    meta_path = cache.cache_dir / f"{key_a_1}.meta.json"
    meta_bytes = meta_path.read_bytes()
    meta_path.unlink()
    assert cache.get(key_a_1, prepared, device) is None

    # Corrupted .meta.json returns None.
    meta_path.write_text("{corrupt json")
    assert cache.get(key_a_1, prepared, device) is None

    # Restore valid .meta.json, corrupt .tensors.npz with random bytes -> returns None.
    meta_path.write_bytes(meta_bytes)
    tensors_path = cache.cache_dir / f"{key_a_1}.tensors.npz"
    tensors_path.write_bytes(b"not a valid zip npz file")
    assert cache.get(key_a_1, prepared, device) is None

    # Object-pickled .npz array must be rejected cleanly by allow_pickle=False without raising.
    with open(tensors_path, "wb") as handle:
        np.savez(handle, coords=np.array([{"evil": "pickle"}], dtype=object))
    assert cache.get(key_a_1, prepared, device) is None

    # Invalid metadata schema returns None.
    bad_meta = json.loads(meta_bytes.decode("utf-8"))
    bad_meta["num_frames"] = 999
    meta_path.write_text(json.dumps(bad_meta))
    assert cache.get(key_a_1, prepared, device) is None

    # Stale v1 cache metadata misses cleanly.
    stale_meta = json.loads(meta_bytes.decode("utf-8"))
    stale_meta["cache_version"] = "v1"
    meta_path.write_text(json.dumps(stale_meta))
    assert cache.get(key_a_1, prepared, device) is None

    # Config dict containing NaN is rejected by allow_nan=False.
    with pytest.raises(ValueError):
        cache.compute_key(prepared, {"bad_float": float("nan")}, active)


def test_ensemble_cache_restores_divergent_inter_residue_connections_and_bondsep(
    tmp_path: Path,
):
    pdb_path = tmp_path / "conn_break.pdb"
    pdb_path.write_text(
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
ATOM     12  N   GLY H   3       5.807   3.727   0.202  1.00  0.00           N  
ATOM     13  CA  GLY H   3       7.264   3.732   0.142  1.00  0.00           C  
ATOM     14  C   GLY H   3       7.813   5.151   0.211  1.00  0.00           C  
ATOM     15  O   GLY H   3       7.313   6.054  -0.459  1.00  0.00           O  
TER
ATOM     16  N   ALA A   1       5.500   3.200  -3.500  1.00  0.00           N  
ATOM     17  CA  ALA A   1       6.958   3.200  -3.500  1.00  0.00           C  
ATOM     18  C   ALA A   1       7.509   4.620  -3.500  1.00  0.00           C  
ATOM     19  O   ALA A   1       7.040   5.478  -4.248  1.00  0.00           O  
ATOM     20  CB  ALA A   1       7.480   2.446  -4.707  1.00  0.00           C  
END
"""
    )
    prepared = prepare_complex(
        ComplexSpec(structure_path=pdb_path, paratope_chains=("H",), antigen_chains=("A",))
    )
    device = torch.device("cpu")
    base_coords = torch.as_tensor(prepared.atom_array.coord, dtype=torch.float32)
    ps_conn = build_pose_stack_from_prepared(prepared, base_coords, device)

    # Sever the H:2 -> H:3 polymer connection so inter_residue_connections and bondsep diverge from base_ps.
    res_not_conn = torch.zeros((1, len(prepared.numbering_map), 2), dtype=torch.bool)
    res_not_conn[0, 1, 1] = True
    res_not_conn[0, 2, 0] = True
    ps_severed = tmol.pose_stack_from_atom_array(
        prepared.atom_array,
        optimize_hydrogens=False,
        res_not_connected=res_not_conn,
        device=device,
    )
    multi_ps = PoseStackBuilder.from_poses([ps_conn, ps_severed], device=device)
    assert not torch.equal(
        multi_ps.inter_residue_connections[1],
        ps_conn.inter_residue_connections[0],
    )
    assert not torch.equal(
        multi_ps.inter_block_bondsep.to_dense()[1],
        ps_conn.inter_block_bondsep.to_dense()[0],
    )

    sfxn = tmol.beta2016_score_function(device=device)
    orig_energies = tuple(
        float(val)
        for val in sfxn.render_whole_pose_scoring_module(multi_ps, cuda_graph=False)(
            multi_ps.coords.detach().to(torch.float64)
        )
        .detach()
        .tolist()
    )
    assert abs(orig_energies[0] - orig_energies[1]) > 1.0

    cache = EnsembleCache(tmp_path / "irc_cache")
    active = resolve_interface_active_region(prepared, radius_angstrom=12.0)
    key = cache.compute_key(prepared, {"tag": "severed_conn"}, active)
    cache.put(key, prepared, multi_ps, orig_energies, metadata={})

    loaded = cache.get(key, prepared, device)
    assert loaded is not None
    loaded_ps, loaded_energies = loaded
    assert loaded_energies == orig_energies
    assert torch.equal(loaded_ps.inter_residue_connections, multi_ps.inter_residue_connections)
    assert torch.equal(
        loaded_ps.inter_residue_connections64, multi_ps.inter_residue_connections64
    )
    assert torch.equal(
        loaded_ps.inter_block_bondsep.near_blocks,
        multi_ps.inter_block_bondsep.near_blocks,
    )
    assert torch.equal(
        loaded_ps.inter_block_bondsep.bondsep,
        multi_ps.inter_block_bondsep.bondsep,
    )
    assert torch.equal(
        loaded_ps.inter_block_bondsep.to_dense(),
        multi_ps.inter_block_bondsep.to_dense(),
    )

    reloaded_energies = (
        sfxn.render_whole_pose_scoring_module(loaded_ps, cuda_graph=False)(
            loaded_ps.coords.detach().to(torch.float64)
        )
        .detach()
        .tolist()
    )
    assert reloaded_energies == pytest.approx(list(orig_energies), abs=1e-6)

    # Corrupted out-of-bounds or missing inter_residue_connections must trigger clean cache miss.
    tensors_path = cache.cache_dir / f"{key}.tensors.npz"
    with np.load(tensors_path, allow_pickle=False) as archive:
        saved = {name: archive[name] for name in archive.files}

    bad_irc = saved["inter_residue_connections"].copy()
    bad_irc[0, 0, 0, 0] = 999
    with open(tensors_path, "wb") as handle:
        np.savez(handle, **{**saved, "inter_residue_connections": bad_irc})
    assert cache.get(key, prepared, device) is None

    without_irc = {k: v for k, v in saved.items() if k != "inter_residue_connections"}
    with open(tensors_path, "wb") as handle:
        np.savez(handle, **without_irc)
    assert cache.get(key, prepared, device) is None
