from __future__ import annotations

import ast
import builtins
from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import _CHAIN_A_LINES, _CHAIN_H_LINES

from boundry.core.cache import EnsembleCache
from boundry.core.errors import RuntimeEnvironmentError
from boundry.core.prep import prepare_complex
from boundry.core.types import ComplexSpec, HetatmPolicy, parse_mutation_set
from boundry.ensembles.base import (
    EnsembleGenerator,
    OpenMMMdConfig,
    OpenMMMdFastRelaxConfig,
)
from boundry.ensembles.openmm_md import (
    OpenMMMdFastRelaxGenerator,
    OpenMMMdGenerator,
    _add_positional_restraints,
    _chain_break_flanking_blocks,
    _reimage_complex_coords,
    _reimage_solute_frame_nm,
    _select_openmm_platform,
    _solute_frames_to_pose_stack,
    _write_prepared_pdb_for_pdbfixer,
)
from boundry.scoring.phase2 import (
    Phase2Config,
    _build_block_type_metadata,
    _map_pose_atoms_to_blocks,
    score_phase2_ensemble,
)

# Small 2-chain complex containing HIS (H:2) and an inter-chain disulfide CYS(H:3)-CYS(A:1).
_HIS_DISULFIDE_PDB_LINES: tuple[str, ...] = (
    "ATOM      1  N   ALA H   1       0.000   0.000   0.000  1.00  0.00           N  ",
    "ATOM      2  CA  ALA H   1       1.458   0.000   0.000  1.00  0.00           C  ",
    "ATOM      3  C   ALA H   1       2.009   1.420   0.000  1.00  0.00           C  ",
    "ATOM      4  O   ALA H   1       1.540   2.278  -0.748  1.00  0.00           O  ",
    "ATOM      5  CB  ALA H   1       1.980  -0.754  -1.207  1.00  0.00           C  ",
    "ATOM      6  N   HIS H   2       3.007   1.662   0.843  1.00  0.00           N  ",
    "ATOM      7  CA  HIS H   2       3.624   2.980   0.942  1.00  0.00           C  ",
    "ATOM      8  C   HIS H   2       5.143   2.875   0.976  1.00  0.00           C  ",
    "ATOM      9  O   HIS H   2       5.702   2.041   1.688  1.00  0.00           O  ",
    "ATOM     10  CB  HIS H   2       3.115   3.717   2.182  1.00  0.00           C  ",
    "ATOM     11  CG  HIS H   2       2.115   2.926   2.996  1.00  0.00           C  ",
    "ATOM     12  ND1 HIS H   2       1.743   1.653   2.589  1.00  0.00           N  ",
    "ATOM     13  CD2 HIS H   2       1.570   3.473   4.148  1.00  0.00           C  ",
    "ATOM     14  CE1 HIS H   2       0.829   0.930   3.332  1.00  0.00           C  ",
    "ATOM     15  NE2 HIS H   2       0.657   2.751   4.891  1.00  0.00           N  ",
    "ATOM     16  N   CYS H   3       5.807   3.727   0.202  1.00  0.00           N  ",
    "ATOM     17  CA  CYS H   3       7.264   3.732   0.142  1.00  0.00           C  ",
    "ATOM     18  C   CYS H   3       7.813   5.151   0.211  1.00  0.00           C  ",
    "ATOM     19  O   CYS H   3       7.313   6.054  -0.459  1.00  0.00           O  ",
    "ATOM     20  CB  CYS H   3       7.745   3.040  -1.125  1.00  0.00           C  ",
    "ATOM     21  SG  CYS H   3       7.200   3.800  -2.650  1.00  0.00           S  ",
    "ATOM     22  N   CYS A   1      10.800   3.800  -2.650  1.00  0.00           N  ",
    "ATOM     23  CA  CYS A   1      10.200   3.800  -1.300  1.00  0.00           C  ",
    "ATOM     24  C   CYS A   1      11.000   2.900  -0.400  1.00  0.00           C  ",
    "ATOM     25  O   CYS A   1      12.200   3.100  -0.300  1.00  0.00           O  ",
    "ATOM     26  CB  CYS A   1       8.750   3.400  -1.500  1.00  0.00           C  ",
    "ATOM     27  SG  CYS A   1       8.400   3.400  -3.250  1.00  0.00           S  ",
    "ATOM     28  N   ALA A   2      10.400   1.900   0.250  1.00  0.00           N  ",
    "ATOM     29  CA  ALA A   2      11.100   1.000   1.150  1.00  0.00           C  ",
    "ATOM     30  C   ALA A   2      10.200  -0.200   1.400  1.00  0.00           C  ",
    "ATOM     31  O   ALA A   2       9.000  -0.100   1.150  1.00  0.00           O  ",
    "ATOM     32  CB  ALA A   2      11.500   1.700   2.450  1.00  0.00           C  ",
    "END",
)


def _require_openmm():
    openmm = pytest.importorskip("openmm")
    pdbfixer = pytest.importorskip("pdbfixer")
    return openmm, pdbfixer


def _min_inter_partner_heavy_distance(pose_stack, prepared) -> list[float]:
    bt_meta = _build_block_type_metadata(pose_stack.packed_block_types, pose_stack.device)
    atom_block_idx, is_heavy = _map_pose_atoms_to_blocks(pose_stack, bt_meta)
    para_blocks = torch.tensor(
        sorted(prepared.paratope_block_indices), dtype=torch.long, device=pose_stack.device
    )
    anti_blocks = torch.tensor(
        sorted(prepared.antigen_block_indices), dtype=torch.long, device=pose_stack.device
    )

    per_frame: list[float] = []
    for f_idx in range(pose_stack.n_poses):
        heavy_mask = is_heavy[f_idx]
        blocks_f = atom_block_idx[f_idx]
        para_mask = heavy_mask & torch.isin(blocks_f, para_blocks)
        anti_mask = heavy_mask & torch.isin(blocks_f, anti_blocks)
        para_coords = pose_stack.coords[f_idx, para_mask].to(torch.float64)
        anti_coords = pose_stack.coords[f_idx, anti_mask].to(torch.float64)
        dists = torch.cdist(
            para_coords, anti_coords, compute_mode="donot_use_mm_for_euclid_dist"
        )
        per_frame.append(float(dists.min().item()))
    return per_frame


def test_openmm_md_missing_dependency_raises_runtime_environment_error(
    mini_interface_pdb: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    module_path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "boundry"
        / "ensembles"
        / "openmm_md.py"
    )
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    top_level_imports: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_level_imports.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_level_imports.add(node.module.split(".")[0])
    assert "openmm" not in top_level_imports
    assert "pdbfixer" not in top_level_imports

    prepared = prepare_complex(
        ComplexSpec(
            structure_path=mini_interface_pdb,
            paratope_chains=("H",),
            antigen_chains=("A",),
        )
    )

    real_import = builtins.__import__

    def _blocked_openmm_import(name, globals=None, locals=None, fromlist=(), level=0):
        root = name.split(".")[0]
        if root in {"openmm", "pdbfixer"}:
            raise ImportError(f"Simulated missing optional dependency: {name}")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _blocked_openmm_import)

    with pytest.raises(RuntimeEnvironmentError) as exc_a:
        OpenMMMdGenerator(
            OpenMMMdConfig(num_frames=1, equilibration_steps=1, production_steps=1, settle_max_iter=0)
        ).generate(prepared, torch.device("cpu"))
    assert exc_a.value.exit_code == 4
    assert "boundry[md]" in exc_a.value.hint

    with pytest.raises(RuntimeEnvironmentError) as exc_d:
        OpenMMMdFastRelaxGenerator(
            OpenMMMdFastRelaxConfig(
                md_config=OpenMMMdConfig(
                    num_frames=1, equilibration_steps=1, production_steps=1, settle_max_iter=0
                )
            )
        ).generate(prepared, torch.device("cpu"))
    assert exc_d.value.exit_code == 4
    assert "boundry[md]" in exc_d.value.hint


def test_openmm_md_gbn2_cpu_micro_md_and_tmol_settle(mini_interface_pdb: Path):
    _require_openmm()
    prepared = prepare_complex(
        ComplexSpec(
            structure_path=mini_interface_pdb,
            paratope_chains=("H",),
            antigen_chains=("A",),
        )
    )
    device = torch.device("cpu")
    cfg = OpenMMMdConfig(
        solvent="gbn2",
        num_frames=2,
        equilibration_steps=10,
        production_steps=20,
        settle_max_iter=10,
        seed=0,
    )
    gen = OpenMMMdGenerator(cfg)
    assert isinstance(gen, EnsembleGenerator)

    res = gen.generate(prepared, device)
    assert res.cache_hit is False
    assert res.cache_key is None
    assert res.phase2_override == {}
    assert res.pose_stack.n_poses == 2
    assert res.pose_stack.max_n_blocks == len(prepared.numbering_map)
    assert len(res.frame_energies) == 2
    assert all(np.isfinite(e) for e in res.frame_energies)
    assert not res.pose_stack.coords.requires_grad

    # Verify non-zero backbone motion in active region relative to initial prepared coordinates and across frames.
    bt_meta = _build_block_type_metadata(res.pose_stack.packed_block_types, device)
    pbt = res.pose_stack.packed_block_types
    active_ca_deltas: list[float] = []
    interframe_ca_deltas: list[float] = []
    orig_ca_by_block: dict[int, np.ndarray] = {}
    for b_idx in sorted(res.active_region_indices):
        rid = prepared.numbering_map.to_residue_id(b_idx)
        mask = (
            (prepared.atom_array.chain_id == rid.chain)
            & (prepared.atom_array.res_id == rid.resseq)
            & (prepared.atom_array.ins_code == rid.icode)
            & (prepared.atom_array.atom_name == "CA")
        )
        orig_ca_by_block[b_idx] = np.asarray(prepared.atom_array.coord[mask][0], dtype=np.float64)

        bt0 = pbt.active_block_types[int(res.pose_stack.block_type_ind64[0, b_idx].item())]
        ca_atom_0 = int(res.pose_stack.block_coord_offset64[0, b_idx].item()) + int(
            bt0.atom_to_idx["CA"]
        )
        ca_atom_1 = int(res.pose_stack.block_coord_offset64[1, b_idx].item()) + int(
            pbt.active_block_types[int(res.pose_stack.block_type_ind64[1, b_idx].item())].atom_to_idx[
                "CA"
            ]
        )
        c0 = res.pose_stack.coords[0, ca_atom_0].detach().cpu().numpy().astype(np.float64)
        c1 = res.pose_stack.coords[1, ca_atom_1].detach().cpu().numpy().astype(np.float64)
        active_ca_deltas.append(float(np.linalg.norm(c0 - orig_ca_by_block[b_idx])))
        interframe_ca_deltas.append(float(np.linalg.norm(c1 - c0)))

    assert max(active_ca_deltas) > 1e-3
    assert max(interframe_ca_deltas) > 1e-4

    # Clean Phase-2 scoring on settled OpenMM MD ensemble.
    p2_results, p2_stats = score_phase2_ensemble(
        prepared=prepared,
        ensemble_pose_stack=res.pose_stack,
        mutation_sets=[parse_mutation_set("H:A3A"), parse_mutation_set("H:A3W")],
        config=Phase2Config(max_min_iter=10, seed=0),
        device=device,
    )
    assert len(p2_results) == 2
    assert p2_stats.wt_shell_evaluations == 1
    assert p2_stats.max_abs_exterior_drift == 0.0
    assert abs(p2_results[0].ddg_raw) < 1e-3
    assert np.isfinite(p2_results[1].ddg_raw)
    assert len(p2_results[1].per_frame_ddg) == 2
    assert bt_meta is not None


def test_openmm_md_tip3pfb_pbc_reimaging_keeps_partners_together(mini_interface_pdb: Path):
    _require_openmm()
    # Direct unit test of _reimage_complex_coords shifting an antigen chain by one box vector back into contact.
    para_coords = np.array([[1.0, 1.0, 1.0], [1.2, 1.0, 1.0]], dtype=np.float64)
    anti_contact = np.array([[1.5, 1.0, 1.0], [1.7, 1.0, 1.0]], dtype=np.float64)
    box_vectors = np.diag([4.0, 4.0, 4.0])
    anti_wrapped = anti_contact + box_vectors[0] - box_vectors[1]
    solute_coords = np.vstack([para_coords, anti_wrapped])
    para_mask = np.array([True, True, False, False], dtype=bool)
    chain_groups = [np.array([0, 1]), np.array([2, 3])]

    reimaged = _reimage_complex_coords(solute_coords, box_vectors, para_mask, chain_groups)
    assert np.allclose(reimaged[:2], para_coords, atol=1e-12)
    assert np.allclose(reimaged[2:], anti_contact, atol=1e-12)

    # End-to-end explicit-solvent tip3pfb micro-MD on CPU.
    prepared = prepare_complex(
        ComplexSpec(
            structure_path=mini_interface_pdb,
            paratope_chains=("H",),
            antigen_chains=("A",),
        )
    )
    cfg = OpenMMMdConfig(
        solvent="tip3pfb",
        num_frames=2,
        equilibration_steps=5,
        production_steps=10,
        settle_max_iter=10,
        seed=0,
    )
    res = OpenMMMdGenerator(cfg).generate(prepared, torch.device("cpu"))
    assert res.pose_stack.n_poses == 2
    assert len(res.frame_energies) == 2
    assert all(np.isfinite(e) for e in res.frame_energies)

    min_dists = _min_inter_partner_heavy_distance(res.pose_stack, prepared)
    assert all(d < 8.0 for d in min_dists), f"Split partners across PBC: {min_dists}"


def test_openmm_md_histidine_tautomer_and_disulfide_roundtrip(tmp_path: Path):
    _require_openmm()
    pdb_path = tmp_path / "his_disulfide.pdb"
    pdb_path.write_text("\n".join(_HIS_DISULFIDE_PDB_LINES) + "\n")
    prepared = prepare_complex(
        ComplexSpec(
            structure_path=pdb_path,
            paratope_chains=("H",),
            antigen_chains=("A",),
        )
    )
    assert len(prepared.covalent_links) == 1
    assert prepared.covalent_links[0].link_type == "disulfide"

    device = torch.device("cpu")
    res = OpenMMMdGenerator(
        OpenMMMdConfig(
            solvent="gbn2",
            num_frames=2,
            equilibration_steps=5,
            production_steps=10,
            settle_max_iter=10,
            seed=1,
        )
    ).generate(prepared, device)

    assert res.pose_stack.n_poses == 2
    assert res.pose_stack.max_n_blocks == len(prepared.numbering_map)
    assert all(np.isfinite(e) for e in res.frame_energies)

    pbt = res.pose_stack.packed_block_types
    bt_names = [
        pbt.active_block_types[int(idx)].name
        for idx in res.pose_stack.block_type_ind64[0].tolist()
    ]
    assert bt_names[1] in {"HIS", "HIS_D"}
    assert bt_names[2].startswith("CYD")
    assert bt_names[3].startswith("CYD")

    # Verify Phase-2 mutation scanning works across the HIS and disulfide complex.
    p2_results, _ = score_phase2_ensemble(
        prepared=prepared,
        ensemble_pose_stack=res.pose_stack,
        mutation_sets=[parse_mutation_set("H:H2A")],
        config=Phase2Config(max_min_iter=10, seed=1),
        device=device,
    )
    assert len(p2_results) == 1
    assert np.isfinite(p2_results[0].ddg_raw)

    # Direct unit test of HID / HIE / HIP (dropping HD1) / CYX conversion into tmol PoseStack.
    # Reuse OpenMM coordinates from a temporary single-frame PDBFixer+Modeller pass on the same peptide,
    # then test all three HIS protonation variants (HID, HIE, HIP) and CYX explicit labels.
    base_res_specs: list[tuple[str, list[tuple[int, str, str]]]] = []
    coords_list: list[np.ndarray] = []
    atom_cursor = 0
    from boundry.core.prep import _residue_spans

    spans = _residue_spans(prepared.atom_array)
    # Build minimal valid hydrogens via OpenMM first using a temporary gbn2 build?
    # Actually test directly using prepared's heavy atoms + synthetic H positions for HID/HIE/HIP + CYX.
    for b_idx in range(len(prepared.numbering_map)):
        s, e = int(spans[b_idx]), int(spans[b_idx + 1])
        rname = prepared.block_types[b_idx]
        if rname == "CYS":
            rname = "CYX"
        atoms_b: list[tuple[int, str, str]] = []
        for idx in range(s, e):
            atoms_b.append(
                (
                    atom_cursor,
                    str(prepared.atom_array.atom_name[idx]),
                    str(prepared.atom_array.element[idx]),
                )
            )
            coords_list.append(np.asarray(prepared.atom_array.coord[idx], dtype=np.float32))
            atom_cursor += 1
        if b_idx == 1:
            nd1 = np.asarray(prepared.atom_array.coord[s + 6], dtype=np.float32)
            ne2 = np.asarray(prepared.atom_array.coord[s + 9], dtype=np.float32)
            hd1_idx = atom_cursor
            coords_list.append(nd1 + np.array([0.8, 0.0, 0.0], dtype=np.float32))
            atom_cursor += 1
            he2_idx = atom_cursor
            coords_list.append(ne2 + np.array([0.8, 0.0, 0.0], dtype=np.float32))
            atom_cursor += 1
            his_base_atoms = list(atoms_b)
        base_res_specs.append((rname, atoms_b))

    coords_arr = np.asarray(coords_list, dtype=np.float32)[None, :, :]
    for openmm_his_name, extra_his_atoms, expected_tmol_his in (
        ("HID", [(hd1_idx, "HD1", "H")], "HIS_D"),
        ("HIE", [(he2_idx, "HE2", "H")], "HIS"),
        ("HIP", [(hd1_idx, "HD1", "H"), (he2_idx, "HE2", "H")], "HIS"),
    ):
        variant_specs = list(base_res_specs)
        variant_specs[1] = (openmm_his_name, his_base_atoms + extra_his_atoms)
        ps_var = _solute_frames_to_pose_stack(
            prepared=prepared,
            solute_residues=variant_specs,
            coords_frames_ang=coords_arr,
            device=device,
        )
        assert ps_var.max_n_blocks == len(prepared.numbering_map)
        var_names = [
            ps_var.packed_block_types.active_block_types[int(idx)].name
            for idx in ps_var.block_type_ind64[0].tolist()
        ]
        assert var_names[1] == expected_tmol_his
        assert var_names[2].startswith("CYD")
        assert var_names[3].startswith("CYD")


def test_protocol_d_reuses_protocol_a_cache_and_sets_fa_rep_ramp(
    mini_interface_pdb: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    _require_openmm()
    prepared = prepare_complex(
        ComplexSpec(
            structure_path=mini_interface_pdb,
            paratope_chains=("H",),
            antigen_chains=("A",),
        )
    )
    device = torch.device("cpu")
    cache = EnsembleCache(tmp_path / "shared_md_cache")
    md_cfg = OpenMMMdConfig(
        solvent="gbn2",
        num_frames=2,
        equilibration_steps=5,
        production_steps=10,
        settle_max_iter=10,
        seed=0,
    )
    res_a = OpenMMMdGenerator(md_cfg).generate(prepared, device, cache=cache)
    assert res_a.cache_hit is False
    assert res_a.cache_key is not None

    import boundry.ensembles.openmm_md as openmm_md_mod

    def _fail_if_called(*args, **kwargs):
        raise AssertionError("OpenMM simulation must not run when Protocol A cache hits!")

    monkeypatch.setattr(openmm_md_mod, "_import_openmm", _fail_if_called)

    d_cfg = OpenMMMdFastRelaxConfig(md_config=md_cfg)
    d_gen = OpenMMMdFastRelaxGenerator(d_cfg)
    assert isinstance(d_gen, EnsembleGenerator)

    res_d = d_gen.generate(prepared, device, cache=cache)
    assert res_d.cache_hit is True
    assert res_d.cache_key == res_a.cache_key
    assert res_d.phase2_override["fa_rep_ramp"] == (0.02, 0.25, 0.55, 1.0)
    assert torch.equal(res_d.pose_stack.coords, res_a.pose_stack.coords)
    assert res_d.frame_energies == res_a.frame_energies

    # Verify Protocol D's phase2_override integrates cleanly into score_phase2_ensemble.
    p2_results, p2_stats = score_phase2_ensemble(
        prepared=prepared,
        ensemble_pose_stack=res_d.pose_stack,
        mutation_sets=[parse_mutation_set("H:A3A"), parse_mutation_set("H:A3W")],
        config=Phase2Config(**res_d.phase2_override, max_min_iter=10, seed=0),
        device=device,
    )
    assert len(p2_results) == 2
    assert p2_stats.max_abs_exterior_drift == 0.0
    assert abs(p2_results[0].ddg_raw) < 1e-3
    assert np.isfinite(p2_results[1].ddg_raw)


def test_openmm_md_xray_missing_atoms_chain_break_and_cuda_platform_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    _require_openmm()
    # Build an X-ray-like PDB: no hydrogens, no OXT, missing OG on SER H:1, and a chain break between H:4 and H:5.
    xray_lines: list[str] = []
    for line in _CHAIN_H_LINES:
        if not line.startswith("ATOM  "):
            continue
        elem = line[76:78].strip()
        aname = line[12:16].strip()
        resseq = int(line[22:26])
        if elem == "H" or aname == "OXT":
            continue
        if resseq == 1 and aname == "OG":
            continue
        if resseq >= 5:
            x = float(line[30:38]) + 10.0
            xray_lines.append(f"{line[:30]}{x:8.3f}{line[38:]}")
        else:
            xray_lines.append(line)

    for line in _CHAIN_A_LINES:
        if not line.startswith("ATOM  "):
            continue
        elem = line[76:78].strip()
        aname = line[12:16].strip()
        if elem == "H" or aname == "OXT":
            continue
        xray_lines.append(line)

    pdb_path = tmp_path / "xray_missing_break.pdb"
    pdb_path.write_text("\n".join([*xray_lines, "END", ""]))
    prepared = prepare_complex(
        ComplexSpec(structure_path=pdb_path, paratope_chains=("H",), antigen_chains=("A",))
    )
    assert prepared.chain_break_after_indices == frozenset({3})

    cache = EnsembleCache(tmp_path / "xray_cache")
    cfg = OpenMMMdConfig(
        solvent="gbn2",
        num_frames=2,
        equilibration_steps=5,
        production_steps=10,
        settle_max_iter=10,
        seed=2,
    )
    res = OpenMMMdGenerator(cfg).generate(prepared, torch.device("cpu"), cache=cache)
    assert res.pose_stack.n_poses == 2
    assert res.pose_stack.max_n_blocks == len(prepared.numbering_map)
    assert all(np.isfinite(e) for e in res.frame_energies)

    # Cache hit works even though prepared.atom_array lacked hydrogens, OXT, and SER OG.
    res_cached = OpenMMMdGenerator(cfg).generate(prepared, torch.device("cpu"), cache=cache)
    assert res_cached.cache_hit is True
    assert torch.equal(res_cached.pose_stack.coords, res.pose_stack.coords)

    # CUDA platform selection check (mocked OpenMM Platform object).
    class _FakePlatform:
        @staticmethod
        def getPlatformByName(name: str) -> str:
            return f"platform:{name}"

    class _FakeOpenMM:
        Platform = _FakePlatform

    plat_cuda, props_cuda = _select_openmm_platform(_FakeOpenMM, torch.device("cuda", 2))
    assert plat_cuda == "platform:CUDA"
    assert props_cuda == {"DeviceIndex": "2", "Precision": "mixed"}

    monkeypatch.delenv("OPENMM_CPU_THREADS", raising=False)
    plat_cpu, props_cpu = _select_openmm_platform(_FakeOpenMM, torch.device("cpu"))
    assert plat_cpu == "platform:CPU"
    assert props_cpu == {}

    monkeypatch.setenv("OPENMM_CPU_THREADS", "1")
    plat_cpu_1, props_cpu_1 = _select_openmm_platform(_FakeOpenMM, torch.device("cpu"))
    assert plat_cpu_1 == "platform:CPU"
    assert props_cpu_1 == {"Threads": "1"}


def test_openmm_md_restraints_units_seed_determinism_and_triclinic_pbc(
    mini_interface_pdb: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    openmm, _ = _require_openmm()

    # 1. Verify restraint unit conversion (kcal/mol/A^2 -> kJ/mol/nm^2, A -> nm), active-region exclusion, and chain-break flanking.
    xray_lines: list[str] = []
    for line in _CHAIN_H_LINES:
        if line.startswith("ATOM  "):
            resseq = int(line[22:26])
            if resseq >= 5:
                x = float(line[30:38]) + 10.0
                xray_lines.append(f"{line[:30]}{x:8.3f}{line[38:]}")
            else:
                xray_lines.append(line)
    for line in _CHAIN_A_LINES:
        if line.startswith("ATOM  "):
            xray_lines.append(line)
    brk_path = tmp_path / "restraint_check.pdb"
    brk_path.write_text("\n".join([*xray_lines, "END", ""]))
    prep_brk = prepare_complex(
        ComplexSpec(structure_path=brk_path, paratope_chains=("H",), antigen_chains=("A",))
    )
    assert prep_brk.chain_break_after_indices == frozenset({3})
    flank = _chain_break_flanking_blocks(prep_brk)
    # 3 residues left of break (1,2,3) and 3 right of break (4,5,6).
    assert flank == frozenset({1, 2, 3, 4, 5, 6})

    class _FakeAtom:
        def __init__(self, index: int, name: str) -> None:
            self.index = index
            self.name = name

    class _FakeRes:
        def __init__(self, atoms: list[_FakeAtom]) -> None:
            self._atoms = atoms

        def atoms(self) -> list[_FakeAtom]:
            return self._atoms

    fake_residues = []
    ref_coords: list[list[float]] = []
    cursor = 0
    for b_idx in range(len(prep_brk.numbering_map)):
        res_atoms = []
        for aname in ("N", "CA", "C", "O", "CB"):
            res_atoms.append(_FakeAtom(cursor, aname))
            ref_coords.append([0.1 * b_idx, 0.0, 0.0])
            cursor += 1
        fake_residues.append(_FakeRes(res_atoms))

    fake_sys = openmm.System()
    for _ in range(cursor):
        fake_sys.addParticle(12.0)

    # Active region contains block 0 (unrestrained) and block 2 (overridden by chain-break flanking!).
    active_test = frozenset({0, 2, 8})
    _add_positional_restraints(
        openmm_mod=openmm,
        system=fake_sys,
        solute_residues=fake_residues,
        ref_positions_nm=np.asarray(ref_coords, dtype=np.float64),
        prepared=prep_brk,
        active_region=active_test,
        config=OpenMMMdConfig(
            solvent="gbn2",
            restraint_k_kcal_mol_a2=5.0,
            restraint_flat_bottom_angstrom=0.5,
            chain_break_restraint_k_kcal_mol_a2=10.0,
        ),
    )
    forces = [fake_sys.getForce(i) for i in range(fake_sys.getNumForces())]
    assert len(forces) == 2
    harm_force, flat_force = forces
    # Flanking blocks {1,2,3,4,5,6} x 4 backbone atoms = 24 particles with k = 4184.0 kJ/mol/nm^2.
    assert harm_force.getNumParticles() == 24
    _, harm_params = harm_force.getParticleParameters(0)
    assert harm_params[3] == pytest.approx(4184.0)
    # Exterior blocks not in active_test and not in flank = {7, 9, 10, 11, 12, 13, 14, 15} (8 blocks x 4 = 32).
    assert flat_force.getNumParticles() == 32
    _, flat_params = flat_force.getParticleParameters(0)
    assert flat_params[3] == pytest.approx(2092.0)
    assert flat_params[4] == pytest.approx(0.05)

    # 2. Verify triclinic box + multi-component paratope re-imaging.
    triclinic_box = np.array(
        [[4.0, 0.0, 0.0], [1.0, 4.0, 0.0], [0.0, 0.0, 4.0]], dtype=np.float64
    )
    p0 = np.array([[1.0, 1.0, 1.0]], dtype=np.float64)
    p1_ref = np.array([[1.2, 1.1, 1.0]], dtype=np.float64)
    a0_ref = np.array([[1.4, 1.0, 1.2]], dtype=np.float64)
    shifted = np.vstack(
        [p0, p1_ref + triclinic_box[1], a0_ref - triclinic_box[0] + triclinic_box[1]]
    )
    reimaged = _reimage_solute_frame_nm(
        shifted,
        triclinic_box,
        np.array([True, True, False], dtype=bool),
        [np.array([0]), np.array([1])],
        [np.array([2])],
    )
    assert np.allclose(reimaged, np.vstack([p0, p1_ref, a0_ref]), atol=1e-12)

    # 3. Verify seed=0 is deterministic across runs (under 1 CPU thread so force reduction order is fixed),
    #    different seed produces distinct coords, and chunked settling matches unchunked settling.
    monkeypatch.setenv("OPENMM_CPU_THREADS", "1")
    prepared = prepare_complex(
        ComplexSpec(
            structure_path=mini_interface_pdb,
            paratope_chains=("H",),
            antigen_chains=("A",),
        )
    )
    device = torch.device("cpu")
    det_cfg = OpenMMMdConfig(
        solvent="gbn2",
        num_frames=2,
        equilibration_steps=5,
        production_steps=10,
        settle_max_iter=8,
        seed=0,
    )
    res_1 = OpenMMMdGenerator(det_cfg).generate(prepared, device)
    res_2 = OpenMMMdGenerator(det_cfg).generate(prepared, device)
    assert torch.allclose(res_1.pose_stack.coords, res_2.pose_stack.coords, atol=1e-5)
    assert res_1.frame_energies == pytest.approx(res_2.frame_energies, abs=1e-5)

    res_other = OpenMMMdGenerator(
        OpenMMMdConfig(
            solvent="gbn2",
            num_frames=2,
            equilibration_steps=5,
            production_steps=10,
            settle_max_iter=8,
            seed=7,
        )
    ).generate(prepared, device)
    assert float((res_1.pose_stack.coords - res_other.pose_stack.coords).abs().max().item()) > 1e-3

    import boundry.ensembles.openmm_md as openmm_md_mod

    monkeypatch.setattr(openmm_md_mod, "_resolve_batch_size", lambda **kwargs: 1)
    res_chunked = OpenMMMdGenerator(det_cfg).generate(prepared, device)
    assert torch.allclose(res_chunked.pose_stack.coords, res_1.pose_stack.coords, atol=1e-5)
    assert res_chunked.frame_energies == pytest.approx(res_1.frame_energies, abs=1e-5)


def test_write_prepared_pdb_emits_ter_at_polymer_hetatm_transitions(
    mini_interface_with_hetatm_pdb: Path,
    tmp_path: Path,
):
    # Polymer C-terminus (ALA A 8) followed by same-chain HETATM (NAG A 301).
    prepared = prepare_complex(
        ComplexSpec(
            structure_path=mini_interface_with_hetatm_pdb,
            paratope_chains=("H",),
            antigen_chains=("A",),
        ),
        hetatm_policy=HetatmPolicy.PRESERVE,
    )
    out_pdb = tmp_path / "poly_to_het.pdb"
    _write_prepared_pdb_for_pdbfixer(prepared, out_pdb)

    lines = out_pdb.read_text(encoding="utf-8").splitlines()
    ter_indices = [idx for idx, line in enumerate(lines) if line == "TER"]
    assert len(ter_indices) == 2
    assert "GLY H   8" in lines[ter_indices[0] - 1]
    assert "GLU A   1" in lines[ter_indices[0] + 1]
    assert "ALA A   8" in lines[ter_indices[1] - 1]
    assert lines[ter_indices[1] + 1].startswith("HETATM")
    assert "NAG A 301" in lines[ter_indices[1] + 1]

    # HETATM (ZN A 0) followed by same-chain polymer N-terminus (GLU A 1) also emits TER.
    het_first_pdb = tmp_path / "het_to_poly.pdb"
    het_first_pdb.write_text(
        "\n".join(
            [
                *_CHAIN_H_LINES[:-1],
                "HETATM  900 ZN    ZN A   0      30.000   0.000   0.000  1.00  0.00          ZN  ",
                *_CHAIN_A_LINES[:-1],
                "END",
                "",
            ]
        )
    )
    prep_het_first = prepare_complex(
        ComplexSpec(
            structure_path=het_first_pdb,
            paratope_chains=("H",),
            antigen_chains=("A",),
        ),
        hetatm_policy=HetatmPolicy.PRESERVE,
    )
    out_het_first = tmp_path / "het_to_poly_out.pdb"
    _write_prepared_pdb_for_pdbfixer(prep_het_first, out_het_first)
    het_lines = out_het_first.read_text(encoding="utf-8").splitlines()
    het_ter_indices = [idx for idx, line in enumerate(het_lines) if line == "TER"]
    assert len(het_ter_indices) == 2
    assert "GLY H   8" in het_lines[het_ter_indices[0] - 1]
    assert "ZN A   0" in het_lines[het_ter_indices[0] + 1]
    assert "ZN A   0" in het_lines[het_ter_indices[1] - 1]
    assert "GLU A   1" in het_lines[het_ter_indices[1] + 1]


def test_openmm_md_tip3pfb_r0_zero_restraints_and_chain_break(tmp_path: Path):
    openmm, pdbfixer = _require_openmm()

    # Verify PDBFixer keeps same-chain NAG HETATM separate from polymer chain A via TER.
    with_het_lines = [
        *_CHAIN_H_LINES[:-1],
        *_CHAIN_A_LINES[:-1],
        "HETATM  249  C1  NAG A 301      -1.278   6.870  -0.001  1.00  0.00           C  ",
        "END",
        "",
    ]
    het_path = tmp_path / "het_sep.pdb"
    het_path.write_text("\n".join(with_het_lines))
    prep_het = prepare_complex(
        ComplexSpec(structure_path=het_path, paratope_chains=("H",), antigen_chains=("A",)),
        hetatm_policy=HetatmPolicy.PRESERVE,
    )
    fixer_pdb = tmp_path / "het_sep_fixer.pdb"
    _write_prepared_pdb_for_pdbfixer(prep_het, fixer_pdb)
    fixer = pdbfixer.PDBFixer(filename=str(fixer_pdb))
    assert [[r.name for r in c.residues()] for c in fixer.topology.chains()][2] == ["NAG"]

    # Build a complex with a polymer chain break (H:4 -> H:5) and test tip3pfb r0 == 0.0 restraints.
    brk_lines: list[str] = []
    for line in _CHAIN_H_LINES:
        if line.startswith("ATOM  "):
            resseq = int(line[22:26])
            if resseq >= 5:
                x = float(line[30:38]) + 10.0
                brk_lines.append(f"{line[:30]}{x:8.3f}{line[38:]}")
            else:
                brk_lines.append(line)
    for line in _CHAIN_A_LINES:
        if line.startswith("ATOM  "):
            brk_lines.append(line)

    brk_path = tmp_path / "tip3p_r0_zero_break.pdb"
    brk_path.write_text("\n".join([*brk_lines, "END", ""]))
    prepared = prepare_complex(
        ComplexSpec(structure_path=brk_path, paratope_chains=("H",), antigen_chains=("A",))
    )
    assert prepared.chain_break_after_indices == frozenset({3})

    # 1. Direct periodicdistance^2 (r0 == 0.0) force & minimize check at exact d == 0 on CPU.
    class _FakeAtom:
        def __init__(self, index: int, name: str) -> None:
            self.index = index
            self.name = name

    class _FakeRes:
        def __init__(self, atoms: list[_FakeAtom]) -> None:
            self._atoms = atoms

        def atoms(self) -> list[_FakeAtom]:
            return self._atoms

    fake_residues = []
    ref_coords: list[list[float]] = []
    cursor = 0
    for b_idx in range(len(prepared.numbering_map)):
        res_atoms = []
        for aname in ("N", "CA", "C", "O"):
            res_atoms.append(_FakeAtom(cursor, aname))
            ref_coords.append([1.0 + 0.05 * b_idx, 1.5, 1.5])
            cursor += 1
        fake_residues.append(_FakeRes(res_atoms))

    pbc_sys = openmm.System()
    pbc_sys.setDefaultPeriodicBoxVectors([4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0])
    for _ in range(cursor):
        pbc_sys.addParticle(12.0)

    _add_positional_restraints(
        openmm_mod=openmm,
        system=pbc_sys,
        solute_residues=fake_residues,
        ref_positions_nm=np.asarray(ref_coords, dtype=np.float64),
        prepared=prepared,
        active_region=frozenset({0, 8}),
        config=OpenMMMdConfig(
            solvent="tip3pfb",
            restraint_k_kcal_mol_a2=5.0,
            restraint_flat_bottom_angstrom=0.0,
            chain_break_restraint_k_kcal_mol_a2=10.0,
        ),
    )
    assert pbc_sys.getNumForces() == 1
    harm_force = pbc_sys.getForce(0)
    assert harm_force.usesPeriodicBoundaryConditions()
    assert harm_force.getNumParticles() == 14 * 4  # all 16 residues except active {0, 8}

    ctx = openmm.Context(
        pbc_sys,
        openmm.VerletIntegrator(0.001),
        openmm.Platform.getPlatformByName("CPU"),
    )
    ctx.setPositions(ref_coords)
    st_d0 = ctx.getState(getEnergy=True, getForces=True)
    assert float(st_d0.getPotentialEnergy().value_in_unit(openmm.unit.kilojoules_per_mole)) == 0.0
    forces_d0 = np.asarray(
        st_d0.getForces(asNumpy=True).value_in_unit(
            openmm.unit.kilojoules_per_mole / openmm.unit.nanometer
        ),
        dtype=np.float64,
    )
    assert np.isfinite(forces_d0).all()
    assert np.allclose(forces_d0, 0.0, atol=1e-12)
    openmm.LocalEnergyMinimizer.minimize(ctx)
    pos_min = np.asarray(
        ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(
            openmm.unit.nanometer
        ),
        dtype=np.float64,
    )
    assert np.isfinite(pos_min).all()

    # 2. End-to-end tip3pfb micro-MD on CPU with r0 == 0.0 and chain break.
    cfg = OpenMMMdConfig(
        solvent="tip3pfb",
        num_frames=1,
        equilibration_steps=2,
        production_steps=4,
        restraint_flat_bottom_angstrom=0.0,
        settle_max_iter=5,
        seed=0,
    )
    res = OpenMMMdGenerator(cfg).generate(prepared, torch.device("cpu"))
    assert res.pose_stack.n_poses == 1
    assert res.pose_stack.max_n_blocks == len(prepared.numbering_map)
    assert bool(torch.isfinite(res.pose_stack.coords).all().item())
    assert len(res.frame_energies) == 1
    assert np.isfinite(res.frame_energies[0])


def test_openmm_md_xray_his_ensemble_cache_roundtrip_and_chain_alignment_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    _require_openmm()
    from boundry.scoring.phase2 import build_pose_stack_from_prepared

    pdb_path = tmp_path / "xray_his_cache.pdb"
    pdb_path.write_text("\n".join(_HIS_DISULFIDE_PDB_LINES) + "\n")
    prepared = prepare_complex(
        ComplexSpec(
            structure_path=pdb_path,
            paratope_chains=("H",),
            antigen_chains=("A",),
        )
    )
    device = torch.device("cpu")

    # Verify prepared starts as unprotonated X-ray HIS (tmol defaults to HIS/HIE, no HD1).
    base_ps = build_pose_stack_from_prepared(
        prepared,
        torch.as_tensor(prepared.atom_array.coord, dtype=torch.float32),
        device,
    )
    assert base_ps.packed_block_types.active_block_types[
        int(base_ps.block_type_ind64[0, 1].item())
    ].name == "HIS"

    cache = EnsembleCache(tmp_path / "xray_his_cache")
    cfg = OpenMMMdConfig(
        solvent="gbn2",
        num_frames=2,
        equilibration_steps=5,
        production_steps=10,
        settle_max_iter=8,
        seed=1,
    )
    res1 = OpenMMMdGenerator(cfg).generate(prepared, device, cache=cache)
    assert res1.cache_hit is False
    assert res1.cache_key is not None
    assert res1.pose_stack.n_poses == 2
    pbt = res1.pose_stack.packed_block_types
    traj_his_name = pbt.active_block_types[
        int(res1.pose_stack.block_type_ind64[0, 1].item())
    ].name
    assert traj_his_name in {"HIS", "HIS_D"}
    assert traj_his_name == "HIS_D"

    import boundry.ensembles.openmm_md as openmm_md_mod

    def _forbid_openmm(*_args, **_kwargs):
        raise AssertionError("OpenMM must not run on warm EnsembleCache hit!")

    monkeypatch.setattr(openmm_md_mod, "_import_openmm", _forbid_openmm)
    res2 = OpenMMMdGenerator(cfg).generate(prepared, device, cache=cache)
    assert res2.cache_hit is True
    assert res2.cache_key == res1.cache_key
    assert res2.frame_energies == res1.frame_energies
    assert torch.equal(res2.pose_stack.coords, res1.pose_stack.coords)
    assert torch.equal(res2.pose_stack.block_type_ind64, res1.pose_stack.block_type_ind64)
    assert torch.equal(res2.pose_stack.block_coord_offset64, res1.pose_stack.block_coord_offset64)
    assert torch.equal(
        res2.pose_stack.inter_residue_connections,
        res1.pose_stack.inter_residue_connections,
    )
    assert torch.equal(
        res2.pose_stack.inter_residue_connections64,
        res1.pose_stack.inter_residue_connections64,
    )
    assert torch.equal(
        res2.pose_stack.inter_block_bondsep.near_blocks,
        res1.pose_stack.inter_block_bondsep.near_blocks,
    )
    assert torch.equal(
        res2.pose_stack.inter_block_bondsep.bondsep,
        res1.pose_stack.inter_block_bondsep.bondsep,
    )

    p2_res, p2_stats = score_phase2_ensemble(
        prepared=prepared,
        ensemble_pose_stack=res2.pose_stack,
        mutation_sets=[parse_mutation_set("H:H2A")],
        config=Phase2Config(max_min_iter=5, seed=1),
        device=device,
    )
    assert len(p2_res) == 1
    assert np.isfinite(p2_res[0].ddg_raw)
    assert p2_stats.max_abs_exterior_drift == 0.0
    monkeypatch.undo()

    # Chain-ID alignment guard rejects mismatched 1-char chain ID from OpenMM topology.
    import openmm
    from openmm import app, unit

    class _BadChain:
        def __init__(self, cid: str) -> None:
            self.id = cid

    class _BadRes:
        def __init__(self, orig_res, cid: str) -> None:
            self.id = orig_res.id
            self.insertionCode = orig_res.insertionCode
            self.chain = _BadChain(cid)
            self.name = orig_res.name
            self._orig = orig_res

        def atoms(self):
            return self._orig.atoms()

    class _BadTopology:
        def __init__(self, orig_top) -> None:
            self._orig = orig_top

        def residues(self):
            orig_list = list(self._orig.residues())
            return [_BadRes(orig_list[0], "Z"), *orig_list[1:]]

    class _WrappedModeller:
        def __init__(self, topology, positions) -> None:
            self._inner = app.Modeller(topology, positions)
            self.topology = self._inner.topology

        @property
        def positions(self):
            return self._inner.positions

        def addHydrogens(self, ff, pH=7.0):
            self._inner.addHydrogens(ff, pH=pH)
            self.topology = _BadTopology(self._inner.topology)

    class _WrappedApp:
        def __getattr__(self, name):
            if name == "Modeller":
                return _WrappedModeller
            return getattr(app, name)

    import pdbfixer

    monkeypatch.setattr(
        openmm_md_mod,
        "_import_openmm",
        lambda: (openmm, _WrappedApp(), unit, pdbfixer),
    )
    with pytest.raises(RuntimeError, match="misaligned with prepared.numbering_map"):
        OpenMMMdGenerator(cfg).generate(prepared, device)


def test_openmm_md_strips_partial_nterm_hydrogens_before_pdbfixer(tmp_path: Path):
    _require_openmm()
    # Drop H3 from both N-termini (SER H 1 and GLU A 1), mimicking Rosetta 2-H N-termini.
    partial_lines = [
        line
        for line in (*_CHAIN_H_LINES, *_CHAIN_A_LINES, "END")
        if " H3  SER H   1" not in line and " H3  GLU A   1" not in line
    ]
    pdb_path = tmp_path / "partial_nterm.pdb"
    pdb_path.write_text("\n".join(partial_lines) + "\n")

    prepared = prepare_complex(
        ComplexSpec(
            structure_path=pdb_path,
            paratope_chains=("H",),
            antigen_chains=("A",),
        )
    )

    exported_pdb = tmp_path / "exported_for_pdbfixer.pdb"
    _write_prepared_pdb_for_pdbfixer(prepared, exported_pdb)
    exported_atoms = [
        line for line in exported_pdb.read_text(encoding="utf-8").splitlines() if line.startswith("ATOM  ")
    ]
    assert exported_atoms
    assert all(line[76:78].strip().upper() not in {"H", "D"} for line in exported_atoms)

    device = torch.device("cpu")
    res = OpenMMMdGenerator(
        OpenMMMdConfig(
            solvent="gbn2",
            num_frames=1,
            equilibration_steps=5,
            production_steps=5,
            settle_max_iter=5,
            seed=0,
        )
    ).generate(prepared, device)
    assert res.pose_stack.n_poses == 1
    assert res.pose_stack.max_n_blocks == len(prepared.numbering_map)
    assert all(np.isfinite(e) for e in res.frame_energies)


def _ideal_ala_strand_lines(
    chain: str,
    n_residues: int,
    *,
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    serial_start: int = 1,
) -> tuple[list[str], int]:
    """Build an ideal poly-ALA beta-strand using exact 2-residue repeat geometry from _CHAIN_H_LINES."""
    # Exact heavy-atom template from SER H 1 & TYR H 2 in conftest._CHAIN_H_LINES (ALA heavy atoms only).
    unit_pair = (
        (
            ("N", (0.000, 0.000, 0.000), "N"),
            ("CA", (1.458, 0.000, 0.000), "C"),
            ("C", (2.009, 1.420, 0.000), "C"),
            ("O", (1.540, 2.278, -0.748), "O"),
            ("CB", (1.980, -0.754, -1.207), "C"),
        ),
        (
            ("N", (3.007, 1.662, 0.843), "N"),
            ("CA", (3.624, 2.980, 0.942), "C"),
            ("C", (5.143, 2.875, 0.976), "C"),
            ("O", (5.702, 2.041, 1.688), "O"),
            ("CB", (3.115, 3.717, 2.182), "C"),
        ),
    )
    dv = (5.807, 3.727, 0.202)
    ox, oy, oz = offset
    lines: list[str] = []
    serial = serial_start
    for idx in range(n_residues):
        k_pair = idx // 2
        res_atoms = unit_pair[idx % 2]
        resseq = idx + 1
        for aname, (ax, ay, az), elem in res_atoms:
            x = ox + ax + k_pair * dv[0]
            y = oy + ay + k_pair * dv[1]
            z = oz + az + k_pair * dv[2]
            lines.append(
                f"ATOM  {serial:5d}  {aname:<3s} ALA {chain:1s}{resseq:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {elem:>2s}"
            )
            serial += 1
    lines.append("TER")
    return lines, serial


def test_openmm_md_domain_cropped_multi_segment_antigen_restrains_artificial_cuts(tmp_path: Path):
    _require_openmm()
    from boundry.core.types import ResidueId

    # Build a 20-residue ideal poly-ALA antigen strand A:1..20 alongside two short paratope strands
    # H (near A:1..4) and L (near A:12..14) so domain cropping keeps two separated antigen segments
    # AND trims the C-terminal tail A:15..20 (creating both an internal domain cut and an artificial
    # C-terminal cut).
    lines: list[str] = []
    serial = 1
    h_lines, serial = _ideal_ala_strand_lines("H", 4, offset=(0.0, 0.0, 0.0), serial_start=serial)
    lines.extend(h_lines)
    l_lines, serial = _ideal_ala_strand_lines(
        "L", 3, offset=(5.807 * 6, 3.727 * 6, 0.202 * 6), serial_start=serial
    )
    lines.extend(l_lines)
    a_lines, serial = _ideal_ala_strand_lines("A", 20, offset=(0.0, 0.0, 5.5), serial_start=serial)
    lines.extend(a_lines)
    lines.append("END")

    pdb_path = tmp_path / "domain_crop_md.pdb"
    pdb_path.write_text("\n".join(lines) + "\n")

    prepared = prepare_complex(
        ComplexSpec(
            structure_path=pdb_path,
            paratope_chains=("H", "L"),
            antigen_chains=("A",),
            crop_mode="domains",
            crop_radius_angstrom=8.5,
        )
    )
    kept_a = [rid.resseq for rid in prepared.numbering_map.residue_ids if rid.chain == "A"]
    assert len(kept_a) < 20
    assert max(kept_a) < 20  # C-terminal tail cropped -> artificial C-terminal cut exists
    assert len(prepared.chain_break_after_indices) >= 1  # Internal domain cut exists

    # Verify the artificial C-terminal cut residue and its 2 inward neighbors are all restrained.
    c_term_rid = ResidueId("A", max(kept_a))
    c_term_idx = prepared.numbering_map.to_index(c_term_rid)
    assert c_term_idx in prepared.artificial_cut_block_indices
    flanking = _chain_break_flanking_blocks(prepared)
    assert c_term_idx in flanking
    assert (c_term_idx - 1) in flanking
    if (
        c_term_idx - 2 >= 0
        and prepared.numbering_map.to_residue_id(c_term_idx - 2).chain == "A"
        and (c_term_idx - 2) not in prepared.chain_break_after_indices
    ):
        assert (c_term_idx - 2) in flanking

    # End-to-end OpenMM gbn2 micro-MD + tmol settle succeeds cleanly on cropped multi-segment antigen.
    res = OpenMMMdGenerator(
        OpenMMMdConfig(
            solvent="gbn2",
            num_frames=2,
            equilibration_steps=5,
            production_steps=10,
            settle_max_iter=5,
            seed=0,
        )
    ).generate(prepared, torch.device("cpu"))
    assert res.pose_stack.n_poses == 2
    assert res.pose_stack.max_n_blocks == len(prepared.numbering_map)
    assert all(np.isfinite(e) for e in res.frame_energies)




