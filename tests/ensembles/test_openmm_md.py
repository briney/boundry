from __future__ import annotations

import ast
import builtins
from pathlib import Path

import biotite.structure as struc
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


def _rotation_aligning_vectors(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Return a 3x3 proper rotation matrix rotating unit vector ``src`` onto ``dst``."""
    u = np.asarray(src, dtype=np.float64)
    v = np.asarray(dst, dtype=np.float64)
    u = u / np.linalg.norm(u)
    v = v / np.linalg.norm(v)
    cross = np.cross(u, v)
    dot = float(np.clip(np.dot(u, v), -1.0, 1.0))
    sin_norm = float(np.linalg.norm(cross))
    if sin_norm < 1e-8:
        if dot > 0.0:
            return np.eye(3, dtype=np.float64)
        ortho = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(u[0]) > 0.9:
            ortho = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        axis = np.cross(u, ortho)
        axis /= np.linalg.norm(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3, dtype=np.float64)
    k = np.array(
        [
            [0.0, -cross[2], cross[1]],
            [cross[2], 0.0, -cross[0]],
            [-cross[1], cross[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + k + (k @ k) * ((1.0 - dot) / (sin_norm * sin_norm))


def _place_ccd_sugar_block(
    ccd_name: str,
    *,
    chain: str,
    resseq: int,
    anchor_xyz: np.ndarray,
    direction: np.ndarray,
    bond_length: float = 1.44,
    linked: bool = True,
) -> struc.AtomArray:
    """Build a heavy-atom Biotite AtomArray for a CCD sugar positioned cleanly at ``anchor_xyz``."""
    from biotite.structure import info

    sugar = info.residue(ccd_name).copy()
    is_ketose = ccd_name in {"SIA", "SLB"}
    anomeric_c = "C2" if is_ketose else "C1"
    leaving_o = "O2" if is_ketose else "O1"

    heavy_mask = ~np.isin(sugar.element, ("H", "D"))
    sugar = sugar[heavy_mask]

    coords = np.asarray(sugar.coord, dtype=np.float64)
    c_idx = int(np.flatnonzero(sugar.atom_name == anomeric_c)[0])
    o_idx = int(np.flatnonzero(sugar.atom_name == leaving_o)[0])

    # Orient leaving O -> anomeric C along ``direction`` so the sugar projects away from anchor.
    vec_out = coords[c_idx] - coords[o_idx]
    rot = _rotation_aligning_vectors(vec_out, direction)
    rotated = (coords - coords[c_idx]) @ rot.T
    dir_unit = np.asarray(direction, dtype=np.float64)
    dir_unit = dir_unit / np.linalg.norm(dir_unit)
    target_c = np.asarray(anchor_xyz, dtype=np.float64) + dir_unit * bond_length
    rotated = rotated + target_c

    sugar.coord = rotated.astype(np.float32)
    if linked:
        sugar = sugar[sugar.atom_name != leaving_o]

    sugar.chain_id[:] = chain
    sugar.res_id[:] = resseq
    sugar.ins_code[:] = ""
    sugar.res_name[:] = ccd_name
    sugar.hetero[:] = True
    return sugar


def _make_asn_peptide_chain(
    chain: str,
    asn_positions: set[int],
    n_residues: int,
    *,
    offset: tuple[float, float, float],
) -> struc.AtomArray:
    """Build an ideal poly-ALA/ASN heavy-atom peptide chain using Biotite AtomArray."""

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
    dv = np.array([5.807, 3.727, 0.202], dtype=np.float64)
    off = np.asarray(offset, dtype=np.float64)
    atoms: list[struc.Atom] = []
    for idx in range(n_residues):
        k_pair = idx // 2
        res_atoms = unit_pair[idx % 2]
        resseq = idx + 1
        is_asn = resseq in asn_positions
        rname = "ASN" if is_asn else "ALA"
        base_coords: dict[str, np.ndarray] = {}
        for aname, xyz, elem in res_atoms:
            pt = off + np.asarray(xyz, dtype=np.float64) + k_pair * dv
            base_coords[aname] = pt
            atoms.append(
                struc.Atom(
                    pt,
                    chain_id=chain,
                    res_id=resseq,
                    ins_code="",
                    res_name=rname,
                    atom_name=aname,
                    element=elem,
                    hetero=False,
                )
            )
        if is_asn:
            ca = base_coords["CA"]
            cb = base_coords["CB"]
            sc_dir = cb - ca
            sc_dir = sc_dir / np.linalg.norm(sc_dir)
            perp = np.cross(sc_dir, np.array([0.0, 0.0, 1.0], dtype=np.float64))
            if np.linalg.norm(perp) < 1e-6:
                perp = np.cross(sc_dir, np.array([0.0, 1.0, 0.0], dtype=np.float64))
            perp /= np.linalg.norm(perp)
            cg = cb + sc_dir * 1.52
            od1 = cg + sc_dir * 0.60 - perp * 1.08
            nd2 = cg + sc_dir * 0.65 + perp * 1.15
            for aname, pt, elem in (("CG", cg, "C"), ("OD1", od1, "O"), ("ND2", nd2, "N")):
                atoms.append(
                    struc.Atom(
                        pt,
                        chain_id=chain,
                        res_id=resseq,
                        ins_code="",
                        res_name="ASN",
                        atom_name=aname,
                        element=elem,
                        hetero=False,
                    )
                )
    return struc.array(atoms)


def _atom_xyz(arr: struc.AtomArray, chain: str, resseq: int, atom_name: str) -> np.ndarray:
    mask = (arr.chain_id == chain) & (arr.res_id == resseq) & (arr.atom_name == atom_name)
    return np.asarray(arr.coord[mask][0], dtype=np.float64)


def _make_ion_atom(
    res_name: str,
    element: str,
    chain: str,
    resseq: int,
    xyz: tuple[float, float, float],
) -> struc.AtomArray:
    return struc.array(
        [
            struc.Atom(
                np.asarray(xyz, dtype=np.float32),
                chain_id=chain,
                res_id=resseq,
                ins_code="",
                res_name=res_name,
                atom_name=res_name,
                element=element,
                hetero=True,
            )
        ]
    )


def _write_atom_array_pdb(arr: struc.AtomArray, path: Path) -> None:
    from biotite.structure.io.pdb import PDBFile

    pdb_file = PDBFile()
    pdb_file.set_structure(arr)
    pdb_file.write(path)


def test_openmm_md_branched_nglycan_sialic_acid_and_ions_gbn2_and_tip3pfb(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_openmm()

    from boundry.ensembles._glycam import prepare_openmm_glycam_and_ions

    # Multi-residue paratope H (3 residues) + antigen A (5 residues) with glycosylated ASN
    # at N-term (A:1 -> NNLN), internal (A:3 -> NLN with branched NAG(FUC)-NAG-BMA-MAN + SIA),
    # and C-term (A:5 -> CNLN), plus structural ZN + CA ions.
    chain_h = _make_asn_peptide_chain("H", set(), 3, offset=(0.0, 0.0, 6.0))
    chain_a = _make_asn_peptide_chain("A", {1, 3, 5}, 5, offset=(0.0, 0.0, 0.0))

    # N-term A:1 ASN -> NAG D:101
    nd2_a1 = _atom_xyz(chain_a, "A", 1, "ND2")
    cg_a1 = _atom_xyz(chain_a, "A", 1, "CG")
    nag_nterm = _place_ccd_sugar_block(
        "NAG", chain="D", resseq=101, anchor_xyz=nd2_a1, direction=nd2_a1 - cg_a1, linked=True
    )

    # C-term A:5 ASN -> NAG D:102
    nd2_a5 = _atom_xyz(chain_a, "A", 5, "ND2")
    cg_a5 = _atom_xyz(chain_a, "A", 5, "CG")
    nag_cterm = _place_ccd_sugar_block(
        "NAG", chain="D", resseq=102, anchor_xyz=nd2_a5, direction=nd2_a5 - cg_a5, linked=True
    )

    # Internal A:3 ASN -> branched NAG1(FUC)-NAG2-BMA-MAN-SIA on chain G
    nd2_a3 = _atom_xyz(chain_a, "A", 3, "ND2")
    cg_a3 = _atom_xyz(chain_a, "A", 3, "CG")
    nag1 = _place_ccd_sugar_block(
        "NAG", chain="G", resseq=201, anchor_xyz=nd2_a3, direction=nd2_a3 - cg_a3, linked=True
    )
    o6_nag1 = _atom_xyz(nag1, "G", 201, "O6")
    c6_nag1 = _atom_xyz(nag1, "G", 201, "C6")
    fuc = _place_ccd_sugar_block(
        "FUC", chain="G", resseq=202, anchor_xyz=o6_nag1, direction=o6_nag1 - c6_nag1, linked=True
    )
    o4_nag1 = _atom_xyz(nag1, "G", 201, "O4")
    c4_nag1 = _atom_xyz(nag1, "G", 201, "C4")
    nag2 = _place_ccd_sugar_block(
        "NAG", chain="G", resseq=203, anchor_xyz=o4_nag1, direction=o4_nag1 - c4_nag1, linked=True
    )
    o4_nag2 = _atom_xyz(nag2, "G", 203, "O4")
    c4_nag2 = _atom_xyz(nag2, "G", 203, "C4")
    bma = _place_ccd_sugar_block(
        "BMA", chain="G", resseq=204, anchor_xyz=o4_nag2, direction=o4_nag2 - c4_nag2, linked=True
    )
    o3_bma = _atom_xyz(bma, "G", 204, "O3")
    c3_bma = _atom_xyz(bma, "G", 204, "C3")
    man = _place_ccd_sugar_block(
        "MAN", chain="G", resseq=205, anchor_xyz=o3_bma, direction=o3_bma - c3_bma, linked=True
    )
    o6_man = _atom_xyz(man, "G", 205, "O6")
    c6_man = _atom_xyz(man, "G", 205, "C6")
    sia = _place_ccd_sugar_block(
        "SIA", chain="G", resseq=206, anchor_xyz=o6_man, direction=o6_man - c6_man, linked=True
    )

    # Structural ZN + CA ions on antigen chain A (well separated from heavy atoms)
    zn = _make_ion_atom("ZN", "ZN", "A", 401, (6.0, 5.0, 2.5))
    ca = _make_ion_atom("CA", "CA", "A", 402, (12.0, 8.0, 2.5))

    full_arr = struc.concatenate(
        [chain_h, chain_a, zn, ca, nag_nterm, nag_cterm, nag1, fuc, nag2, bma, man, sia]
    )
    pdb_path = tmp_path / "branched_glycan_sialic_ions.pdb"
    _write_atom_array_pdb(full_arr, pdb_path)

    prepared = prepare_complex(
        ComplexSpec(
            structure_path=pdb_path,
            paratope_chains=("H",),
            antigen_chains=("A",),
            crop_mode="chains",
        ),
        hetatm_policy=HetatmPolicy.PRESERVE,
    )
    assert set(prepared.block_types) >= {"ASN", "NAG", "FUC", "BMA", "MAN", "SIA", "ZN", "CA"}
    assert len([lk for lk in prepared.covalent_links if lk.link_type == "glycosidic"]) == 8

    # Verify N-term (NNLN), internal (NLN), C-term (CNLN), branched UYB, 0SA, ZN, CA templates.
    import pdbfixer
    from openmm import app

    fixer_pdb = tmp_path / "check_variants.pdb"
    _write_prepared_pdb_for_pdbfixer(prepared, fixer_pdb)
    fixer = pdbfixer.PDBFixer(filename=str(fixer_pdb))
    fixer.missingResidues = {}
    fixer.findMissingAtoms()
    fixer.addMissingAtoms(seed=1)
    ff = app.ForceField(
        "amber14-all.xml",
        "amber14/GLYCAM_06j-1.xml",
        "amber14/tip3pfb.xml",
        "implicit/gbn2.xml",
    )
    setup = prepare_openmm_glycam_and_ions(prepared, ff, fixer.topology, fixer.positions)
    from boundry.core.types import ResidueId

    idx_a1 = prepared.numbering_map.to_index(ResidueId("A", 1))
    idx_a3 = prepared.numbering_map.to_index(ResidueId("A", 3))
    idx_a5 = prepared.numbering_map.to_index(ResidueId("A", 5))
    idx_nag1 = prepared.numbering_map.to_index(ResidueId("G", 201))
    idx_sia = prepared.numbering_map.to_index(ResidueId("G", 206))
    idx_zn = prepared.numbering_map.to_index(ResidueId("A", 401))
    idx_ca = prepared.numbering_map.to_index(ResidueId("A", 402))
    assert setup.residue_templates[setup.block_omm_residues[idx_a1][0]] == "NNLN"
    assert setup.residue_templates[setup.block_omm_residues[idx_a3][0]] == "NLN"
    assert setup.residue_templates[setup.block_omm_residues[idx_a5][0]] == "CNLN"
    assert setup.residue_templates[setup.block_omm_residues[idx_nag1][0]] == "UYB"
    assert setup.residue_templates[setup.block_omm_residues[idx_sia][0]] == "0SA"
    assert setup.residue_templates[setup.block_omm_residues[idx_zn][0]] == "ZN"
    assert setup.residue_templates[setup.block_omm_residues[idx_ca][0]] == "CA"

    device = torch.device("cpu")
    cache = EnsembleCache(tmp_path / "glycan_md_cache")
    for solvent in ("gbn2", "tip3pfb"):
        cfg = OpenMMMdConfig(
            solvent=solvent,
            num_frames=2,
            equilibration_steps=2,
            production_steps=4,
            box_padding_angstrom=6.0,
            settle_max_iter=5,
            seed=0,
        )
        res = OpenMMMdGenerator(cfg).generate(prepared, device, cache=cache)
        assert res.cache_hit is False
        assert res.pose_stack.n_poses == 2
        assert res.pose_stack.max_n_blocks == len(prepared.numbering_map)
        assert len(res.frame_energies) == 2
        assert all(np.isfinite(e) for e in res.frame_energies)
        assert bool(torch.isfinite(res.pose_stack.coords).all().item())

        pbt = res.pose_stack.packed_block_types
        bt_names = [
            pbt.active_block_types[int(bt_idx)].name
            for bt_idx in res.pose_stack.block_type_ind64[0].tolist()
        ]
        for expected_tag in ("NAG", "FUC", "BMA", "MAN", "SIA", "ZN", "CA"):
            assert any(expected_tag in name for name in bt_names), (
                f"Missing {expected_tag} in {bt_names}"
            )

        # Second call hits EnsembleCache warm without running OpenMM.
        import boundry.ensembles.openmm_md as openmm_md_mod

        with monkeypatch.context() as mp:
            mp.setattr(
                openmm_md_mod,
                "_import_openmm",
                lambda: (_ for _ in ()).throw(AssertionError("Cache should have hit!")),
            )
            res_warm = OpenMMMdGenerator(cfg).generate(prepared, device, cache=cache)
        assert res_warm.cache_hit is True
        assert res_warm.cache_key == res.cache_key
        assert res_warm.frame_energies == res.frame_energies
        assert torch.equal(res_warm.pose_stack.coords, res.pose_stack.coords)


def test_openmm_md_multichar_mmcif_glycan_chain_roundtrip(tmp_path: Path) -> None:
    _require_openmm()
    from biotite.structure.io import pdbx

    chain_h = _make_asn_peptide_chain("H", set(), 3, offset=(0.0, 0.0, 6.0))
    chain_a = _make_asn_peptide_chain("A", {2}, 3, offset=(0.0, 0.0, 0.0))
    nd2_a2 = _atom_xyz(chain_a, "A", 2, "ND2")
    cg_a2 = _atom_xyz(chain_a, "A", 2, "CG")
    nag_aa = _place_ccd_sugar_block(
        "NAG", chain="AA", resseq=1, anchor_xyz=nd2_a2, direction=nd2_a2 - cg_a2, linked=True
    )

    arr = struc.concatenate([chain_h, chain_a, nag_aa])
    cif_path = tmp_path / "multichar_glycan.cif"
    cif_file = pdbx.CIFFile()
    pdbx.set_structure(cif_file, arr)
    cif_file.write(cif_path)

    prepared = prepare_complex(
        ComplexSpec(
            structure_path=cif_path,
            paratope_chains=("H",),
            antigen_chains=("A",),
            crop_mode="chains",
        ),
        hetatm_policy=HetatmPolicy.PRESERVE,
    )
    assert any(rid.chain == "AA" for rid in prepared.numbering_map.residue_ids)
    assert len([lk for lk in prepared.covalent_links if lk.link_type == "glycosidic"]) == 1

    res = OpenMMMdGenerator(
        OpenMMMdConfig(
            solvent="gbn2",
            num_frames=2,
            equilibration_steps=2,
            production_steps=4,
            settle_max_iter=5,
            seed=0,
        )
    ).generate(prepared, torch.device("cpu"))
    assert res.pose_stack.n_poses == 2
    assert res.pose_stack.max_n_blocks == len(prepared.numbering_map)
    assert len(res.frame_energies) == 2
    assert all(np.isfinite(e) for e in res.frame_energies)
    assert any(rid.chain == "AA" for rid in prepared.numbering_map.residue_ids)


def test_openmm_md_free_reducing_sialic_acid_o2_roh_roundtrip(tmp_path: Path) -> None:
    openmm, pdbfixer = _require_openmm()
    from openmm import app

    from boundry.core.types import ResidueId
    from boundry.ensembles._glycam import (
        GLYCAM_RING_ATOMS_ALDOSE,
        GLYCAM_RING_ATOMS_KETOSE,
        prepare_openmm_glycam_and_ions,
    )

    # Complex with:
    # - covalently anchored active-region ASN(A:2)-NAG(G:101)
    # - free reducing NAG(A:501, with O1) wholly inside 12.0 A active region
    # - free reducing SIA(A:502, with O2) wholly inside 12.0 A active region
    # - structural CA ion (A:503) inside 12.0 A active region
    chain_h = _make_asn_peptide_chain("H", set(), 3, offset=(0.0, 0.0, 6.0))
    chain_a = _make_asn_peptide_chain("A", {2}, 3, offset=(0.0, 0.0, 0.0))
    nd2_a2 = _atom_xyz(chain_a, "A", 2, "ND2")
    cg_a2 = _atom_xyz(chain_a, "A", 2, "CG")
    cov_nag = _place_ccd_sugar_block(
        "NAG", chain="G", resseq=101, anchor_xyz=nd2_a2, direction=nd2_a2 - cg_a2, linked=True
    )
    free_nag = _place_ccd_sugar_block(
        "NAG",
        chain="A",
        resseq=501,
        anchor_xyz=np.array([-5.0, 4.0, 3.0], dtype=np.float64),
        direction=np.array([-1.0, 0.0, 0.0], dtype=np.float64),
        linked=False,
    )
    free_sia = _place_ccd_sugar_block(
        "SIA",
        chain="A",
        resseq=502,
        anchor_xyz=np.array([2.0, -5.5, 3.0], dtype=np.float64),
        direction=np.array([0.0, -1.0, 0.0], dtype=np.float64),
        linked=False,
    )
    ca_ion = _make_ion_atom("CA", "CA", "A", 503, (9.0, -2.5, 3.0))

    full_arr = struc.concatenate([chain_h, chain_a, free_nag, free_sia, ca_ion, cov_nag])
    pdb_path = tmp_path / "free_reducing_sia_nag.pdb"
    _write_atom_array_pdb(full_arr, pdb_path)

    prepared = prepare_complex(
        ComplexSpec(
            structure_path=pdb_path,
            paratope_chains=("H",),
            antigen_chains=("A",),
            crop_mode="chains",
        ),
        hetatm_policy=HetatmPolicy.PRESERVE,
    )
    assert len([lk for lk in prepared.covalent_links if lk.link_type == "glycosidic"]) == 1
    idx_cov_nag = prepared.numbering_map.to_index(ResidueId("G", 101))
    idx_free_nag = prepared.numbering_map.to_index(ResidueId("A", 501))
    idx_free_sia = prepared.numbering_map.to_index(ResidueId("A", 502))
    idx_ca = prepared.numbering_map.to_index(ResidueId("A", 503))

    # 1) Inspect _add_positional_restraints forces when all blocks are in active_region:
    #    covalent active-region ASN-NAG has 0 restrained particles; free active-region NAG & SIA
    #    each get 6 flat-bottom (r0 = 0.5 A) ring particles; CA gets 1 flat-bottom particle.
    fixer_pdb = tmp_path / "restraint_inspect.pdb"
    _write_prepared_pdb_for_pdbfixer(prepared, fixer_pdb)
    fixer = pdbfixer.PDBFixer(filename=str(fixer_pdb))
    fixer.missingResidues = {}
    fixer.findMissingAtoms()
    fixer.addMissingAtoms(seed=1)
    ff = app.ForceField(
        "amber14-all.xml",
        "amber14/GLYCAM_06j-1.xml",
        "amber14/tip3pfb.xml",
        "implicit/gbn2.xml",
    )
    setup = prepare_openmm_glycam_and_ions(prepared, ff, fixer.topology, fixer.positions)
    assert len(setup.block_omm_residues[idx_free_nag]) == 2
    assert len(setup.block_omm_residues[idx_free_sia]) == 2
    assert setup.block_omm_residues[idx_free_sia][1].name == "ROH"
    assert [a.name for a in setup.block_omm_residues[idx_free_sia][1].atoms()] == ["O1"]
    assert setup.roh_oxygen_restore_by_block[idx_free_nag] == "O1"
    assert setup.roh_oxygen_restore_by_block[idx_free_sia] == "O2"

    modeller = app.Modeller(setup.topology, setup.positions)
    modeller.addHydrogens(
        ff,
        pH=7.0,
        variants=setup.variants,
        residueTemplates=setup.residue_templates,
    )
    post_h_res = list(modeller.topology.residues())
    block_res = [[post_h_res[i] for i in idxs] for idxs in setup.block_res_indices]
    ref_nm = np.asarray(modeller.positions.value_in_unit(openmm.unit.nanometer), dtype=np.float64)
    test_sys = openmm.System()
    for _ in range(modeller.topology.getNumAtoms()):
        test_sys.addParticle(12.0)

    all_active = frozenset(range(len(prepared.numbering_map)))
    _add_positional_restraints(
        openmm_mod=openmm,
        system=test_sys,
        solute_residues=block_res,
        ref_positions_nm=ref_nm,
        prepared=prepared,
        active_region=all_active,
        config=OpenMMMdConfig(
            solvent="gbn2",
            restraint_k_kcal_mol_a2=5.0,
            restraint_flat_bottom_angstrom=0.5,
        ),
    )
    assert test_sys.getNumForces() == 1
    flat_force = test_sys.getForce(0)
    restrained_atom_indices: dict[int, tuple[float, ...]] = {}
    for p_idx in range(flat_force.getNumParticles()):
        atom_idx, params = flat_force.getParticleParameters(p_idx)
        restrained_atom_indices[int(atom_idx)] = tuple(float(v) for v in params)

    cov_nag_atoms = {a.index for r in block_res[idx_cov_nag] for a in r.atoms()}
    free_nag_ring = {
        a.index for a in block_res[idx_free_nag][0].atoms() if a.name in GLYCAM_RING_ATOMS_ALDOSE
    }
    free_sia_ring = {
        a.index for a in block_res[idx_free_sia][0].atoms() if a.name in GLYCAM_RING_ATOMS_KETOSE
    }
    ca_atoms = {a.index for r in block_res[idx_ca] for a in r.atoms()}

    assert restrained_atom_indices.keys().isdisjoint(cov_nag_atoms)
    assert free_nag_ring.issubset(restrained_atom_indices.keys())
    assert len(free_nag_ring) == 6
    assert free_sia_ring.issubset(restrained_atom_indices.keys())
    assert len(free_sia_ring) == 6
    assert ca_atoms.issubset(restrained_atom_indices.keys())
    assert set(restrained_atom_indices.keys()) == free_nag_ring | free_sia_ring | ca_atoms
    for params in restrained_atom_indices.values():
        assert params[3] == pytest.approx(2092.0)
        assert params[4] == pytest.approx(0.05)

    # Also verify that an exterior covalent glycan block (excluded from active_region) receives
    # the 6 flat-bottom ring heavy-atom restraints.
    ext_sys = openmm.System()
    for _ in range(modeller.topology.getNumAtoms()):
        ext_sys.addParticle(12.0)
    _add_positional_restraints(
        openmm_mod=openmm,
        system=ext_sys,
        solute_residues=block_res,
        ref_positions_nm=ref_nm,
        prepared=prepared,
        active_region=all_active - {idx_cov_nag},
        config=OpenMMMdConfig(
            solvent="gbn2",
            restraint_k_kcal_mol_a2=5.0,
            restraint_flat_bottom_angstrom=0.5,
        ),
    )
    ext_flat = ext_sys.getForce(0)
    ext_restrained = {
        int(ext_flat.getParticleParameters(i)[0]) for i in range(ext_flat.getNumParticles())
    }
    cov_nag_ring = {
        a.index for a in block_res[idx_cov_nag][0].atoms() if a.name in GLYCAM_RING_ATOMS_ALDOSE
    }
    assert len(cov_nag_ring) == 6
    assert cov_nag_ring.issubset(ext_restrained)

    # 2) Run full OpenMMMdGenerator(gbn2) and verify ROH O1 folds back as O1 on NAG and O2 on SIA.
    res = OpenMMMdGenerator(
        OpenMMMdConfig(
            solvent="gbn2",
            num_frames=2,
            equilibration_steps=2,
            production_steps=4,
            settle_max_iter=5,
            seed=0,
        )
    ).generate(prepared, torch.device("cpu"))
    assert res.pose_stack.n_poses == 2
    assert res.pose_stack.max_n_blocks == len(prepared.numbering_map)
    assert len(res.frame_energies) == 2
    assert all(np.isfinite(e) for e in res.frame_energies)
    assert bool(torch.isfinite(res.pose_stack.coords).all().item())

    pbt = res.pose_stack.packed_block_types
    nag_bt = pbt.active_block_types[int(res.pose_stack.block_type_ind64[0, idx_free_nag].item())]
    sia_bt = pbt.active_block_types[int(res.pose_stack.block_type_ind64[0, idx_free_sia].item())]
    assert "O1" in nag_bt.atom_to_idx
    assert "O2" in sia_bt.atom_to_idx
    assert "O1" not in sia_bt.atom_to_idx


def test_unlinked_glycan_missing_anomeric_o1_fails_preflight_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from boundry.core.errors import ValidationError
    from boundry.ensembles._glycam import validate_openmm_nonpolymers

    # 0) Verify _glycam.py has zero top-level openmm/pdbfixer imports and validate_openmm_nonpolymers
    #    runs without importing openmm or pdbfixer.
    glycam_path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "boundry"
        / "ensembles"
        / "_glycam.py"
    )
    tree = ast.parse(glycam_path.read_text(encoding="utf-8"))
    top_level_imports: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_level_imports.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_level_imports.add(node.module.split(".")[0])
    assert "openmm" not in top_level_imports
    assert "pdbfixer" not in top_level_imports

    chain_h = _make_asn_peptide_chain("H", set(), 2, offset=(0.0, 0.0, 6.0))
    chain_a = _make_asn_peptide_chain("A", set(), 2, offset=(0.0, 0.0, 0.0))

    # Build fixtures before blocking openmm import
    # 1a) Unlinked NAG missing O1
    broken_nag = _place_ccd_sugar_block(
        "NAG",
        chain="A",
        resseq=501,
        anchor_xyz=np.array([0.0, 6.0, 3.0], dtype=np.float64),
        direction=np.array([0.0, 1.0, 0.0], dtype=np.float64),
        linked=True,  # strips O1, yet unlinked to any donor!
    )
    p1 = tmp_path / "unlinked_nag_no_o1.pdb"
    _write_atom_array_pdb(struc.concatenate([chain_h, chain_a, broken_nag]), p1)
    prep_no_o1 = prepare_complex(
        ComplexSpec(structure_path=p1, paratope_chains=("H",), antigen_chains=("A",)),
        hetatm_policy=HetatmPolicy.PRESERVE,
    )

    # 1b) Unlinked SIA missing O2
    broken_sia = _place_ccd_sugar_block(
        "SIA",
        chain="A",
        resseq=502,
        anchor_xyz=np.array([0.0, 6.0, 3.0], dtype=np.float64),
        direction=np.array([0.0, 1.0, 0.0], dtype=np.float64),
        linked=True,  # strips O2, yet unlinked!
    )
    p1b = tmp_path / "unlinked_sia_no_o2.pdb"
    _write_atom_array_pdb(struc.concatenate([chain_h, chain_a, broken_sia]), p1b)
    prep_no_o2 = prepare_complex(
        ComplexSpec(structure_path=p1b, paratope_chains=("H",), antigen_chains=("A",)),
        hetatm_policy=HetatmPolicy.PRESERVE,
    )

    # 2) Truncated free NAG missing C6
    trunc_nag = _place_ccd_sugar_block(
        "NAG",
        chain="A",
        resseq=501,
        anchor_xyz=np.array([0.0, 6.0, 3.0], dtype=np.float64),
        direction=np.array([0.0, 1.0, 0.0], dtype=np.float64),
        linked=False,
    )
    trunc_nag = trunc_nag[trunc_nag.atom_name != "C6"]
    p2 = tmp_path / "truncated_nag_no_c6.pdb"
    _write_atom_array_pdb(struc.concatenate([chain_h, chain_a, trunc_nag]), p2)
    prep_trunc = prepare_complex(
        ComplexSpec(structure_path=p2, paratope_chains=("H",), antigen_chains=("A",)),
        hetatm_policy=HetatmPolicy.PRESERVE,
    )

    # 3) 1-residue glycosylated peptide chain A:1(ASN)-NAG
    one_res_a = _make_asn_peptide_chain("A", {1}, 1, offset=(0.0, 0.0, 0.0))
    nd2_1 = _atom_xyz(one_res_a, "A", 1, "ND2")
    cg_1 = _atom_xyz(one_res_a, "A", 1, "CG")
    nag_1 = _place_ccd_sugar_block(
        "NAG", chain="G", resseq=1, anchor_xyz=nd2_1, direction=nd2_1 - cg_1, linked=True
    )
    p3 = tmp_path / "one_res_glyco.pdb"
    _write_atom_array_pdb(struc.concatenate([chain_h, one_res_a, nag_1]), p3)
    prep_one_res = prepare_complex(
        ComplexSpec(structure_path=p3, paratope_chains=("H",), antigen_chains=("A",)),
        hetatm_policy=HetatmPolicy.PRESERVE,
    )

    # 4) Unmatched organic ligand LIG
    lig_atoms = struc.array(
        [
            struc.Atom(
                np.array([5.0, 0.0, 3.0], dtype=np.float32),
                chain_id="A",
                res_id=601,
                ins_code="",
                res_name="LIG",
                atom_name="C1",
                element="C",
                hetero=True,
            ),
            struc.Atom(
                np.array([6.4, 0.0, 3.0], dtype=np.float32),
                chain_id="A",
                res_id=601,
                ins_code="",
                res_name="LIG",
                atom_name="C2",
                element="C",
                hetero=True,
            ),
        ]
    )
    p4 = tmp_path / "unmatched_lig.pdb"
    _write_atom_array_pdb(struc.concatenate([chain_h, chain_a, lig_atoms]), p4)
    prep_lig = prepare_complex(
        ComplexSpec(structure_path=p4, paratope_chains=("H",), antigen_chains=("A",)),
        hetatm_policy=HetatmPolicy.PRESERVE,
    )

    real_import = builtins.__import__

    def _forbid_openmm_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name.split(".")[0] in {"openmm", "pdbfixer"}:
            raise AssertionError(f"validate_openmm_nonpolymers must not import {name}!")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _forbid_openmm_import)

    with pytest.raises(ValidationError) as exc_o1:
        validate_openmm_nonpolymers(prep_no_o1)
    assert "anomeric" in exc_o1.value.message.lower()
    assert "O1" in exc_o1.value.message

    with pytest.raises(ValidationError) as exc_o2:
        validate_openmm_nonpolymers(prep_no_o2)
    assert "anomeric" in exc_o2.value.message.lower()
    assert "O2" in exc_o2.value.message

    with pytest.raises(ValidationError) as exc_c6:
        validate_openmm_nonpolymers(prep_trunc)
    assert "C6" in exc_c6.value.message

    with pytest.raises(ValidationError) as exc_one:
        validate_openmm_nonpolymers(prep_one_res)
    assert "A:1" in exc_one.value.message

    with pytest.raises(ValidationError) as exc_lig:
        validate_openmm_nonpolymers(prep_lig)
    assert "LIG" in exc_lig.value.message
    combined_hint = f"{exc_lig.value.message} {exc_lig.value.hint}"
    assert "--mode default" in combined_hint
    assert "--mode fast" in combined_hint
    assert "--hetatm-policy warn_and_strip" in combined_hint

    # OpenMMMdGenerator._run_openmm_md invokes validate_openmm_nonpolymers before importing OpenMM.
    with pytest.raises(ValidationError, match="LIG"):
        OpenMMMdGenerator(
            OpenMMMdConfig(
                solvent="gbn2",
                num_frames=1,
                equilibration_steps=1,
                production_steps=1,
                settle_max_iter=0,
            )
        ).generate(prep_lig, torch.device("cpu"))

    # Verify FE (Fe3+) vs FE2 (Fe2+) disambiguation in static Amber ion table.
    from boundry.ensembles._glycam import resolve_amber_ion_template

    assert resolve_amber_ion_template("FE", "FE") == "FE"
    assert resolve_amber_ion_template("FE2", "FE") == "FE2"
    assert resolve_amber_ion_template("AG", "AG") == "Ag"
    assert resolve_amber_ion_template("IOD", "I") == "IOD"


def test_openmm_glycam_monatomic_ion_element_none_fallback(tmp_path: Path) -> None:
    _require_openmm()
    import pdbfixer
    from openmm import app

    from boundry.core.types import ResidueId
    from boundry.ensembles._glycam import prepare_openmm_glycam_and_ions

    chain_h = _make_asn_peptide_chain("H", set(), 2, offset=(0.0, 0.0, 6.0))
    chain_a = _make_asn_peptide_chain("A", set(), 2, offset=(0.0, 0.0, 0.0))
    zn_ion = _make_ion_atom("ZN", "ZN", "A", 401, (4.0, 4.0, 3.0))

    pdb_path = tmp_path / "ion_elem_none.pdb"
    _write_atom_array_pdb(struc.concatenate([chain_h, chain_a, zn_ion]), pdb_path)
    prepared = prepare_complex(
        ComplexSpec(
            structure_path=pdb_path,
            paratope_chains=("H",),
            antigen_chains=("A",),
            crop_mode="chains",
        ),
        hetatm_policy=HetatmPolicy.PRESERVE,
    )
    zn_idx = prepared.numbering_map.to_index(ResidueId("A", 401))

    fixer_pdb = tmp_path / "ion_elem_none_fixer.pdb"
    _write_prepared_pdb_for_pdbfixer(prepared, fixer_pdb)
    fixer = pdbfixer.PDBFixer(filename=str(fixer_pdb))
    fixer.missingResidues = {}
    fixer.findMissingAtoms()
    fixer.addMissingAtoms(seed=1)

    # Simulate PDBFixer leaving element=None on the monatomic ion atom.
    orig_zn_res = list(fixer.topology.residues())[zn_idx]
    orig_zn_atom = next(iter(orig_zn_res.atoms()))
    orig_zn_atom.element = None

    ff = app.ForceField(
        "amber14-all.xml",
        "amber14/GLYCAM_06j-1.xml",
        "amber14/tip3pfb.xml",
        "implicit/gbn2.xml",
    )
    setup = prepare_openmm_glycam_and_ions(prepared, ff, fixer.topology, fixer.positions)

    new_zn_res = setup.block_omm_residues[zn_idx][0]
    new_zn_atom = next(iter(new_zn_res.atoms()))
    expected_elem = ff._templates["ZN"].atoms[0].element
    assert new_zn_atom.element == expected_elem
    assert setup.residue_templates[new_zn_res] == "ZN"

    modeller = app.Modeller(setup.topology, setup.positions)
    pre_h_res = list(modeller.topology.residues())
    modeller.addHydrogens(
        ff,
        pH=7.0,
        variants=setup.variants,
        residueTemplates={
            pre_h_res[idx]: tmpl for idx, tmpl in setup.template_by_res_index.items()
        },
    )
    post_h_res = list(modeller.topology.residues())
    system = ff.createSystem(
        modeller.topology,
        nonbondedMethod=app.NoCutoff,
        constraints=app.HBonds,
        rigidWater=True,
        residueTemplates={
            post_h_res[idx]: tmpl for idx, tmpl in setup.template_by_res_index.items()
        },
    )
    assert system.getNumParticles() == modeller.topology.getNumAtoms()


def test_validate_openmm_nonpolymers_gates_17_ions_and_raw_halide_md_end_to_end(
    mini_interface_pdb: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from boundry.core.errors import ValidationError
    from boundry.core.types import CovalentLink, ResidueId, parse_mutation_set
    from boundry.ensembles._glycam import (
        TMOL_SUPPORTED_MONATOMIC_IONS,
        validate_openmm_nonpolymers,
    )
    from boundry.scoring.phase2 import Phase2Config, score_phase2_ensemble

    assert len(TMOL_SUPPORTED_MONATOMIC_IONS) == 17

    chain_h = _make_asn_peptide_chain("H", set(), 2, offset=(0.0, 0.0, 6.0))
    chain_a = _make_asn_peptide_chain("A", set(), 2, offset=(0.0, 0.0, 0.0))

    # Build preflight fixtures before forbidding openmm/pdbfixer imports.
    def _prep_with_ion(res_name: str, elem: str, atom_name: str | None = None):
        ion_atom = struc.array(
            [
                struc.Atom(
                    np.array([5.0, 5.0, 3.0], dtype=np.float32),
                    chain_id="A",
                    res_id=401,
                    ins_code="",
                    res_name=res_name,
                    atom_name=atom_name or res_name,
                    element=elem,
                    hetero=True,
                )
            ]
        )
        pdb_p = tmp_path / f"ion_{res_name.lower()}.pdb"
        _write_atom_array_pdb(struc.concatenate([chain_h, chain_a, ion_atom]), pdb_p)
        return prepare_complex(
            ComplexSpec(structure_path=pdb_p, paratope_chains=("H",), antigen_chains=("A",)),
            hetatm_policy=HetatmPolicy.PRESERVE,
        )

    prep_sr = _prep_with_ion("SR", "SR")
    prep_gd3 = _prep_with_ion("GD3", "GD")
    prep_cl = _prep_with_ion("CL", "CL")
    prep_zn = _prep_with_ion("ZN", "ZN")
    prep_ca = _prep_with_ion("CA", "CA")

    # 1) Pure-Python (<1 ms, zero OpenMM imports) gating rejects Amber-only SR/GD3 and accepts CL/ZN/CA.
    real_import = builtins.__import__

    def _forbid_openmm_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name.split(".")[0] in {"openmm", "pdbfixer"}:
            raise AssertionError(f"validate_openmm_nonpolymers must not import {name}!")
        return real_import(name, globals, locals, fromlist, level)

    with monkeypatch.context() as mp:
        mp.setattr(builtins, "__import__", _forbid_openmm_import)
        for bad_prep, ion_label in ((prep_sr, "SR"), (prep_gd3, "GD3")):
            with pytest.raises(ValidationError) as exc_info:
                validate_openmm_nonpolymers(bad_prep)
            assert ion_label in exc_info.value.message
            assert "--hetatm-policy warn_and_strip" in exc_info.value.hint

        validate_openmm_nonpolymers(prep_cl)
        validate_openmm_nonpolymers(prep_zn)
        validate_openmm_nonpolymers(prep_ca)

    # 2) End-to-end raw PDB with uncharged CL through OpenMMMdGenerator(gbn2) -> _solute_frames_to_pose_stack -> Phase 2.
    _require_openmm()
    base_lines = [
        line
        for line in mini_interface_pdb.read_text(encoding="utf-8").splitlines()
        if not line.startswith("END")
    ]
    cl_line = "HETATM  300 CL    CL A 401       6.874   7.620   6.318  1.00  0.00          CL  "
    raw_cl_pdb = tmp_path / "mini_raw_cl_md.pdb"
    raw_cl_pdb.write_text("\n".join([*base_lines, cl_line, "END", ""]), encoding="utf-8")

    prep_md_cl = prepare_complex(
        ComplexSpec(structure_path=raw_cl_pdb, paratope_chains=("H",), antigen_chains=("A",)),
        hetatm_policy=HetatmPolicy.PRESERVE,
    )
    assert int(prep_md_cl.atom_array.get_annotation("charge")[-1]) == 0

    device = torch.device("cpu")
    md_res = OpenMMMdGenerator(
        OpenMMMdConfig(
            solvent="gbn2",
            num_frames=2,
            equilibration_steps=2,
            production_steps=4,
            settle_max_iter=5,
            seed=0,
        )
    ).generate(prep_md_cl, device)
    assert md_res.pose_stack.n_poses == 2
    assert md_res.pose_stack.max_n_blocks == len(prep_md_cl.numbering_map)
    assert all(np.isfinite(e) for e in md_res.frame_energies)

    scored, stats = score_phase2_ensemble(
        prepared=prep_md_cl,
        ensemble_pose_stack=md_res.pose_stack,
        mutation_sets=[parse_mutation_set("H:A3W")],
        config=Phase2Config(max_min_iter=5, seed=0),
        device=device,
    )
    assert len(scored) == 1
    assert np.isfinite(scored[0].ddg_raw)
    assert stats.max_abs_exterior_drift == 0.0

    # 3) Minor #2 & #3: _solute_frames_to_pose_stack normalizes non-polymer res_name from
    #    prepared.block_types before is_glycam_monosaccharide, and missing glycosidic link
    #    endpoint atoms raise ValidationError in prepare_openmm_glycam_and_ions.
    import dataclasses

    import pdbfixer
    from openmm import app

    from boundry.ensembles._glycam import prepare_openmm_glycam_and_ions
    from boundry.ensembles.openmm_md import _solute_frames_to_pose_stack

    chain_a_asn = _make_asn_peptide_chain("A", {2}, 3, offset=(0.0, 0.0, 0.0))
    nd2_a2 = _atom_xyz(chain_a_asn, "A", 2, "ND2")
    cg_a2 = _atom_xyz(chain_a_asn, "A", 2, "CG")
    nag_block = _place_ccd_sugar_block(
        "NAG", chain="G", resseq=101, anchor_xyz=nd2_a2, direction=nd2_a2 - cg_a2, linked=True
    )
    glyco_pdb = tmp_path / "glyco_minor_checks.pdb"
    _write_atom_array_pdb(struc.concatenate([chain_h, chain_a_asn, nag_block]), glyco_pdb)
    prep_glyco = prepare_complex(
        ComplexSpec(structure_path=glyco_pdb, paratope_chains=("H",), antigen_chains=("A",)),
        hetatm_policy=HetatmPolicy.PRESERVE,
    )

    # Minor #2: rename the OpenMM residue name of NAG to its GLYCAM template "0YB" and include
    # an OpenMM acetyl atom name "C2N" + H atom; _solute_frames_to_pose_stack must still detect
    # is_glycam_sugar via prepared.block_types ("NAG"), strip H, and map C2N -> C7.
    from boundry.core.prep import _residue_spans

    spans = _residue_spans(prep_glyco.atom_array)
    solute_residues_renamed: list[tuple[str, list[tuple[int, str, str]]]] = []
    coords_list: list[np.ndarray] = []
    nag_b_idx = prep_glyco.numbering_map.to_index(ResidueId("G", 101))
    for b_idx in range(len(prep_glyco.numbering_map)):
        s, e = int(spans[b_idx]), int(spans[b_idx + 1])
        rname = "0YB" if b_idx == nag_b_idx else prep_glyco.block_types[b_idx]
        atoms_spec: list[tuple[int, str, str]] = []
        for idx in range(s, e):
            aname = str(prep_glyco.atom_array.atom_name[idx]).strip()
            elem = str(prep_glyco.atom_array.element[idx]).strip()
            if b_idx == nag_b_idx and aname == "C7":
                aname = "C2N"
            elif b_idx == nag_b_idx and aname == "O7":
                aname = "O2N"
            elif b_idx == nag_b_idx and aname == "C8":
                aname = "CME"
            atoms_spec.append((len(coords_list), aname, elem))
            coords_list.append(np.asarray(prep_glyco.atom_array.coord[idx], dtype=np.float32))
        solute_residues_renamed.append((rname, atoms_spec))
    ps_renamed = _solute_frames_to_pose_stack(
        prepared=prep_glyco,
        solute_residues=solute_residues_renamed,
        coords_frames_ang=np.asarray(coords_list, dtype=np.float32)[None, :, :],
        device=device,
    )
    assert ps_renamed.max_n_blocks == len(prep_glyco.numbering_map)

    # Minor #3: corrupt a glycosidic link's endpoint atom name -> prepare_openmm_glycam_and_ions raises.
    fixer_pdb = tmp_path / "glyco_minor3_fixer.pdb"
    _write_prepared_pdb_for_pdbfixer(prep_glyco, fixer_pdb)
    fixer = pdbfixer.PDBFixer(filename=str(fixer_pdb))
    fixer.missingResidues = {}
    fixer.findMissingAtoms()
    fixer.addMissingAtoms(seed=1)
    ff = app.ForceField(
        "amber14-all.xml",
        "amber14/GLYCAM_06j-1.xml",
        "amber14/tip3pfb.xml",
        "implicit/gbn2.xml",
    )
    orig_link = prep_glyco.covalent_links[0]
    broken_link_prep = dataclasses.replace(
        prep_glyco,
        covalent_links=(
            CovalentLink(
                block_a=orig_link.block_a,
                atom_a="NO_SUCH_ATOM",
                block_b=orig_link.block_b,
                atom_b=orig_link.atom_b,
                link_type="glycosidic",
            ),
        ),
    )
    with pytest.raises(ValidationError, match="NO_SUCH_ATOM"):
        prepare_openmm_glycam_and_ions(broken_link_prep, ff, fixer.topology, fixer.positions)


def test_openmm_disulfide_sync_handles_three_cys_cluster(tmp_path: Path) -> None:
    _require_openmm()
    import pdbfixer
    from openmm import app

    from boundry.core.types import CovalentLink, ResidueId
    from boundry.ensembles._glycam import prepare_openmm_glycam_and_ions
    from boundry.ensembles.openmm_md import _sync_openmm_disulfide_bonds

    # Build a 2-chain complex where 3 CYS residues on chain A have SG atoms in a triangle:
    # d(A:1.SG, A:2.SG) = 2.01 A (greedy winner), d(A:2.SG, A:3.SG) = 2.04 A (decoy <= 2.3 A).
    # Plus an ASN at A:5 for the optional has_nonpolymers=True NAG branch.
    chain_h = _make_asn_peptide_chain("H", set(), 3, offset=(0.0, 0.0, 12.0))
    chain_a = _make_asn_peptide_chain("A", {5}, 6, offset=(0.0, 0.0, 0.0))

    # Convert A:1, A:2, A:3 from ALA to CYS with SG atoms forming the 2.01 A / 2.04 A cluster.
    cys_sg_by_resseq = {
        1: np.array([2.0, -2.5, -1.2], dtype=np.float32),
        2: np.array([4.01, -2.5, -1.2], dtype=np.float32),
        3: np.array([6.05, -2.5, -1.2], dtype=np.float32),
    }
    a_atoms_out: list[struc.Atom] = []
    for resseq in range(1, 7):
        res_slice = chain_a[chain_a.res_id == resseq]
        if resseq in cys_sg_by_resseq:
            for atom in res_slice:
                a_atoms_out.append(
                    struc.Atom(
                        atom.coord,
                        chain_id=str(atom.chain_id),
                        res_id=int(atom.res_id),
                        ins_code=str(atom.ins_code),
                        res_name="CYS",
                        atom_name=str(atom.atom_name),
                        element=str(atom.element),
                        hetero=False,
                    )
                )
            a_atoms_out.append(
                struc.Atom(
                    cys_sg_by_resseq[resseq],
                    chain_id="A",
                    res_id=resseq,
                    ins_code="",
                    res_name="CYS",
                    atom_name="SG",
                    element="S",
                    hetero=False,
                )
            )
        else:
            a_atoms_out.extend(res_slice)
    chain_a_cys = struc.array(a_atoms_out)

    nd2_a5 = _atom_xyz(chain_a_cys, "A", 5, "ND2")
    cg_a5 = _atom_xyz(chain_a_cys, "A", 5, "CG")
    nag_block = _place_ccd_sugar_block(
        "NAG", chain="G", resseq=101, anchor_xyz=nd2_a5, direction=nd2_a5 - cg_a5, linked=True
    )

    ff = app.ForceField(
        "amber14-all.xml",
        "amber14/GLYCAM_06j-1.xml",
        "amber14/tip3pfb.xml",
        "implicit/gbn2.xml",
    )

    for has_glycan in (False, True):
        arr = (
            struc.concatenate([chain_h, chain_a_cys, nag_block])
            if has_glycan
            else struc.concatenate([chain_h, chain_a_cys])
        )
        pdb_path = tmp_path / f"three_cys_glycan_{int(has_glycan)}.pdb"
        _write_atom_array_pdb(arr, pdb_path)

        prepared = prepare_complex(
            ComplexSpec(structure_path=pdb_path, paratope_chains=("H",), antigen_chains=("A",)),
            hetatm_policy=HetatmPolicy.PRESERVE_GLYCANS,
        )
        dslf_links = [lk for lk in prepared.covalent_links if lk.link_type == "disulfide"]
        idx_c1 = prepared.numbering_map.to_index(ResidueId("A", 1))
        idx_c2 = prepared.numbering_map.to_index(ResidueId("A", 2))
        idx_c3 = prepared.numbering_map.to_index(ResidueId("A", 3))
        assert dslf_links == [CovalentLink(idx_c1, "SG", idx_c2, "SG", "disulfide")]

        # Export through PDBFixer and forcibly inject a conflicting extra SG-SG bond (A:2 -- A:3),
        # replicating the 3BT1_A_U extra-CYX-bond failure mode.
        fixer_pdb = tmp_path / f"three_cys_fixer_{int(has_glycan)}.pdb"
        _write_prepared_pdb_for_pdbfixer(prepared, fixer_pdb)
        fixer = pdbfixer.PDBFixer(filename=str(fixer_pdb))
        fixer.missingResidues = {}
        fixer.findMissingAtoms()
        fixer.addMissingAtoms(seed=1)

        residues = list(fixer.topology.residues())
        sg_atoms = {
            r.index: next(a for a in r.atoms() if a.name.strip() == "SG")
            for r in residues
            if r.index in {idx_c1, idx_c2, idx_c3}
        }
        existing_pairs = {
            (min(a.index, b.index), max(a.index, b.index)) for a, b in fixer.topology.bonds()
        }
        for pair_a, pair_b in ((idx_c1, idx_c2), (idx_c2, idx_c3)):
            sa, sb = sg_atoms[pair_a], sg_atoms[pair_b]
            key = (min(sa.index, sb.index), max(sa.index, sb.index))
            if key not in existing_pairs:
                fixer.topology.addBond(sa, sb)
                existing_pairs.add(key)

        if has_glycan:
            setup = prepare_openmm_glycam_and_ions(
                prepared, ff, fixer.topology, fixer.positions
            )
            modeller = app.Modeller(setup.topology, setup.positions)
            pre_h_res = list(modeller.topology.residues())
            res_tmpls = {
                pre_h_res[idx]: tmpl for idx, tmpl in setup.template_by_res_index.items()
            }
            modeller.addHydrogens(ff, pH=7.0, variants=setup.variants, residueTemplates=res_tmpls)
            sys_res = list(modeller.topology.residues())
            sys_tmpls = {
                sys_res[idx]: tmpl for idx, tmpl in setup.template_by_res_index.items()
            }
            system = ff.createSystem(modeller.topology, residueTemplates=sys_tmpls)
        else:
            synced = _sync_openmm_disulfide_bonds(app, fixer.topology, prepared)
            modeller = app.Modeller(synced, fixer.positions)
            modeller.addHydrogens(ff, pH=7.0)
            system = ff.createSystem(modeller.topology)

        assert system.getNumParticles() == modeller.topology.getNumAtoms()
        sg_bonds = [
            (min(a.residue.index, b.residue.index), max(a.residue.index, b.residue.index))
            for a, b in modeller.topology.bonds()
            if a.residue != b.residue and a.name.strip() == "SG" and b.name.strip() == "SG"
        ]
        assert sg_bonds == [(idx_c1, idx_c2)]

