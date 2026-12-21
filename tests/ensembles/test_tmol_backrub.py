from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest
import tmol
import torch
from conftest import _CHAIN_A_LINES, _CHAIN_H_LINES, _HETATM_NAG_LINES

from boundry.core.cache import EnsembleCache
from boundry.core.prep import prepare_complex
from boundry.core.types import (
    ComplexSpec,
    CovalentLink,
    HetatmPolicy,
    ResidueId,
    parse_mutation_set,
)
from boundry.ensembles.base import (
    EnsembleGenerator,
    TmolBackrubConfig,
)
from boundry.ensembles.tmol_backrub import (
    BackrubSegment,
    TmolBackrubGenerator,
    enumerate_backrub_segments,
    rotate_around_axes,
)
from boundry.scoring.phase2 import (
    Phase2Config,
    _build_block_type_metadata,
    _map_pose_atoms_to_blocks,
    build_pose_stack_from_prepared,
    score_phase2_ensemble,
    settle_pose_stack,
)

# Valid PRO coordinates matching backbone geometry of residue H:4 in _CHAIN_H_LINES.
_PRO_H4_LINES: tuple[str, ...] = (
    "ATOM     45  N   PRO H   4       8.845   5.342   1.027  1.00  0.00           N  ",
    "ATOM     46  CA  PRO H   4       9.464   6.652   1.185  1.00  0.00           C  ",
    "ATOM     47  C   PRO H   4      10.984   6.551   1.150  1.00  0.00           C  ",
    "ATOM     48  O   PRO H   4      11.572   5.674   1.783  1.00  0.00           O  ",
    "ATOM     49  CB  PRO H   4       8.960   7.108   2.558  1.00  0.00           C  ",
    "ATOM     50  CG  PRO H   4       8.707   5.838   3.295  1.00  0.00           C  ",
    "ATOM     51  CD  PRO H   4       8.224   4.881   2.238  1.00  0.00           C  ",
    "ATOM     52  HA  PRO H   4       9.146   7.287   0.358  1.00  0.00           H  ",
    "ATOM     53  HB2 PRO H   4       9.716   7.742   3.045  1.00  0.00           H  ",
    "ATOM     54  HB3 PRO H   4       8.054   7.721   2.441  1.00  0.00           H  ",
    "ATOM     55  HG2 PRO H   4       9.629   5.495   3.788  1.00  0.00           H  ",
    "ATOM     56  HG3 PRO H   4       7.965   6.001   4.090  1.00  0.00           H  ",
    "ATOM     57  HD2 PRO H   4       8.561   3.863   2.483  1.00  0.00           H  ",
    "ATOM     58  HD3 PRO H   4       7.127   4.922   2.179  1.00  0.00           H  ",
)


def _rewrite_pdb_residue(
    line: str,
    *,
    resseq: int,
    icode: str = "",
    dx: float = 0.0,
) -> str:
    if not line.startswith(("ATOM  ", "HETATM")):
        return line
    x = float(line[30:38]) + dx
    y = float(line[38:46])
    z = float(line[46:54])
    icode_char = icode if icode else " "
    return f"{line[:22]}{resseq:4d}{icode_char}{line[27:30]}{x:8.3f}{y:8.3f}{z:8.3f}{line[54:]}"


def _build_icode_pro_break_pdb(path: Path) -> Path:
    relabel = {
        1: (99, "", 0.0),
        2: (100, "", 0.0),
        3: (100, "A", 0.0),
        5: (101, "", 0.0),
        6: (105, "", 6.0),
        7: (106, "", 6.0),
        8: (107, "", 6.0),
    }
    h_lines: list[str] = []
    inserted_pro = False
    for line in _CHAIN_H_LINES:
        if not line.startswith("ATOM  "):
            h_lines.append(line)
            continue
        orig_resseq = int(line[22:26])
        if orig_resseq == 4:
            if not inserted_pro:
                for pro_line in _PRO_H4_LINES:
                    h_lines.append(_rewrite_pdb_residue(pro_line, resseq=100, icode="B"))
                inserted_pro = True
            continue
        new_resseq, new_icode, dx = relabel[orig_resseq]
        h_lines.append(_rewrite_pdb_residue(line, resseq=new_resseq, icode=new_icode, dx=dx))

    path.write_text("\n".join([*h_lines, *_CHAIN_A_LINES, "END", ""]))
    return path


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


def test_enumerate_backrub_segments_respects_chain_breaks_proline_and_icodes(
    tmp_path: Path,
    mini_interface_with_hetatm_pdb: Path,
):
    pdb_path = _build_icode_pro_break_pdb(tmp_path / "icode_pro_break.pdb")
    prepared = prepare_complex(
        ComplexSpec(structure_path=pdb_path, paratope_chains=("H",), antigen_chains=("A",))
    )
    nmap = prepared.numbering_map
    assert 4 in prepared.chain_break_after_indices
    pro_idx = nmap.to_index(ResidueId("H", 100, "B"))
    assert prepared.block_types[pro_idx] == "PRO"

    device = torch.device("cpu")
    coords = torch.as_tensor(prepared.atom_array.coord, dtype=torch.float32)
    pose_stack = build_pose_stack_from_prepared(prepared, coords, device)

    all_blocks = frozenset(range(len(nmap)))
    segments = enumerate_backrub_segments(
        prepared,
        pose_stack,
        all_blocks,
        min_sep=2,
        max_sep=12,
    )
    assert len(segments) > 0
    assert all(isinstance(seg, BackrubSegment) for seg in segments)

    pairs = {(seg.start_block, seg.end_block) for seg in segments}
    for seg in segments:
        # Never cross chain breaks or chain boundaries.
        assert not any(
            brk in prepared.chain_break_after_indices
            for brk in range(seg.start_block, seg.end_block)
        )
        assert (
            nmap.to_residue_id(seg.start_block).chain
            == nmap.to_residue_id(seg.end_block).chain
        )
        # Never place PRO at end_block (N-pivot distortion).
        assert prepared.block_types[seg.end_block] != "PRO"
        assert 2 <= seg.end_block - seg.start_block <= 12
        assert seg.angle_std_rad == pytest.approx(
            math.radians(11.0 / math.sqrt(seg.end_block - seg.start_block))
        )
        # Pivot C-alpha atoms and all blocks outside [start_block, end_block] remain masked out.
        assert not bool(seg.moved_atom_mask[seg.ca_i_atom].item())
        assert not bool(seg.moved_atom_mask[seg.ca_j_atom].item())

    # Contiguous Chothia insertion-code segments around H:100, H:100A, H:100B(PRO), H:101.
    idx_99 = nmap.to_index(ResidueId("H", 99))
    idx_100 = nmap.to_index(ResidueId("H", 100))
    idx_100a = nmap.to_index(ResidueId("H", 100, "A"))
    idx_101 = nmap.to_index(ResidueId("H", 101))
    idx_105 = nmap.to_index(ResidueId("H", 105))
    idx_107 = nmap.to_index(ResidueId("H", 107))

    assert (idx_99, idx_100a) in pairs
    assert (idx_100, idx_101) in pairs
    assert (idx_100a, idx_101) in pairs
    assert (idx_99, idx_101) in pairs
    assert (idx_105, idx_107) in pairs
    assert (idx_99, pro_idx) not in pairs
    assert (idx_100, pro_idx) not in pairs
    assert (pro_idx, idx_105) not in pairs
    assert (idx_101, idx_107) not in pairs

    # Verify exact atom mask on segment (idx_100, idx_101):
    seg_100_101 = next(s for s in segments if (s.start_block, s.end_block) == (idx_100, idx_101))
    bt_meta = _build_block_type_metadata(pose_stack.packed_block_types, device)
    atom_block_idx, _ = _map_pose_atoms_to_blocks(pose_stack, bt_meta)
    pbt = pose_stack.packed_block_types
    expected_moved = torch.zeros_like(seg_100_101.moved_atom_mask)
    bt_i = pbt.active_block_types[int(pose_stack.block_type_ind64[0, idx_100].item())]
    off_i = int(pose_stack.block_coord_offset64[0, idx_100].item())
    for atom_name in ("C", "O"):
        expected_moved[off_i + bt_i.atom_to_idx[atom_name]] = True
    for k in range(idx_100 + 1, idx_101):
        expected_moved |= atom_block_idx[0] == k
    bt_j = pbt.active_block_types[int(pose_stack.block_type_ind64[0, idx_101].item())]
    off_j = int(pose_stack.block_coord_offset64[0, idx_101].item())
    for atom_name in ("N", "H"):
        if atom_name in bt_j.atom_to_idx:
            expected_moved[off_j + bt_j.atom_to_idx[atom_name]] = True
    assert torch.equal(seg_100_101.moved_atom_mask, expected_moved)

    # Restricted active_region excludes any segment touching exterior blocks (zero drift).
    restricted_active = frozenset({idx_100, idx_100a, pro_idx, idx_101})
    restricted_segs = enumerate_backrub_segments(
        prepared, pose_stack, restricted_active, min_sep=2, max_sep=12
    )
    assert {(s.start_block, s.end_block) for s in restricted_segs} == {
        (idx_100, idx_101),
        (idx_100a, idx_101),
    }

    # Preserved HETATM blocks (NAG) are never included in polymer Backrub segments.
    het_prep = prepare_complex(
        ComplexSpec(
            structure_path=mini_interface_with_hetatm_pdb,
            paratope_chains=("H",),
            antigen_chains=("A",),
        ),
        hetatm_policy=HetatmPolicy.PRESERVE,
    )
    het_ps = build_pose_stack_from_prepared(
        het_prep,
        torch.as_tensor(het_prep.atom_array.coord, dtype=torch.float32),
        device,
    )
    nag_idx = het_prep.numbering_map.to_index(ResidueId("A", 301))
    het_segs = enumerate_backrub_segments(
        het_prep,
        het_ps,
        frozenset(range(len(het_prep.numbering_map))),
    )
    assert all(not (s.start_block <= nag_idx <= s.end_block) for s in het_segs)


def test_rodrigues_rotation_preserves_pivots_and_internal_distances(
    mini_interface_pdb: Path,
):
    prepared = prepare_complex(
        ComplexSpec(
            structure_path=mini_interface_pdb,
            paratope_chains=("H",),
            antigen_chains=("A",),
        )
    )
    device = torch.device("cpu")
    coords_1 = torch.as_tensor(prepared.atom_array.coord, dtype=torch.float32)
    pose_stack = build_pose_stack_from_prepared(prepared, coords_1, device)
    all_blocks = frozenset(range(len(prepared.numbering_map)))
    segments = enumerate_backrub_segments(prepared, pose_stack, all_blocks)
    seg = next(s for s in segments if s.end_block - s.start_block >= 3)

    orig_coords = pose_stack.coords.clone()
    origins = orig_coords[:, seg.ca_i_atom, :]
    axes = orig_coords[:, seg.ca_j_atom, :] - origins
    angles = torch.tensor([math.radians(15.0)], dtype=torch.float32, device=device)

    rotated = rotate_around_axes(
        orig_coords,
        origins,
        axes,
        angles,
        seg.moved_atom_mask.unsqueeze(0),
    )

    assert rotated.shape == orig_coords.shape
    assert rotated.dtype == torch.float32

    # Pivots move by < 1e-6 A (exact 0.0 since outside moved_atom_mask).
    ca_i_shift = float((rotated[0, seg.ca_i_atom] - orig_coords[0, seg.ca_i_atom]).norm().item())
    ca_j_shift = float((rotated[0, seg.ca_j_atom] - orig_coords[0, seg.ca_j_atom]).norm().item())
    assert ca_i_shift < 1e-6
    assert ca_j_shift < 1e-6

    # Exterior atoms move by exact 0.0.
    ext_mask = ~seg.moved_atom_mask
    assert float((rotated[0, ext_mask] - orig_coords[0, ext_mask]).abs().max().item()) == 0.0

    # Moved atoms actually rotate (> 0.1 A).
    moved_disp = (rotated[0, seg.moved_atom_mask] - orig_coords[0, seg.moved_atom_mask]).norm(
        dim=-1
    )
    assert float(moved_disp.max().item()) > 0.1

    # Pairwise internal distances (including to CA(i) and CA(j)) preserved to < 1e-5 A.
    intra_mask = seg.moved_atom_mask.clone()
    intra_mask[seg.ca_i_atom] = True
    intra_mask[seg.ca_j_atom] = True
    dist_before = torch.cdist(
        orig_coords[0, intra_mask].to(torch.float64),
        orig_coords[0, intra_mask].to(torch.float64),
        compute_mode="donot_use_mm_for_euclid_dist",
    )
    dist_after = torch.cdist(
        rotated[0, intra_mask].to(torch.float64),
        rotated[0, intra_mask].to(torch.float64),
        compute_mode="donot_use_mm_for_euclid_dist",
    )
    assert float((dist_after - dist_before).abs().max().item()) < 1e-5

    # Batched multi-pose rotation handles zero angle and degenerate zero axis safely.
    batch_coords = orig_coords.expand(3, -1, -1).clone()
    seg2 = segments[-1]
    batch_origins = torch.stack(
        [
            batch_coords[0, seg.ca_i_atom],
            batch_coords[1, seg.ca_i_atom],
            batch_coords[2, seg2.ca_i_atom],
        ],
        dim=0,
    )
    batch_axes = torch.stack(
        [
            batch_coords[0, seg.ca_j_atom] - batch_coords[0, seg.ca_i_atom],
            torch.zeros(3, dtype=torch.float32, device=device),
            batch_coords[2, seg2.ca_j_atom] - batch_coords[2, seg2.ca_i_atom],
        ],
        dim=0,
    )
    batch_angles = torch.tensor(
        [0.0, math.radians(15.0), math.radians(-10.0)],
        dtype=torch.float32,
        device=device,
    )
    batch_masks = torch.stack(
        [seg.moved_atom_mask, seg.moved_atom_mask, seg2.moved_atom_mask], dim=0
    )
    batch_rot = rotate_around_axes(
        batch_coords, batch_origins, batch_axes, batch_angles, batch_masks
    )
    assert bool(torch.isfinite(batch_rot).all().item())
    assert torch.equal(batch_rot[0], batch_coords[0])
    assert torch.equal(batch_rot[1], batch_coords[1])
    assert float((batch_rot[2, ~seg2.moved_atom_mask] - batch_coords[2, ~seg2.moved_atom_mask]).abs().max().item()) == 0.0


def test_tmol_backrub_mc_reproducible_diverse_and_zero_exterior_drift(
    mini_interface_pdb: Path,
    mini_interface_with_hetatm_pdb: Path,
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
        prepared, base_coords, Phase2Config(max_min_iter=20), device
    )

    cfg = TmolBackrubConfig(num_frames=4, num_steps=40, settle_max_iter=20, seed=42)
    gen = TmolBackrubGenerator(cfg)
    assert isinstance(gen, EnsembleGenerator)

    cache = EnsembleCache(tmp_path / "cache")
    res1 = gen.generate(prepared, device, active_region=restricted_active, cache=cache)
    assert res1.cache_hit is False
    assert res1.cache_key is not None
    assert res1.active_region_indices == restricted_active
    assert res1.phase2_override == {}
    assert res1.pose_stack.n_poses == 4
    assert len(res1.frame_energies) == 4
    assert all(np.isfinite(e) for e in res1.frame_energies)

    # Full unmasked beta2016 energy check.
    sfxn = tmol.beta2016_score_function(device=device)
    wpsm_full = sfxn.render_whole_pose_scoring_module(res1.pose_stack, cuda_graph=False)
    expected_energies = wpsm_full(res1.pose_stack.coords.detach().to(torch.float64)).detach().tolist()
    assert list(res1.frame_energies) == pytest.approx(expected_energies, abs=1e-6)

    # Cache hit on second call.
    res2 = gen.generate(prepared, device, active_region=restricted_active, cache=cache)
    assert res2.cache_hit is True
    assert res2.cache_key == res1.cache_key
    assert torch.equal(res2.pose_stack.coords, res1.pose_stack.coords)
    assert res2.frame_energies == res1.frame_energies

    # Bit-exact reproducibility without cache.
    res3 = gen.generate(prepared, device, active_region=restricted_active, cache=None)
    assert res3.cache_hit is False
    assert res3.cache_key is None
    assert torch.equal(res3.pose_stack.coords, res1.pose_stack.coords)
    assert res3.frame_energies == res1.frame_energies

    # Zero exterior drift outside active_region (vs settled WT and across frames).
    is_active, is_exterior = _active_and_exterior_atom_masks(res1.pose_stack, restricted_active)
    assert bool(is_active.any().item())
    assert bool(is_exterior.any().item())

    ext_diff_vs_settled = (
        res1.pose_stack.coords[:, is_exterior[0]] - settled_ref.coords[:, is_exterior[0]]
    ).abs()
    assert float(ext_diff_vs_settled.max().item()) == 0.0
    max_abs_exterior_drift = float(
        (res1.pose_stack.coords[:, is_exterior[0]] - res1.pose_stack.coords[0:1, is_exterior[0]])
        .abs()
        .max()
        .item()
    )
    assert max_abs_exterior_drift == 0.0

    # Non-zero inter-frame coordinate diversity inside active_region.
    active_coords = res1.pose_stack.coords[:, is_active[0], :]
    interframe_diffs = (active_coords.unsqueeze(1) - active_coords.unsqueeze(0)).abs()
    assert float(interframe_diffs.max().item()) > 1e-3

    # Also verify settle_max_iter=0 has 0.0 exterior drift relative to raw prepared coords.
    raw_ps = build_pose_stack_from_prepared(prepared, base_coords, device)
    gen_nosettle = TmolBackrubGenerator(
        TmolBackrubConfig(num_frames=2, num_steps=20, settle_max_iter=0, seed=7)
    )
    res_nosettle = gen_nosettle.generate(prepared, device, active_region=restricted_active)
    assert (
        float(
            (res_nosettle.pose_stack.coords[:, is_exterior[0]] - raw_ps.coords[:, is_exterior[0]])
            .abs()
            .max()
            .item()
        )
        == 0.0
    )

    # Active-region-scaled default (num_steps=None) and num_steps=0 edge case.
    res_scaled = TmolBackrubGenerator(
        TmolBackrubConfig(num_frames=2, num_steps=None, steps_per_active_residue=3, settle_max_iter=5, seed=3)
    ).generate(prepared, device, active_region=restricted_active)
    assert res_scaled.pose_stack.n_poses == 2
    assert all(np.isfinite(e) for e in res_scaled.frame_energies)

    res_zero_steps = TmolBackrubGenerator(
        TmolBackrubConfig(num_frames=2, num_steps=0, settle_max_iter=5, seed=3)
    ).generate(prepared, device, active_region=restricted_active)
    assert res_zero_steps.pose_stack.n_poses == 2
    assert all(np.isfinite(e) for e in res_zero_steps.frame_energies)

    # Preserved ligand ParameterDatabase works with MC.
    het_prep = prepare_complex(
        ComplexSpec(
            structure_path=mini_interface_with_hetatm_pdb,
            paratope_chains=("H",),
            antigen_chains=("A",),
        ),
        hetatm_policy=HetatmPolicy.PRESERVE,
    )
    res_het = TmolBackrubGenerator(
        TmolBackrubConfig(num_frames=2, num_steps=15, settle_max_iter=5, seed=9)
    ).generate(het_prep, device)
    assert res_het.pose_stack.n_poses == 2
    assert all(np.isfinite(e) for e in res_het.frame_energies)


def test_tmol_backrub_mala_finite_diverse_and_zero_exterior_drift(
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
        prepared, base_coords, Phase2Config(max_min_iter=20), device
    )

    cfg = TmolBackrubConfig(
        num_frames=3,
        sampler="mala",
        num_steps=15,
        settle_max_iter=20,
        seed=11,
    )
    gen = TmolBackrubGenerator(cfg)
    cache = EnsembleCache(tmp_path / "mala_cache")

    res1 = gen.generate(prepared, device, active_region=restricted_active, cache=cache)
    assert res1.cache_hit is False
    assert res1.pose_stack.n_poses == 3
    assert res1.phase2_override == {}
    assert len(res1.frame_energies) == 3
    assert all(np.isfinite(e) for e in res1.frame_energies)
    assert not res1.pose_stack.coords.requires_grad

    # Zero exterior drift outside active_region.
    is_active, is_exterior = _active_and_exterior_atom_masks(res1.pose_stack, restricted_active)
    assert (
        float(
            (res1.pose_stack.coords[:, is_exterior[0]] - settled_ref.coords[:, is_exterior[0]])
            .abs()
            .max()
            .item()
        )
        == 0.0
    )
    assert (
        float(
            (res1.pose_stack.coords[:, is_exterior[0]] - res1.pose_stack.coords[0:1, is_exterior[0]])
            .abs()
            .max()
            .item()
        )
        == 0.0
    )

    # Non-zero active-region motion (relative to settled WT and across frames).
    active_disp = (
        res1.pose_stack.coords[:, is_active[0]] - settled_ref.coords[:, is_active[0]]
    ).abs()
    assert float(active_disp.max().item()) > 1e-4
    active_coords = res1.pose_stack.coords[:, is_active[0], :]
    interframe_diffs = (active_coords.unsqueeze(1) - active_coords.unsqueeze(0)).abs()
    assert float(interframe_diffs.max().item()) > 1e-4

    # Deterministic output and cache hit.
    res_repeat = gen.generate(prepared, device, active_region=restricted_active, cache=None)
    assert torch.equal(res_repeat.pose_stack.coords, res1.pose_stack.coords)
    assert res_repeat.frame_energies == res1.frame_energies

    res_cached = gen.generate(prepared, device, active_region=restricted_active, cache=cache)
    assert res_cached.cache_hit is True
    assert torch.equal(res_cached.pose_stack.coords, res1.pose_stack.coords)

    # Default active_region=None and Phase-2 scoring integration.
    res_default = gen.generate(prepared, device)
    assert res_default.pose_stack.n_poses == 3
    assert all(np.isfinite(e) for e in res_default.frame_energies)
    p2_results, p2_stats = score_phase2_ensemble(
        prepared=prepared,
        ensemble_pose_stack=res_default.pose_stack,
        mutation_sets=[parse_mutation_set("H:A3A"), parse_mutation_set("H:A3W")],
        config=Phase2Config(max_min_iter=10),
        device=device,
    )
    assert len(p2_results) == 2
    assert p2_stats.max_abs_exterior_drift == 0.0
    assert abs(p2_results[0].ddg_raw) < 1e-4
    assert np.isfinite(p2_results[1].ddg_raw)

    # Verify tmol_backrub module does not import optional openmm/pdbfixer dependencies.
    tmol_backrub_path = (
        Path(__file__).resolve().parents[2] / "src" / "boundry" / "ensembles" / "tmol_backrub.py"
    )
    tree = ast.parse(tmol_backrub_path.read_text(encoding="utf-8"))
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])
    assert "openmm" not in imported_roots
    assert "pdbfixer" not in imported_roots


def test_tmol_backrub_chi_moves_disulfide_exclusion_and_empty_active_region(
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

    # Pure chi moves (backrub_prob=0.0) on block 1 (TYR H:2) keep backbone N/CA/C/O frozen.
    active_tyr = frozenset({1})
    settled_ref = settle_pose_stack(
        prepared, base_coords, Phase2Config(max_min_iter=10), device
    )
    res_chi = TmolBackrubGenerator(
        TmolBackrubConfig(
            num_frames=3,
            num_steps=30,
            backrub_prob=0.0,
            settle_max_iter=10,
            seed=17,
        )
    ).generate(prepared, device, active_region=active_tyr)

    pbt = res_chi.pose_stack.packed_block_types
    bt_tyr = pbt.active_block_types[int(res_chi.pose_stack.block_type_ind64[0, 1].item())]
    off_tyr = int(res_chi.pose_stack.block_coord_offset64[0, 1].item())
    bb_atoms = [off_tyr + bt_tyr.atom_to_idx[name] for name in ("N", "CA", "C", "O")]
    sc_atoms = [
        off_tyr + idx
        for name, idx in bt_tyr.atom_to_idx.items()
        if name not in ("N", "CA", "C", "O", "H", "HA")
    ]
    assert (
        float(
            (res_chi.pose_stack.coords[:, bb_atoms] - settled_ref.coords[:, bb_atoms])
            .abs()
            .max()
            .item()
        )
        == 0.0
    )
    assert (
        float(
            (res_chi.pose_stack.coords[:, sc_atoms] - settled_ref.coords[:, sc_atoms])
            .abs()
            .max()
            .item()
        )
        > 1e-3
    )

    # Empty active_region and single-ALA active_region run cleanly for both MC and MALA.
    ala_only = frozenset({2})
    for sampler in ("mc", "mala"):
        for region in (frozenset(), ala_only):
            res_edge = TmolBackrubGenerator(
                TmolBackrubConfig(
                    num_frames=2,
                    sampler=sampler,
                    num_steps=5,
                    settle_max_iter=5,
                    seed=5,
                )
            ).generate(prepared, device, active_region=region)
            assert res_edge.pose_stack.n_poses == 2
            assert all(np.isfinite(e) for e in res_edge.frame_energies)

    # Disulfide-bonded cysteine in covalent_links is excluded from side-chain chi moves.
    dslf_pdb = tmp_path / "disulfide_chi.pdb"
    dslf_pdb.write_text(
        """\
ATOM      1  N   CYS H   1       0.000   0.000   0.000  1.00  0.00           N  
ATOM      2  CA  CYS H   1       1.458   0.000   0.000  1.00  0.00           C  
ATOM      3  C   CYS H   1       2.009   1.420   0.000  1.00  0.00           C  
ATOM      4  O   CYS H   1       1.540   2.278  -0.748  1.00  0.00           O  
ATOM      5  CB  CYS H   1       1.980  -0.754  -1.207  1.00  0.00           C  
ATOM      6  SG  CYS H   1       1.800   0.000  -2.800  1.00  0.00           S  
ATOM      7  N   CYS A   1       1.800   3.000  -5.000  1.00  0.00           N  
ATOM      8  CA  CYS A   1       1.800   1.542  -5.000  1.00  0.00           C  
ATOM      9  C   CYS A   1       3.220   1.000  -5.000  1.00  0.00           C  
ATOM     10  O   CYS A   1       4.078   1.469  -4.252  1.00  0.00           O  
ATOM     11  CB  CYS A   1       1.800   0.754  -3.793  1.00  0.00           C  
ATOM     12  SG  CYS A   1       1.800   1.900  -2.200  1.00  0.00           S  
END
"""
    )
    dslf_prep = prepare_complex(
        ComplexSpec(structure_path=dslf_pdb, paratope_chains=("H",), antigen_chains=("A",))
    )
    assert len(dslf_prep.covalent_links) == 1
    dslf_settled = settle_pose_stack(
        dslf_prep,
        torch.as_tensor(dslf_prep.atom_array.coord, dtype=torch.float32),
        Phase2Config(max_min_iter=5),
        device,
    )
    res_dslf = TmolBackrubGenerator(
        TmolBackrubConfig(
            num_frames=2,
            num_steps=15,
            backrub_prob=0.0,
            settle_max_iter=5,
            seed=8,
        )
    ).generate(dslf_prep, device, active_region=frozenset({0, 1}))
    assert torch.equal(
        res_dslf.pose_stack.coords,
        dslf_settled.coords.expand(2, -1, -1),
    )


def test_tmol_backrub_mala_rejects_nonfinite_proposals_before_wpsm_and_uniform_guard(
    mini_interface_pdb: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    from tmol.pose._pose_stack_builder import PoseStackBuilder

    import boundry.ensembles.tmol_backrub as backrub_mod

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
        prepared, base_coords, Phase2Config(max_min_iter=10), device
    )

    # Spy on _eval_mala_energy_and_grad to assert non-finite coords NEVER reach wpsm.
    orig_eval = backrub_mod._eval_mala_energy_and_grad
    saw_nonfinite_input = False

    def _spy_eval(coords, *args, **kwargs):
        nonlocal saw_nonfinite_input
        if not bool(torch.isfinite(coords).all().item()):
            saw_nonfinite_input = True
        return orig_eval(coords, *args, **kwargs)

    monkeypatch.setattr(backrub_mod, "_eval_mala_energy_and_grad", _spy_eval)

    # Huge mala_step_size overflows float32 proposal to +-Inf/NaN; must cleanly reject without corrupting coords.
    huge_res = TmolBackrubGenerator(
        TmolBackrubConfig(
            num_frames=2,
            sampler="mala",
            num_steps=3,
            mala_step_size=1e38,
            settle_max_iter=10,
            seed=19,
        )
    ).generate(prepared, device, active_region=restricted_active)
    assert not saw_nonfinite_input
    assert bool(torch.isfinite(huge_res.pose_stack.coords).all().item())
    assert all(np.isfinite(e) for e in huge_res.frame_energies)
    assert torch.equal(huge_res.pose_stack.coords, settled_ref.coords.expand(2, -1, -1))

    # Also test explicit NaN gradient returned from _eval_mala_energy_and_grad.
    def _nan_grad_eval(coords, *args, **kwargs):
        if not bool(torch.isfinite(coords).all().item()):
            raise AssertionError("Non-finite coordinates leaked into _eval_mala_energy_and_grad!")
        e, g = orig_eval(coords, *args, **kwargs)
        bad_g = g.clone()
        bad_g[0, 0, 0] = float("nan")
        return e, bad_g

    monkeypatch.setattr(backrub_mod, "_eval_mala_energy_and_grad", _nan_grad_eval)
    nan_res = TmolBackrubGenerator(
        TmolBackrubConfig(
            num_frames=2,
            sampler="mala",
            num_steps=3,
            mala_step_size=1e-4,
            settle_max_iter=10,
            seed=23,
        )
    ).generate(prepared, device, active_region=restricted_active)
    assert bool(torch.isfinite(nan_res.pose_stack.coords).all().item())
    assert all(np.isfinite(e) for e in nan_res.frame_energies)
    assert torch.equal(nan_res.pose_stack.coords[0], settled_ref.coords[0])
    monkeypatch.undo()

    # enumerate_backrub_segments rejects heterogeneous multi-frame stacks (e.g. shifted offsets).
    ps_single = build_pose_stack_from_prepared(prepared, base_coords, device)
    shifted_ps = PoseStackBuilder.from_poses([ps_single, ps_single], device=device)
    shifted_ps.block_coord_offset64[1, -1] = shifted_ps.block_coord_offset64[1, -1] + 1
    with pytest.raises(ValueError, match="block_type_ind64"):
        enumerate_backrub_segments(
            prepared,
            shifted_ps,
            frozenset(range(len(prepared.numbering_map))),
        )


def _rotation_matrix_aligning(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Return a proper SO(3) rotation matrix carrying unit vector ``src`` onto ``dst``."""
    u = src / np.linalg.norm(src)
    v = dst / np.linalg.norm(dst)
    cross = np.cross(u, v)
    dot = float(np.dot(u, v))
    sin_norm = float(np.linalg.norm(cross))
    if sin_norm < 1e-8:
        if dot > 0.0:
            return np.eye(3, dtype=np.float64)
        # 180-degree rotation around any axis orthogonal to u.
        ortho = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = ortho - np.dot(ortho, u) * u
        axis = axis / np.linalg.norm(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3, dtype=np.float64)
    k = cross / sin_norm
    k_mat = np.array(
        [[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + sin_norm * k_mat + (1.0 - dot) * (k_mat @ k_mat)


def _build_glycosylated_h4_pdb(path: Path) -> Path:
    """Build mini interface PDB with ASN H:4 covalently N-glycosylated by NAG H:301."""
    h_lines: list[str] = []
    cg_coord = np.zeros(3, dtype=np.float64)
    nd2_coord = np.zeros(3, dtype=np.float64)
    for line in _CHAIN_H_LINES:
        if not line.startswith("ATOM  "):
            h_lines.append(line)
            continue
        resseq = int(line[22:26])
        if resseq != 4:
            h_lines.append(line)
            continue
        atom_name = line[12:16].strip()
        element = line[76:78].strip()
        if element == "H":
            continue
        if atom_name == "CG":
            cg_coord = np.array(
                [float(line[30:38]), float(line[38:46]), float(line[46:54])],
                dtype=np.float64,
            )
        if atom_name == "OD2":
            nd2_coord = np.array(
                [float(line[30:38]), float(line[38:46]), float(line[46:54])],
                dtype=np.float64,
            )
            line = f"{line[:12]} ND2 ASN{line[20:76]} N  "
        else:
            line = f"{line[:17]}ASN{line[20:]}"
        h_lines.append(line)

    # Orient right-handed D-NAG from _HETATM_NAG_LINES (without leaving O1/HO1) onto ASN H:4 ND2.
    nag_parsed: list[tuple[str, str, np.ndarray]] = []
    c1_orig = np.zeros(3, dtype=np.float64)
    o1_orig = np.zeros(3, dtype=np.float64)
    for line in _HETATM_NAG_LINES:
        atom_name = line[12:16].strip()
        element = line[76:78].strip()
        xyz = np.array(
            [float(line[30:38]), float(line[38:46]), float(line[46:54])],
            dtype=np.float64,
        )
        if atom_name == "C1":
            c1_orig = xyz
        elif atom_name == "O1":
            o1_orig = xyz
        if atom_name in {"O1", "HO1"}:
            continue
        nag_parsed.append((atom_name, element, xyz))

    bond_dir = nd2_coord - cg_coord
    bond_dir = bond_dir / np.linalg.norm(bond_dir)
    rot = _rotation_matrix_aligning(c1_orig - o1_orig, bond_dir)
    c1_target = nd2_coord + 1.45 * bond_dir

    nag_lines: list[str] = []
    for idx, (atom_name, element, xyz) in enumerate(nag_parsed, start=249):
        new_xyz = c1_target + rot @ (xyz - c1_orig)
        atom_field = f" {atom_name:<3s}" if len(atom_name) < 4 else f"{atom_name:<4s}"
        nag_lines.append(
            f"HETATM{idx:5d} {atom_field} NAG H 301    "
            f"{new_xyz[0]:8.3f}{new_xyz[1]:8.3f}{new_xyz[2]:8.3f}"
            f"  1.00  0.00          {element:>2s}  "
        )

    path.write_text("\n".join([*h_lines, *_CHAIN_A_LINES, *nag_lines, "END", ""]))
    return path


def test_backrub_corotates_interior_glycosylated_tree_without_shearing_bond(
    tmp_path: Path,
) -> None:
    pdb_path = _build_glycosylated_h4_pdb(tmp_path / "glycan_backrub.pdb")
    prepared = prepare_complex(
        ComplexSpec(structure_path=pdb_path, paratope_chains=("H",), antigen_chains=("A",)),
        hetatm_policy=HetatmPolicy.PRESERVE,
    )
    nmap = prepared.numbering_map
    asn_idx = nmap.to_index(ResidueId("H", 4))
    nag_idx = nmap.to_index(ResidueId("H", 301))
    assert CovalentLink(asn_idx, "ND2", nag_idx, "C1", "glycosidic") in prepared.covalent_links

    device = torch.device("cpu")
    coords = torch.as_tensor(prepared.atom_array.coord, dtype=torch.float32)
    pose_stack = build_pose_stack_from_prepared(prepared, coords, device)
    pbt = pose_stack.packed_block_types

    bt_asn = pbt.active_block_types[int(pose_stack.block_type_ind64[0, asn_idx].item())]
    off_asn = int(pose_stack.block_coord_offset64[0, asn_idx].item())
    nd2_atom = off_asn + int(bt_asn.atom_to_idx["ND2"])

    bt_nag = pbt.active_block_types[int(pose_stack.block_type_ind64[0, nag_idx].item())]
    off_nag = int(pose_stack.block_coord_offset64[0, nag_idx].item())
    c1_atom = off_nag + int(bt_nag.atom_to_idx["C1"])

    # 1) Full active_region including ASN + NAG -> segment moved_atom_mask covers both ASN and NAG,
    #    and rotating by 0.2 rad preserves ASN:ND2 - NAG:C1 bond length within 1e-4 A.
    all_blocks = frozenset(range(len(nmap)))
    full_segs = enumerate_backrub_segments(prepared, pose_stack, all_blocks, min_sep=2, max_sep=6)
    spanning = [s for s in full_segs if s.start_block < asn_idx < s.end_block]
    assert len(spanning) > 0

    seg = spanning[0]
    assert bool(seg.moved_atom_mask[off_asn : off_asn + bt_asn.n_atoms].all().item())
    assert bool(seg.moved_atom_mask[off_nag : off_nag + bt_nag.n_atoms].all().item())

    orig_coords = pose_stack.coords.clone()
    bond_before = float((orig_coords[0, nd2_atom] - orig_coords[0, c1_atom]).norm().item())
    origins = orig_coords[:, seg.ca_i_atom, :]
    axes = orig_coords[:, seg.ca_j_atom, :] - origins
    angles = torch.tensor([0.2], dtype=torch.float32, device=device)
    rotated = rotate_around_axes(
        orig_coords, origins, axes, angles, seg.moved_atom_mask.unsqueeze(0)
    )
    bond_after = float((rotated[0, nd2_atom] - rotated[0, c1_atom]).norm().item())
    assert abs(bond_after - bond_before) < 1e-4

    nag_disp = (
        rotated[0, off_nag : off_nag + bt_nag.n_atoms]
        - orig_coords[0, off_nag : off_nag + bt_nag.n_atoms]
    ).norm(dim=-1)
    assert float(nag_disp.max().item()) > 0.05

    # Segments with ASN as start or end pivot keep NAG stationary and preserve the glycosidic bond.
    pivot_segs = [s for s in full_segs if s.start_block == asn_idx or s.end_block == asn_idx]
    assert len(pivot_segs) > 0
    for pseg in pivot_segs:
        assert not bool(pseg.moved_atom_mask[off_nag : off_nag + bt_nag.n_atoms].any().item())

    # 2) Explicit active_region including ASN but omitting NAG -> no segment spans ASN as interior k.
    partial_active = all_blocks - {nag_idx}
    partial_segs = enumerate_backrub_segments(
        prepared, pose_stack, partial_active, min_sep=2, max_sep=6
    )
    assert not any(s.start_block < asn_idx < s.end_block for s in partial_segs)
    assert len(partial_segs) > 0


