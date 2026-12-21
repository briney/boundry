from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

import boundry
from boundry.core.errors import InterfaceHetatmError
from boundry.core.prep import _heavy_atom_mask, _residue_spans, prepare_complex
from boundry.core.types import ComplexSpec, HetatmPolicy, ResidueId
from boundry.ensembles.base import (
    OpenMMMdConfig,
    TmolBackrubConfig,
    TmolFastRelaxConfig,
)
from boundry.scoring.phase2 import (
    Phase2Config,
    _build_block_type_metadata,
    _map_pose_atoms_to_blocks,
)
from boundry.scoring.shell import resolve_shell

FIXTURE_6WPS = Path(__file__).resolve().parents[1] / "fixtures" / "6wps_s309_rbd_n343.pdb"

EXPECTED_N_GLYCANS: tuple[tuple[ResidueId, str], ...] = (
    (ResidueId("N", 1), "NAG"),
    (ResidueId("N", 2), "NAG"),
    (ResidueId("N", 3), "BMA"),
    (ResidueId("N", 4), "MAN"),
    (ResidueId("N", 5), "MAN"),
    (ResidueId("N", 6), "FUC"),
)

EXPECTED_GLYCOSIDIC_LINKS: frozenset[tuple[str, str, str, str]] = frozenset(
    {
        ("A:343", "ND2", "N:1", "C1"),
        ("N:1", "O4", "N:2", "C1"),
        ("N:2", "O4", "N:3", "C1"),
        ("N:3", "O3", "N:4", "C1"),
        ("N:3", "O6", "N:5", "C1"),
        ("N:1", "O6", "N:6", "C1"),
    }
)


def _spec_6wps() -> ComplexSpec:
    assert FIXTURE_6WPS.is_file(), f"Missing offline 6WPS fixture: {FIXTURE_6WPS}"
    return ComplexSpec(
        structure_path=FIXTURE_6WPS,
        paratope_chains=("H", "L"),
        antigen_chains=("A",),
        crop_mode="chains",
    )


def _prepared_heavy_coords_and_blocks(prepared) -> tuple[torch.Tensor, torch.Tensor]:
    heavy_mask = _heavy_atom_mask(prepared.atom_array)
    starts = _residue_spans(prepared.atom_array)
    block_of_atom = np.empty(len(prepared.atom_array), dtype=np.int64)
    for b_idx in range(len(starts) - 1):
        block_of_atom[int(starts[b_idx]) : int(starts[b_idx + 1])] = b_idx
    heavy_coords = torch.as_tensor(prepared.atom_array.coord[heavy_mask], dtype=torch.float32)
    heavy_blocks = torch.as_tensor(block_of_atom[heavy_mask], dtype=torch.long)
    return heavy_coords, heavy_blocks


def _min_atom_distance(
    atom_array,
    chain_a: str,
    res_a: int,
    atom_a: str | None,
    chain_b: str,
    res_b: int,
    atom_b: str | None,
) -> float:
    mask_a = (atom_array.chain_id == chain_a) & (atom_array.res_id == res_a)
    if atom_a is not None:
        mask_a &= atom_array.atom_name == atom_a
    mask_b = (atom_array.chain_id == chain_b) & (atom_array.res_id == res_b)
    if atom_b is not None:
        mask_b &= atom_array.atom_name == atom_b
    coords_a = np.asarray(atom_array.coord[mask_a], dtype=np.float64)
    coords_b = np.asarray(atom_array.coord[mask_b], dtype=np.float64)
    assert len(coords_a) > 0 and len(coords_b) > 0
    return float(np.linalg.norm(coords_a[:, None, :] - coords_b[None, :, :], axis=-1).min())


def test_6wps_s309_n343_glycan_prep_inheritance_and_strict_gate() -> None:
    """Verify STRICT gate, transitive N343 glycan inheritance, and B/S decoy dropping on 6WPS."""
    spec = _spec_6wps()

    # 1) HetatmPolicy.STRICT fails fast with InterfaceHetatmError naming chain N glycan blocks.
    with pytest.raises(InterfaceHetatmError) as exc_info:
        prepare_complex(spec, hetatm_policy=HetatmPolicy.STRICT)
    err_msg = str(exc_info.value)
    assert "N:1" in err_msg or "N:5" in err_msg or "N:6" in err_msg
    assert "NAG" in err_msg or "MAN" in err_msg or "FUC" in err_msg

    # 2) HetatmPolicy.PRESERVE retains all 6 N glycan blocks in antigen_block_indices,
    #    detects all 6 glycosidic links (A:343->N:1..N:6), and drops decoy chains B and S.
    prepared = prepare_complex(spec, hetatm_policy=HetatmPolicy.PRESERVE)
    assert prepared.chain_break_after_indices == frozenset()

    kept_chains = set(prepared.atom_array.chain_id.tolist())
    assert kept_chains == {"H", "L", "A", "N"}
    assert "B" not in kept_chains
    assert "S" not in kept_chains

    glycan_indices: set[int] = set()
    for rid, expected_resname in EXPECTED_N_GLYCANS:
        b_idx = prepared.numbering_map.to_index(rid)
        glycan_indices.add(b_idx)
        assert prepared.block_types[b_idx] == expected_resname
        assert not bool(prepared.is_polymer[b_idx])
        assert b_idx in prepared.antigen_block_indices
        assert b_idx not in prepared.paratope_block_indices

    glycosidic_links = {
        (
            prepared.numbering_map.to_residue_id(link.block_a).format(),
            link.atom_a,
            prepared.numbering_map.to_residue_id(link.block_b).format(),
            link.atom_b,
        )
        for link in prepared.covalent_links
        if link.link_type == "glycosidic"
    }
    assert glycosidic_links == EXPECTED_GLYCOSIDIC_LINKS

    # Verify authentic 6WPS contact distances from RCSB coordinates.
    d_asn_nag = _min_atom_distance(prepared.atom_array, "A", 343, "ND2", "N", 1, "C1")
    d_l58_man5 = _min_atom_distance(prepared.atom_array, "L", 58, "N", "N", 5, "O6")
    d_h112_fuc6 = _min_atom_distance(prepared.atom_array, "H", 112, None, "N", 6, None)
    assert abs(d_asn_nag - 1.492) < 0.01
    assert abs(d_l58_man5 - 3.057) < 0.01
    assert d_h112_fuc6 < 4.0

    # Verify atomic glycosidic expansion pulls all 6 N glycan blocks + A:343 into 8.0 A shells.
    heavy_coords, heavy_blocks = _prepared_heavy_coords_and_blocks(prepared)
    a343_idx = prepared.numbering_map.to_index(ResidueId("A", 343))
    expected_tree = glycan_indices | {a343_idx}
    for target_rid in (ResidueId("H", 112), ResidueId("L", 58)):
        target_idx = prepared.numbering_map.to_index(target_rid)
        shell = resolve_shell(
            heavy_coords,
            heavy_blocks,
            (target_idx,),
            radius_angstrom=8.0,
            covalent_links=prepared.covalent_links,
        )
        assert expected_tree.issubset(shell)


def _assert_6wps_protocol_glycan_sensitivity(
    spec: ComplexSpec,
    proto_label: str,
    proto_cfg,
    phase2_cfg: Phase2Config,
    *,
    cache_dir: Path | None = None,
) -> None:
    mutations = ["H:G112G", "H:G112W"]
    res_preserve = boundry.score_mutations(
        spec,
        mutations,
        protocol=proto_cfg,
        phase2_config=phase2_cfg,
        hetatm_policy=HetatmPolicy.PRESERVE,
        cache_dir=cache_dir,
        device="cpu",
    )
    res_stripped = boundry.score_mutations(
        spec,
        mutations,
        protocol=proto_cfg,
        phase2_config=phase2_cfg,
        hetatm_policy=HetatmPolicy.WARN_AND_STRIP,
        device="cpu",
    )

    wt_preserve, mut_preserve = res_preserve
    wt_stripped, mut_stripped = res_stripped

    assert math.isfinite(wt_preserve.ddg_raw), f"{proto_label}: non-finite WT PRESERVE ddg"
    assert math.isfinite(wt_stripped.ddg_raw), f"{proto_label}: non-finite WT STRIP ddg"
    assert abs(wt_preserve.ddg_raw) < 0.05, (
        f"{proto_label}: WT control PRESERVE {wt_preserve.ddg_raw} >= 0.05 REU"
    )
    assert abs(wt_stripped.ddg_raw) < 0.05, (
        f"{proto_label}: WT control STRIP {wt_stripped.ddg_raw} >= 0.05 REU"
    )

    assert math.isfinite(mut_preserve.ddg_raw), f"{proto_label}: non-finite H:G112W PRESERVE ddg"
    assert math.isfinite(mut_stripped.ddg_raw), f"{proto_label}: non-finite H:G112W STRIP ddg"
    assert mut_preserve.ddg_raw > mut_stripped.ddg_raw + 3.0, (
        f"{proto_label}: expected H:G112W PRESERVE ({mut_preserve.ddg_raw:.3f}) "
        f"> WARN_AND_STRIP ({mut_stripped.ddg_raw:.3f}) + 3.0 REU"
    )


def test_6wps_s309_n343_glycan_end_to_end_tmol_scoring() -> None:
    """Verify pure-tmol 6WPS proteoglycan scoring across Backrub and FastRelax without OpenMM.

    In authentic SAbDab PDB 6WPS, S309 CDR-H3 H:GLY112 faces directly into core fucose
    N:6(FUC) (CA-to-FUC 3.88 A, virtual CB-to-FUC.C6 3.59 A), whereas L:GLY58's backbone
    amide contacts N:5(MAN).O6 (3.06 A) with its CA->CB vector pointing away from the sugar.
    Accordingly, H:G112W provides an authentic, strongly destabilizing glycan steric clash
    against the N343 core-fucosylated tree across all conformational protocols.
    """
    spec = _spec_6wps()
    backrub_cfg = TmolBackrubConfig(
        num_frames=2,
        num_steps=10,
        settle_max_iter=10,
        seed=0,
    )
    fastrelax_cfg = TmolFastRelaxConfig(
        mode="pre",
        num_frames=2,
        fa_rep_ramp=(0.25, 1.0),
        max_min_iter=10,
        settle_max_iter=10,
        seed=0,
    )
    phase2_cfg = Phase2Config(max_min_iter=15, seed=0)

    for proto_label, proto_cfg in (
        ("tmol_backrub", backrub_cfg),
        ("tmol_fastrelax", fastrelax_cfg),
    ):
        _assert_6wps_protocol_glycan_sensitivity(spec, proto_label, proto_cfg, phase2_cfg)


def test_6wps_s309_n343_glycan_end_to_end_openmm_md_scoring(tmp_path: Path) -> None:
    """Verify end-to-end 6WPS proteoglycan OpenMM gbn2 MD ensemble generation and scoring."""
    pytest.importorskip("openmm")
    pytest.importorskip("pdbfixer")

    spec = _spec_6wps()
    prepared_preserve = prepare_complex(spec, hetatm_policy=HetatmPolicy.PRESERVE)
    n_indices = {prepared_preserve.numbering_map.to_index(rid) for rid, _ in EXPECTED_N_GLYCANS}
    a343_idx = prepared_preserve.numbering_map.to_index(ResidueId("A", 343))
    h112_idx = prepared_preserve.numbering_map.to_index(ResidueId("H", 112))
    l58_idx = prepared_preserve.numbering_map.to_index(ResidueId("L", 58))

    md_cfg = OpenMMMdConfig(
        solvent="gbn2",
        num_frames=2,
        equilibration_steps=5,
        production_steps=10,
        settle_max_iter=10,
        seed=0,
    )
    phase2_cfg = Phase2Config(max_min_iter=15, seed=0)

    # 1) Generate OpenMM gbn2 MD ensemble into an EnsembleCache and assert all 6 glycan blocks
    #    remain intact in PreparedComplex, the OpenMM MD PoseStack, and the MD 8.0 A shells.
    cache_dir = tmp_path / "md_cache"
    md_ensemble = boundry.generate_ensemble(
        spec,
        protocol=md_cfg,
        hetatm_policy=HetatmPolicy.PRESERVE,
        cache_dir=cache_dir,
        device="cpu",
    )
    ps = md_ensemble.pose_stack
    assert ps.n_poses == 2
    assert ps.block_type_ind.shape[1] == len(prepared_preserve.block_types)

    active_bts = ps.packed_block_types.active_block_types
    bt_meta = _build_block_type_metadata(ps.packed_block_types, ps.device)
    atom_block_idx, is_heavy = _map_pose_atoms_to_blocks(ps, bt_meta)
    assert torch.equal(is_heavy[0], is_heavy[1])
    assert torch.equal(atom_block_idx[0], atom_block_idx[1])

    for rid, expected_resname in EXPECTED_N_GLYCANS:
        b_idx = prepared_preserve.numbering_map.to_index(rid)
        for pose_i in range(ps.n_poses):
            bt_ind = int(ps.block_type_ind[pose_i, b_idx].item())
            assert bt_ind >= 0
            assert active_bts[bt_ind].name.upper().startswith(expected_resname)
            heavy_sugar_mask = is_heavy[pose_i] & (atom_block_idx[pose_i] == b_idx)
            sugar_coords = ps.coords[pose_i, heavy_sugar_mask]
            assert sugar_coords.shape[0] >= 10
            assert bool(torch.isfinite(sugar_coords).all().item())

    # Evaluate the 8.0 A Phase-2 shell directly on the MD PoseStack heavy-atom frames.
    # All frames share the exact same per-atom layout for a fixed prepared structure.
    heavy_mask_0 = is_heavy[0]
    md_heavy_coords = ps.coords[:, heavy_mask_0, :]
    md_heavy_blocks = atom_block_idx[0, heavy_mask_0]
    for target_idx in (h112_idx, l58_idx):
        md_shell = resolve_shell(
            md_heavy_coords,
            md_heavy_blocks,
            (target_idx,),
            radius_angstrom=8.0,
            covalent_links=prepared_preserve.covalent_links,
        )
        assert (n_indices | {a343_idx}).issubset(md_shell)

    # 2) Score ["H:G112G", "H:G112W"] under HetatmPolicy.PRESERVE vs HetatmPolicy.WARN_AND_STRIP.
    _assert_6wps_protocol_glycan_sensitivity(
        spec,
        "openmm_md_gbn2",
        md_cfg,
        phase2_cfg,
        cache_dir=cache_dir,
    )
