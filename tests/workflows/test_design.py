from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import biotite.structure as struc
import numpy as np
import pytest
import torch
from biotite.structure.io import pdbx
from biotite.structure.io.pdb import PDBFile
from tmol.pose._pose_stack_builder import PoseStackBuilder

from boundry.core.errors import (
    InterfaceChainBreakError,
    ResidueNotFoundError,
    ValidationError,
)
from boundry.core.prep import (
    PreparedComplex,
    _heavy_atom_mask,
    _residue_spans,
    prepare_complex,
)
from boundry.core.types import (
    ComplexSpec,
    HetatmPolicy,
    Mutation,
    MutationSet,
    ResidueId,
    parse_mutation_set,
)
from boundry.scoring.phase2 import (
    Phase2Config,
    build_pose_stack_from_prepared,
)
from boundry.scoring.shell import resolve_shell
from boundry.workflows.design import (
    STANDARD_AMINO_ACIDS_3,
    LiabilityFilterConfig,
    _write_pdb_atomically,
    check_sequence_liabilities,
    detect_helical_block_indices,
    enumerate_single_site_mutations,
    materialize_lead_pdb,
    normalize_allowed_amino_acids,
    parse_residue_id,
    pose_to_atom_array_preserving_numbering,
    resolve_designable_positions,
    select_medoid_frame_index,
)


def _nerf_place(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    bond_len: float,
    bond_angle_deg: float,
    dihedral_deg: float,
) -> np.ndarray:
    """Place atom D given A-B-C with exact bond length, angle(B-C-D), and IUPAC dihedral(A-B-C-D)."""
    bc = c - b
    bc = bc / np.linalg.norm(bc)
    ab = b - a
    n = np.cross(ab, bc)
    n_norm = np.linalg.norm(n)
    if n_norm < 1e-8:
        n = np.cross(np.array([0.0, 0.0, 1.0]), bc)
        if np.linalg.norm(n) < 1e-8:
            n = np.cross(np.array([0.0, 1.0, 0.0]), bc)
        n = n / np.linalg.norm(n)
    else:
        n = n / n_norm
    m = np.cross(n, bc)

    theta = math.radians(bond_angle_deg)
    tau = math.radians(dihedral_deg)
    # In frame (bc, m, n), -cos(theta)*bc + sin(theta)*(cos(tau)*m + sin(tau)*n)
    # matches IUPAC right-handed dihedral sign in Biotite.
    direction = (
        -math.cos(theta) * bc
        + math.sin(theta) * math.cos(tau) * m
        + math.sin(theta) * math.sin(tau) * n
    )
    return c + bond_len * direction


def _build_peptide_chain(
    chain_id: str,
    res_names: list[str],
    *,
    phi_deg: float = -135.0,
    psi_deg: float = 135.0,
    origin: np.ndarray | None = None,
    break_after_offsets: set[int] | None = None,
    extra_atoms: dict[int, list[tuple[str, str, np.ndarray]]] | None = None,
) -> struc.AtomArray:
    """Synthesize a peptide chain AtomArray with controlled phi/psi dihedrals and optional breaks."""
    start_origin = np.zeros(3, dtype=np.float64) if origin is None else np.asarray(origin, dtype=np.float64)
    breaks = break_after_offsets or set()
    extras = extra_atoms or {}

    chain_ids: list[str] = []
    res_ids: list[int] = []
    ins_codes: list[str] = []
    res_name_list: list[str] = []
    atom_names: list[str] = []
    elements: list[str] = []
    heteros: list[bool] = []
    coords: list[np.ndarray] = []

    prev_n: np.ndarray | None = None
    prev_ca: np.ndarray | None = None
    prev_c: np.ndarray | None = None

    for idx, res_name in enumerate(res_names):
        if idx == 0:
            n_pos = start_origin.copy()
            ca_pos = n_pos + np.array([1.458, 0.0, 0.0], dtype=np.float64)
            c_pos = ca_pos + np.array(
                [
                    1.525 * math.cos(math.radians(180.0 - 111.2)),
                    1.525 * math.sin(math.radians(180.0 - 111.2)),
                    0.0,
                ],
                dtype=np.float64,
            )
        else:
            assert prev_n is not None and prev_ca is not None and prev_c is not None
            if (idx - 1) in breaks:
                # Translate the next unbroken segment by +12 A along X to create a clean chain break.
                shift = np.array([12.0, 0.0, 0.0], dtype=np.float64)
                n_pos = prev_c + shift
                ca_pos = n_pos + np.array([1.458, 0.0, 0.0], dtype=np.float64)
                c_pos = ca_pos + np.array(
                    [
                        1.525 * math.cos(math.radians(180.0 - 111.2)),
                        1.525 * math.sin(math.radians(180.0 - 111.2)),
                        0.0,
                    ],
                    dtype=np.float64,
                )
            else:
                n_pos = _nerf_place(prev_n, prev_ca, prev_c, 1.329, 116.2, psi_deg)
                ca_pos = _nerf_place(prev_ca, prev_c, n_pos, 1.458, 121.7, 180.0)
                c_pos = _nerf_place(prev_c, n_pos, ca_pos, 1.525, 111.2, phi_deg)

        o_pos = _nerf_place(n_pos, ca_pos, c_pos, 1.231, 120.8, psi_deg + 180.0)

        atoms_for_res: list[tuple[str, str, np.ndarray]] = [
            ("N", "N", n_pos),
            ("CA", "C", ca_pos),
            ("C", "C", c_pos),
            ("O", "O", o_pos),
        ]
        if idx in extras:
            atoms_for_res.extend(extras[idx])

        for aname, elem, xyz in atoms_for_res:
            chain_ids.append(chain_id)
            res_ids.append(idx + 1)
            ins_codes.append("")
            res_name_list.append(res_name)
            atom_names.append(aname)
            elements.append(elem)
            heteros.append(False)
            coords.append(xyz)

        prev_n, prev_ca, prev_c = n_pos, ca_pos, c_pos

    arr = struc.AtomArray(len(coords))
    arr.chain_id = np.array(chain_ids, dtype="U4")
    arr.res_id = np.array(res_ids, dtype=int)
    arr.ins_code = np.array(ins_codes, dtype="U1")
    arr.res_name = np.array(res_name_list, dtype="U5")
    arr.atom_name = np.array(atom_names, dtype="U6")
    arr.element = np.array(elements, dtype="U2")
    arr.hetero = np.array(heteros, dtype=bool)
    arr.coord = np.asarray(coords, dtype=np.float32)
    return arr


def _write_atom_array_pdb(atom_array: struc.AtomArray, path: Path) -> Path:
    pdb_file = PDBFile()
    pdb_file.set_structure(atom_array)
    pdb_file.write(path)
    return path


def _rotation_matrix_zyx(deg_z: float, deg_y: float, deg_x: float) -> np.ndarray:
    cz, sz = math.cos(math.radians(deg_z)), math.sin(math.radians(deg_z))
    cy, sy = math.cos(math.radians(deg_y)), math.sin(math.radians(deg_y))
    cx, sx = math.cos(math.radians(deg_x)), math.sin(math.radians(deg_x))
    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    return rz @ ry @ rx


def _atom_coord_lookup_by_block(
    prepared: PreparedComplex,
) -> dict[tuple[ResidueId, str], np.ndarray]:
    spans = _residue_spans(prepared.atom_array)
    lookup: dict[tuple[ResidueId, str], np.ndarray] = {}
    for b_idx in range(len(prepared.numbering_map)):
        rid = prepared.numbering_map.to_residue_id(b_idx)
        s, e = int(spans[b_idx]), int(spans[b_idx + 1])
        for a_idx in range(s, e):
            aname = str(prepared.atom_array.atom_name[a_idx]).strip()
            lookup[(rid, aname)] = np.asarray(prepared.atom_array.coord[a_idx], dtype=np.float64)
    return lookup


def _resolve_shell_from_prepared(
    prepared: PreparedComplex,
    mutation_set: MutationSet,
    radius_angstrom: float = 8.0,
) -> frozenset[int]:
    spans = _residue_spans(prepared.atom_array)
    atom_blocks = np.empty(prepared.atom_array.array_length(), dtype=np.int64)
    for b_idx in range(len(spans) - 1):
        atom_blocks[int(spans[b_idx]) : int(spans[b_idx + 1])] = b_idx
    heavy = _heavy_atom_mask(prepared.atom_array)
    heavy_coords = torch.as_tensor(prepared.atom_array.coord[heavy], dtype=torch.float32)
    heavy_blocks = torch.as_tensor(atom_blocks[heavy], dtype=torch.long)
    targets = tuple(prepared.numbering_map.to_index(m.residue_id) for m in mutation_set.mutations)
    return resolve_shell(
        heavy_coords=heavy_coords,
        heavy_block_idx=heavy_blocks,
        target_block_indices=targets,
        radius_angstrom=radius_angstrom,
    )


def test_parse_residue_id_and_normalize_allowed_amino_acids_and_config_validation() -> None:
    assert len(STANDARD_AMINO_ACIDS_3) == 20
    assert STANDARD_AMINO_ACIDS_3 == tuple(sorted(STANDARD_AMINO_ACIDS_3))

    assert parse_residue_id("H:100A") == ResidueId("H", 100, "A")
    assert parse_residue_id(" H:100a ") == ResidueId("H", 100, "a")
    assert parse_residue_id("H:100A") != parse_residue_id("H:100a")
    assert parse_residue_id("H:-2") == ResidueId("H", -2, "")
    assert parse_residue_id("H:-2B") == ResidueId("H", -2, "B")
    rid = ResidueId("L", 27, "C")
    assert parse_residue_id(rid) == rid

    for bad in ("", "H100", ":100", "H:100AB", "H:A100W", "H 1:100"):
        with pytest.raises(ValidationError):
            parse_residue_id(bad)

    assert normalize_allowed_amino_acids(["w", "TRP", "a", "ALA", "y"]) == (
        "ALA",
        "TRP",
        "TYR",
    )
    with pytest.raises(ValidationError):
        normalize_allowed_amino_acids("ALA")  # bare string must be rejected
    with pytest.raises(ValidationError):
        normalize_allowed_amino_acids(["X"])
    with pytest.raises(ValidationError):
        normalize_allowed_amino_acids([])

    cfg = LiabilityFilterConfig()
    assert cfg.exclude_unpaired_cys is True
    assert cfg.exclude_n_glycan_motif is True
    assert cfg.exclude_pro_in_helix is False
    with pytest.raises(TypeError):
        LiabilityFilterConfig(exclude_unpaired_cys=cast(Any, 1))


def test_resolve_designable_positions_filters_radius_disulfides_and_chain_breaks(
    mini_interface_pdb: Path,
    tmp_path: Path,
) -> None:
    mini_prepared = prepare_complex(
        ComplexSpec(
            structure_path=mini_interface_pdb,
            paratope_chains=("H",),
            antigen_chains=("A",),
        )
    )
    para_positions = resolve_designable_positions(
        mini_prepared,
        partner="paratope",
        design_radius_angstrom=6.0,
    )
    assert len(para_positions) > 0
    assert all(rid.chain == "H" for rid in para_positions)
    assert not any(rid.chain == "A" for rid in para_positions)

    iface_positions = resolve_designable_positions(
        mini_prepared,
        partner="interface",
        design_radius_angstrom=6.0,
    )
    assert any(rid.chain == "H" for rid in iface_positions)
    assert any(rid.chain == "A" for rid in iface_positions)
    assert set(para_positions).issubset(set(iface_positions))

    # Build a synthetic complex with:
    # - Disulfide pair H:1 (CYS) and H:2 (CYS) with SG-SG distance = 2.03 A
    # - Intact designable site H:3 (ALA) well outside (> 8.0 A) the chain break
    # - Polymer chain break between H:7 and H:8 (CA-CA > 6.0 A) within 6.0 A of antigen A
    # Intact antigen chain A shifted +4.5 A in Z and spanning 12 residues so every H residue
    # (including disulfide H:1-H:2, intact H:3, and both break flanks H:7 and H:8) sits 4.5 A from A.
    chain_a = _build_peptide_chain(
        "A",
        ["ALA"] * 12,
        phi_deg=-135.0,
        psi_deg=135.0,
        origin=np.array([0.0, 0.0, 4.5]),
    )
    chain_h_seg1 = _build_peptide_chain(
        "H",
        ["CYS", "CYS", "ALA", "GLY", "VAL", "SER", "THR"],
        phi_deg=-135.0,
        psi_deg=135.0,
        origin=np.array([0.0, 0.0, 0.0]),
    )
    ca_h1 = chain_h_seg1.coord[(chain_h_seg1.res_id == 1) & (chain_h_seg1.atom_name == "CA")][0]
    sg1 = np.asarray(ca_h1, dtype=np.float64) + np.array([0.0, 1.8, 0.0])
    sg2 = sg1 + np.array([2.03, 0.0, 0.0])
    chain_h_seg1 = _build_peptide_chain(
        "H",
        ["CYS", "CYS", "ALA", "GLY", "VAL", "SER", "THR"],
        phi_deg=-135.0,
        psi_deg=135.0,
        origin=np.array([0.0, 0.0, 0.0]),
        extra_atoms={0: [("SG", "S", sg1)], 1: [("SG", "S", sg2)]},
    )
    # Place H:8 directly opposite A:11 (z=0.0) so CA(H:7)-CA(H:8) > 10 A (chain break)
    # while H:8 remains 4.5 A from antigen chain A.
    a11_n = np.asarray(
        chain_a.coord[(chain_a.res_id == 11) & (chain_a.atom_name == "N")][0],
        dtype=np.float64,
    )
    chain_h_seg2 = _build_peptide_chain(
        "H",
        ["LEU"],
        phi_deg=-135.0,
        psi_deg=135.0,
        origin=a11_n - np.array([0.0, 0.0, 4.5]),
    )
    chain_h_seg2.res_id[:] = 8
    chain_h = chain_h_seg1 + chain_h_seg2
    synth_pdb = _write_atom_array_pdb(chain_h + chain_a, tmp_path / "synth_disulfide_break.pdb")
    synth_prepared = prepare_complex(
        ComplexSpec(
            structure_path=synth_pdb,
            paratope_chains=("H",),
            antigen_chains=("A",),
        )
    )
    assert any(link.link_type == "disulfide" for link in synth_prepared.covalent_links)
    assert synth_prepared.numbering_map.to_index(ResidueId("H", 7)) in synth_prepared.chain_break_after_indices

    auto_strict = resolve_designable_positions(
        synth_prepared,
        partner="paratope",
        design_radius_angstrom=6.0,
        shell_radius_angstrom=8.0,
        allow_interface_breaks=False,
    )
    assert ResidueId("H", 1) not in auto_strict
    assert ResidueId("H", 2) not in auto_strict
    assert ResidueId("H", 7) not in auto_strict
    assert ResidueId("H", 8) not in auto_strict
    assert ResidueId("H", 3) in auto_strict

    auto_allow_breaks = resolve_designable_positions(
        synth_prepared,
        partner="paratope",
        design_radius_angstrom=6.0,
        shell_radius_angstrom=8.0,
        allow_interface_breaks=True,
    )
    assert ResidueId("H", 1) not in auto_allow_breaks
    assert ResidueId("H", 2) not in auto_allow_breaks
    assert ResidueId("H", 7) in auto_allow_breaks
    assert ResidueId("H", 8) in auto_allow_breaks

    explicit_ok = resolve_designable_positions(
        synth_prepared,
        explicit_positions=["H:3"],
    )
    assert explicit_ok == (ResidueId("H", 3),)

    with pytest.raises(ValidationError):
        resolve_designable_positions(synth_prepared, explicit_positions=["H:1"])
    with pytest.raises(InterfaceChainBreakError):
        resolve_designable_positions(
            synth_prepared,
            explicit_positions=["H:7"],
            allow_interface_breaks=False,
        )
    with pytest.raises(ResidueNotFoundError):
        resolve_designable_positions(synth_prepared, explicit_positions=["H:999"])


def test_check_sequence_liabilities_handles_emergent_vs_preexisting_sequons_breaks_cys_and_helical_pro(
    tmp_path: Path,
) -> None:
    # Chain H layout:
    # 1-2-3: ASN-ALA-SER (pre-existing sequon)
    # 4-5-6: ASN-PRO-THR (PRO-blocked sequon)
    # 7:     ALA (mutating to ASN must NOT span chain break between 7 and 8)
    # -- CHAIN BREAK between 7 and 8 --
    # 8-9:   ALA-SER
    # 10-12: ALA-ALA-ALA (mutating 10->TYR unrelated; epistatic 10->ASN + 12->THR creates sequon)
    h_seq = [
        "ASN",
        "ALA",
        "SER",
        "ASN",
        "PRO",
        "THR",
        "ALA",
        "ALA",
        "SER",
        "ALA",
        "ALA",
        "ALA",
    ]
    chain_h = _build_peptide_chain(
        "H",
        h_seq,
        phi_deg=-135.0,
        psi_deg=135.0,
        origin=np.array([0.0, 0.0, 0.0]),
        break_after_offsets={6},
    )
    # Add a synthetic alpha-helical antigen chain A (phi = -60 deg, psi = -45 deg)
    chain_a = _build_peptide_chain(
        "A",
        ["ALA", "ALA", "ALA", "ALA", "ALA"],
        phi_deg=-60.0,
        psi_deg=-45.0,
        origin=np.array([0.0, 10.0, 0.0]),
    )
    pdb_path = _write_atom_array_pdb(chain_h + chain_a, tmp_path / "liabilities.pdb")
    prepared = prepare_complex(
        ComplexSpec(
            structure_path=pdb_path,
            paratope_chains=("H",),
            antigen_chains=("A",),
        )
    )

    # Confirm the synthetic alpha-helical chain A has exact (-60, -45) deg dihedrals and is detected.
    phi_a, psi_a, _ = struc.dihedral_backbone(chain_a)
    assert math.isclose(math.degrees(float(phi_a[2])), -60.0, abs_tol=1.0)
    assert math.isclose(math.degrees(float(psi_a[2])), -45.0, abs_tol=1.0)

    helical = detect_helical_block_indices(prepared)
    a3_idx = prepared.numbering_map.to_index(ResidueId("A", 3))
    h10_idx = prepared.numbering_map.to_index(ResidueId("H", 10))
    assert a3_idx in helical
    assert h10_idx not in helical

    default_cfg = LiabilityFilterConfig()

    # 1) Unrelated mutation must NOT trigger false positive from pre-existing 1-2-3 sequon.
    assert check_sequence_liabilities(prepared, parse_mutation_set("H:A10Y"), default_cfg) == ()

    # 2) Single-site mutation unlocking PRO-blocked 4-5-6 sequon (H:5 PRO -> ALA).
    unlock_violations = check_sequence_liabilities(
        prepared, parse_mutation_set("H:P5A"), default_cfg
    )
    assert len(unlock_violations) == 1
    assert unlock_violations[0].startswith("n_glycan_motif:")

    # 3) Two-site epistatic mutation creating ASN-ALA-THR at 10-11-12.
    epistatic_violations = check_sequence_liabilities(
        prepared, parse_mutation_set("H:A10N,H:A12T"), default_cfg
    )
    assert len(epistatic_violations) == 1
    assert epistatic_violations[0].startswith("n_glycan_motif:")

    # 4) Mutation across the chain break (H:7 -> ASN with H:8 ALA, H:9 SER) must NOT flag.
    assert check_sequence_liabilities(prepared, parse_mutation_set("H:A7N"), default_cfg) == ()

    # 5) Introducing CYS: flagged when exclude_unpaired_cys=True, allowed when False.
    cys_mut = parse_mutation_set("H:A10C")
    cys_violations = check_sequence_liabilities(prepared, cys_mut, default_cfg)
    assert len(cys_violations) == 1
    assert cys_violations[0].startswith("unpaired_cys:")
    assert (
        check_sequence_liabilities(
            prepared,
            cys_mut,
            LiabilityFilterConfig(exclude_unpaired_cys=False),
        )
        == ()
    )

    # 6) Introducing PRO at synthetic alpha-helical residue A:3.
    pro_helix_mut = parse_mutation_set("A:A3P")
    assert (
        check_sequence_liabilities(
            prepared,
            pro_helix_mut,
            LiabilityFilterConfig(exclude_pro_in_helix=False),
        )
        == ()
    )
    pro_violations = check_sequence_liabilities(
        prepared,
        pro_helix_mut,
        LiabilityFilterConfig(exclude_pro_in_helix=True),
    )
    assert len(pro_violations) == 1
    assert pro_violations[0].startswith("pro_in_helix:")


def test_enumerate_single_site_mutations_filtering_and_unfiltered_default(
    tmp_path: Path,
) -> None:
    chain_h = _build_peptide_chain(
        "H",
        ["ASN", "PRO", "THR", "ALA", "ALA"],
        phi_deg=-60.0,
        psi_deg=-45.0,
        origin=np.array([0.0, 0.0, 0.0]),
    )
    chain_a = _build_peptide_chain(
        "A",
        ["ALA", "ALA", "ALA"],
        phi_deg=-135.0,
        psi_deg=135.0,
        origin=np.array([0.0, 0.0, 5.0]),
    )
    pdb_path = _write_atom_array_pdb(chain_h + chain_a, tmp_path / "enum.pdb")
    prepared = prepare_complex(
        ComplexSpec(
            structure_path=pdb_path,
            paratope_chains=("H",),
            antigen_chains=("A",),
        )
    )

    # liability_config=None skips filtering completely (all 19 non-WT mutations).
    unfiltered, n_filtered_none = enumerate_single_site_mutations(
        prepared,
        [ResidueId("H", 2), ResidueId("H", 4)],
        liability_config=None,
    )
    assert n_filtered_none == 0
    assert len(unfiltered) == 38

    # With default LiabilityFilterConfig():
    # - At H:2 (PRO in ASN-PRO-THR): ALL 19 non-PRO substitutions unlock the N-glycan sequon!
    # - At H:4 (ALA): only CYS is filtered (1 filtered, 18 kept).
    filtered_default, n_filtered_default = enumerate_single_site_mutations(
        prepared,
        [ResidueId("H", 2), ResidueId("H", 4)],
        liability_config=LiabilityFilterConfig(),
    )
    assert n_filtered_default == 20
    assert len(filtered_default) == 18
    assert all(ms.mutations[0].residue_id == ResidueId("H", 4) for ms in filtered_default)
    assert not any(ms.mutations[0].mut_block == "CYS" for ms in filtered_default)

    # Helical proline filter at H:4 (helical ALA) filters PRO too.
    filtered_helix, n_filtered_helix = enumerate_single_site_mutations(
        prepared,
        [ResidueId("H", 4)],
        allowed_amino_acids=["C", "P", "W", "A"],
        liability_config=LiabilityFilterConfig(
            exclude_unpaired_cys=True,
            exclude_n_glycan_motif=True,
            exclude_pro_in_helix=True,
        ),
    )
    assert n_filtered_helix == 2  # CYS and PRO filtered; ALA skipped as WT
    assert filtered_helix == [
        MutationSet(mutations=(Mutation(ResidueId("H", 4), "ALA", "TRP"),))
    ]


def test_select_medoid_frame_index_is_se3_invariant_and_picks_central_frame(
    mini_interface_pdb: Path,
) -> None:
    prepared = prepare_complex(
        ComplexSpec(
            structure_path=mini_interface_pdb,
            paratope_chains=("H",),
            antigen_chains=("A",),
        )
    )
    base_coords = np.asarray(prepared.atom_array.coord, dtype=np.float64)
    h_mask = prepared.atom_array.chain_id == "H"

    frame0 = base_coords.copy()
    frame1 = base_coords.copy()
    frame1[h_mask, 2] += 0.3
    # Apply an arbitrary SE(3) rigid rotation + large translation to frame 1.
    rot = _rotation_matrix_zyx(37.0, -52.0, 118.0)
    trans = np.array([123.4, -56.7, 89.1], dtype=np.float64)
    frame1 = (frame1 @ rot.T) + trans

    frame2 = base_coords.copy()
    frame2[h_mask, 2] += 0.6

    pose_frames = [
        build_pose_stack_from_prepared(
            prepared,
            torch.as_tensor(frame, dtype=torch.float32),
            torch.device("cpu"),
        )
        for frame in (frame0, frame1, frame2)
    ]
    pose_stack = PoseStackBuilder.from_poses(pose_frames, device=torch.device("cpu"))

    active_blocks = frozenset(range(len(prepared.numbering_map)))
    assert select_medoid_frame_index(pose_stack, active_blocks) == 1
    # Fallback when active_block_indices has < 2 C-alpha blocks must also select frame 1.
    assert select_medoid_frame_index(pose_stack, frozenset()) == 1


def test_materialize_lead_pdb_preserves_insertion_codes_and_updates_mutant_identity(
    mini_interface_pdb: Path,
    tmp_path: Path,
) -> None:
    raw_lines = mini_interface_pdb.read_text().splitlines()
    mutated_lines: list[str] = []
    for line in raw_lines:
        if line.startswith("ATOM") and line[21:27] == "H   1 ":
            line = f"{line[:21]}H  -2 {line[27:]}"
        elif line.startswith("ATOM") and line[21:27] == "H   3 ":
            line = f"{line[:21]}H 100A{line[27:]}"
        elif line.startswith("ATOM") and line[21:27] == "H   4 ":
            line = f"{line[:21]}H 100a{line[27:]}"
        mutated_lines.append(line)

    numbered_pdb = tmp_path / "mini_icodes.pdb"
    numbered_pdb.write_text("\n".join(mutated_lines) + "\n")

    prepared = prepare_complex(
        ComplexSpec(
            structure_path=numbered_pdb,
            paratope_chains=("H",),
            antigen_chains=("A",),
        )
    )
    assert prepared.numbering_map.residue_ids[0] == ResidueId("H", -2, "")
    assert prepared.numbering_map.residue_ids[2] == ResidueId("H", 100, "A")
    assert prepared.numbering_map.residue_ids[3] == ResidueId("H", 100, "a")

    mut_set = parse_mutation_set("H:A100AW")
    shell_blocks = _resolve_shell_from_prepared(prepared, mut_set, radius_angstrom=8.0)
    exterior_blocks = frozenset(range(len(prepared.numbering_map))) - shell_blocks
    assert len(exterior_blocks) > 0

    cfg = Phase2Config(max_min_iter=5, seed=0)

    # Mode 1: parent_backbone_relax (exterior drift checked against raw prepared.atom_array)
    out_parent = materialize_lead_pdb(
        prepared,
        mut_set,
        tmp_path / "lead_parent.pdb",
        mode="parent_backbone_relax",
        phase2_config=cfg,
        device="cpu",
    )
    reloaded_parent = prepare_complex(
        ComplexSpec(
            structure_path=out_parent,
            paratope_chains=("H",),
            antigen_chains=("A",),
        )
    )
    assert reloaded_parent.numbering_map.residue_ids == prepared.numbering_map.residue_ids
    target_idx = reloaded_parent.numbering_map.to_index(ResidueId("H", 100, "A"))
    assert reloaded_parent.block_types[target_idx] == "TRP"
    spans_parent = _residue_spans(reloaded_parent.atom_array)
    trp_coords_parent = reloaded_parent.atom_array.coord[
        int(spans_parent[target_idx]) : int(spans_parent[target_idx + 1])
    ]
    assert trp_coords_parent.shape[0] >= 14
    assert np.all(np.isfinite(trp_coords_parent))

    ref_lookup = _atom_coord_lookup_by_block(prepared)
    out_parent_lookup = _atom_coord_lookup_by_block(reloaded_parent)
    for b_idx in exterior_blocks:
        rid = prepared.numbering_map.to_residue_id(b_idx)
        for (k_rid, aname), ref_xyz in ref_lookup.items():
            if k_rid != rid:
                continue
            drift = float(np.linalg.norm(out_parent_lookup[(rid, aname)] - ref_xyz))
            assert drift < 1e-3, f"Exterior atom {rid}:{aname} drifted {drift:.6f} A"

    # Mode 2: medoid_frame (exterior drift checked against selected medoid frame)
    base_coords = np.asarray(prepared.atom_array.coord, dtype=np.float64)
    h_mask = prepared.atom_array.chain_id == "H"
    f0 = base_coords.copy()
    f1 = base_coords.copy()
    f1[h_mask, 2] += 0.25
    f2 = base_coords.copy()
    f2[h_mask, 2] += 0.50
    ens_coords = torch.as_tensor(np.stack([f0, f1, f2], axis=0), dtype=torch.float32)
    ens_ps = build_pose_stack_from_prepared(prepared, ens_coords, torch.device("cpu"))

    out_medoid = materialize_lead_pdb(
        prepared,
        mut_set,
        tmp_path / "lead_medoid.pdb",
        mode="medoid_frame",
        ensemble_pose_stack=ens_ps,
        active_block_indices=frozenset(range(len(prepared.numbering_map))),
        phase2_config=Phase2Config(max_min_iter=5, seed=0, fa_rep_ramp=(0.25, 1.0)),
        device="cpu",
    )
    reloaded_medoid = prepare_complex(
        ComplexSpec(
            structure_path=out_medoid,
            paratope_chains=("H",),
            antigen_chains=("A",),
        )
    )
    assert reloaded_medoid.numbering_map.residue_ids == prepared.numbering_map.residue_ids
    assert reloaded_medoid.block_types[target_idx] == "TRP"
    spans_medoid = _residue_spans(reloaded_medoid.atom_array)
    trp_coords_medoid = reloaded_medoid.atom_array.coord[
        int(spans_medoid[target_idx]) : int(spans_medoid[target_idx + 1])
    ]
    assert trp_coords_medoid.shape[0] >= 14
    assert np.all(np.isfinite(trp_coords_medoid))

    medoid_ref_arr = pose_to_atom_array_preserving_numbering(ens_ps.split(1), prepared)
    medoid_ref_spans = _residue_spans(medoid_ref_arr)
    medoid_ref_lookup: dict[tuple[ResidueId, str], np.ndarray] = {}
    for b_idx in range(len(prepared.numbering_map)):
        rid = prepared.numbering_map.to_residue_id(b_idx)
        s, e = int(medoid_ref_spans[b_idx]), int(medoid_ref_spans[b_idx + 1])
        for a_idx in range(s, e):
            aname = str(medoid_ref_arr.atom_name[a_idx]).strip()
            medoid_ref_lookup[(rid, aname)] = np.asarray(medoid_ref_arr.coord[a_idx], dtype=np.float64)

    out_medoid_lookup = _atom_coord_lookup_by_block(reloaded_medoid)
    for b_idx in exterior_blocks:
        rid = prepared.numbering_map.to_residue_id(b_idx)
        for (k_rid, aname), ref_xyz in medoid_ref_lookup.items():
            if k_rid != rid:
                continue
            drift = float(np.linalg.norm(out_medoid_lookup[(rid, aname)] - ref_xyz))
            assert drift < 1e-3, f"Medoid exterior atom {rid}:{aname} drifted {drift:.6f} A"


def test_materialize_lead_pdb_preserves_hetatm_and_validates_medoid_inputs(
    mini_interface_with_hetatm_pdb: Path,
    tmp_path: Path,
) -> None:
    prepared = prepare_complex(
        ComplexSpec(
            structure_path=mini_interface_with_hetatm_pdb,
            paratope_chains=("H",),
            antigen_chains=("A",),
        ),
        hetatm_policy=HetatmPolicy.PRESERVE,
    )

    with pytest.raises(ValidationError):
        materialize_lead_pdb(
            prepared,
            parse_mutation_set("H:A3W"),
            tmp_path / "missing_ensemble.pdb",
            mode="medoid_frame",
            ensemble_pose_stack=None,
            device="cpu",
        )

    out_path = materialize_lead_pdb(
        prepared,
        parse_mutation_set("H:A3W"),
        tmp_path / "lead_hetatm.pdb",
        mode="parent_backbone_relax",
        phase2_config=Phase2Config(max_min_iter=3, seed=0),
        device="cpu",
    )
    reloaded = prepare_complex(
        ComplexSpec(
            structure_path=out_path,
            paratope_chains=("H",),
            antigen_chains=("A",),
        ),
        hetatm_policy=HetatmPolicy.PRESERVE,
    )
    assert reloaded.numbering_map.residue_ids == prepared.numbering_map.residue_ids
    nag_idx = reloaded.numbering_map.to_index(ResidueId("A", 301))
    assert reloaded.block_types[nag_idx] == "NAG"
    assert not bool(reloaded.is_polymer[nag_idx])
    h3_idx = reloaded.numbering_map.to_index(ResidueId("H", 3))
    assert reloaded.block_types[h3_idx] == "TRP"

    # mutation_set=None writes the unmodified parent pose preserving numbering and HETATMs.
    wt_out = materialize_lead_pdb(
        prepared,
        None,
        tmp_path / "lead_wt.pdb",
        mode="parent_backbone_relax",
        device="cpu",
    )
    reloaded_wt = prepare_complex(
        ComplexSpec(
            structure_path=wt_out,
            paratope_chains=("H",),
            antigen_chains=("A",),
        ),
        hetatm_policy=HetatmPolicy.PRESERVE,
    )
    assert reloaded_wt.numbering_map.residue_ids == prepared.numbering_map.residue_ids
    assert reloaded_wt.block_types == prepared.block_types


def test_materialize_lead_pdb_strips_metal_virtual_atoms(
    mini_interface_pdb: Path,
    tmp_path: Path,
) -> None:
    raw_lines = [
        line for line in mini_interface_pdb.read_text().splitlines() if line.strip() != "END"
    ]
    zn_line = "HETATM  249 ZN    ZN A 301       5.000   2.000  -2.000  1.00  0.00          ZN  "
    zn_pdb = tmp_path / "mini_with_zn.pdb"
    zn_pdb.write_text("\n".join([*raw_lines, zn_line, "END", ""]))

    prepared = prepare_complex(
        ComplexSpec(
            structure_path=zn_pdb,
            paratope_chains=("H",),
            antigen_chains=("A",),
        ),
        hetatm_policy=HetatmPolicy.PRESERVE,
    )
    zn_idx = prepared.numbering_map.to_index(ResidueId("A", 301))
    assert prepared.block_types[zn_idx] == "ZN"

    out_path = materialize_lead_pdb(
        prepared,
        parse_mutation_set("H:A3W"),
        tmp_path / "lead_zn.pdb",
        mode="parent_backbone_relax",
        phase2_config=Phase2Config(max_min_iter=3, seed=0),
        device="cpu",
    )
    reloaded = prepare_complex(
        ComplexSpec(
            structure_path=out_path,
            paratope_chains=("H",),
            antigen_chains=("A",),
        ),
        hetatm_policy=HetatmPolicy.PRESERVE,
    )
    assert reloaded.numbering_map.residue_ids == prepared.numbering_map.residue_ids
    reloaded_zn_idx = reloaded.numbering_map.to_index(ResidueId("A", 301))
    assert reloaded.block_types[reloaded_zn_idx] == "ZN"
    assert not bool(reloaded.is_polymer[reloaded_zn_idx])
    assert reloaded.block_types[reloaded.numbering_map.to_index(ResidueId("H", 3))] == "TRP"

    spans = _residue_spans(reloaded.atom_array)
    zn_atoms = reloaded.atom_array[int(spans[reloaded_zn_idx]) : int(spans[reloaded_zn_idx + 1])]
    assert zn_atoms.array_length() == 1
    assert str(zn_atoms.atom_name[0]) == "ZN"
    assert str(zn_atoms.element[0]) == "ZN"
    assert not np.any(reloaded.atom_array.element == "VR")
    assert not any(
        str(name).startswith("V") and str(name)[1:].isdigit()
        for name in reloaded.atom_array.atom_name
    )


def test_select_medoid_frame_index_ignores_non_polymer_calcium_ca(
    mini_interface_pdb: Path,
    tmp_path: Path,
) -> None:
    raw_lines = [
        line for line in mini_interface_pdb.read_text().splitlines() if line.strip() != "END"
    ]
    ca_ion_line = "HETATM  249 CA    CA A 301       5.000   2.000  -2.000  1.00  0.00          CA  "
    ca_pdb = tmp_path / "mini_with_ca_ion.pdb"
    ca_pdb.write_text("\n".join([*raw_lines, ca_ion_line, "END", ""]), encoding="utf-8")

    prepared = prepare_complex(
        ComplexSpec(
            structure_path=ca_pdb,
            paratope_chains=("H",),
            antigen_chains=("A",),
        ),
        hetatm_policy=HetatmPolicy.PRESERVE,
    )
    ca_ion_idx = prepared.numbering_map.to_index(ResidueId("A", 301))
    assert prepared.block_types[ca_ion_idx] == "CA"
    assert not bool(prepared.is_polymer[ca_ion_idx])

    base_coords = np.asarray(prepared.atom_array.coord, dtype=np.float64)
    h_mask = prepared.atom_array.chain_id == "H"
    ca_ion_atom_mask = (prepared.atom_array.chain_id == "A") & (prepared.atom_array.res_id == 301)

    frame0 = base_coords.copy()
    frame1 = base_coords.copy()
    frame1[h_mask, 2] += 0.30
    # Displace the non-polymer calcium "CA" ion sharply in frame 1 so if it were treated as
    # a backbone C-alpha anchor, frame 1 would never be selected as the medoid.
    frame1[ca_ion_atom_mask, 0] += 50.0
    frame2 = base_coords.copy()
    frame2[h_mask, 2] += 0.60

    pose_frames = [
        build_pose_stack_from_prepared(
            prepared,
            torch.as_tensor(frame, dtype=torch.float32),
            torch.device("cpu"),
        )
        for frame in (frame0, frame1, frame2)
    ]
    pose_stack = PoseStackBuilder.from_poses(pose_frames, device=torch.device("cpu"))

    # Pass 1 polymer residue + the calcium ion (2 blocks total): _valid_ca_blocks must reject
    # the non-polymer calcium "CA" block so ca_blocks has < 2 entries and falls back to all
    # polymer C-alpha blocks, selecting frame 1.
    h1_idx = prepared.numbering_map.to_index(ResidueId("H", 1))
    assert select_medoid_frame_index(pose_stack, frozenset({h1_idx, ca_ion_idx})) == 1
    # Also when all blocks (including calcium) are active, polymer C-alphas alone determine frame 1.
    assert select_medoid_frame_index(pose_stack, frozenset(range(len(prepared.numbering_map)))) == 1


def test_materialize_lead_pdb_converts_bad_structure_error_to_validation_error(
    mini_interface_pdb: Path,
    tmp_path: Path,
) -> None:
    arr = PDBFile.read(mini_interface_pdb).get_structure(model=1)
    arr.chain_id = np.where(arr.chain_id == "H", "HL", arr.chain_id)
    cif_path = tmp_path / "multichar_chain.cif"
    cif_file = pdbx.CIFFile()
    pdbx.set_structure(cif_file, arr)
    cif_file.write(cif_path)

    prepared = prepare_complex(
        ComplexSpec(
            structure_path=cif_path,
            paratope_chains=("HL",),
            antigen_chains=("A",),
        )
    )

    with pytest.raises(ValidationError) as exc_info:
        materialize_lead_pdb(
            prepared,
            None,
            tmp_path / "bad_chain.pdb",
            mode="parent_backbone_relax",
            device="cpu",
        )
    assert "1-character chain IDs" in exc_info.value.hint

    # Coordinates outside (-1000, 10000) A must also raise ValidationError with PDB hint.
    out_of_range = PDBFile.read(mini_interface_pdb).get_structure(model=1).copy()
    out_of_range.coord[0, 0] = 15000.0
    with pytest.raises(ValidationError) as coord_exc:
        _write_pdb_atomically(out_of_range, tmp_path / "bad_coords.pdb")
    assert "(-1000, 10000)" in coord_exc.value.hint


def test_materialize_lead_cif_preserves_chloride_and_4char_ligand_names(
    mini_interface_pdb: Path,
    tmp_path: Path,
) -> None:
    arr = PDBFile.read(mini_interface_pdb).get_structure(model=1)
    arr.chain_id = np.where(arr.chain_id == "H", "HL", arr.chain_id)

    # Add chloride ion CL and a 4-char organic ligand CYC6 on 2-char chain "AA".
    cl_atom = struc.Atom(
        [5.0, 2.0, -2.0],
        chain_id="AA",
        res_id=301,
        ins_code="",
        res_name="CL",
        atom_name="CL",
        element="CL",
        hetero=True,
    )
    angles = np.linspace(0.0, 2.0 * math.pi, 6, endpoint=False)
    center = np.array([-3.0, 5.0, 0.0], dtype=np.float64)
    cyc_atoms = [
        struc.Atom(
            center
            + np.array(
                [1.54 * math.cos(float(ang)), 1.54 * math.sin(float(ang)), 0.2 * (1 if i % 2 else -1)],
                dtype=np.float64,
            ),
            chain_id="AA",
            res_id=302,
            ins_code="",
            res_name="CYC6",
            atom_name=f"C{i + 1}",
            element="C",
            hetero=True,
        )
        for i, ang in enumerate(angles)
    ]
    full_arr = struc.concatenate([arr, struc.array([cl_atom, *cyc_atoms])])
    src_cif = tmp_path / "src_cl_cyc6.cif"
    src_cif_file = pdbx.CIFFile()
    pdbx.set_structure(src_cif_file, full_arr)
    src_cif_file.write(src_cif)

    prepared = prepare_complex(
        ComplexSpec(
            structure_path=src_cif,
            paratope_chains=("HL",),
            antigen_chains=("A", "AA"),
        ),
        hetatm_policy=HetatmPolicy.PRESERVE,
    )
    # Supply chloride formal charge so tmol prepares CL deterministically.
    charges = np.where(
        (prepared.atom_array.res_name == "CL") & (prepared.atom_array.element == "CL"),
        -1,
        0,
    )
    prepared.atom_array.set_annotation("charge", charges)

    # 1) Direct regression: even when tmol's internal block type reports name3=="1CL" (or truncated
    # 3-char "CYC"), pose_to_atom_array_preserving_numbering preserves prepared.block_types[b_idx]
    # ("CL" and "CYC6") for non-polymer blocks while still emitting bt.name3 for polymers.
    coords = torch.as_tensor(prepared.atom_array.coord, dtype=torch.float32)
    base_ps = build_pose_stack_from_prepared(prepared, coords, torch.device("cpu"))
    cl_idx = prepared.numbering_map.to_index(ResidueId("AA", 301))
    cyc_idx = prepared.numbering_map.to_index(ResidueId("AA", 302))
    cl_bt_idx = int(base_ps.block_type_ind64[0, cl_idx].item())
    cyc_bt_idx = int(base_ps.block_type_ind64[0, cyc_idx].item())

    wrapped_bts = list(base_ps.packed_block_types.active_block_types)
    orig_cl_bt = wrapped_bts[cl_bt_idx]
    orig_cyc_bt = wrapped_bts[cyc_bt_idx]
    wrapped_bts[cl_bt_idx] = SimpleNamespace(
        name3="1CL",
        atoms=orig_cl_bt.atoms,
        properties=orig_cl_bt.properties,
    )
    wrapped_bts[cyc_bt_idx] = SimpleNamespace(
        name3="CYC",
        atoms=orig_cyc_bt.atoms,
        properties=orig_cyc_bt.properties,
    )
    fake_ps = SimpleNamespace(
        n_poses=1,
        max_n_blocks=base_ps.max_n_blocks,
        packed_block_types=SimpleNamespace(
            chem_db=base_ps.packed_block_types.chem_db,
            active_block_types=wrapped_bts,
        ),
        coords=base_ps.coords,
        block_type_ind64=base_ps.block_type_ind64,
        block_coord_offset64=base_ps.block_coord_offset64,
    )
    preserved_arr = pose_to_atom_array_preserving_numbering(fake_ps, prepared)
    cl_mask = (preserved_arr.chain_id == "AA") & (preserved_arr.res_id == 301)
    cyc_mask = (preserved_arr.chain_id == "AA") & (preserved_arr.res_id == 302)
    assert set(preserved_arr.res_name[cl_mask].tolist()) == {"CL"}
    assert set(preserved_arr.res_name[cyc_mask].tolist()) == {"CYC6"}

    # 2) Full materialize_lead_pdb(..., output_path=.../lead.cif) writes valid mmCIF atomically
    # and reloads cleanly via prepare_complex preserving "CL", "CYC6", multi-char chains, and mutation.
    out_cif = materialize_lead_pdb(
        prepared,
        parse_mutation_set("HL:A3W"),
        tmp_path / "lead.cif",
        mode="parent_backbone_relax",
        phase2_config=Phase2Config(max_min_iter=3, seed=0),
        device="cpu",
    )
    assert out_cif == tmp_path / "lead.cif"
    assert out_cif.is_file()
    assert not list(tmp_path.glob("*.tmp"))
    cif_text = out_cif.read_text(encoding="utf-8")
    assert cif_text.startswith("data_")
    assert "_atom_site." in cif_text

    reloaded = prepare_complex(
        ComplexSpec(
            structure_path=out_cif,
            paratope_chains=("HL",),
            antigen_chains=("A", "AA"),
        ),
        hetatm_policy=HetatmPolicy.PRESERVE,
    )
    assert reloaded.numbering_map.residue_ids == prepared.numbering_map.residue_ids
    assert reloaded.block_types[reloaded.numbering_map.to_index(ResidueId("AA", 301))] == "CL"
    assert reloaded.block_types[reloaded.numbering_map.to_index(ResidueId("AA", 302))] == "CYC6"
    assert reloaded.block_types[reloaded.numbering_map.to_index(ResidueId("HL", 3))] == "TRP"

    # Also verify .mmcif suffix routes to mmCIF export cleanly.
    out_mmcif = materialize_lead_pdb(
        prepared,
        None,
        tmp_path / "lead_wt.mmcif",
        mode="parent_backbone_relax",
        device="cpu",
    )
    assert out_mmcif.is_file()
    assert "_atom_site." in out_mmcif.read_text(encoding="utf-8")


def test_materialize_lead_pdb_passes_covalent_links_to_resolve_shell(
    mini_interface_pdb: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import replace as dc_replace

    import boundry.workflows.design as design_module
    from boundry.core.types import CovalentLink

    prepared = prepare_complex(
        ComplexSpec(
            structure_path=mini_interface_pdb,
            paratope_chains=("H",),
            antigen_chains=("A",),
        )
    )
    h1_idx = prepared.numbering_map.to_index(ResidueId("H", 1))
    a8_idx = prepared.numbering_map.to_index(ResidueId("A", 8))
    linked_prepared = dc_replace(
        prepared,
        covalent_links=(CovalentLink(h1_idx, "OG", a8_idx, "C1", "glycosidic"),),
    )

    seen_links: list[tuple[CovalentLink, ...]] = []
    orig_resolve = design_module.resolve_shell

    def _spy_resolve(*args: Any, **kwargs: Any) -> frozenset[int]:
        seen_links.append(tuple(kwargs.get("covalent_links", ())))
        return orig_resolve(*args, **kwargs)

    monkeypatch.setattr(design_module, "resolve_shell", _spy_resolve)
    materialize_lead_pdb(
        linked_prepared,
        parse_mutation_set("H:A3W"),
        tmp_path / "lead_linked.pdb",
        mode="parent_backbone_relax",
        phase2_config=Phase2Config(max_min_iter=2, seed=0),
        device="cpu",
    )
    assert seen_links == [linked_prepared.covalent_links]

