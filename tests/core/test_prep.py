from __future__ import annotations

import logging
from pathlib import Path

import biotite.structure as struc
import numpy as np
import pytest

import boundry.core.prep as prep_module
from boundry.core.errors import (
    InterfaceChainBreakError,
    InterfaceHetatmError,
    ResidueNotFoundError,
    ValidationError,
    WildTypeMismatchError,
)
from boundry.core.numbering import NumberingMap
from boundry.core.prep import (
    PreparedComplex,
    prepare_complex,
    validate_mutation_set,
)
from boundry.core.types import (
    ComplexSpec,
    CovalentLink,
    HetatmPolicy,
    ResidueId,
    parse_mutation_set,
)


def _format_atom_name(atom_name: str, element: str) -> str:
    stripped = atom_name.strip()
    if len(stripped) == 4:
        return stripped
    if len(element.strip()) == 2:
        return f"{stripped:<4s}"
    return f" {stripped:<3s}"


def _pdb_line(
    serial: int,
    atom_name: str,
    res_name: str,
    chain: str,
    resseq: int,
    xyz: tuple[float, float, float],
    *,
    icode: str = "",
    altloc: str = " ",
    occ: float = 1.0,
    element: str = "C",
    hetero: bool = False,
) -> str:
    rec = "HETATM" if hetero else "ATOM  "
    aname = _format_atom_name(atom_name, element)
    ic = icode or " "
    x, y, z = xyz
    return (
        f"{rec}{serial:5d} {aname}{altloc:1s}{res_name:>3s} {chain:1s}"
        f"{resseq:4d}{ic:1s}   {x:8.3f}{y:8.3f}{z:8.3f}{occ:6.2f} 20.00"
        f"          {element:>2s}\n"
    )


def _peptide_residue_lines(
    serial_start: int,
    res_name: str,
    chain: str,
    resseq: int,
    center_xyz: tuple[float, float, float],
    *,
    icode: str = "",
    hetero: bool = False,
    extra_atoms: list[tuple[str, tuple[float, float, float], str]] | None = None,
) -> tuple[list[str], int]:
    cx, cy, cz = center_xyz
    atoms = [
        ("N", (cx - 1.2, cy, cz), "N"),
        ("CA", (cx, cy, cz), "C"),
        ("C", (cx + 1.2, cy, cz), "C"),
    ]
    if extra_atoms:
        atoms.extend(extra_atoms)

    lines: list[str] = []
    serial = serial_start
    for atom_name, xyz, element in atoms:
        lines.append(
            _pdb_line(
                serial,
                atom_name,
                res_name,
                chain,
                resseq,
                xyz,
                icode=icode,
                element=element,
                hetero=hetero,
            )
        )
        serial += 1
    return lines, serial


def test_prepare_complex_maps_mse_strips_water_and_crops_unused_chains(tmp_path: Path):
    lines: list[str] = []
    serial = 1

    # Chain H (paratope): MSE (HETATM with SE), CYS1 and CYS2 forming disulfide (SG-SG = 2.04 A), HOH
    res_lines, serial = _peptide_residue_lines(
        serial,
        "MSE",
        "H",
        1,
        (0.0, 0.0, 0.0),
        hetero=True,
        extra_atoms=[("SE", (0.0, 2.5, 0.0), "SE")],
    )
    lines.extend(res_lines)
    res_lines, serial = _peptide_residue_lines(
        serial,
        "CYS",
        "H",
        2,
        (3.8, 0.0, 0.0),
        extra_atoms=[("SG", (3.8, 1.8, 0.0), "S")],
    )
    lines.extend(res_lines)
    res_lines, serial = _peptide_residue_lines(
        serial,
        "CYS",
        "H",
        3,
        (7.6, 0.0, 0.0),
        extra_atoms=[("SG", (3.8, 3.84, 0.0), "S")],
    )
    lines.extend(res_lines)
    lines.append(_pdb_line(serial, "O", "HOH", "H", 501, (20.0, 20.0, 20.0), element="O", hetero=True))
    serial += 1

    # Chain A (antigen): ALA contacting H + WAT
    res_lines, serial = _peptide_residue_lines(serial, "ALA", "A", 10, (3.8, 0.0, 4.0))
    lines.extend(res_lines)
    lines.append(_pdb_line(serial, "O", "WAT", "A", 601, (30.0, 30.0, 30.0), element="O", hetero=True))
    serial += 1

    # Unused chain X: should be cropped out under crop_mode="chains"
    res_lines, serial = _peptide_residue_lines(serial, "GLY", "X", 1, (50.0, 50.0, 50.0))
    lines.extend(res_lines)

    pdb_path = tmp_path / "complex_mse_ss.pdb"
    pdb_path.write_text("".join(lines))

    spec = ComplexSpec(
        structure_path=pdb_path,
        paratope_chains=("H",),
        antigen_chains=("A",),
        crop_mode="chains",
    )
    prepared = prepare_complex(spec)
    assert isinstance(prepared, PreparedComplex)
    assert prepared.block_types == ("MET", "CYS", "CYS", "ALA")
    assert prepared.numbering_map.block_types == prepared.block_types
    assert "X" not in set(prepared.atom_array.chain_id.tolist())
    assert "HOH" not in prepared.block_types
    assert "WAT" not in prepared.block_types
    assert "MSE" not in prepared.block_types
    assert prepared.is_polymer.dtype == bool
    assert prepared.is_polymer.tolist() == [True, True, True, True]

    # MSE -> MET should convert hetero -> False and atom SE -> SD (S)
    met_mask = prepared.atom_array.res_id == 1
    assert not np.any(prepared.atom_array.hetero[met_mask])
    assert "SD" in prepared.atom_array.atom_name[met_mask].tolist()
    assert "SE" not in prepared.atom_array.atom_name[met_mask].tolist()

    assert prepared.paratope_block_indices == frozenset({0, 1, 2})
    assert prepared.antigen_block_indices == frozenset({3})
    assert CovalentLink(block_a=1, atom_a="SG", block_b=2, atom_b="SG", link_type="disulfide") in prepared.covalent_links
    assert prepared.chain_break_after_indices == frozenset()


def test_prepare_complex_interface_hetatm_policies(tmp_path: Path, caplog: pytest.LogCaptureFixture):
    lines: list[str] = []
    serial = 1

    # Paratope H:1 near x=0
    res_lines, serial = _peptide_residue_lines(serial, "TYR", "H", 1, (0.0, 0.0, 0.0))
    lines.extend(res_lines)

    # Antigen A:10 ASN with ND2 at (3.5, 0.0, 0.0) and covalently linked NAG C1 at (2.1, 0.0, 0.0)
    # Distance from NAG C1 (2.1, 0, 0) to H:1 C (1.2, 0, 0) is 0.9 A <= 3.5 A (well within 5.0 A)
    res_lines, serial = _peptide_residue_lines(
        serial,
        "ASN",
        "A",
        10,
        (6.0, 0.0, 0.0),
        extra_atoms=[("ND2", (4.5, 0.0, 0.0), "N")],
    )
    lines.extend(res_lines)
    lines.append(_pdb_line(serial, "C1", "NAG", "A", 301, (3.1, 0.0, 0.0), element="C", hetero=True))
    serial += 1
    lines.append(_pdb_line(serial, "O5", "NAG", "A", 301, (3.5, 1.2, 0.0), element="O", hetero=True))
    serial += 1

    pdb_path = tmp_path / "interface_nag.pdb"
    pdb_path.write_text("".join(lines))
    spec = ComplexSpec(structure_path=pdb_path, paratope_chains=("H",), antigen_chains=("A",))

    # STRICT raises InterfaceHetatmError with --hetatm-policy warn_and_strip hint
    with pytest.raises(InterfaceHetatmError) as exc_info:
        prepare_complex(spec, hetatm_policy=HetatmPolicy.STRICT)
    assert exc_info.value.exit_code == 3
    assert exc_info.value.error_code == "INTERFACE_HETATM"
    assert "--hetatm-policy warn_and_strip" in exc_info.value.hint
    assert "NAG" in exc_info.value.message

    # WARN_AND_STRIP strips NAG, records warning, and logs warning
    with caplog.at_level(logging.WARNING, logger="boundry.core.prep"):
        stripped = prepare_complex(spec, hetatm_policy=HetatmPolicy.WARN_AND_STRIP)
    assert stripped.block_types == ("TYR", "ASN")
    assert len(stripped.warnings) >= 1
    assert any("NAG" in w for w in stripped.warnings)
    assert any("NAG" in rec.message for rec in caplog.records)

    # PRESERVE retains NAG block and ASN-ND2 -> NAG-C1 glycosidic link
    preserved = prepare_complex(spec, hetatm_policy=HetatmPolicy.PRESERVE)
    assert preserved.block_types == ("TYR", "ASN", "NAG")
    assert preserved.is_polymer.tolist() == [True, True, False]
    assert preserved.antigen_block_indices == frozenset({1, 2})
    assert (
        CovalentLink(block_a=1, atom_a="ND2", block_b=2, atom_b="C1", link_type="glycosidic")
        in preserved.covalent_links
    )


def test_validate_mutation_set_wt_mismatch_and_missing_residue(tmp_path: Path):
    lines: list[str] = []
    serial = 1
    for resseq, icode, resn, x in [
        (100, "", "ALA", 0.0),
        (100, "A", "PHE", 3.8),
        (101, "", "GLY", 7.6),
    ]:
        res_lines, serial = _peptide_residue_lines(serial, resn, "H", resseq, (x, 0.0, 0.0), icode=icode)
        lines.extend(res_lines)
    res_lines, serial = _peptide_residue_lines(serial, "VAL", "A", 1, (3.8, 0.0, 4.5))
    lines.extend(res_lines)

    pdb_path = tmp_path / "wt_check.pdb"
    pdb_path.write_text("".join(lines))
    prepared = prepare_complex(
        ComplexSpec(structure_path=pdb_path, paratope_chains=("H",), antigen_chains=("A",))
    )

    # Review Focus #2: H:Y100AW when H:100A is PHE
    with pytest.raises(WildTypeMismatchError) as exc_info:
        validate_mutation_set(prepared, parse_mutation_set("H:Y100AW"))
    err = exc_info.value
    assert err.exit_code == 3
    assert err.error_code == "WILD_TYPE_MISMATCH"
    combined = f"{err.message} {err.hint}"
    assert "H:100A" in combined
    assert "TYR" in combined
    assert "PHE" in combined

    # Missing residue raises ResidueNotFoundError
    with pytest.raises(ResidueNotFoundError) as missing_exc:
        validate_mutation_set(prepared, parse_mutation_set("H:A999G"))
    assert missing_exc.value.exit_code == 3

    # Matching wild-type succeeds
    validate_mutation_set(prepared, parse_mutation_set("H:F100AW"))


def test_validate_mutation_set_interface_chain_break_enforcement(tmp_path: Path):
    lines: list[str] = []
    serial = 1
    # H:99 at x=0 (C at 1.2) -> H:100 at x=8.4 (N at 7.2) => 6.0 A C->N break
    # H:100 -> H:105 form a continuous intact peptide (3.8 A steps) so only index 0 is broken
    for resseq, x in [
        (99, 0.0),
        (100, 8.4),
        (101, 12.2),
        (102, 16.0),
        (103, 19.8),
        (104, 23.6),
        (105, 27.4),
    ]:
        res_lines, serial = _peptide_residue_lines(serial, "ALA", "H", resseq, (x, 0.0, 0.0))
        lines.extend(res_lines)
    res_lines, serial = _peptide_residue_lines(serial, "GLY", "A", 1, (12.2, 0.0, 4.5))
    lines.extend(res_lines)

    pdb_path = tmp_path / "chain_break.pdb"
    pdb_path.write_text("".join(lines))
    prepared = prepare_complex(
        ComplexSpec(structure_path=pdb_path, paratope_chains=("H",), antigen_chains=("A",))
    )
    assert prepared.chain_break_after_indices == frozenset({0})

    # Mutation at H:101 (H:100 C at 9.6 is 1.4 A from H:101 N at 11.0 <= 8.0 A)
    ms_near = parse_mutation_set("H:A101W")
    with pytest.raises(InterfaceChainBreakError) as exc_info:
        validate_mutation_set(prepared, ms_near, allow_interface_breaks=False, break_radius_angstrom=8.0)
    assert exc_info.value.exit_code == 3
    assert exc_info.value.error_code == "INTERFACE_CHAIN_BREAK"

    # Explicit override allows it
    validate_mutation_set(prepared, ms_near, allow_interface_breaks=True, break_radius_angstrom=8.0)

    # Distal mutation at H:105 (> 8.0 A from break flanking residues H:99..H:100) passes cleanly
    validate_mutation_set(prepared, parse_mutation_set("H:A105W"), allow_interface_breaks=False, break_radius_angstrom=8.0)


def test_prepare_complex_domain_crop_drops_distal_antigen_residues(tmp_path: Path):
    lines: list[str] = []
    serial = 1
    res_lines, serial = _peptide_residue_lines(serial, "TYR", "H", 50, (0.0, 0.0, 0.0))
    lines.extend(res_lines)

    # Antigen residues: A:1 (4.0 A), A:2 (7.8 A) within 10 A; A:3 (15.0 A), A:4 (22.0 A) outside 10 A
    for resseq, dist_z in [(1, 4.0), (2, 7.8), (3, 15.0), (4, 22.0)]:
        res_lines, serial = _peptide_residue_lines(serial, "ALA", "A", resseq, (0.0, 0.0, dist_z))
        lines.extend(res_lines)

    pdb_path = tmp_path / "domain_crop.pdb"
    pdb_path.write_text("".join(lines))

    spec = ComplexSpec(
        structure_path=pdb_path,
        paratope_chains=("H",),
        antigen_chains=("A",),
        crop_mode="domains",
        crop_radius_angstrom=10.0,
    )
    prepared = prepare_complex(spec)
    remaining_ids = [prepared.numbering_map.to_residue_id(i) for i in range(len(prepared.block_types))]
    assert remaining_ids == [
        ResidueId("H", 50),
        ResidueId("A", 1),
        ResidueId("A", 2),
    ]
    assert prepared.paratope_block_indices == frozenset({0})
    assert prepared.antigen_block_indices == frozenset({1, 2})


def test_prepare_complex_mmcif_altloc_multimodel_and_ser_thr_glycosidic(tmp_path: Path):
    cif_text = """data_ab_ag
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_comp_id
_atom_site.auth_asym_id
_atom_site.auth_atom_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . SER A 1 1 ? -1.2 0.0 0.0 1.0 20.0 -1 SER H N 1
ATOM 2 C CA A SER A 1 1 ? 0.0 0.0 0.0 0.25 20.0 -1 SER H CA 1
ATOM 3 C CA B SER A 1 1 ? 0.5 0.0 0.0 0.75 20.0 -1 SER H CA 1
ATOM 4 C C . SER A 1 1 ? 1.2 0.0 0.0 1.0 20.0 -1 SER H C 1
ATOM 5 O OG . SER A 1 1 ? 0.5 1.5 0.0 1.0 20.0 -1 SER H OG 1
HETATM 6 C C1 . NAG B 2 . ? 0.5 2.95 0.0 1.0 20.0 301 NAG H C1 1
ATOM 7 N N . THR C 3 1 A 2.6 0.0 8.0 1.0 20.0 10 THR A N 1
ATOM 8 C CA . THR C 3 1 A 3.8 0.0 8.0 1.0 20.0 10 THR A CA 1
ATOM 9 C C . THR C 3 1 A 5.0 0.0 8.0 1.0 20.0 10 THR A C 1
ATOM 10 O OG1 . THR C 3 1 A 3.8 1.5 8.0 1.0 20.0 10 THR A OG1 1
HETATM 11 C C1 . MAN D 4 . ? 3.8 2.9 8.0 1.0 20.0 401 MAN A C1 1
ATOM 12 N N . SER A 1 1 ? 99.0 0.0 0.0 1.0 20.0 -1 SER H N 2
ATOM 13 C CA A SER A 1 1 ? 99.0 0.0 0.0 0.25 20.0 -1 SER H CA 2
ATOM 14 C CA B SER A 1 1 ? 99.0 0.0 0.0 0.75 20.0 -1 SER H CA 2
ATOM 15 C C . SER A 1 1 ? 99.0 0.0 0.0 1.0 20.0 -1 SER H C 2
ATOM 16 O OG . SER A 1 1 ? 99.0 1.5 0.0 1.0 20.0 -1 SER H OG 2
HETATM 17 C C1 . NAG B 2 . ? 99.0 2.95 0.0 1.0 20.0 301 NAG H C1 2
ATOM 18 N N . THR C 3 1 A 99.0 0.0 8.0 1.0 20.0 10 THR A N 2
ATOM 19 C CA . THR C 3 1 A 99.0 0.0 8.0 1.0 20.0 10 THR A CA 2
ATOM 20 C C . THR C 3 1 A 99.0 0.0 8.0 1.0 20.0 10 THR A C 2
ATOM 21 O OG1 . THR C 3 1 A 99.0 1.5 8.0 1.0 20.0 10 THR A OG1 2
HETATM 22 C C1 . MAN D 4 . ? 99.0 2.9 8.0 1.0 20.0 401 MAN A C1 2
"""
    cif_path = tmp_path / "complex.mmcif"
    cif_path.write_text(cif_text)

    spec = ComplexSpec(
        structure_path=cif_path,
        paratope_chains=("H",),
        antigen_chains=("A",),
        crop_mode="none",
    )
    prepared = prepare_complex(spec, hetatm_policy=HetatmPolicy.PRESERVE)
    assert prepared.block_types == ("SER", "NAG", "THR", "MAN")
    assert prepared.numbering_map.to_residue_id(0) == ResidueId("H", -1)
    assert prepared.numbering_map.to_residue_id(2) == ResidueId("A", 10, "A")
    # Model 0 + highest-occupancy altloc B (x=0.5)
    ca_coord = prepared.atom_array.coord[(prepared.atom_array.chain_id == "H") & (prepared.atom_array.atom_name == "CA")][0]
    np.testing.assert_allclose(ca_coord, [0.5, 0.0, 0.0], atol=1e-5)

    assert CovalentLink(0, "OG", 1, "C1", "glycosidic") in prepared.covalent_links
    assert CovalentLink(2, "OG1", 3, "C1", "glycosidic") in prepared.covalent_links


def test_prepare_complex_strict_strips_distal_hetatms_and_validates_inputs(tmp_path: Path):
    lines: list[str] = []
    serial = 1
    # Intact antibody numbering skip: H:10 -> H:12 with intact 1.4 A C-N and 3.8 A CA-CA (NO chain break)
    res_lines, serial = _peptide_residue_lines(serial, "ALA", "H", 10, (0.0, 0.0, 0.0))
    lines.extend(res_lines)
    res_lines, serial = _peptide_residue_lines(serial, "GLY", "H", 12, (3.8, 0.0, 0.0))
    lines.extend(res_lines)

    # Antigen A:1 at z=4.0 plus distal ZN > 5.0 A from H
    res_lines, serial = _peptide_residue_lines(serial, "VAL", "A", 1, (0.0, 0.0, 4.0))
    lines.extend(res_lines)
    lines.append(_pdb_line(serial, "ZN", "ZN", "A", 901, (0.0, 0.0, 15.0), element="ZN", hetero=True))

    pdb_path = tmp_path / "distal_hetatm.pdb"
    pdb_path.write_text("".join(lines))

    prepared = prepare_complex(
        ComplexSpec(structure_path=pdb_path, paratope_chains=("H",), antigen_chains=("A",)),
        hetatm_policy=HetatmPolicy.STRICT,
    )
    assert prepared.block_types == ("ALA", "GLY", "VAL")
    assert prepared.chain_break_after_indices == frozenset()
    assert any("ZN" in w for w in prepared.warnings)

    with pytest.raises(ValidationError):
        prepare_complex(
            ComplexSpec(
                structure_path=pdb_path,
                paratope_chains=("H",),
                antigen_chains=("A",),
                crop_mode="domains",
                crop_radius_angstrom=None,
            )
        )

    with pytest.raises(ValidationError):
        prepare_complex(
            ComplexSpec(
                structure_path=pdb_path,
                paratope_chains=("MISSING",),
                antigen_chains=("A",),
            )
        )


def test_prepare_complex_detects_ca_distance_break_and_sugar_branch_link(tmp_path: Path):
    # CA(1)-CA(2) = 5.0 A (> 4.5 A) even when C(1)-N(2) is 1.4 A (<= 1.8 A)
    lines = [
        _pdb_line(1, "N", "ALA", "H", 1, (-1.2, 0.0, 0.0), element="N"),
        _pdb_line(2, "CA", "ALA", "H", 1, (0.0, 0.0, 0.0), element="C"),
        _pdb_line(3, "C", "ALA", "H", 1, (1.8, 0.0, 0.0), element="C"),
        _pdb_line(4, "N", "GLY", "H", 2, (3.2, 0.0, 0.0), element="N"),
        _pdb_line(5, "CA", "GLY", "H", 2, (5.0, 0.0, 0.0), element="C"),
        _pdb_line(6, "C", "GLY", "H", 2, (6.2, 0.0, 0.0), element="C"),
        _pdb_line(7, "N", "VAL", "A", 1, (-1.2, 0.0, 4.0), element="N"),
        _pdb_line(8, "CA", "VAL", "A", 1, (0.0, 0.0, 4.0), element="C"),
        _pdb_line(9, "C", "VAL", "A", 1, (1.2, 0.0, 4.0), element="C"),
        _pdb_line(10, "C1", "NAG", "A", 301, (0.0, 1.5, 4.0), element="C", hetero=True),
        _pdb_line(11, "O4", "NAG", "A", 301, (0.0, 2.9, 4.0), element="O", hetero=True),
        _pdb_line(12, "C1", "NAG", "A", 302, (0.0, 4.3, 4.0), element="C", hetero=True),
    ]
    pdb_path = tmp_path / "ca_break_glycan.pdb"
    pdb_path.write_text("".join(lines))

    prepared = prepare_complex(
        ComplexSpec(structure_path=pdb_path, paratope_chains=("H",), antigen_chains=("A",)),
        hetatm_policy=HetatmPolicy.PRESERVE,
    )
    assert prepared.chain_break_after_indices == frozenset({0})
    assert CovalentLink(3, "O4", 4, "C1", "glycosidic") in prepared.covalent_links


def test_prepare_complex_preserve_skips_hetatm_distance_computation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    lines: list[str] = []
    serial = 1
    res_lines, serial = _peptide_residue_lines(serial, "TYR", "H", 1, (0.0, 0.0, 0.0))
    lines.extend(res_lines)
    res_lines, serial = _peptide_residue_lines(
        serial,
        "ASN",
        "A",
        10,
        (6.0, 0.0, 0.0),
        extra_atoms=[("ND2", (4.5, 0.0, 0.0), "N")],
    )
    lines.extend(res_lines)
    lines.append(_pdb_line(serial, "C1", "NAG", "A", 301, (3.1, 0.0, 0.0), element="C", hetero=True))

    pdb_path = tmp_path / "preserve_no_dist.pdb"
    pdb_path.write_text("".join(lines))

    distance_calls = 0

    def _fail_if_called(*args, **kwargs):
        nonlocal distance_calls
        distance_calls += 1
        raise AssertionError("_min_pairwise_distance should not be called under HetatmPolicy.PRESERVE")

    monkeypatch.setattr(prep_module, "_min_pairwise_distance", _fail_if_called)

    prepared = prepare_complex(
        ComplexSpec(structure_path=pdb_path, paratope_chains=("H",), antigen_chains=("A",)),
        hetatm_policy=HetatmPolicy.PRESERVE,
    )
    assert distance_calls == 0
    assert prepared.block_types == ("TYR", "ASN", "NAG")
    assert (
        CovalentLink(block_a=1, atom_a="ND2", block_b=2, atom_b="C1", link_type="glycosidic")
        in prepared.covalent_links
    )


def test_prepare_complex_maps_biotite_parse_errors_and_loads_model_one_directly(tmp_path: Path):
    bad_pdb = tmp_path / "malformed_coords.pdb"
    bad_pdb.write_text(
        "ATOM      1  CA  ALA H   1       BAD_X   0.000   0.000  1.00 20.00           C  \n"
    )
    with pytest.raises(ValidationError) as bad_pdb_exc:
        prepare_complex(ComplexSpec(structure_path=bad_pdb, paratope_chains=("H",), antigen_chains=("A",)))
    assert bad_pdb_exc.value.exit_code == 3
    assert bad_pdb_exc.value.error_code == "VALIDATION_ERROR"
    assert bad_pdb_exc.value.hint != ""

    empty_pdb = tmp_path / "empty_models.pdb"
    empty_pdb.write_text("HEADER    EMPTY STRUCTURE\n")
    with pytest.raises(ValidationError):
        prepare_complex(ComplexSpec(structure_path=empty_pdb, paratope_chains=("H",), antigen_chains=("A",)))

    bad_cif = tmp_path / "malformed.cif"
    bad_cif.write_text("not a valid mmcif file\n")
    with pytest.raises(ValidationError):
        prepare_complex(ComplexSpec(structure_path=bad_cif, paratope_chains=("H",), antigen_chains=("A",)))

    no_model_col_cif = tmp_path / "missing_model_col.mmcif"
    no_model_col_cif.write_text(
        "data_test\nloop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n"
        "_atom_site.label_atom_id\n_atom_site.label_alt_id\n_atom_site.label_comp_id\n"
        "_atom_site.label_asym_id\n_atom_site.label_entity_id\n_atom_site.label_seq_id\n"
        "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
        "_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n"
        "ATOM 1 C CA . ALA H 1 1 0.0 0.0 0.0 1.0 20.0\n"
    )
    with pytest.raises(ValidationError):
        prepare_complex(
            ComplexSpec(structure_path=no_model_col_cif, paratope_chains=("H",), antigen_chains=("A",))
        )

    # Multi-model PDB with differing atom counts across models succeeds by reading model=1 directly
    m1_lines: list[str] = ["MODEL        1\n"]
    serial = 1
    res_lines, serial = _peptide_residue_lines(serial, "TYR", "H", 1, (0.0, 0.0, 0.0))
    m1_lines.extend(res_lines)
    res_lines, serial = _peptide_residue_lines(serial, "ALA", "A", 1, (0.0, 0.0, 4.0))
    m1_lines.extend(res_lines)
    m1_lines.append("ENDMDL\nMODEL        2\n")
    res_lines, serial = _peptide_residue_lines(1, "TYR", "H", 1, (9.0, 0.0, 0.0))
    m1_lines.extend(res_lines)
    res_lines, serial = _peptide_residue_lines(serial, "ALA", "A", 1, (9.0, 0.0, 4.0))
    m1_lines.extend(res_lines)
    res_lines, serial = _peptide_residue_lines(serial, "GLY", "A", 2, (12.8, 0.0, 4.0))
    m1_lines.extend(res_lines)
    m1_lines.append("ENDMDL\n")

    diff_models_pdb = tmp_path / "diff_model_counts.pdb"
    diff_models_pdb.write_text("".join(m1_lines))
    prepared = prepare_complex(
        ComplexSpec(structure_path=diff_models_pdb, paratope_chains=("H",), antigen_chains=("A",))
    )
    assert prepared.block_types == ("TYR", "ALA")
    np.testing.assert_allclose(
        prepared.atom_array.coord[prepared.atom_array.atom_name == "CA"][0],
        [0.0, 0.0, 0.0],
        atol=1e-5,
    )


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf"), True, False])
def test_prep_rejects_nan_inf_and_bool_scalars(tmp_path: Path, bad_value: float | bool):
    lines: list[str] = []
    serial = 1
    res_lines, serial = _peptide_residue_lines(serial, "ALA", "H", 1, (0.0, 0.0, 0.0))
    lines.extend(res_lines)
    res_lines, serial = _peptide_residue_lines(serial, "GLY", "A", 1, (0.0, 0.0, 4.0))
    lines.extend(res_lines)
    pdb_path = tmp_path / "scalar_val.pdb"
    pdb_path.write_text("".join(lines))

    with pytest.raises(ValidationError) as crop_exc:
        prepare_complex(
            ComplexSpec(
                structure_path=pdb_path,
                paratope_chains=("H",),
                antigen_chains=("A",),
                crop_mode="domains",
                crop_radius_angstrom=bad_value,  # type: ignore[arg-type]
            )
        )
    assert crop_exc.value.exit_code == 3

    with pytest.raises(ValidationError) as het_exc:
        prepare_complex(
            ComplexSpec(structure_path=pdb_path, paratope_chains=("H",), antigen_chains=("A",)),
            interface_hetatm_cutoff=bad_value,  # type: ignore[arg-type]
        )
    assert het_exc.value.exit_code == 3

    prepared = prepare_complex(
        ComplexSpec(structure_path=pdb_path, paratope_chains=("H",), antigen_chains=("A",))
    )
    with pytest.raises(ValidationError) as break_exc:
        validate_mutation_set(
            prepared,
            parse_mutation_set("H:A1W"),
            break_radius_angstrom=bad_value,  # type: ignore[arg-type]
        )
    assert break_exc.value.exit_code == 3


def test_core_residue_starts_immune_to_biotite_monkeypatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    orig_get_residue_starts = struc.get_residue_starts

    def _atomworks_style_no_extra(atom_array, add_exclusive_stop=False):
        return orig_get_residue_starts(atom_array, add_exclusive_stop=add_exclusive_stop)

    monkeypatch.setattr(struc, "get_residue_starts", _atomworks_style_no_extra)
    monkeypatch.setattr(struc.residues, "get_residue_starts", _atomworks_style_no_extra)

    # Adjacent atoms sharing res_id=10 but differing res_name (ALA vs GLY) and sym_id (0 vs 1).
    atoms = [
        struc.Atom([0.0, 0.0, 0.0], chain_id="H", res_id=10, ins_code="", res_name="ALA", atom_name="CA", element="C"),
        struc.Atom([3.8, 0.0, 0.0], chain_id="H", res_id=10, ins_code="", res_name="GLY", atom_name="CA", element="C"),
    ]
    arr = struc.array(atoms)
    arr.set_annotation("sym_id", np.array([0, 1], dtype=int))
    with pytest.raises(ValidationError, match="Duplicate residue identifier"):
        NumberingMap.from_atom_array(arr)

    lines: list[str] = []
    serial = 1
    res_lines, serial = _peptide_residue_lines(serial, "ALA", "H", 1, (0.0, 0.0, 0.0))
    lines.extend(res_lines)
    lines.append(_pdb_line(serial, "O", "HOH", "H", 501, (20.0, 20.0, 20.0), element="O", hetero=True))
    serial += 1
    res_lines, serial = _peptide_residue_lines(serial, "GLY", "A", 1, (0.0, 0.0, 4.0))
    lines.extend(res_lines)
    pdb_path = tmp_path / "monkeypatched.pdb"
    pdb_path.write_text("".join(lines))

    prepared = prepare_complex(
        ComplexSpec(structure_path=pdb_path, paratope_chains=("H",), antigen_chains=("A",))
    )
    assert prepared.block_types == ("ALA", "GLY")
    assert any("water" in w.lower() for w in prepared.warnings)


def test_prepare_complex_strips_incomplete_polymer_mainchain_stubs_and_rejects_ca_only(
    tmp_path: Path,
):
    import torch

    from boundry.scoring.phase2 import build_pose_stack_from_prepared

    # Chain H: H:1 (ALA) -> H:2 (N-only internal stub, dropped -> chain break H:1->H:3) -> H:3 (GLY)
    # Chain A: A:1 (VAL) -> A:2 (LEU N-only C-terminal stub like 1UUZ A:130, dropped)
    lines: list[str] = []
    serial = 1
    res_lines, serial = _peptide_residue_lines(
        serial, "ALA", "H", 1, (0.0, 0.0, 0.0), extra_atoms=[("O", (1.2, 1.2, 0.0), "O")]
    )
    lines.extend(res_lines)
    lines.append(_pdb_line(serial, "N", "SER", "H", 2, (2.6, 0.0, 0.0), element="N"))
    serial += 1
    res_lines, serial = _peptide_residue_lines(
        serial, "GLY", "H", 3, (7.6, 0.0, 0.0), extra_atoms=[("O", (8.8, 1.2, 0.0), "O")]
    )
    lines.extend(res_lines)
    res_lines, serial = _peptide_residue_lines(
        serial, "VAL", "A", 1, (0.0, 0.0, 4.5), extra_atoms=[("O", (1.2, 1.2, 4.5), "O")]
    )
    lines.extend(res_lines)
    lines.append(_pdb_line(serial, "N", "LEU", "A", 2, (2.6, 0.0, 4.5), element="N"))
    serial += 1

    stub_pdb = tmp_path / "incomplete_stubs.pdb"
    stub_pdb.write_text("".join(lines) + "END\n")
    prepared = prepare_complex(
        ComplexSpec(structure_path=stub_pdb, paratope_chains=("H",), antigen_chains=("A",))
    )
    assert prepared.block_types == ("ALA", "GLY", "VAL")
    assert prepared.numbering_map.residue_ids == (
        ResidueId("H", 1),
        ResidueId("H", 3),
        ResidueId("A", 1),
    )
    assert prepared.chain_break_after_indices == frozenset({0})
    assert any("missing required mainchain atoms" in w for w in prepared.warnings)

    coords = torch.as_tensor(prepared.atom_array.coord, dtype=torch.float32)
    pose_stack = build_pose_stack_from_prepared(prepared, coords, torch.device("cpu"))
    assert pose_stack.max_n_blocks == len(prepared.numbering_map)

    # CA-only trace leaves zero complete residues and raises ValidationError cleanly.
    ca_only_pdb = tmp_path / "ca_only.pdb"
    ca_only_pdb.write_text(
        _pdb_line(1, "CA", "ALA", "H", 1, (0.0, 0.0, 0.0), element="C")
        + _pdb_line(2, "CA", "VAL", "A", 1, (0.0, 0.0, 4.5), element="C")
        + "END\n"
    )
    with pytest.raises(ValidationError, match="no complete residues"):
        prepare_complex(
            ComplexSpec(structure_path=ca_only_pdb, paratope_chains=("H",), antigen_chains=("A",))
        )


def test_prepare_complex_domain_crop_stitches_short_gaps_pads_single_islands_and_records_cuts(
    tmp_path: Path,
):
    from boundry.core.cache import EnsembleCache

    # Intact peptide-bonded antigen chain A:1..15 along X (3.8 A CA-CA, 1.4 A C-N, z=5.2).
    # Three 1-residue paratope chains (H, K, L) create:
    # - A:1..2 and A:5..6 within 5.45 A with a 2-residue gap A:3..4 (d=6.16 A) -> stitched!
    # - A:7..10 outside 5.45 A (4-residue dropped gap -> internal domain cut A:6 | A:11)
    # - A:12 alone within 5.45 A of L:1 (1-residue island) -> padded with closer neighbor A:11!
    # - A:13..15 outside 5.45 A -> trimmed C-terminal tail (artificial cut at A:12).
    lines: list[str] = []
    serial = 1
    res_lines, serial = _peptide_residue_lines(serial, "TYR", "H", 1, (1.9, 0.0, 0.0))
    lines.extend(res_lines)
    res_lines, serial = _peptide_residue_lines(serial, "ALA", "K", 1, (17.1, 0.0, 0.0))
    lines.extend(res_lines)
    res_lines, serial = _peptide_residue_lines(serial, "SER", "L", 1, (41.7, 0.0, -0.2))
    lines.extend(res_lines)

    for resseq in range(1, 16):
        x = (resseq - 1) * 3.8
        res_lines, serial = _peptide_residue_lines(serial, "ALA", "A", resseq, (x, 0.0, 5.2))
        lines.extend(res_lines)

    pdb_path = tmp_path / "domain_crop_stitch_island.pdb"
    pdb_path.write_text("".join(lines) + "END\n")

    prepared = prepare_complex(
        ComplexSpec(
            structure_path=pdb_path,
            paratope_chains=("H", "K", "L"),
            antigen_chains=("A",),
            crop_mode="domains",
            crop_radius_angstrom=5.45,
        )
    )
    kept_a = [
        rid.resseq
        for rid in prepared.numbering_map.residue_ids
        if rid.chain == "A"
    ]
    assert kept_a == [1, 2, 3, 4, 5, 6, 11, 12]

    idx_a6 = prepared.numbering_map.to_index(ResidueId("A", 6))
    idx_a11 = prepared.numbering_map.to_index(ResidueId("A", 11))
    idx_a12 = prepared.numbering_map.to_index(ResidueId("A", 12))
    # Only one internal break between A:6 and A:11 (no break inside stitched A:1..6).
    assert prepared.chain_break_after_indices == frozenset({idx_a6})
    # Artificial cuts recorded at A:6 (right cut), A:11 (left cut), and A:12 (C-terminal right cut).
    assert prepared.artificial_cut_block_indices == frozenset({idx_a6, idx_a11, idx_a12})

    # EnsembleCache key distinguishes artificial_cut_block_indices from an identical uncropped PDB.
    uncropped_same = PreparedComplex(
        atom_array=prepared.atom_array,
        numbering_map=prepared.numbering_map,
        block_types=prepared.block_types,
        is_polymer=prepared.is_polymer,
        paratope_block_indices=prepared.paratope_block_indices,
        antigen_block_indices=prepared.antigen_block_indices,
        covalent_links=prepared.covalent_links,
        chain_break_after_indices=prepared.chain_break_after_indices,
        warnings=prepared.warnings,
        artificial_cut_block_indices=frozenset(),
    )
    key_cut = EnsembleCache.compute_key(prepared, {"p": 1}, frozenset({0}))
    key_no_cut = EnsembleCache.compute_key(uncropped_same, {"p": 1}, frozenset({0}))
    assert key_cut != key_no_cut

    # 2) Verify stitch -> pad -> stitch fixed point: when padding a 1-residue island narrows a
    # 3-residue gap to <= 2 residues ([T, T, F, F, F, T, F] -> [T, T, F, F, T, T, F]), the
    # follow-up stitch pass closes the newly narrowed 2-residue gap cleanly.
    lines_narrow: list[str] = []
    serial = 1
    res_lines, serial = _peptide_residue_lines(serial, "TYR", "H", 1, (1.9, 0.0, 0.0))
    lines_narrow.extend(res_lines)
    # Place L:1 at x=18.9 (just left of A:6 at x=19.0) so A:6 alone is <= 5.45 A and A:5 is closer than A:7.
    # A:1..2 are kept (<= 5.45 A from H:1), A:3..5 are dropped (3-residue gap), A:6 is a 1-residue island
    # padded with A:5 -> narrows gap to A:3..4 (2 residues) -> second stitch pass keeps A:1..6 continuous!
    res_lines, serial = _peptide_residue_lines(serial, "SER", "L", 1, (18.9, 0.0, -0.2))
    lines_narrow.extend(res_lines)
    for resseq in range(1, 9):
        x = (resseq - 1) * 3.8
        res_lines, serial = _peptide_residue_lines(serial, "ALA", "A", resseq, (x, 0.0, 5.2))
        lines_narrow.extend(res_lines)
    narrow_pdb = tmp_path / "domain_crop_narrowed_gap.pdb"
    narrow_pdb.write_text("".join(lines_narrow) + "END\n")
    prep_narrow = prepare_complex(
        ComplexSpec(
            structure_path=narrow_pdb,
            paratope_chains=("H", "L"),
            antigen_chains=("A",),
            crop_mode="domains",
            crop_radius_angstrom=5.45,
        )
    )
    kept_narrow = [rid.resseq for rid in prep_narrow.numbering_map.residue_ids if rid.chain == "A"]
    assert kept_narrow == [1, 2, 3, 4, 5, 6]
    assert prep_narrow.chain_break_after_indices == frozenset()
    assert prep_narrow.artificial_cut_block_indices == frozenset(
        {prep_narrow.numbering_map.to_index(ResidueId("A", 6))}
    )


def test_separate_chain_branched_nglycan_inherits_antigen_in_chains_and_domains_modes(
    tmp_path: Path,
) -> None:
    lines: list[str] = []
    serial = 1

    # Paratope H:1..3 along X at z=0.0 (rightmost C atom of H:3 at x=8.8)
    for resseq, x in [(1, 0.0), (2, 3.8), (3, 7.6)]:
        res_lines, serial = _peptide_residue_lines(serial, "TYR", "H", resseq, (x, 0.0, 0.0))
        lines.extend(res_lines)

    # Antigen A:1..6 along X at z=16.0 (intact 3.8 A CA-CA, 1.4 A C-N; all > 15 A from H)
    # A:4 is glycosylated ASN with ND2 pointing toward H at (11.4, 0.0, 14.0).
    for resseq in range(1, 7):
        x = (resseq - 1) * 3.8
        res_name = "ASN" if resseq == 4 else "ALA"
        extra = [("ND2", (11.4, 0.0, 14.0), "N")] if resseq == 4 else None
        res_lines, serial = _peptide_residue_lines(
            serial, res_name, "A", resseq, (x, 0.0, 16.0), extra_atoms=extra
        )
        lines.extend(res_lines)

    # Separate-chain branched N-glycan on chain D:
    # A:4(ND2) -> D:1(NAG) -> D:2(NAG) -> D:3(BMA) -> D:4(MAN)
    #                      \-> D:5(FUC) via D:1:O6
    # Only D:4(MAN) lies within 4.0 A of H (~2.33 A from H:3 C); D:3 is ~4.94 A away.
    glycan_atoms = [
        ("C1", "NAG", "D", 1, (11.4, 0.0, 12.55), "C"),
        ("O5", "NAG", "D", 1, (10.4, 0.8, 12.0), "O"),
        ("O4", "NAG", "D", 1, (11.4, 0.0, 10.6), "O"),
        ("O6", "NAG", "D", 1, (13.0, 1.5, 12.0), "O"),
        ("C1", "NAG", "D", 2, (11.4, 0.0, 9.16), "C"),
        ("O5", "NAG", "D", 2, (10.4, 0.8, 8.6), "O"),
        ("O4", "NAG", "D", 2, (11.4, 0.0, 7.2), "O"),
        ("C1", "BMA", "D", 3, (11.4, 0.0, 5.76), "C"),
        ("O5", "BMA", "D", 3, (10.4, 0.8, 5.2), "O"),
        ("O3", "BMA", "D", 3, (11.4, 0.0, 4.2), "O"),
        ("C1", "MAN", "D", 4, (11.4, 0.0, 2.76), "C"),
        ("O4", "MAN", "D", 4, (10.0, 0.0, 2.0), "O"),
        ("C1", "FUC", "D", 5, (13.0, 2.94, 12.0), "C"),
        ("O5", "FUC", "D", 5, (13.8, 3.6, 12.5), "O"),
    ]
    for aname, rname, ch, rseq, xyz, elem in glycan_atoms:
        lines.append(_pdb_line(serial, aname, rname, ch, rseq, xyz, element=elem, hetero=True))
        serial += 1

    # Unrelated chain Z:1..2 with its own separate-chain glycan Y:1(NAG)
    res_lines, serial = _peptide_residue_lines(serial, "ALA", "Z", 1, (60.0, 0.0, 60.0))
    lines.extend(res_lines)
    res_lines, serial = _peptide_residue_lines(
        serial, "ASN", "Z", 2, (63.8, 0.0, 60.0), extra_atoms=[("ND2", (63.8, 1.5, 60.0), "N")]
    )
    lines.extend(res_lines)
    lines.append(_pdb_line(serial, "C1", "NAG", "Y", 1, (63.8, 2.95, 60.0), element="C", hetero=True))
    serial += 1

    pdb_path = tmp_path / "branched_nglycan.pdb"
    pdb_path.write_text("".join(lines) + "END\n")

    # 1) crop_mode="chains", PRESERVE keeps A + D in antigen_block_indices, drops Z + Y.
    spec_chains = ComplexSpec(
        structure_path=pdb_path,
        paratope_chains=("H",),
        antigen_chains=("A",),
        crop_mode="chains",
    )
    preserved = prepare_complex(spec_chains, hetatm_policy=HetatmPolicy.PRESERVE)
    kept_chains = set(preserved.atom_array.chain_id.tolist())
    assert kept_chains == {"H", "A", "D"}
    assert "Z" not in kept_chains
    assert "Y" not in kept_chains

    idx_a4 = preserved.numbering_map.to_index(ResidueId("A", 4))
    idx_d1 = preserved.numbering_map.to_index(ResidueId("D", 1))
    idx_d2 = preserved.numbering_map.to_index(ResidueId("D", 2))
    idx_d3 = preserved.numbering_map.to_index(ResidueId("D", 3))
    idx_d4 = preserved.numbering_map.to_index(ResidueId("D", 4))
    idx_d5 = preserved.numbering_map.to_index(ResidueId("D", 5))
    assert preserved.paratope_block_indices == frozenset({0, 1, 2})
    assert preserved.antigen_block_indices == frozenset(range(3, 14))
    assert {idx_d1, idx_d2, idx_d3, idx_d4, idx_d5}.issubset(preserved.antigen_block_indices)
    expected_links = {
        CovalentLink(idx_a4, "ND2", idx_d1, "C1", "glycosidic"),
        CovalentLink(idx_d1, "O4", idx_d2, "C1", "glycosidic"),
        CovalentLink(idx_d1, "O6", idx_d5, "C1", "glycosidic"),
        CovalentLink(idx_d2, "O4", idx_d3, "C1", "glycosidic"),
        CovalentLink(idx_d3, "O3", idx_d4, "C1", "glycosidic"),
    }
    assert set(preserved.covalent_links) == expected_links

    # 2) crop_mode="chains", STRICT raises InterfaceHetatmError naming D:* sugar.
    with pytest.raises(InterfaceHetatmError) as strict_exc:
        prepare_complex(spec_chains, hetatm_policy=HetatmPolicy.STRICT)
    assert "D:4" in strict_exc.value.message

    # 2b) With a tighter cutoff (2.0 A < 2.33 A to H, but > 1.45 A from D:1 to host A:4),
    #     transitive partner classification ensures D:1..5 are checked only against paratope H
    #     (distal -> stripped cleanly under STRICT instead of falsely flagging D:1 against A:4).
    distal_strict = prepare_complex(
        spec_chains,
        hetatm_policy=HetatmPolicy.STRICT,
        interface_hetatm_cutoff=2.0,
    )
    assert set(distal_strict.atom_array.chain_id.tolist()) == {"H", "A"}
    assert distal_strict.covalent_links == ()
    assert any("distal non-water HETATM" in w and "D:1" in w for w in distal_strict.warnings)

    # 3) crop_mode="chains", WARN_AND_STRIP strips D sugars cleanly with warning.
    stripped = prepare_complex(spec_chains, hetatm_policy=HetatmPolicy.WARN_AND_STRIP)
    assert set(stripped.atom_array.chain_id.tolist()) == {"H", "A"}
    assert stripped.covalent_links == ()
    assert any("D:4" in w for w in stripped.warnings)

    # 4) crop_mode="domains" with radius touching only distal D:4(MAN) rescues entire
    #    A:4 + D:1..5 tree and pads A:4 so it is not an isolated 1-residue polymer island.
    spec_domains = ComplexSpec(
        structure_path=pdb_path,
        paratope_chains=("H",),
        antigen_chains=("A",),
        crop_mode="domains",
        crop_radius_angstrom=4.0,
    )
    dom = prepare_complex(spec_domains, hetatm_policy=HetatmPolicy.PRESERVE)
    kept_a = [rid.resseq for rid in dom.numbering_map.residue_ids if rid.chain == "A"]
    kept_d = [rid.resseq for rid in dom.numbering_map.residue_ids if rid.chain == "D"]
    assert kept_a == [3, 4]
    assert kept_d == [1, 2, 3, 4, 5]
    assert "Z" not in set(dom.atom_array.chain_id.tolist())
    assert "Y" not in set(dom.atom_array.chain_id.tolist())
    dom_a3 = dom.numbering_map.to_index(ResidueId("A", 3))
    dom_a4 = dom.numbering_map.to_index(ResidueId("A", 4))
    dom_d = {dom.numbering_map.to_index(ResidueId("D", r)) for r in range(1, 6)}
    assert dom.antigen_block_indices == frozenset({dom_a3, dom_a4, *dom_d})
    assert dom.artificial_cut_block_indices == frozenset({dom_a3, dom_a4})
    assert len(dom.covalent_links) == 5


def test_ketose_sialic_acid_c2_link_and_residual_leaving_o1_o2_stripping(
    tmp_path: Path,
) -> None:
    lines: list[str] = []
    serial = 1

    # Paratope H:1
    res_lines, serial = _peptide_residue_lines(serial, "TYR", "H", 1, (0.0, 0.0, 0.0))
    lines.extend(res_lines)

    # Antigen A:1..3 with ASN at A:2 (ND2 at (0.0, 0.0, 6.0))
    res_lines, serial = _peptide_residue_lines(serial, "ALA", "A", 1, (-3.8, 0.0, 4.5))
    lines.extend(res_lines)
    res_lines, serial = _peptide_residue_lines(
        serial, "ASN", "A", 2, (0.0, 0.0, 4.5), extra_atoms=[("ND2", (0.0, 0.0, 6.0), "N")]
    )
    lines.extend(res_lines)
    res_lines, serial = _peptide_residue_lines(serial, "GLY", "A", 3, (3.8, 0.0, 4.5))
    lines.extend(res_lines)

    # D:1(XYS): C1 at 1.83 A from A:2:ND2 (tests 1.85 A cutoff), residual O1 + HO1 (0.98 A),
    # non-leaving H1 on C1 (2.49 A from O1), true donor O3 (1.44 A from D:2:C2),
    # and decoy donor O4 (1.84 A from D:2:C2, also <= 1.85 A, must lose to O3).
    sugar_atoms = [
        ("C1", "XYS", "D", 1, (0.0, 0.0, 7.83), "C"),
        ("O5", "XYS", "D", 1, (-1.0, 1.0, 8.5), "O"),
        ("O1", "XYS", "D", 1, (1.40, 0.0, 7.83), "O"),
        ("HO1", "XYS", "D", 1, (1.40, 0.98, 7.83), "H"),
        ("H1", "XYS", "D", 1, (-1.09, 0.0, 7.83), "H"),
        ("O3", "XYS", "D", 1, (0.0, 0.0, 10.50), "O"),
        ("O4", "XYS", "D", 1, (1.84, 0.0, 11.94), "O"),
        # D:2(SIA): ketose with carboxylate C1/O1A/O1B, anomeric C2 (1.44 A from D:1:O3),
        # ring O6, and residual leaving O2 + HO2 (0.98 A from O2).
        ("C1", "SIA", "D", 2, (0.0, 1.5, 11.94), "C"),
        ("O1A", "SIA", "D", 2, (1.0, 2.2, 11.94), "O"),
        ("O1B", "SIA", "D", 2, (-1.0, 2.2, 11.94), "O"),
        ("C2", "SIA", "D", 2, (0.0, 0.0, 11.94), "C"),
        ("O6", "SIA", "D", 2, (-1.2, 0.0, 12.60), "O"),
        ("O2", "SIA", "D", 2, (0.0, -1.40, 11.94), "O"),
        ("HO2", "SIA", "D", 2, (0.0, -2.38, 11.94), "H"),
    ]
    for aname, rname, ch, rseq, xyz, elem in sugar_atoms:
        lines.append(_pdb_line(serial, aname, rname, ch, rseq, xyz, element=elem, hetero=True))
        serial += 1

    pdb_path = tmp_path / "ketose_leaving.pdb"
    pdb_path.write_text("".join(lines) + "END\n")

    prepared = prepare_complex(
        ComplexSpec(
            structure_path=pdb_path,
            paratope_chains=("H",),
            antigen_chains=("A",),
            crop_mode="chains",
        ),
        hetatm_policy=HetatmPolicy.PRESERVE,
    )

    idx_a2 = prepared.numbering_map.to_index(ResidueId("A", 2))
    idx_d1 = prepared.numbering_map.to_index(ResidueId("D", 1))
    idx_d2 = prepared.numbering_map.to_index(ResidueId("D", 2))

    assert prepared.covalent_links == (
        CovalentLink(idx_a2, "ND2", idx_d1, "C1", "glycosidic"),
        CovalentLink(idx_d1, "O3", idx_d2, "C2", "glycosidic"),
    )
    assert {idx_d1, idx_d2}.issubset(prepared.antigen_block_indices)

    d1_atoms = set(
        prepared.atom_array.atom_name[
            (prepared.atom_array.chain_id == "D") & (prepared.atom_array.res_id == 1)
        ].tolist()
    )
    d2_atoms = set(
        prepared.atom_array.atom_name[
            (prepared.atom_array.chain_id == "D") & (prepared.atom_array.res_id == 2)
        ].tolist()
    )
    assert "O1" not in d1_atoms
    assert "HO1" not in d1_atoms
    assert "H1" in d1_atoms
    assert "O2" not in d2_atoms
    assert "HO2" not in d2_atoms
    assert any("leaving" in w.lower() and "D:1" in w and "D:2" in w for w in prepared.warnings)

    # Structural ketose detection (non-SIA/SLB resname KDN carrying C1/O1A/O1B/C2/O6)
    # and exclusion of ketose ring oxygen O6 as a glycosidic donor (O8 still acts as donor).
    kdn_lines: list[str] = []
    serial = 1
    res_lines, serial = _peptide_residue_lines(serial, "TYR", "H", 1, (0.0, 0.0, 0.0))
    kdn_lines.extend(res_lines)
    res_lines, serial = _peptide_residue_lines(
        serial, "ASN", "A", 1, (0.0, 0.0, 5.0), extra_atoms=[("ND2", (0.0, 0.0, 6.5), "N")]
    )
    kdn_lines.extend(res_lines)
    # D:1(KDN): ketose detected structurally, C2 linked to A:1:ND2 (1.45 A); carries O6 (ring)
    # and O8 (exocyclic). D:2(SLB): C2 is 1.44 A from D:1:O8, while decoy ring O6 of D:1 is
    # placed 1.35 A from D:2:C2 to confirm ketose ring O6 is excluded as a donor!
    kdn_atoms = [
        ("C1", "KDN", "D", 1, (0.0, 1.5, 7.95), "C"),
        ("O1A", "KDN", "D", 1, (1.0, 2.2, 7.95), "O"),
        ("O1B", "KDN", "D", 1, (-1.0, 2.2, 7.95), "O"),
        ("C2", "KDN", "D", 1, (0.0, 0.0, 7.95), "C"),
        ("O6", "KDN", "D", 1, (1.35, 0.0, 11.44), "O"),
        ("O8", "KDN", "D", 1, (0.0, 0.0, 10.00), "O"),
        ("O2", "KDN", "D", 1, (0.0, -1.40, 7.95), "O"),
        ("C2", "SLB", "D", 2, (0.0, 0.0, 11.44), "C"),
        ("O6", "SLB", "D", 2, (-1.2, 0.0, 12.10), "O"),
    ]
    for aname, rname, ch, rseq, xyz, elem in kdn_atoms:
        kdn_lines.append(_pdb_line(serial, aname, rname, ch, rseq, xyz, element=elem, hetero=True))
        serial += 1

    kdn_pdb = tmp_path / "structural_ketose_o6_excl.pdb"
    kdn_pdb.write_text("".join(kdn_lines) + "END\n")
    kdn_prep = prepare_complex(
        ComplexSpec(
            structure_path=kdn_pdb,
            paratope_chains=("H",),
            antigen_chains=("A",),
            crop_mode="chains",
        ),
        hetatm_policy=HetatmPolicy.PRESERVE,
    )
    kdn_a1 = kdn_prep.numbering_map.to_index(ResidueId("A", 1))
    kdn_d1 = kdn_prep.numbering_map.to_index(ResidueId("D", 1))
    kdn_d2 = kdn_prep.numbering_map.to_index(ResidueId("D", 2))
    assert kdn_prep.covalent_links == (
        CovalentLink(kdn_a1, "ND2", kdn_d1, "C2", "glycosidic"),
        CovalentLink(kdn_d1, "O8", kdn_d2, "C2", "glycosidic"),
    )
    kdn_d1_atoms = set(
        kdn_prep.atom_array.atom_name[
            (kdn_prep.atom_array.chain_id == "D") & (kdn_prep.atom_array.res_id == 1)
        ].tolist()
    )
    assert "O2" not in kdn_d1_atoms


def test_inter_partner_glycosidic_link_raises_while_inter_partner_disulfide_succeeds(
    tmp_path: Path,
) -> None:
    # 1a) Separate-chain sugar D:1 bridging paratope H:2(ASN:ND2) -> D:1(NAG) -> antigen A:301(MAN)
    lines: list[str] = []
    serial = 1
    res_lines, serial = _peptide_residue_lines(serial, "ALA", "H", 1, (-3.8, 0.0, 0.0))
    lines.extend(res_lines)
    res_lines, serial = _peptide_residue_lines(
        serial, "ASN", "H", 2, (0.0, 0.0, 0.0), extra_atoms=[("ND2", (0.0, 0.0, 1.5), "N")]
    )
    lines.extend(res_lines)
    lines.append(_pdb_line(serial, "C1", "NAG", "D", 1, (0.0, 0.0, 2.95), element="C", hetero=True))
    serial += 1
    lines.append(_pdb_line(serial, "O4", "NAG", "D", 1, (0.0, 0.0, 5.00), element="O", hetero=True))
    serial += 1
    res_lines, serial = _peptide_residue_lines(serial, "ALA", "A", 1, (-3.8, 0.0, 9.0))
    lines.extend(res_lines)
    res_lines, serial = _peptide_residue_lines(serial, "SER", "A", 2, (0.0, 0.0, 9.0))
    lines.extend(res_lines)
    lines.append(_pdb_line(serial, "C1", "MAN", "A", 301, (0.0, 0.0, 6.44), element="C", hetero=True))
    serial += 1

    cross_glyc_pdb = tmp_path / "inter_partner_glyc.pdb"
    cross_glyc_pdb.write_text("".join(lines) + "END\n")
    with pytest.raises(ValidationError, match="glycosidic"):
        prepare_complex(
            ComplexSpec(
                structure_path=cross_glyc_pdb,
                paratope_chains=("H",),
                antigen_chains=("A",),
                crop_mode="chains",
            ),
            hetatm_policy=HetatmPolicy.PRESERVE,
        )

    # 1b) Direct inter-partner glycosidic bond: H:2(ASN:ND2) -> A:301(NAG:C1)
    direct_lines: list[str] = []
    serial = 1
    res_lines, serial = _peptide_residue_lines(
        serial, "ASN", "H", 2, (0.0, 0.0, 0.0), extra_atoms=[("ND2", (0.0, 0.0, 1.5), "N")]
    )
    direct_lines.extend(res_lines)
    res_lines, serial = _peptide_residue_lines(serial, "ALA", "A", 2, (0.0, 0.0, 6.0))
    direct_lines.extend(res_lines)
    direct_lines.append(
        _pdb_line(serial, "C1", "NAG", "A", 301, (0.0, 0.0, 2.95), element="C", hetero=True)
    )
    direct_pdb = tmp_path / "direct_inter_partner_glyc.pdb"
    direct_pdb.write_text("".join(direct_lines) + "END\n")
    with pytest.raises(ValidationError, match="glycosidic"):
        prepare_complex(
            ComplexSpec(
                structure_path=direct_pdb,
                paratope_chains=("H",),
                antigen_chains=("A",),
                crop_mode="chains",
            ),
            hetatm_policy=HetatmPolicy.PRESERVE,
        )

    # 2) Protein-only H:2(CYS:SG) bonded to A:2(CYS:SG) (2.05 A disulfide) succeeds cleanly.
    ss_lines: list[str] = []
    serial = 1
    res_lines, serial = _peptide_residue_lines(serial, "ALA", "H", 1, (-3.8, 0.0, 0.0))
    ss_lines.extend(res_lines)
    res_lines, serial = _peptide_residue_lines(
        serial, "CYS", "H", 2, (0.0, 0.0, 0.0), extra_atoms=[("SG", (0.0, 0.0, 1.50), "S")]
    )
    ss_lines.extend(res_lines)
    res_lines, serial = _peptide_residue_lines(serial, "ALA", "A", 1, (-3.8, 0.0, 5.0))
    ss_lines.extend(res_lines)
    res_lines, serial = _peptide_residue_lines(
        serial, "CYS", "A", 2, (0.0, 0.0, 5.0), extra_atoms=[("SG", (0.0, 0.0, 3.55), "S")]
    )
    ss_lines.extend(res_lines)

    ss_pdb = tmp_path / "inter_partner_disulfide.pdb"
    ss_pdb.write_text("".join(ss_lines) + "END\n")
    prepared = prepare_complex(
        ComplexSpec(
            structure_path=ss_pdb,
            paratope_chains=("H",),
            antigen_chains=("A",),
            crop_mode="chains",
        )
    )
    assert prepared.covalent_links == (CovalentLink(1, "SG", 3, "SG", "disulfide"),)
    assert prepared.paratope_block_indices == frozenset({0, 1})
    assert prepared.antigen_block_indices == frozenset({2, 3})


def test_unpartitioned_hetatm_in_crop_mode_none_preserve_raises_validation_error(
    tmp_path: Path,
) -> None:
    lines: list[str] = []
    serial = 1
    res_lines, serial = _peptide_residue_lines(serial, "TYR", "H", 1, (0.0, 0.0, 0.0))
    lines.extend(res_lines)
    res_lines, serial = _peptide_residue_lines(serial, "ALA", "A", 1, (0.0, 0.0, 4.5))
    lines.extend(res_lines)
    lines.append(_pdb_line(serial, "ZN", "ZN", "X", 901, (5.0, 0.0, 2.2), element="ZN", hetero=True))

    pdb_path = tmp_path / "unpartitioned_zn.pdb"
    pdb_path.write_text("".join(lines) + "END\n")

    with pytest.raises(ValidationError) as exc_info:
        prepare_complex(
            ComplexSpec(
                structure_path=pdb_path,
                paratope_chains=("H",),
                antigen_chains=("A",),
                crop_mode="none",
            ),
            hetatm_policy=HetatmPolicy.PRESERVE,
        )
    combined = f"{exc_info.value.message} {exc_info.value.hint}"
    assert "X" in combined
    assert "crop_mode='chains'" in combined

    # Switching to crop_mode="chains" drops the unpartitioned ZN cleanly.
    cropped_ok = prepare_complex(
        ComplexSpec(
            structure_path=pdb_path,
            paratope_chains=("H",),
            antigen_chains=("A",),
            crop_mode="chains",
        ),
        hetatm_policy=HetatmPolicy.PRESERVE,
    )
    assert set(cropped_ok.atom_array.chain_id.tolist()) == {"H", "A"}

    # Unassigned polymer chain under crop_mode="none" + PRESERVE retains backward compatibility.
    poly_lines: list[str] = []
    serial = 1
    res_lines, serial = _peptide_residue_lines(serial, "TYR", "H", 1, (0.0, 0.0, 0.0))
    poly_lines.extend(res_lines)
    res_lines, serial = _peptide_residue_lines(serial, "ALA", "A", 1, (0.0, 0.0, 4.5))
    poly_lines.extend(res_lines)
    res_lines, serial = _peptide_residue_lines(serial, "GLY", "U", 1, (30.0, 0.0, 0.0))
    poly_lines.extend(res_lines)
    poly_pdb = tmp_path / "unassigned_poly_none.pdb"
    poly_pdb.write_text("".join(poly_lines) + "END\n")
    poly_ok = prepare_complex(
        ComplexSpec(
            structure_path=poly_pdb,
            paratope_chains=("H",),
            antigen_chains=("A",),
            crop_mode="none",
        ),
        hetatm_policy=HetatmPolicy.PRESERVE,
    )
    assert set(poly_ok.atom_array.chain_id.tolist()) == {"H", "A", "U"}
    assert poly_ok.paratope_block_indices == frozenset({0})
    assert poly_ok.antigen_block_indices == frozenset({1})


def test_orphaned_separate_chain_glycan_dropped_when_incomplete_host_asn_stripped(
    tmp_path: Path,
) -> None:
    lines: list[str] = []
    serial = 1

    # Paratope H:1..2
    res_lines, serial = _peptide_residue_lines(serial, "TYR", "H", 1, (0.0, 0.0, 0.0))
    lines.extend(res_lines)
    res_lines, serial = _peptide_residue_lines(serial, "GLY", "H", 2, (3.8, 0.0, 0.0))
    lines.extend(res_lines)

    # Antigen A:1 (complete), A:2 (ASN missing mainchain C atom!), A:3 (complete)
    res_lines, serial = _peptide_residue_lines(serial, "ALA", "A", 1, (0.0, 0.0, 4.5))
    lines.extend(res_lines)
    lines.append(_pdb_line(serial, "N", "ASN", "A", 2, (2.6, 0.0, 4.5), element="N"))
    serial += 1
    lines.append(_pdb_line(serial, "CA", "ASN", "A", 2, (3.8, 0.0, 4.5), element="C"))
    serial += 1
    lines.append(_pdb_line(serial, "ND2", "ASN", "A", 2, (3.8, 0.0, 6.0), element="N"))
    serial += 1
    res_lines, serial = _peptide_residue_lines(serial, "VAL", "A", 3, (7.6, 0.0, 4.5))
    lines.extend(res_lines)

    # Separate-chain glycan D:1(NAG) -> D:2(NAG) bonded to incomplete A:2:ND2
    lines.append(_pdb_line(serial, "C1", "NAG", "D", 1, (3.8, 0.0, 7.45), element="C", hetero=True))
    serial += 1
    lines.append(_pdb_line(serial, "O4", "NAG", "D", 1, (3.8, 0.0, 9.00), element="O", hetero=True))
    serial += 1
    lines.append(_pdb_line(serial, "C1", "NAG", "D", 2, (3.8, 0.0, 10.44), element="C", hetero=True))
    serial += 1

    pdb_path = tmp_path / "orphaned_glycan.pdb"
    pdb_path.write_text("".join(lines) + "END\n")

    prepared = prepare_complex(
        ComplexSpec(
            structure_path=pdb_path,
            paratope_chains=("H",),
            antigen_chains=("A",),
            crop_mode="chains",
        ),
        hetatm_policy=HetatmPolicy.PRESERVE,
    )
    assert prepared.block_types == ("TYR", "GLY", "ALA", "VAL")
    assert "D" not in set(prepared.atom_array.chain_id.tolist())
    assert prepared.paratope_block_indices == frozenset({0, 1})
    assert prepared.antigen_block_indices == frozenset({2, 3})
    assert prepared.covalent_links == ()
    assert any("missing required mainchain atoms" in w for w in prepared.warnings)


def test_prepare_complex_strips_unrecognized_polymer_and_superimposed_hetatms(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lines: list[str] = []
    serial = 1
    res_lines, serial = _peptide_residue_lines(serial, "TYR", "H", 1, (0.0, 0.0, 0.0))
    lines.extend(res_lines)
    res_lines, serial = _peptide_residue_lines(serial, "ALA", "A", 1, (0.0, 0.0, 4.5))
    lines.extend(res_lines)
    # Unrecognized polymer residue UNK (hetero=False, like 4NKQ) -> stripped with warning.
    res_lines, serial = _peptide_residue_lines(serial, "UNK", "A", 2, (3.8, 0.0, 4.5))
    lines.extend(res_lines)
    res_lines, serial = _peptide_residue_lines(serial, "GLY", "A", 3, (7.6, 0.0, 4.5))
    lines.extend(res_lines)

    # First GLC at A:401, superimposed duplicate conformer GLC at A:499 shifted 0.5 A,
    # plus a distinct non-overlapping GLC at A:500 8.0 A away.
    glc_rel = [
        ("C1", (0.0, 0.0, 0.0), "C"),
        ("C2", (1.5, 0.0, 0.0), "C"),
        ("O5", (0.0, 1.4, 0.0), "O"),
    ]
    for aname, (dx, dy, dz), elem in glc_rel:
        lines.append(
            _pdb_line(serial, aname, "GLC", "A", 401, (15.0 + dx, dy, dz), element=elem, hetero=True)
        )
        serial += 1
    for aname, (dx, dy, dz), elem in glc_rel:
        lines.append(
            _pdb_line(serial, aname, "GLC", "A", 499, (15.5 + dx, dy, dz), element=elem, hetero=True)
        )
        serial += 1
    for aname, (dx, dy, dz), elem in glc_rel:
        lines.append(
            _pdb_line(serial, aname, "GLC", "A", 500, (23.0 + dx, dy, dz), element=elem, hetero=True)
        )
        serial += 1

    pdb_path = tmp_path / "unk_and_overlap_hetatm.pdb"
    pdb_path.write_text("".join(lines) + "END\n")

    def _fail_if_called(*args, **kwargs):
        raise AssertionError("_min_pairwise_distance should not be called under HetatmPolicy.PRESERVE")

    monkeypatch.setattr(prep_module, "_min_pairwise_distance", _fail_if_called)

    prepared = prepare_complex(
        ComplexSpec(structure_path=pdb_path, paratope_chains=("H",), antigen_chains=("A",)),
        hetatm_policy=HetatmPolicy.PRESERVE,
    )
    assert prepared.block_types == ("TYR", "ALA", "GLY", "GLC", "GLC")
    assert prepared.numbering_map.residue_ids == (
        ResidueId("H", 1),
        ResidueId("A", 1),
        ResidueId("A", 3),
        ResidueId("A", 401),
        ResidueId("A", 500),
    )
    assert any("unrecognized polymer block" in w for w in prepared.warnings)
    assert any("superimposed duplicate HETATM" in w for w in prepared.warnings)


def test_prepare_complex_enforces_greedy_disulfide_and_glycosidic_exclusivity(
    tmp_path: Path,
) -> None:
    lines: list[str] = []
    serial = 1
    res_lines, serial = _peptide_residue_lines(serial, "TYR", "H", 1, (0.0, 0.0, 0.0))
    lines.extend(res_lines)

    # Four CYS residues mimicking 3BT1_A_U:
    # d(A:17, A:45) = 2.04 A, d(A:3, A:24) = 2.05 A, cross-distance d(A:3, A:17) = 2.11 A (<= 2.3 A).
    # Greedy shortest-distance 1-to-1 pairing must yield exactly (A:3--A:24) and (A:17--A:45).
    cys_sg_coords = [
        (3, (0.0, 0.0, 10.0), (0.0, 0.0, 8.0)),
        (17, (0.9, 1.91, 10.0), (0.9, 1.91, 12.0)),
        (24, (2.05, 0.0, 10.0), (4.0, 0.0, 10.0)),
        (45, (0.9, 3.95, 10.0), (0.9, 6.0, 10.0)),
    ]
    for resseq, sg_xyz, ca_xyz in cys_sg_coords:
        res_lines, serial = _peptide_residue_lines(
            serial, "CYS", "A", resseq, ca_xyz, extra_atoms=[("SG", sg_xyz, "S")]
        )
        lines.extend(res_lines)

    # Stretched X-ray ASN:ND2 - NAG:C1 bond at 2.05 A (<= 2.15 A) plus a farther decoy NAG at 2.12 A
    # sharing the same ASN:ND2 donor; greedy 1-to-1 exclusivity must link only the closer A:301.
    res_lines, serial = _peptide_residue_lines(
        serial, "ASN", "A", 50, (20.0, 0.0, 10.0), extra_atoms=[("ND2", (20.0, 2.0, 10.0), "N")]
    )
    lines.extend(res_lines)
    lines.append(
        _pdb_line(serial, "C1", "NAG", "A", 301, (20.0, 4.05, 10.0), element="C", hetero=True)
    )
    serial += 1
    lines.append(
        _pdb_line(serial, "C1", "NAG", "A", 302, (22.12, 2.0, 10.0), element="C", hetero=True)
    )
    serial += 1

    pdb_path = tmp_path / "greedy_links.pdb"
    pdb_path.write_text("".join(lines) + "END\n")

    prepared = prepare_complex(
        ComplexSpec(structure_path=pdb_path, paratope_chains=("H",), antigen_chains=("A",)),
        hetatm_policy=HetatmPolicy.PRESERVE,
    )
    idx_3 = prepared.numbering_map.to_index(ResidueId("A", 3))
    idx_17 = prepared.numbering_map.to_index(ResidueId("A", 17))
    idx_24 = prepared.numbering_map.to_index(ResidueId("A", 24))
    idx_45 = prepared.numbering_map.to_index(ResidueId("A", 45))
    idx_asn = prepared.numbering_map.to_index(ResidueId("A", 50))
    idx_nag1 = prepared.numbering_map.to_index(ResidueId("A", 301))

    dslf_links = [lk for lk in prepared.covalent_links if lk.link_type == "disulfide"]
    glyco_links = [lk for lk in prepared.covalent_links if lk.link_type == "glycosidic"]

    assert dslf_links == [
        CovalentLink(block_a=idx_3, atom_a="SG", block_b=idx_24, atom_b="SG", link_type="disulfide"),
        CovalentLink(block_a=idx_17, atom_a="SG", block_b=idx_45, atom_b="SG", link_type="disulfide"),
    ]
    assert glyco_links == [
        CovalentLink(
            block_a=idx_asn,
            atom_a="ND2",
            block_b=idx_nag1,
            atom_b="C1",
            link_type="glycosidic",
        )
    ]


def _full_nag_lines(
    serial_start: int,
    chain: str,
    resseq: int,
    origin: tuple[float, float, float],
    *,
    include_o1: bool = False,
) -> tuple[list[str], int]:
    """Emit all 14 core heavy atoms of a NAG block (optionally plus O1) around ``origin`` (C1)."""
    ox, oy, oz = origin
    rel = [
        ("C1", (0.0, 0.0, 0.0), "C"),
        ("C2", (1.5, 0.0, 0.0), "C"),
        ("C3", (2.0, 1.4, 0.0), "C"),
        ("C4", (1.0, 2.4, 0.0), "C"),
        ("C5", (-0.4, 2.0, 0.0), "C"),
        ("O5", (-0.8, 0.7, 0.0), "O"),
        ("C6", (-1.4, 3.0, 0.5), "C"),
        ("O6", (-2.6, 2.5, 1.0), "O"),
        ("N2", (2.1, -0.9, 0.9), "N"),
        ("C7", (3.2, -1.6, 0.6), "C"),
        ("O7", (3.8, -1.5, -0.5), "O"),
        ("C8", (3.7, -2.5, 1.7), "C"),
        ("O3", (3.3, 1.7, 0.3), "O"),
        ("O4", (1.4, 3.7, -0.4), "O"),
    ]
    if include_o1:
        rel.append(("O1", (-0.6, -1.2, 0.0), "O"))
    lines: list[str] = []
    serial = serial_start
    for aname, (dx, dy, dz), elem in rel:
        lines.append(
            _pdb_line(
                serial,
                aname,
                "NAG",
                chain,
                resseq,
                (ox + dx, oy + dy, oz + dz),
                element=elem,
                hetero=True,
            )
        )
        serial += 1
    return lines, serial


def _full_glc_lines(
    serial_start: int,
    chain: str,
    resseq: int,
    origin: tuple[float, float, float],
    *,
    include_o1: bool = True,
) -> tuple[list[str], int]:
    """Emit all core heavy atoms of a GLC block (plus optional reducing O1) around ``origin``."""
    ox, oy, oz = origin
    rel = [
        ("C1", (0.0, 0.0, 0.0), "C"),
        ("C2", (1.5, 0.0, 0.0), "C"),
        ("C3", (2.0, 1.4, 0.0), "C"),
        ("C4", (1.0, 2.4, 0.0), "C"),
        ("C5", (-0.4, 2.0, 0.0), "C"),
        ("O5", (-0.8, 0.7, 0.0), "O"),
        ("C6", (-1.4, 3.0, 0.5), "C"),
        ("O6", (-2.6, 2.5, 1.0), "O"),
        ("O2", (2.1, -0.9, 0.9), "O"),
        ("O3", (3.3, 1.7, 0.3), "O"),
        ("O4", (1.4, 3.7, -0.4), "O"),
    ]
    if include_o1:
        rel.append(("O1", (-0.6, -1.2, 0.0), "O"))
    lines: list[str] = []
    serial = serial_start
    for aname, (dx, dy, dz), elem in rel:
        lines.append(
            _pdb_line(
                serial,
                aname,
                "GLC",
                chain,
                resseq,
                (ox + dx, oy + dy, oz + dz),
                element=elem,
                hetero=True,
            )
        )
        serial += 1
    return lines, serial


def test_prepare_complex_preserve_glycans_retains_valid_glycans_and_strips_other_hetatms(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from boundry.ensembles._glycam import validate_openmm_nonpolymers

    lines: list[str] = []
    serial = 1
    # Paratope H:1..2
    res_lines, serial = _peptide_residue_lines(serial, "TYR", "H", 1, (0.0, 0.0, 0.0))
    lines.extend(res_lines)
    res_lines, serial = _peptide_residue_lines(serial, "ALA", "H", 2, (3.8, 0.0, 0.0))
    lines.extend(res_lines)

    # Antigen A:9..11 with glycosylated ASN at A:10 (length >= 2 peptide for GLYCAM)
    res_lines, serial = _peptide_residue_lines(serial, "ALA", "A", 9, (0.0, 0.0, 6.0))
    lines.extend(res_lines)
    res_lines, serial = _peptide_residue_lines(
        serial,
        "ASN",
        "A",
        10,
        (3.8, 0.0, 6.0),
        extra_atoms=[("ND2", (3.8, 1.8, 6.0), "N")],
    )
    lines.extend(res_lines)
    res_lines, serial = _peptide_residue_lines(serial, "GLY", "A", 11, (7.6, 0.0, 6.0))
    lines.extend(res_lines)

    # 1) Intact ASN-linked NAG at A:301 (C1 1.45 A from A:10 ND2)
    nag_lines, serial = _full_nag_lines(serial, "A", 301, (3.8, 3.25, 6.0), include_o1=False)
    lines.extend(nag_lines)
    # 2) Intact free reducing GLC at A:302 (with O1) far from ASN
    glc_lines, serial = _full_glc_lines(serial, "A", 302, (15.0, 10.0, 6.0), include_o1=True)
    lines.extend(glc_lines)
    # 3) Non-glycan HETATMs: interface ZN, SO4, and organic cofactor 0Z6
    lines.append(_pdb_line(serial, "ZN", "ZN", "A", 401, (2.0, 0.0, 3.0), element="ZN", hetero=True))
    serial += 1
    lines.append(_pdb_line(serial, "S", "SO4", "A", 402, (6.0, 0.0, 3.0), element="S", hetero=True))
    serial += 1
    lines.append(_pdb_line(serial, "C1", "0Z6", "H", 403, (-2.0, 0.0, 3.0), element="C", hetero=True))
    serial += 1

    pdb_path = tmp_path / "mixed_preserve_glycans.pdb"
    pdb_path.write_text("".join(lines) + "END\n")

    def _fail_if_called(*args, **kwargs):
        raise AssertionError(
            "_min_pairwise_distance should not be called under HetatmPolicy.PRESERVE_GLYCANS"
        )

    monkeypatch.setattr(prep_module, "_min_pairwise_distance", _fail_if_called)

    prepared = prepare_complex(
        ComplexSpec(structure_path=pdb_path, paratope_chains=("H",), antigen_chains=("A",)),
        hetatm_policy=HetatmPolicy.PRESERVE_GLYCANS,
    )
    assert prepared.block_types == ("TYR", "ALA", "ALA", "ASN", "GLY", "NAG", "GLC")
    assert any("non-glycan HETATM" in w and "ZN" in w and "SO4" in w and "0Z6" in w for w in prepared.warnings)
    assert not any("severed or incomplete glycan" in w for w in prepared.warnings)
    assert CovalentLink(3, "ND2", 5, "C1", "glycosidic") in prepared.covalent_links
    validate_openmm_nonpolymers(prepared)


def test_prepare_complex_preserve_glycans_strips_severed_and_truncated_glycan_stubs(
    tmp_path: Path,
) -> None:
    from boundry.ensembles._glycam import validate_openmm_nonpolymers

    lines: list[str] = []
    serial = 1
    res_lines, serial = _peptide_residue_lines(serial, "TYR", "H", 1, (0.0, 0.0, 0.0))
    lines.extend(res_lines)
    res_lines, serial = _peptide_residue_lines(serial, "ALA", "A", 9, (0.0, 0.0, 6.0))
    lines.extend(res_lines)
    res_lines, serial = _peptide_residue_lines(
        serial,
        "ASN",
        "A",
        10,
        (3.8, 0.0, 6.0),
        extra_atoms=[("ND2", (3.8, 1.8, 6.0), "N")],
    )
    lines.extend(res_lines)
    res_lines, serial = _peptide_residue_lines(serial, "GLY", "A", 11, (7.6, 0.0, 6.0))
    lines.extend(res_lines)

    # 1) Severed unlinked NAG missing O1 (4NKQ pattern)
    sev_lines, serial = _full_nag_lines(serial, "A", 301, (20.0, 0.0, 6.0), include_o1=False)
    lines.extend(sev_lines)
    # 2) Truncated 2-atom NAG linked to A:10 ND2 (1S78 pattern) with a child NAG attached to its O4
    lines.append(_pdb_line(serial, "C1", "NAG", "A", 302, (3.8, 3.25, 6.0), element="C", hetero=True))
    serial += 1
    lines.append(_pdb_line(serial, "O4", "NAG", "A", 302, (3.8, 5.2, 6.0), element="O", hetero=True))
    serial += 1
    # Child NAG linked to truncated A:302 O4 (C1 1.45 A from O4, no O1) -> cascades drop!
    child_lines, serial = _full_nag_lines(serial, "A", 303, (3.8, 6.65, 6.0), include_o1=False)
    lines.extend(child_lines)

    pdb_path = tmp_path / "severed_truncated_glycans.pdb"
    pdb_path.write_text("".join(lines) + "END\n")

    prepared = prepare_complex(
        ComplexSpec(structure_path=pdb_path, paratope_chains=("H",), antigen_chains=("A",)),
        hetatm_policy=HetatmPolicy.PRESERVE_GLYCANS,
    )
    assert prepared.block_types == ("TYR", "ALA", "ASN", "GLY")
    assert any(
        "severed or incomplete glycan" in w and "A:301" in w and "A:302" in w and "A:303" in w
        for w in prepared.warnings
    )
    validate_openmm_nonpolymers(prepared)


def test_prepare_complex_preserve_glycans_crop_mode_none_partition_rules(tmp_path: Path) -> None:
    lines: list[str] = []
    serial = 1
    res_lines, serial = _peptide_residue_lines(serial, "TYR", "H", 1, (0.0, 0.0, 0.0))
    lines.extend(res_lines)
    res_lines, serial = _peptide_residue_lines(serial, "ALA", "A", 9, (0.0, 0.0, 6.0))
    lines.extend(res_lines)
    res_lines, serial = _peptide_residue_lines(
        serial,
        "ASN",
        "A",
        10,
        (3.8, 0.0, 6.0),
        extra_atoms=[("ND2", (3.8, 1.8, 6.0), "N")],
    )
    lines.extend(res_lines)
    # Separate-chain N-glycan on chain G linked to A:10 ND2 (inherits antigen)
    nag_lines, serial = _full_nag_lines(serial, "G", 501, (3.8, 3.25, 6.0), include_o1=False)
    lines.extend(nag_lines)
    # Unpartitioned SO4 on chain X (stripped by preserve_glycans -> must NOT error under crop_mode="none")
    lines.append(_pdb_line(serial, "S", "SO4", "X", 701, (20.0, 0.0, 0.0), element="S", hetero=True))
    serial += 1

    ok_pdb = tmp_path / "crop_none_ok.pdb"
    ok_pdb.write_text("".join(lines) + "END\n")
    prepared = prepare_complex(
        ComplexSpec(
            structure_path=ok_pdb,
            paratope_chains=("H",),
            antigen_chains=("A",),
            crop_mode="none",
        ),
        hetatm_policy=HetatmPolicy.PRESERVE_GLYCANS,
    )
    assert prepared.block_types == ("TYR", "ALA", "ASN", "NAG")
    idx_nag = prepared.numbering_map.to_index(ResidueId("G", 501))
    assert idx_nag in prepared.antigen_block_indices

    # Adding an unanchored free reducing GLC on unpartitioned chain X must raise ValidationError.
    glc_lines, serial = _full_glc_lines(serial, "X", 702, (30.0, 0.0, 0.0), include_o1=True)
    bad_pdb = tmp_path / "crop_none_unpart_glc.pdb"
    bad_pdb.write_text("".join([*lines, *glc_lines]) + "END\n")
    with pytest.raises(ValidationError, match="preserve_glycans"):
        prepare_complex(
            ComplexSpec(
                structure_path=bad_pdb,
                paratope_chains=("H",),
                antigen_chains=("A",),
                crop_mode="none",
            ),
            hetatm_policy=HetatmPolicy.PRESERVE_GLYCANS,
        )


def test_warn_transition_metal_contact_mutations(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from boundry.core.prep import warn_transition_metal_contact_mutations
    from boundry.workflows.score import check_mutations

    lines: list[str] = []
    serial = 1
    res_lines, serial = _peptide_residue_lines(
        serial,
        "ASP",
        "H",
        100,
        (0.0, 0.0, 0.0),
        extra_atoms=[("OD1", (0.0, 2.0, 0.0), "O")],
    )
    lines.extend(res_lines)
    res_lines, serial = _peptide_residue_lines(serial, "ALA", "H", 101, (3.8, 0.0, 0.0))
    lines.extend(res_lines)
    res_lines, serial = _peptide_residue_lines(serial, "VAL", "A", 1, (2.0, 0.0, 4.0))
    lines.extend(res_lines)
    # ZN ion 2.1 A from H:100 OD1 (and > 4.6 A from H:101)
    lines.append(_pdb_line(serial, "ZN", "ZN", "A", 501, (0.0, 4.1, 0.0), element="ZN", hetero=True))
    serial += 1

    pdb_path = tmp_path / "zn_first_shell.pdb"
    pdb_path.write_text("".join(lines) + "END\n")
    spec = ComplexSpec(structure_path=pdb_path, paratope_chains=("H",), antigen_chains=("A",))

    prep_pres = prepare_complex(spec, hetatm_policy=HetatmPolicy.PRESERVE)
    with caplog.at_level(logging.WARNING, logger="boundry.core.prep"):
        near_warns = warn_transition_metal_contact_mutations(
            prep_pres, [parse_mutation_set("H:D100A")]
        )
    assert len(near_warns) == 1
    assert "H:100" in near_warns[0]
    assert "A:501 (ZN)" in near_warns[0]
    assert "--hetatm-policy preserve_glycans" in near_warns[0]

    # Distal mutation > 2.6 A away emits no transition-metal warning
    assert warn_transition_metal_contact_mutations(prep_pres, [parse_mutation_set("H:A101W")]) == ()

    # check_mutations surfaces the warning under PRESERVE, and strips ZN with no metal warning under PRESERVE_GLYCANS
    rep_pres = check_mutations(
        spec,
        ["H:D100A"],
        mode="fast",
        hetatm_policy=HetatmPolicy.PRESERVE,
        device="cpu",
    )
    assert any("transition-metal ion" in w and "A:501 (ZN)" in w for w in rep_pres.warnings)

    rep_gly = check_mutations(
        spec,
        ["H:D100A"],
        mode="fast",
        hetatm_policy=HetatmPolicy.PRESERVE_GLYCANS,
        device="cpu",
    )
    assert not any("transition-metal ion" in w for w in rep_gly.warnings)






