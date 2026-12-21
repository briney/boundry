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



