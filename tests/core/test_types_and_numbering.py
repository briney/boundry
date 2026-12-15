import json
from pathlib import Path

import biotite.structure as struc
import numpy as np
import pytest

from boundry.core.errors import (
    BoundryError,
    InterfaceChainBreakError,
    InterfaceHetatmError,
    ResidueNotFoundError,
    RuntimeEnvironmentError,
    ValidationError,
    WildTypeMismatchError,
)
from boundry.core.numbering import NumberingMap
from boundry.core.types import (
    ComplexSpec,
    CovalentLink,
    DdGResult,
    HetatmPolicy,
    Mutation,
    MutationSet,
    PreflightReport,
    ResidueId,
    parse_mutation,
    parse_mutation_set,
)


def test_parse_mutation_insertion_code_negative_resseq_and_3letter_blocks():
    assert parse_mutation("H:Y100AW") == Mutation(ResidueId("H", 100, "A"), "TYR", "TRP")
    assert parse_mutation("A:G-2A") == Mutation(ResidueId("A", -2, ""), "GLY", "ALA")
    assert parse_mutation("H:TYR100ATRP") == Mutation(ResidueId("H", 100, "A"), "TYR", "TRP")
    ms = parse_mutation_set("H:Y100AW,L:S91A")
    assert len(ms.mutations) == 2


def test_boundry_error_exposes_structured_code_hint_and_exit_code():
    err = WildTypeMismatchError("Residue H:100A is PHE, expected TYR", hint="Use H:F100AW")
    assert isinstance(err, BoundryError)
    assert err.exit_code == 3
    payload = err.to_dict()
    assert payload["error_code"] == "WILD_TYPE_MISMATCH"
    assert "H:F100AW" in payload["hint"]


def test_numbering_map_preserves_chothia_insertion_order_and_glycan_blocks(tmp_path: Path):
    # Review Focus #1: H:-1, H:100, H:100A, H:100B, H:101, plus attached NAG block
    spec = [
        ("H", -1, "", "GLU", False),
        ("H", 100, "", "ALA", False),
        ("H", 100, "A", "TYR", False),
        ("H", 100, "B", "GLY", False),
        ("H", 101, "", "ASP", False),
        ("H", 301, "", "NAG", True),
    ]
    atoms = [
        struc.Atom(
            [float(i), 0.0, 0.0],
            chain_id=ch,
            res_id=num,
            ins_code=ic,
            res_name=resn,
            atom_name="CA" if not het else "C1",
            element="C",
            hetero=het,
        )
        for i, (ch, num, ic, resn, het) in enumerate(spec)
    ]
    arr = struc.array(atoms)
    nmap = NumberingMap.from_atom_array(arr)
    assert [nmap.to_residue_id(i) for i in range(6)] == [
        ResidueId("H", -1, ""),
        ResidueId("H", 100, ""),
        ResidueId("H", 100, "A"),
        ResidueId("H", 100, "B"),
        ResidueId("H", 101, ""),
        ResidueId("H", 301, ""),
    ]
    assert nmap.block_types[5] == "NAG"
    out_pdb = tmp_path / "roundtrip.pdb"
    nmap.write_pdb(arr, arr.coord + np.array([1.5, 0.0, 0.0], dtype=np.float32), out_pdb)
    text = out_pdb.read_text()
    assert text.index("100A") < text.index("100B") < text.index(" 101 ")
    assert "NAG" in text


@pytest.mark.parametrize(
    ("exc_cls", "expected_code", "expected_exit"),
    [
        (ValidationError, "VALIDATION_ERROR", 3),
        (ResidueNotFoundError, "RESIDUE_NOT_FOUND", 3),
        (WildTypeMismatchError, "WILD_TYPE_MISMATCH", 3),
        (InterfaceHetatmError, "INTERFACE_HETATM", 3),
        (InterfaceChainBreakError, "INTERFACE_CHAIN_BREAK", 3),
        (RuntimeEnvironmentError, "RUNTIME_ENVIRONMENT_ERROR", 4),
    ],
)
def test_error_subclasses_have_deterministic_codes_and_exit_codes(
    exc_cls: type[BoundryError], expected_code: str, expected_exit: int
):
    err = exc_cls("something failed", hint="try fixing it")
    assert err.error_code == expected_code
    assert err.exit_code == expected_exit
    payload = err.to_dict()
    assert payload == {
        "error_code": expected_code,
        "message": "something failed",
        "hint": "try fixing it",
        "exit_code": expected_exit,
    }

    custom = exc_cls("custom", error_code="CUSTOM_CODE")
    assert custom.error_code == "CUSTOM_CODE"


def test_parse_mutation_variants_and_validation_errors():
    assert parse_mutation("H:y100Aw") == Mutation(ResidueId("H", 100, "A"), "TYR", "TRP")
    assert parse_mutation("H:NAG301MAN") == Mutation(ResidueId("H", 301, ""), "NAG", "MAN")
    assert parse_mutation("AB:mse42met") == Mutation(ResidueId("AB", 42, ""), "MSE", "MET")
    assert parse_mutation("H:Y-1AW") == Mutation(ResidueId("H", -1, "A"), "TYR", "TRP")
    assert parse_mutation("H:Y100ATRP") == Mutation(ResidueId("H", 100, "A"), "TYR", "TRP")

    for bad in ["", "Y100A", ":Y100A", "H:X100A", "H:Y100X", "H:Y100", "H:Y100ABCDE"]:
        with pytest.raises(ValidationError):
            parse_mutation(bad)

    for bad_set in ["", "   ", "H:Y100AW,", "H:Y100AW,H:Y100AF"]:
        with pytest.raises(ValidationError):
            parse_mutation_set(bad_set)


def test_core_types_hashability_and_json_serialization(tmp_path: Path):
    assert HetatmPolicy.STRICT == "strict"
    assert HetatmPolicy.WARN_AND_STRIP == "warn_and_strip"
    assert HetatmPolicy.PRESERVE == "preserve"

    rid = ResidueId("H", 100, "A")
    assert rid.format() == "H:100A"
    assert ResidueId("H", -2).format() == "H:-2"
    assert {rid: 1}[ResidueId("H", 100, "A")] == 1

    link = CovalentLink(block_a=0, atom_a="ND2", block_b=5, atom_b="C1", link_type="glycosidic")
    assert link.link_type == "glycosidic"

    spec = ComplexSpec(
        structure_path=tmp_path / "ab.pdb",
        paratope_chains=("H", "L"),
        antigen_chains=("A",),
    )
    assert spec.crop_mode == "chains"
    assert spec.crop_radius_angstrom is None

    ms = parse_mutation_set("H:Y100AW, L:S91A")
    assert isinstance(ms, MutationSet)
    result = DdGResult(
        mutation_set=ms,
        ddg_raw=-1.25,
        ddg_gam=-0.95,
        ddg_stability_raw=0.4,
        ddg_std=0.3,
        ddg_sem=0.1,
        ddg_median=-1.2,
        per_frame_ddg=[-1.1, -1.4],
        per_term_interface_deltas={"fa_atr": -2.0, "fa_rep": 0.75},
        per_term_stability_deltas={"fa_dun": 0.4},
    )
    ddg_payload = result.to_dict()
    assert json.loads(json.dumps(ddg_payload)) == ddg_payload

    report = PreflightReport(
        structure_path=str(tmp_path / "ab.pdb"),
        num_blocks=250,
        num_atoms=3800,
        num_mutations=19,
        num_unique_shells=1,
        recommended_max_poses_per_batch=256,
        warnings=("Stripped 12 crystallographic waters",),
    )
    report_payload = report.to_dict()
    assert json.loads(json.dumps(report_payload)) == report_payload


def test_numbering_map_lookup_errors_and_no_input_mutation(tmp_path: Path):
    atoms = [
        struc.Atom([0.0, 0.0, 0.0], chain_id="H", res_id=10, ins_code="", res_name="ALA", atom_name="N", element="N"),
        struc.Atom([1.0, 0.0, 0.0], chain_id="H", res_id=10, ins_code="", res_name="ALA", atom_name="CA", element="C"),
        struc.Atom([2.0, 0.0, 0.0], chain_id="L", res_id=10, ins_code="A", res_name="GLY", atom_name="CA", element="C"),
    ]
    arr = struc.array(atoms)
    nmap = NumberingMap.from_atom_array(arr)
    assert len(nmap) == 2
    assert nmap.to_index(ResidueId("H", 10, "")) == 0
    assert nmap.to_index(ResidueId("L", 10, "A")) == 1
    assert nmap.block_types == ("ALA", "GLY")

    with pytest.raises(ResidueNotFoundError):
        nmap.to_index(ResidueId("A", 10, ""))

    with pytest.raises(IndexError):
        nmap.to_residue_id(-1)
    with pytest.raises(IndexError):
        nmap.to_residue_id(2)

    orig_coord = arr.coord.copy()
    new_coord = arr.coord + np.array([10.0, 0.0, 0.0], dtype=np.float32)
    out_pdb = tmp_path / "shifted.pdb"
    nmap.write_pdb(arr, new_coord, out_pdb)
    np.testing.assert_allclose(arr.coord, orig_coord)
    assert "10.000" in out_pdb.read_text()
