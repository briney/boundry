from __future__ import annotations

import http.client
import io
import math
import tarfile
from pathlib import Path
from typing import Any, Self, cast

import pytest

from boundry.benchmarks.skempi import (
    R_KCAL_MOL_K,
    BenchmarkEntry,
    compute_delta_sidechain_volume,
    fetch_benchmark_data,
    load_benchmark_entries,
    parse_skempi_mutation,
    parse_skempi_mutation_set,
    resolve_benchmark_data_dir,
)
from boundry.core.errors import RuntimeEnvironmentError, ValidationError
from boundry.core.types import Mutation, ResidueId

_MINIMAL_PDB_TEXT = (
    "ATOM      1  CA  TYR H 100A      0.000   0.000   0.000  1.00  0.00           C  \n"
    "ATOM      2  CA  ALA A  50       5.000   0.000   0.000  1.00  0.00           C  \n"
    "END\n"
)


def _make_tgz_bytes(members: list[tuple[str, bytes, bytes | None, str]]) -> bytes:
    """Build an in-memory .tar.gz archive from (name, data, type_override, linkname) tuples."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, data, type_override, linkname in members:
            info = tarfile.TarInfo(name=name)
            if type_override is not None:
                info.type = type_override
                info.linkname = linkname
                info.size = 0
                tf.addfile(info)
            else:
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def test_parse_skempi_mutation_preserves_case_sensitive_insertion_codes_and_multimutants():
    assert parse_skempi_mutation("YB50W") == Mutation(ResidueId("B", 50, ""), "TYR", "TRP")
    assert parse_skempi_mutation("YA-2W") == Mutation(ResidueId("A", -2, ""), "TYR", "TRP")
    assert parse_skempi_mutation("YA-12aW") == Mutation(ResidueId("A", -12, "a"), "TYR", "TRP")
    assert parse_skempi_mutation("B:Y50W") == Mutation(ResidueId("B", 50, ""), "TYR", "TRP")
    assert parse_skempi_mutation("H:Y100aW") == Mutation(ResidueId("H", 100, "a"), "TYR", "TRP")

    multi = parse_skempi_mutation_set("RA100aA,HB100AW")
    assert multi.mutations == (
        Mutation(ResidueId("A", 100, "a"), "ARG", "ALA"),
        Mutation(ResidueId("B", 100, "A"), "HIS", "TRP"),
    )

    same_pos_diff_case = parse_skempi_mutation_set("RA100aA,RA100AW")
    assert same_pos_diff_case.mutations[0].residue_id.icode == "a"
    assert same_pos_diff_case.mutations[1].residue_id.icode == "A"
    assert same_pos_diff_case.mutations[0].residue_id != same_pos_diff_case.mutations[1].residue_id

    for bad_token in ["", "YB", "YBW", "XB50W", "YB50X", "YB50ABW", "B:Y50", "1B50W"]:
        with pytest.raises(ValidationError):
            parse_skempi_mutation(bad_token)

    for bad_set in ["", "   ", "RA100aA,", "RA100aA,RA100aW", "B:Y50W,B:Y50F"]:
        with pytest.raises(ValidationError):
            parse_skempi_mutation_set(bad_set)


def test_load_skempi_temperature_ddg_replicate_mean_and_censored_exclusion(tmp_path: Path):
    pdbs_dir = tmp_path / "pdbs"
    pdbs_dir.mkdir(parents=True)
    (pdbs_dir / "1CSE.pdb").write_text(_MINIMAL_PDB_TEXT, encoding="utf-8")

    # Include differing Mutation(s)_cleaned so we verify Mutation(s)_PDB is preferred.
    rows = [
        "#Pdb;Mutation(s)_PDB;Mutation(s)_cleaned;iMutation_Location(s);Hold_out_type;Hold_out_proteins;Affinity_mut_parsed;Affinity_mut (M);Affinity_wt_parsed;Affinity_wt (M);Temperature;Protein 1;Protein 2",
        "1CSE_E_I;LI45A;LI999A;COR;Pr/PI;;2e-8;2.0e-8;1e-9;1.0e-9;298(assumed);Subtilisin;Eglin c",
        "1CSE_E_I;LI45A;LI999A;COR;Pr/PI;;8e-8;8.0e-8;1e-9;1.0e-9;310;Subtilisin;Eglin c",
        "1CSE_E_I;LI45A;LI999A;COR;Pr/PI;;1e-4;>1e-4;1e-9;1.0e-9;298(assumed);Subtilisin;Eglin c",
        "1CSE_E_I;KI46A;KI998A;RIM;Pr/PI;;1e-4;>1e-4;1e-9;1.0e-9;298(assumed);Subtilisin;Eglin c",
        "1CSE_E_I;YI47F;YI997F;RIM;Pr/PI;;1e-9;1.0e-9;1e-4;>1e-4;298;Subtilisin;Eglin c",
    ]
    (tmp_path / "skempi_v2.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    expected_ddg_1 = R_KCAL_MOL_K * 298.0 * math.log(2e-8 / 1e-9)
    expected_ddg_2 = R_KCAL_MOL_K * 310.0 * math.log(8e-8 / 1e-9)
    expected_mean = (expected_ddg_1 + expected_ddg_2) / 2.0
    expected_std = math.sqrt((expected_ddg_1 - expected_mean) ** 2 + (expected_ddg_2 - expected_mean) ** 2)

    uncensored = load_benchmark_entries(tmp_path, split="skempi_all", include_censored=False)
    assert len(uncensored) == 1
    entry = uncensored[0]
    assert isinstance(entry, BenchmarkEntry)
    assert entry.pdb_id == "1CSE"
    assert entry.structure_path == pdbs_dir / "1CSE.pdb"
    assert entry.mutation_set.mutations == (Mutation(ResidueId("I", 45, ""), "LEU", "ALA"),)
    assert entry.replicate_count == 2
    assert entry.ddg_exp == pytest.approx(expected_mean, rel=1e-12)
    assert entry.replicate_std == pytest.approx(expected_std, rel=1e-12)
    assert entry.temperature_kelvin == pytest.approx((298.0 + 310.0) / 2.0)
    assert entry.is_censored is False
    assert entry.censor_direction is None

    with_censored = load_benchmark_entries(tmp_path, split="skempi_all", include_censored=True)
    assert len(with_censored) == 3
    by_resseq = {e.mutation_set.mutations[0].residue_id.resseq: e for e in with_censored}
    assert by_resseq[45].is_censored is False
    assert by_resseq[45].replicate_count == 2
    assert by_resseq[45].ddg_exp == pytest.approx(expected_mean, rel=1e-12)
    assert by_resseq[46].is_censored is True
    assert by_resseq[46].censor_direction == "gt"
    assert by_resseq[47].is_censored is True
    assert by_resseq[47].censor_direction == "lt"


def test_load_ab_ag_deduplicates_ab_bind_separates_homology_and_orients_antibody_chains(
    tmp_path: Path,
):
    pdbs_dir = tmp_path / "pdbs"
    pdbs_dir.mkdir(parents=True)
    for pdb_name in ("1ABC", "1DEF", "1GHI", "hm_1XYZ"):
        (pdbs_dir / f"{pdb_name}.pdb").write_text(_MINIMAL_PDB_TEXT, encoding="utf-8")

    # 1ABC_X_HL has antibody on Partner 2 ("Anti-X Fab antibody")
    # 1DEF_A_B is non-antibody (Pr/PI)
    skempi_rows = [
        "#Pdb;Mutation(s)_PDB;Mutation(s)_cleaned;Hold_out_type;Hold_out_proteins;Affinity_mut (M);Affinity_wt (M);Temperature;Protein 1;Protein 2",
        "1ABC_X_HL;YH100AW;YH100AW;AB/AG;;1e-9;1e-8;298;Target receptor X;Anti-X Fab antibody",
        "1DEF_A_B;KA10A;KA10A;Pr/PI;;1e-7;1e-9;298;Trypsin;BPTI",
    ]
    (tmp_path / "skempi_v2.csv").write_text("\n".join(skempi_rows) + "\n", encoding="utf-8")

    ab_bind_rows = [
        '#PDB,"Partners(A/B)",Mutation,"ddG(kcal/mol)","Protein 1","Protein 2"',
        '1abc,HL/X,"H:Y100AW",-1.36,"Anti-X Fab","Target receptor X"',
        '1GHI,A/HL,"H:S50A",-0.80,"Target GHI","Anti-GHI IgG"',
        'hm_1XYZ,HL/A,"H:N31A",1.50,"Model Fab","Target XYZ"',
    ]
    (tmp_path / "ab_bind.csv").write_text("\n".join(ab_bind_rows) + "\n", encoding="utf-8")

    ab_ag = load_benchmark_entries(tmp_path, split="ab_ag")
    assert len(ab_ag) == 2
    by_pdb = {e.pdb_id.upper(): e for e in ab_ag}
    assert set(by_pdb) == {"1ABC", "1GHI"}

    e_1abc = by_pdb["1ABC"]
    assert e_1abc.source_dataset == "skempi_v2"
    assert e_1abc.paratope_chains == ("H", "L")
    assert e_1abc.antigen_chains == ("X",)
    assert e_1abc.is_antibody is True
    assert e_1abc.is_homology_model is False

    e_1ghi = by_pdb["1GHI"]
    assert e_1ghi.source_dataset == "ab_bind"
    assert e_1ghi.paratope_chains == ("H", "L")
    assert e_1ghi.antigen_chains == ("A",)
    assert e_1ghi.is_antibody is True
    assert e_1ghi.is_homology_model is False
    assert e_1ghi.ddg_exp == pytest.approx(-0.80)

    homology = load_benchmark_entries(tmp_path, split="ab_bind_homology")
    assert len(homology) == 1
    hm = homology[0]
    assert hm.pdb_id == "hm_1XYZ"
    assert hm.source_dataset == "ab_bind"
    assert hm.is_homology_model is True
    assert hm.is_antibody is True
    assert hm.paratope_chains == ("H", "L")
    assert hm.antigen_chains == ("A",)

    skempi_all = load_benchmark_entries(tmp_path, split="skempi_all")
    assert {e.pdb_id for e in skempi_all} == {"1ABC", "1DEF"}
    skempi_by_pdb = {e.pdb_id: e for e in skempi_all}
    assert skempi_by_pdb["1ABC"].is_antibody is True
    assert skempi_by_pdb["1DEF"].is_antibody is False


def test_transitive_hold_out_proteins_union_find_clustering_and_stratifications(tmp_path: Path):
    pdbs_dir = tmp_path / "pdbs"
    pdbs_dir.mkdir(parents=True)
    for pdb_name in ("2AAA", "2BBB", "2CCC", "2DDD"):
        (pdbs_dir / f"{pdb_name}.pdb").write_text(_MINIMAL_PDB_TEXT, encoding="utf-8")

    # Transitive chain: 2AAA -> 2BBB -> 2CCC; 2DDD is isolated.
    # Also test A->W (small->large), W->A (large->small), double mutant, and ddg_exp <= -1.0.
    kd_wt = 1e-8
    kd_improving = kd_wt * math.exp(-1.1 / (R_KCAL_MOL_K * 298.0))
    kd_neutral = kd_wt * math.exp(-0.5 / (R_KCAL_MOL_K * 298.0))

    rows = [
        "#Pdb;Mutation(s)_PDB;Hold_out_type;Hold_out_proteins;Affinity_mut (M);Affinity_wt (M);Temperature;Protein 1;Protein 2",
        f"2AAA_H_A;AH10W;AB/AG;2BBB_H_A;{kd_improving:.12e};{kd_wt:.12e};298;Fab A;Ag A",
        f"2BBB_H_A;WH11A;AB/AG;2CCC_H_A;{kd_neutral:.12e};{kd_wt:.12e};298;Fab B;Ag B",
        f"2CCC_H_A;GH12Y,AH13S;AB/AG;;{kd_neutral:.12e};{kd_wt:.12e};298;Fab C;Ag C",
        f"2DDD_H_A;AH14V;AB/AG;;{kd_improving:.12e};{kd_wt:.12e};298;Fab D;Ag D",
    ]
    (tmp_path / "skempi_v2.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    entries = load_benchmark_entries(tmp_path, split="ab_ag")
    assert len(entries) == 4
    by_pdb = {e.pdb_id: e for e in entries}

    assert by_pdb["2AAA"].cluster_id == by_pdb["2BBB"].cluster_id == by_pdb["2CCC"].cluster_id
    assert by_pdb["2AAA"].cluster_id == "cluster_2AAA"
    assert by_pdb["2DDD"].cluster_id == "cluster_2DDD"
    assert by_pdb["2DDD"].cluster_id != by_pdb["2AAA"].cluster_id

    # Stratification & side-chain volume checks
    e_aw = by_pdb["2AAA"]
    assert e_aw.delta_sidechain_volume_a3 == pytest.approx(227.8 - 88.6)
    assert compute_delta_sidechain_volume(e_aw.mutation_set) == pytest.approx(227.8 - 88.6)
    assert e_aw.is_small_to_large is True
    assert e_aw.is_single_point is True
    assert e_aw.is_multi_point is False
    assert e_aw.is_affinity_improving is True

    e_wa = by_pdb["2BBB"]
    assert e_wa.delta_sidechain_volume_a3 == pytest.approx(88.6 - 227.8)
    assert e_wa.is_small_to_large is False
    assert e_wa.is_single_point is True
    assert e_wa.is_multi_point is False
    assert e_wa.is_affinity_improving is False

    e_double = by_pdb["2CCC"]
    assert e_double.is_single_point is False
    assert e_double.is_multi_point is True
    assert e_double.delta_sidechain_volume_a3 > 0.0
    assert e_double.is_small_to_large is True


def test_resolve_data_dir_env_fallback_zemu_split_and_fetch_path_traversal_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv("BOUNDRY_BENCHMARK_DATA", raising=False)
    with pytest.raises(ValidationError) as missing_env_exc:
        resolve_benchmark_data_dir(None)
    assert missing_env_exc.value.error_code == "BENCHMARK_DATA_MISSING"

    nonexistent = tmp_path / "does_not_exist"
    with pytest.raises(ValidationError) as missing_dir_exc:
        resolve_benchmark_data_dir(nonexistent)
    assert missing_dir_exc.value.error_code == "BENCHMARK_DATA_MISSING"

    zemu_dir = tmp_path / "zemu_data"
    zemu_dir.mkdir()
    monkeypatch.setenv("BOUNDRY_BENCHMARK_DATA", str(zemu_dir))
    assert resolve_benchmark_data_dir(None) == zemu_dir

    with pytest.raises(ValidationError) as missing_zemu_exc:
        load_benchmark_entries(None, split="zemu")
    assert missing_zemu_exc.value.error_code == "BENCHMARK_DATA_MISSING"

    # Valid zemu.csv
    (zemu_dir / "pdbs").mkdir()
    (zemu_dir / "pdbs" / "1JTG.pdb").write_text(_MINIMAL_PDB_TEXT, encoding="utf-8")
    zemu_rows = [
        "#Pdb,Mutation(s)_PDB,ddG (kcal/mol)",
        "1JTG_A_B,YA50W,-1.25",
    ]
    (zemu_dir / "zemu.csv").write_text("\n".join(zemu_rows) + "\n", encoding="utf-8")
    zemu_entries = load_benchmark_entries(None, split="zemu")
    assert len(zemu_entries) == 1
    assert zemu_entries[0].source_dataset == "zemu"
    assert zemu_entries[0].pdb_id == "1JTG"
    assert zemu_entries[0].ddg_exp == pytest.approx(-1.25)
    assert zemu_entries[0].is_affinity_improving is True

    # Mocked atomic fetch_benchmark_data (happy path)
    csv_bytes = (
        b"#Pdb;Mutation(s)_PDB;Hold_out_type;Hold_out_proteins;Affinity_mut (M);Affinity_wt (M);Temperature;Protein 1;Protein 2\n"
        b"1ABC_H_A;YH100AW;AB/AG;;1e-9;1e-8;298;Antibody;Antigen\n"
    )
    good_tgz = _make_tgz_bytes([("PDBs/1ABC.pdb", _MINIMAL_PDB_TEXT.encode("utf-8"), None, "")])

    class _MockResponse(io.BytesIO):
        def __enter__(self) -> Self:
            return self

        def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
            self.close()

    url_map: dict[str, bytes] = {
        "https://example.test/skempi_v2.csv": csv_bytes,
        "https://example.test/SKEMPI2_PDBs.tgz": good_tgz,
    }

    def _fake_urlopen(url: str, timeout: float = 120.0) -> _MockResponse:
        return _MockResponse(url_map[url])

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)

    staged_dir = tmp_path / "staged"
    fetched = fetch_benchmark_data(
        staged_dir,
        skempi_csv_url="https://example.test/skempi_v2.csv",
        skempi_pdbs_url="https://example.test/SKEMPI2_PDBs.tgz",
    )
    assert (staged_dir / "skempi_v2.csv").is_file()
    assert (staged_dir / "pdbs" / "PDBs" / "1ABC.pdb").is_file()
    assert not list(staged_dir.glob("*.tmp"))
    assert "skempi_v2" in fetched or any(p.name == "skempi_v2.csv" for p in fetched.values())

    loaded_from_fetched = load_benchmark_entries(staged_dir, split="ab_ag")
    assert len(loaded_from_fetched) == 1
    assert loaded_from_fetched[0].structure_path == staged_dir / "pdbs" / "PDBs" / "1ABC.pdb"

    # Malicious path traversal tar archive must fail with ValidationError and leave no escaped files
    bad_tgz = _make_tgz_bytes([("../escape.pdb", _MINIMAL_PDB_TEXT.encode("utf-8"), None, "")])
    url_map["https://example.test/bad_pdbs.tgz"] = bad_tgz
    bad_stage = tmp_path / "bad_stage"
    with pytest.raises(ValidationError):
        fetch_benchmark_data(
            bad_stage,
            skempi_csv_url="https://example.test/skempi_v2.csv",
            skempi_pdbs_url="https://example.test/bad_pdbs.tgz",
        )
    assert not (tmp_path / "escape.pdb").exists()

    # Symlink, hardlink, absolute path, and device node members must all be rejected with ValidationError
    for bad_name, bad_member in (
        ("symlink", ("PDBs/link.pdb", b"", tarfile.SYMTYPE, "/etc/passwd")),
        ("hardlink", ("PDBs/hard.pdb", b"", tarfile.LNKTYPE, "PDBs/1ABC.pdb")),
        ("absolute", ("/tmp/abs_escape.pdb", _MINIMAL_PDB_TEXT.encode("utf-8"), None, "")),
        ("chardev", ("PDBs/devnull", b"", tarfile.CHRTYPE, "")),
    ):
        malicious_tgz = _make_tgz_bytes([bad_member])
        bad_url = f"https://example.test/{bad_name}_pdbs.tgz"
        url_map[bad_url] = malicious_tgz
        bad_target = tmp_path / f"stage_{bad_name}"
        with pytest.raises(ValidationError):
            fetch_benchmark_data(
                bad_target,
                skempi_csv_url="https://example.test/skempi_v2.csv",
                skempi_pdbs_url=bad_url,
            )
        assert not (bad_target / "pdbs").exists()

    # Optional zemu_csv_url and ab_bind_csv_url + invalid split check
    url_map["https://example.test/zemu.csv"] = b"#Pdb,Mutation(s)_cleaned,ddG\n1ABC_H_A,YH100AW,-1.1\n"
    url_map["https://example.test/ab_bind.csv"] = (
        b'#PDB,"Partners(A/B)",Mutation,"ddG(kcal/mol)"\n'
        b'1DEF,HL/A,"H:S50A,L:Y32A",-0.4\n'
    )
    full_stage = tmp_path / "full_stage"
    full_fetched = fetch_benchmark_data(
        full_stage,
        skempi_csv_url="https://example.test/skempi_v2.csv",
        skempi_pdbs_url="https://example.test/SKEMPI2_PDBs.tgz",
        zemu_csv_url="https://example.test/zemu.csv",
        ab_bind_csv_url="https://example.test/ab_bind.csv",
    )
    assert (full_stage / "zemu.csv").is_file()
    assert (full_stage / "ab_bind.csv").is_file()
    assert "zemu" in full_fetched and "ab_bind" in full_fetched

    zemu_fallback = load_benchmark_entries(full_stage, split="zemu")
    assert len(zemu_fallback) == 1
    assert zemu_fallback[0].mutation_set.mutations == (
        Mutation(ResidueId("H", 100, "A"), "TYR", "TRP"),
    )

    with pytest.raises(ValidationError):
        load_benchmark_entries(full_stage, split=cast(Any, "invalid_split"))


def test_ab_bind_deduplicates_reversed_multimutant_and_skips_unquantifiable_rows(
    tmp_path: Path,
):
    (tmp_path / "pdbs").mkdir()
    (tmp_path / "pdbs" / "1VFB.pdb").write_text(_MINIMAL_PDB_TEXT, encoding="utf-8")

    skempi_rows = [
        "#Pdb;Mutation(s)_PDB;Hold_out_type;Hold_out_proteins;Affinity_mut (M);Affinity_wt (M);Temperature;Protein 1;Protein 2",
        "1VFB_AB_C;YA50F,SB30A;AB/AG;;1e-8;1e-9;298;D1.3 Fv;Lysozyme",
        "1VFB_AB_C;WA92A;AB/AG;;n.b.;1e-9;298;D1.3 Fv;Lysozyme",
    ]
    (tmp_path / "skempi_v2.csv").write_text("\n".join(skempi_rows) + "\n", encoding="utf-8")

    # Reversed mutation order and boundry ':' syntax for the same 1VFB double mutant
    ab_bind_rows = [
        '#PDB,"Partners(A/B)",Mutation,"ddG(kcal/mol)"',
        '1VFB,AB/C,"B:S30A,A:Y50F",1.36',
        '1VFB,AB/C,"A:N56D",-1.10',
    ]
    (tmp_path / "ab_bind.csv").write_text("\n".join(ab_bind_rows) + "\n", encoding="utf-8")

    entries = load_benchmark_entries(tmp_path, split="ab_ag")
    assert len(entries) == 2
    assert entries[0].source_dataset == "skempi_v2"
    assert len(entries[0].mutation_set.mutations) == 2
    assert entries[1].source_dataset == "ab_bind"
    assert entries[1].mutation_set.mutations == (Mutation(ResidueId("A", 56, ""), "ASN", "ASP"),)


def test_nb_bridge_edges_null_token_kd_fallback_and_null_cluster_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    pdbs_dir = tmp_path / "pdbs"
    pdbs_dir.mkdir(parents=True)
    for pdb_name in ("3AAA", "3BBB", "3CCC", "3DDD", "3EEE"):
        (pdbs_dir / f"{pdb_name}.pdb").write_text(_MINIMAL_PDB_TEXT, encoding="utf-8")

    # 3AAA -> 3BBB (n.b. unquantifiable bridge!) -> 3CCC must share one cluster_id.
    # 3DDD & 3EEE have cluster_id="NA" / "-" and must NOT merge into a literal "NA" / "-" cluster.
    # 3DDD has Affinity_mut="NA" with valid ddG -> must fall back cleanly to ddG.
    # 3EEE has Affinity_mut="-", Affinity_wt="1e-9" with valid ddG and multiline quoted description + "Temp (K)".
    csv_text = (
        '#Pdb;Mutation(s)_PDB;Hold_out_type;Hold_out_proteins;Affinity_mut (M);Affinity_wt (M);ddG (kcal/mol);Temp (K);cluster_id;Protein 1;Protein 2\n'
        '3AAA_H_A;AH10W;AB/AG;3BBB_H_A;1e-8;1e-9;;298;;Fab A;Ag A\n'
        '3BBB_H_A;WH11A;AB/AG;3CCC_H_A;n.b.;1e-9;;298;;Fab B;Ag B\n'
        '3CCC_H_A;GH12Y;AB/AG;;2e-8;1e-9;;300;;Fab C;Ag C\n'
        '3DDD_H_A;AH14V;AB/AG;;NA;NA;-1.25;298;NA;Fab D;Ag D\n'
        '3EEE_H_A;AH15L;AB/AG;;-;1e-9;0.75;310;-;"Fab E\nLine 2";Ag E\n'
    )
    (tmp_path / "skempi_v2.csv").write_text(csv_text, encoding="utf-8")

    entries = load_benchmark_entries(tmp_path, split="ab_ag")
    by_pdb = {e.pdb_id: e for e in entries}
    assert set(by_pdb) == {"3AAA", "3CCC", "3DDD", "3EEE"}
    assert by_pdb["3AAA"].cluster_id == by_pdb["3CCC"].cluster_id == "cluster_3AAA"
    assert by_pdb["3DDD"].cluster_id == "cluster_3DDD"
    assert by_pdb["3EEE"].cluster_id == "cluster_3EEE"
    assert by_pdb["3DDD"].ddg_exp == pytest.approx(-1.25)
    assert by_pdb["3EEE"].ddg_exp == pytest.approx(0.75)
    assert by_pdb["3EEE"].temperature_kelvin == pytest.approx(310.0)

    # Also verify "Temperature (K)" header alias and HTTPException wrapping in _download_to_temp
    temp_dir = tmp_path / "temp_alias"
    (temp_dir / "pdbs").mkdir(parents=True)
    (temp_dir / "pdbs" / "3FFF.pdb").write_text(_MINIMAL_PDB_TEXT, encoding="utf-8")
    (temp_dir / "zemu.csv").write_text(
        "#Pdb,Mutation(s)_PDB,ddG (kcal/mol),Temperature (K)\n3FFF_H_A,AH10W,-0.5,305\n",
        encoding="utf-8",
    )
    zemu_entries = load_benchmark_entries(temp_dir, split="zemu")
    assert len(zemu_entries) == 1
    assert zemu_entries[0].temperature_kelvin == pytest.approx(305.0)

    def _raise_http(*_args, **_kwargs):
        raise http.client.IncompleteRead(b"truncated")

    monkeypatch.setattr("urllib.request.urlopen", _raise_http)
    with pytest.raises(RuntimeEnvironmentError):
        fetch_benchmark_data(
            tmp_path / "http_err_stage",
            skempi_csv_url="https://example.test/skempi_v2.csv",
            skempi_pdbs_url="https://example.test/SKEMPI2_PDBs.tgz",
        )


def test_source_dataset_structure_subdirs_disambiguate_shared_pdb_ids(tmp_path: Path):
    sk_dir = tmp_path / "pdbs" / "skempi_v2"
    ab_dir = tmp_path / "pdbs" / "ab_bind"
    flat_dir = tmp_path / "pdbs"
    sk_dir.mkdir(parents=True)
    ab_dir.mkdir(parents=True)

    (sk_dir / "1SHR.pdb").write_text(_MINIMAL_PDB_TEXT, encoding="utf-8")
    (ab_dir / "1SHR.pdb").write_text(_MINIMAL_PDB_TEXT, encoding="utf-8")
    (flat_dir / "1FLT.pdb").write_text(_MINIMAL_PDB_TEXT, encoding="utf-8")

    skempi_rows = [
        "#Pdb;Mutation(s)_cleaned;Hold_out_type;Hold_out_proteins;Affinity_mut (M);Affinity_wt (M);Temperature;Protein 1;Protein 2",
        "1SHR_H_A;YH100AW;AB/AG;;1e-8;1e-9;298;Fab;Antigen",
        "1FLT_H_A;YH100AF;AB/AG;;1e-8;1e-9;298;Fab;Antigen",
    ]
    (tmp_path / "skempi_v2.csv").write_text("\n".join(skempi_rows) + "\n", encoding="utf-8")

    ab_bind_rows = [
        '#PDB,"Partners(A/B)",Mutation,"ddG(kcal/mol)"',
        '1SHR,H/A,"H:Y100AG",-0.50',
    ]
    (tmp_path / "ab_bind.csv").write_text("\n".join(ab_bind_rows) + "\n", encoding="utf-8")

    entries = load_benchmark_entries(tmp_path, split="ab_ag")
    by_src_pdb = {(e.source_dataset, e.pdb_id.upper()): e for e in entries}
    assert by_src_pdb[("skempi_v2", "1SHR")].structure_path == sk_dir / "1SHR.pdb"
    assert by_src_pdb[("ab_bind", "1SHR")].structure_path == ab_dir / "1SHR.pdb"
    assert by_src_pdb[("skempi_v2", "1FLT")].structure_path == flat_dir / "1FLT.pdb"
