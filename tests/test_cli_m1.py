from __future__ import annotations

import csv
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from typer.testing import CliRunner

import boundry.cli as cli_module
from boundry.cli import app

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "boundry.cli", *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_manual_emits_plain_markdown_without_ansi():
    res = _run_cli("manual")
    assert res.returncode == 0
    assert "# Boundry Manual" in res.stdout
    assert not ANSI_RE.search(res.stdout)
    assert res.stderr == ""

    res_cli = _run_cli("manual", "cli")
    assert res_cli.returncode == 0
    assert "boundry score" in res_cli.stdout
    assert not ANSI_RE.search(res_cli.stdout)

    res_schemas = _run_cli("manual", "schemas")
    assert res_schemas.returncode == 0
    assert "ddg_stability_raw" in res_schemas.stdout
    assert "fa_ljatr" in res_schemas.stdout
    assert "fa_ljrep" in res_schemas.stdout
    assert "fa_atr" not in res_schemas.stdout
    assert "PreflightReport" in res_schemas.stdout
    assert "RuntimeInfo" in res_schemas.stdout
    assert not ANSI_RE.search(res_schemas.stdout)

    bad = _run_cli("manual", "nonexistent")
    assert bad.returncode == 2
    assert res.stdout != ""
    assert bad.stdout == ""
    assert "overview" in bad.stderr
    assert "cli" in bad.stderr
    assert "schemas" in bad.stderr


def test_doctor_json_stdout_contract():
    res = _run_cli("doctor", "--device", "cpu", "--json")
    assert res.returncode == 0
    assert not ANSI_RE.search(res.stdout)
    payload = json.loads(res.stdout)
    assert payload["device"] == "cpu"
    assert payload["has_cuda"] is False
    assert isinstance(payload["has_tmol"], bool)
    assert isinstance(payload["has_openmm"], bool)

    res_human = _run_cli("doctor", "--device", "cpu")
    assert res_human.returncode == 0
    assert "cpu" in res_human.stdout
    assert not ANSI_RE.search(res_human.stdout)


def test_doctor_unsupported_device_and_missing_cuda(monkeypatch: pytest.MonkeyPatch):
    res_bad = _run_cli("doctor", "--device", "mps", "--json")
    assert res_bad.returncode == 3
    assert res_bad.stdout == ""
    err_payload = json.loads(res_bad.stderr)
    assert err_payload["error_code"] == "VALIDATION_ERROR"
    assert err_payload["exit_code"] == 3

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    runner = CliRunner()
    res_cuda = runner.invoke(app, ["doctor", "--device", "cuda", "--json"])
    assert res_cuda.exit_code == 4
    cuda_payload = json.loads(res_cuda.stderr)
    assert cuda_payload["error_code"] == "RUNTIME_ENVIRONMENT_ERROR"
    assert cuda_payload["exit_code"] == 4


def test_score_check_validation_error_exit_code_and_hint(mini_interface_pdb: Path):
    res = _run_cli(
        "score",
        str(mini_interface_pdb),
        "--paratope",
        "H",
        "--antigen",
        "A",
        "--mutations",
        "H:W3A",
        "--device",
        "cpu",
        "--check",
        "--json",
    )
    assert res.returncode == 3
    assert res.stdout == ""
    err_payload = json.loads(res.stderr)
    assert err_payload["error_code"] == "WILD_TYPE_MISMATCH"
    assert "hint" in err_payload
    assert err_payload["hint"] != ""

    res_text = _run_cli(
        "score",
        str(mini_interface_pdb),
        "--paratope",
        "H",
        "--antigen",
        "A",
        "--mutations",
        "H:W3A",
        "--device",
        "cpu",
        "--check",
    )
    assert res_text.returncode == 3
    assert res_text.stdout == ""
    assert "WILD_TYPE_MISMATCH" in res_text.stderr
    assert "Hint:" in res_text.stderr


def test_score_check_preflight_and_mutation_file_parsing(
    mini_interface_pdb: Path,
    tmp_path: Path,
):
    mut_file = tmp_path / "mutations.txt"
    mut_file.write_text(
        "# Comment line should be ignored\n\nH:A3A\nH:A3W,A:A8Y\n   # Indented comment\n",
        encoding="utf-8",
    )

    res_file = _run_cli(
        "score",
        str(mini_interface_pdb),
        "--paratope",
        "H",
        "--antigen",
        "A",
        "--mutations",
        str(mut_file),
        "--device",
        "cpu",
        "--check",
        "--json",
    )
    assert res_file.returncode == 0
    report = json.loads(res_file.stdout)
    assert report["num_blocks"] == 16
    assert report["num_mutations"] == 2
    assert report["num_unique_shells"] == 2
    assert report["recommended_max_poses_per_batch"] >= 1

    res_semi = _run_cli(
        "score",
        str(mini_interface_pdb),
        "--paratope",
        "H",
        "--antigen",
        "A",
        "--mutations",
        "H:A3A;H:A3W,A:A8Y",
        "--device",
        "cpu",
        "--check",
        "--json",
    )
    assert res_semi.returncode == 0
    semi_report = json.loads(res_semi.stdout)
    assert semi_report["num_mutations"] == 2
    assert semi_report["num_unique_shells"] == 2


def test_score_json_stdout_stays_clean_when_warnings_go_to_stderr(
    mini_interface_with_hetatm_pdb: Path,
):
    res = _run_cli(
        "score",
        str(mini_interface_with_hetatm_pdb),
        "--paratope",
        "H",
        "--antigen",
        "A",
        "--mutations",
        "H:A3A,H:A3W",
        "--protocol",
        "single_frame",
        "--hetatm-policy",
        "warn_and_strip",
        "--device",
        "cpu",
        "--json",
    )
    assert res.returncode == 0
    assert not ANSI_RE.search(res.stdout)
    records = json.loads(res.stdout)
    assert len(records) == 2
    assert abs(records[0]["ddg_raw"]) < 1e-4
    assert res.stderr.strip() != ""


def test_score_output_writes_json_and_csv_atomically(
    mini_interface_pdb: Path,
    tmp_path: Path,
):
    json_out = tmp_path / "results.json"
    res_json = _run_cli(
        "score",
        str(mini_interface_pdb),
        "--paratope",
        "H",
        "--antigen",
        "A",
        "--mutations",
        "H:A3A",
        "--protocol",
        "single_frame",
        "--max-poses-per-batch",
        "4",
        "--device",
        "cpu",
        "--output",
        str(json_out),
    )
    assert res_json.returncode == 0
    assert json_out.is_file()
    written = json.loads(json_out.read_text(encoding="utf-8"))
    assert len(written) == 1
    assert abs(written[0]["ddg_raw"]) < 1e-4

    csv_out = tmp_path / "results.csv"
    res_csv = _run_cli(
        "score",
        str(mini_interface_pdb),
        "--paratope",
        "H",
        "--antigen",
        "A",
        "--mutations",
        "H:A3A",
        "--protocol",
        "single_frame",
        "--device",
        "cpu",
        "--output",
        str(csv_out),
        "--json",
    )
    assert res_csv.returncode == 0
    assert csv_out.is_file()
    stdout_records = json.loads(res_csv.stdout)
    assert len(stdout_records) == 1
    with csv_out.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert "ddg_raw" in rows[0]
    assert "ddg_stability_raw" in rows[0]
    assert abs(float(rows[0]["ddg_raw"])) < 1e-4
    assert list(tmp_path.glob("*.tmp")) == []


def test_score_cuda_unavailable_exits_4(
    mini_interface_pdb: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "score",
            str(mini_interface_pdb),
            "--paratope",
            "H",
            "--antigen",
            "A",
            "--mutations",
            "H:A3A",
            "--device",
            "cuda",
            "--json",
        ],
    )
    assert res.exit_code == 4
    payload = json.loads(res.stderr)
    assert payload["error_code"] == "RUNTIME_ENVIRONMENT_ERROR"


def test_score_long_inline_mutations_exceeding_name_max(mini_interface_pdb: Path):
    aas = "ACDEFGHIKLMNPQRSTVWY"
    muts = [f"H:S1{aa}" for aa in aas] + [f"H:A3{aa}" for aa in aas] + [f"A:A2{aa}" for aa in aas]
    long_spec = ",".join(muts)
    assert len(long_spec) > 260

    res = _run_cli(
        "score",
        str(mini_interface_pdb),
        "--paratope",
        "H",
        "--antigen",
        "A",
        "--mutations",
        long_spec,
        "--device",
        "cpu",
        "--check",
        "--json",
    )
    assert res.returncode == 0
    report = json.loads(res.stdout)
    assert report["num_mutations"] == len(muts)
    assert report["num_unique_shells"] >= 2


def test_score_output_directory_and_oserror_emit_structured_json_error(
    mini_interface_pdb: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    out_dir_no_suffix = tmp_path / "existing_dir"
    out_dir_no_suffix.mkdir()
    out_dir_json_suffix = tmp_path / "existing_dir.json"
    out_dir_json_suffix.mkdir()

    for dir_path in (out_dir_no_suffix, out_dir_json_suffix):
        res = _run_cli(
            "score",
            str(mini_interface_pdb),
            "--paratope",
            "H",
            "--antigen",
            "A",
            "--mutations",
            "H:A3A",
            "--device",
            "cpu",
            "--check",
            "--output",
            str(dir_path),
            "--json",
        )
        assert res.returncode in (3, 4)
        assert res.stdout == ""
        payload = json.loads(res.stderr)
        assert payload["exit_code"] == res.returncode
        assert str(dir_path) in payload["message"]
        assert payload["hint"] != ""

    # Also test an OSError raised inside _atomic_write_text (e.g. PermissionError).
    target_out = tmp_path / "unwritable.json"

    def _fail_write(*_args, **_kwargs):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(cli_module, "_atomic_write_text", _fail_write)
    runner = CliRunner()
    res_perm = runner.invoke(
        app,
        [
            "score",
            str(mini_interface_pdb),
            "--paratope",
            "H",
            "--antigen",
            "A",
            "--mutations",
            "H:A3A",
            "--device",
            "cpu",
            "--check",
            "--output",
            str(target_out),
            "--json",
        ],
    )
    assert res_perm.exit_code == 4
    assert res_perm.stdout == ""
    perm_payload = json.loads(res_perm.stderr)
    assert perm_payload["error_code"] == "RUNTIME_ENVIRONMENT_ERROR"
    assert perm_payload["exit_code"] == 4
    assert str(target_out) in perm_payload["message"]
    assert "Permission denied" in perm_payload["message"]
    assert perm_payload["hint"] != ""


def test_cli_preserve_glycans_preflight_and_manual_docs(
    mini_interface_pdb: Path,
    tmp_path: Path,
):
    base_lines = [
        line
        for line in mini_interface_pdb.read_text(encoding="utf-8").splitlines()
        if not line.startswith("END")
    ]
    zn_line = "HETATM  300 ZN    ZN A 501       5.500   4.500   2.000  1.00 20.00          ZN  "
    pdb_with_zn = tmp_path / "mini_with_zn.pdb"
    pdb_with_zn.write_text("\n".join([*base_lines, zn_line, "END", ""]), encoding="utf-8")

    res = _run_cli(
        "score",
        str(pdb_with_zn),
        "--paratope",
        "H",
        "--antigen",
        "A",
        "--mutations",
        "H:A3W",
        "--mode",
        "fast",
        "--hetatm-policy",
        "preserve_glycans",
        "--device",
        "cpu",
        "--check",
        "--json",
    )
    assert res.returncode == 0
    report = json.loads(res.stdout)
    assert report["num_mutations"] == 1
    assert any("non-glycan HETATM" in w and "ZN" in w for w in report["warnings"])

    man = _run_cli("manual", "cli")
    assert man.returncode == 0
    assert "preserve_glycans" in man.stdout
