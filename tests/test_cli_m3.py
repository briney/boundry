from __future__ import annotations

import csv
import io
import json
import logging
import re
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Self

import pytest
from typer.testing import CliRunner

from boundry.cli import app
from boundry.scoring.gam import GamFitConfig, GamObservation, fit_gam, save_gam_artifact

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
BOX_DRAWING_RE = re.compile(r"[\u2500-\u257f]")


def _run_cli(*args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "boundry.cli", *args],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )


def _write_benchmark_fixture_dir(base_dir: Path, mini_interface_pdb: Path) -> Path:
    data_dir = base_dir / "bench_data"
    pdbs_dir = data_dir / "pdbs"
    pdbs_dir.mkdir(parents=True)
    pdb_text = mini_interface_pdb.read_text(encoding="utf-8")
    (pdbs_dir / "1MNI.pdb").write_text(pdb_text, encoding="utf-8")
    (pdbs_dir / "1MNJ.pdb").write_text(pdb_text, encoding="utf-8")

    header = [
        "#Pdb",
        "Mutation(s)_PDB",
        "Hold_out_type",
        "Hold_out_proteins",
        "Affinity_mut (M)",
        "Affinity_wt (M)",
        "Temperature",
        "Protein 1",
        "Protein 2",
    ]
    rows = [
        ["1MNI_H_A", "AH3W", "AB/AG", "", "5.0e-8", "1.0e-9", "298", "Antibody Fab", "Antigen"],
        ["1MNI_H_A", "AH3G", "AB/AG", "", "2.0e-8", "1.0e-9", "298", "Antibody Fab", "Antigen"],
        ["1MNI_H_A", "AH3Y", "AB/AG", "", "8.0e-9", "1.0e-9", "298", "Antibody Fab", "Antigen"],
        ["1MNI_H_A", "AH3A", "AB/AG", "", "1.0e-9", "1.0e-9", "298", "Antibody Fab", "Antigen"],
        ["1MNJ_H_A", "AH3W", "AB/AG", "", "4.0e-8", "1.0e-9", "298", "Antibody Fab", "Antigen"],
        ["1MNJ_H_A", "AH3F", "AB/AG", "", "1.5e-8", "1.0e-9", "298", "Antibody Fab", "Antigen"],
        ["1MNJ_H_A", "AH3V", "AB/AG", "", "6.0e-9", "1.0e-9", "298", "Antibody Fab", "Antigen"],
        ["1MNJ_H_A", "AH3A", "AB/AG", "", "1.0e-9", "1.0e-9", "298", "Antibody Fab", "Antigen"],
    ]
    lines = [";".join(header), *[";".join(r) for r in rows]]
    (data_dir / "skempi_v2.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return data_dir


def test_cli_score_gam_missing_warning_routes_to_stderr_keeping_json_stdout_valid(
    mini_interface_pdb: Path,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # 1. Subprocess invocation with --gam auto --json
    sub_auto = _run_cli(
        "score",
        str(mini_interface_pdb),
        "--paratope",
        "H",
        "--antigen",
        "A",
        "--mutations",
        "H:A3A,H:A3W",
        "--protocol",
        "single_frame",
        "--gam",
        "auto",
        "--device",
        "cpu",
        "--json",
    )
    assert sub_auto.returncode == 0, sub_auto.stderr
    assert not ANSI_RE.search(sub_auto.stdout)
    records = json.loads(sub_auto.stdout)
    assert len(records) == 2
    assert all(r["ddg_gam"] is None for r in records)
    assert abs(records[0]["ddg_raw"]) < 1e-4
    assert "gam" in sub_auto.stderr.lower()
    assert "no calibrated gam" not in sub_auto.stdout.lower()
    assert "WARNING:" in sub_auto.stderr
    assert "WARNING:" not in sub_auto.stdout

    # 2. CliRunner invocation with --gam auto --json still propagates to pytest caplog
    runner = CliRunner()
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="boundry.scoring.gam"):
        cli_auto = runner.invoke(
            app,
            [
                "score",
                str(mini_interface_pdb),
                "--paratope",
                "H",
                "--antigen",
                "A",
                "--mutations",
                "H:A3A,H:A3W",
                "--protocol",
                "single_frame",
                "--gam",
                "auto",
                "--device",
                "cpu",
                "--json",
            ],
        )
    assert cli_auto.exit_code == 0, cli_auto.stderr
    cli_records = json.loads(cli_auto.stdout)
    assert len(cli_records) == 2
    assert all(r["ddg_gam"] is None for r in cli_records)
    assert "WARNING:" in cli_auto.stderr
    assert "WARNING:" not in cli_auto.stdout
    assert any(
        rec.name == "boundry.scoring.gam" and rec.levelno == logging.WARNING
        for rec in caplog.records
    )

    # 3. --gam none emits zero boundry GAM warnings
    sub_none = _run_cli(
        "score",
        str(mini_interface_pdb),
        "--paratope",
        "H",
        "--antigen",
        "A",
        "--mutations",
        "H:A3A,H:A3W",
        "--protocol",
        "single_frame",
        "--gam",
        "none",
        "--device",
        "cpu",
        "--json",
    )
    assert sub_none.returncode == 0, sub_none.stderr
    assert "WARNING:" not in sub_none.stderr
    assert "gam" not in sub_none.stderr.lower()
    none_records = json.loads(sub_none.stdout)
    assert all(r["ddg_gam"] is None for r in none_records)

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="boundry.scoring.gam"):
        cli_none = runner.invoke(
            app,
            [
                "score",
                str(mini_interface_pdb),
                "--paratope",
                "H",
                "--antigen",
                "A",
                "--mutations",
                "H:A3A,H:A3W",
                "--protocol",
                "single_frame",
                "--gam",
                "none",
                "--device",
                "cpu",
                "--json",
            ],
        )
    assert cli_none.exit_code == 0, cli_none.stderr
    assert cli_none.stderr == ""
    assert [r for r in caplog.records if r.name == "boundry.scoring.gam"] == []

    # 4. Explicit --gam <path> populates ddg_gam cleanly
    obs = [
        GamObservation(
            entry_id=f"e_{i}",
            cluster_id=f"c_{i % 3}",
            ddg_exp=float(0.5 * i - 1.0),
            interface_deltas={
                "fa_ljatr": float(i - 2),
                "fa_ljrep": float(0.2 * i),
            },
        )
        for i in range(12)
    ]
    model = fit_gam(obs, GamFitConfig(n_knots=3), protocol_id="single_frame", split="ab_bind")
    gam_path = tmp_path / "model.json"
    save_gam_artifact(model, gam_path)

    sub_explicit = _run_cli(
        "score",
        str(mini_interface_pdb),
        "--paratope",
        "H",
        "--antigen",
        "A",
        "--mutations",
        "H:A3A,H:A3W",
        "--protocol",
        "single_frame",
        "--gam",
        str(gam_path),
        "--device",
        "cpu",
        "--json",
    )
    assert sub_explicit.returncode == 0, sub_explicit.stderr
    assert "WARNING:" not in sub_explicit.stderr
    assert "gam" not in sub_explicit.stderr.lower()
    exp_records = json.loads(sub_explicit.stdout)
    assert len(exp_records) == 2
    for rec in exp_records:
        expected_gam = model.predict_one(
            rec["per_term_interface_deltas"],
            rec["per_term_stability_deltas"],
        )
        assert rec["ddg_gam"] == pytest.approx(expected_gam)

    # 5. Missing explicit --gam path exits 3 with structured JSON error
    sub_bad = _run_cli(
        "score",
        str(mini_interface_pdb),
        "--paratope",
        "H",
        "--antigen",
        "A",
        "--mutations",
        "H:A3W",
        "--gam",
        str(tmp_path / "missing_gam.json"),
        "--device",
        "cpu",
        "--json",
    )
    assert sub_bad.returncode == 3
    assert sub_bad.stdout == ""
    err_payload = json.loads(sub_bad.stderr)
    assert err_payload["error_code"] == "VALIDATION_ERROR"
    assert err_payload["exit_code"] == 3


def test_cli_benchmark_check_run_summarize_and_manual_benchmarks(
    mini_interface_pdb: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. boundry manual benchmarks emits clean plain ANSI-free Markdown
    res_manual = _run_cli("manual", "benchmarks")
    assert res_manual.returncode == 0, res_manual.stderr
    assert res_manual.stderr == ""
    assert not ANSI_RE.search(res_manual.stdout)
    assert not BOX_DRAWING_RE.search(res_manual.stdout)
    assert "#SBATCH" not in res_manual.stdout
    for token in (
        "boundry benchmark",
        "--data-dir",
        "BOUNDRY_BENCHMARK_DATA",
        "--shard-index",
        "--num-shards",
        "--per-site-shell",
        "--gam",
    ):
        assert token in res_manual.stdout, f"Missing {token!r} in `boundry manual benchmarks`"

    # Overview, cli, and schemas manuals reflect M3 additions cleanly without ANSI
    for topic, expected_token in (
        ("overview", "benchmarks"),
        ("cli", "boundry benchmark"),
        ("schemas", "BENCHMARK_DATA_MISSING"),
    ):
        topic_res = _run_cli("manual", topic)
        assert topic_res.returncode == 0, topic_res.stderr
        assert not ANSI_RE.search(topic_res.stdout)
        assert expected_token in topic_res.stdout

    # 2. Missing --data-dir (both nonexistent path and omitted without env) exits 3 (BENCHMARK_DATA_MISSING)
    runs_out = tmp_path / "runs_out"
    res_missing_path = _run_cli(
        "benchmark",
        "run",
        "--data-dir",
        str(tmp_path / "nonexistent_data"),
        "--output-dir",
        str(runs_out),
        "--check",
        "--json",
    )
    assert res_missing_path.returncode == 3
    assert res_missing_path.stdout == ""
    missing_payload = json.loads(res_missing_path.stderr)
    assert missing_payload["error_code"] == "BENCHMARK_DATA_MISSING"
    assert missing_payload["exit_code"] == 3

    monkeypatch.delenv("BOUNDRY_BENCHMARK_DATA", raising=False)
    runner = CliRunner()
    res_omitted_data = runner.invoke(
        app,
        [
            "benchmark",
            "run",
            "--output-dir",
            str(runs_out),
            "--check",
            "--json",
        ],
    )
    assert res_omitted_data.exit_code == 3
    assert res_omitted_data.stdout == ""
    omitted_payload = json.loads(res_omitted_data.stderr)
    assert omitted_payload["error_code"] == "BENCHMARK_DATA_MISSING"

    # 3. --check runs preflight without invoking tmol
    data_dir = _write_benchmark_fixture_dir(tmp_path, mini_interface_pdb)

    import tmol

    def _forbid_tmol(*_args, **_kwargs):
        raise AssertionError("boundry benchmark run --check must not invoke tmol.")

    with monkeypatch.context() as m:
        m.setattr(tmol, "beta2016_score_function", _forbid_tmol)
        m.setattr(tmol, "pose_stack_from_atom_array", _forbid_tmol)

        res_check = runner.invoke(
            app,
            [
                "benchmark",
                "run",
                "--data-dir",
                str(data_dir),
                "--output-dir",
                str(runs_out),
                "--split",
                "ab_ag",
                "--protocols",
                "single_frame",
                "--num-frames",
                "1",
                "--max-min-iter",
                "5",
                "--shard-index",
                "0",
                "--num-shards",
                "1",
                "--check",
                "--json",
            ],
        )
        assert res_check.exit_code == 0, res_check.stderr
        assert res_check.stderr == ""
        preflight = json.loads(res_check.stdout)
        assert preflight["split"] == "ab_ag"
        assert preflight["total_complexes"] == 2
        assert preflight["shard_complexes"] == 2
        assert preflight["shard_mutations"] == 8
        assert preflight["protocols"] == ["single_frame"]
        assert preflight["num_frames_list"] == [1]

    # 4. End-to-end boundry benchmark run + summarize --no-fit-gam --json on CPU fixture
    res_run = _run_cli(
        "benchmark",
        "run",
        "--data-dir",
        str(data_dir),
        "--output-dir",
        str(runs_out),
        "--split",
        "ab_ag",
        "--protocols",
        "single_frame",
        "--num-frames",
        "1",
        "--max-min-iter",
        "5",
        "--shard-index",
        "0",
        "--num-shards",
        "1",
        "--device",
        "cpu",
        "--json",
    )
    assert res_run.returncode == 0, res_run.stderr
    assert not ANSI_RE.search(res_run.stdout)
    run_summary = json.loads(res_run.stdout)
    assert run_summary["completed_checkpoints"] == 2
    assert run_summary["failed_complexes"] == 0
    assert len(run_summary["checkpoint_paths"]) == 2

    summary_out = tmp_path / "summary_out"
    res_sum = _run_cli(
        "benchmark",
        "summarize",
        "--runs-dir",
        str(runs_out),
        "--output-dir",
        str(summary_out),
        "--no-fit-gam",
        "--json",
    )
    assert res_sum.returncode == 0, res_sum.stderr
    assert not ANSI_RE.search(res_sum.stdout)
    sum_payload = json.loads(res_sum.stdout)
    assert len(sum_payload["rows"]) == 1
    assert sum_payload["rows"][0]["protocol_label"] == "single_frame"
    assert sum_payload["rows"][0]["scoring_head"] == "raw"

    lb_md = summary_out / "leaderboard.md"
    lb_csv = summary_out / "leaderboard.csv"
    preds_csv = summary_out / "predictions.csv"
    sum_json = summary_out / "summary.json"
    for p in (lb_md, lb_csv, preds_csv, sum_json):
        assert p.is_file()
    md_text = lb_md.read_text(encoding="utf-8")
    assert "single_frame" in md_text
    assert not ANSI_RE.search(md_text)
    with lb_csv.open("r", encoding="utf-8", newline="") as handle:
        lb_rows = list(csv.DictReader(handle))
    assert len(lb_rows) == 1
    assert lb_rows[0]["protocol_label"] == "single_frame"

    # 5. Summarize with --fit-gam and --export-gam-dir exports a usable GAM artifact
    gam_export_dir = tmp_path / "exported_gam"
    summary_gam_out = tmp_path / "summary_gam_out"
    res_sum_gam = _run_cli(
        "benchmark",
        "summarize",
        "--runs-dir",
        str(runs_out),
        "--output-dir",
        str(summary_gam_out),
        "--fit-gam",
        "--export-gam-dir",
        str(gam_export_dir),
        "--json",
    )
    assert res_sum_gam.returncode == 0, res_sum_gam.stderr
    gam_sum_payload = json.loads(res_sum_gam.stdout)
    assert len(gam_sum_payload["rows"]) == 3
    exported_file = gam_export_dir / "single_frame" / "ab_bind.json"
    assert exported_file.is_file()
    assert str(exported_file) in gam_sum_payload["exported_gam_paths"]

    # 6. boundry benchmark fetch-data CLI with mocked urlopen
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        pdb_bytes = mini_interface_pdb.read_bytes()
        info = tarfile.TarInfo(name="PDBs/1MNI.pdb")
        info.size = len(pdb_bytes)
        tf.addfile(info, io.BytesIO(pdb_bytes))
    tgz_bytes = buf.getvalue()
    csv_bytes = (
        b"#Pdb;Mutation(s)_PDB;Hold_out_type;Hold_out_proteins;Affinity_mut (M);Affinity_wt (M);Temperature;Protein 1;Protein 2\n"
        b"1MNI_H_A;AH3W;AB/AG;;5e-8;1e-9;298;Antibody Fab;Antigen\n"
    )

    class _MockResp(io.BytesIO):
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            self.close()

    def _fake_urlopen(url: str, timeout: float = 120.0) -> _MockResp:
        if url.endswith(".csv"):
            return _MockResp(csv_bytes)
        return _MockResp(tgz_bytes)

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)
    fetched_dir = tmp_path / "fetched_data"
    res_fetch = runner.invoke(
        app,
        [
            "benchmark",
            "fetch-data",
            "--data-dir",
            str(fetched_dir),
            "--json",
        ],
    )
    assert res_fetch.exit_code == 0, res_fetch.stderr
    fetch_payload = json.loads(res_fetch.stdout)
    assert Path(fetch_payload["skempi_v2"]).is_file()
    assert Path(fetch_payload["pdbs_dir"]).is_dir()
