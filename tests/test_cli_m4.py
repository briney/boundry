from __future__ import annotations

import json
import logging
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch
from biotite.structure.io import pdbx
from biotite.structure.io.pdb import PDBFile
from typer.testing import CliRunner

import boundry
from boundry.cli import app
from boundry.manual import AVAILABLE_TOPICS
from boundry.workflows.oracle import ORACLE_COLUMN_NAMES, build_oracle_arrow_schema

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
BOX_DRAWING_RE = re.compile(r"[\u2500-\u257f]")

EXPECTED_M4_PUBLIC_EXPORTS: tuple[str, ...] = (
    "BeamLead",
    "CandidateRecord",
    "LiabilityFilterConfig",
    "ORACLE_COLUMN_NAMES",
    "OptimizeConfig",
    "OptimizePreflightReport",
    "OptimizeResult",
    "OracleComplexEntry",
    "OracleConfig",
    "OracleShardPreflight",
    "OracleShardSummary",
    "ProposalGenerator",
    "RoundHistory",
    "RoundSummary",
    "build_oracle_arrow_schema",
    "check_optimize",
    "check_oracle_shard",
    "load_oracle_manifest",
    "optimize_interface",
    "run_oracle_shard",
)


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "boundry.cli", *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_manual_workflows_emits_plain_markdown_without_ansi_and_covers_modes_2_and_3() -> None:
    assert AVAILABLE_TOPICS == (
        "overview",
        "cli",
        "protocols",
        "workflows",
        "benchmarks",
        "schemas",
    )

    runner = CliRunner()
    res = runner.invoke(app, ["manual", "workflows"])
    assert res.exit_code == 0, res.stderr
    assert res.stderr == ""
    assert "\x1b[" not in res.stdout
    assert not ANSI_RE.search(res.stdout)
    assert not BOX_DRAWING_RE.search(res.stdout)
    assert "#SBATCH" not in res.stdout
    assert "fa_atr" not in res.stdout
    assert "fa_sol" not in res.stdout

    for token in (
        "boundry score",
        "boundry optimize",
        "ProposalGenerator",
        "boundry oracle-dataset",
        "fa_ljatr",
        "fa_ljrep",
        "fa_lk",
        "Parquet",
        "Arrow",
        *ORACLE_COLUMN_NAMES,
    ):
        assert token in res.stdout, f"Missing {token!r} in `boundry manual workflows`"

    for topic, expected_tokens in (
        ("overview", ("workflows", "boundry optimize", "boundry oracle-dataset")),
        ("cli", ("workflows", "boundry optimize", "boundry oracle-dataset")),
        (
            "schemas",
            (
                "OptimizePreflightReport",
                "OptimizeResult",
                "OracleShardPreflight",
                "OracleShardSummary",
                "per_term_interface_deltas",
                "fa_lk",
            ),
        ),
    ):
        topic_res = runner.invoke(app, ["manual", topic])
        assert topic_res.exit_code == 0, topic_res.stderr
        assert topic_res.stderr == ""
        assert "\x1b[" not in topic_res.stdout
        assert not BOX_DRAWING_RE.search(topic_res.stdout)
        assert "#SBATCH" not in topic_res.stdout
        assert "fa_atr" not in topic_res.stdout
        if topic == "schemas":
            assert "fa_sol" not in topic_res.stdout
        for token in expected_tokens:
            assert token in topic_res.stdout, f"Missing {token!r} in `boundry manual {topic}`"


def test_cli_optimize_check_and_run_json_stream_hygiene_with_auto_gam_fallback(
    mini_interface_pdb: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tmol

    out_dir = tmp_path / "opt_out"
    runner = CliRunner()

    def _forbid_tmol(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("boundry optimize --check must not invoke tmol scoring kernels.")

    # 1. --check runs fast CPU preflight without invoking tmol
    with monkeypatch.context() as m:
        m.setattr(tmol, "beta2016_score_function", _forbid_tmol)
        m.setattr(tmol, "pose_stack_from_atom_array", _forbid_tmol)

        res_check = runner.invoke(
            app,
            [
                "optimize",
                str(mini_interface_pdb),
                "--paratope",
                "H",
                "--antigen",
                "A",
                "--positions",
                "H:3",
                "--allowed-aas",
                "A,W",
                "--rounds",
                "1",
                "--beam-width",
                "1",
                "--protocol",
                "single_frame",
                "--max-min-iter",
                "5",
                "--gam",
                "auto",
                "--output-dir",
                str(out_dir),
                "--device",
                "cpu",
                "--check",
                "--json",
            ],
        )
        assert res_check.exit_code == 0, res_check.stderr
        assert not ANSI_RE.search(res_check.stdout)
        preflight = json.loads(res_check.stdout)
        assert preflight["designable_positions"] == ["H:3"]
        assert preflight["unique_shells"] == 1
        assert preflight["first_round_single_candidates"] == 1
        assert preflight["rounds"] == 1
        assert preflight["beam_width"] == 1

        res_check_human = runner.invoke(
            app,
            [
                "optimize",
                str(mini_interface_pdb),
                "--paratope",
                "H",
                "--antigen",
                "A",
                "--positions",
                "H:3",
                "--allowed-aas",
                "A,W",
                "--rounds",
                "1",
                "--beam-width",
                "1",
                "--protocol",
                "single_frame",
                "--max-min-iter",
                "5",
                "--gam",
                "none",
                "--device",
                "cpu",
                "--check",
            ],
        )
        assert res_check_human.exit_code == 0, res_check_human.stderr
        assert "H:3" in res_check_human.stdout
        assert not ANSI_RE.search(res_check_human.stdout)

    # 2. Subprocess run without --check with --gam auto --json: strict stdout/stderr hygiene
    sub_run = _run_cli(
        "optimize",
        str(mini_interface_pdb),
        "--paratope",
        "H",
        "--antigen",
        "A",
        "--positions",
        "H:3",
        "--allowed-aas",
        "A,W",
        "--rounds",
        "1",
        "--beam-width",
        "1",
        "--protocol",
        "single_frame",
        "--max-min-iter",
        "5",
        "--gam",
        "auto",
        "--no-require-improvement",
        "--output-dir",
        str(out_dir),
        "--device",
        "cpu",
        "--json",
    )
    assert sub_run.returncode == 0, sub_run.stderr
    assert not ANSI_RE.search(sub_run.stdout)
    assert "WARNING:" not in sub_run.stdout
    assert "no calibrated gam" not in sub_run.stdout.lower()
    assert "WARNING:" in sub_run.stderr
    assert sub_run.stderr.count("No calibrated GAM artifact found") == 1

    payload = json.loads(sub_run.stdout)
    assert payload["scoring_metric"] == "ddg_raw"
    assert payload["halted_early"] is False
    assert payload["best_lead"]["round_idx"] == 1
    assert payload["best_lead"]["structure_path"] is not None
    assert Path(payload["best_lead"]["structure_path"]).is_file()

    parquet_path = out_dir / "round_history.parquet"
    csv_path = out_dir / "round_history.csv"
    summary_path = out_dir / "summary.json"
    assert parquet_path.is_file()
    assert csv_path.is_file()
    assert summary_path.is_file()
    history_table = pq.read_table(parquet_path)
    assert history_table.num_rows == 1
    assert json.loads(summary_path.read_text(encoding="utf-8"))["scoring_metric"] == "ddg_raw"

    # 3. CliRunner with a root stdout handler still isolates missing-GAM warnings to stderr
    root_logger = logging.getLogger()

    class _DynamicRootStdoutHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            sys.stdout.write(self.format(record) + "\n")

    root_stdout_handler = _DynamicRootStdoutHandler()
    root_stdout_handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    prev_root_level = root_logger.level
    root_logger.addHandler(root_stdout_handler)
    root_logger.setLevel(logging.INFO)
    try:
        cli_auto = runner.invoke(
            app,
            [
                "optimize",
                str(mini_interface_pdb),
                "--paratope",
                "H",
                "--antigen",
                "A",
                "--positions",
                "H:3",
                "--allowed-aas",
                "A,W",
                "--rounds",
                "1",
                "--beam-width",
                "1",
                "--protocol",
                "single_frame",
                "--max-min-iter",
                "5",
                "--gam",
                "auto",
                "--no-require-improvement",
                "--device",
                "cpu",
                "--json",
            ],
        )
    finally:
        root_logger.removeHandler(root_stdout_handler)
        root_logger.setLevel(prev_root_level)

    assert cli_auto.exit_code == 0, cli_auto.stderr
    assert "WARNING:" not in cli_auto.stdout
    assert cli_auto.stderr.count("No calibrated GAM artifact found") == 1
    no_outdir_payload = json.loads(cli_auto.stdout)
    assert no_outdir_payload["scoring_metric"] == "ddg_raw"
    assert no_outdir_payload["best_lead"]["structure_path"] is None
    assert no_outdir_payload["round_history_parquet_path"] is None
    assert no_outdir_payload["summary_json_path"] is None

    # 4. --gam none without --json emits clean human summary and zero warnings
    res_human = runner.invoke(
        app,
        [
            "optimize",
            str(mini_interface_pdb),
            "--paratope",
            "H",
            "--antigen",
            "A",
            "--positions",
            "H:3",
            "--allowed-aas",
            "A,W",
            "--rounds",
            "1",
            "--beam-width",
            "1",
            "--protocol",
            "single_frame",
            "--max-min-iter",
            "5",
            "--gam",
            "none",
            "--no-require-improvement",
            "--device",
            "cpu",
        ],
    )
    assert res_human.exit_code == 0, res_human.stderr
    assert res_human.stderr == ""
    assert "scoring_metric: ddg_raw" in res_human.stdout
    assert not ANSI_RE.search(res_human.stdout)


def test_cli_oracle_dataset_check_and_run_json_produces_readable_parquet(
    mini_interface_pdb: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tmol

    manifest_path = tmp_path / "oracle_manifest.json"
    manifest_path.write_text(
        json.dumps(
            [
                {
                    "complex_id": "mini_c1",
                    "structure_path": str(mini_interface_pdb),
                    "paratope_chains": ["H"],
                    "antigen_chains": ["A"],
                    "scan_policy": "explicit",
                    "mutations": ["H:A3W"],
                }
            ],
            indent=2,
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "oracle_out"
    runner = CliRunner()

    def _forbid_tmol(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("boundry oracle-dataset --check must not invoke tmol scoring kernels.")

    # 1. --check runs CPU preflight without invoking tmol
    with monkeypatch.context() as m:
        m.setattr(tmol, "beta2016_score_function", _forbid_tmol)
        m.setattr(tmol, "pose_stack_from_atom_array", _forbid_tmol)

        res_check = runner.invoke(
            app,
            [
                "oracle-dataset",
                str(manifest_path),
                "--output-dir",
                str(out_dir),
                "--protocol",
                "single_frame",
                "--num-frames",
                "1",
                "--max-min-iter",
                "5",
                "--gam",
                "none",
                "--device",
                "cpu",
                "--check",
                "--json",
            ],
        )
        assert res_check.exit_code == 0, res_check.stderr
        assert res_check.stderr == ""
        assert not ANSI_RE.search(res_check.stdout)
        preflight = json.loads(res_check.stdout)
        assert preflight["total_complexes"] == 1
        assert preflight["shard_complexes"] == 1
        assert preflight["estimated_shard_mutations"] == 1
        assert preflight["protocol_id"] == "single_frame"
        assert preflight["num_frames"] == 1

    # 2. Full run with --gam none --json produces readable shard Parquet with exact Arrow schema
    sub_run = _run_cli(
        "oracle-dataset",
        str(manifest_path),
        "--output-dir",
        str(out_dir),
        "--protocol",
        "single_frame",
        "--num-frames",
        "1",
        "--max-min-iter",
        "5",
        "--gam",
        "none",
        "--device",
        "cpu",
        "--json",
    )
    assert sub_run.returncode == 0, sub_run.stderr
    assert "WARNING:" not in sub_run.stderr
    assert "gam" not in sub_run.stderr.lower()
    assert not ANSI_RE.search(sub_run.stdout)
    summary = json.loads(sub_run.stdout)
    assert summary["completed_complexes"] == 1
    assert summary["skipped_complexes"] == 0
    assert summary["failed_complexes"] == 0
    assert summary["total_rows_written"] == 1

    shard_parquet = out_dir / "shard_0_of_1.parquet"
    assert shard_parquet.is_file()
    assert summary["shard_parquet_path"] == str(shard_parquet)
    table = pq.read_table(shard_parquet)
    assert table.num_rows == 1
    assert tuple(table.column_names) == ORACLE_COLUMN_NAMES
    assert table.schema.equals(build_oracle_arrow_schema(), check_metadata=False)
    row = table.to_pylist()[0]
    assert row["complex_id"] == "mini_c1"
    assert row["mutations"] == "H:3:ALA->TRP"
    assert row["ddg_gam"] is None

    # 3. --gam auto --json routes missing-GAM warning strictly to stderr while stdout stays JSON
    auto_out_dir = tmp_path / "oracle_auto_out"
    sub_auto = _run_cli(
        "oracle-dataset",
        str(manifest_path),
        "--output-dir",
        str(auto_out_dir),
        "--protocol",
        "single_frame",
        "--num-frames",
        "1",
        "--max-min-iter",
        "5",
        "--gam",
        "auto",
        "--device",
        "cpu",
        "--json",
    )
    assert sub_auto.returncode == 0, sub_auto.stderr
    assert "WARNING:" not in sub_auto.stdout
    assert "WARNING:" in sub_auto.stderr
    assert sub_auto.stderr.count("No calibrated GAM artifact found") == 1
    auto_summary = json.loads(sub_auto.stdout)
    assert auto_summary["completed_complexes"] == 1
    assert auto_summary["total_rows_written"] == 1

    # 4. Human-readable output (resuming on existing output_dir) exits cleanly with zero ANSI
    res_human = runner.invoke(
        app,
        [
            "oracle-dataset",
            str(manifest_path),
            "--output-dir",
            str(out_dir),
            "--protocol",
            "single_frame",
            "--num-frames",
            "1",
            "--max-min-iter",
            "5",
            "--gam",
            "none",
            "--device",
            "cpu",
        ],
    )
    assert res_human.exit_code == 0, res_human.stderr
    assert res_human.stderr == ""
    assert "skipped_complexes: 1" in res_human.stdout
    assert not ANSI_RE.search(res_human.stdout)

    # 5. Saturation policy respects --allowed-aas and liability flags (--allow-* default vs --exclude-*)
    sat_manifest = tmp_path / "sat_manifest.json"
    sat_manifest.write_text(
        json.dumps(
            [
                {
                    "complex_id": "mini_sat",
                    "structure_path": str(mini_interface_pdb),
                    "paratope_chains": ["H"],
                    "antigen_chains": ["A"],
                    "scan_policy": "paratope_saturation",
                    "designable_positions": ["H:3"],
                }
            ]
        ),
        encoding="utf-8",
    )
    res_sat_default = runner.invoke(
        app,
        [
            "oracle-dataset",
            str(sat_manifest),
            "--output-dir",
            str(tmp_path / "sat_out"),
            "--protocol",
            "single_frame",
            "--allowed-aas",
            "A,C,W",
            "--gam",
            "none",
            "--check",
            "--json",
        ],
    )
    assert res_sat_default.exit_code == 0, res_sat_default.stderr
    assert json.loads(res_sat_default.stdout)["estimated_shard_mutations"] == 2

    res_sat_filter = runner.invoke(
        app,
        [
            "oracle-dataset",
            str(sat_manifest),
            "--output-dir",
            str(tmp_path / "sat_out"),
            "--protocol",
            "single_frame",
            "--allowed-aas",
            "A,C,W",
            "--exclude-unpaired-cys",
            "--gam",
            "none",
            "--check",
            "--json",
        ],
    )
    assert res_sat_filter.exit_code == 0, res_sat_filter.stderr
    assert json.loads(res_sat_filter.stdout)["estimated_shard_mutations"] == 1


def test_cli_m4_exit_codes_and_public_exports(
    mini_interface_pdb: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = CliRunner()

    # 1. Validation errors -> exit 3
    res_bad_pos = runner.invoke(
        app,
        [
            "optimize",
            str(mini_interface_pdb),
            "--paratope",
            "H",
            "--antigen",
            "A",
            "--positions",
            "NOT_A_RESIDUE",
            "--device",
            "cpu",
            "--check",
            "--json",
        ],
    )
    assert res_bad_pos.exit_code == 3
    assert res_bad_pos.stdout == ""
    bad_pos_payload = json.loads(res_bad_pos.stderr)
    assert bad_pos_payload["error_code"] == "VALIDATION_ERROR"
    assert bad_pos_payload["exit_code"] == 3

    res_missing_pos = runner.invoke(
        app,
        [
            "optimize",
            str(mini_interface_pdb),
            "--paratope",
            "H",
            "--antigen",
            "A",
            "--positions",
            "H:999",
            "--device",
            "cpu",
            "--check",
            "--json",
        ],
    )
    assert res_missing_pos.exit_code == 3
    assert res_missing_pos.stdout == ""
    missing_pos_payload = json.loads(res_missing_pos.stderr)
    assert missing_pos_payload["error_code"] == "RESIDUE_NOT_FOUND"
    assert missing_pos_payload["exit_code"] == 3

    res_missing_manifest = runner.invoke(
        app,
        [
            "oracle-dataset",
            str(tmp_path / "does_not_exist.json"),
            "--output-dir",
            str(tmp_path / "out"),
            "--device",
            "cpu",
            "--check",
            "--json",
        ],
    )
    assert res_missing_manifest.exit_code == 3
    assert res_missing_manifest.stdout == ""
    missing_manifest_payload = json.loads(res_missing_manifest.stderr)
    assert missing_manifest_payload["error_code"] == "VALIDATION_ERROR"
    assert missing_manifest_payload["exit_code"] == 3

    existing_file = tmp_path / "not_a_dir.txt"
    existing_file.write_text("file", encoding="utf-8")
    res_file_outdir = runner.invoke(
        app,
        [
            "optimize",
            str(mini_interface_pdb),
            "--paratope",
            "H",
            "--antigen",
            "A",
            "--output-dir",
            str(existing_file),
            "--device",
            "cpu",
            "--check",
            "--json",
        ],
    )
    assert res_file_outdir.exit_code == 3
    assert res_file_outdir.stdout == ""
    assert json.loads(res_file_outdir.stderr)["error_code"] == "VALIDATION_ERROR"

    # 2. CLI usage errors -> exit 2
    res_bad_opt_flag = runner.invoke(
        app,
        ["optimize", str(mini_interface_pdb), "--not-a-real-flag"],
    )
    assert res_bad_opt_flag.exit_code == 2

    res_bad_oracle_flag = runner.invoke(
        app,
        ["oracle-dataset", str(tmp_path / "m.json"), "--not-a-real-flag"],
    )
    assert res_bad_oracle_flag.exit_code == 2

    res_bad_rounds = runner.invoke(
        app,
        [
            "optimize",
            str(mini_interface_pdb),
            "--paratope",
            "H",
            "--antigen",
            "A",
            "--rounds",
            "not_an_int",
        ],
    )
    assert res_bad_rounds.exit_code == 2

    # 3. Unavailable CUDA device -> exit 4
    manifest_path = tmp_path / "cuda_manifest.json"
    manifest_path.write_text(
        json.dumps(
            [
                {
                    "complex_id": "c_cuda",
                    "structure_path": str(mini_interface_pdb),
                    "paratope_chains": ["H"],
                    "antigen_chains": ["A"],
                    "scan_policy": "explicit",
                    "mutations": ["H:A3W"],
                }
            ]
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    res_opt_cuda = runner.invoke(
        app,
        [
            "optimize",
            str(mini_interface_pdb),
            "--paratope",
            "H",
            "--antigen",
            "A",
            "--positions",
            "H:3",
            "--device",
            "cuda",
            "--check",
            "--json",
        ],
    )
    assert res_opt_cuda.exit_code == 4
    assert res_opt_cuda.stdout == ""
    opt_cuda_payload = json.loads(res_opt_cuda.stderr)
    assert opt_cuda_payload["error_code"] == "RUNTIME_ENVIRONMENT_ERROR"
    assert opt_cuda_payload["exit_code"] == 4

    res_oracle_cuda = runner.invoke(
        app,
        [
            "oracle-dataset",
            str(manifest_path),
            "--output-dir",
            str(tmp_path / "cuda_oracle_out"),
            "--protocol",
            "single_frame",
            "--num-frames",
            "1",
            "--gam",
            "none",
            "--device",
            "cuda",
            "--json",
        ],
    )
    assert res_oracle_cuda.exit_code == 4
    assert res_oracle_cuda.stdout == ""
    oracle_cuda_payload = json.loads(res_oracle_cuda.stderr)
    assert oracle_cuda_payload["error_code"] == "RUNTIME_ENVIRONMENT_ERROR"
    assert oracle_cuda_payload["exit_code"] == 4

    # 4. Top-level public exports and isort-sorted __all__
    for symbol in EXPECTED_M4_PUBLIC_EXPORTS:
        assert hasattr(boundry, symbol), f"Missing top-level export: boundry.{symbol}"
        assert symbol in boundry.__all__, f"Missing {symbol!r} in boundry.__all__"
    assert len(boundry.__all__) == len(set(boundry.__all__))
    assert boundry.__all__ == sorted(
        boundry.__all__,
        key=lambda name: (0 if name.isupper() else (1 if name[0].isupper() else 2), name),
    )

    # 5. Top-level `import boundry` does not fail when pyarrow is absent
    probe = (
        "import builtins, sys\n"
        "real_import = builtins.__import__\n"
        "def block(name, *a, **kw):\n"
        "    if name == 'pyarrow' or name.startswith('pyarrow.'):\n"
        "        raise ImportError('simulated missing pyarrow')\n"
        "    return real_import(name, *a, **kw)\n"
        "builtins.__import__ = block\n"
        "import boundry\n"
        "assert 'pyarrow' not in sys.modules\n"
        "assert len(boundry.ORACLE_COLUMN_NAMES) == 17\n"
        "from boundry.core.errors import RuntimeEnvironmentError\n"
        "try:\n"
        "    boundry.build_oracle_arrow_schema()\n"
        "except RuntimeEnvironmentError as exc:\n"
        "    assert 'pip install pyarrow' in exc.hint\n"
        "else:\n"
        "    raise AssertionError('Expected RuntimeEnvironmentError')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"


def test_cli_optimize_rejects_multichar_chain_ids_with_json_exit_3(
    mini_interface_pdb: Path,
    tmp_path: Path,
) -> None:
    arr = PDBFile.read(mini_interface_pdb).get_structure(model=1)
    arr.chain_id = np.where(arr.chain_id == "H", "HL", arr.chain_id)
    cif_path = tmp_path / "multichar_hl.cif"
    cif_file = pdbx.CIFFile()
    pdbx.set_structure(cif_file, arr)
    cif_file.write(cif_path)

    runner = CliRunner()

    # 1. --check with rounds > 1 must fail fast with exit 3 and JSON on stderr.
    res_r2 = runner.invoke(
        app,
        [
            "optimize",
            str(cif_path),
            "--paratope",
            "HL",
            "--antigen",
            "A",
            "--rounds",
            "2",
            "--device",
            "cpu",
            "--check",
            "--json",
        ],
    )
    assert res_r2.exit_code == 3
    assert res_r2.stdout == ""
    err_r2 = json.loads(res_r2.stderr)
    assert err_r2["error_code"] == "VALIDATION_ERROR"
    assert err_r2["exit_code"] == 3

    # 2. --check with rounds == 1 and --output-dir must also fail fast with exit 3.
    out_dir = tmp_path / "opt_hl_out"
    res_r1_out = runner.invoke(
        app,
        [
            "optimize",
            str(cif_path),
            "--paratope",
            "HL",
            "--antigen",
            "A",
            "--rounds",
            "1",
            "--output-dir",
            str(out_dir),
            "--device",
            "cpu",
            "--check",
            "--json",
        ],
    )
    assert res_r1_out.exit_code == 3
    assert res_r1_out.stdout == ""
    err_r1_out = json.loads(res_r1_out.stderr)
    assert err_r1_out["error_code"] == "VALIDATION_ERROR"
    assert err_r1_out["exit_code"] == 3

    # 3. Full run with --output-dir must return exit 3 JSON on stderr (never unhandled BadStructureError).
    res_run = runner.invoke(
        app,
        [
            "optimize",
            str(cif_path),
            "--paratope",
            "HL",
            "--antigen",
            "A",
            "--positions",
            "HL:3",
            "--allowed-aas",
            "A,W",
            "--rounds",
            "1",
            "--beam-width",
            "1",
            "--protocol",
            "single_frame",
            "--max-min-iter",
            "5",
            "--gam",
            "none",
            "--no-require-improvement",
            "--output-dir",
            str(out_dir),
            "--device",
            "cpu",
            "--json",
        ],
    )
    assert res_run.exit_code == 3
    assert res_run.stdout == ""
    err_run = json.loads(res_run.stderr)
    assert err_run["error_code"] == "VALIDATION_ERROR"
    assert err_run["exit_code"] == 3

    # 4. --check with rounds == 1 and no --output-dir (no PDB export) succeeds.
    res_r1_no_out = runner.invoke(
        app,
        [
            "optimize",
            str(cif_path),
            "--paratope",
            "HL",
            "--antigen",
            "A",
            "--positions",
            "HL:3",
            "--allowed-aas",
            "A,W",
            "--rounds",
            "1",
            "--device",
            "cpu",
            "--check",
            "--json",
        ],
    )
    assert res_r1_no_out.exit_code == 0, res_r1_no_out.stderr
    assert json.loads(res_r1_no_out.stdout)["designable_positions"] == ["HL:3"]
