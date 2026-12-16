from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "boundry.cli", *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_cli_manual_protocols_and_score_protocol_flags(
    mini_interface_pdb: Path,
    tmp_path: Path,
):
    res_manual = _run_cli("manual", "protocols")
    assert res_manual.returncode == 0
    assert res_manual.stderr == ""
    assert not ANSI_RE.search(res_manual.stdout)
    for token in (
        "single_frame",
        "A-gbn2",
        "A-tip3p",
        "B-35k",
        "B-short",
        "B-mala",
        "C-pre",
        "C-post",
        "D-gbn2",
        "D-tip3p",
        "--cache-dir",
        "fa_ljatr",
        "fa_ljrep",
    ):
        assert token in res_manual.stdout, f"Missing {token!r} in `boundry manual protocols`"
    assert "fa_atr" not in res_manual.stdout

    res_schemas = _run_cli("manual", "schemas")
    assert res_schemas.returncode == 0
    assert "has_tmol_cuda" in res_schemas.stdout

    res_runtime = _run_cli("runtime", "--device", "cpu", "--json")
    assert res_runtime.returncode == 0
    runtime_payload = json.loads(res_runtime.stdout)
    assert "has_tmol_cuda" in runtime_payload

    cache_dir = tmp_path / "cli_cache"
    res_score = _run_cli(
        "score",
        str(mini_interface_pdb),
        "--paratope",
        "H",
        "--antigen",
        "A",
        "--mutations",
        "H:A3A,H:A3W",
        "--protocol",
        "C-pre",
        "--num-frames",
        "2",
        "--cache-dir",
        str(cache_dir),
        "--seed",
        "7",
        "--device",
        "cpu",
        "--json",
    )
    assert res_score.returncode == 0, res_score.stderr
    assert not ANSI_RE.search(res_score.stdout)
    records = json.loads(res_score.stdout)
    assert len(records) == 2
    assert len(records[0]["per_frame_ddg"]) == 2
    assert len(records[1]["per_frame_ddg"]) == 2
    assert abs(records[0]["ddg_raw"]) < 1e-3
    assert list(cache_dir.glob("*.tensors.npz"))
    assert list(cache_dir.glob("*.meta.json"))

    # Repeat invocation hits the populated cache and yields identical values.
    res_repeat = _run_cli(
        "score",
        str(mini_interface_pdb),
        "--paratope",
        "H",
        "--antigen",
        "A",
        "--mutations",
        "H:A3A,H:A3W",
        "--protocol",
        "C-pre",
        "--num-frames",
        "2",
        "--cache-dir",
        str(cache_dir),
        "--seed",
        "7",
        "--device",
        "cpu",
        "--json",
    )
    assert res_repeat.returncode == 0, res_repeat.stderr
    assert json.loads(res_repeat.stdout) == records

    # Invalid protocol fails fast with exit 3 both during scoring and during --check.
    for extra_flags in ([], ["--check"]):
        res_bad = _run_cli(
            "score",
            str(mini_interface_pdb),
            "--paratope",
            "H",
            "--antigen",
            "A",
            "--mutations",
            "H:A3A",
            "--protocol",
            "invalid_proto",
            "--device",
            "cpu",
            *extra_flags,
            "--json",
        )
        assert res_bad.returncode == 3
        assert res_bad.stdout == ""
        err_payload = json.loads(res_bad.stderr)
        assert err_payload["error_code"] == "VALIDATION_ERROR"
        assert err_payload["exit_code"] == 3

    # Valid --check with --protocol and --num-frames succeeds cleanly.
    res_check = _run_cli(
        "score",
        str(mini_interface_pdb),
        "--paratope",
        "H",
        "--antigen",
        "A",
        "--mutations",
        "H:A3A",
        "--protocol",
        "C-pre",
        "--num-frames",
        "2",
        "--device",
        "cpu",
        "--check",
        "--json",
    )
    assert res_check.returncode == 0
    check_payload = json.loads(res_check.stdout)
    assert check_payload["num_mutations"] == 1
