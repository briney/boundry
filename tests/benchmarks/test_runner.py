from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import boundry.benchmarks.runner as runner_mod
from boundry.benchmarks.metrics import ProtocolLeaderboardRow, evaluate_predictions
from boundry.benchmarks.runner import (
    BenchmarkRunConfig,
    BenchmarkShardPreflight,
    BenchmarkShardSummary,
    BenchmarkSummaryReport,
    check_benchmark_shard,
    run_benchmark_shard,
    summarize_benchmark_runs,
)
from boundry.benchmarks.skempi import load_benchmark_entries
from boundry.core.errors import RuntimeEnvironmentError, ValidationError
from boundry.core.prep import prepare_complex
from boundry.core.types import ComplexSpec, HetatmPolicy
from boundry.ensembles.base import TmolBackrubConfig, TmolFastRelaxConfig
from boundry.scoring.shell import group_mutations_by_shell
from boundry.workflows.score import _extract_heavy_coords_and_blocks


def _write_skempi_csv(csv_path: Path, rows: list[list[str]]) -> None:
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
    lines = [";".join(header), *[";".join(row) for row in rows]]
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_complex_level_sharding_partitions_all_complexes_without_splitting_any_complex(
    tmp_path: Path,
    mini_interface_pdb: Path,
) -> None:
    data_dir = tmp_path / "bench_data"
    pdbs_dir = data_dir / "pdbs"
    pdbs_dir.mkdir(parents=True)
    pdb_text = mini_interface_pdb.read_text(encoding="utf-8")

    complexes = [
        ("1AAA", "H", "A", ["AH3W", "YH2F", "VH7A"]),
        ("1BBB", "H", "A", ["AH3G", "DH4A"]),
        ("1CCC", "H", "A", ["AH3Y", "LH5A", "KH6A"]),
        ("1DDD", "H", "A", ["SH1A", "AH3L"]),
    ]
    csv_rows: list[list[str]] = []
    for pdb_id, p_chain, a_chain, muts in complexes:
        (pdbs_dir / f"{pdb_id}.pdb").write_text(pdb_text, encoding="utf-8")
        for idx, mut in enumerate(muts):
            kd_mut = f"{(idx + 2):.1f}e-8"
            csv_rows.append(
                [
                    f"{pdb_id}_{p_chain}_{a_chain}",
                    mut,
                    "AB/AG",
                    "",
                    kd_mut,
                    "1.0e-9",
                    "298",
                    "Antibody Fab",
                    "Target Antigen",
                ]
            )
    _write_skempi_csv(data_dir / "skempi_v2.csv", csv_rows)

    cfg0 = BenchmarkRunConfig(
        data_dir=data_dir,
        output_dir=tmp_path / "out",
        split="ab_ag",
        protocols=("C-pre",),
        num_frames_list=(1,),
        shard_index=0,
        num_shards=2,
    )
    cfg1 = BenchmarkRunConfig(
        data_dir=data_dir,
        output_dir=tmp_path / "out",
        split="ab_ag",
        protocols=("C-pre",),
        num_frames_list=(1,),
        shard_index=1,
        num_shards=2,
    )

    pre0 = check_benchmark_shard(cfg0)
    pre1 = check_benchmark_shard(cfg1)
    assert isinstance(pre0, BenchmarkShardPreflight)
    assert pre0.total_complexes == 4
    assert pre1.total_complexes == 4
    assert pre0.shard_complexes == 2
    assert pre1.shard_complexes == 2
    assert pre0.shard_mutations + pre1.shard_mutations == 10
    assert pre0.protocols == ("C-pre",)
    assert pre0.num_frames_list == (1,)

    # Sorted complexes: 1AAA (3), 1BBB (2), 1CCC (3), 1DDD (2)
    # Even shard 0 -> 1AAA + 1CCC (6 muts); odd shard 1 -> 1BBB + 1DDD (4 muts).
    assert pre0.shard_mutations == 6
    assert pre1.shard_mutations == 4

    # Check 4-way sharding keeps every complex's mutations intact on a single shard.
    single_counts = sorted(
        check_benchmark_shard(
            BenchmarkRunConfig(
                data_dir=data_dir,
                output_dir=tmp_path / "out",
                split="ab_ag",
                shard_index=s_idx,
                num_shards=4,
            )
        ).shard_mutations
        for s_idx in range(4)
    )
    assert single_counts == [2, 2, 3, 3]

    # Invalid shard bounds must raise ValidationError.
    with pytest.raises(ValidationError):
        BenchmarkRunConfig(
            data_dir=data_dir,
            output_dir=tmp_path / "out",
            shard_index=2,
            num_shards=2,
        )
    with pytest.raises(ValidationError):
        BenchmarkRunConfig(
            data_dir=data_dir,
            output_dir=tmp_path / "out",
            shard_index=-1,
            num_shards=2,
        )
    with pytest.raises(ValidationError):
        BenchmarkRunConfig(
            data_dir=data_dir,
            output_dir=tmp_path / "out",
            shard_index=0,
            num_shards=0,
        )


def test_run_benchmark_shard_atomic_checkpoint_resume_ignores_tmp_and_records_errors(
    tmp_path: Path,
    mini_interface_pdb: Path,
) -> None:
    data_dir = tmp_path / "bench_data"
    pdbs_dir = data_dir / "pdbs"
    pdbs_dir.mkdir(parents=True)
    (pdbs_dir / "1MNI.pdb").write_text(
        mini_interface_pdb.read_text(encoding="utf-8"), encoding="utf-8"
    )
    (pdbs_dir / "9BAD.pdb").write_text("NOT A VALID PDB FILE\n", encoding="utf-8")

    _write_skempi_csv(
        data_dir / "skempi_v2.csv",
        [
            [
                "1MNI_H_A",
                "AH3W",
                "AB/AG",
                "",
                "5.0e-8",
                "1.0e-9",
                "298",
                "Antibody Fab",
                "Target Antigen",
            ],
            [
                "1MNI_H_A",
                "AH3G",
                "AB/AG",
                "",
                "2.0e-9",
                "1.0e-9",
                "298",
                "Antibody Fab",
                "Target Antigen",
            ],
            [
                "9BAD_H_A",
                "AH3W",
                "AB/AG",
                "",
                "1.0e-8",
                "1.0e-9",
                "298",
                "Antibody Fab",
                "Target Antigen",
            ],
        ],
    )

    out_dir = tmp_path / "run_out"
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    # Seed stale/preempted .tmp files that must be ignored on resume and summary.
    leftover_tmp = ckpt_dir / "single_frame__n1__1MNI_H_A.json.tmp"
    leftover_tmp.write_text("{corrupt partial tmp", encoding="utf-8")

    cfg = BenchmarkRunConfig(
        data_dir=data_dir,
        output_dir=out_dir,
        split="ab_ag",
        protocols=("single_frame", "C-pre"),
        num_frames_list=(1,),
        cache_dir=tmp_path / "ensemble_cache",
        shard_index=0,
        num_shards=1,
        hetatm_policy=HetatmPolicy.WARN_AND_STRIP,
        on_complex_error="record",
        resume=True,
        max_min_iter=5,
        seed=0,
        device="cpu",
    )

    summary1 = run_benchmark_shard(cfg)
    assert isinstance(summary1, BenchmarkShardSummary)
    assert summary1.completed_checkpoints == 2
    assert summary1.skipped_checkpoints == 0
    assert summary1.failed_complexes == 1
    assert len(summary1.checkpoint_paths) == 2
    assert leftover_tmp.exists()

    for ckpt_path in summary1.checkpoint_paths:
        assert ckpt_path.is_file()
        assert ckpt_path.suffix == ".json"
        payload = json.loads(ckpt_path.read_text(encoding="utf-8"))
        assert payload["split"] == "ab_ag"
        assert payload["num_frames"] == 1
        assert payload["complex_key"] == "1MNI_H_A"
        assert payload["phase1_seconds"] >= 0.0
        assert payload["phase2_seconds"] >= 0.0
        records = payload["records"]
        assert len(records) == 2
        for rec in records:
            assert np.isfinite(rec["ddg_raw"])
            assert np.isfinite(rec["ddg_stability_raw"])
            assert isinstance(rec["per_term_interface_deltas"], dict)
            assert isinstance(rec["per_term_stability_deltas"], dict)

    errors_path = out_dir / "errors_shard_0.jsonl"
    assert errors_path.is_file()
    error_lines = [json.loads(line) for line in errors_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(error_lines) == 1
    assert error_lines[0]["complex_key"] == "9BAD_H_A"

    # Second call with resume=True must skip both completed checkpoints.
    summary2 = run_benchmark_shard(cfg)
    assert summary2.skipped_checkpoints == 2
    assert summary2.completed_checkpoints == 0
    assert summary2.failed_complexes == 1

    # Verify on_complex_error="raise" aborts when encountering the corrupt complex.
    raise_cfg = BenchmarkRunConfig(
        data_dir=data_dir,
        output_dir=out_dir,
        split="ab_ag",
        protocols=("single_frame",),
        num_frames_list=(1,),
        on_complex_error="raise",
        resume=True,
        max_min_iter=5,
        device="cpu",
    )
    with pytest.raises(ValidationError):
        run_benchmark_shard(raise_cfg)


def test_per_site_shell_mode_passes_8a_shell_as_active_region_to_protocol_b(
    tmp_path: Path,
    mini_interface_pdb: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir = tmp_path / "bench_data"
    pdbs_dir = data_dir / "pdbs"
    pdbs_dir.mkdir(parents=True)
    pdb_file = pdbs_dir / "1MNI.pdb"
    pdb_file.write_text(mini_interface_pdb.read_text(encoding="utf-8"), encoding="utf-8")

    # SH1A (N-term) and VH7A (far end of chain H) occupy distinct 8.0 A shells.
    _write_skempi_csv(
        data_dir / "skempi_v2.csv",
        [
            [
                "1MNI_H_A",
                "SH1A",
                "AB/AG",
                "",
                "2.0e-8",
                "1.0e-9",
                "298",
                "Antibody Fab",
                "Target Antigen",
            ],
            [
                "1MNI_H_A",
                "VH7A",
                "AB/AG",
                "",
                "5.0e-9",
                "1.0e-9",
                "298",
                "Antibody Fab",
                "Target Antigen",
            ],
        ],
    )

    prepared = prepare_complex(
        ComplexSpec(structure_path=pdb_file, paratope_chains=("H",), antigen_chains=("A",)),
        hetatm_policy=HetatmPolicy.WARN_AND_STRIP,
    )
    heavy_coords, heavy_block_idx = _extract_heavy_coords_and_blocks(prepared)
    from boundry.benchmarks.skempi import load_benchmark_entries

    entries = load_benchmark_entries(data_dir, split="ab_ag")
    expected_groups = group_mutations_by_shell(
        mutation_sets=[e.mutation_set for e in entries],
        numbering_map=prepared.numbering_map,
        heavy_coords=heavy_coords,
        heavy_block_idx=heavy_block_idx,
        radius_angstrom=8.0,
    )
    assert len(expected_groups) == 2
    expected_shells = [g.shell_indices for g in expected_groups]

    captured_active_regions: list[frozenset[int] | None] = []
    real_generate = runner_mod._generate_from_prepared

    def spy_generate(
        prep_arg: Any,
        proto_cfg: Any,
        device: Any,
        *,
        active_region: frozenset[int] | None = None,
        cache: Any = None,
    ) -> Any:
        captured_active_regions.append(active_region)
        return real_generate(
            prep_arg,
            proto_cfg,
            device,
            active_region=active_region,
            cache=cache,
        )

    monkeypatch.setattr(runner_mod, "_generate_from_prepared", spy_generate)

    out_dir = tmp_path / "per_site_out"
    backrub_cfg = TmolBackrubConfig(num_frames=1, num_steps=4, settle_max_iter=5, seed=0)
    summary = run_benchmark_shard(
        BenchmarkRunConfig(
            data_dir=data_dir,
            output_dir=out_dir,
            split="ab_ag",
            protocols=(backrub_cfg,),
            num_frames_list=(1,),
            per_site_shell=True,
            max_min_iter=5,
            device="cpu",
        )
    )

    assert summary.completed_checkpoints == 1
    assert summary.failed_complexes == 0
    assert len(captured_active_regions) == 2
    assert all(isinstance(reg, frozenset) for reg in captured_active_regions)
    assert captured_active_regions == expected_shells

    ckpt_path = summary.checkpoint_paths[0]
    assert "per_site_shell" in ckpt_path.name
    assert "+" not in ckpt_path.name
    payload = json.loads(ckpt_path.read_text(encoding="utf-8"))
    assert payload["protocol_label"] == "tmol_backrub+per_site_shell"
    assert payload["per_site_shell"] is True
    assert len(payload["records"]) == 2


def _write_synthetic_checkpoint(
    ckpt_dir: Path,
    *,
    split: str,
    protocol_label: str,
    protocol_id: str,
    num_frames: int,
    complex_key: str,
    cluster_id: str,
    phase1_seconds: float,
    phase2_seconds: float,
    n_mutations: int,
    seed: int,
    noise_scale: float,
) -> Path:
    rng = np.random.default_rng(seed)
    pdb_id, para_str, anti_str = complex_key.split("_")
    records: list[dict[str, Any]] = []
    for idx in range(n_mutations):
        fa_ljatr = float(rng.uniform(-3.0, 3.0))
        fa_ljrep = float(rng.uniform(-2.0, 2.0))
        fa_elec = float(rng.uniform(-1.5, 1.5))
        stab_atr = float(rng.uniform(-1.0, 1.0))
        ddg_exp = float(0.8 * fa_ljatr + 0.4 * np.tanh(fa_ljrep) - 0.5 * fa_elec - 1.0 + rng.normal(0.0, 0.05))
        ddg_raw = float(ddg_exp + rng.normal(0.0, noise_scale) + 0.5)
        ddg_stab = float(stab_atr)
        records.append(
            {
                "entry_id": f"skempi_v2:{pdb_id}:{para_str}_{anti_str}:H:{idx + 1}:ALA->TRP",
                "pdb_id": pdb_id,
                "paratope_chains": list(para_str),
                "antigen_chains": list(anti_str),
                "cluster_id": cluster_id,
                "ddg_exp": ddg_exp,
                "is_censored": False,
                "is_single_point": idx % 2 == 0,
                "is_multi_point": idx % 2 == 1,
                "is_small_to_large": idx % 3 == 0,
                "is_affinity_improving": ddg_exp <= -1.0,
                "ddg_raw": ddg_raw,
                "ddg_stability_raw": ddg_stab,
                "ddg_std": 0.1,
                "ddg_sem": 0.05,
                "ddg_median": ddg_raw,
                "per_term_interface_deltas": {
                    "fa_ljatr": fa_ljatr,
                    "fa_ljrep": fa_ljrep,
                    "fa_elec": fa_elec,
                },
                "per_term_stability_deltas": {
                    "fa_ljatr": stab_atr,
                },
            }
        )

    payload = {
        "schema_version": "1.0",
        "split": split,
        "protocol_label": protocol_label,
        "protocol_id": protocol_id,
        "num_frames": num_frames,
        "complex_key": complex_key,
        "phase1_seconds": phase1_seconds,
        "phase2_seconds": phase2_seconds,
        "cache_hit": False,
        "per_site_shell": False,
        "records": records,
    }
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    path = ckpt_dir / f"{protocol_label}__n{num_frames}__{complex_key}.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def test_summarize_benchmark_runs_produces_raw_leaderboards_and_pareto_artifacts(
    tmp_path: Path,
) -> None:
    skempi_runs = tmp_path / "skempi_runs"
    ckpt_dir = skempi_runs / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    (ckpt_dir / "ignored_partial.json.tmp").write_text("{broken", encoding="utf-8")

    # 6 distinct clusters, 5 mutations each, across 2 protocols (C-pre fast & slightly noisier; D-gbn2 slower & cleaner).
    for c_idx in range(6):
        pdb_id = f"1C{c_idx:02d}"
        ckey = f"{pdb_id}_H_A"
        cid = f"cluster_{c_idx}"
        _write_synthetic_checkpoint(
            ckpt_dir,
            split="skempi_all",
            protocol_label="C-pre",
            protocol_id="C-pre",
            num_frames=35,
            complex_key=ckey,
            cluster_id=cid,
            phase1_seconds=5.0,
            phase2_seconds=0.5,
            n_mutations=5,
            seed=100 + c_idx,
            noise_scale=0.6,
        )
        _write_synthetic_checkpoint(
            ckpt_dir,
            split="skempi_all",
            protocol_label="D-gbn2",
            protocol_id="D-gbn2",
            num_frames=35,
            complex_key=ckey,
            cluster_id=cid,
            phase1_seconds=40.0,
            phase2_seconds=1.5,
            n_mutations=5,
            seed=200 + c_idx,
            noise_scale=0.08,
        )

    parent_summary_dir = tmp_path / "parent_summary"
    report = summarize_benchmark_runs(
        skempi_runs,
        parent_summary_dir,
        min_complex_mutations=3,
    )

    assert isinstance(report, BenchmarkSummaryReport)
    assert len(report.rows) == 2
    assert all(isinstance(row, ProtocolLeaderboardRow) for row in report.rows)
    heads_by_proto = {
        (row.protocol_label, row.scoring_head) for row in report.rows
    }
    assert heads_by_proto == {
        ("C-pre", "raw"),
        ("D-gbn2", "raw"),
    }

    assert report.pareto_rows
    assert any(row.on_pareto_frontier for row in report.rows)
    assert sum(1 for row in report.rows if row.on_pareto_frontier) == len(report.pareto_rows)

    for path in (
        report.leaderboard_md_path,
        report.leaderboard_csv_path,
        report.predictions_csv_path,
        report.summary_json_path,
    ):
        assert path.is_file()

    md_text = report.leaderboard_md_path.read_text(encoding="utf-8")
    assert "C-pre" in md_text
    assert "D-gbn2" in md_text
    assert "\x1b[" not in md_text

    with report.leaderboard_csv_path.open("r", encoding="utf-8", newline="") as handle:
        lb_rows = list(csv.DictReader(handle))
    assert len(lb_rows) == 2
    assert {r["scoring_head"] for r in lb_rows} == {"raw"}

    with report.predictions_csv_path.open("r", encoding="utf-8", newline="") as handle:
        pred_rows = list(csv.DictReader(handle))
    assert len(pred_rows) == 60  # 2 protocols * 6 complexes * 5 mutations
    assert tuple(pred_rows[0].keys()) == (
        "split",
        "protocol_label",
        "protocol_id",
        "num_frames",
        "complex_key",
        "entry_id",
        "pdb_id",
        "cluster_id",
        "ddg_exp",
        "is_censored",
        "is_single_point",
        "is_multi_point",
        "is_small_to_large",
        "is_affinity_improving",
        "ddg_raw",
        "ddg_stability_raw",
        "ddg_std",
        "ddg_sem",
        "ddg_median",
    )

    summary_payload = json.loads(report.summary_json_path.read_text(encoding="utf-8"))
    assert len(summary_payload["leaderboard"]) == 2
    assert len(summary_payload["pareto_frontier"]) == len(report.pareto_rows)

    ab_runs = tmp_path / "ab_runs"
    ab_ckpt_dir = ab_runs / "checkpoints"
    for c_idx in range(4):
        pdb_id = f"2A{c_idx:02d}"
        ckey = f"{pdb_id}_HL_A"
        cid = f"ab_cluster_{c_idx}"
        _write_synthetic_checkpoint(
            ab_ckpt_dir,
            split="ab_ag",
            protocol_label="C-pre",
            protocol_id="C-pre",
            num_frames=35,
            complex_key=ckey,
            cluster_id=cid,
            phase1_seconds=6.0,
            phase2_seconds=0.5,
            n_mutations=4,
            seed=300 + c_idx,
            noise_scale=0.3,
        )

    ab_report = summarize_benchmark_runs(
        ab_runs,
        tmp_path / "ab_summary",
        min_complex_mutations=3,
    )
    assert len(ab_report.rows) == 1
    assert ab_report.rows[0].scoring_head == "raw"


def test_benchmarks_reexports_and_runner_edge_cases(
    tmp_path: Path,
    mini_interface_pdb: Path,
) -> None:
    import boundry.benchmarks as bench_pkg

    for name in (
        "BenchmarkRunConfig",
        "BenchmarkShardPreflight",
        "BenchmarkShardSummary",
        "BenchmarkSummaryReport",
        "check_benchmark_shard",
        "run_benchmark_shard",
        "summarize_benchmark_runs",
        "evaluate_stratified_predictions",
        "compute_pareto_frontier",
        "load_benchmark_entries",
    ):
        assert hasattr(bench_pkg, name), f"Missing boundry.benchmarks.{name}"

    data_dir = tmp_path / "bench_data"
    pdbs_dir = data_dir / "pdbs"
    pdbs_dir.mkdir(parents=True)
    (pdbs_dir / "1MNI.pdb").write_text(
        mini_interface_pdb.read_text(encoding="utf-8"), encoding="utf-8"
    )
    _write_skempi_csv(
        data_dir / "skempi_v2.csv",
        [["1MNI_H_A", "AH3W", "AB/AG", "", "5.0e-8", "1.0e-9", "298", "Fab", "Antigen"]],
    )

    preflight = check_benchmark_shard(
        BenchmarkRunConfig(
            data_dir=data_dir,
            output_dir=tmp_path / "out",
            protocols=("B-35k", "C-pre"),
            num_frames_list=(5,),
            per_site_shell=True,
        )
    )
    assert preflight.protocols == ("B-35k+per_site_shell", "C-pre")

    # Single-cluster censored + uncensored checkpoints placed directly in runs_dir
    direct_runs = tmp_path / "direct_runs"
    direct_runs.mkdir()
    _write_synthetic_checkpoint(
        direct_runs,
        split="ab_ag",
        protocol_label="C-pre",
        protocol_id="C-pre",
        num_frames=5,
        complex_key="1MNI_H_A",
        cluster_id="single_cluster",
        phase1_seconds=1.0,
        phase2_seconds=0.2,
        n_mutations=4,
        seed=42,
        noise_scale=0.1,
    )

    direct_report = summarize_benchmark_runs(
        direct_runs,
        tmp_path / "direct_out",
    )
    assert len(direct_report.rows) == 1
    assert direct_report.rows[0].scoring_head == "raw"

    # Multi-cluster with censored row: censored row stays in predictions.csv
    cens_runs = tmp_path / "cens_runs"
    for c_idx in range(3):
        p = _write_synthetic_checkpoint(
            cens_runs / "checkpoints",
            split="ab_ag",
            protocol_label="C-pre",
            protocol_id="C-pre",
            num_frames=5,
            complex_key=f"1X{c_idx:02d}_H_A",
            cluster_id=f"c_{c_idx}",
            phase1_seconds=1.0,
            phase2_seconds=0.2,
            n_mutations=4,
            seed=70 + c_idx,
            noise_scale=0.1,
        )
        if c_idx == 0:
            payload = json.loads(p.read_text(encoding="utf-8"))
            payload["records"][0]["is_censored"] = True
            payload["records"][0]["censor_direction"] = "gt"
            payload["records"][0]["ddg_exp"] = 3.0
            p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    cens_report = summarize_benchmark_runs(
        cens_runs,
        tmp_path / "cens_out",
        min_complex_mutations=3,
    )
    assert len(cens_report.rows) == 1
    with cens_report.predictions_csv_path.open("r", encoding="utf-8", newline="") as handle:
        pred_rows = list(csv.DictReader(handle))
    cens_pred_rows = [r for r in pred_rows if r["is_censored"] == "True"]
    assert len(cens_pred_rows) == 1
    assert cens_pred_rows[0]["ddg_raw"] != ""

    # Error validation guards
    with pytest.raises(ValidationError):
        summarize_benchmark_runs(tmp_path / "missing_runs", tmp_path / "out")
    file_target = tmp_path / "not_a_dir.txt"
    file_target.write_text("x", encoding="utf-8")
    with pytest.raises(ValidationError):
        summarize_benchmark_runs(cens_runs, file_target)


def test_resume_validates_split_and_task_metadata(
    tmp_path: Path,
    mini_interface_pdb: Path,
) -> None:
    data_dir = tmp_path / "bench_data"
    pdbs_dir = data_dir / "pdbs"
    pdbs_dir.mkdir(parents=True)
    (pdbs_dir / "1MNI.pdb").write_text(
        mini_interface_pdb.read_text(encoding="utf-8"), encoding="utf-8"
    )
    _write_skempi_csv(
        data_dir / "skempi_v2.csv",
        [
            [
                "1MNI_H_A",
                "AH3W",
                "AB/AG",
                "",
                "5.0e-8",
                "1.0e-9",
                "298",
                "Antibody Fab",
                "Target Antigen",
            ],
        ],
    )

    out_dir = tmp_path / "shared_out"
    res_ab = run_benchmark_shard(
        BenchmarkRunConfig(
            data_dir=data_dir,
            output_dir=out_dir,
            split="ab_ag",
            protocols=("single_frame",),
            num_frames_list=(1,),
            max_min_iter=5,
            resume=True,
            device="cpu",
        )
    )
    assert res_ab.completed_checkpoints == 1
    assert res_ab.skipped_checkpoints == 0

    # Reusing the same output_dir for another split must raise ValidationError (both resume=True/False).
    for resume_flag in (True, False):
        with pytest.raises(ValidationError, match="separate --output-dir|conflicts with configured split"):
            run_benchmark_shard(
                BenchmarkRunConfig(
                    data_dir=data_dir,
                    output_dir=out_dir,
                    split="skempi_all",
                    protocols=("single_frame",),
                    num_frames_list=(1,),
                    max_min_iter=5,
                    resume=resume_flag,
                    device="cpu",
                )
            )

    # Mismatched entry_ids (dataset updated with a 2nd mutation) must not silently resume.
    _write_skempi_csv(
        data_dir / "skempi_v2.csv",
        [
            [
                "1MNI_H_A",
                "AH3W",
                "AB/AG",
                "",
                "5.0e-8",
                "1.0e-9",
                "298",
                "Antibody Fab",
                "Target Antigen",
            ],
            [
                "1MNI_H_A",
                "YH2F",
                "AB/AG",
                "",
                "2.0e-8",
                "1.0e-9",
                "298",
                "Antibody Fab",
                "Target Antigen",
            ],
        ],
    )
    res_updated = run_benchmark_shard(
        BenchmarkRunConfig(
            data_dir=data_dir,
            output_dir=out_dir,
            split="ab_ag",
            protocols=("single_frame",),
            num_frames_list=(1,),
            max_min_iter=5,
            resume=True,
            device="cpu",
        )
    )
    assert res_updated.skipped_checkpoints == 0
    assert res_updated.completed_checkpoints == 1
    updated_payload = json.loads(res_updated.checkpoint_paths[0].read_text(encoding="utf-8"))
    assert len(updated_payload["records"]) == 2

    # Mismatched per_site_shell flag inside existing checkpoint must also invalidate resume.
    updated_payload["per_site_shell"] = True
    res_updated.checkpoint_paths[0].write_text(
        json.dumps(updated_payload, indent=2) + "\n", encoding="utf-8"
    )
    res_stale = run_benchmark_shard(
        BenchmarkRunConfig(
            data_dir=data_dir,
            output_dir=out_dir,
            split="ab_ag",
            protocols=("single_frame",),
            num_frames_list=(1,),
            max_min_iter=5,
            resume=True,
            device="cpu",
        )
    )
    assert res_stale.skipped_checkpoints == 0
    assert res_stale.completed_checkpoints == 1


def test_summarize_benchmark_runs_computes_per_split_pareto_frontier(
    tmp_path: Path,
) -> None:
    runs_dir = tmp_path / "multi_split_runs"
    ckpt_dir = runs_dir / "checkpoints"

    # zemu: fast (1s P1) and clean (low noise -> high r)
    # ab_ag: slower (60s P1) and noisier (lower r -> strictly dominated if compared globally against zemu)
    for c_idx in range(4):
        _write_synthetic_checkpoint(
            ckpt_dir,
            split="zemu",
            protocol_label="C-pre",
            protocol_id="C-pre",
            num_frames=10,
            complex_key=f"1Z{c_idx:02d}_H_A",
            cluster_id=f"z_cluster_{c_idx}",
            phase1_seconds=1.0,
            phase2_seconds=0.05,
            n_mutations=4,
            seed=10 + c_idx,
            noise_scale=0.02,
        )
        _write_synthetic_checkpoint(
            ckpt_dir,
            split="zemu",
            protocol_label="D-gbn2",
            protocol_id="D-gbn2",
            num_frames=10,
            complex_key=f"1Z{c_idx:02d}_H_A",
            cluster_id=f"z_cluster_{c_idx}",
            phase1_seconds=5.0,
            phase2_seconds=0.1,
            n_mutations=4,
            seed=20 + c_idx,
            noise_scale=0.01,
        )
        _write_synthetic_checkpoint(
            ckpt_dir,
            split="ab_ag",
            protocol_label="C-pre",
            protocol_id="C-pre",
            num_frames=10,
            complex_key=f"2A{c_idx:02d}_H_A",
            cluster_id=f"a_cluster_{c_idx}",
            phase1_seconds=60.0,
            phase2_seconds=2.0,
            n_mutations=4,
            seed=30 + c_idx,
            noise_scale=1.5,
        )
        _write_synthetic_checkpoint(
            ckpt_dir,
            split="ab_ag",
            protocol_label="D-gbn2",
            protocol_id="D-gbn2",
            num_frames=10,
            complex_key=f"2A{c_idx:02d}_H_A",
            cluster_id=f"a_cluster_{c_idx}",
            phase1_seconds=120.0,
            phase2_seconds=3.0,
            n_mutations=4,
            seed=40 + c_idx,
            noise_scale=0.5,
        )

    report = summarize_benchmark_runs(
        runs_dir,
        tmp_path / "multi_split_summary",
        min_complex_mutations=3,
    )

    ab_rows = [r for r in report.rows if r.split == "ab_ag"]
    zemu_rows = [r for r in report.rows if r.split == "zemu"]
    assert len(ab_rows) == 2
    assert len(zemu_rows) == 2

    # Confirm ab_ag would be strictly dominated by zemu under a global Pareto frontier.
    assert max(r.overall.per_complex_mean_pearson_r or -1.0 for r in ab_rows) < min(
        r.overall.per_complex_mean_pearson_r or -1.0 for r in zemu_rows
    )
    assert min(r.throughput.warm_100_seconds_per_mutation for r in ab_rows) > max(
        r.throughput.warm_100_seconds_per_mutation for r in zemu_rows
    )

    # Yet both splits retain their own Pareto frontier rows.
    ab_pareto = [r for r in ab_rows if r.on_pareto_frontier]
    zemu_pareto = [r for r in zemu_rows if r.on_pareto_frontier]
    assert len(ab_pareto) >= 1
    assert len(zemu_pareto) >= 1
    assert {r.split for r in report.pareto_rows} == {"ab_ag", "zemu"}
    assert len(report.pareto_rows) == len(ab_pareto) + len(zemu_pareto)


def test_cross_dataset_pdb_id_case_shares_complex_key_and_metrics_group(
    tmp_path: Path,
    mini_interface_pdb: Path,
) -> None:
    data_dir = tmp_path / "bench_data"
    pdbs_dir = data_dir / "pdbs"
    pdbs_dir.mkdir(parents=True)
    (pdbs_dir / "1VFB.pdb").write_text(
        mini_interface_pdb.read_text(encoding="utf-8"), encoding="utf-8"
    )

    _write_skempi_csv(
        data_dir / "skempi_v2.csv",
        [
            ["1VFB_H_A", "AH3W", "AB/AG", "", "5.0e-8", "1.0e-9", "298", "Fab", "Ag"],
            ["1VFB_H_A", "YH2F", "AB/AG", "", "2.0e-8", "1.0e-9", "298", "Fab", "Ag"],
        ],
    )
    (data_dir / "ab_bind.csv").write_text(
        '#PDB,"Partners(A/B)",Mutation,"ddG(kcal/mol)"\n'
        '1vfb,H/A,"H:V7A",-0.8\n'
        '1vfb,H/A,"H:L5A",1.2\n',
        encoding="utf-8",
    )

    entries = load_benchmark_entries(data_dir, split="ab_ag")
    assert len(entries) == 4
    assert {e.pdb_id for e in entries} == {"1VFB", "1vfb"}
    direct_metrics = evaluate_predictions(
        entries, [e.ddg_exp for e in entries], min_complex_mutations=3
    )
    assert direct_metrics.num_complexes == 1
    assert direct_metrics.num_evaluated_complexes == 1
    assert direct_metrics.per_complex_mean_pearson_r == pytest.approx(1.0)

    out_dir = tmp_path / "runs"
    cfg = BenchmarkRunConfig(
        data_dir=data_dir,
        output_dir=out_dir,
        split="ab_ag",
        protocols=("single_frame",),
        num_frames_list=(1,),
        max_min_iter=5,
        device="cpu",
    )
    preflight = check_benchmark_shard(cfg)
    assert preflight.total_complexes == 1
    assert preflight.shard_complexes == 1
    assert preflight.shard_mutations == 4

    summary = run_benchmark_shard(cfg)
    assert summary.completed_checkpoints == 1
    assert len(summary.checkpoint_paths) == 1
    ckpt_payload = json.loads(summary.checkpoint_paths[0].read_text(encoding="utf-8"))
    assert ckpt_payload["complex_key"] == "1VFB_H_A"
    assert {rec["pdb_id"] for rec in ckpt_payload["records"]} == {"1VFB", "1vfb"}

    report = summarize_benchmark_runs(
        out_dir,
        tmp_path / "summary",
        min_complex_mutations=3,
    )
    assert len(report.rows) == 1
    overall = report.rows[0].overall
    assert overall.num_complexes == 1
    assert overall.num_evaluated_complexes == 1
    assert overall.per_complex_mean_pearson_r is not None


def test_run_benchmark_shard_records_openmm_and_runtime_errors_but_reraises_runtime_env_error(
    tmp_path: Path,
    mini_interface_pdb: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir = tmp_path / "bench_data"
    pdbs_dir = data_dir / "pdbs"
    pdbs_dir.mkdir(parents=True)
    pdb_text = mini_interface_pdb.read_text(encoding="utf-8")
    for pdb_id in ("1AAA", "1BBB", "1CCC", "1DDD"):
        (pdbs_dir / f"{pdb_id}.pdb").write_text(pdb_text, encoding="utf-8")

    _write_skempi_csv(
        data_dir / "skempi_v2.csv",
        [
            ["1AAA_H_A", "AH3W", "AB/AG", "", "5.0e-8", "1.0e-9", "298", "Fab", "Ag"],
            ["1BBB_H_A", "AH3W", "AB/AG", "", "4.0e-8", "1.0e-9", "298", "Fab", "Ag"],
            ["1CCC_H_A", "AH3W", "AB/AG", "", "3.0e-8", "1.0e-9", "298", "Fab", "Ag"],
            ["1DDD_H_A", "AH3W", "AB/AG", "", "2.0e-8", "1.0e-9", "298", "Fab", "Ag"],
        ],
    )

    class OpenMMException(Exception):
        pass

    class OpenMMModuleError(Exception):
        __module__ = "openmm.openmm"

    real_score_task = runner_mod._score_complex_task

    def _mock_score_task(**kwargs: Any) -> Any:
        entries = kwargs["complex_entries"]
        pdb_id = entries[0].pdb_id
        if pdb_id == "1AAA":
            raise OpenMMException("Particle coordinate is nan")
        if pdb_id == "1BBB":
            raise RuntimeError(
                "OpenMM solute residue count (10) does not match prepared.numbering_map (11)."
            )
        if pdb_id == "1CCC":
            raise OpenMMModuleError("OpenMM internal module error")
        return real_score_task(**kwargs)

    monkeypatch.setattr(runner_mod, "_score_complex_task", _mock_score_task)

    out_dir = tmp_path / "out_record"
    summary = run_benchmark_shard(
        BenchmarkRunConfig(
            data_dir=data_dir,
            output_dir=out_dir,
            split="ab_ag",
            protocols=("single_frame",),
            num_frames_list=(1,),
            on_complex_error="record",
            max_min_iter=5,
            device="cpu",
        )
    )
    assert summary.completed_checkpoints == 1
    assert summary.failed_complexes == 3

    errors_path = out_dir / "errors_shard_0.jsonl"
    assert errors_path.is_file()
    err_records = [
        json.loads(line)
        for line in errors_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(err_records) == 3
    by_key = {r["complex_key"]: r for r in err_records}
    assert by_key["1AAA_H_A"]["error_type"] == "OpenMMException"
    assert by_key["1BBB_H_A"]["error_type"] == "RuntimeError"
    assert by_key["1CCC_H_A"]["error_type"] == "OpenMMModuleError"

    # RuntimeEnvironmentError must ALWAYS re-raise immediately, even under on_complex_error="record".
    def _raise_env_error(**_kwargs: Any) -> Any:
        raise RuntimeEnvironmentError("OpenMM CUDA platform is unavailable")

    monkeypatch.setattr(runner_mod, "_score_complex_task", _raise_env_error)
    with pytest.raises(RuntimeEnvironmentError, match="CUDA platform is unavailable"):
        run_benchmark_shard(
            BenchmarkRunConfig(
                data_dir=data_dir,
                output_dir=tmp_path / "out_env_err",
                split="ab_ag",
                protocols=("single_frame",),
                num_frames_list=(1,),
                on_complex_error="record",
                max_min_iter=5,
                device="cpu",
            )
        )


def test_colliding_protocol_labels_reject_distinct_configs_and_dedup_identical(
    tmp_path: Path,
    mini_interface_pdb: Path,
) -> None:
    data_dir = tmp_path / "bench_data"
    pdbs_dir = data_dir / "pdbs"
    pdbs_dir.mkdir(parents=True)
    (pdbs_dir / "1MNI.pdb").write_text(
        mini_interface_pdb.read_text(encoding="utf-8"), encoding="utf-8"
    )
    _write_skempi_csv(
        data_dir / "skempi_v2.csv",
        [["1MNI_H_A", "AH3W", "AB/AG", "", "5.0e-8", "1.0e-9", "298", "Fab", "Ag"]],
    )

    # Identical protocol aliases deduplicate cleanly
    dedup_cfg = BenchmarkRunConfig(
        data_dir=data_dir,
        output_dir=tmp_path / "out_dedup",
        protocols=("C-pre", "tmol_fastrelax"),
        num_frames_list=(1,),
        max_min_iter=5,
        device="cpu",
    )
    assert check_benchmark_shard(dedup_cfg).protocols == ("C-pre",)

    # Distinct custom configs sharing normalized label must raise ValidationError
    for bad_protocols in (
        (TmolBackrubConfig(num_steps=5_000), TmolBackrubConfig(num_steps=8_000)),
        ("C-pre", TmolFastRelaxConfig(mode="pre", fa_rep_ramp=(0.1, 1.0))),
    ):
        bad_cfg = BenchmarkRunConfig(
            data_dir=data_dir,
            output_dir=tmp_path / "out_collide",
            protocols=bad_protocols,
            num_frames_list=(1,),
            max_min_iter=5,
            device="cpu",
        )
        with pytest.raises(ValidationError, match="collide"):
            check_benchmark_shard(bad_cfg)
        with pytest.raises(ValidationError, match="collide"):
            run_benchmark_shard(bad_cfg)


def test_checkpoint_loader_rejects_string_booleans_and_bare_string_chains(
    tmp_path: Path,
) -> None:
    ckpt_dir = tmp_path / "checkpoints"
    valid_path = _write_synthetic_checkpoint(
        ckpt_dir,
        split="ab_ag",
        protocol_label="C-pre",
        protocol_id="C-pre",
        num_frames=5,
        complex_key="1MNI_H_A",
        cluster_id="c0",
        phase1_seconds=1.0,
        phase2_seconds=0.2,
        n_mutations=2,
        seed=0,
        noise_scale=0.1,
    )
    base_payload = json.loads(valid_path.read_text(encoding="utf-8"))

    # String "false" for boolean fields must raise ValidationError (never bool("false") == True)
    bad_bool_payload = json.loads(json.dumps(base_payload))
    bad_bool_payload["records"][0]["is_censored"] = "false"
    bad_bool_path = tmp_path / "bad_bool.json"
    bad_bool_path.write_text(json.dumps(bad_bool_payload), encoding="utf-8")
    with pytest.raises(ValidationError, match="is_censored"):
        runner_mod._load_checkpoint_payload(bad_bool_path)

    bad_cache_payload = json.loads(json.dumps(base_payload))
    bad_cache_payload["cache_hit"] = "false"
    bad_cache_path = tmp_path / "bad_cache.json"
    bad_cache_path.write_text(json.dumps(bad_cache_payload), encoding="utf-8")
    with pytest.raises(ValidationError, match="cache_hit"):
        runner_mod._load_checkpoint_payload(bad_cache_path)

    # Bare string chain list ("HL") or empty chain element ([""]) must raise ValidationError
    bad_chains_payload = json.loads(json.dumps(base_payload))
    bad_chains_payload["records"][0]["paratope_chains"] = "HL"
    bad_chains_path = tmp_path / "bad_chains.json"
    bad_chains_path.write_text(json.dumps(bad_chains_payload), encoding="utf-8")
    with pytest.raises(ValidationError, match="paratope_chains"):
        runner_mod._load_checkpoint_payload(bad_chains_path)

    empty_chain_payload = json.loads(json.dumps(base_payload))
    empty_chain_payload["records"][0]["antigen_chains"] = [""]
    empty_chain_path = tmp_path / "empty_chain.json"
    empty_chain_path.write_text(json.dumps(empty_chain_payload), encoding="utf-8")
    with pytest.raises(ValidationError, match="antigen_chains"):
        runner_mod._load_checkpoint_payload(empty_chain_path)


def test_run_benchmark_shard_filters_invalid_entry_scores_valid_sibling_and_resumes(
    tmp_path: Path,
    mini_interface_pdb: Path,
) -> None:
    data_dir = tmp_path / "bench_data"
    pdbs_dir = data_dir / "pdbs"
    pdbs_dir.mkdir(parents=True)
    (pdbs_dir / "1MNI.pdb").write_text(
        mini_interface_pdb.read_text(encoding="utf-8"), encoding="utf-8"
    )
    # AH3W is valid on mini_interface_pdb; WH999A targets a nonexistent residue.
    _write_skempi_csv(
        data_dir / "skempi_v2.csv",
        [
            ["1MNI_H_A", "AH3W", "AB/AG", "", "5.0e-8", "1.0e-9", "298", "Fab", "Ag"],
            ["1MNI_H_A", "WH999A", "AB/AG", "", "2.0e-8", "1.0e-9", "298", "Fab", "Ag"],
        ],
    )

    out_dir = tmp_path / "out_entry_filter"
    cfg = BenchmarkRunConfig(
        data_dir=data_dir,
        output_dir=out_dir,
        split="ab_ag",
        protocols=("single_frame",),
        num_frames_list=(1,),
        max_min_iter=3,
        device="cpu",
        on_complex_error="record",
        resume=True,
    )
    first = run_benchmark_shard(cfg)
    assert first.completed_checkpoints == 1
    assert first.skipped_checkpoints == 0
    assert first.failed_complexes == 0

    ckpt_payload = json.loads(first.checkpoint_paths[0].read_text(encoding="utf-8"))
    assert len(ckpt_payload["records"]) == 1
    assert "H:3:ALA->TRP" in ckpt_payload["records"][0]["mutations"]

    errors_lines = (out_dir / "errors_shard_0.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(errors_lines) == 1
    assert "H:999" in errors_lines[0]

    # Second call with resume=True must recognize the filtered checkpoint and skip cleanly.
    second = run_benchmark_shard(cfg)
    assert second.completed_checkpoints == 0
    assert second.skipped_checkpoints == 1
    assert second.failed_complexes == 0


def test_partition_entries_disambiguates_mixed_source_structure_paths(
    tmp_path: Path,
    mini_interface_pdb: Path,
) -> None:
    data_dir = tmp_path / "mixed_data"
    sk_dir = data_dir / "pdbs" / "skempi_v2"
    ab_dir = data_dir / "pdbs" / "ab_bind"
    sk_dir.mkdir(parents=True)
    ab_dir.mkdir(parents=True)
    pdb_text = mini_interface_pdb.read_text(encoding="utf-8")
    (sk_dir / "1MNI.pdb").write_text(pdb_text, encoding="utf-8")
    (ab_dir / "1MNI.pdb").write_text(pdb_text, encoding="utf-8")

    _write_skempi_csv(
        data_dir / "skempi_v2.csv",
        [["1MNI_H_A", "AH3W", "AB/AG", "", "5.0e-8", "1.0e-9", "298", "Fab", "Ag"]],
    )
    (data_dir / "ab_bind.csv").write_text(
        '#PDB,"Partners(A/B)",Mutation,"ddG(kcal/mol)"\n1MNI,H/A,"H:A3G",0.5\n',
        encoding="utf-8",
    )

    entries = load_benchmark_entries(data_dir, split="ab_ag")
    grouped, sorted_keys, _ = runner_mod._partition_entries_by_complex(
        entries, shard_index=0, num_shards=1
    )
    assert sorted_keys == ["1MNI_H_A__ab_bind", "1MNI_H_A__skempi_v2"]
    assert grouped["1MNI_H_A__skempi_v2"][0].structure_path == sk_dir / "1MNI.pdb"
    assert grouped["1MNI_H_A__ab_bind"][0].structure_path == ab_dir / "1MNI.pdb"


def test_per_site_shell_forwards_covalent_links_to_shell_grouping(
    tmp_path: Path,
    mini_interface_pdb: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import dataclasses

    import torch

    from boundry.core.types import CovalentLink, parse_mutation_set
    from boundry.scoring.phase2 import Phase2Config

    pdb_file = tmp_path / "1MNI.pdb"
    pdb_file.write_text(mini_interface_pdb.read_text(encoding="utf-8"), encoding="utf-8")
    base_prepared = prepare_complex(
        ComplexSpec(structure_path=pdb_file, paratope_chains=("H",), antigen_chains=("A",)),
        hetatm_policy=HetatmPolicy.WARN_AND_STRIP,
    )
    # Link in-shell block 3 (H:4) glycosidically to distal block 15 (A:8), which is >8.0 A from H:3.
    linked_prepared = dataclasses.replace(
        base_prepared,
        covalent_links=(CovalentLink(3, "ND2", 15, "C1", "glycosidic"),),
    )

    captured_active_regions: list[frozenset[int] | None] = []
    real_generate = runner_mod._generate_from_prepared

    def spy_generate(
        prep_arg: Any,
        proto_cfg: Any,
        device: Any,
        *,
        active_region: frozenset[int] | None = None,
        cache: Any = None,
    ) -> Any:
        captured_active_regions.append(active_region)
        return real_generate(
            prep_arg,
            proto_cfg,
            device,
            active_region=active_region,
            cache=cache,
        )

    monkeypatch.setattr(runner_mod, "_generate_from_prepared", spy_generate)

    entry = runner_mod.BenchmarkEntry(
        entry_id="test:1MNI:H:3:ALA->TRP",
        pdb_id="1MNI",
        structure_path=pdb_file,
        paratope_chains=("H",),
        antigen_chains=("A",),
        mutation_set=parse_mutation_set("H:A3W"),
        ddg_exp=1.0,
        temperature_kelvin=298.15,
        replicate_count=1,
        replicate_std=0.0,
        is_censored=False,
        censor_direction=None,
        cluster_id="c0",
        source_dataset="skempi_v2",
        is_antibody=True,
        is_homology_model=False,
        delta_sidechain_volume_a3=139.2,
        is_single_point=True,
        is_multi_point=False,
        is_small_to_large=True,
        is_affinity_improving=False,
    )
    backrub_cfg = TmolBackrubConfig(num_frames=1, num_steps=2, settle_max_iter=2, seed=0)
    results, _t1, _t2, _hit = runner_mod._score_complex_task(
        prepared=linked_prepared,
        complex_entries=[entry],
        proto_cfg=backrub_cfg,
        is_per_site=True,
        base_p2_config=Phase2Config(max_min_iter=2, seed=0),
        allow_interface_breaks=False,
        device=torch.device("cpu"),
        cache=None,
    )
    assert len(results) == 1
    assert len(captured_active_regions) == 1
    assert captured_active_regions[0] is not None
    assert 3 in captured_active_regions[0]
    assert 15 in captured_active_regions[0]
