from __future__ import annotations

import builtins
import csv
import hashlib
import json
import logging
import math
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import boundry.workflows.oracle as oracle_module
from boundry.core.errors import RuntimeEnvironmentError, ValidationError
from boundry.core.types import ComplexSpec, ResidueId, parse_mutation_set
from boundry.ensembles.base import SingleFrameConfig
from boundry.scoring.gam import GamModel, SplineFeatureModel
from boundry.scoring.phase2 import Phase2Config
from boundry.workflows.design import LiabilityFilterConfig
from boundry.workflows.oracle import (
    ORACLE_COLUMN_NAMES,
    ORACLE_SCHEMA_VERSION,
    OracleComplexEntry,
    OracleConfig,
    OracleShardPreflight,
    OracleShardSummary,
    build_oracle_arrow_schema,
    check_oracle_shard,
    load_oracle_manifest,
    run_oracle_shard,
)


def _make_demo_gam(protocol_id: str = "single_frame") -> GamModel:
    return GamModel(
        schema_version="1.0",
        protocol_id=protocol_id,
        split="ab_bind",
        feature_set="interface_plus_stability",
        intercept=-0.25,
        features=(
            SplineFeatureModel(
                name="fa_ljatr",
                source="interface",
                knots=(-5.0, 5.0),
                clamp_min=-5.0,
                clamp_max=5.0,
                basis_means=(0.0,),
                coef=(0.5,),
                monotone_increasing=False,
            ),
            SplineFeatureModel(
                name="dunbrack_rot",
                source="stability",
                knots=(-5.0, 5.0),
                clamp_min=-5.0,
                clamp_max=5.0,
                basis_means=(0.0,),
                coef=(0.2,),
                monotone_increasing=False,
            ),
        ),
    )


def test_load_oracle_manifest_supports_json_jsonl_csv_and_rejects_duplicate_ids(
    tmp_path: Path,
) -> None:
    structures_dir = tmp_path / "structures"
    structures_dir.mkdir()
    pdb_a = structures_dir / "complex_a.pdb"
    pdb_b = structures_dir / "nested" / "complex_b.pdb"

    manifest_dir = tmp_path / "manifests"
    manifest_dir.mkdir()

    records = [
        {
            "complex_id": "c_explicit",
            "structure_path": "complex_a.pdb",
            "paratope_chains": ["H", "L"],
            "antigen_chains": ["A"],
            "scan_policy": "explicit",
            "mutations": ["H:A3W", "H:A3W,H:D4A"],
            "designable_positions": None,
            "design_radius_angstrom": 6.0,
        },
        {
            "complex_id": "c_sat",
            "structure_path": "nested/complex_b.pdb",
            "paratope_chains": ["H"],
            "antigen_chains": ["A", "B"],
            "scan_policy": "paratope_saturation",
            "mutations": [],
            "designable_positions": ["H:2", "H:3"],
            "design_radius_angstrom": 5.5,
        },
    ]

    json_list_path = manifest_dir / "manifest_list.json"
    json_list_path.write_text(json.dumps(records, indent=2), encoding="utf-8")

    json_obj_path = manifest_dir / "manifest_obj.json"
    json_obj_path.write_text(json.dumps({"complexes": records}, indent=2), encoding="utf-8")

    jsonl_path = manifest_dir / "manifest.jsonl"
    jsonl_path.write_text(
        "\n".join(json.dumps(rec) for rec in records) + "\n\n",
        encoding="utf-8",
    )

    csv_path = manifest_dir / "manifest.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "complex_id",
                "structure_path",
                "paratope_chains",
                "antigen_chains",
                "scan_policy",
                "mutations",
                "designable_positions",
                "design_radius_angstrom",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "complex_id": "c_explicit",
                "structure_path": "complex_a.pdb",
                "paratope_chains": "H,L",
                "antigen_chains": "A",
                "scan_policy": "explicit",
                "mutations": "H:A3W;H:A3W,H:D4A",
                "designable_positions": "",
                "design_radius_angstrom": "",
            }
        )
        writer.writerow(
            {
                "complex_id": "c_sat",
                "structure_path": "nested/complex_b.pdb",
                "paratope_chains": "H",
                "antigen_chains": "A,B",
                "scan_policy": "paratope_saturation",
                "mutations": "",
                "designable_positions": "H:2,H:3",
                "design_radius_angstrom": "5.5",
            }
        )

    expected = [
        OracleComplexEntry(
            complex_id="c_explicit",
            complex_spec=ComplexSpec(
                structure_path=pdb_a.resolve(),
                paratope_chains=("H", "L"),
                antigen_chains=("A",),
            ),
            scan_policy="explicit",
            mutations=(
                parse_mutation_set("H:A3W"),
                parse_mutation_set("H:A3W,H:D4A"),
            ),
            designable_positions=None,
            design_radius_angstrom=6.0,
        ),
        OracleComplexEntry(
            complex_id="c_sat",
            complex_spec=ComplexSpec(
                structure_path=pdb_b.resolve(),
                paratope_chains=("H",),
                antigen_chains=("A", "B"),
            ),
            scan_policy="paratope_saturation",
            mutations=(),
            designable_positions=(ResidueId("H", 2), ResidueId("H", 3)),
            design_radius_angstrom=5.5,
        ),
    ]

    from_json_list = load_oracle_manifest(json_list_path, structures_dir=structures_dir)
    from_json_obj = load_oracle_manifest(json_obj_path, structures_dir=structures_dir)
    from_jsonl = load_oracle_manifest(jsonl_path, structures_dir=structures_dir)
    from_csv = load_oracle_manifest(csv_path, structures_dir=structures_dir)

    assert from_json_list == expected
    assert from_json_obj == expected
    assert from_jsonl == expected
    assert from_csv == expected

    # Relative path resolution defaults to manifest parent when structures_dir is omitted,
    # and interface_saturation is parsed cleanly.
    iface_manifest = manifest_dir / "iface.jsonl"
    iface_manifest.write_text(
        json.dumps(
            {
                "complex_id": "c_iface",
                "structure_path": "local.pdb",
                "paratope_chains": ["H"],
                "antigen_chains": ["A"],
                "scan_policy": "interface_saturation",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    iface_entries = load_oracle_manifest(iface_manifest)
    assert len(iface_entries) == 1
    assert iface_entries[0].scan_policy == "interface_saturation"
    assert iface_entries[0].complex_spec.structure_path == (manifest_dir / "local.pdb").resolve()

    # Duplicate complex_id is rejected.
    dup_path = manifest_dir / "dup.json"
    dup_path.write_text(json.dumps([records[0], records[0]]), encoding="utf-8")
    with pytest.raises(ValidationError, match="Duplicate complex_id"):
        load_oracle_manifest(dup_path, structures_dir=structures_dir)

    # Missing required field is rejected (JSON and CSV).
    missing_field = manifest_dir / "missing.json"
    missing_field.write_text(
        json.dumps(
            [
                {
                    "complex_id": "c_bad",
                    "structure_path": "complex_a.pdb",
                    "paratope_chains": ["H"],
                }
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="antigen_chains"):
        load_oracle_manifest(missing_field, structures_dir=structures_dir)

    missing_csv = manifest_dir / "missing.csv"
    missing_csv.write_text("complex_id,structure_path,paratope_chains\nc1,a.pdb,H\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="antigen_chains"):
        load_oracle_manifest(missing_csv, structures_dir=structures_dir)

    # Explicit policy without mutations is rejected.
    missing_muts = manifest_dir / "missing_muts.json"
    missing_muts.write_text(
        json.dumps(
            [
                {
                    "complex_id": "c_no_muts",
                    "structure_path": "complex_a.pdb",
                    "paratope_chains": ["H"],
                    "antigen_chains": ["A"],
                    "scan_policy": "explicit",
                }
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="mutations"):
        load_oracle_manifest(missing_muts, structures_dir=structures_dir)

    # Distinct complex_ids that collide after filename sanitization are rejected.
    collide_path = manifest_dir / "collide.json"
    collide_path.write_text(
        json.dumps(
            [
                {
                    "complex_id": "ab/1",
                    "structure_path": "complex_a.pdb",
                    "paratope_chains": ["H"],
                    "antigen_chains": ["A"],
                },
                {
                    "complex_id": "ab 1",
                    "structure_path": "complex_a.pdb",
                    "paratope_chains": ["H"],
                    "antigen_chains": ["A"],
                },
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="collide"):
        load_oracle_manifest(collide_path, structures_dir=structures_dir)


def test_run_oracle_shard_streams_parquet_across_two_disjoint_shards_with_exact_arrow_schema(
    mini_interface_pdb: Path,
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "oracle_manifest.json"
    manifest_records = [
        {
            "complex_id": "complex_01_explicit",
            "structure_path": str(mini_interface_pdb),
            "paratope_chains": ["H"],
            "antigen_chains": ["A"],
            "scan_policy": "explicit",
            "mutations": ["H:A3W", "H:A3W,H:D4A"],
        },
        {
            "complex_id": "complex_02_paratope",
            "structure_path": str(mini_interface_pdb),
            "paratope_chains": ["H"],
            "antigen_chains": ["A"],
            "scan_policy": "paratope_saturation",
            "design_radius_angstrom": 6.0,
        },
    ]
    manifest_path.write_text(json.dumps(manifest_records, indent=2), encoding="utf-8")

    out_dir_raw = tmp_path / "oracle_out_raw"
    p2_cfg = Phase2Config(max_min_iter=5)

    cfg_shard0 = OracleConfig(
        manifest_path=manifest_path,
        output_dir=out_dir_raw,
        protocol="single_frame",
        phase2_config=p2_cfg,
        shard_index=0,
        num_shards=2,
        allowed_amino_acids=("ALA", "TRP"),
        gam="none",
        device="cpu",
    )
    cfg_shard1 = OracleConfig(
        manifest_path=manifest_path,
        output_dir=out_dir_raw,
        protocol="single_frame",
        phase2_config=p2_cfg,
        shard_index=1,
        num_shards=2,
        allowed_amino_acids=("ALA", "TRP"),
        gam="none",
        device="cpu",
    )

    preflight0 = check_oracle_shard(cfg_shard0)
    preflight1 = check_oracle_shard(cfg_shard1)

    assert isinstance(preflight0, OracleShardPreflight)
    assert isinstance(preflight1, OracleShardPreflight)
    assert preflight0.total_complexes == 2
    assert preflight0.shard_complexes == 1
    assert preflight0.estimated_shard_mutations == 2
    assert preflight0.protocol_id == "single_frame"
    assert preflight0.num_frames == 1
    assert preflight0.shard_index == 0
    assert preflight0.num_shards == 2
    assert json.loads(json.dumps(preflight0.to_dict())) == preflight0.to_dict()

    assert preflight1.total_complexes == 2
    assert preflight1.shard_complexes == 1
    assert preflight1.estimated_shard_mutations >= 1
    assert preflight1.protocol_id == "single_frame"
    assert preflight1.num_frames == 1
    assert preflight1.shard_index == 1
    assert preflight1.num_shards == 2

    summary0 = run_oracle_shard(cfg_shard0)
    summary1 = run_oracle_shard(cfg_shard1)

    assert isinstance(summary0, OracleShardSummary)
    assert isinstance(summary1, OracleShardSummary)
    assert summary0.completed_complexes == 1
    assert summary0.skipped_complexes == 0
    assert summary0.failed_complexes == 0
    assert summary0.total_rows_written == preflight0.estimated_shard_mutations
    assert summary0.shard_parquet_path == out_dir_raw / "shard_0_of_2.parquet"
    assert summary0.part_paths == (out_dir_raw / "parts" / "part_complex_01_explicit.parquet",)
    assert (out_dir_raw / "shard_0_summary.json").is_file()
    assert json.loads((out_dir_raw / "shard_0_summary.json").read_text(encoding="utf-8")) == (
        summary0.to_dict()
    )

    assert summary1.completed_complexes == 1
    assert summary1.skipped_complexes == 0
    assert summary1.failed_complexes == 0
    assert summary1.total_rows_written == preflight1.estimated_shard_mutations
    assert summary1.shard_parquet_path == out_dir_raw / "shard_1_of_2.parquet"
    assert summary1.part_paths == (out_dir_raw / "parts" / "part_complex_02_paratope.parquet",)
    assert (out_dir_raw / "shard_1_summary.json").is_file()

    expected_schema = build_oracle_arrow_schema()
    assert tuple(expected_schema.names) == ORACLE_COLUMN_NAMES
    assert expected_schema.field("ddg_gam").nullable is True
    assert expected_schema.field("ddg_raw").nullable is False
    assert expected_schema.field("num_frames").type == pa.int32()
    assert expected_schema.field("num_mutations").type == pa.int32()
    assert expected_schema.field("paratope_chains").type == pa.list_(pa.string())
    assert expected_schema.field("antigen_chains").type == pa.list_(pa.string())
    assert expected_schema.field("mutation_list").type == pa.list_(pa.string())
    assert expected_schema.field("per_term_interface_deltas").type == pa.map_(
        pa.string(), pa.float64()
    )
    assert expected_schema.field("per_term_stability_deltas").type == pa.map_(
        pa.string(), pa.float64()
    )

    combined_rows: list[dict[str, Any]] = []
    for summary in (summary0, summary1):
        assert summary.shard_parquet_path is not None
        part_schema = pq.read_schema(summary.part_paths[0])
        assert part_schema.equals(expected_schema, check_metadata=False)
        part_meta = part_schema.metadata or {}
        assert part_meta[b"boundry_oracle_schema_version"].decode("utf-8") == ORACLE_SCHEMA_VERSION
        assert part_meta[b"protocol_id"].decode("utf-8") == "single_frame"
        assert part_meta[b"num_frames"].decode("utf-8") == "1"
        assert part_meta[b"gam_sha256"].decode("utf-8") == "none"
        assert b"complex_id" in part_meta
        assert len(part_meta[b"expected_mutations_sha256"].decode("utf-8")) == 64

        shard_table = pq.read_table(summary.shard_parquet_path)
        assert shard_table.schema.equals(expected_schema, check_metadata=False)
        assert (shard_table.schema.metadata or {})[b"gam_sha256"].decode("utf-8") == "none"
        assert shard_table.num_rows == summary.total_rows_written
        combined_rows.extend(shard_table.to_pylist())

    seen_keys = [(row["complex_id"], row["mutations"]) for row in combined_rows]
    assert len(seen_keys) == len(set(seen_keys))
    assert {row["complex_id"] for row in combined_rows} == {
        "complex_01_explicit",
        "complex_02_paratope",
    }

    for row in combined_rows:
        assert row["protocol_id"] == "single_frame"
        assert row["num_frames"] == 1
        assert row["paratope_chains"] == ["H"]
        assert row["antigen_chains"] == ["A"]
        assert row["num_mutations"] == len(row["mutation_list"])
        assert row["mutations"] == ",".join(row["mutation_list"])
        for col in ("ddg_raw", "ddg_stability_raw", "ddg_std", "ddg_sem", "ddg_median"):
            assert isinstance(row[col], float)
            assert math.isfinite(row[col])
        assert row["ddg_gam"] is None
        iface_map = dict(row["per_term_interface_deltas"])
        stab_map = dict(row["per_term_stability_deltas"])
        assert len(iface_map) > 0
        assert len(stab_map) > 0
        assert all(math.isfinite(v) for v in iface_map.values())
        assert all(math.isfinite(v) for v in stab_map.values())

    explicit_rows = [r for r in combined_rows if r["complex_id"] == "complex_01_explicit"]
    assert sorted(r["num_mutations"] for r in explicit_rows) == [1, 2]

    # Verify ddg_gam is populated when a GamModel is passed.
    demo_gam = _make_demo_gam(protocol_id="single_frame")
    out_dir_gam = tmp_path / "oracle_out_gam"
    summary0_gam = run_oracle_shard(
        OracleConfig(
            manifest_path=manifest_path,
            output_dir=out_dir_gam,
            protocol="single_frame",
            phase2_config=p2_cfg,
            shard_index=0,
            num_shards=2,
            allowed_amino_acids=("ALA", "TRP"),
            gam=demo_gam,
            device="cpu",
        )
    )
    assert summary0_gam.shard_parquet_path is not None
    gam_table = pq.read_table(summary0_gam.shard_parquet_path)
    assert gam_table.schema.equals(expected_schema, check_metadata=False)
    for row in gam_table.to_pylist():
        expected_gam = demo_gam.predict_one(
            dict(row["per_term_interface_deltas"]),
            dict(row["per_term_stability_deltas"]),
        )
        assert row["ddg_gam"] is not None
        assert math.isfinite(row["ddg_gam"])
        assert row["ddg_gam"] == pytest.approx(expected_gam)


def test_run_oracle_shard_ignores_tmp_resumes_idempotently_and_rejects_protocol_mismatch(
    mini_interface_pdb: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest_path = tmp_path / "single_complex.json"
    manifest_path.write_text(
        json.dumps(
            [
                {
                    "complex_id": "c1",
                    "structure_path": str(mini_interface_pdb),
                    "paratope_chains": ["H"],
                    "antigen_chains": ["A"],
                    "scan_policy": "explicit",
                    "mutations": ["H:A3W", "H:D4A"],
                }
            ]
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "oracle_resume"
    parts_dir = out_dir / "parts"
    parts_dir.mkdir(parents=True)
    # Place a corrupt hidden tmp file that must be ignored.
    corrupt_tmp = parts_dir / ".part_foo.parquet.tmp"
    corrupt_tmp.write_bytes(b"NOT_A_VALID_PARQUET_FILE")

    cfg = OracleConfig(
        manifest_path=manifest_path,
        output_dir=out_dir,
        protocol="single_frame",
        phase2_config=Phase2Config(max_min_iter=5),
        shard_index=0,
        num_shards=1,
        gam="none",
        resume=True,
        device="cpu",
    )

    first = run_oracle_shard(cfg)
    assert first.completed_complexes == 1
    assert first.skipped_complexes == 0
    assert first.failed_complexes == 0
    assert first.total_rows_written == 2
    assert corrupt_tmp.exists()

    # On resume=True, scoring must not execute at all.
    def _forbid_scoring(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Phase 1/Phase 2 must not run when resuming a completed part file.")

    monkeypatch.setattr(oracle_module, "_generate_from_prepared", _forbid_scoring)
    monkeypatch.setattr(oracle_module, "score_phase2_ensemble", _forbid_scoring)

    resumed = run_oracle_shard(cfg)
    assert resumed.completed_complexes == 0
    assert resumed.skipped_complexes == 1
    assert resumed.failed_complexes == 0
    assert resumed.total_rows_written == 2
    assert resumed.shard_parquet_path == out_dir / "shard_0_of_1.parquet"
    assert pq.read_table(resumed.shard_parquet_path).num_rows == 2

    # Rerunning into the SAME output_dir with a different protocol must raise ValidationError.
    with pytest.raises(ValidationError, match="protocol_id"):
        run_oracle_shard(
            OracleConfig(
                manifest_path=manifest_path,
                output_dir=out_dir,
                protocol="C-pre",
                phase2_config=Phase2Config(max_min_iter=5),
                shard_index=0,
                num_shards=1,
                gam="none",
                resume=True,
                on_complex_error="record",
                device="cpu",
            )
        )

    # Rerunning into the SAME output_dir with different num_frames must also raise ValidationError.
    with pytest.raises(ValidationError, match="num_frames"):
        run_oracle_shard(
            OracleConfig(
                manifest_path=manifest_path,
                output_dir=out_dir,
                protocol=SingleFrameConfig(num_frames=2),
                phase2_config=Phase2Config(max_min_iter=5),
                shard_index=0,
                num_shards=1,
                gam="none",
                resume=True,
                on_complex_error="record",
                device="cpu",
            )
        )

    # Changing the expected mutation set (same protocol/num_frames) invalidates the SHA-256
    # and triggers clean recomputation rather than stale skipping.
    monkeypatch.undo()
    sat_manifest = tmp_path / "sat_resume.json"
    sat_manifest.write_text(
        json.dumps(
            [
                {
                    "complex_id": "c_sat",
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
    sat_out = tmp_path / "sat_resume_out"
    sat_run1 = run_oracle_shard(
        OracleConfig(
            manifest_path=sat_manifest,
            output_dir=sat_out,
            protocol="single_frame",
            phase2_config=Phase2Config(max_min_iter=5),
            allowed_amino_acids=("TRP",),
            gam="none",
            resume=True,
            device="cpu",
        )
    )
    assert sat_run1.completed_complexes == 1
    assert sat_run1.total_rows_written == 1

    sat_run2 = run_oracle_shard(
        OracleConfig(
            manifest_path=sat_manifest,
            output_dir=sat_out,
            protocol="single_frame",
            phase2_config=Phase2Config(max_min_iter=5),
            allowed_amino_acids=("TRP",),
            gam="none",
            resume=True,
            device="cpu",
        )
    )
    assert sat_run2.completed_complexes == 0
    assert sat_run2.skipped_complexes == 1
    assert sat_run2.total_rows_written == 1

    sat_run3 = run_oracle_shard(
        OracleConfig(
            manifest_path=sat_manifest,
            output_dir=sat_out,
            protocol="single_frame",
            phase2_config=Phase2Config(max_min_iter=5),
            allowed_amino_acids=("GLY", "TRP"),
            gam="none",
            resume=True,
            device="cpu",
        )
    )
    assert sat_run3.completed_complexes == 1
    assert sat_run3.skipped_complexes == 0
    assert sat_run3.total_rows_written == 2


def test_run_oracle_shard_records_per_complex_errors_without_aborting_healthy_complexes(
    mini_interface_pdb: Path,
    tmp_path: Path,
) -> None:
    missing_pdb = tmp_path / "does_not_exist.pdb"
    manifest_path = tmp_path / "mixed_health.json"
    manifest_path.write_text(
        json.dumps(
            [
                {
                    "complex_id": "a_broken",
                    "structure_path": str(missing_pdb),
                    "paratope_chains": ["H"],
                    "antigen_chains": ["A"],
                    "scan_policy": "explicit",
                    "mutations": ["H:A3W"],
                },
                {
                    "complex_id": "b_healthy",
                    "structure_path": str(mini_interface_pdb),
                    "paratope_chains": ["H"],
                    "antigen_chains": ["A"],
                    "scan_policy": "explicit",
                    "mutations": ["H:A3W", "H:D4A"],
                },
            ]
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "oracle_errors"
    summary = run_oracle_shard(
        OracleConfig(
            manifest_path=manifest_path,
            output_dir=out_dir,
            protocol="single_frame",
            phase2_config=Phase2Config(max_min_iter=5),
            shard_index=0,
            num_shards=1,
            gam="none",
            on_complex_error="record",
            device="cpu",
        )
    )

    assert summary.failed_complexes == 1
    assert summary.completed_complexes == 1
    assert summary.skipped_complexes == 0
    assert summary.total_rows_written == 2
    assert summary.part_paths == (out_dir / "parts" / "part_b_healthy.parquet",)
    assert summary.shard_parquet_path == out_dir / "shard_0_of_1.parquet"

    errors_path = out_dir / "errors_shard_0.jsonl"
    assert errors_path.is_file()
    error_lines = [
        json.loads(line)
        for line in errors_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(error_lines) == 1
    err_rec = error_lines[0]
    assert err_rec["complex_id"] == "a_broken"
    assert err_rec["shard_index"] == 0
    assert err_rec["protocol_id"] == "single_frame"
    assert err_rec["num_frames"] == 1
    assert err_rec["error_type"]
    assert err_rec["message"]

    table = pq.read_table(summary.shard_parquet_path)
    assert table.schema.equals(build_oracle_arrow_schema(), check_metadata=False)
    assert table.num_rows == 2
    assert all(row["complex_id"] == "b_healthy" for row in table.to_pylist())

    # Under on_complex_error="raise", the broken complex must abort with an exception.
    with pytest.raises(ValidationError):
        run_oracle_shard(
            OracleConfig(
                manifest_path=manifest_path,
                output_dir=tmp_path / "oracle_errors_raise",
                protocol="single_frame",
                phase2_config=Phase2Config(max_min_iter=5),
                shard_index=0,
                num_shards=1,
                gam="none",
                on_complex_error="raise",
                device="cpu",
            )
        )


def test_oracle_lazy_pyarrow_import_and_gam_auto_warning_once(
    mini_interface_pdb: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Fresh interpreter import of boundry.workflows.oracle must not eagerly import pyarrow,
    # while build_oracle_arrow_schema raises RuntimeEnvironmentError with pip install hint.
    probe = (
        "import builtins, sys\n"
        "real_import = builtins.__import__\n"
        "def block(name, *a, **kw):\n"
        "    if name == 'pyarrow' or name.startswith('pyarrow.'):\n"
        "        raise ImportError('simulated missing pyarrow')\n"
        "    return real_import(name, *a, **kw)\n"
        "builtins.__import__ = block\n"
        "import boundry.workflows.oracle as o\n"
        "assert 'pyarrow' not in sys.modules\n"
        "assert len(o.ORACLE_COLUMN_NAMES) == 17\n"
        "from boundry.core.errors import RuntimeEnvironmentError\n"
        "try:\n"
        "    o.build_oracle_arrow_schema()\n"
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

    # Also verify run_oracle_shard fails fast with RuntimeEnvironmentError when pyarrow is absent.
    real_import = builtins.__import__

    def _block_pyarrow(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "pyarrow" or name.startswith("pyarrow."):
            raise ImportError("simulated missing pyarrow")
        return real_import(name, *args, **kwargs)

    saved_modules = {
        key: mod
        for key, mod in sys.modules.items()
        if key == "pyarrow" or key.startswith("pyarrow.")
    }
    for key in saved_modules:
        monkeypatch.delitem(sys.modules, key, raising=False)
    monkeypatch.setattr(builtins, "__import__", _block_pyarrow)

    with pytest.raises(RuntimeEnvironmentError) as exc_info:
        build_oracle_arrow_schema()
    assert "pip install pyarrow" in exc_info.value.hint

    monkeypatch.setattr(builtins, "__import__", real_import)
    for key, mod in saved_modules.items():
        sys.modules[key] = mod

    manifest_path = tmp_path / "two_complexes.json"
    manifest_path.write_text(
        json.dumps(
            [
                {
                    "complex_id": "c1",
                    "structure_path": str(mini_interface_pdb),
                    "paratope_chains": ["H"],
                    "antigen_chains": ["A"],
                    "scan_policy": "explicit",
                    "mutations": ["H:A3W"],
                },
                {
                    "complex_id": "c2",
                    "structure_path": str(mini_interface_pdb),
                    "paratope_chains": ["H"],
                    "antigen_chains": ["A"],
                    "scan_policy": "explicit",
                    "mutations": ["H:D4A"],
                },
            ]
        ),
        encoding="utf-8",
    )

    caplog.clear()
    with (
        caplog.at_level(logging.WARNING, logger="boundry.scoring.gam"),
        warnings.catch_warnings(record=True) as py_warnings,
    ):
        warnings.simplefilter("always")
        summary = run_oracle_shard(
            OracleConfig(
                manifest_path=manifest_path,
                output_dir=tmp_path / "gam_warn_out",
                protocol="single_frame",
                phase2_config=Phase2Config(max_min_iter=5),
                shard_index=0,
                num_shards=1,
                gam="auto",
                device="cpu",
            )
        )

    assert summary.completed_complexes == 2
    gam_warnings = [
        rec
        for rec in caplog.records
        if rec.name == "boundry.scoring.gam" and rec.levelno == logging.WARNING
    ]
    assert len(gam_warnings) == 1
    assert "single_frame" in gam_warnings[0].getMessage()
    boundry_py_warnings = [
        w for w in py_warnings if "boundry" in str(getattr(w, "filename", ""))
    ]
    assert boundry_py_warnings == []


def test_run_oracle_shard_interface_saturation_and_empty_shard(
    mini_interface_pdb: Path,
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "iface_sat.json"
    manifest_path.write_text(
        json.dumps(
            [
                {
                    "complex_id": "c_iface",
                    "structure_path": str(mini_interface_pdb),
                    "paratope_chains": ["H"],
                    "antigen_chains": ["A"],
                    "scan_policy": "interface_saturation",
                    "design_radius_angstrom": 6.0,
                }
            ]
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "iface_out"
    summary0 = run_oracle_shard(
        OracleConfig(
            manifest_path=manifest_path,
            output_dir=out_dir,
            protocol="single_frame",
            phase2_config=Phase2Config(max_min_iter=5),
            shard_index=0,
            num_shards=2,
            allowed_amino_acids=("ALA", "CYS"),
            liability_filter=LiabilityFilterConfig(exclude_unpaired_cys=True),
            gam="none",
            device="cpu",
        )
    )
    assert summary0.completed_complexes == 1
    assert summary0.shard_parquet_path == out_dir / "shard_0_of_2.parquet"
    rows = pq.read_table(summary0.shard_parquet_path).to_pylist()
    assert len(rows) > 0
    chains_mutated = {row["mutation_list"][0].split(":")[0] for row in rows}
    assert chains_mutated == {"H", "A"}
    # LiabilityFilterConfig(exclude_unpaired_cys=True) excluded all ->CYS substitutions.
    assert all("->CYS" not in row["mutations"] for row in rows)

    # Shard 1 of 2 has 0 assigned complexes and completes cleanly with shard_parquet_path=None.
    summary1 = run_oracle_shard(
        OracleConfig(
            manifest_path=manifest_path,
            output_dir=out_dir,
            protocol="single_frame",
            phase2_config=Phase2Config(max_min_iter=5),
            shard_index=1,
            num_shards=2,
            allowed_amino_acids=("ALA", "CYS"),
            gam="none",
            device="cpu",
        )
    )
    assert summary1.completed_complexes == 0
    assert summary1.skipped_complexes == 0
    assert summary1.failed_complexes == 0
    assert summary1.total_rows_written == 0
    assert summary1.shard_parquet_path is None
    assert summary1.part_paths == ()
    assert (out_dir / "shard_1_summary.json").is_file()


def test_run_oracle_shard_rejects_gam_mismatch_on_resume_and_unlinks_stale_shard(
    mini_interface_pdb: Path,
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "gam_resume.json"
    manifest_path.write_text(
        json.dumps(
            [
                {
                    "complex_id": "c_gam",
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

    out_dir = tmp_path / "gam_resume_out"
    p2_cfg = Phase2Config(max_min_iter=5)

    # 1. Initial run with gam="none" writes ddg_gam=null and gam_sha256="none".
    run_none = run_oracle_shard(
        OracleConfig(
            manifest_path=manifest_path,
            output_dir=out_dir,
            protocol="single_frame",
            phase2_config=p2_cfg,
            shard_index=0,
            num_shards=1,
            gam="none",
            resume=True,
            device="cpu",
        )
    )
    assert run_none.completed_complexes == 1
    assert run_none.shard_parquet_path is not None
    assert (pq.read_schema(run_none.part_paths[0]).metadata or {})[b"gam_sha256"] == b"none"
    assert (pq.read_schema(run_none.shard_parquet_path).metadata or {})[b"gam_sha256"] == b"none"
    assert pq.read_table(run_none.shard_parquet_path).to_pylist()[0]["ddg_gam"] is None

    # 2. Resuming into the same output_dir after switching to a calibrated GamModel must raise
    # ValidationError rather than silently reusing stale ddg_gam=null parts.
    demo_gam = _make_demo_gam(protocol_id="single_frame")
    with pytest.raises(ValidationError, match="gam_sha256"):
        run_oracle_shard(
            OracleConfig(
                manifest_path=manifest_path,
                output_dir=out_dir,
                protocol="single_frame",
                phase2_config=p2_cfg,
                shard_index=0,
                num_shards=1,
                gam=demo_gam,
                resume=True,
                on_complex_error="record",
                device="cpu",
            )
        )

    # 3. A fresh directory with demo_gam embeds canonical SHA-256 and rejects both a modified
    # GamModel and gam="none" on resume.
    gam_dir = tmp_path / "gam_model_out"
    expected_gam_sha = hashlib.sha256(
        json.dumps(
            demo_gam.to_dict(),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    run_gam = run_oracle_shard(
        OracleConfig(
            manifest_path=manifest_path,
            output_dir=gam_dir,
            protocol="single_frame",
            phase2_config=p2_cfg,
            shard_index=0,
            num_shards=1,
            gam=demo_gam,
            resume=True,
            device="cpu",
        )
    )
    assert run_gam.shard_parquet_path is not None
    assert (
        pq.read_schema(run_gam.part_paths[0]).metadata or {}
    )[b"gam_sha256"].decode("utf-8") == expected_gam_sha
    assert (
        pq.read_schema(run_gam.shard_parquet_path).metadata or {}
    )[b"gam_sha256"].decode("utf-8") == expected_gam_sha

    modified_gam = GamModel(
        schema_version=demo_gam.schema_version,
        protocol_id=demo_gam.protocol_id,
        split=demo_gam.split,
        feature_set=demo_gam.feature_set,
        intercept=demo_gam.intercept + 1.0,
        features=demo_gam.features,
    )
    with pytest.raises(ValidationError, match="gam_sha256"):
        run_oracle_shard(
            OracleConfig(
                manifest_path=manifest_path,
                output_dir=gam_dir,
                protocol="single_frame",
                phase2_config=p2_cfg,
                shard_index=0,
                num_shards=1,
                gam=modified_gam,
                resume=True,
                device="cpu",
            )
        )

    with pytest.raises(ValidationError, match="gam_sha256"):
        run_oracle_shard(
            OracleConfig(
                manifest_path=manifest_path,
                output_dir=gam_dir,
                protocol="single_frame",
                phase2_config=p2_cfg,
                shard_index=0,
                num_shards=1,
                gam="none",
                resume=True,
                device="cpu",
            )
        )

    # 4. When a subsequent shard run produces no part_paths (e.g., complex now fails or is absent),
    # any stale consolidated shard_<idx>_of_<n>.parquet must be unlinked.
    broken_manifest = tmp_path / "broken_manifest.json"
    broken_manifest.write_text(
        json.dumps(
            [
                {
                    "complex_id": "c_broken",
                    "structure_path": str(tmp_path / "missing.pdb"),
                    "paratope_chains": ["H"],
                    "antigen_chains": ["A"],
                    "scan_policy": "explicit",
                    "mutations": ["H:A3W"],
                }
            ]
        ),
        encoding="utf-8",
    )
    stale_shard_path = out_dir / "shard_0_of_1.parquet"
    assert stale_shard_path.is_file()
    empty_summary = run_oracle_shard(
        OracleConfig(
            manifest_path=broken_manifest,
            output_dir=out_dir,
            protocol="single_frame",
            phase2_config=p2_cfg,
            shard_index=0,
            num_shards=1,
            gam="none",
            on_complex_error="record",
            device="cpu",
        )
    )
    assert empty_summary.part_paths == ()
    assert empty_summary.shard_parquet_path is None
    assert not stale_shard_path.exists()
