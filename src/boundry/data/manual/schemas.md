# Boundry JSON, CSV, and Parquet/Arrow Schemas

When `--json` is passed, `stdout` receives strict UTF-8 JSON and `stderr` receives any warnings or structured error JSON.

## `RuntimeInfo` (`boundry runtime --json`)

```json
{
  "device": "cpu",
  "device_name": "x86_64",
  "vram_bytes": null,
  "sm_arch": null,
  "has_cuda": false,
  "has_tmol": true,
  "has_openmm": false,
  "has_tmol_cuda": false
}
```

- `device`: Canonical PyTorch device string (`"cpu"`, `"cuda:0"`, etc.).
- `vram_bytes`: Total GPU VRAM in bytes, or `null` on CPU.
- `sm_arch`: CUDA SM architecture string (e.g., `"sm_89"`), or `null` on CPU.
- `has_tmol_cuda`: Whether the active `tmol` installation includes compiled CUDA kernels.

## `PreflightReport` (`boundry score --check --json`)

```json
{
  "structure_path": "complex.pdb",
  "num_blocks": 214,
  "num_atoms": 3290,
  "num_mutations": 2,
  "num_unique_shells": 1,
  "recommended_max_poses_per_batch": 32,
  "warnings": []
}
```

## `DdGResult` List (`boundry score --json`)

`boundry score --json` emits a JSON array of `DdGResult` objects in input order:

```json
[
  {
    "mutation_set": {
      "label": null,
      "mutations": [
        {
          "residue_id": "H:3",
          "chain": "H",
          "resseq": 3,
          "icode": "",
          "wt_block": "ALA",
          "mut_block": "TRP"
        }
      ]
    },
    "ddg_raw": -1.42,
    "ddg_gam": null,
    "ddg_stability_raw": 0.35,
    "ddg_std": 0.0,
    "ddg_sem": 0.0,
    "ddg_median": -1.42,
    "per_frame_ddg": [-1.42],
    "per_term_interface_deltas": {
      "fa_ljatr": -1.80,
      "fa_ljrep": 0.25
    },
    "per_term_stability_deltas": {
      "fa_ljatr": -0.40,
      "dunbrack_rot": 0.12
    }
  }
]
```

- `ddg_raw`: Mean interface binding ddG in REU (`dG_bind(mut) - dG_bind(wt)`). Negative values indicate predicted affinity improvement.
- `ddg_gam`: Calibrated ddG prediction when a GAM model is resolved via `--gam`, or `null` when disabled (`--gam none`) or when no packaged GAM exists for the protocol/split.
- `ddg_stability_raw`: Mean unbound monomer stability delta in REU (`E_unbound(mut) - E_unbound(wt)`).
- `per_term_interface_deltas`: Per-term mean interface deltas excluding strictly intra-molecular/1-body terms and `constraint`.
- `per_term_stability_deltas`: Per-term mean unbound stability deltas across all score types excluding `constraint`.

## `OptimizePreflightReport` (`boundry optimize --check --json`)

```json
{
  "structure_path": "complex.pdb",
  "designable_positions": ["H:3"],
  "first_round_single_candidates": 1,
  "first_round_liability_filtered": 0,
  "unique_shells": 1,
  "rounds": 1,
  "beam_width": 1,
  "mutations_per_round": 1,
  "recommended_max_poses_per_batch": 32,
  "warnings": []
}
```

## `OptimizeResult` (`boundry optimize --json` / `summary.json`)

```json
{
  "best_lead": {
    "lead_id": "round_1_lead_1",
    "round_idx": 1,
    "parent_lead_id": "round_0_wt",
    "complex_spec": {
      "structure_path": "opt_out/round_1/lead_1.pdb",
      "paratope_chains": ["H"],
      "antigen_chains": ["A"],
      "crop_mode": "none",
      "crop_radius_angstrom": null
    },
    "cumulative_mutations": {
      "label": null,
      "mutations": [
        {
          "residue_id": "H:3",
          "chain": "H",
          "resseq": 3,
          "icode": "",
          "wt_block": "ALA",
          "mut_block": "TRP"
        }
      ]
    },
    "incremental_mutations": {
      "label": null,
      "mutations": [
        {
          "residue_id": "H:3",
          "chain": "H",
          "resseq": 3,
          "icode": "",
          "wt_block": "ALA",
          "mut_block": "TRP"
        }
      ]
    },
    "cumulative_ddg": -1.42,
    "incremental_ddg": -1.42,
    "ranking_score": -1.42,
    "ddg_raw": -1.42,
    "ddg_gam": null,
    "ddg_stability_raw": 0.35,
    "ddg_std": 0.0,
    "ddg_sem": 0.0,
    "reanchored_ddg": null,
    "structure_path": "opt_out/round_1/lead_1.pdb"
  },
  "final_beam": [],
  "history": {
    "rounds": [],
    "records": []
  },
  "scoring_metric": "ddg_raw",
  "halted_early": false,
  "halt_reason": null,
  "round_history_parquet_path": "opt_out/round_history.parquet",
  "round_history_csv_path": "opt_out/round_history.csv",
  "summary_json_path": "opt_out/summary.json"
}
```

- `BeamLead.structure_path`: Path to the materialized PDB when `--output-dir` is set (or the Round-0 input structure when `round_idx == 0`), or `null` for unpersisted mutated leads when `--output-dir` is omitted.
- `scoring_metric`: `"ddg_gam"` when a GAM model is active, else `"ddg_raw"`.
- `round_history.parquet` / `round_history.csv` (`CandidateRecord` columns):
  `round_idx`, `parent_lead_id`, `incremental_mutations`, `cumulative_mutations`, `ddg_raw`, `ddg_gam`, `ddg_stability_raw`, `ddg_std`, `ddg_sem`, `ddg_median`, `incremental_objective`, `cumulative_ddg`, `ranking_score`, `passed_stability`, `selected_for_beam`.

## `OracleShardPreflight` (`boundry oracle-dataset --check --json`)

```json
{
  "manifest_path": "manifest.json",
  "total_complexes": 40,
  "shard_complexes": 10,
  "estimated_shard_mutations": 3800,
  "protocol_id": "C-pre",
  "num_frames": 10,
  "shard_index": 0,
  "num_shards": 4
}
```

## `OracleShardSummary` (`boundry oracle-dataset --json` / `shard_<i>_summary.json`)

```json
{
  "output_dir": "./oracle_out",
  "shard_parquet_path": "./oracle_out/shard_0_of_4.parquet",
  "shard_index": 0,
  "num_shards": 4,
  "completed_complexes": 10,
  "skipped_complexes": 0,
  "failed_complexes": 0,
  "total_rows_written": 3800,
  "part_paths": [
    "./oracle_out/parts/part_complex_001.parquet"
  ]
}
```

## Mode 3 Oracle Parquet/Arrow Schema (`build_oracle_arrow_schema` / `ORACLE_COLUMN_NAMES`)

Each `parts/part_<complex_id>.parquet` and consolidated `shard_<shard_index>_of_<num_shards>.parquet` file uses schema version `"1.0"` with 17 canonical Arrow columns:

- `complex_id`: `string` (non-null)
- `structure_path`: `string` (non-null)
- `paratope_chains`: `list<string>` (non-null)
- `antigen_chains`: `list<string>` (non-null)
- `protocol_id`: `string` (non-null)
- `num_frames`: `int32` (non-null)
- `mutations`: `string` (non-null)
- `mutation_list`: `list<string>` (non-null)
- `num_mutations`: `int32` (non-null)
- `ddg_raw`: `float64` (non-null)
- `ddg_gam`: `float64` (nullable)
- `ddg_stability_raw`: `float64` (non-null)
- `ddg_std`: `float64` (non-null)
- `ddg_sem`: `float64` (non-null)
- `ddg_median`: `float64` (non-null)
- `per_term_interface_deltas`: `map<string, float64>` (non-null; `tmol` `beta2016` names including `fa_ljatr`, `fa_ljrep`, `fa_elec`, `fa_sol`, `lk_ball`, `hbond`)
- `per_term_stability_deltas`: `map<string, float64>` (non-null; `tmol` `beta2016` names including `fa_ljatr`, `fa_ljrep`, `dunbrack_rot`, `cart_lengths`)

## `BenchmarkShardPreflight` (`boundry benchmark run --check --json`)

```json
{
  "split": "ab_ag",
  "total_complexes": 120,
  "shard_complexes": 30,
  "shard_mutations": 480,
  "protocols": ["C-pre"],
  "num_frames_list": [35],
  "shard_index": 0,
  "num_shards": 4
}
```

## `BenchmarkShardSummary` (`boundry benchmark run --json`)

```json
{
  "output_dir": "./runs_ab_ag",
  "shard_index": 0,
  "num_shards": 4,
  "completed_checkpoints": 30,
  "skipped_checkpoints": 0,
  "failed_complexes": 0,
  "checkpoint_paths": [
    "./runs_ab_ag/checkpoints/C-pre__n35__1ABC_HL_A.json"
  ]
}
```

## `BenchmarkSummaryReport` (`boundry benchmark summarize --json`)

`summary.json` and `boundry benchmark summarize --json` emit:

- `rows`: All `ProtocolLeaderboardRow` entries across splits, protocols, frame counts, and scoring heads (`raw`, `gam_interface`, `gam_interface_stability`), with `overall` metrics, `stratified` (`overall`, `single_point`, `multi_point`, `small_to_large`, `affinity_improving`), `throughput`, and `on_pareto_frontier`.
- `pareto_rows`: Per-split non-dominated rows minimizing `warm_100_seconds_per_mutation` and maximizing `per_complex_mean_pearson_r`.
- `leaderboard_md_path`, `leaderboard_csv_path`, `predictions_csv_path`, `summary_json_path`, `exported_gam_paths`.

## `GamModel` JSON Artifact (`--gam <path>` / `--export-gam-dir`)

Each exported GAM JSON file (`schema_version: "1.0"`) stores `protocol_id`, `split`, `feature_set` (`"interface_only"` or `"interface_plus_stability"`), `intercept`, per-term spline `features` (`name`, `source`, `knots`, `clamp_min`, `clamp_max`, `basis_means`, `coef`, `monotone_increasing`), and `training_metadata` (`n_observations`, `n_clusters`, `ridge_alpha`, `shrink_alpha`, `parent_protocol_id`, `parent_split`, `outer_folds`, `oof_rmse`).

## `BoundryError` (`stderr` with `--json`)

```json
{
  "error_code": "WILD_TYPE_MISMATCH",
  "message": "Residue H:3 is ALA in input structure, not TRP.",
  "hint": "Verify wild-type residue identity against the input structure.",
  "exit_code": 3
}
```

- Exit `3` error codes: `VALIDATION_ERROR`, `RESIDUE_NOT_FOUND`, `WILD_TYPE_MISMATCH`, `INTERFACE_HETATM`, `INTERFACE_CHAIN_BREAK`, `BENCHMARK_DATA_MISSING`.
- Exit `4` error codes: `RUNTIME_ENVIRONMENT_ERROR`.

## CSV Outputs

- **`boundry score --output results.csv`**:
  `mutations,label,ddg_raw,ddg_gam,ddg_stability_raw,ddg_std,ddg_sem,ddg_median,n_frames,per_frame_ddg,per_term_interface_deltas,per_term_stability_deltas`
- **`leaderboard.csv`**:
  `split,protocol_label,num_frames,scoring_head,on_pareto_frontier,num_mutations,num_complexes,num_evaluated_complexes,per_complex_mean_pearson_r,per_complex_mean_spearman_rho,global_pearson_r,global_spearman_rho,mae,rmse,stabilizing_auroc,precision_at_top_10pct,total_phase1_seconds,total_phase2_seconds,cold_seconds_per_mutation,warm_100_seconds_per_mutation,warm_1000_seconds_per_mutation`
- **`predictions.csv`**:
  `split,protocol_label,protocol_id,num_frames,complex_key,entry_id,pdb_id,cluster_id,ddg_exp,is_censored,is_single_point,is_multi_point,is_small_to_large,is_affinity_improving,ddg_raw,ddg_stability_raw,ddg_std,ddg_sem,ddg_median,ddg_gam_interface,ddg_gam_interface_stability,gam_outer_fold`
