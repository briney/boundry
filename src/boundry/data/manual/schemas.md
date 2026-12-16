# Boundry JSON & CSV Schemas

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
