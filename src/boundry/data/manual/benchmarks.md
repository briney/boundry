# Boundry Benchmarks & GAM Calibration

Boundry includes a stateless, complex-sharded benchmark suite covering SKEMPI v2, AB-Bind, and ZEMu, alongside per-protocol `beta2016` natural cubic spline Generalized Additive Model (GAM) calibration.

## Dataset Staging (`--data-dir` / `BOUNDRY_BENCHMARK_DATA`)

Benchmark commands resolve dataset files from `--data-dir` or the `BOUNDRY_BENCHMARK_DATA` environment variable:

```bash
export BOUNDRY_BENCHMARK_DATA=/path/to/boundry_benchmarks
boundry benchmark fetch-data --data-dir "$BOUNDRY_BENCHMARK_DATA" --json
```

`fetch-data` atomically downloads `skempi_v2.csv` and extracts `SKEMPI2_PDBs.tgz` into `<data-dir>/pdbs/` (rejecting links, devices, absolute paths, and `..` traversal members). Optional `--zemu-csv-url` and `--ab-bind-csv-url` flags stage `zemu.csv` and `ab_bind.csv`.

If neither `--data-dir` nor `BOUNDRY_BENCHMARK_DATA` points to a staged directory containing the required dataset CSVs, Boundry exits with code `3` and error code `BENCHMARK_DATA_MISSING`.

### Supported Splits (`--split`)

| Split | Source Datasets | Notes |
| --- | --- | --- |
| `ab_ag` | SKEMPI v2 (`AB/AG`) + AB-Bind crystal | Deduplicates `(PDB, canonical_mutation_set)`, removes `hm_` homology models, and orients paratope vs antigen chains automatically. |
| `ab_bind_homology` | AB-Bind (`hm_*`) | Homology-modeled antibody-antigen complexes analyzed separately. |
| `zemu` | ZEMu / `zemu.csv` | Curated subset with experimental `ddG` values. |
| `skempi_all` | Full SKEMPI v2 | All quantifiable SKEMPI v2 complexes (used as parent training corpus for hierarchical GAM shrinkage). |

All splits perform temperature-aware replicate averaging (`ddg_exp = R * T * ln(Kd_mut / Kd_wt)`), exclude censored bounds (`>`, `<`) from continuous regression metrics while retaining unambiguous bounds for classification AUROC, and compute transitive `Hold_out_proteins` union-find `cluster_id` groups so homologous complexes never leak across CV folds.

## Stateless Complex-Level Sharding (`--shard-index` / `--num-shards`)

`boundry benchmark run` groups entries by `(pdb_id, paratope_chains, antigen_chains)` and assigns whole complexes deterministically via `sorted_complex_index % num_shards == shard_index`. Every mutation for a complex stays on a single shard so Phase-1 ensembles and caches are never duplicated across workers.

```bash
# Fast CPU preflight (validates data and reports complex/mutation counts without tmol)
boundry benchmark run \
  --data-dir "$BOUNDRY_BENCHMARK_DATA" \
  --output-dir ./runs_ab_ag \
  --split ab_ag \
  --protocols C-pre,D-gbn2 \
  --num-frames 35 \
  --shard-index 0 \
  --num-shards 4 \
  --check \
  --json

# Execute shards independently across workers or GPUs (scheduler-agnostic)
for shard in 0 1 2 3; do
  boundry benchmark run \
    --data-dir "$BOUNDRY_BENCHMARK_DATA" \
    --output-dir ./runs_ab_ag \
    --split ab_ag \
    --protocols C-pre,D-gbn2 \
    --num-frames 35 \
    --cache-dir ./ensemble_cache \
    --shard-index "$shard" \
    --num-shards 4 \
    --json
done
```

### Checkpointing, Resume, and Per-Site Shells

- **Atomic checkpoints**: Each `(protocol_label, num_frames, complex_key)` task writes `<output-dir>/checkpoints/<protocol>__n<frames>__<complex>.json` via `mkstemp` + `fsync` + `os.replace`. Incomplete `.tmp` files are ignored.
- **Resume (`--resume` / `--no-resume`)**: Completed checkpoints matching the split, protocol label, frame count, `--per-site-shell` mode, and entry IDs are skipped on re-run. Mixing splits in one `--output-dir` fails fast to protect existing checkpoints.
- **Complex error isolation**: Under the default `--on-complex-error record`, invalid complexes are logged to `<output-dir>/errors_shard_<shard_index>.jsonl` while remaining complexes finish.
- **Per-site shell sampling (`--per-site-shell`)**: Groups mutations by their `8.0 A` heavy-atom neighborhood shell and passes each shell as `active_region` to Protocol B (`tmol_backrub`), tagging checkpoints as `<protocol>+per_site_shell`.

## GAM Calibration & Hierarchical Shrinkage

`boundry benchmark summarize` aggregates all shard checkpoints and (unless `--no-fit-gam` is passed) evaluates two calibrated heads alongside `raw`:

- `gam_interface`: 1D clamped natural cubic spline GAM over `beta2016` `per_term_interface_deltas`.
- `gam_interface_stability`: 1D spline GAM over both `per_term_interface_deltas` and `per_term_stability_deltas`.

Calibration uses complex-clustered nested cross-validation (`group_kfold_indices` over `cluster_id`), outer out-of-fold predictions for unbiased leaderboard evaluation, quantile tail clamping, diagonal ridge regularization scaled by knot span, optional monotonicity constraints, and optional L2 shrinkage toward a `skempi_all` parent GAM (`--parent-gam-dir`).

```bash
# 1. Summarize skempi_all and export parent GAM artifacts
boundry benchmark summarize \
  --runs-dir ./runs_skempi_all \
  --output-dir ./summary_skempi_all \
  --fit-gam \
  --export-gam-dir ./gam_parent \
  --json

# 2. Summarize ab_ag with hierarchical shrinkage toward parent GAMs and export ab_bind artifacts
boundry benchmark summarize \
  --runs-dir ./runs_ab_ag \
  --output-dir ./summary_ab_ag \
  --fit-gam \
  --parent-gam-dir ./gam_parent \
  --export-gam-dir ./gam_ab_bind \
  --json
```

### Applying GAM Calibration in `boundry score`

- `--gam auto` (default): Resolves packaged GAM artifacts for `(normalize_gam_protocol_id(protocol), --gam-split)` (default `--gam-split ab_bind`). If none is packaged for that pair, logs a single `WARNING` to `stderr` and leaves `ddg_gam` as `null`.
- `--gam /path/to/model.json`: Loads an explicit exported GAM artifact and populates `ddg_gam` without altering `ddg_raw`. Missing or malformed JSON fails fast with exit `3`.
- `--gam none`: Disables GAM calibration silently (`ddg_gam: null`, zero warnings).

## Leaderboard & Diagnostic Outputs

`boundry benchmark summarize` writes four atomic artifacts to `--output-dir`:

- `leaderboard.md` & `leaderboard.csv`: Per-protocol, per-frame, per-head (`raw`, `gam_interface`, `gam_interface_stability`) accuracy (`per_complex_mean_pearson_r`, `per_complex_mean_spearman_rho`, `global_pearson_r`, `global_spearman_rho`, `mae`, `rmse`, `stabilizing_auroc`, `precision_at_top_10pct`), GPU throughput (`cold_seconds_per_mutation`, `warm_100_seconds_per_mutation`, `warm_1000_seconds_per_mutation`), and per-split Pareto frontier flags (`on_pareto_frontier`), plus diagnostic stratifications (`overall`, `single_point`, `multi_point`, `small_to_large`, `affinity_improving`).
- `predictions.csv`: Mutation-level raw, stability, uncertainty, and out-of-fold GAM predictions.
- `summary.json`: Full machine-readable leaderboard, Pareto frontier, and exported GAM paths.
