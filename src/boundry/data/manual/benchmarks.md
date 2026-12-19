# Boundry Benchmarks

Boundry includes a stateless, complex-sharded benchmark suite covering SKEMPI v2, AB-Bind, and ZEMu, evaluating raw `tmol` `beta2016` REU predictions across protocols and ensemble sizes.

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
| `skempi_all` | Full SKEMPI v2 | All quantifiable SKEMPI v2 complexes. |

All splits perform temperature-aware replicate averaging (`ddg_exp = R * T * ln(Kd_mut / Kd_wt)`), exclude censored bounds (`>`, `<`) from continuous regression metrics while retaining unambiguous bounds for classification AUROC, and compute transitive `Hold_out_proteins` union-find `cluster_id` groups for cluster-aware analysis.

## Stateless Complex-Level Sharding (`--shard-index` / `--num-shards`)

`boundry benchmark run` groups entries by `(pdb_id, paratope_chains, antigen_chains)` and assigns whole complexes deterministically via `sorted_complex_index % num_shards == shard_index`. Every mutation for a complex stays on a single shard so Phase-1 ensembles and caches are never duplicated across workers.

```bash
# Fast CPU preflight (validates data and reports complex/mutation counts without tmol)
boundry benchmark run \
  --data-dir "$BOUNDRY_BENCHMARK_DATA" \
  --output-dir ./runs_ab_ag \
  --split ab_ag \
  --protocols C-pre,D-gbn2 \
  --num-frames 15 \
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
    --num-frames 15 \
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

## Leaderboard & Diagnostic Outputs

`boundry benchmark summarize` aggregates all shard checkpoints and writes four atomic artifacts to `--output-dir`:

```bash
boundry benchmark summarize \
  --runs-dir ./runs_ab_ag \
  --output-dir ./summary_ab_ag \
  --json
```

- `leaderboard.md` & `leaderboard.csv`: Per-protocol, per-frame accuracy in raw `tmol` `beta2016` REU (`scoring_head == "raw"`): `per_complex_mean_pearson_r`, `per_complex_mean_spearman_rho`, `global_pearson_r`, `global_spearman_rho`, `mae`, `rmse`, `stabilizing_auroc`, `precision_at_top_10pct`, GPU throughput (`cold_seconds_per_mutation`, `warm_100_seconds_per_mutation`, `warm_1000_seconds_per_mutation`), and per-split Pareto frontier flags (`on_pareto_frontier`), plus diagnostic stratifications (`overall`, `single_point`, `multi_point`, `small_to_large`, `affinity_improving`).
- `predictions.csv`: Mutation-level raw `ddg_raw`, `ddg_stability_raw`, `ddg_std`, `ddg_sem`, `ddg_median`, and experimental `ddg_exp`.
- `summary.json`: Full machine-readable leaderboard and Pareto frontier summary.
