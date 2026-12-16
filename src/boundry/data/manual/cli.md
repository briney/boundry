# Boundry CLI Reference

All commands support clean `stdout`/`stderr` separation and emit zero ANSI escape codes in `manual` and `--json` outputs.

## `boundry manual [topic]`

Print packaged Markdown documentation to `stdout`.

- `topic` (optional, default `overview`): One of `overview`, `cli`, `protocols`, `workflows`, `benchmarks`, `schemas`.
- Unknown topics print the valid topic list to `stderr` and exit with code `2`.

## `boundry runtime`

Inspect compute device capabilities and installed molecular backends (`tmol`, `openmm`).

```text
boundry runtime [--device DEVICE] [--json]
```

- `--device`: Target compute device (`cpu`, `cuda`, `cuda:<index>`). Defaults to `cuda:0` when CUDA is available, else `cpu`.
- `--json`: Emit `RuntimeInfo` JSON to `stdout`.

## `boundry score`

Validate or score mutations on an antibody-antigen complex.

```text
boundry score STRUCTURE \
  --paratope CHAINS \
  --antigen CHAINS \
  --mutations SPEC_OR_PATH \
  [--protocol NAME] \
  [--num-frames N] \
  [--cache-dir DIR] \
  [--seed S] \
  [--hetatm-policy strict|warn_and_strip|preserve] \
  [--allow-interface-breaks] \
  [--max-poses-per-batch N] \
  [--device DEVICE] \
  [--gam auto|none|PATH] \
  [--gam-split SPLIT] \
  [--output PATH] \
  [--check] \
  [--json]
```

### Arguments & Flags

- `STRUCTURE`: Path to `.pdb`, `.cif`, `.mmcif`, `.pdbx`, or `.bcif`.
- `--paratope`: Comma-separated paratope chain IDs (e.g., `H,L`). Must not overlap `--antigen`.
- `--antigen`: Comma-separated antigen chain IDs (e.g., `A`).
- `--mutations`: Mutation specification(s) or path to a mutation file (may be repeated).
- `--protocol`: Phase-1 ensemble protocol or preset (`single_frame`, `A-gbn2`, `A-tip3p`, `B-35k`, `B-short`, `B-mala`, `C-pre`, `C-post`, `D-gbn2`, `D-tip3p`, or canonical names `openmm_md`, `tmol_backrub`, `tmol_fastrelax`, `openmm_md_fastrelax`). Defaults to `single_frame`.
- `--num-frames`: Optional positive integer override for the number of Phase-1 ensemble frames.
- `--cache-dir`: Optional directory for content-addressed `EnsembleCache` storage of Phase-1 wild-type `PoseStack` ensembles.
- `--seed`: Optional integer random seed override for Phase-1 sampling and Phase-2 packing/perturbation.
- `--hetatm-policy`: `strict` (default), `warn_and_strip`, or `preserve`.
- `--allow-interface-breaks`: Allow polymer chain breaks within the `8.0 A` active shell around a target mutation.
- `--max-poses-per-batch`: Positive integer override for `PoseStack` batch size.
- `--device`: Compute device (`cpu`, `cuda`, `cuda:<index>`).
- `--gam`: GAM calibration mode (`auto` default, `none` to disable silently, or path to a calibrated GAM JSON artifact).
- `--gam-split`: Benchmark split name used when `--gam auto` resolves packaged GAM artifacts (default `ab_bind`).
- `--output`: Write results atomically to `.json` or `.csv`.
- `--check`: Run CPU preflight validation only and emit a `PreflightReport`.
- `--json`: Emit strict JSON to `stdout` (and structured `BoundryError` JSON to `stderr` on failure).

### Mutation Grammar

Single mutation syntax:

```text
<chain>:<wt><resseq>[<icode>]<mut>
```

- `<wt>` and `<mut>` may be 1-letter standard amino-acid codes (`A`-`Y`) or 3-letter chemical-block names (e.g., `H:Y100AW`, `H:TYR100ATRP`, `A:G-2A`).
- **Inline `--mutations`**:
  - Comma-separated single-site mutations: `--mutations H:A3A,H:A3W` (2 `MutationSet`s).
  - Semicolon-separated `MutationSet` groups (for multi-site mutations inline): `--mutations "H:A3A;H:Y100AW,L:S91A"` (2 `MutationSet`s, where the second contains 2 simultaneous substitutions).
- **Mutation file (`--mutations path/to/muts.txt`)**:
  - One `MutationSet` per non-empty line; blank lines and `#` comment lines are ignored.
  - Comma-separated substitutions on a single line (e.g., `H:Y100AW,L:S91A`) form one multi-site `MutationSet`.

### Examples

```bash
boundry manual protocols
boundry runtime --json
boundry score complex.pdb --paratope H,L --antigen A --mutations H:Y100AW --check --json
boundry score complex.pdb --paratope H --antigen A --mutations mutations.txt --hetatm-policy warn_and_strip --output results.json --json
boundry score complex.pdb --paratope H,L --antigen A --mutations H:Y100AW --protocol C-pre --num-frames 10 --cache-dir ./cache --seed 0 --gam none --json
```

## `boundry optimize`

Run Mode 2 multi-round beam-search affinity optimization (or CPU preflight with `--check`). See `boundry manual workflows` for `ProposalGenerator`, two-stage epistasis, liability/stability guardrails, and lossless lead materialization details.

```text
boundry optimize STRUCTURE \
  --paratope CHAINS \
  --antigen CHAINS \
  [--positions RES_IDS] \
  [--design-radius 6.0] \
  [--allowed-aas AAS] \
  [--rounds 3] \
  [--beam-width 4] \
  [--mutations-per-round 1] \
  [--top-k-singles 15] \
  [--max-stability-ddg 2.5] \
  [--ucb-lambda 0.0] \
  [--require-improvement|--no-require-improvement] \
  [--reanchor-every N] \
  [--lead-materialization parent_backbone_relax|medoid_frame] \
  [--exclude-unpaired-cys|--allow-unpaired-cys] \
  [--exclude-n-glycan-motif|--allow-n-glycan-motif] \
  [--exclude-pro-in-helix|--allow-pro-in-helix] \
  [--protocol single_frame] \
  [--num-frames N] \
  [--max-min-iter 200] \
  [--cache-dir DIR] \
  [--output-dir DIR] \
  [--gam auto|none|PATH] \
  [--gam-split ab_bind] \
  [--hetatm-policy strict|warn_and_strip|preserve] \
  [--allow-interface-breaks] \
  [--device DEVICE] \
  [--seed 0] \
  [--check] \
  [--json]
```

### Key Flags

- `--positions`: Explicit residue IDs (`<chain>:<resseq>[<icode>]`, comma-separated or repeated). Auto-selects paratope contacts within `--design-radius` (default `6.0 A`) if omitted.
- `--allowed-aas`: Comma-separated or repeated canonical 1-letter or 3-letter amino acids (default: all 20 standard AAs).
- `--rounds` / `--beam-width`: Number of rounds (default `3`) and leads kept per round (default `4`).
- `--mutations-per-round` / `--top-k-singles`: `1` runs single-site saturation; `>= 2` runs Stage-1 single-site saturation followed by Stage-2 combinations of the top `--top-k-singles` (default `15`) stability-passing singles.
- `--max-stability-ddg` / `--ucb-lambda`: Unbound monomer stability ceiling in REU (default `2.5`) and SEM penalty multiplier (default `0.0`).
- `--require-improvement / --no-require-improvement`: Require incremental improvement over the parent lead (default `--require-improvement`, halting early if none improve).
- `--reanchor-every`: Optional round interval to re-score winning cumulative mutations directly against Round-0 WT.
- `--lead-materialization`: `parent_backbone_relax` (default) or `medoid_frame`.
- Liability filters: `--exclude-unpaired-cys/--allow-unpaired-cys` (default exclude), `--exclude-n-glycan-motif/--allow-n-glycan-motif` (default exclude), `--exclude-pro-in-helix/--allow-pro-in-helix` (default allow).
- `--output-dir`: Persists materialized lead PDBs, `round_history.parquet`, `round_history.csv`, and `summary.json` (when omitted, returned mutated leads report `structure_path: null`).
- `--gam` / `--gam-split`: Defaults to `auto` / `ab_bind`; missing packaged GAM logs one `WARNING` to `stderr` and falls back to `ddg_raw`.

## `boundry oracle-dataset`

Stream one deterministic complex shard of Mode 3 Parquet/Arrow oracle data from a `.json`, `.jsonl`, or `.csv` manifest (or CPU preflight with `--check`).

```text
boundry oracle-dataset MANIFEST \
  --output-dir DIR \
  [--structures-dir DIR] \
  [--protocol C-pre] \
  [--num-frames N] \
  [--max-min-iter 200] \
  [--cache-dir DIR] \
  [--shard-index 0] \
  [--num-shards 1] \
  [--allowed-aas AAS] \
  [--exclude-unpaired-cys|--allow-unpaired-cys] \
  [--exclude-n-glycan-motif|--allow-n-glycan-motif] \
  [--exclude-pro-in-helix|--allow-pro-in-helix] \
  [--gam auto|none|PATH] \
  [--gam-split ab_bind] \
  [--hetatm-policy strict|warn_and_strip|preserve] \
  [--allow-interface-breaks] \
  [--on-complex-error record|raise] \
  [--resume|--no-resume] \
  [--device DEVICE] \
  [--seed 0] \
  [--check] \
  [--json]
```

### Key Flags

- `MANIFEST`: Path to `.json`, `.jsonl`, or `.csv` complex manifest.
- `--output-dir`: Target directory for `parts/part_<complex_id>.parquet`, consolidated `shard_<i>_of_<N>.parquet`, `shard_<i>_summary.json`, and `errors_shard_<i>.jsonl`.
- `--structures-dir`: Base directory for resolving relative `structure_path` entries (defaults to manifest parent directory).
- `--shard-index` / `--num-shards`: Deterministic complex-level sharding (`0 <= shard_index < num_shards`).
- `--allowed-aas` and liability flags (`--exclude-unpaired-cys/--allow-unpaired-cys`, `--exclude-n-glycan-motif/--allow-n-glycan-motif`, `--exclude-pro-in-helix/--allow-pro-in-helix`): Control saturation policies (`paratope_saturation`, `interface_saturation`); all three liability filters default to disabled (`--allow-*`) for unbiased oracle scans.
- `--on-complex-error`: `record` (default, logs per-complex failures to `errors_shard_<i>.jsonl`) or `raise`.
- `--resume / --no-resume`: Skip valid matching per-complex Parquet parts via footer metadata inspection (default `--resume`; conflicting `protocol_id` or `num_frames` raises exit `3`).

## `boundry benchmark`

Head-to-head SKEMPI v2, AB-Bind, and ZEMu benchmark workflows. See `boundry manual benchmarks` for dataset staging, sharding, and GAM calibration details.

### `boundry benchmark fetch-data`

```text
boundry benchmark fetch-data [--data-dir PATH] [--skempi-csv-url URL] [--skempi-pdbs-url URL] [--zemu-csv-url URL] [--ab-bind-csv-url URL] [--timeout-seconds SEC] [--json]
```

- `--data-dir`: Target directory for staged benchmark CSVs and extracted `pdbs/` (falls back to `BOUNDRY_BENCHMARK_DATA`; missing raises `BENCHMARK_DATA_MISSING`, exit `3`).

### `boundry benchmark run`

```text
boundry benchmark run \
  --output-dir PATH \
  [--data-dir PATH] \
  [--split ab_ag|ab_bind_homology|zemu|skempi_all] \
  [--protocols C-pre] \
  [--num-frames 35] \
  [--cache-dir PATH] \
  [--shard-index 0] \
  [--num-shards 1] \
  [--per-site-shell] \
  [--hetatm-policy strict|warn_and_strip|preserve] \
  [--allow-interface-breaks] \
  [--on-complex-error record|raise] \
  [--resume|--no-resume] \
  [--max-min-iter 200] \
  [--seed 0] \
  [--device DEVICE] \
  [--check] \
  [--json]
```

- `--protocols`: Comma-separated or repeated protocol preset names (default `C-pre`).
- `--num-frames`: Comma-separated or repeated positive frame counts (default `35`).
- `--shard-index` / `--num-shards`: Deterministic complex-level sharding (`0 <= shard_index < num_shards`).
- `--per-site-shell`: Scope Protocol B (`tmol_backrub`) Phase-1 sampling per `8.0 A` mutation shell.
- `--check`: Fast CPU shard preflight without invoking `tmol` scoring.

### `boundry benchmark summarize`

```text
boundry benchmark summarize \
  --runs-dir PATH \
  --output-dir PATH \
  [--fit-gam/--no-fit-gam] \
  [--export-gam-dir PATH] \
  [--parent-gam-dir PATH] \
  [--min-complex-mutations 3] \
  [--json]
```

- `--runs-dir`: Directory created by `boundry benchmark run` containing `checkpoints/`.
- `--fit-gam / --no-fit-gam`: Fit nested-CV `beta2016` spline GAM heads (`gam_interface`, `gam_interface_stability`) alongside `raw` (default `--fit-gam`).
- `--export-gam-dir`: Export calibrated `gam_interface` JSON artifacts as `<export-gam-dir>/<protocol>/<split>.json`.
- `--parent-gam-dir`: Directory of parent GAM artifacts (`skempi_all.json`) for hierarchical L2 shrinkage.
