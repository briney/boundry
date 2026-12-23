# Boundry CLI Reference

Boundry exposes five top-level commands: `manual`, `doctor`, `score`, `optimize`, and `benchmark`. All commands maintain clean `stdout`/`stderr` separation and emit zero ANSI escape codes in `manual` and `--json` outputs.

## `boundry manual [topic]`

Print packaged plain-Markdown documentation to `stdout`.

- `topic` (optional, default `overview`): One of `overview`, `cli`, `protocols`, `workflows`, `benchmarks`, `schemas`.
- Unknown topics print the valid topic list to `stderr` and exit with code `2`.

## `boundry doctor`

Inspect compute device capabilities and installed molecular backends (`tmol`, `openmm`).

```text
boundry doctor [--device DEVICE] [--json]
```

- `--device`: Target compute device (`cpu`, `cuda`, `cuda:<index>`). Defaults to `cuda:0` when CUDA is available, else `cpu`.
- `--json`: Emit `RuntimeInfo` JSON to `stdout`.

## `boundry score`

Validate (`--check`) or score mutations in `tmol` `beta2016` REU for either a single PDB/mmCIF structure or a multi-complex manifest. Boundry automatically detects whether `INPUT` is a structure file or a manifest file (by extension and content sniffing).

### Single-Structure Usage

```text
boundry score STRUCTURE \
  --paratope CHAINS \
  --antigen CHAINS \
  (--mutations SPEC_OR_PATH | --scan paratope_saturation|interface_saturation [--positions RES_IDS] [--design-radius 6.0]) \
  [--mode fast|default|accurate] \
  [--funnel-fraction 0.25 | --no-funnel] \
  [--protocol NAME [--num-frames N]] \
  [--max-min-iter 200] \
  [--max-poses-per-batch N] \
  [--allowed-aas AAS] \
  [--exclude-unpaired-cys|--allow-unpaired-cys] \
  [--exclude-n-glycan-motif|--allow-n-glycan-motif] \
  [--exclude-pro-in-helix|--allow-pro-in-helix] \
  [--cache-dir DIR] \
  [--hetatm-policy strict|warn_and_strip|preserve_glycans|preserve] \
  [--crop-mode chains|domains|none] \
  [--crop-radius ANGSTROMS] \
  [--allow-interface-breaks] \
  [--device DEVICE] \
  [--seed S] \
  [--output FILE.{json,csv,parquet}] \
  [--check] \
  [--json]
```

### Multi-Complex Manifest Usage

```text
boundry score MANIFEST \
  --output DIR_OR_FILE \
  [--structures-dir DIR] \
  [--mode fast|default|accurate] \
  [--funnel-fraction 0.25 | --no-funnel] \
  [--protocol NAME [--num-frames N]] \
  [--max-min-iter 200] \
  [--max-poses-per-batch N] \
  [--shard-index 0] \
  [--num-shards 1] \
  [--allowed-aas AAS] \
  [--exclude-unpaired-cys|--allow-unpaired-cys] \
  [--exclude-n-glycan-motif|--allow-n-glycan-motif] \
  [--exclude-pro-in-helix|--allow-pro-in-helix] \
  [--cache-dir DIR] \
  [--hetatm-policy strict|warn_and_strip|preserve_glycans|preserve] \
  [--allow-interface-breaks] \
  [--on-complex-error record|raise] \
  [--resume|--no-resume] \
  [--device DEVICE] \
  [--seed S] \
  [--check] \
  [--json]
```

### Shared Scoring & Runtime Mode Flags

- `INPUT`: Path to a structure (`.pdb`, `.ent`, `.cif`, `.mmcif`, `.pdbx`, `.bcif`, or content-sniffed PDB/mmCIF) or a multi-complex manifest (`.json`, `.jsonl`, `.ndjson`, `.csv`, `.tsv`, `.parquet`, `.pq`, or content-sniffed text/Parquet manifest).
- `--mode`: Empirically calibrated runtime preset (`fast`, `default`, or `accurate`). Defaults to `default` when neither `--mode` nor `--protocol` is passed. Mutually exclusive with `--protocol`.
  - `fast`: `B-short(5) + C-pre(5)` (`10` frames, pure `tmol`).
  - `default`: `B-short(15) + C-pre(15)` (`30` frames, pure `tmol`).
  - `accurate`: Two-stage top-25% funnel (`B-short(5)+C-pre(5)` -> `B-short(15)+C-pre(15)+D-gbn2(15)`, `45` frames for promoted candidates; requires `boundry[md]`).
- `--funnel-fraction`: Stage-1 promotion fraction in `(0.0, 1.0]` for `--mode accurate` (default `0.25`; promotes `max(16, ceil(funnel_fraction * M))` candidates, skipping Stage 1 automatically when `M <= 16`). Rejected on non-`accurate` modes or with `--no-funnel`.
- `--no-funnel`: Equivalent to `--funnel-fraction 1.0` under `--mode accurate` (skips Stage 1 and scores every candidate on all `45` frames).
- `--protocol`: Expert single-protocol override (`single_frame`, `A-gbn2`, `A-tip3p`, `B-35k`, `B-short`, `B-mala`, `C-pre`, `C-post`, `D-gbn2`, `D-tip3p`, or canonical names `openmm_md`, `tmol_backrub`, `tmol_fastrelax`, `openmm_md_fastrelax`). Mutually exclusive with `--mode`.
- `--num-frames`: Optional positive integer override for Phase-1 frame count. Requires an explicit `--protocol`.
- `--max-min-iter`: Maximum Phase-2 Cartesian L-BFGS iterations (default `200`).
- `--max-poses-per-batch`: Positive integer override for `PoseStack` batch size.
- `--cache-dir`: Optional directory for content-addressed `EnsembleCache` storage of Phase-1 wild-type `PoseStack` ensembles.
- `--hetatm-policy`: `strict` (default, fails on non-water HETATMs within `5.0 A` of the opposing partner), `warn_and_strip`, `preserve_glycans` (recommended for raw unstripped RCSB structures: retains intact `N`-/`O`-glycans and free reducing `GLYCAM_06j-1` sugars across all modes while stripping crystallization buffers, metal salts, cofactors, and severed/incomplete glycan stubs with warnings), or `preserve`. Under `preserve`: covalently linked `N`-/`O`-glycans (with automatic transitive partner inheritance across separate wwPDB oligosaccharide chain IDs), free reducing `GLYCAM_06j-1` oligosaccharides, and the 17 end-to-end supported monatomic structural metal/halide ions (`CA`, `CD`, `CO`, `CU`, `FE`, `FE2`, `HG`, `K`, `MG`, `MN`, `NA`, `NI`, `ZN`, `CL`, `BR`, `F`, `IOD`) are supported across all modes and protocols including `--mode accurate` and OpenMM MD (emitting a warning when a mutation target lies within `<= 2.6 A` of a preserved transition-metal ion); arbitrary non-GLYCAM organic ligands/cofactors are supported in pure-`tmol` modes (`--mode fast`, `--mode default`, `B`, `C`, `single_frame`) and fail fast during OpenMM preflight (Issue `#12` follow-up).
- `--allow-interface-breaks`: Allow polymer chain breaks within the `8.0 A` active shell around a target mutation.
- `--device`: Compute device (`cpu`, `cuda`, `cuda:<index>`).
- `--seed`: Optional integer random seed override for Phase-1 sampling and Phase-2 packing/perturbation.
- `--check`: Run fast CPU preflight validation without invoking `tmol` scoring kernels (validates OpenMM availability and, under `--hetatm-policy preserve`, pure-Python GLYCAM/ion support for `--mode accurate` / OpenMM protocols).
- `--json`: Emit strict JSON to `stdout` (and structured `BoundryError` JSON to `stderr` on failure).

### Single-Structure Flags

- `--paratope` / `--antigen`: Required comma-separated chain IDs (e.g., `--paratope H,L --antigen A`). Must not overlap. Separate-chain covalent `N`-/`O`-glycans attached to `--paratope` or `--antigen` inherit their host partner automatically (non-covalent free glycans or ligands on separate chains must be listed in `--paratope`/`--antigen` or cropped with `--crop-mode chains`). Rejected for manifest inputs.
- `--mutations`: Inline mutation spec(s) or path to a newline-delimited mutation file (may be repeated). Mutually exclusive with `--scan`.
- `--scan`: Single-structure saturation scan (`paratope_saturation` or `interface_saturation`). Mutually exclusive with `--mutations`.
- `--positions` / `--design-radius`: Optional explicit residue IDs (requires `--scan`) and heavy-atom interface cutoff in Angstroms (default `6.0`) for saturation scanning.
- `--allowed-aas` and `--exclude-unpaired-cys/--allow-unpaired-cys`, `--exclude-n-glycan-motif/--allow-n-glycan-motif`, `--exclude-pro-in-helix/--allow-pro-in-helix`: Control `--scan` palettes and liability filters (all three liability filters default to `--allow-*` in `score`).
- `--crop-mode` / `--crop-radius`: Cropping policy for single-structure inputs (`chains` default, `domains`, or `none`). Passing `--crop-radius 25.0` (e.g., on `>1,000`-residue viral trimers) implies `--crop-mode domains`, keeping all paratope chains plus antigen residues within the cutoff while stitching `<= 2`-residue gaps and preventing 1-residue fragments. Rejected for manifest inputs (configure `crop_mode` and `crop_radius_angstrom` per manifest entry).
- `--output`: Optional atomic output file ending in `.json`, `.csv`, or `.parquet`/`.pq` (Parquet uses the canonical 16-column Arrow schema; `--check` supports `.json` and `.csv`).

### Manifest Flags

- `--output`: Required when scoring a manifest (optional with `--check`). Pass a directory path for sharded/resumable runs (`parts/part_<complex_id>.parquet`, `shard_<i>_of_<N>.parquet`, `shard_<i>_summary.json`, `errors_shard_<i>.jsonl`), or pass a single file ending in `.parquet`, `.pq`, `.csv`, or `.json` when `--num-shards 1`.
- `--structures-dir`: Base directory for resolving relative `structure_path` entries (defaults to the manifest parent directory).
- `--shard-index` / `--num-shards`: Deterministic complex-level sharding (`0 <= shard_index < num_shards`).
- `--on-complex-error`: `record` (default, logs per-complex failures to `errors_shard_<i>.jsonl`) or `raise`.
- `--resume / --no-resume`: Skip valid matching per-complex Parquet parts via footer metadata inspection (default `--resume`; conflicting `protocol_id` or `num_frames` raises exit `3`).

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
boundry doctor --json

# Single structure with default mode (B-short(15) + C-pre(15))
boundry score complex.pdb --paratope H,L --antigen A --mutations H:Y100AW --check --json
boundry score complex.pdb --paratope H,L --antigen A --mutations mutations.txt --mode accurate --cache-dir ./cache --output results.parquet --json

# Giant viral homotrimer cropped to 25 A around the antibody paratope
boundry score trimer.cif --paratope H,L --antigen A,B,C --crop-radius 25.0 --mutations mutations.txt --mode accurate --json

# Glycosylated crystal structure (retains intact N-/O-glycans across all modes, strips buffers/ions)
boundry score glycosylated.cif --paratope H,L --antigen A --hetatm-policy preserve_glycans --mutations H:G112W --mode accurate --json

# Glycosylated or metal-stabilized complex (preserves separate-chain covalent glycans & structural ions)
boundry score glycosylated.cif --paratope H,L --antigen A --hetatm-policy preserve --mutations H:G112W --mode accurate --json

# Single structure paratope saturation scan
boundry score complex.pdb --paratope H,L --antigen A --scan paratope_saturation --mode fast --output scan.parquet --json

# Multi-complex manifest (directory output with sharding + resume)
boundry score manifest.json --output ./oracle_out --structures-dir ./pdbs --mode default --shard-index 0 --num-shards 4 --json

# Multi-complex manifest (single-file Parquet output when --num-shards 1)
boundry score manifest.parquet --output combined.parquet --mode fast --json
```

## `boundry optimize`

Run Mode 2 multi-round beam-search affinity optimization in raw `tmol` `beta2016` REU (or CPU preflight with `--check`). See `boundry manual workflows` for `ProposalGenerator`, two-stage epistasis, liability/stability guardrails, and lossless lead materialization details.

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
  [--mode fast|default|accurate] \
  [--funnel-fraction 0.25 | --no-funnel] \
  [--protocol NAME [--num-frames N]] \
  [--max-min-iter 200] \
  [--cache-dir DIR] \
  [--output-dir DIR] \
  [--hetatm-policy strict|warn_and_strip|preserve_glycans|preserve] \
  [--crop-mode chains|domains|none] \
  [--crop-radius ANGSTROMS] \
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
- `--mode` / `--funnel-fraction` / `--no-funnel` / `--protocol` / `--num-frames`: Same scoring-mode resolution as `boundry score` (defaults to `--mode default`). Under `--mode accurate`, Stage-2 promoted finalists rank ahead of unpromoted Stage-1 candidates without shifting physical REU scores.
- `--crop-mode` / `--crop-radius`: Optional Round-0 structure cropping (`chains` default, `domains`, or `none`); passing `--crop-radius 25.0` implies `--crop-mode domains` for giant multi-domain antigens.
- `--output-dir`: Persists materialized lead structures (`lead_<rank>.pdb`, or `lead_<rank>.cif` automatically when any preserved chain ID has length `> 1` or residue name has length `> 3`), `round_history.parquet`, `round_history.csv`, and `summary.json` (when omitted, returned mutated leads report `structure_path: null`).

## `boundry benchmark`

Head-to-head SKEMPI v2, AB-Bind, and ZEMu benchmark workflows. See `boundry manual benchmarks` for dataset staging, sharding, and leaderboard details.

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
  [--hetatm-policy strict|warn_and_strip|preserve_glycans|preserve] \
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
  [--min-complex-mutations 3] \
  [--json]
```

- `--runs-dir`: Directory created by `boundry benchmark run` containing `checkpoints/`.
- `--output-dir`: Target directory for `leaderboard.md`, `leaderboard.csv`, `predictions.csv`, and `summary.json`.
- `--min-complex-mutations`: Minimum uncensored mutations per complex required for per-complex correlations (default `3`).
