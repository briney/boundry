# Boundry Manual

Boundry (`v0.0.1`, Milestone 4) is a GPU-accelerated conformational-ensemble ddG engine for antibody-antigen interfaces built on `tmol` and optional OpenMM.

## Capabilities

- **Structure preparation & validation**: Reads `.pdb`, `.cif`, `.mmcif`, `.pdbx`, and `.bcif` complexes, maps residue numbering losslessly (negative residue numbers and insertion codes), crops to partner chains (`--paratope` and `--antigen`), strips crystallographic waters, maps `MSE` to `MET`, and detects disulfide and glycosidic covalent links.
- **HETATM policy (`HetatmPolicy`)**:
  - `strict` (default): Fails with `INTERFACE_HETATM` (exit `3`) if any non-water `HETATM` lies within `5.0 A` of the opposing partner; strips distal `HETATM` blocks with a warning on `stderr`.
  - `warn_and_strip`: Strips all non-water `HETATM` blocks and logs warnings to `stderr`.
  - `preserve`: Retains interface non-polymer `HETATM` blocks and parameterizes them via `tmol` ligand preparation.
- **Fast CPU preflight (`--check`)**: Validates the structure, protocol preset, partner chains, mutation syntax, wild-type residue identity, and interface chain-break rules; counts unique `8.0 A` heavy-atom neighborhood shells; and recommends VRAM-bounded `PoseStack` batch sizes without invoking `tmol` scoring kernels.
- **Phase-1 conformational ensemble protocols (`--protocol`, `generate_ensemble`)**: Supports `single_frame`, Protocol A (`openmm_md` / `A-gbn2` / `A-tip3p`), Protocol B (`tmol_backrub` / `B-35k` / `B-short` / `B-mala`), Protocol C (`tmol_fastrelax` / `C-pre` / `C-post`), and Protocol D (`openmm_md_fastrelax` / `D-gbn2` / `D-tip3p`), with atomic on-disk caching via `EnsembleCache` (`--cache-dir`).
- **Phase-2 ensemble ddG scoring**: Runs an initial C-alpha-restrained `beta2016` settle minimization (or consumes a Phase-1 ensemble), packs WT + mutant rotamers deterministically per shell, runs shell-masked Cartesian L-BFGS minimization with SE(3)-invariant C-alpha pair restraints (and optional `fa_ljrep` ramping / perturbations), and computes both interface binding ddG (`ddg_raw`) and unbound monomer stability delta (`ddg_stability_raw`) with per-term decompositions.
- **Per-protocol GAM calibration (`--gam`, `--gam-split`)**: Applies calibrated 1D natural cubic spline GAMs over `beta2016` per-term energy deltas to populate `ddg_gam` without altering `ddg_raw`.
- **Mode 2 iterative beam-search affinity optimization (`boundry optimize`, `optimize_interface`)**: Multi-round paratope affinity maturation with 19x shell-amortized single-site saturation and two-stage top-K combinatorial epistasis scanning, pluggable external `ProposalGenerator` hooks, emergent sequence-liability (`N-X-[S/T]`, unpaired Cys, optional helical Pro) and monomer stability (`--max-stability-ddg`) guardrails, cross-beam sequence deduplication, optional Round-0 WT re-anchoring, and lossless insertion-code-preserving lead PDB materialization.
- **Mode 3 streaming Parquet/Arrow oracle dataset generation (`boundry oracle-dataset`, `run_oracle_shard`)**: Multi-complex JSON/JSONL/CSV manifest ingestion (`explicit`, `paratope_saturation`, `interface_saturation`), stateless complex-level sharding (`--shard-index`/`--num-shards`), atomic footer-validated per-complex Parquet checkpointing, and constant-memory streaming `ParquetWriter` shard consolidation.
- **Stateless sharded benchmarking (`boundry benchmark`)**: Supports SKEMPI v2 / AB-Bind / ZEMu staging (`fetch-data`), deterministic complex-sharded evaluation with atomic checkpoints (`run`), and nested-CV GAM fitting with stratified leaderboards and per-split Pareto frontier summaries (`summarize`).

## Manual Topics

Run `boundry manual <topic>` for focused reference pages:

- `overview` (default): Architecture, policies, and exit codes.
- `cli`: Exact command syntax, mutation grammar, and flags.
- `protocols`: Phase-1 ensemble protocols (A/B/C/D), presets, restraints, and `EnsembleCache`.
- `workflows`: Mode 1 (`score`), Mode 2 (`optimize` + `ProposalGenerator`), and Mode 3 (`oracle-dataset` Parquet/Arrow oracle).
- `benchmarks`: SKEMPI v2 / AB-Bind / ZEMu staging, stateless sharding, GAM fitting, and leaderboards.
- `schemas`: JSON, CSV, and Parquet/Arrow output schemas and structured error payloads.

## Stream Hygiene & Exit Codes

- `stdout` receives only the requested payload (plain Markdown for `manual`, strict JSON for `--json`, or clean summary text).
- Warnings and structured errors are written exclusively to `stderr`.
- Exit codes:
  - `0`: Success.
  - `2`: CLI usage error or unknown manual topic.
  - `3`: Input validation or benchmark data error (`ValidationError`, `ResidueNotFoundError`, `WildTypeMismatchError`, `InterfaceHetatmError`, `InterfaceChainBreakError`, `BENCHMARK_DATA_MISSING`).
  - `4`: Runtime or compute device error (`RuntimeEnvironmentError`, missing `tmol` or unavailable CUDA device).
