# Boundry Manual

Boundry is a GPU-accelerated conformational-ensemble ddG engine and iterative affinity-maturation framework for antibody-antigen interfaces built on `tmol` and optional OpenMM.

## Capabilities

- **Structure preparation & validation**: Reads `.pdb`, `.cif`, `.mmcif`, `.pdbx`, and `.bcif` complexes, maps residue numbering losslessly (negative residue numbers and insertion codes), crops to partner chains (`--paratope` and `--antigen`) or epitope-proximal antigen domains (`--crop-mode domains --crop-radius 25.0` for `>1,000`-residue viral trimers), strips crystallographic waters, maps `MSE` to `MET`, detects disulfide and aldose/ketose (`C1`/`C2`) glycosidic covalent links, and transitively inherits partner membership for separate-chain covalent `N`-/`O`-glycans.
- **HETATM policy (`HetatmPolicy`)**:
  - `strict` (default): Fails with `INTERFACE_HETATM` (exit `3`) if any non-water `HETATM` lies within `5.0 A` of the opposing partner; strips distal `HETATM` blocks with a warning on `stderr`.
  - `warn_and_strip`: Strips all non-water `HETATM` blocks and logs warnings to `stderr`.
  - `preserve_glycans`: Recommended for raw unstripped RCSB `.cif`/`.pdb` structures when retaining biological carbohydrates across all modes (`fast`, `default`, `accurate`). Retains intact covalently linked `N`-/`O`-glycans and free reducing `GLYCAM_06j-1` oligosaccharides while automatically stripping crystallization buffers/salts (`SO4`, `GOL`, `PEG`), cofactors/small molecules, bare metal ions, and severed or incomplete glycan stubs with warnings on `stderr`.
  - `preserve`: Retains all non-polymer blocks and covalent glycosidic trees across two capability tiers:
    - *All protocols & modes (including OpenMM MD `gbn2`/`tip3pfb` and `--mode accurate`)*: Covalently linked `N`-/`O`-glycans, free reducing `GLYCAM_06j-1` oligosaccharides (`amber14/GLYCAM_06j-1.xml`), and the 17 end-to-end supported monatomic structural metal/halide ions (`amber14/tip3pfb.xml`: `CA`, `CD`, `CO`, `CU`, `FE`, `FE2`, `HG`, `K`, `MG`, `MN`, `NA`, `NI`, `ZN`, `CL`, `BR`, `F`, `IOD`). Emits a warning if a target mutation directly coordinates (`<= 2.6 A`) a preserved transition-metal ion.
    - *Pure-`tmol` protocols & modes (`--mode fast`, `--mode default`, `B`, `C`, `single_frame`)*: Arbitrary non-GLYCAM organic small-molecule ligands and cofactors as well (via cached deterministic `tmol` RDKit/MMFF94 ligand preparation). Unmatched organic small molecules fail fast during OpenMM preflight with a hint to use `--mode default`/`fast` or `--hetatm-policy preserve_glycans`/`warn_and_strip` (OpenMM small-molecule force fields are tracked in Issue `#12`).
    - Structural metal ions run non-bonded in `tmol` (full `beta2016` `fa_ljatr`/`fa_ljrep`/`fa_lk`/`fa_elec` without cross-interface coordination bonds) so rigid-body unbinding and mutations on metal-adjacent residues stay clean.
- **Empirically calibrated runtime modes (`--mode fast | default | accurate`)**:
  - `fast`: `B-short(5) + C-pre(5)` (`10` frames, pure `tmol`, no OpenMM required) — fast high-throughput screening.
  - `default` (used whenever neither `--mode` nor `--protocol` is passed): `B-short(15) + C-pre(15)` (`30` frames, pure `tmol`, no OpenMM required) — balanced accuracy and speed.
  - `accurate`: Two-stage top-25% funnel (`--funnel-fraction 0.25`, or `--no-funnel` to score all candidates on all `45` frames). Stage 1 screens all candidates on 5 equispaced frames subsampled from `B-short(15)` and `C-pre(15)` (`10` frames); Stage 2 promotes the top `max(16, ceil(funnel_fraction * M))` candidates to the full `B-short(15) + C-pre(15) + D-gbn2(15)` multi-physics ensemble (`45` frames), reusing the cached Stage-1 `B-short(15)` and `C-pre(15)` ensembles. On `8.0 A` shells containing preserved `GLYCAM_06j-1` glycans, `--mode accurate` also applies a two-stage `(0.25, 1.0)` `fa_ljrep` clash-relief ramp on the `B-short` and `C-pre` legs (leaving protein-only shells at `(1.0,)` and `D-gbn2` at `(0.02, 0.25, 0.55, 1.0)`). Small panels (`M <= 16`) automatically skip Stage 1 and evaluate all candidates on all `45` frames. Requires `pip install 'boundry[md]'` (`openmm` + `pdbfixer`).
  - Expert single-protocol override: Pass `--protocol <name>` (and optional `--num-frames N`) instead of `--mode` to run any single Phase-1 protocol (`single_frame`, `A-gbn2`, `A-tip3p`, `B-35k`, `B-short`, `B-mala`, `C-pre`, `C-post`, `D-gbn2`, `D-tip3p`).
- **Units (`tmol` `beta2016` REU)**: All predicted binding energies (`ddg_raw`), monomer stability deltas (`ddg_stability_raw`), uncertainties (`ddg_std`, `ddg_sem`, `ddg_median`), and per-term decompositions are reported directly in raw `tmol` `beta2016` Rosetta Energy Units (REU). Negative values indicate predicted affinity improvement (more stabilizing). Because relative ranking is scale-invariant, Boundry performs zero post-hoc rescaling in code; as an empirical rule of thumb when comparing magnitudes against experimental `kcal/mol` on antibody-antigen benchmarks, `1 REU ~ 0.43 kcal/mol` (i.e., multiply REU by `~0.43` for rough `kcal/mol` scale).
- **Fast CPU preflight (`--check`)**: Validates structures or manifests, runtime mode or protocol preset, OpenMM dependency requirements, partner chains, mutation syntax, wild-type residue identity, and interface chain-break rules; counts unique `8.0 A` heavy-atom neighborhood shells; and recommends VRAM-bounded `PoseStack` batch sizes without invoking `tmol` scoring kernels.
- **Unified batch and multi-complex scoring (`boundry score`)**: Auto-detects whether `INPUT` is a single PDB/mmCIF structure (explicit `--mutations` or single-complex `--scan`) or a multi-complex manifest (`.json`, `.jsonl`, `.ndjson`, `.csv`, `.tsv`, `.parquet`, or content-sniffed extensionless file) supporting stateless complex-level sharding (`--shard-index`/`--num-shards`), footer-validated atomic resume, and `.json`/`.csv`/`.parquet` outputs.
- **Iterative beam-search affinity optimization (`boundry optimize`, `optimize_interface`)**: Multi-round paratope affinity maturation with 19x shell-amortized single-site saturation and two-stage top-K combinatorial epistasis scanning, pluggable external `ProposalGenerator` hooks, emergent sequence-liability (`N-X-[S/T]`, unpaired Cys, optional helical Pro) and monomer stability (`--max-stability-ddg`) guardrails, cross-beam sequence deduplication, optional Round-0 WT re-anchoring, and lossless insertion-code-preserving lead PDB/mmCIF materialization (auto-selecting `.cif` for multi-character chain IDs or `>3`-char residue names).
- **Stateless sharded benchmarking (`boundry benchmark`)**: Supports SKEMPI v2 / AB-Bind / ZEMu staging (`fetch-data`), deterministic complex-sharded evaluation with atomic checkpoints (`run`), and stratified raw `beta2016` leaderboards with per-split Pareto frontier summaries (`summarize`).

## Commands & Manual Topics

Top-level CLI commands: `boundry manual`, `boundry doctor`, `boundry score`, `boundry optimize`, and `boundry benchmark`.

Run `boundry manual <topic>` for focused reference pages:

- `overview` (default): Architecture, runtime modes, REU units, policies, and exit codes.
- `cli`: Exact command syntax, mutation grammar, and flags.
- `protocols`: Runtime modes, Phase-1 ensemble protocols (A/B/C/D), presets, restraints, and `EnsembleCache`.
- `workflows`: Single-structure & manifest scoring (`score`), beam-search optimization (`optimize` + `ProposalGenerator`), and Arrow/Parquet dataset generation.
- `benchmarks`: SKEMPI v2 / AB-Bind / ZEMu staging, stateless sharding, and leaderboards.
- `schemas`: JSON, CSV, and Parquet/Arrow output schemas and structured error payloads.

## Stream Hygiene & Exit Codes

- `stdout` receives only the requested payload (plain Markdown for `manual`, strict JSON for `--json`, or clean summary text).
- Warnings and structured errors are written exclusively to `stderr`.
- Exit codes:
  - `0`: Success.
  - `2`: CLI usage error or unknown manual topic.
  - `3`: Input validation or benchmark data error (`ValidationError`, `ResidueNotFoundError`, `WildTypeMismatchError`, `InterfaceHetatmError`, `InterfaceChainBreakError`, `BENCHMARK_DATA_MISSING`).
  - `4`: Runtime or compute device error (`RuntimeEnvironmentError`, missing `tmol`, missing `openmm`/`pdbfixer` for `--mode accurate` or OpenMM protocols, or unavailable CUDA device).
