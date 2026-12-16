# Boundry Workflows (Modes 1, 2, and 3)

Boundry provides three complementary, scheduler-agnostic workflows built on the same Phase-1 conformational ensemble generators, 8.0 A heavy-atom shell amortization, and Phase-2 `tmol` `beta2016` scoring engine.

## Mode 1: Batch Mutation Scoring (`boundry score` / `score_mutations`)

Mode 1 scores an explicit list or file of single-site or multi-site `MutationSet`s on one antibody-antigen complex:

- Runs fast CPU preflight validation via `--check` (`check_mutations`) before committing GPU time.
- Generates or loads the complex's Phase-1 wild-type `PoseStack` ensemble once (optionally cached atomically under `--cache-dir` via `EnsembleCache`).
- Partitions variants by their canonical `8.0 A` heavy-atom neighborhood shell (`group_mutations_by_shell`), executing the WT Phase-2 branch once per unique shell (a 19x WT compute reduction across full single-site saturation scans).
- Returns `DdGResult` records containing `ddg_raw` (interface binding ddG), `ddg_gam` (optional calibrated GAM prediction), `ddg_stability_raw` (unbound monomer stability delta), ensemble uncertainty (`ddg_std`, `ddg_sem`, `ddg_median`), and per-term `beta2016` decompositions (`fa_ljatr`, `fa_ljrep`, `fa_lk`, `fa_elec`, `lk_ball`, `hbond`, `dunbrack_rot`, etc.).

```bash
boundry score complex.pdb --paratope H,L --antigen A --mutations H:Y100AW,H:Y100AF \
  --protocol C-pre --num-frames 10 --cache-dir ./cache --gam auto --json
```

## Mode 2: Iterative Beam-Search Affinity Optimization (`boundry optimize` / `optimize_interface`)

Mode 2 runs multi-round affinity maturation over an antibody-antigen complex with cumulative Round-0 WT tracking, sequence-liability filtering, fold-stability guarding, and lossless lead PDB materialization.

### Round Execution & Two-Stage Epistasis

1. **Designable position selection**: Pass explicit residue IDs via `--positions` (e.g., `H:100A,H:101`) or omit `--positions` to auto-select canonical polymer paratope residues within `--design-radius` (default `6.0 A`) of `--antigen`, automatically excluding disulfide-bonded cysteines, covalently conjugated blocks, and (unless `--allow-interface-breaks` is passed) residues within `8.0 A` of a polymer chain break.
2. **Proposal step**:
   - **Standalone Mode 2**: When `--mutations-per-round 1`, enumerates all allowed single-site non-WT mutations per active lead (sharing the lead's Phase-1 ensemble and 19x WT shell amortization). When `--mutations-per-round >= 2`, runs a two-stage round on the SAME Phase-1 WT `PoseStack`: Stage (i) scores all single-site mutations and retains the top `--top-k-singles` (default `15`) stability-passing singles (seeding distinct positions first); Stage (ii) generates and scores position-disjoint `2..m`-tuples (capped by `OptimizeConfig.max_combinations_per_lead`, default `256`) to capture epistasis directly.
   - **External proposers (`ProposalGenerator`)**: In Python, pass any object implementing `ProposalGenerator` to `optimize_interface(..., proposal_generator=...)` to plug in custom heuristics, language models, or RL/BayesOpt sequence generators without bundling neural models inside `boundry`.
3. **Liability & fold-stability guardrails**:
   - **Sequence liabilities (`LiabilityFilterConfig`)**: Rejects emergent liabilities while preserving untouched pre-existing framework motifs:
     - `--exclude-unpaired-cys/--allow-unpaired-cys` (default: exclude): blocks newly introduced cysteines.
     - `--exclude-n-glycan-motif/--allow-n-glycan-motif` (default: exclude): blocks newly created contiguous `N-X-[S/T]` (`X != P`) sequons within unbroken polymer segments (catching both single-site unlocks like `N-P-S -> N-A-S` and multi-site epistatic sequon creation without falsely spanning chain breaks or flagging germline framework sequons).
     - `--exclude-pro-in-helix/--allow-pro-in-helix` (default: allow): optionally blocks proline substitutions at alpha-helical backbone residues (`-100 <= phi <= -30`, `-70 <= psi <= -10` deg).
   - **Stability guard (`--max-stability-ddg`, default `2.5` REU)**: Filters out candidates with `ddg_stability_raw > max_stability_ddg` so optimization cannot trade monomer unfolding or internal CDR clashes for artificial inter-chain `fa_ljatr` gain.
4. **Ranking, deduplication, regression guard, and re-anchoring**:
   - Ranks passing candidates across all active beam leads by `ranking_score = cumulative_ddg + ucb_lambda * ddg_sem`, where `cumulative_ddg = parent.cumulative_ddg + incremental_objective` uses `ddg_gam` when a GAM model is active and falls back automatically to `ddg_raw` (with a single `WARNING` routed strictly to `stderr` under `--gam auto`).
   - Composes cumulative mutations against Round-0 WT (handling multi-round same-site re-mutation and Round-0 WT reversion) and deduplicates convergent beam lineages by canonical cumulative mutation set so all `--beam-width` slots remain distinct sequences.
   - Under `--require-improvement` (default), requires `incremental_objective + ucb_lambda * ddg_sem < -improvement_margin` and halts early (`halted_early: true`, `halt_reason: "no_improving_candidates"`) if no candidate improves.
   - Pass `--reanchor-every N` to score winning cumulative `MutationSet`s directly against Round-0's WT ensemble every `N` rounds and populate `BeamLead.reanchored_ddg`.
5. **Lossless lead PDB materialization & lineage artifacts**:
   - During scanning, only scalar `DdGResult` records are retained in memory; PDBs are materialized only for the top `--beam-width` round winners via `--lead-materialization parent_backbone_relax` (default, avoiding multi-round coordinate drift) or `medoid_frame` (SE(3)-invariant C-alpha distance-matrix medoid frame).
   - Lead PDB export preserves exact PDB/Chothia/IMGT/Kabat residue numbering (insertion codes such as `H:100A`, `H:100a`, negative residue numbers) and `HetatmPolicy.PRESERVE` non-polymer blocks without sequential CIF renumbering.
   - When `--output-dir` is provided, Boundry atomically writes `<output-dir>/round_<r>/lead_<rank>.pdb`, `round_history.parquet`, `round_history.csv`, and `summary.json`. When `--output-dir` is omitted, intermediate multi-round PDBs live in an ephemeral temporary directory and returned mutated leads report `structure_path: null`.

### Mode 2 CLI & `ProposalGenerator` Python Examples

```bash
# Fast CPU preflight before launching GPU beam search
boundry optimize complex.pdb \
  --paratope H,L --antigen A \
  --positions H:100A,H:101,L:91 \
  --rounds 3 --beam-width 4 --mutations-per-round 2 \
  --protocol C-pre --num-frames 10 --cache-dir ./cache \
  --output-dir ./opt_run --gam auto --check --json

# Run optimization and inspect clean JSON output on stdout (warnings route to stderr)
boundry optimize complex.pdb \
  --paratope H,L --antigen A \
  --rounds 3 --beam-width 4 --mutations-per-round 2 \
  --max-stability-ddg 2.5 --ucb-lambda 0.5 --reanchor-every 2 \
  --protocol C-pre --num-frames 10 --cache-dir ./cache \
  --output-dir ./opt_run --gam auto --json
```

```python
from collections.abc import Sequence
import boundry
from boundry import BeamLead, ComplexSpec, MutationSet, OptimizeConfig, RoundHistory


class ExternalProposer:
    """Implements boundry.ProposalGenerator (external ML/heuristic hook)."""

    def propose(
        self,
        lead: BeamLead,
        round_history: RoundHistory,
    ) -> Sequence[MutationSet | str]:
        # Emit incremental mutations relative to lead's current sequence.
        return ["H:Y100AW", "H:Y100AF,L:S91D"]


spec = ComplexSpec(
    structure_path="complex.pdb",
    paratope_chains=("H", "L"),
    antigen_chains=("A",),
)
cfg = OptimizeConfig(
    rounds=2,
    beam_width=2,
    max_stability_ddg=2.5,
    protocol="C-pre",
    output_dir="./opt_run",
    gam="auto",
)
result = boundry.optimize_interface(spec, cfg, proposal_generator=ExternalProposer())
print(result.best_lead.lead_id, result.best_lead.cumulative_ddg)
```

## Mode 3: Streaming Parquet/Arrow Oracle Dataset Generator (`boundry oracle-dataset` / `run_oracle_shard`)

Mode 3 generates large, strongly typed Apache Arrow / Parquet datasets across multi-complex manifests for surrogate regression, preference/DPO ranking, or RL reward modeling.

### Manifest Formats (`.json`, `.jsonl`, `.csv`)

Each complex record requires four fields:

- `complex_id`: Unique non-empty identifier (used for deterministic sorting and `parts/part_<complex_id>.parquet` naming).
- `structure_path`: Absolute path or path relative to `--structures-dir` (or the manifest's parent directory if `--structures-dir` is omitted).
- `paratope_chains`: List of chain IDs (e.g., `["H", "L"]`) or delimited string (`"H,L"` in CSV).
- `antigen_chains`: List of chain IDs (e.g., `["A"]`) or delimited string (`"A"` in CSV).

Optional per-complex fields:

- `scan_policy`: `"paratope_saturation"` (default), `"interface_saturation"`, or `"explicit"`.
- `mutations`: Required when `scan_policy == "explicit"` (JSON list such as `["H:A3W", "H:A3W,H:D4A"]`, or semicolon-separated sets in CSV: `"H:A3W;H:A3W,H:D4A"`). Must be empty for saturation policies.
- `designable_positions`: Optional explicit residue list (e.g., `["H:100A", "H:101"]`) restricting saturation scans.
- `design_radius_angstrom`: Positive interface cutoff in Angstroms for saturation scans (default `6.0`).
- `crop_mode`: `"chains"` (default), `"none"`, or `"domains"`; optional `crop_radius_angstrom`.

JSON manifests may be either a top-level list of records or `{"complexes": [...]}`.

### Stateless Complex-Level Sharding, Resume, and Streaming Consolidation

- **Deterministic sharding**: Entries are sorted by `complex_id` and assigned to shard `i` via `idx % num_shards == shard_index`. External orchestrators or parallel workers run one process per GPU/shard with zero scheduler coupling.
- **Atomic per-complex checkpoints & footer resume**: Each completed complex writes `<output-dir>/parts/part_<complex_id>.parquet` atomically (`mkstemp` + `fsync` + `os.replace`) with embedded Arrow schema metadata (`boundry_oracle_schema_version`, `complex_id`, `protocol_id`, `num_frames`, `gam_sha256`, `expected_mutations_sha256`). Leftover dotfiles/`.tmp` files are ignored. Under `--resume` (default), matching part files are skipped via footer-only metadata inspection; incompatible `protocol_id`, `num_frames`, or `gam_sha256` values in existing part files fail fast with exit `3` (`ValidationError`) so mismatched oracle labels are never mixed.
- **Constant-memory consolidation**: Completed part files in the shard are streamed row-group-by-row-group through a `pyarrow.parquet.ParquetWriter` into `<output-dir>/shard_<shard_index>_of_<num_shards>.parquet` in `O(1 complex)` RAM, alongside `<output-dir>/shard_<shard_index>_summary.json`.
- **Error isolation**: Under `--on-complex-error record` (default), per-complex data/validation failures are logged as JSONL to `<output-dir>/errors_shard_<shard_index>.jsonl` while healthy complexes finish; pass `--on-complex-error raise` to abort immediately.
- **Liability defaults**: Unlike `boundry optimize`, `boundry oracle-dataset` leaves liability filters disabled by default (`--allow-unpaired-cys`, `--allow-n-glycan-motif`, `--allow-pro-in-helix`, matching `OracleConfig.liability_filter=None`) so saturation datasets capture unbiased mutational landscapes unless filtering is explicitly enabled.

### Canonical Mode 3 Arrow / Parquet Schema (`build_oracle_arrow_schema` / `ORACLE_COLUMN_NAMES`)

| Column | Arrow Type | Nullable | Description |
| --- | --- | --- | --- |
| `complex_id` | `string` | No | Unique complex identifier from manifest. |
| `structure_path` | `string` | No | Resolved structure path scored for this complex. |
| `paratope_chains` | `list<string>` | No | Paratope chain IDs. |
| `antigen_chains` | `list<string>` | No | Antigen chain IDs. |
| `protocol_id` | `string` | No | Canonical Phase-1 protocol identifier (e.g., `C-pre`, `single_frame`). |
| `num_frames` | `int32` | No | Number of Phase-1 ensemble frames scored. |
| `mutations` | `string` | No | Canonical comma-separated mutation string (e.g., `H:3:ALA->TRP`). |
| `mutation_list` | `list<string>` | No | List of individual canonical substitution strings. |
| `num_mutations` | `int32` | No | Number of simultaneous substitutions in the `MutationSet`. |
| `ddg_raw` | `float64` | No | Ensemble-mean raw `beta2016` interface binding ddG (REU). |
| `ddg_gam` | `float64` | Yes | Calibrated GAM ddG prediction, or `null` when unavailable/disabled. |
| `ddg_stability_raw` | `float64` | No | Ensemble-mean unbound monomer stability delta (REU). |
| `ddg_std` | `float64` | No | Standard deviation of per-frame interface ddG across frames. |
| `ddg_sem` | `float64` | No | Standard error of the mean interface ddG across frames. |
| `ddg_median` | `float64` | No | Median per-frame interface ddG across frames. |
| `per_term_interface_deltas` | `map<string, float64>` | No | Mean `beta2016` inter-partner term deltas (`fa_ljatr`, `fa_ljrep`, `fa_lk`, `fa_elec`, `lk_ball`, `hbond`, etc.). |
| `per_term_stability_deltas` | `map<string, float64>` | No | Mean `beta2016` unbound monomer term deltas (`fa_ljatr`, `fa_ljrep`, `dunbrack_rot`, `cart_lengths`, etc.). |

### Mode 3 CLI & Python Examples

```bash
# Fast CPU shard preflight
boundry oracle-dataset manifest.json \
  --output-dir ./oracle_out \
  --structures-dir ./pdbs \
  --protocol C-pre --num-frames 10 \
  --shard-index 0 --num-shards 4 \
  --gam auto --check --json

# Run disjoint shards independently (scheduler-agnostic)
for shard in 0 1 2 3; do
  boundry oracle-dataset manifest.json \
    --output-dir ./oracle_out \
    --structures-dir ./pdbs \
    --protocol C-pre --num-frames 10 \
    --cache-dir ./ensemble_cache \
    --shard-index "$shard" --num-shards 4 \
    --gam auto --json
done
```

```python
import pyarrow.parquet as pq
import boundry

cfg = boundry.OracleConfig(
    manifest_path="manifest.json",
    output_dir="./oracle_out",
    protocol="C-pre",
    shard_index=0,
    num_shards=1,
    gam="none",
)
summary = boundry.run_oracle_shard(cfg)
table = pq.read_table(summary.shard_parquet_path)
print(table.num_rows, boundry.ORACLE_COLUMN_NAMES)
```
