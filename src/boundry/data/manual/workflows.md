# Boundry Workflows

Boundry supports three complementary, scheduler-agnostic workflows built on the same empirically calibrated runtime modes (`fast`, `default`, `accurate`), `8.0 A` heavy-atom shell amortization, and Phase-2 `tmol` `beta2016` REU scoring engine.

## 1. Single-Structure Batch Scoring & Saturation Scanning (`boundry score` / `score_mutations`)

Passing a PDB or mmCIF structure to `boundry score` evaluates explicit single- or multi-site `MutationSet`s (`--mutations`) or full paratope/interface single-site saturation scans (`--scan`):

- Runs fast CPU preflight validation via `--check` (`check_mutations`) before committing GPU time, including pure-Python OpenMM GLYCAM/ion validation under `--hetatm-policy preserve_glycans` or `preserve` when `--mode accurate` or OpenMM MD is selected. For giant multi-domain or viral homotrimer antigens (`>1,000` residues), pass `--crop-radius 25.0` (implies `--crop-mode domains`) to trim distant ectodomains while preserving intact epitope segments, atomically rescuing touched covalent glycan trees, and adding cut-flank MD restraints.
- Use `--hetatm-policy preserve_glycans` on raw unstripped RCSB structures to retain intact separate-chain covalent `N`-/`O`-glycans and free reducing `GLYCAM_06j-1` sugars across all modes (`fast`, `default`, `accurate`) while automatically stripping crystallization buffers, metal salts, cofactors, and severed glycan stubs. Under `--hetatm-policy preserve`, monatomic structural ions and `GLYCAM_06j-1` sugars run across all modes (`fast`, `default`, `accurate`) and arbitrary organic small-molecule ligands run in pure-`tmol` modes (`fast`, `default`).
- Generates or loads the complex's Phase-1 wild-type `PoseStack` ensemble(s) once per complex (cached atomically under `--cache-dir` via `EnsembleCache`).
- Partitions variants by their canonical `8.0 A` heavy-atom neighborhood shell (`group_mutations_by_shell`, expanding atomically over covalent `glycosidic` trees), executing the WT Phase-2 branch once per unique shell (a 19x WT compute reduction across full single-site saturation scans).
- Returns `DdGResult` records in raw `tmol` `beta2016` REU containing `ddg_raw` (interface binding ddG), `ddg_stability_raw` (unbound monomer stability delta), ensemble uncertainty (`ddg_std`, `ddg_sem`, `ddg_median`), and per-term `beta2016` decompositions (`fa_ljatr`, `fa_ljrep`, `fa_lk`, `fa_elec`, `lk_ball`, `hbond`, `dunbrack_rot`, etc.).
- Writes atomic `.json`, `.csv`, or canonical 16-column `.parquet` outputs when `--output` is supplied.

```bash
boundry score complex.pdb --paratope H,L --antigen A --mutations H:Y100AW,H:Y100AF \
  --mode default --cache-dir ./cache --output results.parquet --json

boundry score complex.pdb --paratope H,L --antigen A --scan paratope_saturation \
  --mode fast --cache-dir ./cache --output scan.parquet --json

# Preserve separate-chain covalent N-/O-glycans and structural metal ions across all modes
boundry score glycosylated.cif --paratope H,L --antigen A --hetatm-policy preserve \
  --mutations H:G112W --mode accurate --cache-dir ./cache --json
```

## 2. Iterative Beam-Search Affinity Optimization (`boundry optimize` / `optimize_interface`)

`boundry optimize` runs multi-round affinity maturation over an antibody-antigen complex with cumulative Round-0 WT tracking, sequence-liability filtering, fold-stability guarding, optional Round-0 domain cropping (`--crop-radius 25.0` for `>1,000`-residue antigens), and lossless lead PDB materialization.

### Round Execution & Two-Stage Epistasis

1. **Designable position selection**: Pass explicit residue IDs via `--positions` (e.g., `H:100A,H:101`) or omit `--positions` to auto-select canonical polymer paratope residues within `--design-radius` (default `6.0 A`) of `--antigen` (including preserved epitope glycans and ions), automatically excluding non-polymer blocks, disulfide-bonded cysteines, covalently glycosylated `ASN`/`SER`/`THR` anchor residues, and (unless `--allow-interface-breaks` is passed) residues within `8.0 A` of a polymer chain break. Polymer residues contacting preserved glycans or non-bonded structural metal ions remain freely designable.
2. **Proposal step**:
   - **Standalone beam search**: When `--mutations-per-round 1`, enumerates all allowed single-site non-WT mutations per active lead (sharing the lead's Phase-1 ensemble(s) and 19x WT shell amortization). When `--mutations-per-round >= 2`, runs a two-stage round on the SAME Phase-1 WT ensemble(s): Stage (i) scores all single-site mutations and retains the top `--top-k-singles` (default `15`) stability-passing singles (seeding distinct positions first); Stage (ii) generates and scores position-disjoint `2..m`-tuples (capped by `OptimizeConfig.max_combinations_per_lead`, default `256`) to capture epistasis directly.
   - **External proposers (`ProposalGenerator`)**: In Python, pass any object implementing `ProposalGenerator` to `optimize_interface(..., proposal_generator=...)` to plug in custom heuristics, language models, or RL/BayesOpt sequence generators without bundling neural models inside `boundry`.
3. **Liability & fold-stability guardrails**:
   - **Sequence liabilities (`LiabilityFilterConfig`)**: Rejects emergent liabilities while preserving untouched pre-existing framework motifs:
     - `--exclude-unpaired-cys/--allow-unpaired-cys` (default: exclude): blocks newly introduced cysteines.
     - `--exclude-n-glycan-motif/--allow-n-glycan-motif` (default: exclude): blocks newly created contiguous `N-X-[S/T]` (`X != P`) sequons within unbroken polymer segments (catching both single-site unlocks like `N-P-S -> N-A-S` and multi-site epistatic sequon creation without falsely spanning chain breaks or flagging germline framework sequons).
     - `--exclude-pro-in-helix/--allow-pro-in-helix` (default: allow): optionally blocks proline substitutions at alpha-helical backbone residues (`-100 <= phi <= -30`, `-70 <= psi <= -10` deg).
   - **Stability guard (`--max-stability-ddg`, default `2.5` REU)**: Filters out candidates with `ddg_stability_raw > max_stability_ddg` so optimization cannot trade monomer unfolding or internal CDR clashes for artificial inter-chain `fa_ljatr` gain.
4. **Ranking, deduplication, regression guard, and re-anchoring**:
   - Ranks passing candidates across all active beam leads in raw `tmol` `beta2016` REU (`scoring_metric == "ddg_raw"`) using `ranking_score = cumulative_ddg + ucb_lambda * ddg_sem`, where `cumulative_ddg = parent.cumulative_ddg + ddg_raw`. Under `--mode accurate` with two-stage funneling enabled, Stage-2 promoted finalists rank ahead of unpromoted Stage-1 candidates while preserving unshifted physical REU values.
   - Composes cumulative mutations against Round-0 WT (handling multi-round same-site re-mutation and Round-0 WT reversion) and deduplicates convergent beam lineages by canonical cumulative mutation set so all `--beam-width` slots remain distinct sequences.
   - Under `--require-improvement` (default), requires `ddg_raw + ucb_lambda * ddg_sem < -improvement_margin` and halts early (`halted_early: true`, `halt_reason: "no_improving_candidates"`) if no candidate improves.
   - Pass `--reanchor-every N` to score winning cumulative `MutationSet`s directly against Round-0's WT ensemble(s) every `N` rounds and populate `BeamLead.reanchored_ddg`.
5. **Lossless lead PDB/mmCIF materialization & lineage artifacts**:
   - During scanning, only scalar `DdGResult` records are retained in memory; lead structures are materialized only for the top `--beam-width` round winners via `--lead-materialization parent_backbone_relax` (default, avoiding multi-round coordinate drift) or `medoid_frame` (SE(3)-invariant C-alpha distance-matrix medoid frame across the lead's ensemble).
   - Lead export preserves exact PDB/Chothia/IMGT/Kabat residue numbering (insertion codes such as `H:100A`, `H:100a`, negative residue numbers) and `HetatmPolicy.PRESERVE` non-polymer blocks (with original CCD names) without sequential CIF renumbering.
   - When `--output-dir` is provided, Boundry atomically writes `<output-dir>/round_<r>/lead_<rank>.pdb` (or automatically `lead_<rank>.cif` when any preserved chain ID has length `> 1` or any residue name has length `> 3`), `round_history.parquet`, `round_history.csv`, and `summary.json`. When `--output-dir` is omitted, intermediate multi-round structures live in an ephemeral temporary directory and returned mutated leads report `structure_path: null`.

### Beam-Search CLI & `ProposalGenerator` Python Examples

```bash
# Fast CPU preflight before launching GPU beam search
boundry optimize complex.pdb \
  --paratope H,L --antigen A \
  --positions H:100A,H:101,L:91 \
  --rounds 3 --beam-width 4 --mutations-per-round 2 \
  --mode default --cache-dir ./cache \
  --output-dir ./opt_run --check --json

# Run optimization and inspect clean JSON output on stdout (warnings route to stderr)
boundry optimize complex.pdb \
  --paratope H,L --antigen A \
  --rounds 3 --beam-width 4 --mutations-per-round 2 \
  --max-stability-ddg 2.5 --ucb-lambda 0.5 --reanchor-every 2 \
  --mode accurate --cache-dir ./cache \
  --output-dir ./opt_run --json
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
    mode="default",
    output_dir="./opt_run",
)
result = boundry.optimize_interface(spec, cfg, proposal_generator=ExternalProposer())
print(result.best_lead.lead_id, result.best_lead.cumulative_ddg)
```

## 3. Multi-Complex Manifest & Streaming Parquet/Arrow Scoring (`boundry score <manifest>` / `run_oracle_shard`)

Passing a multi-complex manifest file to `boundry score` generates strongly typed Apache Arrow / Parquet datasets (or single-file `.parquet`/`.csv`/`.json` tables when `--num-shards 1`) across many antibody-antigen complexes for surrogate regression, preference/DPO ranking, or RL reward modeling.

### Manifest Formats (`.json`, `.jsonl`, `.ndjson`, `.csv`, `.tsv`, `.parquet`, `.pq`)

Boundry auto-detects manifest files via `detect_score_input_kind` (matching file extension and content magic/headers, including extensionless files). Each complex record requires four fields:

- `complex_id`: Unique non-empty identifier (used for deterministic sorting and `parts/part_<complex_id>.parquet` naming).
- `structure_path`: Absolute path or path relative to `--structures-dir` (or the manifest's parent directory if `--structures-dir` is omitted).
- `paratope_chains`: List of chain IDs (e.g., `["H", "L"]`) or delimited string (`"H,L"` in CSV/TSV).
- `antigen_chains`: List of chain IDs (e.g., `["A"]`) or delimited string (`"A"` in CSV/TSV).

Optional per-complex fields:

- `scan_policy`: `"paratope_saturation"` (default), `"interface_saturation"`, or `"explicit"`.
- `mutations`: Required when `scan_policy == "explicit"` (list such as `["H:A3W", "H:A3W,H:D4A"]`, or semicolon-separated sets in CSV/TSV: `"H:A3W;H:A3W,H:D4A"`). Must be empty for saturation policies.
- `designable_positions`: Optional explicit residue list (e.g., `["H:100A", "H:101"]`) restricting saturation scans.
- `design_radius_angstrom`: Positive interface cutoff in Angstroms for saturation scans (default `6.0`).
- `crop_mode`: `"chains"` (default), `"none"`, or `"domains"`; optional `crop_radius_angstrom`.

JSON manifests may be either a top-level list of records or `{"complexes": [...]}`.

### Stateless Complex-Level Sharding, Resume, and Streaming Consolidation

- **Deterministic sharding**: Entries are sorted by `complex_id` and assigned to shard `i` via `idx % num_shards == shard_index`. External orchestrators or parallel workers run one process per GPU/shard with zero scheduler coupling.
- **Atomic per-complex checkpoints & footer resume**: When `--output` is a directory, each completed complex writes `<output>/parts/part_<complex_id>.parquet` atomically (`mkstemp` + `fsync` + `os.replace`) with embedded Arrow schema metadata (`boundry_oracle_schema_version: "2.0"`, `complex_id`, `protocol_id`, `num_frames`, `expected_mutations_sha256`). Leftover dotfiles/`.tmp` files are ignored. Under `--resume` (default), matching part files are skipped via footer-only metadata inspection; incompatible `protocol_id` or `num_frames` values in existing part files fail fast with exit `3` (`ValidationError`) so mismatched labels are never mixed.
- **Constant-memory consolidation**: Completed part files in the shard are streamed row-group-by-row-group through a `pyarrow.parquet.ParquetWriter` into `<output>/shard_<shard_index>_of_<num_shards>.parquet` in `O(1 complex)` RAM, alongside `<output>/shard_<shard_index>_summary.json`.
- **Single-file convenience mode**: When `--num-shards 1` and `--output` ends in `.parquet`, `.pq`, `.csv`, or `.json`, Boundry runs in a temporary staging directory beside `--output` and atomically publishes that single consolidated file.
- **Error isolation**: Under `--on-complex-error record` (default), per-complex data/validation failures are logged as JSONL to `<output>/errors_shard_<shard_index>.jsonl` while healthy complexes finish; pass `--on-complex-error raise` to abort immediately.
- **Liability defaults**: Unlike `boundry optimize`, `boundry score` leaves liability filters disabled by default (`--allow-unpaired-cys`, `--allow-n-glycan-motif`, `--allow-pro-in-helix`, matching `OracleConfig.liability_filter=None`) so saturation datasets capture unbiased mutational landscapes unless filtering is explicitly enabled.

### Canonical Arrow / Parquet Schema (`build_oracle_arrow_schema` / `ORACLE_COLUMN_NAMES`)

| Column | Arrow Type | Nullable | Description |
| --- | --- | --- | --- |
| `complex_id` | `string` | No | Unique complex identifier from manifest (or input stem for single-structure Parquet). |
| `structure_path` | `string` | No | Resolved structure path scored for this complex. |
| `paratope_chains` | `list<string>` | No | Paratope chain IDs. |
| `antigen_chains` | `list<string>` | No | Antigen chain IDs. |
| `protocol_id` | `string` | No | Canonical runtime mode or protocol identifier (e.g., `fast`, `default`, `accurate`, `C-pre`). |
| `num_frames` | `int32` | No | Exact number of ensemble frames scored for this row (`10` Stage-1 unpromoted vs `45` Stage-2 promoted under `accurate`). |
| `mutations` | `string` | No | Canonical comma-separated mutation string (e.g., `H:3:ALA->TRP`). |
| `mutation_list` | `list<string>` | No | List of individual canonical substitution strings. |
| `num_mutations` | `int32` | No | Number of simultaneous substitutions in the `MutationSet`. |
| `ddg_raw` | `float64` | No | Ensemble-mean raw `beta2016` interface binding ddG (REU). |
| `ddg_stability_raw` | `float64` | No | Ensemble-mean unbound monomer stability delta (REU). |
| `ddg_std` | `float64` | No | Standard deviation of per-frame interface ddG across frames. |
| `ddg_sem` | `float64` | No | Standard error of the mean interface ddG across frames. |
| `ddg_median` | `float64` | No | Median per-frame interface ddG across frames. |
| `per_term_interface_deltas` | `map<string, float64>` | No | Mean `beta2016` inter-partner term deltas (`fa_ljatr`, `fa_ljrep`, `fa_lk`, `fa_elec`, `lk_ball`, `hbond`, etc.). |
| `per_term_stability_deltas` | `map<string, float64>` | No | Mean `beta2016` unbound monomer term deltas (`fa_ljatr`, `fa_ljrep`, `dunbrack_rot`, `cart_lengths`, etc.). |

### Multi-Complex CLI & Python Examples

```bash
# Fast CPU shard preflight
boundry score manifest.json \
  --output ./oracle_out \
  --structures-dir ./pdbs \
  --mode fast \
  --shard-index 0 --num-shards 4 \
  --check --json

# Run disjoint shards independently (scheduler-agnostic)
for shard in 0 1 2 3; do
  boundry score manifest.json \
    --output ./oracle_out \
    --structures-dir ./pdbs \
    --mode fast \
    --cache-dir ./ensemble_cache \
    --shard-index "$shard" --num-shards 4 \
    --json
done
```

```python
import pyarrow.parquet as pq
import boundry

cfg = boundry.OracleConfig(
    manifest_path="manifest.json",
    output_dir="./oracle_out",
    mode="fast",
    shard_index=0,
    num_shards=1,
)
summary = boundry.run_oracle_shard(cfg)
table = pq.read_table(summary.shard_parquet_path)
print(table.num_rows, boundry.ORACLE_COLUMN_NAMES)
```
