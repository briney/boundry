# Boundry M4 (Iterative Affinity Optimization & Streaming Oracle Workflows) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `boundry`'s Mode 2 multi-round beam-search affinity optimizer (`boundry.optimize_interface` / `boundry optimize` with `ProposalGenerator` hook, antibody sequence liability & fold-stability guardrails, and lossless insertion-code-preserving lead PDB materialization), Mode 3 high-throughput streaming Parquet/Arrow oracle dataset generator (`boundry.workflows.oracle` / `boundry oracle-dataset`), and packaged `boundry manual workflows` documentation.

**Architecture:** Mode 2 separates chemical-block-aware antibody design utilities (`src/boundry/workflows/design.py`: 6.0 Å paratope/interface designable selector, full-chain emergent `N-X-[S/T]` / unpaired-Cys / helical-Pro liability filtering, and `NumberingMap`-preserving 1-pose relaxed mutant PDB export) from the multi-round beam-search engine (`src/boundry/workflows/optimize.py`: `ProposalGenerator` protocol, 19× shell-amortized single-site saturation & two-stage top-$K$ combinatorial epistasis scanning, `max_stability_ddg` guarding, cross-beam cumulative sequence deduplication, optional Round-0 WT re-anchoring, and atomic Parquet/CSV/JSON lineage logging). Mode 3 (`src/boundry/workflows/oracle.py`) drives stateless complex-sharded (`--shard-index` / `--num-shards`) multi-complex scoring from JSON/JSONL/CSV manifests with atomic per-complex Parquet checkpointing and $O(\text{1 complex})$ streaming `pyarrow.parquet.ParquetWriter` consolidation.

**Tech Stack:** Python >= 3.12, PyTorch >= 2.11, `tmol` (`beta2016` / `PoseStack`), `openmm >= 8.1` + `pdbfixer` (optional `[md]` extra), `biotite >= 1.0`, `numpy >= 2.0`, `pyarrow >= 15.0` (Apache-2.0, already installed in `.venv` via `tmol` and declared explicitly in `pyproject.toml`), `typer >= 0.12`, `pytest >= 8.0`.

**Spec:** `docs/technical-design.md` (§5.1–§5.6, §6.1, §6.3, §6.4, §8) and `docs/vision.md` (§4, §5)

---

## Global Constraints

- Python `>= 3.12`, PyTorch `>= 2.11`, strictly permissive dependencies only (MIT / BSD-3-Clause / Apache-2.0 / LGPL); keep `openmm` and `pdbfixer` strictly optional (`[md]` extra), lazy-imported only in `src/boundry/ensembles/openmm_md.py`.
- Zero bundled neural sequence generators and zero scheduler-specific code or hand-written `#SBATCH` templates anywhere in `boundry`; external proposers plug in via `ProposalGenerator`, and multi-GPU Mode 3 runs shard externally via `--shard-index` / `--num-shards`.
- Lossless antibody numbering & chemical-block generality: Chothia/IMGT/Kabat insertion codes (`H:100A`, `H:100a`, negative `resseq`), chain IDs, and `HetatmPolicy.PRESERVE` non-polymer blocks must survive Round $r \to r+1$ lead PDB materialization without sequential CIF renumbering (`tmol.atom_array_from_pose_stack` MUST NOT be called directly for PDB export because its `_renumbered_for_cif` strips insertion codes).
- Strict 8.0 Å neighborhood isolation, once-per-lead Phase-1 WT ensemble amortization, and 19× per-position WT Phase-2 shell sharing preserved across Mode 2 saturation/epistasis scans and Mode 3 oracle runs.
- Bounded memory during scanning: Mode 2 and Mode 3 retain only scalar/per-term `DdGResult` records during candidate evaluation (never holding $M \times N$ mutant full-atom structures in RAM), materializing PDBs only for the top-$B$ round winners in Mode 2 and streaming Parquet row groups per complex in Mode 3.
- Strict `stdout`/`stderr` separation and semantic exit codes (`0` success, `2` CLI usage, `3` validation/data error, `4` runtime/device error): missing GAM artifact warnings route at most once per run strictly to `stderr` while Mode 2 automatically falls back from `ddg_gam` to `ddg_raw`.
- Never stage, commit, modify, or delete untracked `AGENTS.md` or `CLAUDE.md`.

## Review Focus

1. **Insertion-code stripping during Round $r \to r+1$ lead PDB materialization:** `tmol.atom_array_from_pose_stack` calls `_renumbered_for_cif`, dropping antibody insertion codes (`H:100A`, `H:100a`, negative `resseq`) and breaking Round 2 residue lookups; `materialize_lead_pdb` must reconstruct the Biotite `AtomArray` directly from the 1-pose `PoseStack`'s non-virtual block atoms mapped through `prepared.numbering_map.to_residue_id(b)` so `prepare_complex` on the written PDB recovers identical `(chain, resseq, icode)` and updated mutant `block_types` (pinned in Task 1).
2. **Pre-existing framework `N-X-S/T` sequons vs. emergent epistatic `N-X-S/T` sequons and chain breaks:** Rejecting any chain containing an untouched germline `N-X-S/T` sequon would block 100% of CDR mutations on that chain, whereas single-site window checks miss two-site epistatic sequon creation (`i -> ASN` + `i+2 -> SER/THR`, or `i+1: PRO -> ALA` unlocking `N-P-S -> N-A-S`) or falsely span across `chain_break_after_indices`; `check_sequence_liabilities` must reject *only newly created* contiguous `N-X-[S/T]` (`X != P`) sequons within unbroken polymer segments (pinned in Task 1).
3. **Convergent duplicate beam lineages & multi-round same-site re-mutation / Round-0 WT reversion:** In Round 2+, Lead A (`H:A3Y`) + `L:S9D` and Lead B (`L:S9D`) + `H:A3Y` yield the identical sequence, and re-mutating `H:3` (`H:Y3W` or reverting `H:Y3A` back to Round-0 WT) changes its cumulative `MutationSet` relative to Round-0 WT; `optimize_interface` must compose cumulative mutations against Round-0 WT (dropping sites reverted to Round-0 WT) and deduplicate candidates across the beam by canonical cumulative sequence key so all $B$ beam slots stay distinct (pinned in Task 2).
4. **Leftover `.tmp` / mismatched Parquet part checkpoints & multi-complex RAM growth in Mode 3:** Preempted cluster jobs leave partial `.tmp` files and users may rerun into an existing `--output-dir` with a different `--protocol` or `--num-frames`; `run_oracle_shard` must ignore `.tmp` files, validate embedded Arrow schema metadata (`complex_id`, `protocol_id`, `num_frames`, expected mutation keys) before skipping on `resume=True` (raising `ValidationError` on protocol/frame collision), and stream shard consolidation row-group-by-row-group via `ParquetWriter` in $O(\text{1 complex})$ memory (pinned in Task 3).
5. **Missing GAM warning or progress logs polluting `boundry optimize --json` / `boundry oracle-dataset --json` `stdout`:** Under `--gam auto` with no installed GAM artifact, `optimize` must rank seamlessly via `ddg_raw` and emit the single fallback warning exclusively to `stderr` so `stdout` stays valid parseable JSON (pinned in Task 4).

---

## File Structure Map

| File | Responsibility |
| :--- | :--- |
| `src/boundry/workflows/design.py` | 6.0 Å paratope/interface designable residue resolver (excluding disulfides, glycosidic sites, and unsafe chain-break neighbors), full-chain emergent `N-X-[S/T]` / unpaired-Cys / helical-Pro liability filter, SE(3)-invariant medoid frame selector, and lossless `NumberingMap`-preserving 1-pose mutant PDB materializer |
| `src/boundry/workflows/optimize.py`, `pyproject.toml` | Mode 2 multi-round beam-search affinity optimizer (`ProposalGenerator` protocol, 19× shell-amortized single-site saturation & two-stage top-$K$ combinatorial epistasis scanning, `max_stability_ddg` + UCB + regression guard, cross-beam cumulative sequence deduplication, optional Round-0 WT re-anchoring, atomic `round_history.parquet`/`round_history.csv`/`summary.json`, CPU preflight `check_optimize`); declare `pyarrow>=15.0` in `pyproject.toml` |
| `src/boundry/workflows/oracle.py` | Mode 3 high-throughput streaming Parquet/Arrow oracle dataset generator (`ORACLE_ARROW_SCHEMA`, JSON/JSONL/CSV manifest loader, `explicit`/`paratope_saturation`/`interface_saturation` scan policies, deterministic complex-level sharding, atomic per-complex Parquet checkpointing & validation, streaming `ParquetWriter` shard consolidation, `errors_shard_<i>.jsonl`, CPU preflight `check_oracle_shard`) |
| `src/boundry/cli.py`, `src/boundry/manual.py`, `src/boundry/__init__.py`, `src/boundry/data/manual/{workflows,overview,cli,schemas}.md` | Agent-first `boundry optimize` & `boundry oracle-dataset` CLI subcommands (`--check`, `--json`, strict `stdout`/`stderr` hygiene, exit codes `0`/`2`/`3`/`4`), `boundry manual workflows` topic + updated manual pages, top-level public re-exports |

---

### Task 1: Antibody Designable-Position Resolver, Sequence Liability Filter & Lossless Lead PDB Materializer

**Files:**
- Create: `src/boundry/workflows/design.py`
- Test: `tests/workflows/test_design.py`

**Interfaces:**
- Consumes: `PreparedComplex`, `_heavy_atom_mask`, `_min_pairwise_distance`, `_residue_spans`, `validate_mutation_set` (`boundry.core.prep`), `ResidueId`, `Mutation`, `MutationSet`, `AA_1TO3` (`boundry.core.types`), `ValidationError` (`boundry.core.errors`), `Phase2Config`, `_build_block_type_metadata`, `_build_packer_task_for_chunk`, `_coerce_device`, `_extract_ca_anchors`, `_map_pose_atoms_to_blocks`, `_minimize_pose_stack_restrained`, `_pack_poses_deterministically`, `_pose_ca_atom_indices`, `_score_function_for_pbt`, `build_pose_stack_from_prepared`, `settle_pose_stack`, `validate_phase2_mutation_targets` (`boundry.scoring.phase2`), `CaPairRestraints` (`boundry.scoring.restraints`), `resolve_shell` (`boundry.scoring.shell`)
- Produces:
  - `STANDARD_AMINO_ACIDS_3: tuple[str, ...]` (sorted 20 standard 3-letter amino-acid block names)
  - `LeadMaterializationMode = Literal["parent_backbone_relax", "medoid_frame"]`
  - `LiabilityFilterConfig(exclude_unpaired_cys: bool = True, exclude_n_glycan_motif: bool = True, exclude_pro_in_helix: bool = False)` (frozen dataclass with bool validation)
  - `parse_residue_id(spec: ResidueId | str) -> ResidueId` (parses `"<chain>:<resseq>[<icode>]"` preserving case-sensitive `icode` and negative `resseq`)
  - `normalize_allowed_amino_acids(amino_acids: Sequence[str]) -> tuple[str, ...]` (accepts 1-letter or 3-letter canonical AA tokens, deduplicates in deterministic sorted order)
  - `resolve_designable_positions(prepared: PreparedComplex, *, explicit_positions: Sequence[ResidueId | str] | None = None, partner: Literal["paratope", "interface"] = "paratope", design_radius_angstrom: float = 6.0, shell_radius_angstrom: float = 8.0, allow_interface_breaks: bool = False) -> tuple[ResidueId, ...]`
  - `detect_helical_block_indices(prepared: PreparedComplex) -> frozenset[int]`
  - `check_sequence_liabilities(prepared: PreparedComplex, mutation_set: MutationSet, config: LiabilityFilterConfig = ..., *, helical_blocks: frozenset[int] | None = None) -> tuple[str, ...]`
  - `enumerate_single_site_mutations(prepared: PreparedComplex, positions: Sequence[ResidueId], *, allowed_amino_acids: Sequence[str] = STANDARD_AMINO_ACIDS_3, liability_config: LiabilityFilterConfig | None = None) -> tuple[list[MutationSet], int]`
  - `select_medoid_frame_index(ensemble_pose_stack: Any, active_block_indices: frozenset[int]) -> int`
  - `pose_to_atom_array_preserving_numbering(pose_stack_1: Any, prepared: PreparedComplex) -> struc.AtomArray`
  - `materialize_lead_pdb(prepared: PreparedComplex, mutation_set: MutationSet | None, output_path: Path | str, *, mode: LeadMaterializationMode = "parent_backbone_relax", ensemble_pose_stack: Any = None, active_block_indices: frozenset[int] | None = None, phase2_config: Phase2Config | None = None, device: str | torch.device = "cpu", allow_interface_breaks: bool = False) -> Path`

- [ ] **Step 1: Write failing tests in `tests/workflows/test_design.py`**

Add tests pinning:
1. `test_resolve_designable_positions_filters_radius_disulfides_and_chain_breaks`:
   - On `mini_interface_pdb`, auto-selects paratope residues within `design_radius_angstrom=6.0` Å of chain `A` (all on chain `H`, empty on `A`), and with `partner="interface"` includes contacting residues from both `H` and `A`.
   - Builds a synthetic complex with a disulfide pair (`CYS` `SG`–`SG` at `2.03` Å) and a chain break (`CA`–`CA` `> 6.0` Å) within `6.0` Å of antigen; asserts auto-selection excludes disulfide cysteines and chain-break-adjacent residues when `allow_interface_breaks=False`, includes break-adjacent sites when `allow_interface_breaks=True`, and explicit `explicit_positions=["H:3"]` parses cleanly while explicit disulfide or missing residue raises `ValidationError` / `ResidueNotFoundError`.
2. `test_check_sequence_liabilities_handles_emergent_vs_preexisting_sequons_breaks_cys_and_helical_pro`:
   - Builds a `PreparedComplex` whose chain `H` already has an untouched pre-existing `ASN-ALA-SER` sequon at positions `1-2-3`, a `PRO` blocking `ASN-PRO-THR` at `4-5-6`, and a chain break between `7` and `8` (`ASN` at `7`, `ALA-SER` at `8-9`):
     - Mutating an unrelated site (`H:10` -> `TYR`) returns `()` (pre-existing `1-2-3` sequon does NOT trigger false rejection!).
     - Single-site mutation unlocking `4-5-6` (`H:5` `PRO -> ALA`) returns a violation starting with `"n_glycan_motif:"`.
     - Two-site epistatic mutation creating `ASN-X-THR` (`i -> ASN`, `i+2 -> THR`) returns a violation starting with `"n_glycan_motif:"`.
     - Mutating across the chain break (`H:7` -> `ASN` with `H:8` `ALA` and `H:9` `SER` across the break) returns `()` (never spans a polymer break!).
     - Introducing `CYS` returns `"unpaired_cys:..."` when `exclude_unpaired_cys=True` and `()` when `False`.
     - Introducing `PRO` at a synthetic $\alpha$-helical residue (backbone $\phi = -60^\circ, \psi = -45^\circ$) returns `"pro_in_helix:..."` when `exclude_pro_in_helix=True` and `()` when `exclude_pro_in_helix=False`.
3. `test_select_medoid_frame_index_is_se3_invariant_and_picks_central_frame`:
   - Constructs a 3-frame `PoseStack` where frames `0` and `2` are perturbed (`0.0` Å and `0.6` Å) and frame `1` sits midway (`0.3` Å) plus an arbitrary rigid-body rotation/translation applied to frame `1`; asserts `select_medoid_frame_index` deterministically selects frame `1`.
4. `test_materialize_lead_pdb_preserves_insertion_codes_and_updates_mutant_identity`:
   - Mutates `mini_interface_pdb` to give chain `H` residue `3` an insertion code `H:100A` (and a negative resseq `H:-2` on residue `1`), runs `materialize_lead_pdb` with `H:A100AW` (`mode="parent_backbone_relax"` and `mode="medoid_frame"` with `max_min_iter=5` on CPU), reloads each written PDB via `prepare_complex`, and asserts:
     - exact `ResidueId` tuple (`H:-2`, ..., `H:100A`, ...) matches input 1-for-1 (zero CIF sequential renumbering),
     - block type at `H:100A` is `"TRP"` with finite all-atom coordinates,
     - exterior atoms outside the 8.0 Å shell have `< 1e-3` Å drift (PDB 3-decimal coordinate precision).

- [ ] **Step 2: Run tests to verify they fail**

Run: `/home/bryanbriney/git/boundry/.venv/bin/python -m pytest tests/workflows/test_design.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'boundry.workflows.design'`.

- [ ] **Step 3: Implement `src/boundry/workflows/design.py`**

Key implementation details:
- `parse_residue_id`: regex `^([^:]+):(-?\d+)([A-Za-z]?)$` (strips surrounding whitespace, preserves case-sensitive `icode`).
- `resolve_designable_positions`: uses exact float64 `torch.cdist(..., compute_mode="donot_use_mm_for_euclid_dist")` between candidate heavy atoms and opposing-partner heavy atoms (matching `resolve_interface_active_region`); excludes non-polymer blocks, non-standard AAs, disulfide/glycosidic blocks from `prepared.covalent_links`, and (unless `allow_interface_breaks=True`) blocks within `shell_radius_angstrom` of any `chain_break_after_indices` flanking residue.
- `check_sequence_liabilities`:
  - Splits each polymer chain into contiguous non-broken block runs (breaking whenever `b in prepared.chain_break_after_indices` or `not is_polymer[b]` or chain changes).
  - Computes baseline `N-X-[S/T]` (`X != PRO`) sequon index triples on the parent `prepared.block_types` and post-mutation triples after applying `mutation_set`; reports ONLY `post_sequons - pre_sequons` so pre-existing framework sequons never block CDR engineering.
  - `detect_helical_block_indices`: computes `phi, psi, _ = struc.dihedral_backbone(chain_poly_array)` per contiguous unbroken polymer segment (skipping segments of length `< 3`), flagging blocks where both `phi` and `psi` are finite and `-100.0 <= math.degrees(phi) <= -30.0` and `-70.0 <= math.degrees(psi) <= -10.0`.
- `select_medoid_frame_index`: extracts active-block $C_\alpha$ coordinates `[N, K, 3]` (falling back to all polymer $C_\alpha$ if active set has `< 2` $C_\alpha$ atoms), computes pairwise internal distance matrices `D[n] = torch.cdist(ca[n], ca[n])` of shape `[N, K, K]`, and returns `int(argmin_i mean_j ||D[i] - D[j]||_F)` (strictly SE(3)-invariant, tie-breaking by lowest frame index).
- `pose_to_atom_array_preserving_numbering`: **DO NOT call `tmol.atom_array_from_pose_stack`**. Iterate over `b_idx in range(len(prepared.numbering_map))` on the 1-pose `PoseStack` (`n_poses == 1`): look up `bt = pbt.active_block_types[bt_idx]`, `rid = prepared.numbering_map.to_residue_id(b_idx)`, `offset = int(pose_stack_1.block_coord_offset64[0, b_idx])`, and collect every non-virtual atom (`not atom.atom_type.startswith("VIRT")`) with `chain_id=rid.chain`, `res_id=rid.resseq`, `ins_code=rid.icode`, `res_name=bt.name3`, `atom_name=atom.name`, `element=(element_by_type.get(atom.atom_type) or atom.name[0]).upper()`, `hetero=not bool(prepared.is_polymer[b_idx])`, and `coord=coords_np[offset + local_idx]`.
- `materialize_lead_pdb`: selects starting 1-pose `PoseStack` (settled parent via `settle_pose_stack` for `"parent_backbone_relax"`, or `ensemble_pose_stack.split(medoid_idx)` for `"medoid_frame"` — raising `ValidationError` if `mode == "medoid_frame"` and `ensemble_pose_stack is None`); if `mutation_set` is non-empty, resolves its 8.0 Å shell on that pose, builds `CaPairRestraints`, runs 1-pose `_pack_poses_deterministically` + shell-masked `_minimize_pose_stack_restrained` (respecting `config.fa_rep_ramp`), converts via `pose_to_atom_array_preserving_numbering`, and writes atomically (`tempfile.mkstemp` + `PDBFile.write` + `fsync` + `os.replace`).

- [ ] **Step 4: Run tests and lint to verify they pass**

Run:
- `/home/bryanbriney/git/boundry/.venv/bin/python -m pytest tests/workflows/test_design.py -v`
- `/home/bryanbriney/git/boundry/.venv/bin/ruff check src/boundry/workflows/design.py tests/workflows/test_design.py`
Expected: PASS (`4 passed`, `All checks passed!`).

- [ ] **Step 5: Commit**

```bash
git -C /home/bryanbriney/git/boundry add src/boundry/workflows/design.py tests/workflows/test_design.py
git -C /home/bryanbriney/git/boundry commit -m "feat(workflows): add antibody designable selector, liability filters, and lossless PDB materializer"
```

---

### Task 2: Mode 2 Iterative Beam-Search Affinity Optimizer & `pyarrow` Dependency

**Files:**
- Modify: `pyproject.toml` (add `"pyarrow>=15.0"` to `[project] dependencies`)
- Create: `src/boundry/workflows/optimize.py`
- Test: `tests/workflows/test_optimize.py`

**Interfaces:**
- Consumes: `design.py` (`STANDARD_AMINO_ACIDS_3`, `LeadMaterializationMode`, `LiabilityFilterConfig`, `check_sequence_liabilities`, `detect_helical_block_indices`, `enumerate_single_site_mutations`, `materialize_lead_pdb`, `normalize_allowed_amino_acids`, `resolve_designable_positions`), `workflows/score.py` (`_detect_runtime_or_raise`, `_extract_heavy_coords_and_blocks`, `_generate_from_prepared`, `_merge_phase2_config`, `_normalize_mutation_sets`, `_require_tmol_runtime`, `_resolve_gam_model`), `scoring/phase2.py` (`Phase2Config`, `score_phase2_ensemble`, `validate_phase2_mutation_targets`), `scoring/shell.py` (`group_mutations_by_shell`), `core/prep.py` (`PreparedComplex`, `prepare_complex`, `validate_mutation_set`), `core/cache.py` (`EnsembleCache`), `core/runtime.py` (`recommend_max_poses_per_batch`), `core/types.py` (`ComplexSpec`, `DdGResult`, `HetatmPolicy`, `Mutation`, `MutationSet`, `ResidueId`), `ensembles/base.py` (`ProtocolConfig`, `parse_protocol_config`), `scoring/gam.py` (`GamModel`)
- Produces:
  - `BeamLead(lead_id: str, round_idx: int, parent_lead_id: str | None, complex_spec: ComplexSpec, cumulative_mutations: MutationSet, incremental_mutations: MutationSet | None, cumulative_ddg: float, incremental_ddg: float, ranking_score: float, ddg_raw: float, ddg_gam: float | None, ddg_stability_raw: float, ddg_std: float, ddg_sem: float, reanchored_ddg: float | None, structure_path: Path)` with `.to_dict() -> dict[str, Any]`
  - `CandidateRecord(round_idx: int, parent_lead_id: str, incremental_mutations: str, cumulative_mutations: str, ddg_raw: float, ddg_gam: float | None, ddg_stability_raw: float, ddg_std: float, ddg_sem: float, ddg_median: float, incremental_objective: float, cumulative_ddg: float, ranking_score: float, passed_stability: bool, selected_for_beam: bool)` with `.to_dict() -> dict[str, Any]`
  - `RoundSummary(round_idx: int, num_active_leads: int, num_proposed: int, num_liability_filtered: int, num_scored: int, num_stability_filtered: int, num_deduplicated: int, selected_leads: tuple[BeamLead, ...])` with `.to_dict() -> dict[str, Any]`
  - `RoundHistory(rounds: tuple[RoundSummary, ...], records: tuple[CandidateRecord, ...])` with `.to_dict() -> dict[str, Any]`
  - `@runtime_checkable class ProposalGenerator(Protocol): def propose(self, lead: BeamLead, round_history: RoundHistory) -> Sequence[MutationSet | str]: ...`
  - `OptimizeConfig(designable_positions: tuple[ResidueId | str, ...] | None = None, design_radius_angstrom: float = 6.0, allowed_amino_acids: tuple[str, ...] = STANDARD_AMINO_ACIDS_3, rounds: int = 3, beam_width: int = 4, mutations_per_round: int = 1, top_k_singles: int = 15, max_combinations_per_lead: int = 256, max_stability_ddg: float = 2.5, ucb_lambda: float = 0.0, require_improvement: bool = True, improvement_margin: float = 0.0, reanchor_every_n_rounds: int | None = None, lead_materialization: LeadMaterializationMode = "parent_backbone_relax", liability_filter: LiabilityFilterConfig = ..., protocol: ProtocolConfig | str = "single_frame", phase2_config: Phase2Config | None = None, cache_dir: Path | str | None = None, output_dir: Path | str | None = None, gam: GamModel | Path | str | None = "auto", gam_split: str = "ab_bind", hetatm_policy: HetatmPolicy = HetatmPolicy.STRICT, allow_interface_breaks: bool = False, device: str | torch.device | None = None, seed: int = 0)`
  - `OptimizePreflightReport(structure_path: str, designable_positions: tuple[str, ...], first_round_single_candidates: int, first_round_liability_filtered: int, unique_shells: int, rounds: int, beam_width: int, mutations_per_round: int, recommended_max_poses_per_batch: int, warnings: tuple[str, ...])` with `.to_dict() -> dict[str, Any]`
  - `OptimizeResult(best_lead: BeamLead, final_beam: tuple[BeamLead, ...], history: RoundHistory, scoring_metric: Literal["ddg_gam", "ddg_raw"], halted_early: bool, halt_reason: str | None, round_history_parquet_path: Path | None, round_history_csv_path: Path | None, summary_json_path: Path | None)` with `.to_dict() -> dict[str, Any]`
  - `compose_cumulative_mutations(round0_prepared: PreparedComplex, parent_cumulative: MutationSet, incremental: MutationSet) -> MutationSet`
  - `check_optimize(complex_spec: ComplexSpec, config: OptimizeConfig | None = None) -> OptimizePreflightReport`
  - `optimize_interface(complex_spec: ComplexSpec, config: OptimizeConfig | None = None, *, proposal_generator: ProposalGenerator | None = None) -> OptimizeResult`

- [ ] **Step 1: Write failing tests in `tests/workflows/test_optimize.py`**

Add tests pinning:
1. `test_compose_cumulative_mutations_handles_remutation_and_wt_reversion`:
   - Composing `H:A3Y` then `H:Y3W` produces `(H:A3W,)`; composing `H:A3Y` then `H:Y3A` (reversion to Round-0 WT `ALA`) produces empty `MutationSet(mutations=())`; composing `H:A3Y` then `L:S9D` produces canonical sorted `(H:A3Y, L:S9D)`.
2. `test_optimize_interface_beam_search_deduplicates_convergent_lineages_guards_stability_and_preserves_icodes`:
   - Uses a mock `score_phase2_ensemble` (returning controlled `DdGResult`s including one high-affinity but unstable variant with `ddg_stability_raw = +4.0 > max_stability_ddg = 2.5` and convergent paths `Lead1(H:A3Y) + H:S1T` vs `Lead2(H:S1T) + H:A3Y`) plus a custom `ProposalGenerator` across `rounds=2, beam_width=2, ucb_lambda=0.5` on a `mini_interface_pdb` variant with insertion code `H:100A`:
   - Asserts unstable variant is rejected (`passed_stability == False`, `num_stability_filtered >= 1`),
   - Asserts convergent duplicate sequence occupies only 1 beam slot (`num_deduplicated >= 1`),
   - Asserts UCB penalty (`ddg_raw + 0.5 * ddg_sem`) orders leads correctly,
   - Asserts materialized Round-1 & Round-2 lead PDBs exist on disk and reload via `prepare_complex` with intact `H:100A` insertion code and mutated residue identities,
   - Asserts `round_history.parquet` (readable via `pyarrow.parquet.read_table`), `round_history.csv`, and `summary.json` are written atomically and match `result.history.records`.
3. `test_optimize_interface_standalone_saturation_and_two_stage_epistasis_reuses_phase1_ensemble`:
   - Runs real CPU `tmol` scoring (`protocol="single_frame"`, `phase2_config=Phase2Config(max_min_iter=5)`, `designable_positions=("H:2", "H:3")`, `allowed_amino_acids=("ALA", "TYR", "PHE")`, `rounds=1`, `mutations_per_round=2`, `top_k_singles=2`, `require_improvement=False`) while spying on `_generate_from_prepared`:
   - Asserts Phase 1 runs **exactly once** for Round 1 (Stage-ii 2-point pairs reuse Stage-i's WT `PoseStack`),
   - Asserts `check_optimize` reports accurate CPU preflight counts (`first_round_single_candidates`, `unique_shells == 2`) without running `tmol`.
4. `test_optimize_interface_reanchor_and_early_stop_on_no_improvement`:
   - With `reanchor_every_n_rounds=1`, asserts `lead.reanchored_ddg` is populated against Round-0's WT ensemble; with `require_improvement=True` and all candidates having `incremental_ddg >= 0.0`, asserts `result.halted_early is True` and `result.best_lead.round_idx == 0`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `/home/bryanbriney/git/boundry/.venv/bin/python -m pytest tests/workflows/test_optimize.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'boundry.workflows.optimize'`.

- [ ] **Step 3: Update `pyproject.toml` and implement `src/boundry/workflows/optimize.py`**

Key implementation details:
- Add `"pyarrow>=15.0"` to `[project] dependencies` in `pyproject.toml`.
- Resolve GAM model once up front via `_resolve_gam_model`; emit the missing-artifact warning at most once per `optimize_interface` call to `boundry.scoring.gam` logger (`stderr`), setting `scoring_metric = "ddg_gam"` when a GAM model is active else `"ddg_raw"`.
- Maintain Round-0 `round0_prepared`, `round0_wt_ensemble` (generated lazily on Round 1 and retained when `reanchor_every_n_rounds is not None`), and `active_beam = [round0_lead]`.
- Per round `r = 1 .. config.rounds`:
  - For each `lead` in `active_beam`:
    - Load `lead_prepared = prepare_complex(lead.complex_spec, hetatm_policy=config.hetatm_policy)` and generate/cache its WT `PoseStack` once via `_generate_from_prepared`.
    - Propose incremental `MutationSet`s either via `proposal_generator.propose(lead, current_history)` (validating and liability-filtering every returned `MutationSet`) or built-in Stage-(i) `enumerate_single_site_mutations` (plus Stage-(ii) position-disjoint $2 \dots m$-tuples from top-$K$ stability-passing singles up to `max_combinations_per_lead` when `mutations_per_round > 1`, filtering each multi-mutant through `check_sequence_liabilities` before scoring on the SAME WT `PoseStack`!).
    - Score via `score_phase2_ensemble` + optional `gam_model.apply_to_results`.
  - Compute `incremental_objective = res.ddg_gam if res.ddg_gam is not None else res.ddg_raw`, `cumulative_ddg = lead.cumulative_ddg + incremental_objective`, `ranking_score = cumulative_ddg + config.ucb_lambda * res.ddg_sem`, `passed_stability = res.ddg_stability_raw <= config.max_stability_ddg`.
  - Enforce regression guard when `config.require_improvement` (`incremental_objective + config.ucb_lambda * res.ddg_sem < -config.improvement_margin`).
  - Compose cumulative mutations relative to `round0_prepared` via `compose_cumulative_mutations`, deduplicate passing candidates across all parent leads by canonical cumulative mutation key (retaining lowest `ranking_score`, tie-breaking deterministically), and select top `config.beam_width`.
  - If zero passing candidates remain, set `halted_early = True`, `halt_reason = "no_improving_candidates"`, and break cleanly.
  - When `reanchor_every_n_rounds` triggers (`r % reanchor_every_n_rounds == 0`), score non-empty winners' `cumulative_mutations` directly against `round0_prepared` + `round0_wt_ensemble` (updating `reanchored_ddg`).
  - Materialize PDBs ONLY for the selected top-$B$ winners (`<output_dir>/round_<r>/lead_<rank>.pdb`, or inside a `TemporaryDirectory` if `output_dir is None` when `rounds > 1`) via `materialize_lead_pdb(..., mode=config.lead_materialization)`.
- Write `round_history.parquet` (lazy-imported `pyarrow.parquet`, atomic temp-file + `os.replace`), `round_history.csv`, and `summary.json` when `config.output_dir is not None`.

- [ ] **Step 4: Run tests and lint to verify they pass**

Run:
- `/home/bryanbriney/git/boundry/.venv/bin/python -m pytest tests/workflows/test_optimize.py -v`
- `/home/bryanbriney/git/boundry/.venv/bin/ruff check src/boundry/workflows/optimize.py tests/workflows/test_optimize.py`
Expected: PASS (`4 passed`, `All checks passed!`).

- [ ] **Step 5: Commit**

```bash
git -C /home/bryanbriney/git/boundry add pyproject.toml src/boundry/workflows/optimize.py tests/workflows/test_optimize.py
git -C /home/bryanbriney/git/boundry commit -m "feat(workflows): implement Mode 2 iterative beam-search affinity optimizer"
```

---

### Task 3: Mode 3 High-Throughput Streaming Parquet/Arrow Oracle Dataset Generator

**Files:**
- Create: `src/boundry/workflows/oracle.py`
- Test: `tests/workflows/test_oracle.py`

**Interfaces:**
- Consumes: `design.py` (`STANDARD_AMINO_ACIDS_3`, `LiabilityFilterConfig`, `enumerate_single_site_mutations`, `normalize_allowed_amino_acids`, `parse_residue_id`, `resolve_designable_positions`), `workflows/score.py` (`_detect_runtime_or_raise`, `_generate_from_prepared`, `_merge_phase2_config`, `_require_tmol_runtime`, `_resolve_gam_model`), `benchmarks/runner.py` (`_atomic_write_json`, `_is_per_complex_failure`, `_sanitize_filename_token`), `scoring/phase2.py` (`Phase2Config`, `score_phase2_ensemble`, `validate_phase2_mutation_targets`), `scoring/gam.py` (`GamModel`, `normalize_gam_protocol_id`), `core/cache.py` (`EnsembleCache`), `core/prep.py` (`prepare_complex`, `validate_mutation_set`), `core/types.py` (`ComplexSpec`, `DdGResult`, `HetatmPolicy`, `MutationSet`, `ResidueId`, `parse_mutation_set`), `ensembles/base.py` (`ProtocolConfig`, `parse_protocol_config`)
- Produces:
  - `ORACLE_SCHEMA_VERSION = "1.0"`
  - `OracleScanPolicy = Literal["explicit", "paratope_saturation", "interface_saturation"]`
  - `ORACLE_COLUMN_NAMES: tuple[str, ...]` (pure-Python tuple of canonical column names, safe to import without `pyarrow`)
  - `build_oracle_arrow_schema() -> pa.Schema` (lazy-imports `pyarrow`; schema columns: `complex_id: string`, `structure_path: string`, `paratope_chains: list<string>`, `antigen_chains: list<string>`, `protocol_id: string`, `num_frames: int32`, `mutations: string`, `mutation_list: list<string>`, `num_mutations: int32`, `ddg_raw: float64`, `ddg_gam: float64 [nullable]`, `ddg_stability_raw: float64`, `ddg_std: float64`, `ddg_sem: float64`, `ddg_median: float64`, `per_term_interface_deltas: map<string, float64>`, `per_term_stability_deltas: map<string, float64>`)
  - `OracleComplexEntry(complex_id: str, complex_spec: ComplexSpec, scan_policy: OracleScanPolicy = "paratope_saturation", mutations: tuple[MutationSet, ...] = (), designable_positions: tuple[ResidueId, ...] | None = None, design_radius_angstrom: float = 6.0)`
  - `OracleConfig(manifest_path: Path | str, output_dir: Path | str, structures_dir: Path | str | None = None, protocol: ProtocolConfig | str = "C-pre", phase2_config: Phase2Config | None = None, cache_dir: Path | str | None = None, shard_index: int = 0, num_shards: int = 1, allowed_amino_acids: tuple[str, ...] = STANDARD_AMINO_ACIDS_3, liability_filter: LiabilityFilterConfig | None = None, gam: GamModel | Path | str | None = "auto", gam_split: str = "ab_bind", hetatm_policy: HetatmPolicy = HetatmPolicy.STRICT, allow_interface_breaks: bool = False, on_complex_error: Literal["record", "raise"] = "record", resume: bool = True, device: str | torch.device | None = None, seed: int = 0)`
  - `OracleShardPreflight(manifest_path: str, total_complexes: int, shard_complexes: int, estimated_shard_mutations: int, protocol_id: str, num_frames: int, shard_index: int, num_shards: int)` with `.to_dict() -> dict[str, Any]`
  - `OracleShardSummary(output_dir: Path, shard_parquet_path: Path | None, shard_index: int, num_shards: int, completed_complexes: int, skipped_complexes: int, failed_complexes: int, total_rows_written: int, part_paths: tuple[Path, ...])` with `.to_dict() -> dict[str, Any]`
  - `load_oracle_manifest(manifest_path: Path | str, *, structures_dir: Path | str | None = None) -> list[OracleComplexEntry]`
  - `check_oracle_shard(config: OracleConfig) -> OracleShardPreflight`
  - `run_oracle_shard(config: OracleConfig) -> OracleShardSummary`

- [ ] **Step 1: Write failing tests in `tests/workflows/test_oracle.py`**

Add tests pinning:
1. `test_load_oracle_manifest_supports_json_jsonl_csv_and_rejects_duplicate_ids`:
   - Parses equivalent 2-complex manifests in `.json`, `.jsonl`, and `.csv` formats (covering `"explicit"`, `"paratope_saturation"`, and `"interface_saturation"`, relative `structure_path` resolution via `structures_dir` or manifest parent, and explicit `designable_positions`), and raises `ValidationError` on duplicate `complex_id` or missing required fields.
2. `test_run_oracle_shard_streams_parquet_across_two_disjoint_shards_with_exact_arrow_schema`:
   - Builds a 2-complex manifest (`explicit` on complex 1, `paratope_saturation` on restricted `allowed_amino_acids=("ALA", "TRP")` on complex 2), checks `check_oracle_shard` for shards `0/2` and `1/2`, runs both shards on CPU (`single_frame`, `max_min_iter=5`), and verifies:
     - each shard writes `parts/part_<complex_id>.parquet` and consolidated `shard_<i>_of_2.parquet` with exact `build_oracle_arrow_schema()` columns/types,
     - combined rows across shards `0` and `1` have zero duplicate `(complex_id, mutations)`, finite `ddg_raw`/`ddg_stability_raw`/`ddg_std`/`ddg_sem`/`ddg_median`, non-empty `per_term_interface_deltas` & `per_term_stability_deltas` maps, and `ddg_gam` populated when a `GamModel` is passed (and `None` when `gam="none"`).
3. `test_run_oracle_shard_ignores_tmp_resumes_idempotently_and_rejects_protocol_mismatch`:
   - Places a corrupt `.part_foo.parquet.tmp` file in `output_dir/parts/`, runs shard `0/1` once (`completed_complexes == 1`), reruns with `resume=True` (`completed_complexes == 0, skipped_complexes == 1`), and reruns into the SAME `output_dir` with a different `protocol="C-pre"` (or different `num_frames`) asserting `ValidationError` is raised rather than silently mixing incompatible oracle labels.
4. `test_run_oracle_shard_records_per_complex_errors_without_aborting_healthy_complexes`:
   - Includes 1 broken complex (missing PDB file) and 1 valid complex in the same shard under `on_complex_error="record"`; asserts `failed_complexes == 1`, `completed_complexes == 1`, `errors_shard_0.jsonl` contains the structured failure record, and the healthy complex's Parquet rows are intact.

- [ ] **Step 2: Run tests to verify they fail**

Run: `/home/bryanbriney/git/boundry/.venv/bin/python -m pytest tests/workflows/test_oracle.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'boundry.workflows.oracle'`.

- [ ] **Step 3: Implement `src/boundry/workflows/oracle.py`**

Key implementation details:
- Lazy-import `pyarrow` and `pyarrow.parquet` via a helper `_require_pyarrow()` that raises `RuntimeEnvironmentError` with `pip install pyarrow` hint if absent.
- Embed schema metadata (`boundry_oracle_schema_version`, `complex_id`, `protocol_id`, `num_frames`, `expected_mutations_sha256`) on every `parts/part_<sanitized_complex_id>.parquet` file; write atomically (`tempfile.mkstemp` + `pq.write_table` + `fsync` + `os.replace`) and ignore dotfiles / `.tmp` files.
- On `resume=True`, read only the Parquet footer metadata (`pq.read_schema(part_path).metadata`) first: if `protocol_id` or `num_frames` conflicts with `config`, raise `ValidationError` immediately; if `complex_id`, `protocol_id`, `num_frames`, and `expected_mutations_sha256` match and row count equals expected mutations, skip recomputation cleanly!
- Consolidate the shard's completed part files into `<output_dir>/shard_<shard_index>_of_<num_shards>.parquet` by iterating `pq.ParquetFile(part_path)` and writing each row group sequentially to an atomic temporary `pq.ParquetWriter` (constant $O(\text{1 complex})$ RAM footprint!).
- Write `<output_dir>/shard_<shard_index>_summary.json` atomically via `_atomic_write_json`.

- [ ] **Step 4: Run tests and lint to verify they pass**

Run:
- `/home/bryanbriney/git/boundry/.venv/bin/python -m pytest tests/workflows/test_oracle.py -v`
- `/home/bryanbriney/git/boundry/.venv/bin/ruff check src/boundry/workflows/oracle.py tests/workflows/test_oracle.py`
Expected: PASS (`4 passed`, `All checks passed!`).

- [ ] **Step 5: Commit**

```bash
git -C /home/bryanbriney/git/boundry add src/boundry/workflows/oracle.py tests/workflows/test_oracle.py
git -C /home/bryanbriney/git/boundry commit -m "feat(workflows): implement Mode 3 streaming Parquet/Arrow oracle generator"
```

---

### Task 4: Agent-First CLI Subcommands (`boundry optimize`, `boundry oracle-dataset`), `boundry manual workflows` & Public Exports

**Files:**
- Modify: `src/boundry/cli.py`
- Modify: `src/boundry/manual.py`
- Modify: `src/boundry/__init__.py`
- Create: `src/boundry/data/manual/workflows.md`
- Modify: `src/boundry/data/manual/overview.md`
- Modify: `src/boundry/data/manual/cli.md`
- Modify: `src/boundry/data/manual/schemas.md`
- Test: `tests/test_cli_m4.py`

**Interfaces:**
- Consumes: `workflows/design.py`, `workflows/optimize.py`, `workflows/oracle.py`
- Produces:
  - CLI command `boundry optimize <structure> --paratope <chains> --antigen <chains> [--positions ...] [--design-radius 6.0] [--allowed-aas ...] [--rounds 3] [--beam-width 4] [--mutations-per-round 1] [--top-k-singles 15] [--max-stability-ddg 2.5] [--ucb-lambda 0.0] [--require-improvement/--no-require-improvement] [--reanchor-every <int>] [--lead-materialization parent_backbone_relax|medoid_frame] [--exclude-unpaired-cys/--allow-unpaired-cys] [--exclude-n-glycan-motif/--allow-n-glycan-motif] [--exclude-pro-in-helix/--allow-pro-in-helix] [--protocol single_frame] [--num-frames ...] [--max-min-iter 200] [--cache-dir ...] [--output-dir ...] [--gam auto] [--gam-split ab_bind] [--hetatm-policy strict] [--allow-interface-breaks] [--device ...] [--seed 0] [--check] [--json]`
  - CLI command `boundry oracle-dataset <manifest> --output-dir <dir> [--structures-dir ...] [--protocol C-pre] [--num-frames ...] [--max-min-iter 200] [--cache-dir ...] [--shard-index 0] [--num-shards 1] [--allowed-aas ...] [--exclude-unpaired-cys/--allow-unpaired-cys] [--exclude-n-glycan-motif/--allow-n-glycan-motif] [--exclude-pro-in-helix/--allow-pro-in-helix] [--gam auto] [--gam-split ab_bind] [--hetatm-policy strict] [--allow-interface-breaks] [--on-complex-error record|raise] [--resume/--no-resume] [--device ...] [--seed 0] [--check] [--json]`
  - `AVAILABLE_TOPICS = ("overview", "cli", "protocols", "workflows", "benchmarks", "schemas")` in `src/boundry/manual.py`
  - Public exports in `src/boundry/__init__.py`: `BeamLead`, `CandidateRecord`, `LiabilityFilterConfig`, `ORACLE_COLUMN_NAMES`, `OptimizeConfig`, `OptimizePreflightReport`, `OptimizeResult`, `OracleComplexEntry`, `OracleConfig`, `OracleShardPreflight`, `OracleShardSummary`, `ProposalGenerator`, `RoundHistory`, `RoundSummary`, `build_oracle_arrow_schema`, `check_optimize`, `check_oracle_shard`, `load_oracle_manifest`, `optimize_interface`, `run_oracle_shard`

- [ ] **Step 1: Write failing tests in `tests/test_cli_m4.py`**

Add tests pinning:
1. `test_manual_workflows_emits_plain_markdown_without_ansi_and_covers_modes_2_and_3`:
   - Invokes `boundry manual workflows` via `CliRunner`; asserts exit `0`, zero ANSI escape sequences (`\x1b[`), and presence of `boundry optimize`, `ProposalGenerator`, `boundry oracle-dataset`, and Parquet/Arrow schema column documentation.
2. `test_cli_optimize_check_and_run_json_stream_hygiene_with_auto_gam_fallback`:
   - Runs `boundry optimize <mini_interface_pdb> --paratope H --antigen A --positions H:3 --allowed-aas A,W --rounds 1 --beam-width 1 --protocol single_frame --max-min-iter 5 --gam auto --output-dir <out> --device cpu --check --json` (exit `0`, valid JSON with `designable_positions == ["H:3"]`, `unique_shells == 1`),
   - Runs without `--check` (with `--no-require-improvement` so a lead always writes); asserts exit `0`, `stdout` parses cleanly as JSON with `scoring_metric == "ddg_raw"`, missing-GAM warning appears on `stderr` (and NEVER in `stdout`), and `round_history.parquet` + `summary.json` exist in `<out>`.
3. `test_cli_oracle_dataset_check_and_run_json_produces_readable_parquet`:
   - Writes a 1-complex JSON manifest (`scan_policy: "explicit"`, `mutations: ["H:A3W"]`), runs `boundry oracle-dataset <manifest> --output-dir <out> --protocol single_frame --num-frames 1 --max-min-iter 5 --gam none --device cpu --check --json` (exit `0`, `shard_complexes == 1`), then runs without `--check`; asserts exit `0`, valid JSON on `stdout`, and `pyarrow.parquet.read_table(out / "shard_0_of_1.parquet")` has `1` row with all required Arrow columns.
4. `test_cli_m4_exit_codes_and_public_exports`:
   - Verifies invalid `--positions` / missing manifest exits with code `3` (validation error), invalid CLI flags exit with code `2`, unavailable CUDA device exits with code `4`, and all new public symbols are importable directly from top-level `boundry`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `/home/bryanbriney/git/boundry/.venv/bin/python -m pytest tests/test_cli_m4.py -v`
Expected: FAIL (`No such command 'optimize'` / `Unknown manual topic 'workflows'`).

- [ ] **Step 3: Implement CLI commands, manual pages, and public re-exports**

- Add `optimize` and `oracle-dataset` commands to `src/boundry/cli.py`, reusing `_cli_stderr_logging`, `_parse_chain_list`, `_split_comma_option`, `_validate_score_gam_preflight`, `_handle_cli_exception`, and `_write_stdout` so stream hygiene and exit codes match `score` and `benchmark` identically.
- Update `src/boundry/manual.py` (`AVAILABLE_TOPICS`), create `src/boundry/data/manual/workflows.md` (plain Markdown, zero ANSI, documenting Mode 1 `score`, Mode 2 `optimize` + `ProposalGenerator` Python hook + liability/stability guards + lead materialization, and Mode 3 `oracle-dataset` manifest formats + sharding + Arrow/Parquet schema), and update `overview.md`, `cli.md`, `schemas.md`.
- Export Mode 2 & Mode 3 symbols from `src/boundry/__init__.py` (`__all__` kept alphabetically sorted).

- [ ] **Step 4: Run full test suite, CLI checks, and ruff lint**

Run:
- `/home/bryanbriney/git/boundry/.venv/bin/python -m pytest tests/test_cli_m4.py -v`
- `/home/bryanbriney/git/boundry/.venv/bin/python -m pytest tests -v`
- `/home/bryanbriney/git/boundry/.venv/bin/ruff check src tests`
- `/home/bryanbriney/git/boundry/.venv/bin/boundry manual workflows`
Expected: PASS (all existing 160 tests + all new M4 tests pass, `All checks passed!`, exit `0`).

- [ ] **Step 5: Commit**

```bash
git -C /home/bryanbriney/git/boundry add src/boundry/cli.py src/boundry/manual.py src/boundry/__init__.py src/boundry/data/manual/workflows.md src/boundry/data/manual/overview.md src/boundry/data/manual/cli.md src/boundry/data/manual/schemas.md tests/test_cli_m4.py
git -C /home/bryanbriney/git/boundry commit -m "feat(cli): add optimize and oracle-dataset commands, workflows manual, and public exports"
```
