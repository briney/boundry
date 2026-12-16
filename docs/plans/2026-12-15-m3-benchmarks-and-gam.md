# Boundry M3 (Head-to-Head Benchmark Harness & `beta2016` GAM Calibration) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `boundry`'s head-to-head benchmarking subpackage (`SKEMPI v2`, `AB-Bind`, `ZEMu`), per-protocol homologous-complex-clustered nested-CV `beta2016` 1D-spline GAM calibration & JSON artifact registry, stateless sharded benchmark runner + leaderboard/Pareto generator, and `boundry benchmark` CLI + `score_mutations` GAM integration.

**Architecture:** Milestone 3 adds a pure-`numpy` (`float64`) regularized 1D natural cubic spline GAM (`src/boundry/scoring/gam.py`) with tail-clamping, optional monotonicity constraints (dual projected gradient/FISTA on the ridge Hessian), hierarchical L2 shrinkage (`skempi_all` $\rightarrow$ `ab_bind`), and zero-leakage complex-clustered nested CV, plus a scheduler-agnostic `src/boundry/benchmarks/` subpackage (`skempi.py`, `metrics.py`, `runner.py`) that stages/loads curated datasets from explicit `--data-dir`, shards strictly by complex, checkpoints atomically per `(protocol, num_frames, complex)`, supports Protocol B `per_site_shell=True` single-site 8.0 Å Backrub parity, and aggregates raw vs. GAM leaderboards and Pareto frontiers. All GAM inference integrates into `score_mutations` and `boundry score` with the safe `ddg_gam=None` + single-warning-to-`stderr` fallback when no calibrated artifact is installed.

**Tech Stack:** Python >= 3.12, PyTorch >= 2.11, `tmol` (`beta2016` / `PoseStack`), `openmm >= 8.1` + `pdbfixer` (optional `[md]` extra), `biotite >= 1.0`, `numpy >= 2.0` (zero new core third-party dependencies — spline basis, monotone dual QP, midrank Spearman $\rho$, and Mann-Whitney/trapezoid AUROC implemented directly in `numpy` `float64`), `typer >= 0.12`, `pytest >= 8.0`.

**Spec:** `docs/technical-design.md` (§5.6, §6.1, §7, §8) and `docs/vision.md` (§5)

---

## Global Constraints

- Python `>= 3.12`, PyTorch `>= 2.11`, strictly permissive dependencies (MIT / BSD-3-Clause / LGPL only); **zero new core dependencies** added to `pyproject.toml`.
- Zero scheduler-specific code or hand-written `#SBATCH` templates anywhere in `boundry`; multi-GPU / multi-node benchmark sweeps run externally via deterministic stateless complex-level sharding (`--shard-index` / `--num-shards`) and atomic per-complex checkpoints.
- Explicit dataset staging only: `--data-dir` (or `BOUNDRY_BENCHMARK_DATA` env var when omitted), zero hidden `$HOME` dependencies; `fetch_benchmark_data` validates tar members against path traversal and writes atomically.
- Zero homolog leakage in GAM cross-validation: complex homology clusters are connected components over SKEMPI `Hold_out_proteins` + PDB ID, and no `cluster_id` ever crosses train/test or inner-train/inner-val folds.
- Curation invariants: temperature-aware $\Delta\Delta G_{\text{exp}} = R T \ln(K_{d,\text{mut}} / K_{d,\text{wt}})$ ($R = 1.98720425864083 \times 10^{-3}\text{ kcal mol}^{-1}\text{ K}^{-1}$); censored (`>`/`<`) affinities excluded before replicate averaging and excluded from continuous $r$/$\rho$/MAE/RMSE metrics and GAM fitting; AB-Bind deduplicated against SKEMPI v2 by `(pdb_id.upper(), canonical_mutations)` with crystal vs. homology (`hm_*`) models reported separately.
- Strict `stdout`/`stderr` separation and semantic exit codes (`0` success, `2` CLI usage, `3` validation/data error, `4` runtime/device error): missing GAM artifact warnings route exclusively to `stderr` (at most once per `score_mutations` call) so `--json` `stdout` stays valid JSON.
- Lossless antibody insertion codes and chemical-block generality preserved end-to-end across SKEMPI/AB-Bind parsing, checkpoints, and GAM feature extraction.

## Review Focus

1. **Transitive homolog leakage in SKEMPI `Hold_out_proteins` & small cluster counts:** SKEMPI lists pairwise/local hold-out links (complex A lists B, complex B lists C); naive string grouping splits A and C into different folds unless union-find connected components merge A–B–C into one `cluster_id`, and `group_kfold_indices` / `nested_cv_gam` must cleanly clamp `n_splits` to available clusters (or raise `ValidationError` when `< 2` clusters exist) rather than crashing (pinned in Tasks 1 & 2).
2. **SKEMPI `<WT><Chain><ResSeq>[<icode>]<Mut>` syntax, case-sensitive insertion codes, antibody orientation & censored replicate filtering:** SKEMPI encodes `RA100aW` (not `A:R100aW`) and `1VFB_AB_C` / `1JRH_LH_I` where antibody chains may sit on Partner 1 or Partner 2; the parser must preserve case-sensitive insertion codes (`100a` vs `100A`), orient `paratope_chains` to the antibody partner for `AB/AG` entries, and drop censored (`>`/`<`) measurements *before* replicate averaging so a censored bound never corrupts a replicate mean (pinned in Task 2).
3. **Wild spline extrapolation on extreme steric clashes (`+500` REU `fa_ljrep`) & zero-variance features in CV folds:** Small or single-complex folds routinely contain all-zero terms (e.g., `lk_ball_bridge`, `hbond_lr_bb`), and mutant clashes can exceed training ranges by 100×; `fit_gam` must drop/zero constant features without singular linear solves and `GamModel` must clamp inputs strictly to `[clamp_min, clamp_max]` so predictions stay bounded and finite (pinned in Task 1).
4. **Leftover `.tmp` / corrupt shard checkpoints, complex-level sharding invariance & non-fatal complex prep errors:** Cluster preemption can leave partial `.tmp` files, and real SKEMPI PDBs occasionally fail structure validation (e.g., interface chain break); `runner.py` must shard strictly by sorted unique `complex_key` (never splitting one complex across two shards), ignore `.tmp` files, and record per-complex failures cleanly into `errors.jsonl` under `on_complex_error="record"` without aborting the shard (pinned in Task 4).
5. **Missing GAM artifact warning polluting `boundry score --json` stdout:** When `gam="auto"` finds no packaged JSON artifact for a protocol, logging or printing to `stdout` breaks JSON parsers; the fallback warning must emit at most once per `score_mutations` call strictly to `stderr` while leaving `ddg_gam=None` and `stdout` valid JSON (pinned in Task 5).

---

## File Structure Map

| File | Responsibility |
| :--- | :--- |
| `src/boundry/scoring/gam.py`, `src/boundry/data/gam/.gitkeep`, `pyproject.toml` | Per-protocol `beta2016` 1D natural cubic spline GAM (tail-clamped, optional monotonicity via dual FISTA QP, hierarchical L2 shrinkage `skempi_all` $\rightarrow$ `ab_bind`), complex-clustered nested CV, versioned JSON artifact I/O & registry |
| `src/boundry/benchmarks/__init__.py`, `src/boundry/benchmarks/skempi.py` | Explicit `--data-dir` / `BOUNDRY_BENCHMARK_DATA` staging, atomic `fetch_benchmark_data`, SKEMPI v2 / AB-Bind / ZEMu parsing, temperature-aware $\Delta\Delta G_{\text{exp}}$, censored handling, replicate averaging, AB-Bind deduplication & crystal/homology separation, transitive union-find `cluster_id`, diagnostic stratifications |
| `src/boundry/benchmarks/metrics.py` | Pure-`numpy` `float64` per-complex & global Pearson $r$, midrank Spearman $\rho$, MAE, RMSE, stabilizing-mutation AUROC & Precision@Top-10%, stratified breakdowns, cold/warm-100/warm-1000 throughput summaries, Pareto frontier |
| `src/boundry/benchmarks/runner.py` | Stateless complex-sharded benchmark executor, atomic per-`(protocol, num_frames, complex)` checkpoints & resume, `per_site_shell=True` Protocol B parity mode, cross-shard aggregator, nested-CV GAM evaluation & Markdown/CSV leaderboard generator |
| `src/boundry/workflows/score.py`, `src/boundry/cli.py`, `src/boundry/manual.py`, `src/boundry/__init__.py`, `src/boundry/data/manual/*.md` | `score_mutations(..., gam="auto", gam_split="ab_bind")` wiring & single-warning-to-`stderr` contract, `boundry score --gam`, `boundry benchmark {fetch-data,run,summarize}`, `boundry manual benchmarks`, public re-exports |

---

### Task 1: Per-Protocol `beta2016` 1D-Spline GAM Calibration, Hierarchical Shrinkage, Complex-Clustered Nested CV & JSON Artifact Registry

**Files:**
- Create: `src/boundry/scoring/gam.py`
- Create: `src/boundry/data/gam/.gitkeep`
- Modify: `pyproject.toml` (`[tool.hatch.build] artifacts`)
- Test: `tests/scoring/test_gam.py`

**Interfaces:**
- Consumes: `DdGResult` (`boundry.core.types`), `ValidationError` (`boundry.core.errors`), `ProtocolConfig`, `OpenMMMdConfig`, `OpenMMMdFastRelaxConfig`, `SingleFrameConfig`, `TmolBackrubConfig`, `TmolFastRelaxConfig`, `parse_protocol_config` (`boundry.ensembles.base`)
- Produces:
  - `GamFeatureSet = Literal["interface_only", "interface_plus_stability"]`
  - `GamObservation(entry_id: str, cluster_id: str, ddg_exp: float, interface_deltas: Mapping[str, float], stability_deltas: Mapping[str, float] = ...)`
  - `GamFitConfig(n_knots: int = 5, clamp_quantiles: tuple[float, float] = (0.01, 0.99), ridge_grid: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 10.0), shrink_grid: tuple[float, ...] = (0.1, 1.0, 10.0), monotone_increasing_terms: tuple[str, ...] = (), feature_set: GamFeatureSet = "interface_only", outer_folds: int = 5, inner_folds: int = 4, seed: int = 0)`
  - `SplineFeatureModel(name: str, source: Literal["interface", "stability"], knots: tuple[float, ...], clamp_min: float, clamp_max: float, basis_means: tuple[float, ...], coef: tuple[float, ...], monotone_increasing: bool = False)`
  - `GamModel(schema_version: str, protocol_id: str, split: str, feature_set: GamFeatureSet, intercept: float, features: tuple[SplineFeatureModel, ...], training_metadata: dict[str, Any])` with `.predict_one(interface_deltas, stability_deltas=None) -> float`, `.predict_batch(observations) -> np.ndarray`, `.apply_to_results(results: Sequence[DdGResult]) -> list[DdGResult]`, `.to_dict() -> dict[str, Any]`, `@classmethod from_dict(payload: Mapping[str, Any]) -> GamModel`
  - `NestedCvGamResult(oof_predictions: np.ndarray, outer_fold_ids: np.ndarray, selected_ridge: tuple[float, ...], selected_shrink: tuple[float | None, ...], final_model: GamModel)`
  - `group_kfold_indices(cluster_ids: Sequence[str], n_splits: int) -> list[tuple[np.ndarray, np.ndarray]]`
  - `fit_gam(observations: Sequence[GamObservation], config: GamFitConfig, *, protocol_id: str = "custom", split: str = "custom", ridge_alpha: float = 1e-1, shrink_alpha: float | None = None, parent_model: GamModel | None = None) -> GamModel`
  - `nested_cv_gam(observations: Sequence[GamObservation], config: GamFitConfig, *, protocol_id: str = "custom", split: str = "custom", parent_model: GamModel | None = None) -> NestedCvGamResult`
  - `normalize_gam_protocol_id(protocol: ProtocolConfig | str) -> str` and `normalize_gam_split(split: str) -> str` (maps `"ab_ag"` -> `"ab_bind"` so benchmark split `"ab_ag"` and shipped GAM split `"ab_bind"` align seamlessly)
  - `save_gam_artifact(model: GamModel, path: Path) -> Path`
  - `load_gam_artifact(protocol_id: str, split: str = "ab_bind", *, gam_dir: Path | None = None) -> GamModel | None`
  - `load_gam_from_path(path: Path) -> GamModel`

- [ ] **Step 1: Write failing tests in `tests/scoring/test_gam.py`**

Add tests pinning:
1. `test_spline_gam_fits_nonlinear_terms_clamps_extreme_steric_outliers_and_drops_constant_features`: generates synthetic nonlinear data (`y = 0.8 * fa_ljatr + 0.3 * np.tanh(fa_ljrep) - 0.5 * fa_elec`, plus a zero-variance `lk_ball_bridge = 0.0` column and a 2-unique-value binary `hbond_sc` column), fits `GamModel`, asserts `R^2 > 0.95` on held-out in-range points, asserts `predict_one({"fa_ljatr": 0.0, "fa_ljrep": 500.0, ...}) == predict_one({"fa_ljatr": 0.0, "fa_ljrep": 5000.0, ...})` (strict tail-clamping), and asserts zero-variance term never produces NaN/singular error.
2. `test_monotone_increasing_spline_enforces_nondecreasing_curve_over_domain`: fits noisy non-monotone synthetic observations with `monotone_increasing_terms=("fa_ljrep",)` and asserts evaluated 1D curve $s_{\text{fa\_ljrep}}(x)$ is monotonically non-decreasing across a 200-point grid covering `[clamp_min, clamp_max]` (`np.diff(vals).min() >= -1e-6`).
3. `test_hierarchical_shrinkage_pulls_small_target_toward_parent_model`: fits `parent = fit_gam(large_skempi_obs, ...)` then fits `child_weak = fit_gam(small_ab_obs, ..., shrink_alpha=1e-4, parent_model=parent)` and `child_strong = fit_gam(small_ab_obs, ..., shrink_alpha=1e4, parent_model=parent)`; asserts `child_strong` predictions stay much closer (`MAE < 1e-2`) to `parent` predictions than `child_weak` while sharing parent knots.
4. `test_group_kfold_and_nested_cv_zero_cluster_leakage_and_small_cluster_clamp`: builds observations across 6 clusters of uneven sizes, asserts every outer fold from `group_kfold_indices` has strictly disjoint train/test `cluster_id` sets and covers every observation exactly once; runs `nested_cv_gam` and asserts finite `oof_predictions` of shape `(N,)`, `outer_folds` clamped gracefully when `n_clusters < config.outer_folds`, and `ValidationError` when `< 2` unique clusters exist.
5. `test_gam_json_artifact_roundtrip_registry_lookup_and_protocol_id_normalization`: saves a `GamModel` atomically via `save_gam_artifact`, reloads via `load_gam_from_path` and `load_gam_artifact("D-gbn2", "ab_bind", gam_dir=tmp_path)`, asserts bit-exact `predict_one` parity and `apply_to_results` populates `DdGResult.ddg_gam` without mutating `ddg_raw`; verifies `normalize_gam_protocol_id` maps presets/configs (`"openmm_md"` -> `"A-gbn2"`, `"tmol_fastrelax"` -> `"C-pre"`, `OpenMMMdFastRelaxConfig(OpenMMMdConfig(solvent="tip3pfb"))` -> `"D-tip3p"`, `TmolBackrubConfig(sampler="mala")` -> `"B-mala"`, etc.) and missing artifact returns `None`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `/home/bryanbriney/git/boundry/.venv/bin/python -m pytest tests/scoring/test_gam.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'boundry.scoring.gam'`.

- [ ] **Step 3: Implement `src/boundry/scoring/gam.py`, `src/boundry/data/gam/.gitkeep`, and update `pyproject.toml`**

- **Natural cubic spline basis (pure `numpy` `float64`):**
  - Clamp `u = np.clip(x, clamp_min, clamp_max)` where `clamp_min, clamp_max` are empirical quantiles (`clamp_quantiles`, falling back to `(min, max)` if equal).
  - Deduplicate interior/boundary knots at evenly spaced quantiles within `[clamp_min, clamp_max]`: if `len(knots) >= 3`, use Hastie–Tibshirani–Friedman ESL Eq. 5.4 natural cubic spline basis ($K - 1$ columns: $N_1(u) = u$, $N_{j+1}(u) = d_j(u) - d_{K-1}(u)$ with $d_j(u) = ((u - k_j)_+^3 - (u - k_K)_+^3) / (k_K - k_j)$); if `len(knots) == 2`, use 1 linear column $N_1(u) = u$; if `< 2` unique values, omit/zero the feature (`coef = ()`).
  - Center each basis column by its training mean (`basis_means`) so intercept $\beta_0$ is cleanly identified.
- **Regularized fit & hierarchical shrinkage:**
  - Construct penalty Hessian $H = \frac{1}{n} B^\top B + \lambda_{\text{ridge}} I$ (or $+ \lambda_{\text{shrink}} I$ when `parent_model` is provided, with RHS $\frac{1}{n} B^\top (y - \bar{y}) + \lambda_{\text{shrink}} \theta_{\text{parent}}$ over shared parent knots/basis, plus intercept shrinkage toward `parent_model.intercept` weighted by $\frac{\lambda_{\text{shrink}}}{1 + \lambda_{\text{shrink}}}$ or free mean centering when `parent_model is None`).
  - When `monotone_increasing_terms` is non-empty, build derivative constraint matrix $G$ (`G @ theta >= 0`) evaluating analytic basis derivatives $N'(g)$ on 32 evenly spaced points per knot interval across each constrained feature; if unconstrained $\theta_{\text{unc}} = H^{-1} r$ satisfies $\min(G \theta_{\text{unc}}) \ge -10^{-9}$, return $\theta_{\text{unc}}$, else solve the strongly convex dual QP $\min_{\mu \ge 0} \frac{1}{2} \mu^\top (G H^{-1} G^\top) \mu + \mu^\top (G \theta_{\text{unc}})$ via FISTA with Lipschitz step size $1 / \|G H^{-1} G^\top\|_2$ and recover $\theta^* = \theta_{\text{unc}} + H^{-1} G^\top \mu^*$.
- **Nested CV (`nested_cv_gam`):**
  - `group_kfold_indices`: sort clusters deterministically by `(-size, cluster_id)` and greedily assign each cluster to the fold with fewest observations so folds are balanced and zero `cluster_id` splits across folds. Clamp effective `outer_folds = min(config.outer_folds, n_clusters)` (raise `ValidationError` if `n_clusters < 2`).
  - Inner CV selects `(ridge_alpha, shrink_alpha)` minimizing inner out-of-fold RMSE across `ridge_grid` (and `shrink_grid` if `parent_model` is given, else `[None]`).
- **Artifacts & `pyproject.toml`:**
  - `save_gam_artifact` writes UTF-8 JSON atomically (`tempfile.mkstemp` + `fsync` + `os.replace`) with `allow_nan=False`.
  - `load_gam_artifact` normalizes `split` via `normalize_gam_split` (`"ab_ag"` -> `"ab_bind"`) and searches `gam_dir / protocol_id / f"{norm_split}.json"` when `gam_dir` is given, otherwise `importlib.resources.files("boundry.data.gam")`.
  - Add `"src/boundry/data/gam/**/*.json"` to `[tool.hatch.build] artifacts` in `pyproject.toml`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `/home/bryanbriney/git/boundry/.venv/bin/python -m pytest tests/scoring/test_gam.py -v`
Expected: PASS (all 5 tests pass).

- [ ] **Step 5: Commit**

```bash
git add src/boundry/scoring/gam.py src/boundry/data/gam/.gitkeep pyproject.toml tests/scoring/test_gam.py
git commit -m "feat(gam): add per-protocol beta2016 1D-spline GAM, nested CV, and JSON registry"
```

---

### Task 2: SKEMPI v2 / AB-Bind / ZEMu Dataset Loader, Curation, Deduplication, Homology Clustering & Diagnostic Stratifications

**Files:**
- Create: `src/boundry/benchmarks/__init__.py`
- Create: `src/boundry/benchmarks/skempi.py`
- Test: `tests/benchmarks/test_skempi.py`

**Interfaces:**
- Consumes: `AA_1TO3`, `Mutation`, `MutationSet`, `ResidueId`, `parse_mutation_set` (`boundry.core.types`), `ValidationError` (`boundry.core.errors`)
- Produces:
  - `BenchmarkSplit = Literal["ab_ag", "ab_bind_homology", "zemu", "skempi_all"]`
  - `BenchmarkEntry` (frozen dataclass): `entry_id: str`, `pdb_id: str`, `structure_path: Path`, `paratope_chains: tuple[str, ...]`, `antigen_chains: tuple[str, ...]`, `mutation_set: MutationSet`, `ddg_exp: float`, `temperature_kelvin: float`, `replicate_count: int`, `replicate_std: float`, `is_censored: bool`, `censor_direction: Literal["gt", "lt"] | None`, `cluster_id: str`, `source_dataset: Literal["skempi_v2", "ab_bind", "zemu"]`, `is_antibody: bool`, `is_homology_model: bool`, `delta_sidechain_volume_a3: float`, `is_single_point: bool`, `is_multi_point: bool`, `is_small_to_large: bool`, `is_affinity_improving: bool`
  - `resolve_benchmark_data_dir(data_dir: Path | str | None = None) -> Path`
  - `parse_skempi_mutation(token: str) -> Mutation` and `parse_skempi_mutation_set(raw: str) -> MutationSet`
  - `compute_delta_sidechain_volume(mutation_set: MutationSet) -> float`
  - `load_benchmark_entries(data_dir: Path | str | None = None, split: BenchmarkSplit = "ab_ag", *, include_censored: bool = False) -> list[BenchmarkEntry]`
  - `fetch_benchmark_data(data_dir: Path | str, *, skempi_csv_url: str = ..., skempi_pdbs_url: str = ..., zemu_csv_url: str | None = None, ab_bind_csv_url: str | None = None, timeout_seconds: float = 120.0) -> dict[str, Path]`

- [ ] **Step 1: Write failing tests in `tests/benchmarks/test_skempi.py`**

Add tests pinning:
1. `test_parse_skempi_mutation_preserves_case_sensitive_insertion_codes_and_multimutants`: parses `"YB50W"`, `"RA100aA,HB100AW"` (preserving lowercase `"a"` vs uppercase `"A"` insertion codes), negative resseqs, and boundry format `"B:Y50W"`; rejects malformed tokens with `ValidationError`.
2. `test_load_skempi_temperature_ddg_replicate_mean_and_censored_exclusion`: builds a fixture `skempi_v2.csv` (`;`-delimited) + PDB files containing replicate measurements for one mutation (two uncensored rows + one censored `Affinity_mut (M) = ">1e-4"` row) and a `"298(assumed)"` temperature entry; asserts `ddg_exp` equals the arithmetic mean of the two uncensored $R T \ln(K_{d,\text{mut}} / K_{d,\text{wt}})$ values (with `replicate_count == 2`, unaffected by the censored row), and `include_censored=True` surfaces censored entries flagged `is_censored=True, censor_direction="gt"`.
3. `test_load_ab_ag_deduplicates_ab_bind_separates_homology_and_orients_antibody_chains`: builds fixture `skempi_v2.csv` (including an `AB/AG` complex where antibody chains are Partner 2: `1ABC_X_HL` with `Protein 2` describing Fab/antibody, plus a non-antibody complex) and `ab_bind.csv` (one overlapping crystal mutation, one unique crystal mutation, one `hm_1XYZ` homology-model mutation); asserts `split="ab_ag"` includes SKEMPI `AB/AG` + unique AB-Bind crystal (deduplicating overlap), sets `paratope_chains` to the antibody partner, excludes `hm_1XYZ`, and `split="ab_bind_homology"` returns only `hm_1XYZ` with `is_homology_model=True`.
4. `test_transitive_hold_out_proteins_union_find_clustering_and_stratifications`: builds 3 complexes where A lists B in `Hold_out_proteins` and B lists C (transitive chain A–B–C) plus unrelated complex D; asserts A, B, and C share one canonical `cluster_id` distinct from D's `cluster_id`, and verifies `delta_sidechain_volume_a3`, `is_small_to_large` (`A->W` True, `W->A` False), `is_single_point`/`is_multi_point`, and `is_affinity_improving` (`ddg_exp <= -1.0`).
5. `test_resolve_data_dir_env_fallback_zemu_split_and_fetch_path_traversal_guard`: verifies `BOUNDRY_BENCHMARK_DATA` env resolution, missing `data_dir`/`zemu.csv` raises `ValidationError(error_code="BENCHMARK_DATA_MISSING")`, valid `zemu.csv` loads the `zemu` split cleanly, and `fetch_benchmark_data` atomically downloads mocked CSV/tgz while rejecting malicious `../escape.pdb` tar members with `ValidationError`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `/home/bryanbriney/git/boundry/.venv/bin/python -m pytest tests/benchmarks/test_skempi.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'boundry.benchmarks'`.

- [ ] **Step 3: Implement `src/boundry/benchmarks/__init__.py` and `src/boundry/benchmarks/skempi.py`**

- **Mutation & temperature parsing:**
  - Regex `^([A-Za-z])([A-Za-z0-9])(-?\d+)([A-Za-z]?)([A-Za-z])$` for SKEMPI tokens (`WT`, `chain`, `resseq`, `icode` preserving exact case, `MUT`), delegating `:`-containing tokens to `parse_mutation_set`.
  - Temperature parser extracts leading float from SKEMPI `Temperature` column (e.g. `"298(assumed)"` -> `298.0`), defaulting to `298.15`.
  - $R = 1.98720425864083 \times 10^{-3}\text{ kcal mol}^{-1}\text{ K}^{-1}$; detect censored prefix `>` or `<` on `Affinity_mut (M)` / `Affinity_wt (M)` before `float()` parsing (`>` on mut or `<` on wt -> `censor_direction="gt"`; `<` on mut or `>` on wt -> `censor_direction="lt"`). Exclude censored rows before replicate aggregation unless `include_censored=True` (in which case censored-only groups emit with `is_censored=True`).
- **Partner orientation & AB-Bind curation:**
  - Parse `#Pdb` (`<pdb>_<p1>_<p2>`) into `pdb_id`, `p1_chains = tuple(p1)`, `p2_chains = tuple(p2)`. For `AB/AG` entries (`Hold_out_type` containing `"AB/AG"` or source `"ab_bind"`), orient `paratope_chains` to the partner matching antibody metadata keywords (`antibody`, `fab`, `fv`, `scfv`, `vhh`, `nanobody`, `igg`, `heavy`, `light`, or chains `H`/`L` when unambiguous), defaulting to `p1_chains`.
  - Deduplicate AB-Bind against SKEMPI v2 by `(pdb_id.upper(), canonical_mutation_key)` (sorted `(chain, resseq, icode, wt_block, mut_block)` tuple). Detect homology models via `pdb_id.lower().startswith("hm_")` or explicit `is_homology_model` column.
- **Transitive union-find `cluster_id`:**
  - Normalize every PDB ID token in `Hold_out_proteins` (comma/semicolon-separated `#Pdb` or 4-char PDB tokens), union each complex's `pdb_id` with every referenced `Hold_out_proteins` PDB ID, and assign each connected component a deterministic canonical `cluster_id = f"cluster_{min_pdb_id}"`.
- **Side-chain volumes & safe fetching:**
  - Include standard Zamyatnin/Chothia 20-AA residue volumes ($\text{\AA}^3$, e.g. `GLY=60.1`, `ALA=88.6`, ..., `TRP=227.8`) for `compute_delta_sidechain_volume`.
  - `fetch_benchmark_data` downloads via `urllib.request.urlopen` to temp files + `os.replace`, extracts `.tgz`/`.tar.gz` PDB archives into `data_dir / "pdbs"` only after verifying every tar member resolves strictly inside `pdbs_dir` (no `..`, no absolute paths, no symlinks).

- [ ] **Step 4: Run tests to verify they pass**

Run: `/home/bryanbriney/git/boundry/.venv/bin/python -m pytest tests/benchmarks/test_skempi.py -v`
Expected: PASS (all 5 tests pass).

- [ ] **Step 5: Commit**

```bash
git add src/boundry/benchmarks/__init__.py src/boundry/benchmarks/skempi.py tests/benchmarks/test_skempi.py
git commit -m "feat(benchmarks): add SKEMPI v2, AB-Bind, and ZEMu curated loader and homology clustering"
```

---

### Task 3: Leaderboard Metrics, Diagnostic Stratifications & Pareto Frontier Evaluator

**Files:**
- Create: `src/boundry/benchmarks/metrics.py`
- Test: `tests/benchmarks/test_metrics.py`

**Interfaces:**
- Consumes: `BenchmarkEntry` (`boundry.benchmarks.skempi`)
- Produces:
  - `ComplexTiming(complex_key: str, num_mutations: int, phase1_seconds: float, phase2_seconds: float, cache_hit: bool = False)`
  - `SplitMetrics` (frozen dataclass): `num_mutations: int`, `num_complexes: int`, `num_evaluated_complexes: int`, `per_complex_mean_pearson_r: float | None`, `per_complex_mean_spearman_rho: float | None`, `global_pearson_r: float | None`, `global_spearman_rho: float | None`, `mae: float | None`, `rmse: float | None`, `stabilizing_auroc: float | None`, `precision_at_top_10pct: float | None`
  - `ThroughputMetrics` (frozen dataclass): `num_complexes: int`, `num_mutations: int`, `total_phase1_seconds: float`, `total_phase2_seconds: float`, `cold_seconds_per_mutation: float`, `warm_100_seconds_per_mutation: float`, `warm_1000_seconds_per_mutation: float`
  - `ProtocolLeaderboardRow` (frozen dataclass): `protocol_label: str`, `num_frames: int`, `scoring_head: Literal["raw", "gam_interface", "gam_interface_stability"]`, `split: str`, `overall: SplitMetrics`, `stratified: dict[str, SplitMetrics]`, `throughput: ThroughputMetrics`, `on_pareto_frontier: bool = False`
  - `pearson_r(x: Sequence[float], y: Sequence[float]) -> float | None`
  - `spearman_rho(x: Sequence[float], y: Sequence[float]) -> float | None`
  - `stabilizing_auroc(ddg_exp: Sequence[float], ddg_pred: Sequence[float], *, threshold_kcal: float = -1.0) -> float | None`
  - `precision_at_top_k_fraction(ddg_exp: Sequence[float], ddg_pred: Sequence[float], *, top_fraction: float = 0.10, threshold_kcal: float = -1.0) -> float | None`
  - `evaluate_predictions(entries: Sequence[BenchmarkEntry], predicted_ddg: Sequence[float], *, min_complex_mutations: int = 3, stabilizing_threshold_kcal: float = -1.0) -> SplitMetrics`
  - `evaluate_stratified_predictions(entries: Sequence[BenchmarkEntry], predicted_ddg: Sequence[float], *, min_complex_mutations: int = 3, stabilizing_threshold_kcal: float = -1.0) -> dict[str, SplitMetrics]`
  - `summarize_throughput(timings: Sequence[ComplexTiming]) -> ThroughputMetrics`
  - `compute_pareto_frontier(rows: Sequence[ProtocolLeaderboardRow]) -> list[ProtocolLeaderboardRow]`

- [ ] **Step 1: Write failing tests in `tests/benchmarks/test_metrics.py`**

Add tests pinning:
1. `test_pearson_spearman_midranks_and_constant_vector_safety`: verifies exact Pearson $r$, Spearman $\rho$ with tied ranks against analytical values, and returns `None` (never `NaN`) for length `< 2` or zero-variance inputs.
2. `test_stabilizing_auroc_tied_scores_and_precision_at_top_10pct`: verifies perfect separation (`AUROC == 1.0`, lower predicted $\Delta\Delta G$ ranks stabilizing mutations first), inverted separation (`AUROC == 0.0`), tied-score exact `0.5` Mann-Whitney credit, `None` when all labels share one class, and exact `Precision@Top-10%` (`k = max(1, ceil(0.10 * N))`).
3. `test_per_complex_mean_metrics_and_diagnostic_stratifications`: constructs a 3-complex synthetic benchmark (Complex 1: 4 mutations, $r = 1.0$; Complex 2: 4 mutations, $r = 0.0$; Complex 3: 2 mutations below `min_complex_mutations=3`) mixing single/multi-point, small-to-large, censored, and stabilizing entries; asserts `per_complex_mean_pearson_r == 0.5`, `num_evaluated_complexes == 2`, censored rows excluded from continuous metrics, and `evaluate_stratified_predictions` emits `"overall"`, `"single_point"`, `"multi_point"`, `"small_to_large"`, `"affinity_improving"`.
4. `test_throughput_amortization_and_pareto_frontier_dominance`: verifies `cold_seconds_per_mutation`, `warm_100_seconds_per_mutation` (`mean_phase1 / 100 + mean_phase2_per_mut`), and `warm_1000_seconds_per_mutation`; constructs 4 protocol rows where 2 lie on the Pareto frontier (`higher per_complex_mean_pearson_r`, `lower warm_100_seconds_per_mutation`) and 2 are dominated (one strictly worse on both axes, one with `None` correlation), asserting exact frontier membership and `on_pareto_frontier` flagging.

- [ ] **Step 2: Run tests to verify they fail**

Run: `/home/bryanbriney/git/boundry/.venv/bin/python -m pytest tests/benchmarks/test_metrics.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'boundry.benchmarks.metrics'`.

- [ ] **Step 3: Implement `src/boundry/benchmarks/metrics.py`**

- Implement pure-`numpy` `float64` average-rank helper `_average_ranks(arr)` for exact tie-aware Spearman $\rho$ and Mann-Whitney U AUROC (scoring `-ddg_pred` against binary label `ddg_exp <= threshold_kcal`).
- Group non-censored finite `(ddg_exp, ddg_pred)` pairs by `(entry.pdb_id, entry.paratope_chains, entry.antigen_chains)` for per-complex Pearson $r$ and Spearman $\rho$; compute unweighted arithmetic mean across complexes with `count >= min_complex_mutations` and non-`None` correlation.
- `summarize_throughput`: for each `ComplexTiming`, compute per-complex Phase-1 mean (`mean_p1`) and total Phase-2 / total mutations (`p2_per_mut`); `cold = (total_p1 + total_p2) / total_muts`, `warm_100 = mean_p1 / 100.0 + p2_per_mut`, `warm_1000 = mean_p1 / 1000.0 + p2_per_mut`.
- `compute_pareto_frontier`: filter rows with non-`None` `overall.per_complex_mean_pearson_r`, sort by `(throughput.warm_100_seconds_per_mutation, -overall.per_complex_mean_pearson_r)`, sweep maintaining running best `r` to select strictly non-dominated rows.

- [ ] **Step 4: Run tests to verify they pass**

Run: `/home/bryanbriney/git/boundry/.venv/bin/python -m pytest tests/benchmarks/test_metrics.py -v`
Expected: PASS (all 4 tests pass).

- [ ] **Step 5: Commit**

```bash
git add src/boundry/benchmarks/metrics.py tests/benchmarks/test_metrics.py
git commit -m "feat(benchmarks): add per-complex metrics, stratifications, throughput, and Pareto evaluator"
```

---

### Task 4: Stateless Sharded Head-to-Head Benchmark Runner, Atomic Checkpointing, `per_site_shell` Parity & Leaderboard/GAM Aggregator

**Files:**
- Create: `src/boundry/benchmarks/runner.py`
- Modify: `src/boundry/benchmarks/__init__.py`
- Test: `tests/benchmarks/test_runner.py`

**Interfaces:**
- Consumes: `BenchmarkEntry`, `BenchmarkSplit`, `load_benchmark_entries` (`boundry.benchmarks.skempi`), `ComplexTiming`, `ProtocolLeaderboardRow`, `compute_pareto_frontier`, `evaluate_stratified_predictions`, `summarize_throughput` (`boundry.benchmarks.metrics`), `GamFitConfig`, `GamObservation`, `GamModel`, `load_gam_artifact`, `nested_cv_gam`, `normalize_gam_protocol_id`, `save_gam_artifact` (`boundry.scoring.gam`), `EnsembleCache` (`boundry.core.cache`), `ComplexSpec`, `HetatmPolicy` (`boundry.core.types`), `ProtocolConfig`, `TmolBackrubConfig`, `parse_protocol_config` (`boundry.ensembles.base`), `Phase2Config`, `score_phase2_ensemble` (`boundry.scoring.phase2`), `group_mutations_by_shell` (`boundry.scoring.shell`), `_detect_runtime_or_raise`, `_extract_heavy_coords_and_blocks`, `_generate_from_prepared`, `_merge_phase2_config`, `_require_tmol_runtime` (`boundry.workflows.score`), `prepare_complex` (`boundry.core.prep`)
- Produces:
  - `BenchmarkRunConfig(data_dir: Path | str | None, output_dir: Path | str, split: BenchmarkSplit = "ab_ag", protocols: tuple[ProtocolConfig | str, ...] = ("C-pre",), num_frames_list: tuple[int, ...] = (35,), cache_dir: Path | str | None = None, shard_index: int = 0, num_shards: int = 1, per_site_shell: bool = False, hetatm_policy: HetatmPolicy = HetatmPolicy.WARN_AND_STRIP, allow_interface_breaks: bool = False, on_complex_error: Literal["record", "raise"] = "record", resume: bool = True, max_min_iter: int = 200, seed: int = 0, device: str | torch.device | None = None)`
  - `BenchmarkShardPreflight(split: str, total_complexes: int, shard_complexes: int, shard_mutations: int, protocols: tuple[str, ...], num_frames_list: tuple[int, ...], shard_index: int, num_shards: int)`
  - `BenchmarkShardSummary(output_dir: Path, shard_index: int, num_shards: int, completed_checkpoints: int, skipped_checkpoints: int, failed_complexes: int, checkpoint_paths: tuple[Path, ...])`
  - `BenchmarkSummaryReport(rows: tuple[ProtocolLeaderboardRow, ...], pareto_rows: tuple[ProtocolLeaderboardRow, ...], leaderboard_md_path: Path, leaderboard_csv_path: Path, predictions_csv_path: Path, summary_json_path: Path, exported_gam_paths: tuple[Path, ...])`
  - `check_benchmark_shard(config: BenchmarkRunConfig) -> BenchmarkShardPreflight`
  - `run_benchmark_shard(config: BenchmarkRunConfig) -> BenchmarkShardSummary`
  - `summarize_benchmark_runs(runs_dir: Path | str, output_dir: Path | str, *, fit_gam_models: bool = True, export_gam_dir: Path | str | None = None, parent_gam_dir: Path | str | None = None, gam_config: GamFitConfig | None = None, min_complex_mutations: int = 3) -> BenchmarkSummaryReport`

- [ ] **Step 1: Write failing tests in `tests/benchmarks/test_runner.py`**

Add tests pinning:
1. `test_complex_level_sharding_partitions_all_complexes_without_splitting_any_complex`: creates a 4-complex fixture dataset, runs `check_benchmark_shard` for `(shard_index=0, num_shards=2)` and `(1, 2)`, asserts the two shards partition all 4 complexes disjointly with every mutation of each complex staying on a single shard, and validates invalid `shard_index >= num_shards` raises `ValidationError`.
2. `test_run_benchmark_shard_atomic_checkpoint_resume_ignores_tmp_and_records_errors`: runs `run_benchmark_shard` on a 2-complex mini fixture (1 valid mini PDB + 1 deliberately malformed PDB) with `protocols=("single_frame", "C-pre")`, `num_frames_list=(1,)`, `max_min_iter=5`, `on_complex_error="record"`, `device="cpu"`, seeding a leftover `.tmp` file in `checkpoints/`; asserts valid checkpoints write atomically, `.tmp` is ignored, failed complex is recorded in `errors.jsonl` without aborting the shard, and a second `run_benchmark_shard(..., resume=True)` skips all completed checkpoints (`skipped_checkpoints == 2`, `completed_checkpoints == 0`).
3. `test_per_site_shell_mode_passes_8a_shell_as_active_region_to_protocol_b`: runs `run_benchmark_shard` with `protocols=(TmolBackrubConfig(num_frames=1, num_steps=4, settle_max_iter=5, seed=0),)`, `num_frames_list=(1,)`, `per_site_shell=True`, spying on `_generate_from_prepared`; asserts `active_region` passed to `_generate_from_prepared` equals each unique 8.0 Å mutation shell (`frozenset[int]`) rather than `None` (12.0 Å complex-level interface).
4. `test_summarize_benchmark_runs_produces_raw_and_nested_cv_gam_leaderboards_and_exports_artifacts`: creates multi-shard checkpoint files across 6 synthetic complex clusters for two protocols (`C-pre` and `D-gbn2`), runs `summarize_benchmark_runs(..., fit_gam_models=True, export_gam_dir=tmp_gam_dir)` (and a second call passing `parent_gam_dir=tmp_gam_dir` for hierarchical shrinkage); asserts `leaderboard.md`, `leaderboard.csv`, `predictions.csv`, `summary.json`, and `{export_gam_dir}/{protocol_id}/{split}.json` are written atomically, include raw + `gam_interface` + `gam_interface_stability` rows, flag the Pareto frontier, and exported GAM JSON reloads cleanly via `load_gam_artifact`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `/home/bryanbriney/git/boundry/.venv/bin/python -m pytest tests/benchmarks/test_runner.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'boundry.benchmarks.runner'`.

- [ ] **Step 3: Implement `src/boundry/benchmarks/runner.py` and re-export in `src/boundry/benchmarks/__init__.py`**

- **Deterministic complex grouping & sharding:**
  - Group loaded `BenchmarkEntry` objects by `complex_key = f"{entry.pdb_id}_{''.join(entry.paratope_chains)}_{''.join(entry.antigen_chains)}"`.
  - Sort unique `complex_key`s lexicographically and select `[k for idx, k in enumerate(sorted_keys) if idx % num_shards == shard_index]`.
- **Per-`(protocol_label, num_frames, complex_key)` execution & atomic checkpointing:**
  - Checkpoint filename: `output_dir / "checkpoints" / f"{safe_protocol}__n{n_frames}__{safe_complex_key}.json"`, ignoring any `*.tmp` files during scan/resume.
  - When `per_site_shell=True` and protocol is `TmolBackrubConfig`: group complex mutations via `group_mutations_by_shell` (8.0 Å), run `_generate_from_prepared(..., active_region=shell_group.shell_indices, cache=cache)` per unique shell, and score that shell's mutations via `score_phase2_ensemble` (summing `phase1_seconds` and `phase2_seconds` across shells).
  - Otherwise: generate/load WT complex ensemble once via `_generate_from_prepared(..., active_region=None, cache=cache)` and score all mutations of that complex in one `score_phase2_ensemble` call.
  - Checkpoint JSON stores `schema_version`, `split`, `protocol_label`, `protocol_id`, `num_frames`, `complex_key`, `phase1_seconds`, `phase2_seconds`, `cache_hit`, `per_site_shell`, and per-entry records (`entry_id`, `pdb_id`, `paratope_chains`, `antigen_chains`, `cluster_id`, `ddg_exp`, `is_censored`, `is_single_point`, `is_multi_point`, `is_small_to_large`, `is_affinity_improving`, `ddg_raw`, `ddg_stability_raw`, `ddg_std`, `ddg_sem`, `ddg_median`, `per_term_interface_deltas`, `per_term_stability_deltas`).
  - Wrap complex prep/scoring in `try/except BoundryError` (and `OSError`/`ValueError` on corrupt PDBs): when `on_complex_error == "record"`, append JSON line to `output_dir / f"errors_shard_{shard_index}.jsonl"` and continue; when `"raise"`, re-raise.
- **Aggregator (`summarize_benchmark_runs`):**
  - Read all non-`.tmp` `*.json` checkpoints under `runs_dir / "checkpoints"` (or `runs_dir` directly), group by `(protocol_label, num_frames, split)`.
  - For each group: compute `raw` `ProtocolLeaderboardRow` (using `ddg_raw`), and when `fit_gam_models=True` and `>= 2` non-censored clusters exist, run `nested_cv_gam` for both `feature_set="interface_only"` (`gam_interface`) and `feature_set="interface_plus_stability"` (`gam_interface_stability`), optionally loading `parent_model` from `parent_gam_dir` (`load_gam_artifact(protocol_id, "skempi_all", gam_dir=parent_gam_dir)`) for hierarchical L2 shrinkage!
  - Mark Pareto frontier rows via `compute_pareto_frontier`, export fitted final `interface_only` GAM artifacts atomically into `export_gam_dir / protocol_id / f"{normalize_gam_split(split)}.json"` when requested, and atomically write `leaderboard.md`, `leaderboard.csv`, `predictions.csv`, and `summary.json`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `/home/bryanbriney/git/boundry/.venv/bin/python -m pytest tests/benchmarks/test_runner.py -v`
Expected: PASS (all 4 tests pass).

- [ ] **Step 5: Commit**

```bash
git add src/boundry/benchmarks/runner.py src/boundry/benchmarks/__init__.py tests/benchmarks/test_runner.py
git commit -m "feat(benchmarks): add stateless sharded benchmark runner, checkpoints, and GAM leaderboard aggregator"
```

---

### Task 5: Workflow GAM Wiring, `boundry benchmark` CLI Subcommands, `boundry manual benchmarks` & End-to-End Integration

**Files:**
- Modify: `src/boundry/workflows/score.py`
- Modify: `src/boundry/cli.py`
- Modify: `src/boundry/manual.py`
- Modify: `src/boundry/__init__.py`
- Create: `src/boundry/data/manual/benchmarks.md`
- Modify: `src/boundry/data/manual/overview.md`
- Modify: `src/boundry/data/manual/cli.md`
- Modify: `src/boundry/data/manual/schemas.md`
- Test: `tests/workflows/test_gam_integration.py`
- Test: `tests/test_cli_m3.py`

**Interfaces:**
- Consumes: `GamModel`, `load_gam_artifact`, `load_gam_from_path`, `normalize_gam_protocol_id` (`boundry.scoring.gam`), `fetch_benchmark_data`, `BenchmarkRunConfig`, `check_benchmark_shard`, `run_benchmark_shard`, `summarize_benchmark_runs` (`boundry.benchmarks`)
- Produces:
  - Updated `score_mutations(..., gam: GamModel | Path | str | None = "auto", gam_split: str = "ab_bind")`
  - CLI options on `boundry score`: `--gam TEXT` (default `"auto"`, accepts `"auto"`, `"none"`, or path to JSON artifact), `--gam-split TEXT` (default `"ab_bind"`)
  - CLI subcommand group `boundry benchmark`:
    - `boundry benchmark fetch-data --data-dir PATH [--json]`
    - `boundry benchmark run --data-dir PATH --output-dir PATH [--split ab_ag|ab_bind_homology|zemu|skempi_all] [--protocols C-pre] [--num-frames 35] [--cache-dir PATH] [--shard-index 0] [--num-shards 1] [--per-site-shell] [--hetatm-policy warn_and_strip] [--allow-interface-breaks] [--max-min-iter 200] [--seed 0] [--device ...] [--check] [--json]`
    - `boundry benchmark summarize --runs-dir PATH --output-dir PATH [--fit-gam/--no-fit-gam] [--export-gam-dir PATH] [--parent-gam-dir PATH] [--json]`
  - `AVAILABLE_TOPICS = ("overview", "cli", "protocols", "benchmarks", "schemas")` and `boundry manual benchmarks`
  - Public re-exports in `src/boundry/__init__.py` (`GamFitConfig`, `GamModel`, `load_gam_artifact`, `BenchmarkRunConfig`, `run_benchmark_shard`, `summarize_benchmark_runs`)

- [ ] **Step 1: Write failing tests in `tests/workflows/test_gam_integration.py` and `tests/test_cli_m3.py`**

Add tests pinning:
1. `test_score_mutations_gam_auto_missing_warns_once_and_preserves_none`: calls `score_mutations(..., protocol="single_frame", gam="auto", device="cpu")` with `caplog` / `warnings`; asserts `ddg_gam is None`, exactly ONE missing-GAM warning logged, and calling with `gam="none"` or `gam=None` emits zero warnings.
2. `test_score_mutations_applies_explicit_gam_model_and_json_path`: saves a fitted `GamModel` JSON file and passes both the `GamModel` object and its `Path` to `score_mutations(..., gam=...)`; asserts `res.ddg_gam` is populated and matches `model.predict_one(res.per_term_interface_deltas, res.per_term_stability_deltas)`, while a nonexistent path raises `ValidationError`.
3. `test_cli_score_gam_missing_warning_routes_to_stderr_keeping_json_stdout_valid`: invokes `boundry score ... --protocol single_frame --gam auto --device cpu --json` via `CliRunner` / subprocess; asserts `exit_code == 0`, `json.loads(stdout)` succeeds with `ddg_gam is None`, and warning text appears only on `stderr` (never in `stdout`).
4. `test_cli_benchmark_check_run_summarize_and_manual_benchmarks`: verifies `boundry manual benchmarks` exits `0` with plain ANSI-free Markdown; verifies `boundry benchmark run --data-dir ... --output-dir ... --protocols single_frame --num-frames 1 --max-min-iter 5 --shard-index 0 --num-shards 1 --check --json` runs preflight without invoking `tmol`; runs `boundry benchmark run` + `boundry benchmark summarize --no-fit-gam --json` end-to-end on CPU fixture data and verifies exit `0`, valid JSON stdout, and generated `leaderboard.md` / `leaderboard.csv`; verifies missing `--data-dir` exits `3` (`BENCHMARK_DATA_MISSING`).

- [ ] **Step 2: Run tests to verify they fail**

Run: `/home/bryanbriney/git/boundry/.venv/bin/python -m pytest tests/workflows/test_gam_integration.py tests/test_cli_m3.py -v`
Expected: FAIL with unexpected `gam` kwarg, missing `benchmark` CLI subcommand, and unknown manual topic `"benchmarks"`.

- [ ] **Step 3: Implement workflow, CLI, manual, and re-export updates**

- In `src/boundry/workflows/score.py`:
  - Resolve `gam` parameter (`"none"` / `None` -> skip; `GamModel` -> use directly; `"auto"` -> `load_gam_artifact(normalize_gam_protocol_id(proto_cfg), gam_split)` and if `None`, emit one `logging.getLogger("boundry.scoring.gam").warning(...)` message; `Path` / other `str` -> `load_gam_from_path(Path(gam))`, raising `ValidationError` if missing or malformed).
  - Apply resolved `GamModel.apply_to_results(results)` before returning from `score_mutations`. Ensure existing M1/M2 tests remain 100% green and `gam="auto"` never changes `ddg_raw`.
- In `src/boundry/cli.py`:
  - Ensure `logging` configures a `StreamHandler(sys.stderr)` for `"boundry"` warnings so `stdout` stays strictly reserved for JSON / Markdown / tables.
  - Add `--gam` and `--gam-split` options to `score`.
  - Mount `benchmark_app = typer.Typer(help="Head-to-head SKEMPI v2 / AB-Bind / ZEMu benchmark workflows.")` as `app.add_typer(benchmark_app, name="benchmark")` implementing `fetch-data`, `run`, and `summarize` with structured JSON errors and deterministic exit codes (`0`/`2`/`3`/`4`).
- In `src/boundry/manual.py` and `src/boundry/data/manual/`:
  - Add `"benchmarks"` to `AVAILABLE_TOPICS`.
  - Write `src/boundry/data/manual/benchmarks.md` documenting dataset staging (`--data-dir` / `BOUNDRY_BENCHMARK_DATA`), `fetch-data`, stateless sharding (`--shard-index` / `--num-shards`), `per-site-shell`, GAM calibration (`--fit-gam`, hierarchical shrinkage, `--gam`), and leaderboard outputs in clean ANSI-free Markdown.
  - Update `overview.md`, `cli.md`, and `schemas.md` to reflect `boundry benchmark`, `--gam`, and `boundry manual benchmarks`.
- In `src/boundry/__init__.py`: export M3 public symbols (`GamFitConfig`, `GamModel`, `load_gam_artifact`, `BenchmarkRunConfig`, `run_benchmark_shard`, `summarize_benchmark_runs`).

- [ ] **Step 4: Run full test suite and linter to verify**

Run:
- `/home/bryanbriney/git/boundry/.venv/bin/python -m pytest tests -v` (all M1 + M2 + M3 tests pass, exit `0`)
- `/home/bryanbriney/git/boundry/.venv/bin/ruff check src tests` (`All checks passed!`, exit `0`)
- `/home/bryanbriney/git/boundry/.venv/bin/boundry manual benchmarks` (clean plain Markdown, exit `0`)

- [ ] **Step 5: Commit**

```bash
git add src/boundry/workflows/score.py src/boundry/cli.py src/boundry/manual.py src/boundry/__init__.py src/boundry/data/manual/ tests/workflows/test_gam_integration.py tests/test_cli_m3.py
git commit -m "feat(m3): wire GAM calibration into score workflow, add benchmark CLI and manual"
```
