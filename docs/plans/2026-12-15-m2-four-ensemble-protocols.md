# Boundry M2 (Four Ensemble Protocols A–D & `EnsembleCache`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement all four Phase-1 conformational ensemble protocols (`openmm_md`, `tmol_backrub`, `tmol_fastrelax` [`C-pre`/`C-post`], and `openmm_md_fastrelax`) plus content-addressed on-disk `EnsembleCache` behind one unified `EnsembleGenerator` + `Phase2Config` API and agent-first `typer` CLI.

**Architecture:** Milestone 2 decouples Phase-1 wild-type backbone ensemble generation from Milestone 1's shared `tmol` `beta2016` Phase-2 engine. Protocols A, B, `C-pre`, and D share the same complex-level 12.0 Å interface active-region definition and content-addressed `EnsembleCache` (Protocols A and D share identical Phase-1 cache keys so MD never runs twice); Protocol D and `C-post` plug directly into Milestone 1's `score_phase2_ensemble` via `fa_rep_ramp` and shell-only `perturbation_sigma_angstrom`, preserving 19× WT shell amortization and exact `0.0` exterior drift.

**Tech Stack:** Python >= 3.12, PyTorch >= 2.11, `tmol` (`beta2016` / `PoseStack`), `openmm >= 8.1` + `pdbfixer` (optional `[md]` extra, lazy-imported for Protocols A & D only), `biotite >= 1.0`, `numpy >= 2.0`, `typer >= 0.12`, `pytest >= 8.0`.

**Spec:** `docs/technical-design.md`

---

## Global Constraints

- Python `>= 3.12`, PyTorch `>= 2.11`, strictly permissive dependencies (MIT / BSD-3-Clause / LGPL only).
- Chemical-block generality & lossless antibody numbering: preserve `(chain, resseq, icode)` and explicit `CovalentLink` records (disulfides + future glycans) through every ensemble generator and `EnsembleCache` round-trip; never hardcode `0..19` amino-acid lookup tables inside structure, cache, active-region, or `PoseStack` code.
- Optional MD boundary: `openmm` and `pdbfixer` MUST remain strictly optional (`[md]` extra) and lazy-imported only in `boundry/ensembles/openmm_md.py`; Protocols B and C must import and run with zero `openmm` dependency, while requesting Protocols A or D without OpenMM raises `RuntimeEnvironmentError` (`exit_code=4`).
- Strict exterior isolation:
  - Phase 1 (`tmol_backrub`, `C-pre`): zero coordinate drift outside the 12.0 Å active region (`max_abs_exterior_drift == 0.0`).
  - Phase 2 (all protocols, including Protocol D and `C-post` ramped `FastRelax`): zero coordinate drift outside the 8.0 Å mutation shell (`max_abs_exterior_drift == 0.0`), with $C_\alpha$–$C_\alpha$ restraints anchored to pre-Phase-2 frame coordinates and strictly excluded from final `float64` bound/unbound scoring.
- Content-addressed atomic cache: `EnsembleCache` keys by `sha256(canonical_structure_bytes, protocol_config_json, active_region_indices)`, writes atomically via temp-file + `os.replace`, and loads tensors with `allow_pickle=False`.
- Single-GPU per process, scheduler-agnostic, agent-first CLI: explicit `--cache-dir` / `--protocol` flags, zero hidden `$HOME` dependencies, strict `stdout`/`stderr` separation, and deterministic exit codes (`0`/`2`/`3`/`4`).

## Review Focus

1. **Per-frame `HIS` $\leftrightarrow$ `HIS_D` tautomer variation in multi-frame `C-pre` ensembles:** Repacking inside Phase-1 `C-pre` can choose `HIS` in one frame and `HIS_D` in another; `score_phase2_ensemble` and `EnsembleCache` must accept and round-trip per-frame same-`name3` tautomer block types without failing topology validation or corrupting heavy-atom/exterior masks (pinned in Tasks 1, 2 & 4).
2. **OpenMM explicit-solvent (`tip3pfb`) periodic boundary chain splitting:** OpenMM wraps molecules independently across PBC box edges, which can teleport the antigen chain across the periodic box relative to the paratope; `OpenMMMdGenerator` must re-image antigen chains onto the nearest periodic image of the paratope before extracting frames and settling in `tmol` (pinned in Task 5).
3. **Protocol A and Protocol D sharing identical Phase-1 `EnsembleCache` entries (and safe concurrent/corrupt-cache handling):** Running Protocol D (`openmm_md_fastrelax`) after Protocol A (`openmm_md`) with the same `md_config` and `cache_dir` must hit the cached MD ensemble without re-running OpenMM, and partial temp files must never produce false hits (pinned in Tasks 2 & 5).
4. **CPU-only `tmol` wheel (`tmol.has_cuda() == False`) on a CUDA host and out-of-range `cuda:<idx>`:** `detect_runtime` must report `has_tmol_cuda` and reject out-of-range GPU indices with `RuntimeError` (not `AssertionError`), and `score_mutations` / CLI must exit with `RuntimeEnvironmentError` (`exit_code=4`) and a `tmol[cu12]`/`tmol[cu13]` hint when CUDA is requested without `tmol` CUDA ops (pinned in Task 1).
5. **Backrub chain-break, proline N-pivot, and Chothia insertion-code safety:** `TmolBackrubGenerator` must never propose segments spanning `chain_break_after_indices`, ending on a proline N-pivot, or moving exterior atoms, and must preserve pivot $C_\alpha$ positions and peptide bond geometry across arbitrary Chothia insertion codes (pinned in Task 3).

---

## File Structure Map

| File | Responsibility |
| :--- | :--- |
| `src/boundry/core/runtime.py` | Add `has_tmol_cuda: bool` and `0 <= index < device_count()` guard in `detect_runtime` |
| `src/boundry/scoring/phase2.py` | Public `settle_pose_stack`, `chem_db`-fallback `_PARAM_DB` registry across `.to(device)`, per-frame same-`name3` tautomer support, `fa_rep_ramp` + `perturbation_sigma_angstrom` in `Phase2Config` |
| `src/boundry/ensembles/base.py`, `src/boundry/ensembles/__init__.py` | `ProtocolName`, frozen protocol config dataclasses, `parse_protocol_config`, `resolve_interface_active_region`, `EnsembleResult`, `EnsembleGenerator` protocol |
| `src/boundry/core/cache.py` | Content-addressed `EnsembleCache` (SHA-256 keying, `allow_pickle=False` `.npz` + `.meta.json`, atomic `os.replace`, bit-exact `PoseStack` restoration) |
| `src/boundry/ensembles/tmol_backrub.py` | Protocol B (`TmolBackrubGenerator`): batched GPU Rodrigues Backrub + side-chain $\chi$ Metropolis MC and `sampler="mala"` autograd ablation |
| `src/boundry/ensembles/tmol_fastrelax.py` | Protocol C (`TmolFastRelaxGenerator`): `C-pre` perturbed 4-stage active-region `FastRelax` and `C-post` per-variant shell `FastRelax` |
| `src/boundry/ensembles/openmm_md.py` | Protocols A & D (`OpenMMMdGenerator`, `OpenMMMdFastRelaxGenerator`): lazy OpenMM/PDBFixer `gbn2` & `tip3pfb` restrained MD, PBC re-imaging, `HID`/`HIE`/`CYX` mapping, `tmol` settle |
| `src/boundry/workflows/score.py`, `src/boundry/__init__.py` | `generate_ensemble`, protocol & `cache_dir` dispatch in `score_mutations` / `check_mutations`, public re-exports |
| `src/boundry/cli.py`, `src/boundry/manual.py`, `src/boundry/data/manual/*.md` | `boundry manual protocols`, `--protocol`/`--num-frames`/`--cache-dir`/`--seed` CLI options on `boundry score` |

---

### Task 1: Runtime `tmol` CUDA Guard, Shared `settle_pose_stack`, Per-Frame Tautomer Support & Ramped `FastRelax` in Phase 2

**Files:**
- Modify: `src/boundry/core/runtime.py`
- Modify: `src/boundry/scoring/phase2.py`
- Modify: `src/boundry/workflows/score.py`
- Test: `tests/core/test_runtime.py`
- Test: `tests/scoring/test_phase2.py`

**Interfaces:**
- Consumes: `PreparedComplex` (`boundry.core.prep`), `CaPairRestraints` (`boundry.scoring.restraints`), `tmol.ScoreType.fa_ljrep`, `tmol.has_cuda()`
- Produces:
  - `RuntimeInfo(..., has_tmol_cuda: bool)` (serialized in `to_dict()`)
  - `Phase2Config(..., fa_rep_ramp: tuple[float, ...] = (1.0,), perturbation_sigma_angstrom: float = 0.0)`
  - `settle_pose_stack(prepared: PreparedComplex, coords: torch.Tensor, config: Phase2Config, device: torch.device) -> Any`
  - Updated `score_phase2_ensemble` supporting per-frame same-`name3` tautomers, `fa_rep_ramp`, and `perturbation_sigma_angstrom`

- [ ] **Step 1: Write failing tests in `tests/core/test_runtime.py` and `tests/scoring/test_phase2.py`**

Add tests pinning:
1. `test_detect_runtime_reports_has_tmol_cuda_and_rejects_out_of_range_cuda_index`: asserts `"has_tmol_cuda"` in `detect_runtime("cpu").to_dict()`, and with mocked `torch.cuda.is_available() -> True` + `device_count() -> 1`, `detect_runtime("cuda:3")` raises `RuntimeError` (not `AssertionError`).
2. `test_settle_pose_stack_handles_single_and_multiframe_coords`: calls `settle_pose_stack(prepared, coords_2d, cfg, cpu)` and `settle_pose_stack(prepared, coords_3d_2frames, cfg, cpu)`, asserting finite energies, `n_poses == 1` and `2`, and preserved topology.
3. `test_phase2_fa_rep_ramp_and_perturbation_zero_exterior_drift`: runs `score_phase2_ensemble` with `Phase2Config(max_min_iter=15, fa_rep_ramp=(0.02, 0.25, 0.55, 1.0), perturbation_sigma_angstrom=0.15, seed=7)` on an `N=2` pose stack for `H:A3A` and `H:A3W`, asserting `stats.max_abs_exterior_drift == 0.0`, `stats.wt_shell_evaluations == 1`, finite `ddg_raw`, original `sfxn.get_weight(ScoreType.fa_ljrep)` restored, and `Phase2Config(fa_rep_ramp=(0.2, 0.5))` (not ending at `1.0`) raises `ValueError`.
4. `test_phase2_supports_per_frame_histidine_tautomer_variation`: constructs a 2-frame `PoseStack` where one frame has `HIS` and the other has `HIS_D` at the same residue position, and asserts `score_phase2_ensemble` succeeds with `max_abs_exterior_drift == 0.0` and finite `ddg_raw`.
5. `test_score_mutations_raises_runtime_error_when_cuda_requested_without_tmol_cuda`: monkeypatches `detect_runtime` to return `has_cuda=True, has_tmol=True, has_tmol_cuda=False` on `cuda:0` and asserts `score_mutations` raises `RuntimeEnvironmentError` (`exit_code == 4`, hint mentions `tmol[cu`).

- [ ] **Step 2: Run tests to verify they fail**

Run: `/home/bryanbriney/git/boundry/.venv/bin/python -m pytest tests/core/test_runtime.py tests/scoring/test_phase2.py -v`
Expected: FAIL with missing `has_tmol_cuda`, `ImportError` on `settle_pose_stack`, unexpected `fa_rep_ramp` kwarg, and strict `block_type_ind64` mismatch.

- [ ] **Step 3: Implement updates in `src/boundry/core/runtime.py`, `src/boundry/scoring/phase2.py`, and `src/boundry/workflows/score.py`**

- In `src/boundry/core/runtime.py`: add `has_tmol_cuda: bool = False` (or required field in `RuntimeInfo`, updated across existing callers/mocks) to `RuntimeInfo` and `to_dict()`, set via safe `tmol.has_cuda()` probe when `has_tmol` is `True`; in `detect_runtime`, validate `0 <= index < torch.cuda.device_count()` before `get_device_properties`, raising `RuntimeError` if out of range (and update existing mocked-CUDA unit tests such as `test_detect_runtime_cuda_mocked` in `tests/core/test_runtime.py` to mock `torch.cuda.device_count` -> `1`).
- In `src/boundry/scoring/phase2.py`:
  - Add secondary `_PARAM_DB_BY_CHEMDB_ID` weakref fallback in `_register_param_db` / lookup so `PoseStack.to(device)` preserves ligand-extended `ParameterDatabase`.
  - Extract public `settle_pose_stack(prepared, coords, config, device)` supporting `[A, 3]` and `[N, A, 3]` coordinates with per-frame `CaPairRestraints` (`frame_indices = torch.arange(n_poses, device=device)`).
  - Add `fa_rep_ramp: tuple[float, ...] = (1.0,)` (coerced to tuple of finite floats in `(0.0, 1.0]`, non-empty, final entry `abs(ramp[-1] - 1.0) <= 1e-6`) and `perturbation_sigma_angstrom: float = 0.0` (finite `>= 0.0`) to `Phase2Config`.
  - In `_validate_inputs`, verify multi-frame consistency by comparing `name3` per block across frames (rather than raw `block_type_ind64`), and handle per-frame `is_heavy` / exterior-atom indexing in `score_phase2_ensemble` and `_compute_exterior_drift` when `block_type_ind64` varies by tautomer across frames.
  - In `_evaluate_branch_chunks`: if `config.perturbation_sigma_angstrom > 0.0`, add deterministic per-frame (`seed + frame_idx`) Gaussian coordinate noise strictly on `shell_block_mask` real atoms before packing; loop `stage_idx, frac in enumerate(config.fa_rep_ramp)` with `try/finally` restoring `ScoreType.fa_ljrep` weight to `fa_rep_start`, mutating on `stage_idx == 0` and repacking (`chunk_mut_sets=[None]*batch_size`) on `stage_idx > 0`, using `stage_seed = config.seed + stage_idx * 10_007`, and anchoring `CaPairRestraints` to the unperturbed `ensemble_pose_stack`.
- In `src/boundry/workflows/score.py`: replace private `_settle_initial_pose_stack` body with a thin delegation to `settle_pose_stack` (keeping `_settle_initial_pose_stack` as an alias if existing tests patch it), and raise `RuntimeEnvironmentError` (`exit_code=4`) if `runtime.device.type == "cuda"` and `not runtime.has_tmol_cuda`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `/home/bryanbriney/git/boundry/.venv/bin/python -m pytest tests/core/test_runtime.py tests/scoring/test_phase2.py tests/workflows/test_score_m1.py tests/test_cli_m1.py -v`
Expected: PASS (all existing M1 + new Task 1 tests pass).

- [ ] **Step 5: Commit**

```bash
git add src/boundry/core/runtime.py src/boundry/scoring/phase2.py src/boundry/workflows/score.py tests/core/test_runtime.py tests/scoring/test_phase2.py
git commit -m "feat(phase2): add settle_pose_stack, fa_rep_ramp, tautomer support, and tmol CUDA guard"
```

---

### Task 2: Content-Addressed `EnsembleCache` & Unified Protocol Configs / 12.0 Å Active-Region Resolver

**Files:**
- Create: `src/boundry/ensembles/__init__.py`
- Create: `src/boundry/ensembles/base.py`
- Create: `src/boundry/core/cache.py`
- Test: `tests/ensembles/test_base_and_active_region.py`
- Test: `tests/core/test_cache.py`

**Interfaces:**
- Consumes: `PreparedComplex` (`boundry.core.prep`), `ResidueId` (`boundry.core.types`), `Phase2Config`, `build_pose_stack_from_prepared` (`boundry.scoring.phase2`)
- Produces:
  - `ProtocolName(StrEnum)`: `SINGLE_FRAME`, `OPENMM_MD`, `TMOL_BACKRUB`, `TMOL_FASTRELAX`, `OPENMM_MD_FASTRELAX`
  - Frozen config dataclasses with `.to_dict() -> dict[str, Any]` and `.cache_config_dict() -> dict[str, Any]`: `SingleFrameConfig`, `OpenMMMdConfig`, `TmolBackrubConfig`, `TmolFastRelaxConfig`, `OpenMMMdFastRelaxConfig`, type alias `ProtocolConfig`
  - `parse_protocol_config(spec: ProtocolConfig | str, *, num_frames: int | None = None, seed: int | None = None) -> ProtocolConfig`
  - `resolve_interface_active_region(prepared: PreparedComplex, radius_angstrom: float = 12.0, explicit_residues: Sequence[ResidueId] | None = None) -> frozenset[int]`
  - `EnsembleResult(pose_stack: Any, frame_energies: tuple[float, ...], active_region_indices: frozenset[int], cache_key: str | None, cache_hit: bool, phase2_override: dict[str, Any])`
  - `EnsembleGenerator` (`typing.Protocol`) with `generate(prepared: PreparedComplex, device: torch.device, *, active_region: frozenset[int] | None = None, cache: EnsembleCache | None = None) -> EnsembleResult`
  - `EnsembleCache(cache_dir: Path)` with `compute_key(prepared, cache_config_dict, active_region_indices) -> str`, `get(key, prepared, device) -> tuple[Any, tuple[float, ...]] | None`, `put(key, prepared, pose_stack, frame_energies, metadata) -> Path`

- [ ] **Step 1: Write failing tests in `tests/ensembles/test_base_and_active_region.py` and `tests/core/test_cache.py`**

Pin:
1. `test_parse_protocol_config_presets_and_validation`: verifies all aliases (`single_frame`, `openmm_md`, `A-gbn2`, `A-tip3p`, `tmol_backrub`, `B-35k`, `B-short`, `B-mala`, `tmol_fastrelax`, `C-pre`, `C-post`, `openmm_md_fastrelax`, `D-gbn2`, `D-tip3p`), `num_frames`/`seed` overrides, and `ValidationError` on unknown protocol string; verifies `OpenMMMdFastRelaxConfig(md_config=cfg).cache_config_dict() == cfg.cache_config_dict()`.
2. `test_resolve_interface_active_region_12a_and_explicit_residues`: verifies `12.0 Å` heavy-atom cross-partner contact selection (including non-polymer `NAG` blocks when `HetatmPolicy.PRESERVE`), exact cutoff behavior under large coordinate offset, and `explicit_residues` lookup (raising `ResidueNotFoundError` on missing residue).
3. `test_ensemble_cache_roundtrip_bit_exact_and_tautomer_safe`: stores a multi-frame `PoseStack` (including a frame with `HIS_D` vs `HIS`) via `EnsembleCache.put`, reloads via `EnsembleCache.get`, asserts `torch.equal(loaded.coords, orig.coords)`, `torch.equal(loaded.block_type_ind64, orig.block_type_ind64)`, identical `beta2016` energies (`< 1e-6`), and atomic write hygiene (no leftover `.tmp` files).
4. `test_ensemble_cache_key_invariance_and_invalidation`: asserts identical SHA-256 keys across repeated calls and across Protocol A (`A-gbn2`) vs Protocol D (`D-gbn2`), and distinct keys when coordinates, `active_region_indices`, `seed`, or `solvent` change; verifies missing `.meta.json` or corrupted `.npz` returns `None` (cache miss) safely without raising pickle errors.

- [ ] **Step 2: Run tests to verify they fail**

Run: `/home/bryanbriney/git/boundry/.venv/bin/python -m pytest tests/ensembles/test_base_and_active_region.py tests/core/test_cache.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'boundry.ensembles'` / `'boundry.core.cache'`.

- [ ] **Step 3: Implement `src/boundry/ensembles/base.py`, `src/boundry/ensembles/__init__.py`, and `src/boundry/core/cache.py`**

- In `src/boundry/ensembles/base.py`: define `ProtocolName`, all 5 frozen validated config dataclasses (matching exact defaults in `docs/technical-design.md` §4), `parse_protocol_config`, `resolve_interface_active_region` (using `torch.cdist(..., compute_mode="donot_use_mm_for_euclid_dist")` in `float64` across paratope vs antigen heavy atoms), `EnsembleResult`, and `EnsembleGenerator`.
- In `src/boundry/core/cache.py`: implement `EnsembleCache`:
  - `compute_key` hashes `cache_version="v1"`, canonical structure bytes (`atom_array.coord` rounded/raw `float32` bytes + `residue_ids` + `block_types` + `covalent_links` + `paratope_block_indices` + `antigen_block_indices`), `json.dumps(cache_config_dict, sort_keys=True, separators=(",", ":"))`, and sorted `active_region_indices`.
  - `put` writes `<key>.<pid>.<uuid>.tmp.npz` (`np.savez` with `coords`, `block_coord_offset`, `block_type_ind`, `frame_energies`) and atomically `os.replace`s to `<key>.tensors.npz`, then writes `<key>.<pid>.<uuid>.tmp.json` (`active_block_type_names`, `residue_ids`, `block_types`, `num_frames`, `metadata`) and atomically `os.replace`s to `<key>.meta.json`.
  - `get` reads `.meta.json`, validates `residue_ids` and `block_types` against `prepared`, loads `.tensors.npz` with `np.load(..., allow_pickle=False)`, builds a 1-pose base `PoseStack` via `build_pose_stack_from_prepared`, broadcasts to `N`, remaps `block_type_ind` via `active_block_type_names` into `base_ps.packed_block_types`, and constructs `PoseStack` on `device`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `/home/bryanbriney/git/boundry/.venv/bin/python -m pytest tests/ensembles/test_base_and_active_region.py tests/core/test_cache.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/boundry/ensembles/__init__.py src/boundry/ensembles/base.py src/boundry/core/cache.py tests/ensembles/test_base_and_active_region.py tests/core/test_cache.py
git commit -m "feat(ensembles): add unified protocol configs, 12A active region, and atomic EnsembleCache"
```

---

### Task 3: Protocol B — `tmol_backrub` (`B-35k`, `B-short`, Active-Region-Scaled MC & `B-mala`)

**Files:**
- Create: `src/boundry/ensembles/tmol_backrub.py`
- Test: `tests/ensembles/test_tmol_backrub.py`

**Interfaces:**
- Consumes: `PreparedComplex`, `TmolBackrubConfig`, `EnsembleResult`, `resolve_interface_active_region`, `EnsembleCache`, `settle_pose_stack`, `CaPairRestraints`
- Produces:
  - `BackrubSegment(start_block: int, end_block: int, ca_i_atom: int, ca_j_atom: int, moved_atom_mask: torch.Tensor, angle_std_rad: float)`
  - `enumerate_backrub_segments(prepared: PreparedComplex, pose_stack: Any, active_region: frozenset[int], *, min_sep: int = 2, max_sep: int = 12) -> list[BackrubSegment]`
  - `rotate_around_axes(coords: torch.Tensor, origins: torch.Tensor, axes: torch.Tensor, angles_rad: torch.Tensor, atom_mask: torch.Tensor) -> torch.Tensor`
  - `TmolBackrubGenerator(config: TmolBackrubConfig)` implementing `EnsembleGenerator`

- [ ] **Step 1: Write failing tests in `tests/ensembles/test_tmol_backrub.py`**

Pin:
1. `test_enumerate_backrub_segments_respects_chain_breaks_proline_and_icodes`: builds structures with a polymer chain break, a proline at candidate pivot `j`, and Chothia insertion codes (`H:100, H:100A, H:100B, H:101`), verifying no segment crosses `chain_break_after_indices`, no segment has `PRO` at `end_block`, and contiguous insertion-code segments are included.
2. `test_rodrigues_rotation_preserves_pivots_and_internal_distances`: rotates a segment by `15°` and verifies `CA(i)` and `CA(j)` move by `< 1e-6 Å`, exterior atoms move by exact `0.0`, and pairwise intra-segment distances are preserved to `< 1e-5 Å`.
3. `test_tmol_backrub_mc_reproducible_diverse_and_zero_exterior_drift`: runs `TmolBackrubGenerator(TmolBackrubConfig(num_frames=4, num_steps=40, settle_max_iter=20, seed=42))` twice on `mini_interface_pdb` with a restricted `active_region`, asserting: bit-exact reproducibility across runs, `max_abs_exterior_drift == 0.0` outside `active_region`, non-zero inter-frame coordinate diversity inside `active_region`, finite `frame_energies`, and `EnsembleCache` hit on second call.
4. `test_tmol_backrub_mala_finite_diverse_and_zero_exterior_drift`: runs `TmolBackrubGenerator(TmolBackrubConfig(num_frames=3, sampler="mala", num_steps=15, settle_max_iter=20, seed=11))`, asserting `0.0` exterior drift, finite `frame_energies`, non-zero active-region motion, and deterministic output.

- [ ] **Step 2: Run test to verify it fails**

Run: `/home/bryanbriney/git/boundry/.venv/bin/python -m pytest tests/ensembles/test_tmol_backrub.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'boundry.ensembles.tmol_backrub'`.

- [ ] **Step 3: Implement `src/boundry/ensembles/tmol_backrub.py`**

- Precompute `BackrubSegment`s: intra-chain contiguous polymer blocks `(i, j)` (`min_sep <= j - i <= max_sep`, at least one block in `active_region`, no index in `range(i, j)` in `prepared.chain_break_after_indices`, `block_types[j] != "PRO"`, all blocks polymer with `CA`); `moved_atom_mask` covers all atoms in blocks `i+1..j-1` plus `{C, O}` of block `i` and `{N, H}` of block `j` (leaving `CA(i)` and `CA(j)` fixed), with length-scaled `angle_std_rad = math.radians(11.0 / math.sqrt(j - i))`.
- Precompute rotatable side-chain `chi` bond moves on active-region polymer blocks (excluding `GLY`, `ALA`, `PRO`, and any block in `prepared.covalent_links`) using `bt.torsion_to_uaids["chi*"]` `(b, c)` bond atoms and BFS downstream atom masks over `bt.intra_block_bonds`.
- Implement vectorized `rotate_around_axes` using Rodrigues' formula in `float32` on `[N, A, 3]` with `torch.where(atom_mask.unsqueeze(-1), rotated, coords)` so unselected atoms never suffer floating-point drift.
- In `sampler="mc"`: settle WT via `settle_pose_stack`, broadcast to `N`, render `beta2016` `wpsm` with `movable_blocks=active_coord_mask, include_frozen_energy=False`, and run `num_steps` lockstep Metropolis iterations (`kbt=1.2`, 75% Backrub / 25% side-chain `chi` Gaussian kick or rotamer jump, restoring rejected rows via `torch.where(accept[:, None, None], proposed, current)`).
- In `sampler="mala"`: evaluate `beta2016` + `CaPairRestraints` (anchored to settled WT) energy & active-only `autograd` gradient `g_curr`, propose `x' = x - tau * g_curr + sqrt(2 * tau * kbt) * xi` strictly on `active_coord_mask`, evaluate `E_prop, g_prop`, and apply exact Metropolis-Hastings acceptance with `log_q_rev - log_q_fwd`.

- [ ] **Step 4: Run test to verify it passes**

Run: `/home/bryanbriney/git/boundry/.venv/bin/python -m pytest tests/ensembles/test_tmol_backrub.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/boundry/ensembles/tmol_backrub.py tests/ensembles/test_tmol_backrub.py
git commit -m "feat(ensembles): implement Protocol B batched tmol Backrub MC and MALA generator"
```

---

### Task 4: Protocol C — `tmol_fastrelax` (`C-pre` Amortized WT Ensemble & `C-post` Post-Mutation Local `FastRelax`)

**Files:**
- Create: `src/boundry/ensembles/tmol_fastrelax.py`
- Test: `tests/ensembles/test_tmol_fastrelax.py`

**Interfaces:**
- Consumes: `PreparedComplex`, `TmolFastRelaxConfig`, `EnsembleResult`, `resolve_interface_active_region`, `EnsembleCache`, `Phase2Config`, `settle_pose_stack`, `_pack_poses_deterministically`, `_RestrainedCartesianSfxnNetwork`, `CaPairRestraints`
- Produces:
  - `TmolFastRelaxGenerator(config: TmolFastRelaxConfig)` implementing `EnsembleGenerator`

- [ ] **Step 1: Write failing tests in `tests/ensembles/test_tmol_fastrelax.py`**

Pin:
1. `test_c_pre_generates_diverse_ensemble_with_zero_exterior_drift_and_cache_hit`: runs `TmolFastRelaxGenerator(TmolFastRelaxConfig(mode="pre", num_frames=4, max_min_iter=15, settle_max_iter=15, seed=3))` on `mini_interface_pdb` with a restricted `active_region`, asserting: `n_poses == 4`, `0.0` drift outside `active_region`, non-zero inter-frame diversity inside `active_region`, `phase2_override == {}`, `EnsembleCache` warm hit on repeat, and full compatibility with `score_phase2_ensemble`.
2. `test_c_post_returns_settled_replicas_and_phase2_override`: runs `TmolFastRelaxGenerator(TmolFastRelaxConfig(mode="post", num_frames=3, perturbation_sigma_angstrom=0.20, fa_rep_ramp=(0.02, 0.25, 0.55, 1.0), settle_max_iter=15, seed=5))`, asserts `phase2_override["fa_rep_ramp"] == (0.02, 0.25, 0.55, 1.0)` and `phase2_override["perturbation_sigma_angstrom"] == 0.20`, then scores `H:A3A` and bulky `H:A3W` through `score_phase2_ensemble` with those overrides, verifying `wt_shell_evaluations == 1`, `max_abs_exterior_drift == 0.0`, and finite `ddg_raw` with non-zero inter-frame variance (`ddg_std > 0` or `len(per_frame_ddg) == 3`).
3. `test_c_pre_reproducible_for_same_seed`: verifies two runs with identical seed produce identical coordinates and energies (`max abs diff < 1e-5`).

- [ ] **Step 2: Run test to verify it fails**

Run: `/home/bryanbriney/git/boundry/.venv/bin/python -m pytest tests/ensembles/test_tmol_fastrelax.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'boundry.ensembles.tmol_fastrelax'`.

- [ ] **Step 3: Implement `src/boundry/ensembles/tmol_fastrelax.py`**

- Settle WT once via `settle_pose_stack` and broadcast to `N` replicas (`PoseStackBuilder.from_poses([settled_1] * N, device=device)`).
- For `mode="pre"` (`C-pre`): check `EnsembleCache` first; on miss, apply deterministic per-frame (`seed + frame_idx`) Gaussian kicks (`sigma = config.perturbation_sigma_angstrom`) strictly to real atoms inside `active_region`, build `CaPairRestraints` anchored to the unperturbed `settled_1` coordinates, and run the 4-stage `config.fa_rep_ramp` (`0.02 -> 0.25 -> 0.55 -> 1.0`) active-region repacking (`_pack_poses_deterministically`) + shell-masked `_RestrainedCartesianSfxnNetwork` L-BFGS (`try/finally` restoring `ScoreType.fa_ljrep`), evaluate final full-weight `frame_energies`, store in `EnsembleCache`, and return `EnsembleResult(..., phase2_override={})`.
- For `mode="post"` (`C-post`): check/store the settled `N`-replica WT `PoseStack` via `EnsembleCache` and return `EnsembleResult(..., phase2_override={"fa_rep_ramp": config.fa_rep_ramp, "perturbation_sigma_angstrom": config.perturbation_sigma_angstrom, "max_min_iter": config.max_min_iter})`.

- [ ] **Step 4: Run test to verify it passes**

Run: `/home/bryanbriney/git/boundry/.venv/bin/python -m pytest tests/ensembles/test_tmol_fastrelax.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/boundry/ensembles/tmol_fastrelax.py tests/ensembles/test_tmol_fastrelax.py
git commit -m "feat(ensembles): implement Protocol C tmol FastRelax (C-pre and C-post) generator"
```

---

### Task 5: Protocols A & D — `openmm_md` (`gbn2` & `tip3pfb`) and `openmm_md_fastrelax` Hybrid

**Files:**
- Create: `src/boundry/ensembles/openmm_md.py`
- Test: `tests/ensembles/test_openmm_md.py`

**Interfaces:**
- Consumes: `PreparedComplex`, `OpenMMMdConfig`, `OpenMMMdFastRelaxConfig`, `EnsembleResult`, `resolve_interface_active_region`, `EnsembleCache`, `settle_pose_stack`, `RuntimeEnvironmentError`
- Produces:
  - `OpenMMMdGenerator(config: OpenMMMdConfig)` implementing `EnsembleGenerator`
  - `OpenMMMdFastRelaxGenerator(config: OpenMMMdFastRelaxConfig)` implementing `EnsembleGenerator` (shares Phase-1 `EnsembleCache` key with `OpenMMMdGenerator` and returns `phase2_override={"fa_rep_ramp": config.fa_rep_ramp}`)

- [ ] **Step 1: Install optional `[md]` dependencies into `.venv` for local CPU verification**

Run: `uv pip install --python /home/bryanbriney/git/boundry/.venv/bin/python openmm pdbfixer`
Expected: `openmm` and `pdbfixer` installed into `.venv`; `pyproject.toml` keeps them strictly in `[project.optional-dependencies] md`.

- [ ] **Step 2: Write failing tests in `tests/ensembles/test_openmm_md.py`**

Pin:
1. `test_openmm_md_missing_dependency_raises_runtime_environment_error`: monkeypatches OpenMM lazy import to fail and asserts `OpenMMMdGenerator().generate(...)` raises `RuntimeEnvironmentError` (`exit_code == 4`, hint mentions `boundry[md]`).
2. `test_openmm_md_gbn2_cpu_micro_md_and_tmol_settle`: runs `OpenMMMdGenerator(OpenMMMdConfig(solvent="gbn2", num_frames=2, equilibration_steps=10, production_steps=20, settle_max_iter=10, seed=0))` on `mini_interface_pdb` on CPU, asserting `n_poses == 2`, finite `frame_energies`, non-zero backbone motion in active region, and clean scoring via `score_phase2_ensemble`.
3. `test_openmm_md_tip3pfb_pbc_reimaging_keeps_partners_together`: runs `OpenMMMdGenerator(OpenMMMdConfig(solvent="tip3pfb", num_frames=2, equilibration_steps=5, production_steps=10, settle_max_iter=10, seed=0))` on `mini_interface_pdb` on CPU and asserts inter-partner minimum heavy-atom distance stays `< 8.0 Å` in every extracted frame (confirming periodic boundary re-imaging prevents chains from splitting across periodic box copies), plus direct unit test of `_reimage_complex_coords` shifting an antigen chain by one box vector back into contact.
4. `test_openmm_md_histidine_tautomer_and_disulfide_roundtrip`: runs `gbn2` micro-MD on a small peptide containing `HIS` and a disulfide pair, verifying `HID`/`HIE`/`HIP` and `CYX` round-trip cleanly into `tmol` `PoseStack` without block-count or topology errors.
5. `test_protocol_d_reuses_protocol_a_cache_and_sets_fa_rep_ramp`: runs Protocol A (`OpenMMMdGenerator`) with `cache=EnsembleCache(tmp_path)`, then Protocol D (`OpenMMMdFastRelaxGenerator`) with the same `md_config` and `cache`, monkeypatching the OpenMM simulation step to fail if called a second time; asserts `res_d.cache_hit is True`, `res_d.cache_key == res_a.cache_key`, and `res_d.phase2_override["fa_rep_ramp"] == (0.02, 0.25, 0.55, 1.0)`.

- [ ] **Step 3: Run test to verify it fails**

Run: `/home/bryanbriney/git/boundry/.venv/bin/python -m pytest tests/ensembles/test_openmm_md.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'boundry.ensembles.openmm_md'`.

- [ ] **Step 4: Implement `src/boundry/ensembles/openmm_md.py`**

- Lazy-import `openmm`, `openmm.app`, `openmm.unit`, and `pdbfixer` inside `_import_openmm()` (raising `RuntimeEnvironmentError` with `hint="Install OpenMM extras via: pip install 'boundry[md]'"`).
- Prepare topology from `prepared` by writing a temporary PDB via `prepared.numbering_map.write_pdb(...)`, loading into `PDBFixer`, clearing `fixer.missingResidues = {}` (never synthesize missing internal loops), calling `fixer.findMissingAtoms()` + `fixer.addMissingAtoms()` (rebuilding missing heavy atoms on existing residues only), and adding pH 7.0 hydrogens via `Modeller.addHydrogens(forcefield, pH=7.0)`.
- Apply flat-bottom harmonic restraints (`k = config.restraint_k_kcal_mol_a2` kcal/mol/Å², `r0 = config.restraint_flat_bottom_angstrom` Å) via `CustomExternalForce` on backbone `N, CA, C, O` atoms outside `active_region` (using `periodicdistance` for `tip3pfb` and Euclidean distance for `gbn2`), plus tight harmonic restraints (`k = 10.0`, `r0 = 0.0`) on the 3 polymer residues flanking every `prepared.chain_break_after_indices`.
- Implement `gbn2` (`amber14-all.xml`, `implicit/gbn2.xml`, 2 fs `LangevinMiddleIntegrator`, 300 K, 1.0 ps⁻¹) and `tip3pfb` (`amber14-all.xml`, `amber14/tip3pfb.xml`, `addSolvent(padding=1.0*nm, ionicStrength=0.15*molar)`, PME, `hydrogenMass=1.5*amu`, `HBonds`, 4 fs step, NVT + `MonteCarloBarostat` NPT equilibration). Choose OpenMM `CUDA` platform when `device.type == "cuda"` (passing `DeviceIndex=str(device.index)` and `Precision="mixed"`), else `CPU`.
- Implement `_reimage_complex_coords(solute_coords_nm, box_vectors_nm, paratope_atom_mask, chain_atom_groups)`: wrap each non-paratope chain's centroid into the minimum-image periodic copy closest to the paratope centroid using the simulation box vectors before converting to Å.
- Map extracted solute coordinates losslessly back to `prepared.numbering_map` order, normalize `HIP` (drop `HD1` -> neutral `HIS`), map OpenMM `HID`/`HIE`/`CYX` atom layouts into `Biotite` `AtomArrayStack`, build and settle all `N` frames in `tmol` `beta2016` via `settle_pose_stack`, and cache via `EnsembleCache`.
- Implement `OpenMMMdFastRelaxGenerator` delegating Phase 1 to `OpenMMMdGenerator(self.config.md_config)` and returning `phase2_override={"fa_rep_ramp": self.config.fa_rep_ramp}`.

- [ ] **Step 5: Run test to verify it passes**

Run: `/home/bryanbriney/git/boundry/.venv/bin/python -m pytest tests/ensembles/test_openmm_md.py -v`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add src/boundry/ensembles/openmm_md.py tests/ensembles/test_openmm_md.py
git commit -m "feat(ensembles): implement Protocols A and D OpenMM MD generators with PBC re-imaging"
```

---

### Task 6: Unified Workflow Dispatch, Agent CLI (`--protocol`, `--cache-dir`, `boundry manual protocols`) & 4-Protocol Integration Suite

**Files:**
- Modify: `src/boundry/workflows/score.py`
- Modify: `src/boundry/__init__.py`
- Create: `src/boundry/data/manual/protocols.md`
- Modify: `src/boundry/manual.py`
- Modify: `src/boundry/data/manual/overview.md`
- Modify: `src/boundry/data/manual/cli.md`
- Modify: `src/boundry/data/manual/schemas.md`
- Modify: `src/boundry/cli.py`
- Test: `tests/workflows/test_protocols_m2.py`
- Test: `tests/test_cli_m2.py`

**Interfaces:**
- Consumes: `EnsembleCache`, `ProtocolName`, `ProtocolConfig`, `parse_protocol_config`, `OpenMMMdGenerator`, `TmolBackrubGenerator`, `TmolFastRelaxGenerator`, `OpenMMMdFastRelaxGenerator`, `score_phase2_ensemble`
- Produces:
  - `generate_ensemble(complex_spec: ComplexSpec, protocol: ProtocolConfig | str = "single_frame", *, cache_dir: Path | str | None = None, hetatm_policy: HetatmPolicy = HetatmPolicy.STRICT, device: str | torch.device | None = None, active_residues: Sequence[ResidueId] | None = None) -> EnsembleResult`
  - Extended `score_mutations(..., protocol: ProtocolConfig | str = "single_frame", cache_dir: Path | str | None = None)` and `check_mutations(..., protocol: ProtocolConfig | str = "single_frame")`
  - CLI `boundry manual protocols` and `boundry score --protocol <name> --num-frames <N> --cache-dir <dir> --seed <S>`

- [ ] **Step 1: Write failing tests in `tests/workflows/test_protocols_m2.py` and `tests/test_cli_m2.py`**

Pin:
1. `test_all_four_protocols_end_to_end_cpu_smoke`: runs `score_mutations` on `mini_interface_pdb` for `H:A3A` and `H:A3W` across all 5 protocol configs (`OpenMMMdConfig(solvent="gbn2", num_frames=2, equilibration_steps=5, production_steps=10, settle_max_iter=10)`, `TmolBackrubConfig(num_frames=2, num_steps=15, settle_max_iter=10)`, `TmolFastRelaxConfig(mode="pre", num_frames=2, max_min_iter=10, settle_max_iter=10)`, `TmolFastRelaxConfig(mode="post", num_frames=2, max_min_iter=10, settle_max_iter=10)`, `OpenMMMdFastRelaxConfig(md_config=..., fa_rep_ramp=(0.10, 0.55, 1.0))`) sharing `cache_dir=tmp_path / "cache"`, asserting every protocol produces `len(results) == 2`, finite `ddg_raw` and `ddg_stability_raw`, `len(res.per_frame_ddg) == 2`, and `abs(null_result.ddg_raw) < 1e-3` (with `Protocol D` hitting `Protocol A`'s cached ensemble).
2. `test_cli_manual_protocols_and_score_protocol_flags`: invokes `python -m boundry.cli manual protocols` (no ANSI, documents A/B/C/D presets and `--cache-dir`), `boundry score ... --protocol C-pre --num-frames 2 --cache-dir <dir> --device cpu --json` (exit `0`, valid JSON with 2 frames per result, cache directory populated), and invalid `--protocol invalid_proto` (exit `3`, structured JSON error on `stderr`).
3. `test_public_m2_reexports`: asserts `EnsembleCache`, `ProtocolName`, `OpenMMMdConfig`, `TmolBackrubConfig`, `TmolFastRelaxConfig`, `OpenMMMdFastRelaxConfig`, `SingleFrameConfig`, and `generate_ensemble` are importable from `boundry`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `/home/bryanbriney/git/boundry/.venv/bin/python -m pytest tests/workflows/test_protocols_m2.py tests/test_cli_m2.py -v`
Expected: FAIL with missing `generate_ensemble`, unknown `--protocol` option, and unknown `protocols` manual topic.

- [ ] **Step 3: Implement dispatch in `workflows/score.py`, `__init__.py`, `manual.py`, `data/manual/*.md`, and `cli.py`**

- In `src/boundry/workflows/score.py`: add `generate_ensemble` and wire `protocol` + `cache_dir` into `score_mutations` and `check_mutations`; when `ensemble_pose_stack is None`, dispatch through the selected generator (sharing `EnsembleCache(Path(cache_dir))` when `cache_dir` is provided) and apply any `EnsembleResult.phase2_override` onto `Phase2Config` (preserving explicit caller overrides if non-default).
- In `src/boundry/__init__.py`: export `EnsembleCache`, `EnsembleResult`, `ProtocolName`, all 5 config classes, `parse_protocol_config`, and `generate_ensemble`.
- In `src/boundry/data/manual/protocols.md` + `src/boundry/manual.py` + `overview.md`/`cli.md`/`schemas.md`: add `"protocols"` to `AVAILABLE_TOPICS`, document Protocols A (`A-gbn2`, `A-tip3p`), B (`B-35k`, `B-short`, `B-mala`), C (`C-pre`, `C-post`), D (`D-gbn2`, `D-tip3p`), `EnsembleCache`, and `"has_tmol_cuda"` in `RuntimeInfo`.
- In `src/boundry/cli.py`: add `--protocol` (default `"single_frame"`), `--num-frames`, `--cache-dir`, and `--seed` to `boundry score` (preserving `--check`, `--json`, stdout/stderr hygiene, and exit codes `0`/`2`/`3`/`4`).

- [ ] **Step 4: Run full test suite and linter**

Run:
```bash
/home/bryanbriney/git/boundry/.venv/bin/python -m pytest /home/bryanbriney/git/boundry/tests -v
/home/bryanbriney/git/boundry/.venv/bin/ruff check /home/bryanbriney/git/boundry/src /home/bryanbriney/git/boundry/tests
```
Expected: PASS (all M1 + M2 tests green, `All checks passed!`).

- [ ] **Step 5: Commit**

```bash
git add src/boundry/workflows/score.py src/boundry/__init__.py src/boundry/manual.py src/boundry/data/manual/ src/boundry/cli.py tests/workflows/test_protocols_m2.py tests/test_cli_m2.py
git commit -m "feat(m2): wire four ensemble protocols and EnsembleCache into workflows and CLI"
```
