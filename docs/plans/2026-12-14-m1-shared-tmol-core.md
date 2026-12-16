# Boundry M1 (Shared `tmol` Core, Phase-2 ΔΔG Engine & Agent-First CLI) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and verify `boundry`'s shared structure-prep, lossless antibody numbering/insertion-code layer, 8.0 Å shell-amortized batched `tmol` `PoseStack` Phase-2 $\Delta\Delta G$ engine, and core agent-first `typer` CLI (`boundry manual`, `boundry runtime`, `boundry score`).

**Architecture:** The 4-milestone roadmap in `docs/vision.md` splits into four sequential, independently testable plans—**M1** (this plan: shared `tmol` core, Phase-2 engine & core `typer` CLI), **M2** (the four ensemble protocols A–D & `EnsembleCache`), **M3** (SKEMPI v2 / AB-Bind / ZEMu head-to-head benchmark & `beta2016` GAM calibration), and **M4** (multi-round `optimize_interface`, streaming `oracle` Parquet export, and full CLI subcommands). M1 builds a clean, scheduler-agnostic, glycan-extensible core (`core/`, `scoring/`, `workflows/score.py`, `cli.py`, `manual.py`) that runs end-to-end on CPU locally and scales dynamically across 24–192 GB NVIDIA CUDA GPUs.

**Tech Stack:** Python >= 3.12, PyTorch >= 2.11, `tmol` (`beta2016` / `PoseStack`), `typer >= 0.12`, `biotite >= 1.0`, `numpy >= 2.0`, `pytest >= 8.0`.

**Spec:** `docs/technical-design.md`

---

## Global Constraints

- Python `>= 3.12`, PyTorch `>= 2.11`, strictly permissive dependencies (MIT / BSD-3-Clause / LGPL only).
- Chemical-block generality: represent monomers with open string `block_type` names (`"TYR"`, `"NAG"`, `"ZN"`) and explicit `CovalentLink` records; never hardcode `0..19` amino-acid indices outside mutation scan palettes.
- Lossless antibody numbering: preserve `(chain, resseq, icode)` (Chothia/IMGT/Kabat insertion codes) in polymer sequence order across ingestion, mutation parsing, and output structure writing.
- Strict 8.0 Å neighborhood isolation: Phase-2 repacking and Cartesian-masked L-BFGS minimization must freeze all atoms outside the 8.0 Å shell (`max_abs_exterior_drift == 0.0`).
- Unified energy function: Phase-2 packing, minimization, and bound/unbound scoring all use `tmol` `beta2016`; pairwise $C_\alpha$–$C_\alpha$ restraints (`<= 9.0 Å`, `coord_dev = 0.5 Å`, `weight = 1.0`) are strictly excluded from final reported $\Delta\Delta G$.
- Rigid-body unbound separation (`+10,000 Å` antigen translation, no unbound repacking) with dual reporting of non-zero inter-partner `per_term_interface_deltas` and unbound monomer `per_term_stability_deltas` + `ddg_stability_raw`.
- Single-GPU per process with VRAM-adaptive `PoseStack` chunking across 24–192 GB NVIDIA GPUs; CPU execution must pass all unit and smoke tests on non-CUDA hosts.
- Scheduler-agnostic, agent-first `typer` CLI: `stdout` carries only requested payloads (ANSI-free Markdown manual, `--json` records, or tables), logs/warnings go strictly to `stderr`, `--check` validates inputs on CPU in milliseconds, and exit codes are fixed (`0` ok, `2` CLI usage, `3` validation error, `4` runtime/device error). Zero bundled ML models and zero scheduler-specific coupling.

## Review Focus

1. **Antibody insertion-code ordering (`H:100, H:100A, H:100B, H:101`) & negative resseq:** `NumberingMap` preserves exact PDB polymer order without lexicographically sorting `100A` after `101` or colliding with `100` (pinned in Task 2).
2. **Wild-type residue mismatch in user mutation strings (e.g., `H:Y100AW` when `H:100A` is `PHE`):** `validate_mutation_set` fails fast with `WildTypeMismatchError` (`exit_code=3`, concrete remediation hint) before touching GPU kernels (pinned in Tasks 3 & 8).
3. **Interface glycan/metal HETATMs (`NAG`, `ZN` within 5.0 Å of opposing partner):** `prepare_complex` raises `InterfaceHetatmError` under `HetatmPolicy.STRICT`, logs warning to `stderr` and strips under `WARN_AND_STRIP`, and keeps block + `CovalentLink` intact under `PRESERVE` (pinned in Tasks 3 & 8).
4. **Null self-mutation (`WT -> WT`), shared-shell amortization & zero exterior drift:** 19 point mutations at one site execute the WT Phase-2 branch once, exterior atoms have exact `0.0` drift, and `WT -> WT` gives `abs(ddg_raw) < 1e-4` and `abs(ddg_stability_raw) < 1e-4` (pinned in Task 6).
5. **`PoseStack` chunk boundary equivalence & CLI stdout JSON hygiene:** Chunking (`max_poses_per_batch=2`) matches unchunked (`max_poses_per_batch=64`) within `1e-5` (pinned in Task 6); `boundry score --json` remains pure parseable JSON on `stdout` even when warnings are emitted on `stderr`, and `boundry manual` emits zero ANSI escape sequences (pinned in Task 8).

---

## File Structure Map

| File | Responsibility |
| :--- | :--- |
| `pyproject.toml`, `README.md` | Python >= 3.12 packaging, permissive core (`torch`, `tmol`, `typer`, `biotite`, `numpy`) + `[md]`/`[dev]` extras, `boundry` console script |
| `src/boundry/core/runtime.py` | Device/SM-arch/VRAM/package inspection (`RuntimeInfo`) and adaptive `max_poses_per_batch` sizer |
| `src/boundry/core/errors.py` | `BoundryError` base (`error_code`, `hint`, `exit_code`) and structured validation/runtime exceptions |
| `src/boundry/core/types.py` | `HetatmPolicy`, `ResidueId`, `CovalentLink`, `Mutation`, `MutationSet`, `ComplexSpec`, `DdGResult`, `PreflightReport` |
| `src/boundry/core/numbering.py` | Lossless `NumberingMap` (`(chain, resseq, icode) <-> block_idx`) and PDB/mmCIF coordinate write-back |
| `src/boundry/core/prep.py` | `PreparedComplex`, `prepare_complex` (`MSE->MET`, water strip, cropping, disulfides, chain breaks, `HetatmPolicy`), `validate_mutation_set` |
| `src/boundry/scoring/shell.py` | Block-agnostic 8.0 Å heavy-atom shell resolver (`resolve_shell`) and identical-shell grouper (`group_mutations_by_shell`) |
| `src/boundry/scoring/restraints.py` | Sparse PyTorch autograd pairwise $C_\alpha$–$C_\alpha$ harmonic restraints (`<= 9.0 Å`, `coord_dev=0.5`) |
| `src/boundry/scoring/phase2.py` | `Phase2Config`, batched `tmol` `PoseStack` packer, shell-masked Cartesian L-BFGS, rigid unbound separation, dual interface/stability scoring |
| `src/boundry/workflows/score.py`, `src/boundry/__init__.py` | Public `boundry.check_mutations` CPU preflight and `boundry.score_mutations` API |
| `src/boundry/manual.py`, `src/boundry/data/manual/*.md`, `src/boundry/cli.py` | Agent-first `typer` CLI (`manual`, `runtime`, `score` with `--check`, `--json`, stderr logging, semantic exit codes) |

---

### Task 1: Package Metadata, CLI Entrypoint Stub, Runtime Detection & VRAM Batch Sizer

**Files:**
- Modify: `pyproject.toml`
- Modify: `README.md`
- Create: `src/boundry/cli.py` (minimal `typer.Typer` stub expanded in Task 8)
- Create: `src/boundry/core/__init__.py`
- Create: `src/boundry/core/runtime.py`
- Test: `tests/core/test_runtime.py`

**Interfaces:**
- Consumes: none
- Produces:
  - `RuntimeInfo(device: torch.device, device_name: str, vram_bytes: int | None, sm_arch: str | None, has_cuda: bool, has_tmol: bool, has_openmm: bool)`
  - `detect_runtime(device: str | torch.device | None = None) -> RuntimeInfo`
  - `recommend_max_poses_per_batch(n_atoms: int, vram_bytes: int | None, safety_fraction: float = 0.65) -> int`

- [ ] **Step 1: Update `pyproject.toml`, `README.md`, and add minimal `src/boundry/cli.py` stub**

Update `pyproject.toml` to set `requires-python = ">=3.12"`, `Homepage`/`Repository = "https://github.com/briney/boundry"`, core dependencies (`torch>=2.11`, `tmol`, `typer>=0.12`, `biotite>=1.0`, `numpy>=2.0`), `[project.scripts]` (`boundry = "boundry.cli:app"`), `[project.optional-dependencies]` (`md = ["openmm>=8.1", "pdbfixer"]`, `dev = ["pytest>=8.0", "ruff"]`), package-data inclusion for `src/boundry/data/manual/*.md`, and `[tool.pytest.ini_options]` (`testpaths = ["tests"]`). Create a 3-line `app = typer.Typer(no_args_is_help=True)` stub in `src/boundry/cli.py` and replace the placeholder `README.md` with a concise overview linking to `docs/vision.md` and `docs/technical-design.md`.

- [ ] **Step 2: Write the failing test in `tests/core/test_runtime.py`**

```python
import torch
from boundry.core.runtime import RuntimeInfo, detect_runtime, recommend_max_poses_per_batch


def test_detect_runtime_cpu_explicit():
    info = detect_runtime("cpu")
    assert isinstance(info, RuntimeInfo)
    assert info.device == torch.device("cpu")
    assert info.has_cuda is False
    assert info.vram_bytes is None
    assert info.sm_arch is None
    assert isinstance(info.has_tmol, bool)
    assert isinstance(info.has_openmm, bool)


def test_recommend_max_poses_scales_monotonically_across_gpu_tiers():
    n_atoms = 7_500  # ~480-residue Fv + antigen complex
    cpu_batch = recommend_max_poses_per_batch(n_atoms, vram_bytes=None)
    gpu_24g = recommend_max_poses_per_batch(n_atoms, vram_bytes=24 * 1024**3)
    gpu_48g = recommend_max_poses_per_batch(n_atoms, vram_bytes=48 * 1024**3)
    gpu_80g = recommend_max_poses_per_batch(n_atoms, vram_bytes=80 * 1024**3)
    gpu_192g = recommend_max_poses_per_batch(n_atoms, vram_bytes=192 * 1024**3)
    assert 1 <= cpu_batch <= 32
    assert 64 <= gpu_24g < gpu_48g < gpu_80g < gpu_192g
    assert gpu_192g >= 1024
```

- [ ] **Step 3: Run test to verify it fails**

Run: `pytest tests/core/test_runtime.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'boundry.core'`

- [ ] **Step 4: Implement `src/boundry/core/runtime.py` and `src/boundry/core/__init__.py`**

Implement `RuntimeInfo` (including `.to_dict() -> dict`), `detect_runtime`, and `recommend_max_poses_per_batch` using `torch.cuda.get_device_properties(dev)` for `vram_bytes` and `sm_arch` (`f"sm_{major}{minor}"`, e.g., `sm_80`, `sm_89`, `sm_100`) and `importlib.util.find_spec` for `has_tmol` / `has_openmm`. Scale GPU batch sizes linearly with `(vram_bytes * safety_fraction) / (n_atoms * bytes_per_atom_budget)` clamped to `[16, 4096]` so 7,500 atoms maps cleanly across 24 / 48 / 80 / 192 GB GPUs.

- [ ] **Step 5: Run test to verify it passes**

Run: `pytest tests/core/test_runtime.py -v`
Expected: PASS (2 passed)

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml README.md src/boundry/cli.py src/boundry/core/__init__.py src/boundry/core/runtime.py tests/core/test_runtime.py
git commit -m "feat(core): add packaging metadata, CLI stub, runtime detection, and VRAM batch sizer"
```

---

### Task 2: Chemical-Block Types, Actionable Errors, Mutation Parsers & Lossless `NumberingMap`

**Files:**
- Create: `src/boundry/core/errors.py`
- Create: `src/boundry/core/types.py`
- Create: `src/boundry/core/numbering.py`
- Test: `tests/core/test_types_and_numbering.py`

**Interfaces:**
- Consumes: none
- Produces:
  - `BoundryError(Exception)` (`error_code: str`, `hint: str`, `exit_code: int`, `.to_dict() -> dict[str, str | int]`) and subclasses: `ValidationError(exit_code=3)`, `ResidueNotFoundError`, `WildTypeMismatchError`, `InterfaceHetatmError`, `InterfaceChainBreakError`, `RuntimeEnvironmentError(exit_code=4)`
  - `HetatmPolicy(StrEnum)`: `STRICT`, `WARN_AND_STRIP`, `PRESERVE`
  - `ResidueId(chain: str, resseq: int, icode: str = "")` (frozen, hashable, `.format() -> str`)
  - `CovalentLink(block_a: int, atom_a: str, block_b: int, atom_b: str, link_type: str)`
  - `Mutation(residue_id: ResidueId, wt_block: str, mut_block: str)` + `MutationSet(mutations: tuple[Mutation, ...], label: str | None = None)` + `parse_mutation(spec: str) -> Mutation` + `parse_mutation_set(spec: str) -> MutationSet`
  - `ComplexSpec(structure_path: Path, paratope_chains: tuple[str, ...], antigen_chains: tuple[str, ...], crop_mode: Literal["none", "chains", "domains"] = "chains", crop_radius_angstrom: float | None = None)`
  - `DdGResult(mutation_set, ddg_raw, ddg_gam, ddg_stability_raw, ddg_std, ddg_sem, ddg_median, per_frame_ddg, per_term_interface_deltas, per_term_stability_deltas)` with `.to_dict() -> dict`
  - `PreflightReport(structure_path: str, num_blocks: int, num_atoms: int, num_mutations: int, num_unique_shells: int, recommended_max_poses_per_batch: int, warnings: tuple[str, ...])` with `.to_dict() -> dict`
  - `NumberingMap.from_atom_array(atom_array: biotite.structure.AtomArray) -> NumberingMap` with `.to_index(ResidueId) -> int`, `.to_residue_id(int) -> ResidueId`, `.block_types -> tuple[str, ...]`, `.write_pdb(atom_array, coords, path: Path) -> None`

- [ ] **Step 1: Write failing tests in `tests/core/test_types_and_numbering.py`**

```python
import numpy as np
from pathlib import Path
import biotite.structure as struc
from boundry.core.errors import BoundryError, WildTypeMismatchError
from boundry.core.types import (
    Mutation, ResidueId, parse_mutation, parse_mutation_set,
)
from boundry.core.numbering import NumberingMap


def test_parse_mutation_insertion_code_negative_resseq_and_3letter_blocks():
    assert parse_mutation("H:Y100AW") == Mutation(ResidueId("H", 100, "A"), "TYR", "TRP")
    assert parse_mutation("A:G-2A") == Mutation(ResidueId("A", -2, ""), "GLY", "ALA")
    assert parse_mutation("H:TYR100ATRP") == Mutation(ResidueId("H", 100, "A"), "TYR", "TRP")
    ms = parse_mutation_set("H:Y100AW,L:S91A")
    assert len(ms.mutations) == 2


def test_boundry_error_exposes_structured_code_hint_and_exit_code():
    err = WildTypeMismatchError("Residue H:100A is PHE, expected TYR", hint="Use H:F100AW")
    assert isinstance(err, BoundryError)
    assert err.exit_code == 3
    payload = err.to_dict()
    assert payload["error_code"] == "WILD_TYPE_MISMATCH"
    assert "H:F100AW" in payload["hint"]


def test_numbering_map_preserves_chothia_insertion_order_and_glycan_blocks(tmp_path: Path):
    # Review Focus #1: H:-1, H:100, H:100A, H:100B, H:101, plus attached NAG block
    spec = [("H", -1, "", "GLU", False), ("H", 100, "", "ALA", False),
            ("H", 100, "A", "TYR", False), ("H", 100, "B", "GLY", False),
            ("H", 101, "", "ASP", False), ("H", 301, "", "NAG", True)]
    atoms = [
        struc.Atom([float(i), 0.0, 0.0], chain_id=ch, res_id=num, ins_code=ic,
                   res_name=resn, atom_name="CA" if not het else "C1", element="C", hetero=het)
        for i, (ch, num, ic, resn, het) in enumerate(spec)
    ]
    arr = struc.array(atoms)
    nmap = NumberingMap.from_atom_array(arr)
    assert [nmap.to_residue_id(i) for i in range(6)] == [
        ResidueId("H", -1, ""), ResidueId("H", 100, ""), ResidueId("H", 100, "A"),
        ResidueId("H", 100, "B"), ResidueId("H", 101, ""), ResidueId("H", 301, ""),
    ]
    assert nmap.block_types[5] == "NAG"
    out_pdb = tmp_path / "roundtrip.pdb"
    nmap.write_pdb(arr, arr.coord + np.array([1.5, 0.0, 0.0], dtype=np.float32), out_pdb)
    text = out_pdb.read_text()
    assert text.index("100A") < text.index("100B") < text.index(" 101 ")
    assert "NAG" in text
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/core/test_types_and_numbering.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'boundry.core.errors'`

- [ ] **Step 3: Implement `src/boundry/core/errors.py`, `src/boundry/core/types.py`, and `src/boundry/core/numbering.py`**

Implement structured exceptions in `errors.py`, frozen dataclasses and mutation regex parser in `types.py`, and array-order `NumberingMap` using `biotite.structure.get_residue_starts` and `PDBFile` round-trip write-back in `numbering.py`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/core/test_types_and_numbering.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add src/boundry/core/errors.py src/boundry/core/types.py src/boundry/core/numbering.py tests/core/test_types_and_numbering.py
git commit -m "feat(core): add actionable errors, chemical-block types, and lossless NumberingMap"
```

---

### Task 3: Structure Preparation, Chain-Break / `HetatmPolicy` Enforcement & WT Validation

**Files:**
- Create: `src/boundry/core/prep.py`
- Test: `tests/core/test_prep.py`

**Interfaces:**
- Consumes: `InterfaceChainBreakError`, `InterfaceHetatmError`, `ResidueNotFoundError`, `WildTypeMismatchError` (`core/errors.py`); `ComplexSpec`, `CovalentLink`, `HetatmPolicy`, `MutationSet`, `ResidueId` (`core/types.py`); `NumberingMap` (`core/numbering.py`)
- Produces:
  - `PreparedComplex(atom_array: biotite.structure.AtomArray, numbering_map: NumberingMap, block_types: tuple[str, ...], is_polymer: np.ndarray, paratope_block_indices: frozenset[int], antigen_block_indices: frozenset[int], covalent_links: tuple[CovalentLink, ...], chain_break_after_indices: frozenset[int], warnings: tuple[str, ...])`
  - `prepare_complex(spec: ComplexSpec, hetatm_policy: HetatmPolicy = HetatmPolicy.STRICT, interface_hetatm_cutoff: float = 5.0) -> PreparedComplex`
  - `validate_mutation_set(prepared: PreparedComplex, mutation_set: MutationSet, allow_interface_breaks: bool = False, break_radius_angstrom: float = 8.0) -> None`

- [ ] **Step 1: Write failing tests in `tests/core/test_prep.py`**

Write synthetic PDB fixtures testing:
1. `test_prepare_complex_maps_mse_strips_water_and_crops_unused_chains`: verifies `MSE -> MET`, `HOH` removed, non-partner chain dropped under `crop_mode="chains"`, and disulfide `SG–SG <= 2.3 Å` captured in `covalent_links` (`link_type="disulfide"`).
2. `test_prepare_complex_interface_hetatm_policies` (**Review Focus #3**): `NAG` within `3.5 Å` of opposing partner raises `InterfaceHetatmError` (with remediation hint mentioning `--hetatm-policy warn_and_strip`) under `STRICT`, emits warning in `prepared.warnings` and strips under `WARN_AND_STRIP`, and retains `"NAG"` block + `ASN-ND2 -> NAG-C1` `CovalentLink` under `PRESERVE`.
3. `test_validate_mutation_set_wt_mismatch_and_missing_residue` (**Review Focus #2**): requesting `H:Y100AW` when `H:100A` is `PHE` raises `WildTypeMismatchError` (`exit_code=3`, message/hint naming `H:100A`, `TYR`, `PHE`); unknown residue raises `ResidueNotFoundError`.
4. `test_validate_mutation_set_interface_chain_break_enforcement`: `6.0 Å` `C->N` peptide break within `8.0 Å` of target raises `InterfaceChainBreakError` unless `allow_interface_breaks=True`.
5. `test_prepare_complex_domain_crop_drops_distal_antigen_residues`: `crop_mode="domains", crop_radius_angstrom=10.0` drops antigen residues > 10 Å from paratope while retaining interface contacts.

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/core/test_prep.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'boundry.core.prep'`

- [ ] **Step 3: Implement `src/boundry/core/prep.py`**

Load `.pdb`/`.cif` via `biotite.structure.io`, select model 0 and highest-occupancy altlocs, strip waters (`HOH`, `WAT`, `DOD`), map `MSE -> MET`, apply `crop_mode` (`"none"`, `"chains"`, `"domains"`), enforce `HetatmPolicy` on non-water HETATMs within `interface_hetatm_cutoff` (`5.0 Å`), detect disulfides (`SG–SG <= 2.3 Å`), glycosidic links (`ASN-ND2`/`SER-OG`/`THR-OG` to sugar `C1 <= 1.8 Å`), and peptide breaks (`C(i)–N(i+1) > 1.8 Å` or `CA(i)–CA(i+1) > 4.5 Å`). Record all warnings in `PreparedComplex.warnings` and emit them via `logging.getLogger(__name__).warning(...)`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/core/test_prep.py -v`
Expected: PASS (5 passed)

- [ ] **Step 5: Commit**

```bash
git add src/boundry/core/prep.py tests/core/test_prep.py
git commit -m "feat(core): add structure preparation, HetatmPolicy, chain-break checks, and WT validation"
```

---

### Task 4: Block-Agnostic 8.0 Å Shell Resolver & 19× Identical-Shell Grouper

**Files:**
- Create: `src/boundry/scoring/__init__.py`
- Create: `src/boundry/scoring/shell.py`
- Test: `tests/scoring/test_shell.py`

**Interfaces:**
- Consumes: `MutationSet` (`core/types.py`), `NumberingMap` (`core/numbering.py`)
- Produces:
  - `ShellGroup(shell_indices: frozenset[int], mutation_sets: tuple[MutationSet, ...])`
  - `resolve_shell(heavy_coords: torch.Tensor, heavy_block_idx: torch.Tensor, target_block_indices: Sequence[int], radius_angstrom: float = 8.0) -> frozenset[int]`
  - `group_mutations_by_shell(mutation_sets: Sequence[MutationSet], numbering_map: NumberingMap, heavy_coords: torch.Tensor, heavy_block_idx: torch.Tensor, radius_angstrom: float = 8.0) -> list[ShellGroup]`

- [ ] **Step 1: Write failing tests in `tests/scoring/test_shell.py`**

Test (a) multi-frame `[N, A_heavy, 3]` union across polymer and non-polymer (`NAG`) blocks at 8.0 Å boundary, and (b) 19 non-WT single-point substitutions at `H:100A` collapsing into 1 `ShellGroup` while a distant mutation forms a second `ShellGroup`.

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/scoring/test_shell.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'boundry.scoring'`

- [ ] **Step 3: Implement `src/boundry/scoring/shell.py` and `src/boundry/scoring/__init__.py`**

Compute batched pairwise distances via `torch.cdist` across `[N, A_target, A_all]`, take `(dists <= radius_angstrom).any(dim=(0, 1))`, collect unique block indices plus `target_block_indices`, and group `MutationSet`s deterministically in first-seen shell order.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/scoring/test_shell.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add src/boundry/scoring/__init__.py src/boundry/scoring/shell.py tests/scoring/test_shell.py
git commit -m "feat(scoring): add block-agnostic 8A shell resolver and WT shell grouper"
```

---

### Task 5: Pairwise $C_\alpha$–$C_\alpha$ Autograd Restraints

**Files:**
- Create: `src/boundry/scoring/restraints.py`
- Test: `tests/scoring/test_restraints.py`

**Interfaces:**
- Consumes: none
- Produces:
  - `CaPairRestraints`:
    - `CaPairRestraints.from_reference_coords(ref_coords: torch.Tensor, ca_atom_indices: torch.Tensor, ca_block_indices: torch.Tensor, shell_indices: frozenset[int], max_distance: float = 9.0, coord_dev: float = 0.5, weight: float = 1.0) -> CaPairRestraints`
    - `__call__(coords: torch.Tensor, frame_indices: torch.Tensor | None = None) -> torch.Tensor` returning shape `[B]` restraint energies anchored per-frame to `ref_coords`

- [ ] **Step 1: Write failing tests in `tests/scoring/test_restraints.py`**

Test (a) intra-partner + cross-interface `< 9.0 Å` pairs touching `shell_indices` included while exterior-exterior and `> 9.0 Å` pairs excluded (`num_pairs == 2`, zero energy on `ref`), and (b) SE(3) rigid rotation + translation invariance (`atol=1e-10`) and `torch.autograd.gradcheck` analytic coordinate gradients.

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/scoring/test_restraints.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'boundry.scoring.restraints'`

- [ ] **Step 3: Implement `src/boundry/scoring/restraints.py`**

Build unique upper-triangle pairs `(i < j)` within `max_distance` on any reference frame touching `shell_indices`, cache `ref_dists: [N_frames, P]`, and compute `weight * ((dist - ref_dists[frame_idx]) / coord_dev).pow(2).sum(dim=-1)` using `sqrt((delta**2).sum(-1) + 1e-12)` for safe gradients.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/scoring/test_restraints.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add src/boundry/scoring/restraints.py tests/scoring/test_restraints.py
git commit -m "feat(scoring): add SE(3)-invariant pairwise CA-CA PyTorch autograd restraints"
```

---

### Task 6: Batched `tmol` Phase-2 Packer, Shell-Masked Cartesian L-BFGS & Dual Interface/Stability Engine

**Files:**
- Create: `src/boundry/scoring/phase2.py`
- Test: `tests/scoring/test_phase2.py`

**Interfaces:**
- Consumes: `PreparedComplex`, `validate_mutation_set` (`core/prep.py`); `MutationSet`, `DdGResult` (`core/types.py`); `recommend_max_poses_per_batch` (`core/runtime.py`); `group_mutations_by_shell` (`scoring/shell.py`); `CaPairRestraints` (`scoring/restraints.py`)
- Produces:
  - `Phase2Config(shell_radius: float = 8.0, max_min_iter: int = 200, convergence_tol: float = 1.0, restraint_max_distance: float = 9.0, restraint_coord_dev: float = 0.5, restraint_weight: float = 1.0, unbound_translation_angstrom: float = 10_000.0, max_poses_per_batch: int | None = None, seed: int = 0)`
  - `Phase2Stats(wt_shell_evaluations: int, max_abs_exterior_drift: float)`
  - `build_pose_stack_from_prepared(prepared: PreparedComplex, coords: torch.Tensor, device: torch.device)`
  - `score_phase2_ensemble(prepared: PreparedComplex, ensemble_pose_stack, mutation_sets: Sequence[MutationSet], config: Phase2Config, device: torch.device, *, allow_interface_breaks: bool = False) -> tuple[list[DdGResult], Phase2Stats]`

- [ ] **Step 1: Write failing tests in `tests/scoring/test_phase2.py`**

Using a compact 2-chain interface PDB fixture (~16 residues total, fast on CPU), write 4 tests pinning Review Focus #4 & #5:
1. `test_null_mutation_zero_ddg_and_zero_exterior_drift`: `WT -> WT` on 2 frames asserts `stats.max_abs_exterior_drift == 0.0`, `abs(res.ddg_raw) < 1e-4`, `abs(res.ddg_stability_raw) < 1e-4`, and `res.ddg_gam is None`.
2. `test_dual_interface_and_stability_term_separation`: steric `ALA -> TRP` asserts intra-only terms (`fa_dun_rot`, `cart_bonded`/`gen_bonded`, `rama_prepro`, `ref`) are absent from `per_term_interface_deltas` and present in `per_term_stability_deltas`, `ddg_raw` equals the weighted sum of `per_term_interface_deltas` within `1e-4`, and restraint energy `E_cst` is excluded.
3. `test_shared_shell_runs_wt_branch_once_across_all_19_substitutions`: 19 non-WT substitutions at 1 site yields `stats.wt_shell_evaluations == 1` and `len(results) == 19`.
4. `test_chunked_posestack_matches_unchunked_exactly`: 2 frames $\times$ 2 mutants with `max_poses_per_batch=2` matches `max_poses_per_batch=64` within `1e-5` across `ddg_raw`, `ddg_stability_raw`, `per_frame_ddg`, `per_term_interface_deltas`, and `per_term_stability_deltas`.

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/scoring/test_phase2.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'boundry.scoring.phase2'`

- [ ] **Step 3: Implement `src/boundry/scoring/phase2.py`**

Bind directly to installed `tmol` (`tmol.beta2016_score_function`, `tmol.pack`, `tmol.pose.pose_stack_builder`, and per-term whole-pose scoring): validate all mutations, group by 8.0 Å shell, evaluate WT branch once per `ShellGroup` (`NATAA` inside shell, `NATRO` outside; shell-masked Cartesian L-BFGS on `E_beta2016 + E_cst` zeroing exterior atom gradients; rigid `+10,000 Å` antigen translation without unbound repacking), evaluate Mutant branch in `max_poses_per_batch` chunks, score final poses **excluding** $E_{\text{cst}}$, and separate non-zero inter-partner interface deltas from unbound monomer stability deltas.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/scoring/test_phase2.py -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Commit**

```bash
git add src/boundry/scoring/phase2.py tests/scoring/test_phase2.py
git commit -m "feat(scoring): implement batched tmol Phase-2 packer, shell-masked L-BFGS, and dual ddG engine"
```

---

### Task 7: Public `boundry.check_mutations` Preflight & `boundry.score_mutations` Workflow

**Files:**
- Create: `src/boundry/workflows/__init__.py`
- Create: `src/boundry/workflows/score.py`
- Modify: `src/boundry/__init__.py`
- Test: `tests/workflows/test_score_m1.py`

**Interfaces:**
- Consumes: `ComplexSpec`, `DdGResult`, `HetatmPolicy`, `MutationSet`, `PreflightReport`, `parse_mutation_set` (`core/types.py`); `detect_runtime`, `recommend_max_poses_per_batch` (`core/runtime.py`); `prepare_complex`, `validate_mutation_set` (`core/prep.py`); `group_mutations_by_shell` (`scoring/shell.py`); `Phase2Config`, `build_pose_stack_from_prepared`, `score_phase2_ensemble` (`scoring/phase2.py`)
- Produces:
  - `check_mutations(complex_spec: ComplexSpec, mutations: Sequence[MutationSet | str], *, hetatm_policy: HetatmPolicy = HetatmPolicy.STRICT, allow_interface_breaks: bool = False, shell_radius: float = 8.0, device: str | torch.device | None = None) -> PreflightReport`
  - `score_mutations(complex_spec: ComplexSpec, mutations: Sequence[MutationSet | str], *, ensemble_pose_stack=None, phase2_config: Phase2Config | None = None, hetatm_policy: HetatmPolicy = HetatmPolicy.STRICT, allow_interface_breaks: bool = False, device: str | torch.device | None = None) -> list[DdGResult]`

- [ ] **Step 1: Write failing tests in `tests/workflows/test_score_m1.py`**

```python
from pathlib import Path
import boundry
from boundry.core.types import ComplexSpec, DdGResult, PreflightReport


def test_check_mutations_preflight_fast_cpu_validation(mini_interface_pdb: Path):
    spec = ComplexSpec(structure_path=mini_interface_pdb, paratope_chains=("H",), antigen_chains=("A",))
    report = boundry.check_mutations(spec, ["H:A3C", "H:A3W", "H:A3Y"], device="cpu")
    assert isinstance(report, PreflightReport)
    assert report.num_mutations == 3
    assert report.num_unique_shells == 1
    assert report.recommended_max_poses_per_batch >= 1


def test_score_mutations_end_to_end_single_frame_cpu(mini_interface_pdb: Path):
    spec = ComplexSpec(structure_path=mini_interface_pdb, paratope_chains=("H",), antigen_chains=("A",))
    results = boundry.score_mutations(spec, ["H:A3A", "H:A3W"], device="cpu")
    assert len(results) == 2
    assert all(isinstance(r, DdGResult) for r in results)
    assert abs(results[0].ddg_raw) < 1e-4
    assert isinstance(results[1].ddg_stability_raw, float)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/workflows/test_score_m1.py -v`
Expected: FAIL with `AttributeError: module 'boundry' has no attribute 'check_mutations'`

- [ ] **Step 3: Implement `src/boundry/workflows/score.py` and re-exports in `src/boundry/__init__.py`**

In `check_mutations`, run `prepare_complex`, parse and validate every mutation via `validate_mutation_set`, resolve unique 8.0 Å shells via `group_mutations_by_shell` on prepared heavy-atom coordinates (without instantiating `tmol` CUDA kernels), and return `PreflightReport`. In `score_mutations`, construct an `N=1` initially $C_\alpha$–$C_\alpha$-restrained minimized `PoseStack` when `ensemble_pose_stack is None`, delegate to `score_phase2_ensemble`, and return `list[DdGResult]`. Re-export `score_mutations`, `check_mutations`, `ComplexSpec`, `Mutation`, `MutationSet`, `ResidueId`, `HetatmPolicy`, `Phase2Config`, `DdGResult`, and `PreflightReport` from `src/boundry/__init__.py`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/workflows/test_score_m1.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add src/boundry/__init__.py src/boundry/workflows/__init__.py src/boundry/workflows/score.py tests/workflows/test_score_m1.py
git commit -m "feat(workflows): add check_mutations preflight and score_mutations public API"
```

---

### Task 8: Agent-First `typer` CLI (`boundry manual`, `boundry runtime`, `boundry score`)

**Files:**
- Create: `src/boundry/manual.py`
- Create: `src/boundry/data/manual/overview.md`
- Create: `src/boundry/data/manual/cli.md`
- Create: `src/boundry/data/manual/schemas.md`
- Modify: `src/boundry/cli.py`
- Test: `tests/test_cli_m1.py`

**Interfaces:**
- Consumes: `BoundryError` (`core/errors.py`); `detect_runtime` (`core/runtime.py`); `ComplexSpec`, `HetatmPolicy` (`core/types.py`); `Phase2Config` (`scoring/phase2.py`); `check_mutations`, `score_mutations` (`workflows/score.py`)
- Produces:
  - `load_manual(topic: str = "overview") -> str` and `AVAILABLE_TOPICS: tuple[str, ...]` (`"overview"`, `"cli"`, `"schemas"`)
  - `typer` commands on `boundry.cli:app`:
    - `boundry manual [topic]` (ANSI-free Markdown to `stdout`; unknown topic prints valid topics to `stderr` and exits `2`)
    - `boundry runtime [--device ...] [--json]`
    - `boundry score <structure> --paratope <chains> --antigen <chains> --mutations <spec_or_path> [--hetatm-policy strict|warn_and_strip|preserve] [--allow-interface-breaks] [--max-poses-per-batch N] [--device ...] [--output path] [--check] [--json]`

- [ ] **Step 1: Write failing tests in `tests/test_cli_m1.py`**

```python
import json, re, subprocess, sys
from pathlib import Path

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "boundry.cli", *args],
        capture_output=True, text=True, check=False,
    )


def test_manual_emits_plain_markdown_without_ansi():
    res = _run_cli("manual")
    assert res.returncode == 0
    assert "# Boundry Manual" in res.stdout
    assert not ANSI_RE.search(res.stdout)
    res_schemas = _run_cli("manual", "schemas")
    assert res_schemas.returncode == 0
    assert "ddg_stability_raw" in res_schemas.stdout
    bad = _run_cli("manual", "nonexistent")
    assert bad.returncode == 2
    assert "overview" in bad.stderr


def test_runtime_json_stdout_contract():
    res = _run_cli("runtime", "--device", "cpu", "--json")
    assert res.returncode == 0
    payload = json.loads(res.stdout)
    assert payload["device"] == "cpu"
    assert payload["has_cuda"] is False


def test_score_check_validation_error_exit_code_and_hint(mini_interface_pdb: Path):
    # Review Focus #2: WT mismatch exits 3 with actionable hint on stderr
    res = _run_cli(
        "score", str(mini_interface_pdb), "--paratope", "H", "--antigen", "A",
        "--mutations", "H:W3A", "--device", "cpu", "--check", "--json",
    )
    assert res.returncode == 3
    err_payload = json.loads(res.stderr)
    assert err_payload["error_code"] == "WILD_TYPE_MISMATCH"
    assert "hint" in err_payload


def test_score_json_stdout_stays_clean_when_warnings_go_to_stderr(mini_interface_with_hetatm_pdb: Path):
    # Review Focus #3 & #5: warn_and_strip logs to stderr while stdout remains strict JSON
    res = _run_cli(
        "score", str(mini_interface_with_hetatm_pdb), "--paratope", "H", "--antigen", "A",
        "--mutations", "H:A3A,H:A3W", "--hetatm-policy", "warn_and_strip",
        "--device", "cpu", "--json",
    )
    assert res.returncode == 0
    records = json.loads(res.stdout)
    assert len(records) == 2
    assert abs(records[0]["ddg_raw"]) < 1e-4
    assert res.stderr.strip() != ""
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_cli_m1.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'boundry.manual'` or missing commands

- [ ] **Step 3: Write `src/boundry/manual.py`, `src/boundry/data/manual/{overview,cli,schemas}.md`, and implement `src/boundry/cli.py`**

Load packaged Markdown files via `importlib.resources.files("boundry.data.manual")`. Write crisp, self-contained agent-focused Markdown pages documenting exact command syntax, mutation grammar (`H:Y100AW`), `HetatmPolicy`, `--check` preflight, `--json` output schemas (`DdGResult`, `PreflightReport`, `RuntimeInfo`), and exit codes (`0`, `2`, `3`, `4`). Configure `typer.Typer(rich_markup_mode=None)` (plus `if __name__ == "__main__": app()` for `python -m boundry.cli`) and `logging.StreamHandler(sys.stderr)` so `stdout` never receives ANSI escape sequences or log lines. In `boundry score`, accept `--mutations` as either a comma-separated list of mutation strings or a newline-delimited file path, route `BoundryError` to `sys.stderr` (JSON when `--json`, concise `error_code: message\nHint: ...` otherwise) with `raise typer.Exit(code=err.exit_code)`, and optionally write JSON/CSV to `--output` via atomic temp-file-then-rename.

- [ ] **Step 4: Run full M1 test suite**

Run: `pytest tests/ -v`
Expected: PASS (all core, scoring, workflow, and CLI tests pass)

- [ ] **Step 5: Commit**

```bash
git add src/boundry/manual.py src/boundry/data/manual/ src/boundry/cli.py tests/test_cli_m1.py
git commit -m "feat(cli): add agent-first typer CLI with manual, runtime, and score commands"
```
