# Boundry M1 (Shared `tmol` Core & Phase-2 ΔΔG Engine) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and verify `boundry`'s shared structure-prep, lossless antibody numbering/insertion-code layer, 8.0 Å shell-amortized batched `tmol` `PoseStack` Phase-2 $\Delta\Delta G$ engine, and CPU + `flyloft` GPU smoke verification.

**Architecture:** The 4-milestone roadmap in `docs/vision.md` splits into four sequential, independently testable plans—**M1** (this plan: shared `tmol` core & Phase-2 engine), **M2** (the four ensemble protocols A–D & `EnsembleCache`), **M3** (SKEMPI v2 / AB-Bind / ZEMu head-to-head benchmark & `beta2016` GAM calibration), and **M4** (multi-round `optimize_interface`, streaming `oracle` Parquet export, and full CLI). M1 builds a clean, glycan-extensible core (`core/`, `scoring/`, `workflows/score.py`) that runs end-to-end on pre-supplied or single-frame ($N=1$) conformers on CPU locally and scales dynamically across `flyloft` NVIDIA GPUs (`bcr` L40S/A100/RTX 6000 and CoreWeave B200).

**Tech Stack:** Python >= 3.12, PyTorch >= 2.11, `tmol` (`beta2016` / `PoseStack`), `biotite >= 1.0`, `numpy >= 2.0`, `pytest >= 8.0`.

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
- No bundled neural sequence generators and no hand-written `#SBATCH` scripts (`flyloft` renders Slurm jobs from CLI invocations with explicit paths).

## Review Focus

1. **Antibody insertion-code ordering (`H:100, H:100A, H:100B, H:101`) & negative resseq:** `NumberingMap` preserves exact PDB polymer order without lexicographically sorting `100A` after `101` or colliding with `100` (pinned in Task 2).
2. **Wild-type residue mismatch in user mutation strings (e.g., `H:Y100AW` when `H:100A` is `PHE`):** `validate_mutation_set` fails fast with `WildTypeMismatchError` naming residue ID, expected WT block, and actual PDB block before touching GPU kernels (pinned in Task 3).
3. **Interface glycan/metal HETATMs (`NAG`, `ZN` within 5.0 Å of opposing partner):** `prepare_complex` raises `InterfaceHetatmError` under `HetatmPolicy.STRICT`, logs warning and strips under `WARN_AND_STRIP`, and keeps block + `CovalentLink` intact under `PRESERVE` (pinned in Task 3).
4. **Null self-mutation (`WT -> WT`) & shared-shell amortization + zero exterior drift:** 19 point mutations at one site execute the WT Phase-2 branch once, exterior atoms have exact `0.0` drift, and `WT -> WT` gives `abs(ddg_raw) < 1e-4` and `abs(ddg_stability_raw) < 1e-4` (pinned in Task 6).
5. **`PoseStack` chunk boundary equivalence:** Chunking (`max_poses_per_batch=2`) across multiple frames and mutants produces `ddg_raw`, `per_frame_ddg`, `per_term_interface_deltas`, and `per_term_stability_deltas` identical within `1e-5` to unchunked (`max_poses_per_batch=64`) execution (pinned in Task 6).

---

## File Structure Map

| File | Responsibility |
| :--- | :--- |
| `pyproject.toml`, `README.md` | Python >= 3.12 packaging, permissive core + `[md]`/`[dev]` extras, project overview |
| `src/boundry/core/runtime.py` | Device/SM-arch/VRAM inspection (`RuntimeInfo`) and adaptive `max_poses_per_batch` sizer |
| `src/boundry/core/types.py` | `HetatmPolicy`, `ResidueId`, `CovalentLink`, `Mutation`, `MutationSet`, `ComplexSpec`, `DdGResult` |
| `src/boundry/core/numbering.py` | Lossless `NumberingMap` (`(chain, resseq, icode) <-> block_idx`) and PDB/mmCIF coordinate write-back |
| `src/boundry/core/prep.py` | `PreparedComplex`, `prepare_complex` (`MSE->MET`, water strip, cropping, disulfides, chain breaks, `HetatmPolicy`), `validate_mutation_set` |
| `src/boundry/scoring/shell.py` | Block-agnostic 8.0 Å heavy-atom shell resolver (`resolve_shell`) and identical-shell grouper (`group_mutations_by_shell`) |
| `src/boundry/scoring/restraints.py` | Sparse PyTorch autograd pairwise $C_\alpha$–$C_\alpha$ harmonic restraints (`<= 9.0 Å`, `coord_dev=0.5`) |
| `src/boundry/scoring/phase2.py` | `Phase2Config`, batched `tmol` `PoseStack` packer, shell-masked Cartesian L-BFGS, rigid unbound separation, dual interface/stability scoring |
| `src/boundry/workflows/score.py`, `src/boundry/__init__.py` | Public `boundry.score_mutations` API (accepting `N=1` default or pre-supplied `PoseStack`) |
| `scripts/smoke_m1_gpu.py` | Self-contained CPU / `flyloft` GPU smoke script verifying SM arch (`sm_80`/`sm_89`/`sm_100`), zero drift, null-mutation check, and 19-AA timing |

---

### Task 1: Package Metadata, Runtime Detection & VRAM Batch Sizer

**Files:**
- Modify: `pyproject.toml`
- Modify: `README.md`
- Create: `src/boundry/core/__init__.py`
- Create: `src/boundry/core/runtime.py`
- Test: `tests/core/test_runtime.py`

**Interfaces:**
- Consumes: none
- Produces:
  - `RuntimeInfo(device: torch.device, device_name: str, vram_bytes: int | None, sm_arch: str | None, has_cuda: bool)`
  - `detect_runtime(device: str | torch.device | None = None) -> RuntimeInfo`
  - `recommend_max_poses_per_batch(n_atoms: int, vram_bytes: int | None, safety_fraction: float = 0.65) -> int`

- [ ] **Step 1: Update `pyproject.toml` and `README.md`**

Update `pyproject.toml` to set `requires-python = ">=3.12"`, fix `Homepage` and `Repository` URLs to `https://github.com/briney/boundry`, add core dependencies (`torch>=2.11`, `tmol`, `biotite>=1.0`, `numpy>=2.0`), `[project.optional-dependencies]` (`md = ["openmm>=8.1", "pdbfixer"]`, `dev = ["pytest>=8.0", "ruff"]`), and configure `[tool.pytest.ini_options]` (`testpaths = ["tests"]`). Replace the placeholder `README.md` with a concise overview linking to `docs/vision.md` and `docs/technical-design.md`.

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


def test_recommend_max_poses_scales_monotonically_across_gpu_tiers():
    n_atoms = 7_500  # ~480-residue Fv + antigen complex
    cpu_batch = recommend_max_poses_per_batch(n_atoms, vram_bytes=None)
    rtx6000 = recommend_max_poses_per_batch(n_atoms, vram_bytes=24 * 1024**3)
    l40s = recommend_max_poses_per_batch(n_atoms, vram_bytes=48 * 1024**3)
    a100 = recommend_max_poses_per_batch(n_atoms, vram_bytes=80 * 1024**3)
    b200 = recommend_max_poses_per_batch(n_atoms, vram_bytes=192 * 1024**3)
    assert 1 <= cpu_batch <= 32
    assert 64 <= rtx6000 < l40s < a100 < b200
    assert b200 >= 1024
```

- [ ] **Step 3: Run test to verify it fails**

Run: `pytest tests/core/test_runtime.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'boundry.core'`

- [ ] **Step 4: Implement `src/boundry/core/runtime.py` and `src/boundry/core/__init__.py`**

Implement `RuntimeInfo`, `detect_runtime`, and `recommend_max_poses_per_batch` using `torch.cuda.get_device_properties(dev)` when `dev.type == "cuda"` (formatting `sm_arch` as `f"sm_{major}{minor}"`, e.g., `sm_80`, `sm_89`, `sm_100`). For `recommend_max_poses_per_batch`, return a bounded CPU default (`min(32, max(4, 200_000 // max(n_atoms, 1)))`) when `vram_bytes is None`, and scale linearly with `(vram_bytes * safety_fraction) / (n_atoms * bytes_per_atom_budget)` clamped to `[16, 4096]` (choosing `bytes_per_atom_budget` so 7,500 atoms lands around ~128–256 on 24 GB, ~256–512 on 48 GB, ~512–1024 on 80 GB, and >= 1024 on 192 GB).

- [ ] **Step 5: Run test to verify it passes**

Run: `pytest tests/core/test_runtime.py -v`
Expected: PASS (2 passed)

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml README.md src/boundry/core/__init__.py src/boundry/core/runtime.py tests/core/test_runtime.py
git commit -m "feat(core): add packaging metadata, runtime detection, and VRAM batch sizer"
```

---

### Task 2: Chemical-Block Core Types, Mutation Parsers & Lossless Antibody `NumberingMap`

**Files:**
- Create: `src/boundry/core/types.py`
- Create: `src/boundry/core/numbering.py`
- Test: `tests/core/test_types_and_numbering.py`

**Interfaces:**
- Consumes: none
- Produces:
  - `HetatmPolicy(StrEnum)`: `STRICT`, `WARN_AND_STRIP`, `PRESERVE`
  - `ResidueId(chain: str, resseq: int, icode: str = "")` (frozen, hashable, `.format() -> str`)
  - `CovalentLink(block_a: int, atom_a: str, block_b: int, atom_b: str, link_type: str)`
  - `Mutation(residue_id: ResidueId, wt_block: str, mut_block: str)` (canonical 3-letter upper-case block names; accepts 1-letter AA shorthands via `parse_mutation`)
  - `MutationSet(mutations: tuple[Mutation, ...], label: str | None = None)`
  - `parse_mutation(spec: str) -> Mutation` and `parse_mutation_set(spec: str) -> MutationSet`
  - `ComplexSpec(structure_path: Path, paratope_chains: tuple[str, ...], antigen_chains: tuple[str, ...], crop_mode: Literal["none", "chains", "domains"] = "chains", crop_radius_angstrom: float | None = None)`
  - `DdGResult(mutation_set: MutationSet, ddg_raw: float, ddg_gam: float | None, ddg_stability_raw: float, ddg_std: float, ddg_sem: float, ddg_median: float, per_frame_ddg: list[float], per_term_interface_deltas: dict[str, float], per_term_stability_deltas: dict[str, float])`
  - `NumberingMap.from_atom_array(atom_array: biotite.structure.AtomArray) -> NumberingMap` with `.to_index(ResidueId) -> int`, `.to_residue_id(int) -> ResidueId`, `.block_types -> tuple[str, ...]`, and `.write_pdb(atom_array, coords, path: Path) -> None`

- [ ] **Step 1: Write failing tests in `tests/core/test_types_and_numbering.py`**

```python
import numpy as np
import pytest
from pathlib import Path
import biotite.structure as struc
from boundry.core.types import (
    ComplexSpec, CovalentLink, DdGResult, HetatmPolicy, Mutation, MutationSet,
    ResidueId, parse_mutation, parse_mutation_set,
)
from boundry.core.numbering import NumberingMap


def test_parse_mutation_insertion_code_and_multi_mutation():
    m = parse_mutation("H:Y100AW")
    assert m == Mutation(ResidueId("H", 100, "A"), wt_block="TYR", mut_block="TRP")
    ms = parse_mutation_set("H:Y100AW,L:S91A")
    assert len(ms.mutations) == 2
    assert ms.mutations[1] == Mutation(ResidueId("L", 91, ""), wt_block="SER", mut_block="ALA")


def test_parse_mutation_negative_resseq_and_3letter_blocks():
    m = parse_mutation("A:G-2A")
    assert m == Mutation(ResidueId("A", -2, ""), wt_block="GLY", mut_block="ALA")
    m3 = parse_mutation("H:TYR100ATRP")
    assert m3 == Mutation(ResidueId("H", 100, "A"), wt_block="TYR", mut_block="TRP")


def test_numbering_map_preserves_chothia_insertion_order_and_glycan_blocks(tmp_path: Path):
    # Review Focus #1: H:-1, H:100, H:100A, H:100B, H:101, plus attached NAG block
    spec = [("H", -1, "", "GLU", False), ("H", 100, "", "ALA", False),
            ("H", 100, "A", "TYR", False), ("H", 100, "B", "GLY", False),
            ("H", 101, "", "ASP", False), ("H", 301, "", "NAG", True)]
    atoms = []
    for idx, (ch, num, ic, resn, het) in enumerate(spec):
        atoms.append(struc.Atom([float(idx), 0.0, 0.0], chain_id=ch, res_id=num,
                                ins_code=ic, res_name=resn, atom_name="CA" if not het else "C1",
                                element="C", hetero=het))
    arr = struc.array(atoms)
    nmap = NumberingMap.from_atom_array(arr)

    assert len(nmap) == 6
    assert [nmap.to_residue_id(i) for i in range(6)] == [
        ResidueId("H", -1, ""), ResidueId("H", 100, ""), ResidueId("H", 100, "A"),
        ResidueId("H", 100, "B"), ResidueId("H", 101, ""), ResidueId("H", 301, ""),
    ]
    assert nmap.block_types[5] == "NAG"
    assert nmap.to_index(ResidueId("H", 100, "A")) == 2
    assert nmap.to_index(ResidueId("H", 101, "")) == 4

    out_pdb = tmp_path / "roundtrip.pdb"
    shifted = arr.coord + np.array([1.5, 0.0, 0.0], dtype=np.float32)
    nmap.write_pdb(arr, shifted, out_pdb)
    text = out_pdb.read_text()
    assert "100A" in text and "100B" in text and "NAG" in text
    assert text.index("100A") < text.index("100B") < text.index(" 101 ")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/core/test_types_and_numbering.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'boundry.core.types'`

- [ ] **Step 3: Implement `src/boundry/core/types.py` and `src/boundry/core/numbering.py`**

Implement all frozen dataclasses and parsers in `types.py` using regex `^(?P<chain>[^:]+):(?P<wt>[A-Za-z]{1}|[A-Za-z]{3})(?P<resseq>-?\d+)(?P<icode>[A-Za-z]?)(?P<mut>[A-Za-z]{1}|[A-Za-z]{3})$` with standard 1-to-3 AA conversion when length is 1 and pass-through uppercase when length is 3. Implement `NumberingMap` in `numbering.py` by iterating `biotite.structure.get_residue_starts(atom_array)` in exact array order (never re-sorting by `(chain, resseq, icode)`), and writing PDB output via `biotite.structure.io.pdb.PDBFile` preserving original `chain_id`, `res_id`, `ins_code`, `res_name`, and `hetero` fields.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/core/test_types_and_numbering.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add src/boundry/core/types.py src/boundry/core/numbering.py tests/core/test_types_and_numbering.py
git commit -m "feat(core): add chemical-block types, mutation parser, and lossless NumberingMap"
```

---

### Task 3: Structure Preparation, Chain-Break / `HetatmPolicy` Enforcement & WT Mutation Validation

**Files:**
- Create: `src/boundry/core/prep.py`
- Test: `tests/core/test_prep.py`

**Interfaces:**
- Consumes: `ComplexSpec`, `CovalentLink`, `HetatmPolicy`, `MutationSet`, `ResidueId` (`core/types.py`); `NumberingMap` (`core/numbering.py`)
- Produces:
  - Exceptions: `InterfaceHetatmError(ValueError)`, `InterfaceChainBreakError(ValueError)`, `WildTypeMismatchError(ValueError)`
  - `PreparedComplex(atom_array: biotite.structure.AtomArray, numbering_map: NumberingMap, block_types: tuple[str, ...], is_polymer: np.ndarray, paratope_block_indices: frozenset[int], antigen_block_indices: frozenset[int], covalent_links: tuple[CovalentLink, ...], chain_break_after_indices: frozenset[int])`
  - `prepare_complex(spec: ComplexSpec, hetatm_policy: HetatmPolicy = HetatmPolicy.STRICT, interface_hetatm_cutoff: float = 5.0) -> PreparedComplex`
  - `validate_mutation_set(prepared: PreparedComplex, mutation_set: MutationSet, allow_interface_breaks: bool = False, break_radius_angstrom: float = 8.0) -> None`

- [ ] **Step 1: Write failing tests in `tests/core/test_prep.py`**

Write synthetic PDB helper fixtures covering:
1. `test_prepare_complex_maps_mse_strips_water_and_crops_unused_chains`: verifies `MSE -> MET`, `HOH` removed, non-partner chain `Z` dropped under `crop_mode="chains"`, and disulfide `CYS-SG` (`<= 2.3 Å`) recorded in `covalent_links` with `link_type="disulfide"`.
2. `test_prepare_complex_interface_hetatm_policies` (**Review Focus #3**): places a `NAG` (or `ZN`) atom within `3.5 Å` of the opposing partner and asserts:
   - `HetatmPolicy.STRICT` raises `InterfaceHetatmError`,
   - `HetatmPolicy.WARN_AND_STRIP` emits a `caplog` warning and strips the HETATM block,
   - `HetatmPolicy.PRESERVE` retains the `NAG` block (`is_polymer[idx] == False`, `"NAG" in prepared.block_types`) and records an `ASN-ND2 -> NAG-C1` covalent link (`<= 1.8 Å`) in `prepared.covalent_links`.
3. `test_validate_mutation_set_wt_mismatch_raises` (**Review Focus #2**): requests `H:Y100AW` when `H:100A` is `PHE` and asserts `WildTypeMismatchError` contains `"H:100A"`, `"TYR"`, and `"PHE"`.
4. `test_validate_mutation_set_interface_chain_break_enforcement`: introduces a `6.0 Å` `C -> N` peptide gap inside `8.0 Å` of a target mutation and asserts `InterfaceChainBreakError` when `allow_interface_breaks=False`, and passes when `allow_interface_breaks=True`.
5. `test_prepare_complex_domain_crop_drops_distal_antigen_residues`: under `crop_mode="domains", crop_radius_angstrom=10.0`, verifies distal antigen residues > 10 Å from paratope are dropped while interface residues remain intact.

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/core/test_prep.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'boundry.core.prep'`

- [ ] **Step 3: Implement `src/boundry/core/prep.py`**

Use `biotite.structure.io` (auto-detecting `.pdb` vs `.cif`/`.mmcif`) to load coordinates, take model 0 and highest-occupancy altlocs, strip `HOH`/`WAT`/`DOD`, convert `MSE -> MET` (renaming atom `SE -> SD`, element `Se -> S`), filter chains for `crop_mode="chains"` (or retain residues within `crop_radius_angstrom` of paratope for `crop_mode="domains"`), classify non-water HETATMs within `interface_hetatm_cutoff` (`5.0 Å`) of any opposing-partner heavy atom under `HetatmPolicy`, detect `SG–SG` disulfides (`<= 2.3 Å`) and `ASN-ND2–NAG-C1` / `SER/THR-OG–O-glycan-C1` covalent links (`<= 1.8 Å`), and detect intra-chain peptide breaks (`C(i)–N(i+1) > 1.8 Å` or `CA(i)–CA(i+1) > 4.5 Å`). Implement `validate_mutation_set` checking residue existence, WT block match, and 8.0 Å proximity to any `chain_break_after_indices` flanking residue.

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

```python
import torch
from boundry.core.types import parse_mutation_set
from boundry.scoring.shell import ShellGroup, group_mutations_by_shell, resolve_shell


def test_resolve_shell_takes_union_across_ensemble_frames_including_non_polymer_blocks():
    # 2 frames, 4 blocks: block 0 at origin, block 1 at 7.0 Å in frame 0 (9.0 in frame 1),
    # block 2 (e.g. NAG glycan) at 9.5 Å in frame 0 (7.5 in frame 1), block 3 always at 20 Å.
    coords = torch.tensor([
        [[0.0, 0.0, 0.0], [7.0, 0.0, 0.0], [9.5, 0.0, 0.0], [20.0, 0.0, 0.0]],
        [[0.0, 0.0, 0.0], [9.0, 0.0, 0.0], [7.5, 0.0, 0.0], [20.0, 0.0, 0.0]],
    ], dtype=torch.float32)
    block_idx = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    shell = resolve_shell(coords, block_idx, target_block_indices=[0], radius_angstrom=8.0)
    assert shell == frozenset({0, 1, 2})


def test_group_mutations_by_shell_amortizes_19_single_site_substitutions(dummy_numbering_map):
    # 19 substitutions at H:100A collapse into 1 ShellGroup; 1 substitution at distant site forms a 2nd group
    aas = "ACDEFGHIKLMNPQRSTVW"
    site_muts = [parse_mutation_set(f"H:Y100A{aa}") for aa in aas]
    other_mut = parse_mutation_set("A:G50A")
    coords = torch.tensor([[[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [30.0, 0.0, 0.0]]])
    block_idx = torch.tensor([0, 1, 2])
    groups = group_mutations_by_shell(site_muts + [other_mut], dummy_numbering_map, coords, block_idx)
    assert len(groups) == 2
    assert sorted(len(g.mutation_sets) for g in groups) == [1, 19]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/scoring/test_shell.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'boundry.scoring'`

- [ ] **Step 3: Implement `src/boundry/scoring/shell.py` and `src/boundry/scoring/__init__.py`**

Compute pairwise distances via `torch.cdist` between target heavy atoms and all heavy atoms per frame `[N, A_target, A_all]`, take `(dists <= radius_angstrom).any(dim=(0, 1))`, and collect unique `heavy_block_idx` entries plus `target_block_indices`. Group `MutationSet`s deterministically preserving first-seen shell order.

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
  - `CaPairRestraints` (`@dataclass` / `torch.nn.Module`):
    - `CaPairRestraints.from_reference_coords(ref_coords: torch.Tensor, ca_atom_indices: torch.Tensor, ca_block_indices: torch.Tensor, shell_indices: frozenset[int], max_distance: float = 9.0, coord_dev: float = 0.5, weight: float = 1.0) -> CaPairRestraints`
    - `__call__(coords: torch.Tensor, frame_indices: torch.Tensor | None = None) -> torch.Tensor` returning shape `[B]` restraint energies anchored per-frame to `ref_coords`

- [ ] **Step 1: Write failing tests in `tests/scoring/test_restraints.py`**

```python
import torch
from boundry.scoring.restraints import CaPairRestraints


def test_restraints_include_intra_and_cross_pairs_touching_shell_and_exclude_exterior_pairs():
    # 4 CA atoms: 0 (shell, paratope), 1 (shell, antigen @ 6 Å), 2 (exterior @ 7 Å from 0), 3 (exterior @ 6 Å from 2, 13 Å from 0)
    ref = torch.tensor([[[0.0, 0.0, 0.0], [6.0, 0.0, 0.0], [-7.0, 0.0, 0.0], [-13.0, 0.0, 0.0]]], dtype=torch.float64)
    ca_atoms = torch.tensor([0, 1, 2, 3])
    ca_blocks = torch.tensor([0, 1, 2, 3])
    cst = CaPairRestraints.from_reference_coords(ref, ca_atoms, ca_blocks, shell_indices=frozenset({0, 1}), max_distance=9.0)
    # Pairs: (0,1)=6Å, (0,2)=7Å included; (2,3)=6Å exterior-only excluded; (1,2)=13Å > 9Å excluded
    assert cst.num_pairs == 2
    assert torch.allclose(cst(ref), torch.zeros(1, dtype=torch.float64))


def test_restraints_se3_invariance_and_analytic_gradients():
    torch.manual_seed(0)
    ref = torch.randn(2, 6, 3, dtype=torch.float64) * 3.0
    ca_atoms = torch.arange(6)
    ca_blocks = torch.arange(6)
    cst = CaPairRestraints.from_reference_coords(ref, ca_atoms, ca_blocks, shell_indices=frozenset({0, 1, 2}))

    perturbed = (ref + 0.3 * torch.randn_like(ref)).requires_grad_(True)
    # 90-degree rotation + translation
    rot = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64)
    shifted = perturbed @ rot.T + torch.tensor([12.0, -5.0, 3.0], dtype=torch.float64)
    assert torch.allclose(cst(perturbed), cst(shifted), atol=1e-10)
    assert torch.autograd.gradcheck(lambda x: cst(x).sum(), (perturbed,), eps=1e-6, atol=1e-5)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/scoring/test_restraints.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'boundry.scoring.restraints'`

- [ ] **Step 3: Implement `src/boundry/scoring/restraints.py`**

Build unique upper-triangle index pairs `(i < j)` where `d_ij <= max_distance` on any reference frame and `(ca_block_indices[i] in shell_indices) or (ca_block_indices[j] in shell_indices)`. Store `ref_dists: [N_frames, P]` and evaluate `weight * (((coords[:, atom_i] - coords[:, atom_j]).norm(dim=-1) - ref_dists[frame_idx]) / coord_dev).pow(2).sum(dim=-1)` (clamping distance norm epsilon `1e-8` inside `sqrt` for safe gradients).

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

Create a tiny two-chain helical/peptide interface PDB fixture (~16 residues total, 8 per chain, fast on CPU) and write 4 tests pinning Review Focus #4 & #5 and core physics invariants:
1. `test_null_mutation_zero_ddg_and_zero_exterior_drift` (**Review Focus #4**): runs a `WT -> WT` self-mutation on a 2-frame ensemble (`N=2`, deterministic seed) and asserts `stats.max_abs_exterior_drift == 0.0`, `abs(res.ddg_raw) < 1e-4`, `abs(res.ddg_stability_raw) < 1e-4`, and `res.ddg_gam is None`.
2. `test_dual_interface_and_stability_term_separation`: runs a steric mutation (e.g., `ALA -> TRP` at the interface) and asserts:
   - One-body / intra-only terms (`fa_dun_rot`, `cart_bonded`/`gen_bonded`, `rama_prepro`, `ref`) are **absent** from `res.per_term_interface_deltas` and **present** in `res.per_term_stability_deltas`,
   - `res.ddg_raw` equals the sum of `res.per_term_interface_deltas.values()` (weighted) within `1e-4`,
   - Restraint energy `E_cst` does NOT appear in either delta dict.
3. `test_shared_shell_runs_wt_branch_once_across_all_19_substitutions` (**Review Focus #4**): passes all 19 non-WT amino acids at one interface position and asserts `stats.wt_shell_evaluations == 1` and `len(results) == 19`.
4. `test_chunked_posestack_matches_unchunked_exactly` (**Review Focus #5**): runs 2 frames $\times$ 2 mutants with `max_poses_per_batch=2` vs. `max_poses_per_batch=64` (same seed) and asserts `ddg_raw`, `ddg_stability_raw`, `per_frame_ddg`, `per_term_interface_deltas`, and `per_term_stability_deltas` match within `1e-5`.

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/scoring/test_phase2.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'boundry.scoring.phase2'`

- [ ] **Step 3: Implement `src/boundry/scoring/phase2.py`**

Key implementation contract (inspect installed `tmol` package API directly during execution to bind exact module paths for `tmol.beta2016_score_function`, `tmol.pack`, `tmol.pose.pose_stack_builder`, and whole-pose per-term scoring):
1. Validate every `MutationSet` via `validate_mutation_set`, then group by identical 8.0 Å shell via `group_mutations_by_shell`.
2. For each `ShellGroup`:
   - Build `CaPairRestraints` anchored to each ensemble frame's pre-Phase-2 coordinates.
   - **WT branch (executed once per `ShellGroup`):** Repack blocks in `shell_indices` (`NATAA`), lock exterior (`NATRO`), minimize in Cartesian space using L-BFGS (with `E_beta2016(coords) + E_cst(coords)` and gradient hook zeroing `grad[:, ~shell_atom_mask, :] = 0.0` so exterior atoms have exact `0.0` displacement), then evaluate unrestrained `beta2016` per-term bound energies and rigid-translated (`+10,000 Å` on `antigen_block_indices`) unbound energies.
   - **Mutant branch (chunked by `max_poses_per_batch`):** For each chunk of `(mutant, frame)` pairs, mutate target blocks via `PackerTask`, repack `shell_indices`, run the exact same shell-masked Cartesian L-BFGS + unrestrained bound/unbound per-term scoring, and compute `ΔΔE_t_iface` (restricting `per_term_interface_deltas` to surviving inter-partner terms) and `ΔE_t_unbound` (`per_term_stability_deltas` & `ddg_stability_raw`).
   - Track `max_abs_exterior_drift` across all evaluated poses and `wt_shell_evaluations`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/scoring/test_phase2.py -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Commit**

```bash
git add src/boundry/scoring/phase2.py tests/scoring/test_phase2.py
git commit -m "feat(scoring): implement batched tmol Phase-2 packer, shell-masked L-BFGS, and dual ddG engine"
```

---

### Task 7: Public `boundry.score_mutations` Entrypoint & `flyloft` Multi-GPU Smoke Script

**Files:**
- Create: `src/boundry/workflows/__init__.py`
- Create: `src/boundry/workflows/score.py`
- Modify: `src/boundry/__init__.py`
- Create: `scripts/smoke_m1_gpu.py`
- Test: `tests/workflows/test_score_m1.py`

**Interfaces:**
- Consumes: `ComplexSpec`, `DdGResult`, `HetatmPolicy`, `MutationSet`, `parse_mutation_set` (`core/types.py`); `detect_runtime` (`core/runtime.py`); `prepare_complex` (`core/prep.py`); `Phase2Config`, `build_pose_stack_from_prepared`, `score_phase2_ensemble` (`scoring/phase2.py`)
- Produces:
  - `boundry.score_mutations(complex_spec: ComplexSpec, mutations: Sequence[MutationSet | str], *, ensemble_pose_stack=None, phase2_config: Phase2Config | None = None, hetatm_policy: HetatmPolicy = HetatmPolicy.STRICT, allow_interface_breaks: bool = False, device: str | torch.device | None = None) -> list[DdGResult]`
  - `scripts/smoke_m1_gpu.py` CLI (`--pdb`, `--paratope-chains`, `--antigen-chains`, `--site`, `--device`)

- [ ] **Step 1: Write failing tests in `tests/workflows/test_score_m1.py`**

```python
from pathlib import Path
import subprocess, sys
import boundry
from boundry.core.types import ComplexSpec, DdGResult


def test_score_mutations_end_to_end_default_single_frame_cpu(mini_interface_pdb: Path):
    spec = ComplexSpec(structure_path=mini_interface_pdb, paratope_chains=("H",), antigen_chains=("A",))
    results = boundry.score_mutations(spec, ["H:A3A", "H:A3W"], device="cpu")
    assert len(results) == 2
    assert all(isinstance(r, DdGResult) for r in results)
    assert abs(results[0].ddg_raw) < 1e-4
    assert isinstance(results[1].ddg_stability_raw, float)


def test_smoke_script_runs_on_cpu(mini_interface_pdb: Path):
    proc = subprocess.run(
        [sys.executable, "scripts/smoke_m1_gpu.py", "--pdb", str(mini_interface_pdb),
         "--paratope-chains", "H", "--antigen-chains", "A", "--site", "H:3", "--device", "cpu"],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "max_abs_exterior_drift=0.0" in proc.stdout
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/workflows/test_score_m1.py -v`
Expected: FAIL with `AttributeError: module 'boundry' has no attribute 'score_mutations'`

- [ ] **Step 3: Implement `src/boundry/workflows/score.py`, update `src/boundry/__init__.py`, and create `scripts/smoke_m1_gpu.py`**

In `workflows/score.py`, normalize string mutations via `parse_mutation_set`, prepare the complex via `prepare_complex`, build an `N=1` initially $C_\alpha$–$C_\alpha$-restrained minimized `PoseStack` when `ensemble_pose_stack is None`, call `score_phase2_ensemble`, and return the `list[DdGResult]`. Re-export `score_mutations`, `ComplexSpec`, `Mutation`, `MutationSet`, `ResidueId`, `HetatmPolicy`, `Phase2Config`, and `DdGResult` in `src/boundry/__init__.py`. Build `scripts/smoke_m1_gpu.py` using `argparse` to report `detect_runtime` (`device_name`, `sm_arch`, `vram_bytes`), verify null-mutation & zero exterior drift, and time a full 19-AA saturation scan at `--site`—ready for direct `flyloft job submit` validation on `bcr` (A100/L40S) and `coreweave-alava`/`coreweave-barcelona` (B200).

- [ ] **Step 4: Run full M1 test suite**

Run: `pytest tests/ -v`
Expected: PASS (all unit and CPU integration tests pass)

- [ ] **Step 5: Commit**

```bash
git add src/boundry/__init__.py src/boundry/workflows/__init__.py src/boundry/workflows/score.py scripts/smoke_m1_gpu.py tests/workflows/test_score_m1.py
git commit -m "feat(workflows): add public score_mutations entrypoint and flyloft GPU smoke script"
```
