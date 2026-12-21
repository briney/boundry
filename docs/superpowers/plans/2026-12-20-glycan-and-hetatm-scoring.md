# Glycan-Aware and Non-Water HETATM Interface Scoring Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Enable end-to-end `--hetatm-policy preserve` interface $\Delta\Delta G$ scoring and optimization for covalent `N`-/`O`-glycans, free reducing `GLYCAM_06j-1` oligosaccharides, and monatomic structural ions across all protocols/modes (including OpenMM MD `gbn2`/`tip3pfb` and `--mode accurate`), plus arbitrary organic small-molecule cofactors in pure-`tmol` modes (`fast`/`default`).

**Architecture:** Propagate partner ownership transitively across `glycosidic` `CovalentLink` components before cropping and expand 8.0 Å Phase-2 shells / 12.0 Å Phase-1 active regions atomically over `glycosidic` trees (with rigid co-rotation in Protocol B Backrub). Cache one deterministic `tmol` `PoseBuildContext` (`prepare_ligands=True, ligand_seed=0`) per `(PreparedComplex, device)` with `find_additional_metal_coordination=False` so structural metals behave as non-bonded point-charge blocks matching OpenMM, and bridge OpenMM MD via native `amber14/GLYCAM_06j-1.xml` + `amber14/tip3pfb.xml` templates with a `<1 ms` pure-Python preflight validator and Issue `#12` small-molecule seam.

**Tech Stack:** Python 3.12, `torch>=2.11`, `tmol==1.1.0` (bundled `rdkit` + `atomworks`), `biotite`, `openmm>=8.1`, `pdbfixer`, `pytest-xdist`, `ruff`, `ty`.

**Spec:** `docs/superpowers/specs/2026-12-20-glycan-and-hetatm-scoring-design.md`

## Global Constraints

- **Zero new dependencies:** Stay strictly within existing dependencies (`torch>=2.11`, `tmol==1.1.0`, `biotite`, `openmm>=8.1`, `pdbfixer`).
- **Protein-only backward compatibility:** `HetatmPolicy.STRICT` remains the default policy; protein-only and disulfide-only complexes (`glycosidic` links empty, `np.all(prepared.is_polymer)`) must keep bit-for-bit identical `ShellGroup`s, `active_region_indices`, `EnsembleCache` v2 keys, and trajectories.
- **Git hygiene:** Never modify, stage, or commit untracked workspace files `AGENTS.md` or `CLAUDE.md`; always `git add` explicit file paths.
- **Offline CPU CI gate:** Every task must pass `.venv/bin/ruff check src tests`, `.venv/bin/ty check --python .venv src tests`, and targeted `.venv/bin/pytest` offline on CPU.
- **Lossless numbering & CLI hygiene:** Original `(chain, resseq, icode)` numbering, multi-character mmCIF chain IDs, and strict `stdout`/`stderr` separation must be preserved throughout.

## Review Focus

1. **Multi-character mmCIF oligosaccharide chain IDs (`AA`, `BA`) entering OpenMM MD (`--mode accurate` / `A-gbn2` / `D-gbn2`):** `_write_prepared_pdb_for_pdbfixer` must map `>1`-character chain IDs to temporary 1-character surrogates for `PDBFixer` while inserting `TER` on true `prepared.numbering_map` chain boundaries and restoring original multi-character chain IDs in `_solute_frames_to_pose_stack` (pinned in **Task 3**: `test_openmm_md_multichar_mmcif_glycan_chain_roundtrip`).
2. **Free reducing ketose sialic acid (`SIA` / `SLB` with free anomeric `O2`) in OpenMM MD:** Splitting `SIA`/`SLB` `O2` into OpenMM's `ROH` template requires naming the `ROH` oxygen `O1` inside OpenMM `Topology` (`ROH` has atoms `O1`, `HO1`) and renaming it back to `O2` on `SIA`/`SLB` when folding `ROH` back in `_solute_frames_to_pose_stack` (pinned in **Task 3**: `test_openmm_md_free_reducing_sialic_acid_o2_roh_roundtrip`).
3. **Custom non-CCD organic ligand (`>3`-char or unknown 3-char residue name with zero Biotite CCD bonds) across multi-frame `tmol` & `.cif` export:** `_populate_nonpolymer_bonds` must infer intra-residue single bonds from covalent-radii distances when `connect_via_residue_names` yields zero bonds for a multi-atom non-polymer block, and `optimize_interface` must auto-switch to `lead_<k>.cif` without PDB 3-char/1-char crashes (pinned in **Task 2**: `test_multi_frame_custom_non_ccd_organic_ligand_distance_bond_fallback` and **Task 4**: `test_optimize_auto_switches_to_cif_for_multichar_chains_and_4char_ligands`).
4. **Orphaned/truncated sugar missing both an incoming glycosidic bond and free reducing `O1`/`O2` (e.g., after `_strip_incomplete_polymer_blocks` drops an incomplete host `ASN`):** Must drop cleanly if on an unreferenced glycan chain under `crop_mode="chains"`, and if on an antigen chain under OpenMM modes must fail fast in `validate_openmm_nonpolymers` with an actionable `ValidationError` naming the broken anomeric carbon rather than crashing inside OpenMM `createSystem` (pinned in **Task 1**: `test_orphaned_separate_chain_glycan_dropped_when_incomplete_host_asn_stripped` and **Task 3**: `test_unlinked_glycan_missing_anomeric_o1_fails_preflight_cleanly`).
5. **Cross-interface structural metal ion (`CA²⁺` / `ZN²⁺`) contacting a mutated CDR residue:** Passing `find_additional_metal_coordination=False` in `tmol` must allow mutating the metal-adjacent CDR residue (`PackerPalette` packable) and keep `ddg_stability_raw` bounded (`abs(ddg_stability_raw) < 50.0` REU) without stretching a covalent `:metal_*` bond across `+10,000 Å` unbound translation (pinned in **Task 2**: `test_cross_interface_calcium_bridge_allows_cdr_mutation_without_unbound_explosion`).

## File Map

| File | Responsibility | Task |
| :--- | :--- | :--- |
| `src/boundry/core/prep.py` | Aldose/ketose glycosidic detection (`1.85 Å`, single-closest donor), leaving `O1`/`O2`+H cleanup, glycosidic-scoped transitive partner BFS, cropping atomic tree rescue, transitive HETATM policy | Task 1 |
| `src/boundry/scoring/shell.py` | `expand_glycosidic_components` and optional `covalent_links=` atomic tree expansion in `resolve_shell` / `group_mutations_by_shell` | Task 2 |
| `src/boundry/ensembles/base.py` | Atomic glycosidic tree expansion in `resolve_interface_active_region` | Task 2 |
| `src/boundry/ensembles/tmol_backrub.py` | Rigid co-rotation of interior glycosylated host + attached glycan tree in `enumerate_backrub_segments` | Task 2 |
| `src/boundry/scoring/phase2.py` | `_populate_nonpolymer_bonds` (non-CCD distance fallback), cached `_get_or_build_pose_context`, `find_additional_metal_coordination=False`, shell `covalent_links=` wiring | Task 2 |
| `src/boundry/ensembles/_glycam.py` | Single-source-of-truth GLYCAM CCD/linkage/ion tables, zero-OpenMM-import `validate_openmm_nonpolymers`, `_register_small_molecule_templates` seam, OpenMM topology/template/ROH helpers | Task 3 |
| `src/boundry/ensembles/openmm_md.py` | Multi-char chain surrogate PDBFixer export, `GLYCAM_06j-1.xml` + `tip3pfb.xml` force-field stack, per-block residue grouping, glycan/free-sugar/ion restraints, cached-context frame extraction | Task 3 |
| `src/boundry/workflows/score.py` | `validate_openmm_nonpolymers` preflight (including pre-Stage-1 `--mode accurate`) and shell `covalent_links=` wiring | Task 4 |
| `src/boundry/workflows/design.py` | Non-polymer CCD name preservation in export, atomic `.cif` writer in `materialize_lead_pdb`, shell `covalent_links=` wiring | Task 4 |
| `src/boundry/workflows/optimize.py` | `validate_openmm_nonpolymers` preflight, shell `covalent_links=` wiring, auto-`.cif` lead filenames for `>1`-char chains / `>3`-char block names | Task 4 |
| `tests/fixtures/6wps_s309_rbd_n343.pdb` & `tests/workflows/test_glycan_6wps_integration.py` | Authentic offline SAbDab `6WPS` S309 + RBD `N343` proteoglycan fixture and end-to-end OpenMM MD + `tmol` integration suite | Task 5 |
| `docs/technical-design.md` & `src/boundry/data/manual/{overview,cli,protocols,workflows}.md` | User and agent-facing documentation for `--hetatm-policy preserve` tiers | Task 5 |

---

### Task 1: Glycosidic Covalent-Link Graph, Leaving-Atom Cleanup & Transitive Partner Inheritance

**Files:**
- Modify: `src/boundry/core/prep.py:37-837`
- Test: `tests/core/test_prep.py`

**Interfaces:**
- Consumes: `ComplexSpec`, `CovalentLink`, `HetatmPolicy`, `ResidueId` (`boundry.core.types`); `NumberingMap`, `residue_starts` (`boundry.core.numbering`).
- Produces: Updated `prepare_complex(spec: ComplexSpec, hetatm_policy: HetatmPolicy = HetatmPolicy.STRICT, interface_hetatm_cutoff: float = 5.0) -> PreparedComplex` with:
  - `_GLYCOSIDIC_CUTOFF_ANGSTROM = 1.85`, `_LEAVING_H_CUTOFF_ANGSTROM = 1.25`, `_KETOSE_RESNAMES = frozenset({"SIA", "SLB"})`, `_SUGAR_LINK_OXYGENS = ("O1", "O2", "O3", "O4", "O6", "O7", "O8", "O9")`.
  - Aldose `C1` and ketose `C2` detection (`SIA`/`SLB` or `{"C1", "O1A", "O1B", "C2", "O6"}`), single-closest donor selection within `1.85 Å` (excluding ring `O5` on aldoses / `O6` on ketoses and same-block atoms), leaving `O1`/`O2` + H (`<= 1.25 Å`) stripping on linked child sugars with a prep warning.
  - Glycosidic-only transitive partner BFS before cropping (raising `ValidationError` on inter-partner `glycosidic` cross-links while leaving `disulfide` semantics unchanged), unpartitioned HETATM `ValidationError` under `crop_mode="none"` + `HetatmPolicy.PRESERVE`, atomic `glycosidic` tree rescue + final `pad -> stitch` pass under `crop_mode="domains"`, and transitive partner classification in `_enforce_hetatm_policy` and final `PreparedComplex.{paratope,antigen}_block_indices`.

- [ ] **Step 1: Write the failing tests in `tests/core/test_prep.py`**

Add five tests covering separate-chain branched N-glycan inheritance, ketose `C2` & leaving-atom cleanup, inter-partner `glycosidic` vs `disulfide` scoping, unpartitioned HETATM rejection under `crop_mode="none"`, and orphaned glycan cleanup after incomplete host stripping:

```python
def test_separate_chain_branched_nglycan_inherits_antigen_in_chains_and_domains_modes(
    tmp_path: Path,
) -> None:
    # Build synthetic PDB: paratope H:1-3, antigen A:1-6 with ASN at A:4,
    # separate-chain branched N-glycan D:1(NAG)-D:2(NAG)-D:3(BMA)-D:4(MAN) + D:5(FUC)
    # bonded to A:4 ND2 (1.45 A), plus unrelated chain Z:1-2 with glycan Y:1(NAG).
    # Verify:
    # 1) crop_mode="chains", hetatm_policy=PRESERVE keeps A + D in antigen_block_indices, drops Z + Y.
    # 2) crop_mode="chains", hetatm_policy=STRICT raises InterfaceHetatmError naming D:* sugar.
    # 3) crop_mode="chains", hetatm_policy=WARN_AND_STRIP strips D sugars cleanly with warning.
    # 4) crop_mode="domains" with radius touching only distal D:4(MAN) rescues entire A:4 + D:1..5 tree
    #    and pads A:4 so it is not an isolated 1-residue polymer island.
    ...


def test_ketose_sialic_acid_c2_link_and_residual_leaving_o1_o2_stripping(
    tmp_path: Path,
) -> None:
    # Chain A:1-3 (ASN at A:2) -> D:1(XYS, C1-ND2 1.83 A, carries residual O1 + HO1 within 1.0 A)
    # -> D:2(SIA, C2-O3 1.44 A, carries residual O2 + HO2 within 1.0 A)
    # plus a second decoy donor oxygen at 1.84 A to verify single-closest donor selection.
    # Assert: exactly 2 glycosidic links (A:2 ND2->D:1 C1 and D:1 O3->D:2 C2),
    # D:1 has no O1/HO1, D:2 has no O2/HO2, and prepared.warnings records leaving-atom stripping.
    ...


def test_inter_partner_glycosidic_link_raises_while_inter_partner_disulfide_succeeds(
    tmp_path: Path,
) -> None:
    # 1) Sugar D:1 bonded to both H:2(ASN:ND2) and A:2(SER:OG) via glycosidic links -> ValidationError.
    # 2) Protein-only H:2(CYS:SG) bonded to A:2(CYS:SG) (2.05 A disulfide) -> prepares cleanly with
    #    1 disulfide link and unchanged paratope/antigen partition.
    ...


def test_unpartitioned_hetatm_in_crop_mode_none_preserve_raises_validation_error(
    tmp_path: Path,
) -> None:
    # Free ZN on chain X with paratope=("H",), antigen=("A",), crop_mode="none", PRESERVE ->
    # raises ValidationError mentioning chain X and crop_mode='chains'.
    ...


def test_orphaned_separate_chain_glycan_dropped_when_incomplete_host_asn_stripped(
    tmp_path: Path,
) -> None:
    # Antigen A:2(ASN) is missing mainchain C atom so _strip_incomplete_polymer_blocks removes it;
    # separate-chain D:1(NAG) bonded to A:2 ND2 loses its host and is dropped cleanly under
    # crop_mode="chains", hetatm_policy=PRESERVE without crashing or leaking into antigen_block_indices.
    ...
```

- [ ] **Step 2: Run targeted tests to verify they fail**

Run: `/home/bryanbriney/git/boundry/.venv/bin/pytest tests/core/test_prep.py -k "separate_chain_branched_nglycan or ketose_sialic_acid or inter_partner_glycosidic or unpartitioned_hetatm or orphaned_separate_chain" -v`
Expected: FAIL (separate-chain `D` dropped by raw `chain_id` cropping, `SIA:C2` undetected, leaving atoms retained, unpartitioned HETATM allowed).

- [ ] **Step 3: Implement covalent-link graph, leaving-atom cleanup, and transitive partner propagation in `src/boundry/core/prep.py`**

Implement in `src/boundry/core/prep.py`:
- Update `_GLYCOSIDIC_CUTOFF_ANGSTROM = 1.85`, add `_LEAVING_H_CUTOFF_ANGSTROM = 1.25`, `_KETOSE_RESNAMES = frozenset({"SIA", "SLB"})`, and `_SUGAR_LINK_OXYGENS = ("O1", "O2", "O3", "O4", "O6", "O7", "O8", "O9")`.
- Add `_is_ketose_sugar_block(atom_array: struc.AtomArray, s: int, e: int, res_name: str) -> bool` returning True if `res_name in _KETOSE_RESNAMES` or `{"C1", "O1A", "O1B", "C2", "O6"}` are all present in `atom_array.atom_name[s:e]`.
- Update `_detect_covalent_links(atom_array, starts, block_types, is_polymer)`:
  - Keep `disulfide` detection unchanged (`SG–SG <= 2.3 Å`).
  - For each non-polymer block `b_sugar`, pick anomeric carbon `"C2"` if ketose else `"C1"`; search all other blocks `b_donor != b_sugar` across polymer `_GLYCOSIDIC_DONORS` or non-polymer `_SUGAR_LINK_OXYGENS` (excluding ring oxygen `"O6"` on ketose donors, `"O5"` on aldose donors); emit at most **one** `CovalentLink(block_a=best_donor, atom_a=best_atom, block_b=b_sugar, atom_b=anomeric_atom, link_type="glycosidic")` for the closest donor within `1.85 Å`.
- Add `_strip_linked_sugar_leaving_atoms(atom_array, starts, block_types, is_polymer, links, warnings) -> struc.AtomArray`: for each `glycosidic` link, if child `link.block_b` carries its unlinked leaving oxygen (`"O2"` if ketose else `"O1"`) and that atom is not itself an outgoing donor (`link2.block_a == link.block_b and link2.atom_a == leaving_o`), strip that oxygen and any hydrogen in `link.block_b` within `1.25 Å` of it and call `_emit_warning`.
- Add `_resolve_block_partners(atom_array, starts, links, paratope_set, antigen_set) -> dict[int, Literal["paratope", "antigen"]]`: seed from `chain_id in paratope_set` / `antigen_set`, BFS strictly over `link.link_type == "glycosidic"` edges, raise `ValidationError` if any glycosidic connected component touches both partners, and propagate labels across each component.
- Update `prepare_complex`, `_apply_cropping`, and `_enforce_hetatm_policy`:
  - Run `_detect_covalent_links`, `_strip_linked_sugar_leaving_atoms`, and `_resolve_block_partners` on `complete_array` **before** `_apply_cropping`.
  - Under `spec.crop_mode == "none"` and `policy == HetatmPolicy.PRESERVE`, raise `ValidationError` if any non-polymer block has no resolved partner.
  - In `_apply_cropping`: for `"chains"`, keep all blocks with a resolved partner; for `"domains"`, restrict to partner-assigned blocks, include all `"paratope"`-assigned blocks in `paratope_coords`, compute distances on `"antigen"`-assigned blocks, run polymer `stitch -> pad -> stitch`, then expand `keep_block` atomically across any `glycosidic` connected component with `>= 1` kept block, and run one final `pad -> stitch` pass on `antigen_runs` before recording `cut_rids`.
  - In `_enforce_hetatm_policy`: classify opposing-partner distance using resolved transitive per-block partner labels rather than raw `chain_id`, and check surviving partner atoms using resolved partner masks.
  - On final `cleaned`, recompute `covalent_links` and `_resolve_block_partners` to populate `PreparedComplex.paratope_block_indices` and `PreparedComplex.antigen_block_indices`.

- [ ] **Step 4: Run prep tests, lint, and type-check**

Run:
```bash
/home/bryanbriney/git/boundry/.venv/bin/pytest tests/core/test_prep.py -v
/home/bryanbriney/git/boundry/.venv/bin/ruff check src/boundry/core/prep.py tests/core/test_prep.py
/home/bryanbriney/git/boundry/.venv/bin/ty check --python /home/bryanbriney/git/boundry/.venv src/boundry/core/prep.py tests/core/test_prep.py
```
Expected: All tests PASS, 0 ruff errors, 0 ty diagnostics.

- [ ] **Step 5: Commit Task 1**

```bash
git -C /home/bryanbriney/git/boundry add src/boundry/core/prep.py tests/core/test_prep.py
git -C /home/bryanbriney/git/boundry commit -m "feat(prep): add ketose/aldose glycosidic graph and transitive partner inheritance (#2)"
```

---

### Task 2: Atomic Glycosidic Shell & Active-Region Expansion, Backrub Co-Rotation, Cached `tmol` `PoseBuildContext` & Non-Bonded Metal Contract

**Files:**
- Modify: `src/boundry/scoring/shell.py:1-188`
- Modify: `src/boundry/ensembles/base.py:666-735`
- Modify: `src/boundry/ensembles/tmol_backrub.py:77-196`
- Modify: `src/boundry/scoring/phase2.py:96-525`, `src/boundry/scoring/phase2.py:1630-1701`
- Test: `tests/scoring/test_shell.py`, `tests/ensembles/test_base_and_active_region.py`, `tests/ensembles/test_tmol_backrub.py`, `tests/scoring/test_phase2.py`

**Interfaces:**
- Consumes: `PreparedComplex` (`boundry.core.prep`), `CovalentLink` (`boundry.core.types`), `EnsembleCache` (`boundry.core.cache`).
- Produces:
  - `expand_glycosidic_components(block_indices: Iterable[int], covalent_links: Sequence[CovalentLink]) -> frozenset[int]` in `boundry.scoring.shell`.
  - `resolve_shell(heavy_coords, heavy_block_idx, target_block_indices, radius_angstrom=8.0, *, covalent_links: Sequence[CovalentLink] = ()) -> frozenset[int]` and `group_mutations_by_shell(..., *, covalent_links: Sequence[CovalentLink] = ()) -> list[ShellGroup]` in `boundry.scoring.shell`.
  - `resolve_interface_active_region` in `boundry.ensembles.base` expanding `glycosidic` components when `explicit_residues is None`.
  - `enumerate_backrub_segments` in `boundry.ensembles.tmol_backrub` co-rotating attached `glycosidic` tree blocks for interior blocks `i < k < j` (or skipping segments spanning `k` when an explicit `active_region` omits any attached sugar block of `k`).
  - `_populate_nonpolymer_bonds(atom_array: struc.AtomArray, is_polymer: np.ndarray, covalent_links: tuple[CovalentLink, ...]) -> None` and `_get_or_build_pose_context(prepared: PreparedComplex, target_device: torch.device) -> Any` in `boundry.scoring.phase2` (derived strictly from `prepared.atom_array`, `prepare_ligands=True, ligand_seed=0`, distance-based covalent-radii bond fallback for multi-atom non-CCD HETATMs with zero CCD bonds, wrapping `LigandPreparationError` in `ValidationError`).
  - `build_pose_stack_from_prepared` using `_get_or_build_pose_context` for non-polymer structures and `find_additional_metal_coordination=False` on **all** `tmol.pose_stack_from_atom_array(...)` calls.

- [ ] **Step 1: Write the failing tests across `test_shell.py`, `test_base_and_active_region.py`, `test_tmol_backrub.py`, and `test_phase2.py`**

```python
# tests/scoring/test_shell.py
def test_resolve_shell_and_grouping_expand_glycosidic_components_not_disulfides() -> None:
    # Block 0 (target) within 8.0 A of block 1 (ASN host), which is glycosidically linked
    # to block 2 (NAG1, 9.5 A) -> block 3 (MAN, 13.0 A), and block 1 also has a disulfide
    # link to block 4 (CYS, 15.0 A).
    # Assert: resolve_shell(..., covalent_links=links) includes {0, 1, 2, 3} and excludes 4;
    # omitting covalent_links preserves legacy {0, 1} behavior.
    ...

# tests/ensembles/test_base_and_active_region.py
def test_resolve_interface_active_region_expands_glycosidic_tree_atomically(
    tmp_path: Path,
) -> None:
    # Glycosylated ASN inside 12.0 A interface with distal MAN at 14.5 A -> both host and
    # distal MAN included in resolve_interface_active_region(prepared, radius_angstrom=12.0).
    ...

# tests/ensembles/test_tmol_backrub.py
def test_backrub_corotates_interior_glycosylated_tree_without_shearing_bond(
    tmp_path: Path,
) -> None:
    # Polymer chain with glycosylated interior ASN + attached NAG:
    # 1) Full active_region including ASN + NAG -> segment moved_atom_mask covers both ASN and NAG,
    #    and rotating by 0.2 rad preserves ASN:ND2 - NAG:C1 bond length within 1e-4 A.
    # 2) Explicit active_region including ASN but omitting NAG -> no segment spans ASN as interior k.
    ...

# tests/scoring/test_phase2.py
def test_multi_frame_custom_non_ccd_organic_ligand_distance_bond_fallback(
    mini_interface_pdb: Path,
    tmp_path: Path,
) -> None:
    # Add a 6-atom non-CCD organic ligand (res_name="ZZZ", aromatic/ethanol fragment absent from CCD)
    # on chain A inside the 8.0 A interface; build a 2-frame AtomArrayStack via
    # build_pose_stack_from_prepared(prepared, coords_2frames, cpu) without TypeError;
    # verify _get_or_build_pose_context caches and returns the identical object on repeat calls;
    # run score_phase2_ensemble and assert finite ddg_raw and max_abs_exterior_drift == 0.0.
    ...

# tests/scoring/test_phase2.py
def test_cross_interface_calcium_bridge_allows_cdr_mutation_without_unbound_explosion(
    mini_interface_pdb: Path,
    tmp_path: Path,
) -> None:
    # Place antigen CA ion 2.25 A from a paratope CDR residue (e.g., H:3) so default tmol
    # metal perception would attach :metal_* cross-interface bonds.
    # 1) Assert pose block types contain no ":metal_" variants and CA has no inter_residue_connections.
    # 2) Score mutating H:3 -> ALA via score_phase2_ensemble: succeeds (packable in PackerPalette),
    #    finite ddg_raw, abs(ddg_stability_raw) < 50.0, max_abs_exterior_drift == 0.0.
    # 3) Store and reload pose_stack through EnsembleCache and verify warm cache hit + identical coords.
    ...
```

- [ ] **Step 2: Run targeted tests to verify they fail**

Run:
```bash
/home/bryanbriney/git/boundry/.venv/bin/pytest \
  tests/scoring/test_shell.py::test_resolve_shell_and_grouping_expand_glycosidic_components_not_disulfides \
  tests/ensembles/test_base_and_active_region.py::test_resolve_interface_active_region_expands_glycosidic_tree_atomically \
  tests/ensembles/test_tmol_backrub.py::test_backrub_corotates_interior_glycosylated_tree_without_shearing_bond \
  tests/scoring/test_phase2.py::test_multi_frame_custom_non_ccd_organic_ligand_distance_bond_fallback \
  tests/scoring/test_phase2.py::test_cross_interface_calcium_bridge_allows_cdr_mutation_without_unbound_explosion -v
```
Expected: FAIL (`TypeError` on `covalent_links=`, multi-frame `prepare_ligands` `TypeError`, `:metal_*` variant blocking mutation / exploding `ddg_stability_raw`, Backrub shearing glycan bond).

- [ ] **Step 3: Implement atomic shell/active-region expansion, Backrub co-rotation, cached `PoseBuildContext`, and non-bonded metal contract**

1. **`src/boundry/scoring/shell.py`:**
   - Add `expand_glycosidic_components(block_indices: Iterable[int], covalent_links: Sequence[CovalentLink]) -> frozenset[int]` running BFS strictly over `link.link_type == "glycosidic"` edges.
   - Add `*, covalent_links: Sequence[CovalentLink] = ()` to `resolve_shell` and `group_mutations_by_shell` (applying `expand_glycosidic_components` after distance resolution when `covalent_links` is non-empty).
2. **`src/boundry/ensembles/base.py`:**
   - Import `expand_glycosidic_components` from `boundry.scoring.shell` and return `expand_glycosidic_components(frozenset(selected_para) | frozenset(selected_anti), prepared.covalent_links)` in `resolve_interface_active_region` when `explicit_residues is None`.
3. **`src/boundry/ensembles/tmol_backrub.py`:**
   - In `enumerate_backrub_segments`: build a map `attached_glycan_blocks: dict[int, frozenset[int]]` from each glycosylated polymer block `h` to all non-polymer blocks in its `glycosidic` connected component (`expand_glycosidic_components({h}, prepared.covalent_links) - {h}` filtered to `not prepared.is_polymer[g]`). For each segment `(i, j)`, check interior blocks `k in range(i + 1, j)`: if `k in attached_glycan_blocks`:
     - If `not attached_glycan_blocks[k].issubset(active_set)`, `break` out of the `j` loop (since every longer `j' > j` also includes `k` as interior);
     - Otherwise, mark `moved_mask[off_g : off_g + bt_g.n_atoms] = True` for every `g in attached_glycan_blocks[k]`.
4. **`src/boundry/scoring/phase2.py`:**
   - Add `_populate_nonpolymer_bonds(atom_array: struc.AtomArray, is_polymer: np.ndarray, covalent_links: tuple[CovalentLink, ...]) -> None`: call `struc.connect_via_residue_names(atom_array, inter_residue=False)`, and for any multi-atom non-polymer block (`not is_polymer[b]`, `e - s > 1`) whose intra-block bond count is 0, infer single intra-block bonds via `struc.connect_via_distances(atom_array[s:e])` and add them offset by `s`; then call `_add_covalent_links_to_bond_list(atom_array, covalent_links)`.
   - Add per-`(PreparedComplex, torch.device)` cache (keyed by `(id(prepared), target_device)` with `weakref.finalize` cleanup, mirroring `_PARAM_DB_BY_PBT_ID`) and `_get_or_build_pose_context(prepared: PreparedComplex, target_device: torch.device) -> Any`:
     - Build sanitized single-frame copy of `prepared.atom_array` (`_sanitize_polymer_protonation_mask` + `_populate_nonpolymer_bonds`).
     - Call `tmol.io.build_context_from_atom_array(sample_array, prepare_ligands=True, ligand_seed=0, device=target_device)`, wrapping `tmol.ligand.LigandPreparationError` in `ValidationError` naming the failure and hinting `--hetatm-policy warn_and_strip`.
     - Call `_register_param_db(ctx.packed_block_types, ctx.parameter_database)` and cache `ctx`.
   - Update `build_pose_stack_from_prepared` to populate bonds via `_populate_nonpolymer_bonds`, use `context=_get_or_build_pose_context(prepared, target_device)` when `needs_ligand_prep`, and pass `find_additional_metal_coordination=False` on **both** `tmol.pose_stack_from_atom_array(...)` calls.
   - Pass `covalent_links=prepared.covalent_links` to `group_mutations_by_shell` and `resolve_shell` inside `_resolve_shell_groups_for_ensemble`.

- [ ] **Step 4: Run tests, lint, and type-check**

Run:
```bash
/home/bryanbriney/git/boundry/.venv/bin/pytest tests/scoring/test_shell.py tests/ensembles/test_base_and_active_region.py tests/ensembles/test_tmol_backrub.py tests/scoring/test_phase2.py tests/core/test_cache.py -v
/home/bryanbriney/git/boundry/.venv/bin/ruff check src/boundry/scoring src/boundry/ensembles/base.py src/boundry/ensembles/tmol_backrub.py tests/scoring tests/ensembles
/home/bryanbriney/git/boundry/.venv/bin/ty check --python /home/bryanbriney/git/boundry/.venv src tests
```
Expected: All tests PASS, 0 ruff errors, 0 ty diagnostics.

- [ ] **Step 5: Commit Task 2**

```bash
git -C /home/bryanbriney/git/boundry add \
  src/boundry/scoring/shell.py src/boundry/ensembles/base.py \
  src/boundry/ensembles/tmol_backrub.py src/boundry/scoring/phase2.py \
  tests/scoring/test_shell.py tests/ensembles/test_base_and_active_region.py \
  tests/ensembles/test_tmol_backrub.py tests/scoring/test_phase2.py
git -C /home/bryanbriney/git/boundry commit -m "feat(scoring): add atomic glycan shells, Backrub co-rotation, cached PoseBuildContext, and non-bonded metals (#2)"
```

---

### Task 3: OpenMM `GLYCAM_06j-1` + Structural Ion Bridge, Fast Pure-Python Preflight & Small-Molecule Seam

**Files:**
- Create: `src/boundry/ensembles/_glycam.py`
- Modify: `src/boundry/ensembles/openmm_md.py:133-825`
- Test: `tests/ensembles/test_openmm_md.py`

**Interfaces:**
- Consumes: `PreparedComplex` (`boundry.core.prep`), `_get_or_build_pose_context`, `_populate_nonpolymer_bonds` (`boundry.scoring.phase2`).
- Produces (`src/boundry/ensembles/_glycam.py`):
  - `GLYCAM_CCD_SUFFIXES`: exact 16-entry table (`NAG->YB`, `NDG->YA`, `NGA->VB`, `A2G->VA`, `BMA->MB`, `MAN->MA`, `GAL->LB`, `GLA->LA`, `BGC->GB`, `GLC->GA`, `FUC->fA`, `FUL->fB`, `XYP->XB`, `XYS->XA`, `SIA->SA`, `SLB->SB`), acetyl heavy-atom translation maps (`C7/O7/C8 <-> C2N/O2N/CME`; `C10/O10/C11 <-> C5N/O5N/CME`), aldose & `*SA`/`*SB` linkage-prefix maps, and the 57 Amber `tip3pfb.xml` 1-atom ion `(res_name_upper, element_upper) -> template_name` map.
  - `validate_openmm_nonpolymers(prepared: PreparedComplex) -> None` (zero-OpenMM-import `<1 ms` preflight check validating every non-polymer block and glycosylated host peptide length `>= 2`; raises `ValidationError` naming truncated heavy atoms, missing free reducing `O1`/`O2`, 1-residue glycosylated peptides, or unmatched small molecules with `--mode default` / `--mode fast` / `--hetatm-policy warn_and_strip` hint).
  - `_register_small_molecule_templates(forcefield: Any, prepared: PreparedComplex, unmatched_blocks: Sequence[int]) -> dict[Any, str]` (Issue `#12` plug-in seam).
  - `is_glycam_monosaccharide(res_name: str) -> bool`, `GLYCAM_RING_ATOMS_ALDOSE`, `GLYCAM_RING_ATOMS_KETOSE`, and `prepare_openmm_glycam_and_ions(prepared, forcefield, fixer_topology, fixer_positions)` returning grouped per-block OpenMM residue lists `block_omm_residues: list[list[Any]]`, `variants`, `residue_templates`, and per-block extraction metadata (reverse acetyl map, free reducing sugar oxygen restore name `"O2"` for `SIA`/`SLB` vs `"O1"` for aldoses, and unanchored free-sugar block indices).

- [ ] **Step 1: Write the failing tests in `tests/ensembles/test_openmm_md.py`**

```python
def test_openmm_md_branched_nglycan_sialic_acid_and_ions_gbn2_and_tip3pfb(
    tmp_path: Path,
) -> None:
    # Build multi-residue paratope H + antigen A with glycosylated ASN (internal + N-term/C-term
    # variant check), branched NAG(FUC)-NAG-BMA-MAN + SIA, and structural ZN + CA ions.
    # Run OpenMMMdGenerator micro-MD under BOTH solvent="gbn2" and solvent="tip3pfb" (num_frames=2,
    # eq=2, prod=4, settle_max_iter=5, seed=0) with EnsembleCache.
    # Assert: n_poses == 2, max_n_blocks == len(prepared.numbering_map), finite frame_energies,
    # all glycan/ion block names preserved, and second call hits EnsembleCache warm.
    ...


def test_openmm_md_multichar_mmcif_glycan_chain_roundtrip(tmp_path: Path) -> None:
    # Write mmCIF where antigen is chain "A" and covalent NAG is on 2-char chain "AA".
    # Run OpenMMMdGenerator(gbn2, num_frames=2, eq=2, prod=4, settle_max_iter=5).
    # Assert: succeeds without PDBFixer BadStructureError, returns 2 finite frames, and
    # prepared.numbering_map preserves chain "AA".
    ...


def test_openmm_md_free_reducing_sialic_acid_o2_roh_roundtrip(tmp_path: Path) -> None:
    # Complex containing a free reducing NAG (with O1) and free reducing SIA (with O2) wholly inside
    # the 12.0 A active region alongside a covalently anchored active-region ASN-NAG glycan.
    # 1) Inspect _add_positional_restraints forces: covalent active-region ASN-NAG has 0 ring
    #    restraint particles; free reducing active-region NAG and SIA rings + structural CA ion
    #    all receive flat-bottom (r0 = 0.5 A) restraints.
    # 2) Run OpenMMMdGenerator(gbn2, num_frames=2, eq=2, prod=4, settle_max_iter=5) and verify
    #    ROH O1 folds back as O1 on NAG and O2 on SIA with finite energies.
    ...


def test_unlinked_glycan_missing_anomeric_o1_fails_preflight_cleanly(tmp_path: Path) -> None:
    # Verify pure-Python validate_openmm_nonpolymers (without importing openmm):
    # 1) Unlinked NAG missing O1 -> ValidationError mentioning broken/unattached anomeric carbon.
    # 2) Truncated NAG missing C6 -> ValidationError naming missing heavy atom C6.
    # 3) Unmatched organic ligand (e.g. BEN/LIG) -> ValidationError hinting "--mode default" / "--mode fast".
    ...
```

- [ ] **Step 2: Run targeted tests to verify they fail**

Run: `/home/bryanbriney/git/boundry/.venv/bin/pytest tests/ensembles/test_openmm_md.py -k "branched_nglycan or multichar_mmcif_glycan or free_reducing_sialic_acid or missing_anomeric_o1" -v`
Expected: FAIL (`ModuleNotFoundError: boundry.ensembles._glycam` / OpenMM template error).

- [ ] **Step 3: Create `src/boundry/ensembles/_glycam.py` and wire `src/boundry/ensembles/openmm_md.py`**

1. **Create `src/boundry/ensembles/_glycam.py`:**
   - Define static tables (`GLYCAM_CCD_SUFFIXES`, `GLYCAM_ACETYL_TO_OPENMM`, `GLYCAM_ACETYL_FROM_OPENMM`, aldose & `*SA`/`*SB` linkage prefixes, required heavy-atom sets per CCD, and the 57 Amber `tip3pfb.xml` 1-atom ion `(res_name_upper, element_upper) -> template_name` mapping, with explicit disambiguation for `FE` vs `FE2`).
   - Implement `validate_openmm_nonpolymers(prepared: PreparedComplex) -> None` (strictly zero `openmm` imports) and `_register_small_molecule_templates(forcefield, prepared, unmatched_blocks) -> dict[Any, str]`.
   - Implement `prepare_openmm_glycam_and_ions(prepared, forcefield, topology, positions)` to:
     - Resolve GLYCAM sugar templates, glycosylated host variants (`NLN`/`NNLN`/`CNLN`, `OLS`/`NOLS`/`COLS`, `OLT`/`NOLT`/`COLT` based on OpenMM topology polymer bond neighbors), ephemeral `ROH` splits for free reducing sugars (renaming free `SIA`/`SLB` `O2` to `O1` inside `ROH` and bonding `C1-O1` or `C2-O1`), and monatomic ion templates.
     - Rename PDB acetyl heavy atoms on GLYCAM blocks (`C7/O7/C8 -> C2N/O2N/CME`; `C10/O10/C11 -> C5N/O5N/CME`), add intra-residue heavy-atom bonds from `forcefield._templates[tmpl]` onto GLYCAM blocks, and add inter-residue `prepared.covalent_links` (`glycosidic` + `disulfide`) onto `topology`.
     - Extract `[(h_name, parent_name), ...]` lists from `forcefield._templates[tmpl]` for `variants`, build `residue_templates`, and return `block_omm_residues` (length `n_blocks`) + extraction/restraint metadata.
2. **Modify `src/boundry/ensembles/openmm_md.py`:**
   - In `_write_prepared_pdb_for_pdbfixer`: strip hydrogens on both polymer blocks and `is_glycam_monosaccharide` blocks; remap any `>1`-character chain IDs on `export_array` to deterministic unused 1-character ASCII surrogates before calling `prepared.numbering_map.write_pdb(...)`, while keeping `TER` insertion keyed on true `prepared.numbering_map` chain boundaries.
   - In `_run_openmm_md`: call `validate_openmm_nonpolymers(prepared)` upfront; load `app.ForceField("amber14-all.xml", "amber14/GLYCAM_06j-1.xml", "amber14/tip3pfb.xml", "implicit/gbn2.xml")` (`gbn2`) and `app.ForceField("amber14-all.xml", "amber14/GLYCAM_06j-1.xml", "amber14/tip3pfb.xml")` (`tip3pfb`). When `not bool(np.all(prepared.is_polymer))`, invoke `prepare_openmm_glycam_and_ions` before `Modeller`, pass `variants` and `residueTemplates` to `modeller.addHydrogens` and `residueTemplates` to `forcefield.createSystem` (skipping overrides for protein-only structures to preserve bit-for-bit identical trajectories). Use per-block `block_omm_residues` (`len == n_blocks`) for alignment validation, `solute_spec` (folding `ROH` atoms into parent sugar block), `paratope_atom_mask`, and `_add_positional_restraints`.
   - In `_add_positional_restraints`: support each entry in `solute_residues` being either a single OpenMM residue (preserving existing unit-test callers) or a sequence of OpenMM residues; restrain polymer backbones as before, restrain GLYCAM ring heavy atoms (`C1..C5,O5` or `C2..C6,O6` on `SIA`/`SLB`) with flat-bottom `(k_ext, r0_ext)` for exterior blocks AND for non-covalent free carbohydrate components wholly inside `active_region` (keeping covalently protein-anchored active-region glycans unrestrained), and restrain all preserved monatomic ions with flat-bottom `(k_ext, r0_ext)`.
   - In `_solute_frames_to_pose_stack`: translate GLYCAM acetyl heavy-atom names back to PDB CCD names, restore `ROH` oxygen name (`"O2"` on `SIA`/`SLB`, `"O1"` on aldoses), strip OpenMM hydrogens on GLYCAM sugar blocks, attach bonds via `_populate_nonpolymer_bonds`, and call `tmol.pose_stack_from_atom_array(..., context=_get_or_build_pose_context(prepared, target_device), optimize_hydrogens=False, find_additional_metal_coordination=False, device=target_device)` when `needs_ligand_prep` (and `find_additional_metal_coordination=False` otherwise).

- [ ] **Step 4: Run OpenMM tests, lint, and type-check**

Run:
```bash
/home/bryanbriney/git/boundry/.venv/bin/pytest tests/ensembles/test_openmm_md.py -v
/home/bryanbriney/git/boundry/.venv/bin/ruff check src/boundry/ensembles/_glycam.py src/boundry/ensembles/openmm_md.py tests/ensembles/test_openmm_md.py
/home/bryanbriney/git/boundry/.venv/bin/ty check --python /home/bryanbriney/git/boundry/.venv src tests
```
Expected: All OpenMM tests PASS, 0 ruff errors, 0 ty diagnostics.

- [ ] **Step 5: Commit Task 3**

```bash
git -C /home/bryanbriney/git/boundry add \
  src/boundry/ensembles/_glycam.py src/boundry/ensembles/openmm_md.py \
  tests/ensembles/test_openmm_md.py
git -C /home/bryanbriney/git/boundry commit -m "feat(openmm): add native GLYCAM_06j-1 and Amber ion bridge with pure-Python preflight (#2)"
```

---

### Task 4: Workflow Preflight Integration, Atomic Shell Wiring & Lossless PDB/mmCIF Lead Materialization

**Files:**
- Modify: `src/boundry/workflows/score.py:856-1068`
- Modify: `src/boundry/workflows/design.py:740-1017`
- Modify: `src/boundry/workflows/optimize.py:749-847`, `src/boundry/workflows/optimize.py:1038-1055`, `src/boundry/workflows/optimize.py:1420-1460`
- Test: `tests/workflows/test_modes_and_unified_score.py`, `tests/workflows/test_design.py`, `tests/workflows/test_optimize.py`

**Interfaces:**
- Consumes: `validate_openmm_nonpolymers` (`boundry.ensembles._glycam`), `covalent_links=` on `resolve_shell` / `group_mutations_by_shell` (`boundry.scoring.shell`).
- Produces:
  - Fail-fast `validate_openmm_nonpolymers(prepared)` in `check_mutations`, `score_mutations` (pre-Stage-1 when `ensemble_pose_stack is None and plan.requires_openmm`), `generate_ensemble` (when OpenMM protocol), `check_optimize`, and `optimize_interface` (pre-Round-1 when `plan.requires_openmm`).
  - `covalent_links=prepared.covalent_links` wired into `check_mutations`, `check_optimize`, and `materialize_lead_pdb`.
  - `pose_to_atom_array_preserving_numbering` preserving `prepared.block_types[b_idx]` for non-polymer blocks (`CL` instead of `1CL`, `>3`-char CCD codes) while emitting `bt.name3` for polymers.
  - `_write_cif_atomically(atom_array: struc.AtomArray, output_path: Path) -> Path` in `workflows/design.py` dispatched by `materialize_lead_pdb` for `.cif`/`.mmcif` suffixes (preserving `.pdb` `ValidationError` on explicit `.pdb` paths with `>1`-char chain IDs), plus automatic `lead_{rank}.cif` selection in `optimize_interface` whenever any chain ID has `len > 1` or any block type has `len > 3`.

- [ ] **Step 1: Write the failing tests in `test_modes_and_unified_score.py`, `test_design.py`, and `test_optimize.py`**

```python
# tests/workflows/test_modes_and_unified_score.py
def test_accurate_mode_check_and_score_fail_before_stage1_on_unmatched_organic_ligand(
    mini_interface_pdb: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Add an unmatched organic HETATM (e.g. BEN) to chain A, hetatm_policy=PRESERVE.
    # 1) check_mutations(..., mode="accurate") raises ValidationError hinting "--mode default".
    # 2) Monkeypatch _generate_from_prepared to fail with AssertionError if called;
    #    score_mutations(..., mode="accurate") raises ValidationError BEFORE Stage 1 runs.
    ...

# tests/workflows/test_design.py
def test_materialize_lead_cif_preserves_chloride_and_4char_ligand_names(
    mini_interface_pdb: Path,
    tmp_path: Path,
) -> None:
    # Complex with CL ion (tmol internal name3 == "1CL") and 2-char chain "AA" or 4-char ligand:
    # materialize_lead_pdb(..., output_path=tmp_path / "lead.cif") writes valid mmCIF atomically,
    # reloads with prepare_complex preserving "CL" (not "1CL"), original chains, and mutation.
    ...

# tests/workflows/test_optimize.py
def test_optimize_auto_switches_to_cif_for_multichar_chains_and_4char_ligands(
    tmp_path: Path,
) -> None:
    # mmCIF complex with paratope=("HL",), antigen=("A",), covalent glycan on chain "AA" bonded to
    # glycosylated ASN, plus a metal-adjacent designable position.
    # Run check_optimize + 2-round optimize_interface(mode="fast", hetatm_policy=PRESERVE, output_dir=tmp_path).
    # Assert: check_optimize succeeds (does not reject multi-char chain "HL"/"AA"), glycosylated ASN
    # excluded from designable_positions, Round 1 writes round_1/lead_1.cif (not .pdb), and Round 2
    # reloads lead_1.cif cleanly.
    ...
```

- [ ] **Step 2: Run targeted tests to verify they fail**

Run:
```bash
/home/bryanbriney/git/boundry/.venv/bin/pytest \
  tests/workflows/test_modes_and_unified_score.py::test_accurate_mode_check_and_score_fail_before_stage1_on_unmatched_organic_ligand \
  tests/workflows/test_design.py::test_materialize_lead_cif_preserves_chloride_and_4char_ligand_names \
  tests/workflows/test_optimize.py::test_optimize_auto_switches_to_cif_for_multichar_chains_and_4char_ligands -v
```
Expected: FAIL (`check_mutations` passes instead of failing, `lead.cif` writes PDB format or `"1CL"`, `_validate_lead_pdb_chain_ids` rejects `"HL"`/`"AA"`).

- [ ] **Step 3: Update `src/boundry/workflows/{score,design,optimize}.py`**

1. **`src/boundry/workflows/score.py`:**
   - Import `validate_openmm_nonpolymers` from `boundry.ensembles._glycam`.
   - Call `validate_openmm_nonpolymers(prepared)` in `generate_ensemble` (when `isinstance(proto_cfg, (OpenMMMdConfig, OpenMMMdFastRelaxConfig))`), `check_mutations` (when `plan.requires_openmm`), and `score_mutations` (when `ensemble_pose_stack is None and plan is not None and plan.requires_openmm`, immediately after `prepare_complex` and before Stage 1).
   - Pass `covalent_links=prepared.covalent_links` to `group_mutations_by_shell` in `check_mutations`.
2. **`src/boundry/workflows/design.py`:**
   - In `pose_to_atom_array_preserving_numbering`: set `res_name = prepared.block_types[b_idx] if is_hetero else str(bt.name3).strip().upper()`.
   - Add `_write_cif_atomically(atom_array: struc.AtomArray, output_path: Path) -> Path` using `biotite.structure.io.pdbx.CIFFile` + `pdbx.set_structure` with atomic `mkstemp`/`fsync`/`os.replace`; dispatch to `_write_cif_atomically` in `materialize_lead_pdb` when `out_path.suffix.lower() in {".cif", ".mmcif"}` (leaving `.pdb` on `_write_pdb_atomically`).
   - Pass `covalent_links=prepared.covalent_links` to `resolve_shell` in `materialize_lead_pdb`.
3. **`src/boundry/workflows/optimize.py`:**
   - Import `validate_openmm_nonpolymers` from `boundry.ensembles._glycam`.
   - Call `validate_openmm_nonpolymers(prepared)` in `check_optimize` and `optimize_interface` (on `round0_prepared`) whenever `plan.requires_openmm`.
   - Pass `covalent_links=prepared.covalent_links` to `group_mutations_by_shell` in `check_optimize`.
   - Add `_lead_structure_extension(prepared: PreparedComplex) -> Literal[".pdb", ".cif"]` returning `".cif"` when any `len(rid.chain) > 1` or any `len(bt) > 3`, else `".pdb"`; use `workdir / f"round_{round_idx}" / f"lead_{rank}{_lead_structure_extension(parent_prepared)}"` in `optimize_interface` and remove the multi-char chain failure from `_validate_lead_pdb_chain_ids` (check existing tests in `tests/workflows/test_optimize.py` for any test expecting `_validate_lead_pdb_chain_ids` to reject multi-char chains and update that test to verify `.cif` materialization instead!).

- [ ] **Step 4: Run workflow tests, lint, and type-check**

Run:
```bash
/home/bryanbriney/git/boundry/.venv/bin/pytest tests/workflows/test_modes_and_unified_score.py tests/workflows/test_design.py tests/workflows/test_optimize.py -v
/home/bryanbriney/git/boundry/.venv/bin/ruff check src/boundry/workflows tests/workflows
/home/bryanbriney/git/boundry/.venv/bin/ty check --python /home/bryanbriney/git/boundry/.venv src tests
```
Expected: All workflow tests PASS, 0 ruff errors, 0 ty diagnostics.

- [ ] **Step 5: Commit Task 4**

```bash
git -C /home/bryanbriney/git/boundry add \
  src/boundry/workflows/score.py src/boundry/workflows/design.py src/boundry/workflows/optimize.py \
  tests/workflows/test_modes_and_unified_score.py tests/workflows/test_design.py tests/workflows/test_optimize.py
git -C /home/bryanbriney/git/boundry commit -m "feat(workflows): add OpenMM HETATM preflight, atomic shells, and mmCIF lead export (#2)"
```

---

### Task 5: Authentic SAbDab `6WPS` Proteoglycan Fixture, End-to-End Integration Suite & Manual/Design Docs

**Files:**
- Create: `tests/fixtures/6wps_s309_rbd_n343.pdb`
- Create: `tests/workflows/test_glycan_6wps_integration.py`
- Modify: `docs/technical-design.md`
- Modify: `src/boundry/data/manual/overview.md`, `src/boundry/data/manual/cli.md`, `src/boundry/data/manual/protocols.md`, `src/boundry/data/manual/workflows.md`

**Interfaces:**
- Consumes: `prepare_complex`, `score_mutations`, `HetatmPolicy`, `ComplexSpec`, `OpenMMMdConfig`, `TmolBackrubConfig`, `TmolFastRelaxConfig`, `Phase2Config`, `boundry manual`.
- Produces:
  - Authentic offline RCSB/SAbDab `6WPS` proteoglycan fixture (`tests/fixtures/6wps_s309_rbd_n343.pdb`) cropped from real `6WPS` coordinates: S309 Fab CDR interface segments on `H`/`L` (including `L:GLY58` at `3.06 Å` from `N:MAN5.O6`), SARS-CoV-2 Spike RBD epitope on `A` (including `A:ASN343`), the complete 6-sugar covalent oligosaccharide chain `N` (`N:1 NAG`, `N:2 NAG`, `N:3 BMA`, `N:4 MAN`, `N:5 MAN`, `N:6 FUC`, bonded `1.492 Å` to `A:343 ND2`), and a distal decoy protomer `B` snippet (`B:341–345`) + separate glycan chain `S` (`S:1 NAG`, `S:2 NAG`) ~39 Å away.
  - Offline CPU integration test `tests/workflows/test_glycan_6wps_integration.py` running in `<10s` on CPU in CI.
  - Updated `docs/technical-design.md` (§2, §5.2) and packaged CLI manual pages (`src/boundry/data/manual/{overview,cli,protocols,workflows}.md`).

- [ ] **Step 1: Bundle the authentic `6WPS` interface fixture and write the integration test**

1. Fetch real `6WPS` coordinates once via `biotite.database.rcsb.fetch("6WPS", "cif")` (offline fixture committed to `tests/fixtures/6wps_s309_rbd_n343.pdb` so CI never needs network access) and write the compact interface crop keeping authentic coordinates, `H`/`L` interface contiguous segments (each `>= 3` residues, retaining `L:GLY58` and surrounding CDR contacts within `<= 12 Å` of `A`+`N`), `A` RBD epitope segments (including `A:ASN343` with full sidechain), complete chain `N` (`N:1..6`: `NAG`, `NAG`, `BMA`, `MAN`, `MAN`, `FUC`), and decoy `B:341–345` + `S:1..2` (`NAG`, `NAG`).
2. Create `tests/workflows/test_glycan_6wps_integration.py`:

```python
def test_6wps_s309_n343_glycan_prep_inheritance_and_strict_gate() -> None:
    # 1) HetatmPolicy.STRICT on paratope=("H","L"), antigen=("A",), crop_mode="chains"
    #    raises InterfaceHetatmError naming chain N glycan blocks.
    # 2) HetatmPolicy.PRESERVE retains all 6 N glycan blocks (NAG, NAG, BMA, MAN, MAN, FUC)
    #    in antigen_block_indices, detects all 6 glycosidic links (A:343->N:1..N:6),
    #    and drops unrelated chains B and S automatically.
    ...


def test_6wps_s309_n343_glycan_end_to_end_openmm_md_and_tmol_scoring() -> None:
    # Score ["L:G58G", "L:G58W"] on 6WPS fixture across:
    # - OpenMMMdConfig(solvent="gbn2", num_frames=2, equilibration_steps=5, production_steps=10, settle_max_iter=10, seed=0)
    # - TmolBackrubConfig(num_frames=2, num_steps=10, settle_max_iter=10, seed=0)
    # - TmolFastRelaxConfig(mode="pre", num_frames=2, fa_rep_ramp=(0.25, 1.0), max_min_iter=10, settle_max_iter=10, seed=0)
    # Assert for each protocol:
    # 1) WT identity control L:G58G has abs(res_wt.ddg_raw) < 0.05 REU.
    # 2) Glycan-clashing L:G58W produces finite ddg_raw and is strongly more destabilizing
    #    under HetatmPolicy.PRESERVE than under HetatmPolicy.WARN_AND_STRIP
    #    (ddg_preserve > ddg_stripped + 3.0 REU), proving the N343 glycan actively participates
    #    in interface scoring.
    ...
```

- [ ] **Step 2: Run the `6WPS` integration test to verify it passes and runs fast on CPU**

Run: `/home/bryanbriney/git/boundry/.venv/bin/pytest tests/workflows/test_glycan_6wps_integration.py -v --durations=5`
Expected: PASS in `<10s` on CPU offline.

- [ ] **Step 3: Update `docs/technical-design.md` and packaged manual pages**

Update:
- `docs/technical-design.md` (§2, §5.2): document `--hetatm-policy preserve` capability tiers (glycans + monatomic structural ions in all protocols/modes including OpenMM MD `GLYCAM_06j-1` + `tip3pfb` ions and `--mode accurate`; arbitrary organic ligands in pure-`tmol` `--mode fast`/`default`; Issue `#12` follow-up for OpenMM organic small molecules), transitive glycosidic partner assignment, atomic glycan shell/active-region expansion, and non-bonded metal handling in `tmol`.
- `src/boundry/data/manual/{overview,cli,protocols,workflows}.md`: update `--hetatm-policy preserve` sections so `boundry manual` accurately reflects Issue `#2` support.

- [ ] **Step 4: Run the full offline CI gate (`ruff`, `ty`, and full parallel `pytest`)**

Run:
```bash
/home/bryanbriney/git/boundry/.venv/bin/ruff check src tests
/home/bryanbriney/git/boundry/.venv/bin/ty check --python /home/bryanbriney/git/boundry/.venv src tests
/home/bryanbriney/git/boundry/.venv/bin/pytest -n auto --dist worksteal tests
```
Expected: 0 ruff errors, 0 ty diagnostics, 100% of unit + integration + CLI manual tests PASS.

- [ ] **Step 5: Commit Task 5**

```bash
git -C /home/bryanbriney/git/boundry add \
  tests/fixtures/6wps_s309_rbd_n343.pdb tests/workflows/test_glycan_6wps_integration.py \
  docs/technical-design.md \
  src/boundry/data/manual/overview.md src/boundry/data/manual/cli.md \
  src/boundry/data/manual/protocols.md src/boundry/data/manual/workflows.md
git -C /home/bryanbriney/git/boundry commit -m "test(glycans): add SAbDab 6WPS proteoglycan integration suite and update docs (#2)"
```
