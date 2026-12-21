# Glycan-Aware and Non-Water HETATM Interface Scoring (`Issue #2`)

**Issue:** `briney/boundry#2` — Add glycan-aware and non-water HETATM interface scoring (GLYCAM + `tmol` chemical blocks)  
**Follow-up parked on board:** `briney/boundry#12` — Add GAFF2/OpenFF small-molecule parameterization in OpenMM MD via `openmmforcefields`  
**Date:** 2026-12-20

---

## 1. Intent & Why

Many therapeutic and anti-viral antibodies—such as broadly neutralizing antibodies against HIV-1 Env, Influenza HA, and SARS-CoV-2 Spike (as well as Fab V-region glycosylated antibodies and Ca²⁺/Zn²⁺-stabilized epitopes)—make direct energetic and steric contacts with epitope glycans, structural metal ions, or non-polymer cofactors. Stripping interface HETATMs distorts binding $\Delta\Delta G$, removes real hydrogen-bond and van der Waals contacts, and opens artificial cavities that mislead mutation ranking and iterative affinity optimization.

`boundry`'s initial proving runs kept core containers (`ResidueId`, string `block_types`, `CovalentLink`, block-agnostic 8.0 Å shells, and `HetatmPolicy`) chemical-block-general while defaulting to `HetatmPolicy.STRICT`. This design wires `HetatmPolicy.PRESERVE` (`--hetatm-policy preserve`) end-to-end across all scoring modes (`fast`, `default`, `accurate`), all four Phase-1/Phase-2 protocols (`A`, `B`, `C`, `D`), and iterative optimization (`boundry optimize`), with two clean capability tiers:

- **All protocols & modes (including OpenMM MD `gbn2` / `tip3pfb` and `--mode accurate`):** Covalently linked `N`-/`O`-glycans, free reducing `GLYCAM_06j-1` oligosaccharides, and monatomic structural metal/halide ions (`CA`, `ZN`, `MG`, `MN`, `FE`, `FE2`, `CU`, `CO`, `NI`, `NA`, `K`, `CL`, etc.).
- **Pure-`tmol` protocols & modes (`--mode fast`, `--mode default`, `B`, `C`, `single_frame`):** Arbitrary non-GLYCAM organic small-molecule cofactors and haptens as well (via `tmol`'s RDKit/MMFF94 `prepare_ligands=True` pipeline). In OpenMM MD, unmatched non-GLYCAM small molecules pass through an explicit template-registration seam that raises an actionable `ValidationError` today and serves as the drop-in plug-in point for Issue `#12` (`openmmforcefields`).

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- Keep `HetatmPolicy.STRICT` as the default policy (zero breaking changes for protein-only benchmarks or strict preflight), while making `HetatmPolicy.PRESERVE` work end-to-end across `score`, `optimize`, and `benchmark`.
- Automatically retain and partner-assign separate-chain wwPDB oligosaccharides covalently attached to `paratope_chains` or `antigen_chains` without forcing users to enumerate dozens of glycan chain IDs.
- Parameterize branched `N`-linked (`ASN`), `O`-linked (`SER`, `THR`), and free reducing `GLYCAM_06j-1` glycans plus Amber monatomic structural ions in OpenMM MD (`gbn2` and `tip3pfb`) with **zero new package dependencies**.
- Cache one deterministic `tmol` `PoseBuildContext` (`prepare_ligands=True, ligand_seed=0`) per `(PreparedComplex, device)` so multi-frame `AtomArrayStack` (`N > 1`) construction succeeds without `TypeError` and RDKit/conjugate preparation runs once per complex.
- Keep non-polymer blocks fixed in chemical identity during Phase-2 packing while letting shell-masked Cartesian L-BFGS freely relax glycan, ion, and ligand coordinates inside the 8.0 Å shell (with `0.0` exterior drift).
- Verify end-to-end on a real glycosylated SAbDab antibody–antigen complex fixture (**PDB `6WPS`**, S309 Fab + SARS-CoV-2 RBD with the covalent `ASN343` core-fucosylated `NAG`/`FUC`/`BMA`/`MAN` glycan tree inside the 8.0 Å CDR shell) across both OpenMM MD and `tmol` Phase 2 offline in CI.

### Non-Goals
- Mutating carbohydrate blocks or mutating covalently glycosylated `ASN`/`SER`/`THR` anchor residues (`N -> Q` glycan deletion changes covalent topology and atom counts mid-`PoseStack`; already disallowed in `validate_phase2_mutation_targets` and excluded from `resolve_designable_positions`).
- OpenMM MD force-field parameterization of arbitrary non-GLYCAM organic small molecules (`openmmforcefields` / GAFF2 / OpenFF — parked in Issue `#12`).
- *De novo* in silico glycosylation of unglycosylated sequons lacking coordinates in the input structure.

### Anti-Goals
- Silently dropping separate-chain covalent epitope glycans under `crop_mode="chains"`, or severing glycosidic bonds under `crop_mode="domains"`.
- Leaving covalently linked glycans behind at `(0, 0, 0)` when rigidly translating `antigen_block_indices` by `+10,000 Å` during Phase-2 unbound evaluation (which would stretch the `ASN-ND2 — NAG-C1` bond to 10,000 Å and explode `cart_bonded`).
- Introducing heavy external dependencies (`openff-toolkit`, `ambertools`, `openmmforcefields`) into core or `[md]` extras for Issue `#2`.
- Altering protein-only trajectories, `EnsembleCache` keys, or energies when no preserved HETATMs are present.

---

## 3. Constraints

- **Dependency stack:** Stay strictly within existing dependencies (`torch>=2.11`, `tmol==1.1.0` [which bundles `rdkit` and `atomworks`], `biotite`, `openmm>=8.1`, `pdbfixer`).
- **Offline, deterministic CI:** All tests—including the real SAbDab glycosylated complex integration test spanning OpenMM MD + `tmol` Phase 2—must run offline, deterministically, and quickly on CPU in GitHub Actions `ubuntu-latest` CI.
- **Lossless numbering & CLI hygiene:** Original `(chain, resseq, icode)` antibody numbering, multi-character mmCIF chain IDs, and strict `stdout`/`stderr` separation must be preserved throughout.

---

## 4. Approaches Considered & Decision

We evaluated three concrete architectural approaches:

| Approach | Summary | Trade-off | Status |
| :--- | :--- | :--- | :--- |
| **A. Native `GLYCAM_06j-1` + Amber Ion Bridge in OpenMM, Transitive Covalent Partner Graph & Cached `tmol` `PoseBuildContext`** | Map standard PDB CCD monosaccharides + occupied linkage oxygens to exact `GLYCAM_06j-1.xml` templates (`NLN`/`OLS`/`OLT`, `0YB`/`4YB`/`UYB`/`VMB`/`0MA`/`0fA`/`0SA`, ephemeral `ROH` for free reducing ends); reuse `amber14/tip3pfb.xml` ion templates in both `gbn2` and `tip3pfb`; propagate partner membership transitively over `CovalentLink`s before cropping; cache one `tmol` `PoseBuildContext` per complex. | ~180-line CCD-to-GLYCAM mapping for eukaryotic/viral monosaccharides (exotic bacterial sugars outside `GLYCAM_06j-1` fail-fast in OpenMM with a hint to use `--mode default`/`fast`); delivers exact GLYCAM exo-anomeric torsions, exact `1.0` carbohydrate 1–4 nonbonded scaling, structural ions in all modes, and zero new dependencies. | **Selected** |
| **B. Synthesize OpenMM `<ForceField>` XML from `tmol` MMFF94 Parameters** | Bypass `GLYCAM_06j-1.xml` by running `tmol.ligand.prepare_ligands` on all non-polymers and emitting custom in-memory OpenMM XML from MMFF94 charges + harmonic `cartbonded` constants. | Uniform across arbitrary CCD sugars/cofactors without `openmmforcefields`, but loses GLYCAM's calibrated $\phi/\psi/\omega$ exo-anomeric glycosidic torsion potentials and carbohydrate 1–4 scaling during 2 ns MD (and diverges from Issue `#2`). | Rejected |
| **C. Static-Scaffold Restrained HETATMs in OpenMM MD + Flexible `tmol` Phase 2** | Freeze non-polymer heavy atoms as point-charge obstacles during Phase-1 OpenMM MD (avoiding GLYCAM covalent linkage setup) and relax them only during `tmol` Phase-2 Cartesian minimization. | Minimal OpenMM topology code, but freezes glycan-shield conformational breathing during MD, defeating the primary benefit of `--mode accurate` (`D-gbn2`) on HIV Env, Spike, and HA epitopes. | Rejected |

**Decision:** Proceed with **Approach A**.

---

## 5. Technical Design

### 5.1 Covalent Link Graph, Leaving-Atom Hygiene & Transitive Partner Inheritance (`src/boundry/core/prep.py`)

#### Glycosidic link detection (`_detect_covalent_links`)
- **Aldoses and ketoses:** Detect glycosidic bonds from both aldose anomeric carbons (`C1`, e.g., `NAG`, `NDG`, `NGA`, `A2G`, `BMA`, `MAN`, `GAL`, `GLA`, `BGC`, `GLC`, `FUC`, `FUL`, `XYP`, `XYS`) and ketose anomeric carbons (`C2` on sialic acids such as `SIA` and `SLB`, where `C1` is the carboxylate carbon carrying `O1A`/`O1B` and `C2` is bonded to ring `O6`). Identify ketose blocks by known CCD name (`SIA`, `SLB`) or by the presence of carboxylate `O1A`/`O1B` on `C1` alongside `C2` and `O6`.
- **Donor atoms:**
  - Polymer sidechain donors: `ASN:ND2`, `SER:OG`, `THR:OG1` (with `OG` fallback).
  - Non-polymer sugar hydroxyl/exocyclic oxygens: `O1`, `O2`, `O3`, `O4`, `O6`, `O7`, `O8`, `O9`—excluding ring oxygens (`O5` on aldopyranoses; `O6` on `SIA`/`SLB`) and excluding a sugar's own unlinked leaving hydroxyl on the same block.
- **Distance cutoff & single-parent selection *(our call)*:** Use a `1.85 Å` heavy-atom cutoff (widened slightly from `1.80 Å` to tolerate stretched glycosidic geometry in medium-resolution cryo-EM maps while staying well below nonbonded contacts `>2.4 Å`). For each anomeric carbon (`C1`, or `C2` on `SIA`/`SLB`), select at most **one** closest donor atom within `1.85 Å` so noisy crystal density never assigns two covalent parents to one anomeric carbon.
- **Leaving-atom cleanup *(our call)*:** Occasionally a modeled PDB leaves the pre-condensation leaving hydroxyl `O1` (and `HO1`/`H1O`), or `O2` (`HO2`) on `SIA`/`SLB`, attached to a child sugar whose anomeric carbon already forms a detected glycosidic `CovalentLink` to a parent donor (`ND2`, `OG`, `OG1`, `O3`, `O4`, `O6`, etc.). When a child sugar block has an incoming glycosidic link at its anomeric carbon (`block_b`) and still carries a residual unlinked leaving oxygen `O1` (or `O2` on `SIA`/`SLB`), strip that residual leaving oxygen and any hydrogen within `1.25 Å` of it from `atom_array` and emit a prep warning so neither RDKit/`tmol` nor `GLYCAM_06j-1` encounters a pentavalent anomeric carbon.

#### Transitive partner assignment before cropping
In remediated wwPDB/SAbDab mmCIF and PDB structures, branched N-glycans often sit on their own oligosaccharide `chain_id`s separate from the antigen protein chain.
1. Run `_detect_covalent_links` on the water-stripped, mainchain-validated `AtomArray` **before** `_apply_cropping`.
2. Seed per-block partner labels from `chain_id in paratope_set` (`"paratope"`) and `chain_id in antigen_set` (`"antigen"`).
3. **Glycosidic-scoped partner BFS *(our call)*:** Run BFS/connected-component traversal strictly over **`glycosidic`** `CovalentLink` edges (`link.link_type == "glycosidic"`):
   - If any glycosidic connected component contains blocks seeded as **both** `"paratope"` and `"antigen"`, raise `ValidationError` (*inter-partner glycosidic cross-links cannot undergo rigid-body unbinding*).
   - Every block in a glycosidic component touching `"paratope"` inherits `"paratope"`; every block in a glycosidic component touching `"antigen"` inherits `"antigen"`.
   - `disulfide` links retain existing protein-only semantics (preserving full backward compatibility for protein-only structures and existing inter-partner disulfide tests).
4. Non-covalent HETATMs (`ZN`, `CA`, free oligosaccharides, cofactors) take their partner from their `chain_id` (e.g., structural ions on chain `A` belong to `antigen`, and a free glycan ligand on chain `G` is included by passing `--antigen A,G`).
   - **Unpartitioned HETATMs under `crop_mode="none"` + `HetatmPolicy.PRESERVE` *(our call)*:** If a preserved non-polymer block belongs to neither `paratope` nor `antigen` after transitive propagation, raise `ValidationError` instructing the user to include its chain in `--paratope` or `--antigen` or switch to `--crop-mode chains`. Leaving unpartitioned HETATMs stationary during `+10,000 Å` rigid-body unbinding would silently corrupt $\Delta\Delta G$. (Unassigned polymer chains under `crop_mode="none"` retain existing backward-compatible behavior.)

#### Cropping & `HetatmPolicy` integration
- **`crop_mode="chains"`:** Retain all blocks assigned to `"paratope"` or `"antigen"` (which now automatically keeps separate-chain covalent glycans attached to `paratope`/`antigen` while dropping unrelated chains and their glycans).
- **`crop_mode="domains"`:**
  - Include all `"paratope"`-assigned blocks (including Fab V-region glycans!) in `paratope_coords`.
  - Evaluate distance to `paratope_coords` across all `"antigen"`-assigned blocks and run the existing polymer `stitch -> pad -> stitch` pass.
  - **Atomic covalent-tree retention *(our call)*:** After initial radius selection and polymer stitching/padding, inspect every `glycosidic` `CovalentLink` connected component: if *any* block in a covalent glycan tree (the host `ASN`/`SER`/`THR` or any sugar in the tree) is marked kept, mark the **entire** glycosidic component (host residue + all attached sugars) kept, then run one final polymer `pad -> stitch` pass on antigen runs if a newly rescued host residue created an isolated 1-residue polymer island. This guarantees domain cropping never leaves severed glycosidic bonds or single-residue polymer islands.
- **`_enforce_hetatm_policy`:** Classify each non-polymer block's opposing partner using its resolved transitive partner (`"paratope"` vs `"antigen"`) rather than raw `chain_id`, so separate-chain interface glycans trigger `InterfaceHetatmError` under `STRICT`, strip cleanly with warnings under `WARN_AND_STRIP`, and survive intact under `PRESERVE`.
- **Final `PreparedComplex`:** Recompute `covalent_links` on the final kept/cleaned `AtomArray` indices and populate `paratope_block_indices` and `antigen_block_indices` from the resolved transitive partner assignment. Downstream Phase-2 `+10,000 Å` unbound translation, `resolve_interface_active_region` (12.0 Å), and OpenMM PBC re-imaging then automatically keep every covalent glycan rigidly attached to its host partner.

---

### 5.2 Cached `tmol` `PoseBuildContext`, Non-Bonded Metal Contract, Atomic Shells & Scoring (`src/boundry/scoring/{shell,phase2}.py`, `src/boundry/ensembles/{base,tmol_backrub,tmol_fastrelax}.py`, `src/boundry/core/cache.py`, `src/boundry/workflows/{design,optimize}.py`)

#### Single-model `PoseBuildContext` caching
`tmol.ligand.prepare_ligands` raises `TypeError` if passed an `AtomArrayStack` with $N > 1$ models directly. Additionally, re-running RDKit SMILES/MMFF94 parameterization on every `PoseStack` call wastes seconds per complex.
- Add `_get_or_build_pose_context(prepared: PreparedComplex, target_device: torch.device) -> PoseBuildContext` for structures where `not bool(np.all(prepared.is_polymer))`:
  - Always derive the context from **`prepared.atom_array`** (sanitized single-frame `AtomArray`) whose `.bonds` contains intra-residue bonds from `struc.connect_via_residue_names(sample_frame, inter_residue=False)` (with a distance-based intra-residue covalent bond fallback for any non-CCD multi-atom HETATM block whose residue name yields zero CCD bonds, so custom organic ligands in pure-`tmol` work smoothly) plus `prepared.covalent_links` via `_add_covalent_links_to_bond_list`—never `metalc` coordination bonds.
  - Build `context = build_context_from_atom_array(sample_frame, prepare_ligands=True, ligand_seed=0, device=target_device)` once and cache it per `(prepared, target_device)` (bounded cache or `WeakKeyDictionary` *(builder discretion)*), calling `_register_param_db(context.packed_block_types, context.parameter_database)`.
  - Reuse that **identical** cached `PoseBuildContext` via `context=build_context` in `tmol.pose_stack_from_atom_array(...)` across `build_pose_stack_from_prepared`, OpenMM `_solute_frames_to_pose_stack`, `EnsembleCache.get`, and `materialize_lead_pdb`.
  - Keep `ligand_seed=0` fixed so prepared ligand conformer/parameterization is deterministic across runs and matches `EnsembleCache` hits.
  - Wrap `LigandPreparationError` from `tmol` in `ValidationError` with an actionable hint (naming the failing block and suggesting `--hetatm-policy warn_and_strip` or checking input geometry/bond chemistry).

#### Non-bonded structural metal-ion contract in `tmol` *(our call)*
Pass `find_additional_metal_coordination=False` to **all** `tmol.pose_stack_from_atom_array(...)` calls (and never add `metalc` coordination bonds to `AtomArray.bonds`). Under this setting, `tmol` still assigns its built-in metal block types (`ZN_tetrahedral`, `CA_irregular`, `MG_octahedral`, etc.) and evaluates full `beta2016` non-bonded electrostatics, Lennard-Jones, and LK solvation (matching OpenMM's non-bonded point-charge ion model), while suppressing automatic distance-triggered `:metal_*` inter-residue bonds so:
- Cross-interface `CA²⁺`/`ZN²⁺` ions never form artificial inter-partner covalent bonds that would stretch to `+10,000 Å` during rigid-body unbinding (corrupting `cart_lengths` / `ddg_stability_raw`) or mask 1–2/1–3 interface non-bonded interactions.
- Metal-adjacent polymer residues stay standard packable/mutable block types in `PackerPalette`, so `--scan` and `boundry optimize` can freely mutate residues contacting a structural ion.
- Every OpenMM MD frame shares the exact same per-block `tmol` block types as `prepared.atom_array`, so `_solute_frames_to_pose_stack` builds an $N$-frame `PoseStack` directly against `_get_or_build_pose_context(prepared, target_device)` and `EnsembleCache` v2 achieves 100% warm cache hits with zero schema changes.

#### Atomic covalent-tree shell & active-region boundaries + Backrub co-rotation *(our call)*
- **8.0 Å Phase-2 shells (`src/boundry/scoring/shell.py`):** Add an optional keyword argument `covalent_links: Sequence[CovalentLink] = ()` to `resolve_shell` and `group_mutations_by_shell` (preserving 100% backward compatibility for direct callers that omit it) and pass `covalent_links=prepared.covalent_links` from `phase2.py` and `workflows/{score,optimize,design}.py`. Whenever any block of a `glycosidic` connected component (`link.link_type == "glycosidic"`) lies within the distance cutoff, expand `shell_indices` to include the **entire** `glycosidic` component (host `ASN`/`SER`/`THR` + all attached sugar blocks).
- **12.0 Å Phase-1 active region (`src/boundry/ensembles/base.py`):** Apply the same `glycosidic` connected-component expansion inside `resolve_interface_active_region` whenever `explicit_residues is None`.
- **Zero protein-only impact & strict drift invariance:** Protein-only and disulfide-only structures (`glycosidic` links empty) retain bit-for-bit identical `ShellGroup`s, `active_region_indices`, and `EnsembleCache` keys. For glycosylated complexes, every glycan tree touching a shell or active region is wholly inside the shell—allowing `ConjugatedChiSampler` + `_write_group_members` (`phase2.py`, `C-pre` in `tmol_fastrelax.py`) and shell-masked Cartesian L-BFGS to relax the host sidechain and full glycan tree together while keeping exterior blocks strictly untouched (`max_abs_exterior_drift == 0.0`).
- **Protocol B Backrub (`src/boundry/ensembles/tmol_backrub.py`):** In `enumerate_backrub_segments`, start pivot `i` rotates only `("C", "O")` and end pivot `j` rotates only `("N", "H")` (leaving any glycan attached to `i` or `j` stationary). For any interior polymer block `k` ($i < k < j$) belonging to a `glycosidic` component:
  - If all non-polymer sugar blocks in `k`'s `glycosidic` tree are in `active_set` (always true under default `resolve_interface_active_region`), set `moved_mask = True` on all atoms of those attached sugar blocks as well so `k` and its glycan tree co-rotate rigidly around `CA_i -> CA_j` with zero glycosidic bond distortion.
  - If a caller passed an explicit `active_region` that included `k` while omitting one or more attached sugar blocks of `k`, skip Backrub segments where $i < k < j$ so `atom_mask & active_coord_mask` never shears a glycosidic bond.
  - `_enumerate_chi_moves` continues to skip `covalent_blocks`.

#### Lead structure export (`workflows/design.py` & `workflows/optimize.py`) *(our call)*
- In `pose_to_atom_array_preserving_numbering`, use `prepared.block_types[b_idx]` for non-mutated blocks (preserving original CCD names like `CL` even if `tmol`'s internal `name3` is `1CL`) and `bt.name3` when a polymer residue has been mutated, while keeping `hetero = not bool(prepared.is_polymer[b_idx])` and original `(chain, resseq, icode)`.
- Extend `materialize_lead_pdb` to write mmCIF atomically when `output_path` ends in `.cif`/`.mmcif` (retaining PDB atomic write for `.pdb`, which continues raising `ValidationError` on explicit `.pdb` paths with `>1`-character chain IDs). In `optimize_interface`, automatically switch lead output filenames to `lead_<k>.cif` instead of `lead_<k>.pdb` whenever any preserved chain ID has length `> 1` or any residue name has length `> 3`, relaxing `_validate_lead_pdb_chain_ids` accordingly (keeping `.pdb` for standard 1-char chains and $\le 3$-char residue names so existing callers and tests stay untouched).

---

### 5.3 OpenMM `GLYCAM_06j-1` + Structural Ion Bridge (`src/boundry/ensembles/openmm_md.py`)

#### Force-field stack (zero custom ion XML)
Empirically verified on OpenMM `8.6.1`:
- **`gbn2`:** `app.ForceField("amber14-all.xml", "amber14/GLYCAM_06j-1.xml", "amber14/tip3pfb.xml", "implicit/gbn2.xml")`
  - Because `prepare_complex` strips crystallographic waters, including `amber14/tip3pfb.xml` adds all 57 Amber monatomic ion templates (`CA`, `ZN`, `MG`, `MN`, `FE`, `FE2`, `CU`, `CO`, `NI`, `NA`, `K`, `CL`, etc.) into `NonbondedForce`, and `implicit/gbn2.xml` (`GBSAGBn2Force.getStandardParameters`) automatically derives GBn2 radii/screening from `NonbondedForce` charges + topology `mbondi3` rules.
  - Protein-only templates in `amber14-all.xml` are unaffected (`GLYCAM_06j-1.xml` and `tip3pfb.xml` only add carbohydrate, `NLN`/`OLS`/`OLT`, `ROH`/`OME`/`TBT`, water, and 1-atom ion templates).
- **`tip3pfb`:** `app.ForceField("amber14-all.xml", "amber14/GLYCAM_06j-1.xml", "amber14/tip3pfb.xml")`

#### Non-polymer classification, preflight validation & routing in OpenMM MD
Before entering `PDBFixer` / `Modeller`—and upfront during CPU preflight—classify every non-polymer block in `PreparedComplex`:

1. **Recognized `GLYCAM_06j-1` monosaccharides:**
   - CCD $\to$ 2-character GLYCAM stereoisomer/anomer suffix table:
     | PDB CCD | Sugar | GLYCAM Suffix | Anomeric Carbon | Acetyl / Exocyclic Heavy-Atom Map (PDB $\leftrightarrow$ GLYCAM) |
     | :--- | :--- | :--- | :--- | :--- |
     | `NAG` / `NDG` | $\beta$/$\alpha$-D-GlcNAc | `YB` / `YA` | `C1` | `C7 <-> C2N`, `O7 <-> O2N`, `C8 <-> CME` |
     | `NGA` / `A2G` | $\beta$/$\alpha$-D-GalNAc | `VB` / `VA` | `C1` | `C7 <-> C2N`, `O7 <-> O2N`, `C8 <-> CME` |
     | `BMA` / `MAN` | $\beta$/$\alpha$-D-Man | `MB` / `MA` | `C1` | *(identical heavy-atom names)* |
     | `GAL` / `GLA` | $\beta$/$\alpha$-D-Gal | `LB` / `LA` | `C1` | *(identical)* |
     | `BGC` / `GLC` | $\beta$/$\alpha$-D-Glc | `GB` / `GA` | `C1` | *(identical)* |
     | `FUC` / `FUL` | $\alpha$/$\beta$-L-Fuc | `fA` / `fB` | `C1` | *(identical)* |
     | `XYP` / `XYS` | $\beta$/$\alpha$-D-Xylp | `XB` / `XA` | `C1` | *(identical)* |
     | `SIA` / `SLB` | $\alpha$/$\beta$-Neu5Ac | `SA` / `SB` | `C2` | `C10 <-> C5N`, `O10 <-> O5N`, `C11 <-> CME` |
   - **Linkage prefix resolution:** Collect the sorted tuple of outgoing glycosidic donor oxygen atom names (`link.block_a == b_idx` in `prepared.covalent_links`) on the sugar block:
     - Standard aldoses: `()` $\to$ `0`, `('O1',)` $\to$ `1`, `('O2',)` $\to$ `2`, `('O3',)` $\to$ `3`, `('O4',)` $\to$ `4`, `('O6',)` $\to$ `6`, `('O2','O3')` $\to$ `Z`, `('O2','O4')` $\to$ `Y`, `('O2','O6')` $\to$ `X`, `('O3','O4')` $\to$ `W`, `('O3','O6')` $\to$ `V`, `('O4','O6')` $\to$ `U`, `('O2','O3','O4')` $\to$ `T`, `('O2','O3','O6')` $\to$ `S`, `('O2','O4','O6')` $\to$ `R`, `('O3','O4','O6')` $\to$ `Q`, `('O2','O3','O4','O6')` $\to$ `P`.
     - Ketose sialic acids (`*SA`, `*SB`): match the occupied subset of `{'O4', 'O7', 'O8', 'O9'}` directly against the static `*SA`/`*SB` linkage table (and cross-check against `forcefield._templates` during OpenMM setup, covering `0SA`/`0SB`, `4SA`/`4SB`, `7SA`/`7SB`, `8SA`/`8SB`, `9SA`/`9SB`, and branched `ASA`–`KSA`/`ASB`–`KSB`).
     - Validate that the resolved 3-char GLYCAM template is supported and that all required heavy atoms of that template are present on the sugar block (raising an actionable `ValidationError` naming the residue and any missing heavy atoms if a low-resolution crystal sugar is truncated).
   - **Glycosylated protein host residues:** Any `ASN`, `SER`, or `THR` participating as `block_a` in a `glycosidic` `CovalentLink` maps to `NLN`, `OLS`, or `OLT` — automatically selecting the terminal GLYCAM variant (`NNLN`/`CNLN`, `NOLS`/`COLS`, `NOLT`/`COLT`) if that residue sits at an N-terminal or C-terminal polymer segment boundary in OpenMM's topology. (If an input has a raw 1-residue glycosylated peptide chain—neither N-only nor C-only—raise `ValidationError`.)
   - **Free reducing-end oligosaccharides (`ROH` split & merge):** If a recognized GLYCAM sugar's anomeric carbon (`C1`, or `C2` on `SIA`/`SLB`) has **no** incoming `CovalentLink` and carries a free reducing hydroxyl `O1` (or `O2` on `SIA`/`SLB`), split `O1` (`O2` on `SIA`/`SLB`, ignoring any input `HO1`/`HO2`) into an ephemeral `ROH` residue bonded to the anomeric carbon in the OpenMM `Topology` prior to `Modeller.addHydrogens`. After `Modeller.addHydrogens`, fold `ROH`'s `O1` (and OpenMM-added `HO1`) back into the parent sugar's `solute_spec` atom list so `len(solute_spec) == len(prepared.numbering_map)` stays strictly 1-to-1. (If an unlinked sugar is missing `O1`/`O2` completely, raise an actionable `ValidationError` describing the broken/unattached anomeric carbon.)
   - **OpenMM topology construction & protonation:**
     - Strip hydrogens from both polymer residues and GLYCAM sugar blocks prior to `PDBFixer`/`Modeller` (leaving non-GLYCAM organic blocks' hydrogens intact for future Issue `#12` compatibility).
     - Translate PDB acetyl heavy-atom names (`C7/O7/C8` $\to$ `C2N/O2N/CME`; `C10/O10/C11` $\to$ `C5N/O5N/CME`) on GLYCAM blocks in the OpenMM topology, add intra-residue heavy-atom bonds from each matched GLYCAM template directly onto `fixer.topology`, and add inter-residue `CovalentLink` bonds (glycosidic + disulfide + ephemeral `ROH` `C1-O1`/`C2-O1` bonds) directly onto `fixer.topology`.
     - Extract `[(h_name, parent_name), ...]` hydrogen pairs directly from `forcefield._templates[tmpl_name]` for every GLYCAM sugar, ephemeral `ROH`, and glycosylated `NLN`/`OLS`/`OLT` residue, and pass `variants=variants` and `residueTemplates=residue_templates` into `modeller.addHydrogens(forcefield, ...)` and `forcefield.createSystem(modeller.topology, ..., residueTemplates=...)`. Original PDB residue names (`ASN`, `NAG`, `BMA`, `MAN`, `FUC`, `SIA`, `SLB`) stay intact in `modeller.topology`!
   - **Frame extraction back to `tmol` (`_solute_frames_to_pose_stack`):**
     - Map GLYCAM acetyl heavy-atom names back to PDB CCD names (`C2N/O2N/CME` $\to$ `C7/O7/C8`; `C5N/O5N/CME` $\to$ `C10/O10/C11`), fold any ephemeral `ROH` atoms back into their parent sugar block, and strip OpenMM GLYCAM hydrogen atoms from non-polymer sugar blocks before `tmol` `PoseStack` construction *(our call: OpenMM GLYCAM hydrogen names like `H2N`/`H3M`/`H4O` differ from PDB CCD / RDKit names like `HN2`/`H81`/`HO4`, whereas `tmol` `pose_stack_from_atom_array(..., context=build_context, optimize_hydrogens=False, find_additional_metal_coordination=False)` deterministically places heavy-bonded sugar hydrogens from `build_context` using the MD heavy-atom geometry and immediately settles them during `_settle_built_pose_stack`)*.

2. **Monatomic structural ions:**
   - Match 1-atom non-polymer blocks against the supported Amber `tip3pfb.xml` 1-atom ion table (and `forcefield._templates` during OpenMM setup) by `(res_name, element)` (case-insensitive normalization for mixed-case OpenMM names like `Ag`/`Be`/`Ce` while supporting uppercase PDB names `ZN`, `CA`, `MG`, `MN`, `FE`, `FE2`, `CU`, `CO`, `NI`, `CD`, `HG`, `NA`, `K`, `CL`, `BR`, `F`, `IOD`). Pass explicit `residueTemplates` entries where multiple oxidation states share an element (e.g., `FE` vs `FE2`).

3. **Unmatched non-polymer small molecules & fail-fast pure-Python preflight *(our call)*:**
   - Provide a zero-OpenMM-import preflight validator `validate_openmm_nonpolymers(prepared: PreparedComplex) -> None` backed by the single-source-of-truth static GLYCAM CCD/heavy-atom/linkage tables (checking required heavy atoms, unlinked reducing `O1`/`O2`, and `>1`-residue glycosylated peptide chains) and supported Amber `tip3pfb.xml` monatomic ion table.
   - Invoke `validate_openmm_nonpolymers(prepared)` whenever `not bool(np.all(prepared.is_polymer))` and OpenMM MD is required—in `check_mutations`, `check_optimize`, `generate_ensemble`, `score_mutations` (before Stage 1 of `--mode accurate`), `optimize_interface` (before Round 1 / Stage 1), and at the entry of `OpenMMMdGenerator._run_openmm_md` (which additionally verifies template presence in `forcefield._templates`).
   - Collect any remaining non-polymer blocks into `unmatched_blocks` and route them through the small-molecule validation / `_register_small_molecule_templates(forcefield, prepared, unmatched_blocks)` seam. In Issue `#2`, when `unmatched_blocks` is non-empty, fail in `<1 ms` with a `ValidationError` listing the unsupported block IDs/names and hinting `--mode default` / `--mode fast` (pure-`tmol` scoring supports organic ligands today) or `--hetatm-policy warn_and_strip`. When Issue `#12` lands, `openmmforcefields` (`GAFFTemplateGenerator` / `SMIRNOFFTemplateGenerator`) plugs directly into this seam.

#### OpenMM positional restraints on glycans & structural ions (`_add_positional_restraints`)
- **Exterior glycan blocks (`b_idx not in active_region`):** Apply the standard flat-bottom harmonic restraint (`k = config.restraint_k_kcal_mol_a2`, `r0 = config.restraint_flat_bottom_angstrom`, default `5.0 kcal/mol/Å²`, `0.5 Å`) to pyranose/sialic ring heavy atoms (`C1, C2, C3, C4, C5, O5`, or `C2, C3, C4, C5, C6, O6` for `SIA`/`SLB`).
- **Active-region covalently anchored vs free reducing glycans *(our call)*:**
  - **Covalently protein-anchored active-region glycans** (`b_idx in active_region` belonging to a `glycosidic` component anchored to a polymer residue) stay completely **unrestrained**, preserving full glycan-shield breathing during MD.
  - **Non-covalent (free reducing) mono-/oligosaccharide components wholly inside `active_region`** (lacking any polymer `glycosidic` anchor and having no exterior restrained block in their connected component) receive the same gentle flat-bottom harmonic ring restraint (`k = config.restraint_k_kcal_mol_a2`, `r0 = config.restraint_flat_bottom_angstrom`, default `5.0 kcal/mol/Å²`, `0.5 Å` free pocket) so untethered carbohydrate ligands do not diffuse out of shallow binding pockets during 2 ns implicit-solvent `gbn2` MD.
- **Monatomic structural ions *(our call)*:** Apply the flat-bottom harmonic restraint (`k = config.restraint_k_kcal_mol_a2`, `r0 = config.restraint_flat_bottom_angstrom`, default `0.5 Å` free pocket) to all preserved monatomic ions—including inside the active region—so unchelated classical point-charge metals (`ZN²⁺`, `CA²⁺`, `MG²⁺`) never diffuse out of their coordination pocket during 2 ns implicit-solvent `gbn2` MD, while still permitting local thermal motion and full `tmol` Phase-2 relaxation.
- **PBC re-imaging (`tip3pfb`):** Because `_solute_connected_components` uses `modeller.topology.bonds()`, covalently attached glycans automatically stay in the exact same connected component as their host protein chain during minimum-image re-imaging; non-covalent structural ions/free glycans already belong to `paratope_atom_mask` or `non_paratope_components` via `prepared.paratope_block_indices` and `antigen_block_indices`.

---

### 5.4 Documentation & End-to-End Verification

#### Docs & packaged manual
- Update `docs/technical-design.md` (§2, §5.2) and packaged CLI manual pages (`src/boundry/data/manual/{overview,cli,protocols,workflows}.md`) to reflect full `--hetatm-policy preserve` support for glycans + ions across all modes and organic cofactors in pure-`tmol` modes (`fast`/`default`).

#### Automated test suite (offline & CPU-fast in CI)
1. **Unit & contract tests:**
   - `tests/core/test_prep.py`: separate-chain covalent N-glycan tree (`ASN` on chain `A`, branched `NAG(FUC)-NAG-BMA-MAN` on chain `D`) inheriting `antigen` across `crop_mode="chains"` and `crop_mode="domains"` (including atomic rescue of host+tree and 1-residue host island padding); `XYS` and `SIA:C2`/`SLB:C2` ketose link detection; residual leaving `O1`/`O2` stripping on linked sugars; inter-partner `glycosidic` cross-link `ValidationError` while inter-partner `disulfide` links retain backward-compatible behavior; unpartitioned HETATM under `crop_mode="none"` + `PRESERVE` `ValidationError`.
   - `tests/ensembles/test_openmm_md.py`: `GLYCAM_06j-1` branched `ASN-NAG(FUC)-NAG-BMA-MAN` + `SIA`/`SLB` + `XYS` + free reducing `NAG` (`ROH` split/merge) + terminal `NNLN`/`CNLN` + `ZN`/`CA` structural ions across **both** `gbn2` and `tip3pfb` (verifying `1:1` residue alignment, finite energies, flat-bottom restraints on exterior glycans, monatomic ions, and active-region free reducing sugars while keeping covalently anchored active-region glycans unrestrained, and warm `EnsembleCache` hits); pure-Python `validate_openmm_nonpolymers` failing fast (`<1 ms`) in `check_mutations(..., mode="accurate")`, `check_optimize(..., mode="accurate")`, and pre-Stage-1 `score_mutations(..., mode="accurate")` on unmatched organic small molecules or truncated glycans with actionable `--mode default` hints.
   - `tests/scoring/test_phase2.py`, `tests/scoring/test_shell.py` & `tests/ensembles/test_tmol_*.py`: atomic `glycosidic` connected-component expansion in `resolve_shell` / `group_mutations_by_shell` (8.0 Å) and `resolve_interface_active_region` (12.0 Å); Backrub rigid co-rotation of interior glycosylated hosts + attached glycan trees (and skipping incomplete manual active regions) with zero glycosidic bond distortion; cached multi-frame `PoseBuildContext` (`N > 1` `AtomArrayStack` without `TypeError`); non-bonded `tmol` structural metals (`find_additional_metal_coordination=False`) verifying cross-interface `CA`/`ZN` unbound stability without `cart_lengths` explosion, metal-adjacent residue mutability in `PackerPalette`, and warm `EnsembleCache` hits; covalent glycan + structural ion + organic cofactor end-to-end scoring in `B`, `C-pre`, `C-post`, and Phase 2 with `max_abs_exterior_drift == 0.0` and non-zero glycan–paratope interface interaction when a CDR mutation clashes with a conserved epitope glycan.
   - `tests/workflows/test_optimize.py` / `tests/workflows/test_design.py`: multi-round `optimize_interface` on a glycosylated and metal-containing complex (including auto-`.cif` fallback for `>1`-char chain IDs, mutating metal-adjacent residues, and skipping glycosylated `ASN` in designable position auto-selection).
2. **Real glycosylated SAbDab complex integration test (Issue `#2` Done-When criterion):**
   - Bundle a compact, authentic interface crop of **SAbDab PDB `6WPS`** (S309 Fab chains `H`/`L` + SARS-CoV-2 Spike RBD chain `A` with the native covalent `ASN343` core-fucosylated `NAG`/`FUC`/`BMA`/`MAN` glycan tree sitting directly inside the 8.0 Å CDR shell, keeping separate wwPDB oligosaccharide chain IDs) in `tests/fixtures/`.
   - Verify `boundry.score_mutations(..., hetatm_policy=HetatmPolicy.PRESERVE)` end-to-end across OpenMM MD (`A-gbn2` / `D-gbn2` micro-MD) and pure-`tmol` (`B-short`, `C-pre`) + Phase 2 `beta2016`, asserting:
     - All glycan blocks (`NAG`, `FUC`, `BMA`, `MAN`) remain present in `PreparedComplex`, the MD `PoseStack`, and the Phase-2 8.0 Å shell (zero stripped glycans),
     - Wild-type identity control mutation has $|\Delta\Delta G| \approx 0$,
     - A steric-clash mutation facing the `N343` glycan produces finite, strongly destabilizing $\Delta\Delta G$ compared to stripping the glycan (`WARN_AND_STRIP`), proving the glycan actively participates in interface scoring.

---

## 6. What's Left to the Builder

- **Module decomposition:** Whether the CCD $\leftrightarrow$ `GLYCAM_06j-1` & ion adapter lives in a dedicated internal helper module (`src/boundry/ensembles/_glycam.py`) imported by `openmm_md.py` or inline inside `openmm_md.py`.
- **`PoseBuildContext` cache container:** Choosing between a `WeakKeyDictionary` on `PreparedComplex` and a bounded LRU dict keyed on `(structure_fingerprint, target_device)`.
- **Bundled `6WPS` SAbDab fixture size:** Selecting the exact interface crop radius around the S309–RBD `N343` proteoglycan epitope so the fixture retains authentic coordinates, covalent `NAG`/`FUC`/`BMA`/`MAN` branching, and separate oligosaccharide chain IDs while running the full OpenMM MD + `tmol` Phase-2 integration test in `<10s` on CPU in CI.
