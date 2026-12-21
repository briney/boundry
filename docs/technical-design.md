# Boundry — Technical Design

## 1. Intent & Architectural Framing

`boundry` recreates and extends Rosetta's `flex_ddG` protocol ([Barlow et al., *J. Phys. Chem. B* 2018](https://pubmed.ncbi.nlm.nih.gov/29401388/); [`Kortemme-Lab/flex_ddG_tutorial`](https://github.com/Kortemme-Lab/flex_ddG_tutorial)) as a GPU-batched Python/PyTorch library built on [`tmol`](https://github.com/RosettaCommons/tmol) (`PoseStack`, `beta2016`/`RosettaGenFF`, `KinForest`, `tmol.pack`, `tmol.optimization`, `tmol.relax`) and [OpenMM](https://openmm.org/).

In legacy `ddG-backrub.xml`, the protocol consists of:
1. **Phase 1 (WT Conformational Sampling):** Initial constrained minimization followed by 35,000 Backrub Monte Carlo steps on the **wild-type** complex to generate $N = 35\text{–}50$ near-native backbone conformations.
2. **Phase 2 (`finish_ddg_post_backrub`):** For each ensemble snapshot, branch into **WT** (repack 8.0 Å shell $\rightarrow$ $C_\alpha$–$C_\alpha$-restrained minimization $\rightarrow$ rigid-body unbound separation) and **Mutant** (mutate + repack 8.0 Å shell $\rightarrow$ restrained minimization $\rightarrow$ rigid-body unbound separation), then average $\Delta G_{\text{mut}} - \Delta G_{\text{WT}}$ across frames and apply a Generalized Additive Model (GAM) term reweighting.

`boundry` maps Phase 2 natively onto GPU-batched `tmol` `PoseStack` operations, decouples Phase 1 into a pluggable `EnsembleGenerator` interface so four sampling protocols (A, B, C, and D) can be compared head-to-head under identical Phase-2 evaluation, and amortizes both WT ensemble generation (once per round) and WT Phase-2 shell reference evaluation (once per unique 8.0 Å shell).

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- Implement all **four** GPU-accelerated `flex_ddG` protocol variants (**A**, **B**, **C** [`C-pre` & `C-post`], and **D** [A+C hybrid]) behind a single protocol interface and benchmark them head-to-head.
- First-class antibody structure handling: lossless Chothia/IMGT/Kabat insertion-code mapping (e.g., `H:Y100AW` $\leftrightarrow$ `ResidueId("H", 100, "A")`) and arbitrary multi-chain partner partitioning (e.g., `paratope_chains=["H", "L"]`, `antigen_chains=["A"]` or `["A", "B"]`).
- **Glycan-aware & non-water HETATM interface scoring (`--hetatm-policy preserve`):** Core data models, covalent-link graphs, partner partitioning, shell resolution, and `HetatmPolicy` operate generically over string chemical blocks (defaulting to `HetatmPolicy.STRICT` for zero breaking changes on protein-only benchmarks). Under `HetatmPolicy.PRESERVE`, `boundry` supports two capability tiers with zero new dependencies:
  - **All protocols & modes (including OpenMM MD `gbn2`/`tip3pfb` and `--mode accurate`):** Covalently linked `N`-/`O`-glycans, free reducing `GLYCAM_06j-1` oligosaccharides (`amber14/GLYCAM_06j-1.xml`), and the 17 end-to-end supported monatomic structural metal/halide ions (`amber14/tip3pfb.xml`: `CA`, `CD`, `CO`, `CU`, `FE`, `FE2`, `HG`, `K`, `MG`, `MN`, `NA`, `NI`, `ZN`, `CL`, `BR`, `F`, `IOD`).
  - **Pure-`tmol` protocols & modes (`--mode fast`, `--mode default`, `B`, `C`, `single_frame`):** Arbitrary non-GLYCAM organic small-molecule ligands and cofactors as well (via cached deterministic `tmol` RDKit/MMFF94 ligand preparation). Unmatched non-GLYCAM small molecules in OpenMM MD fail fast via an explicit small-molecule template-registration seam (follow-up Issue `#12` for GAFF2/OpenFF via `openmmforcefields`).
- 19× WT Phase-2 amortization for site-saturation scans via identical-shell grouping plus automatic VRAM-bounded `PoseStack` chunking across 24–192 GB NVIDIA GPUs.
- Native `beta2016` per-term energy extraction (both inter-partner binding and monomer stability deltas) reported directly in raw `tmol` `beta2016` REU, plus empirically calibrated multi-protocol runtime modes (`fast`, `default`, and two-stage funnel `accurate`).
- Clean Python APIs and a 5-command CLI (`manual`, `doctor`, `score`, `optimize`, `benchmark`) covering all three deployment modes: single-structure scoring/scanning and multi-complex Parquet/Arrow manifest scoring via unified `boundry score`, plus multi-round saturation beam search via `boundry optimize`.
- Reproducible SKEMPI v2 / AB-Bind / ZEMu head-to-head benchmarking harness built into the repository.

### Non-Goals (Initial Proving Runs)
- *De novo* antibody or backbone generation (e.g., RFdiffusion, Boltz).
- Bundling neural sequence design models inside `boundry`. External generators plug into `boundry` through a lightweight `ProposalGenerator` protocol or call `score_mutations` directly.
- Alchemical explicit-solvent free energy perturbation (FEP / TI).
- OpenMM MD force-field parameterization of arbitrary non-GLYCAM organic small molecules (`openmmforcefields` / GAFF2 / OpenFF — tracked in follow-up Issue `#12`; arbitrary organic small molecules are supported today in pure-`tmol` modes `fast` and `default`).
- Mutating carbohydrate blocks or covalently glycosylated `ASN`/`SER`/`THR` anchor residues, or *de novo* in silico glycosylation of unglycosylated sequons lacking coordinates in the input structure.

### Anti-Goals (Failure Conditions Even If Code Runs)
- **Global repacking or unmasked exterior motion outside the 8.0 Å neighborhood shell:** Non-local rotamer flips or lever-arm coordinate drift inject multi-kcal/mol noise and destroy mutational ranking.
- **Objective mismatch between packer, minimizer, and scorer:** All Phase-2 packing, minimization, and energy evaluation must use the exact same `tmol` `beta2016` score function.
- **Re-running WT Phase-1 ensemble generation per mutation** during site-saturation or multi-variant batch scoring.
- **Reusing legacy `talaris2014` GAM spline coefficients (`apply_zemu_gam`) or post-hoc rescaling on `beta2016` energy terms:** `boundry` operates strictly in raw `tmol` `beta2016` REU for scale-invariant relative ranking.
- **Scrambling or dropping PDB insertion codes** on antibody inputs, mutation specifications, or output structures.
- **Hardcoding 20-amino-acid integer tables or destructive HETATM stripping** inside core structure/shell containers in ways that block future glycan/HETATM scoring.

---

## 3. Constraints, Runtime Environment & Hardware Scaling

- **Core runtime:** Python $\ge 3.12$, PyTorch $\ge 2.11$, `tmol` (`tmol[cu12]` for NVIDIA CUDA acceleration; pure CPU fallback supported), `typer >= 0.12`, `biotite >= 1.0`, `numpy >= 2.0`.
- **MD & structure prep:** `openmm >= 8.1` (optional `[md]` extra for Protocols A and D; supports CUDA/OpenCL/HIP/CPU) and `pdbfixer` (MD missing-atom/hydrogen repair).
- **GPU hardware boundary & CUDA architecture tiers:** `tmol`'s compiled GPU kernels require **NVIDIA CUDA GPUs**. Development, unit tests, structure prep, and small smoke tests run cleanly on **CPU** (including non-CUDA workstations such as AMD ROCm hosts). Production GPU runs dynamically size `PoseStack` batches from `torch.cuda.get_device_properties(device).total_memory` and atom count using a linear + cubic per-pose memory budget (clamped down to `1` pose/batch for giant trimers) plus automatic CUDA OOM batch-halving retry across `PoseStack` packing, minimization, and scoring:
  - **24 GB workstation/cloud GPUs** (`sm_86`/`sm_89`): ~128–256 poses/batch (~480-residue complex),
  - **48 GB datacenter GPUs** (`sm_89`, e.g., L40S): ~256–512 poses/batch (~480-residue complex),
  - **80 GB datacenter GPUs** (`sm_80`/`sm_90`, e.g., A100/H100): ~480–1024 poses/batch (~480-residue complex),
  - **192 GB Blackwell GPUs** (`sm_100`, e.g., B200): $\ge 1024\text{–}2048$ poses/batch (~480-residue complex; scaling down to $\le 40$ poses/batch, ~35 at 30,000 atoms, on `>1,800`-residue viral homotrimers).
- **Scheduler-agnostic single-GPU process model:** Each `boundry` invocation targets a single GPU (or CPU) with explicit path flags (`--data-dir`, `--cache-dir`, `--output`) and zero hidden `$HOME` state dependencies. Multi-GPU and multi-node parallelism (M3 benchmarks and Mode 3 oracle runs) is driven externally by any scheduler, container runner, or agent orchestrator via deterministic manifest sharding (`--shard-index` / `--num-shards`) and atomic per-complex checkpoints. `boundry` carries no scheduler-specific code or hand-written `#SBATCH` templates.
- **Licensing:** Strictly permissive stack throughout—MIT (`boundry`, `OpenMM` components, `typer`), BSD-3-Clause (`tmol`, `biotite`), LGPL/MIT (`OpenMM`/`pdbfixer`). Zero Rosetta commercial license dependencies.

---

## 4. Approaches & Four-Protocol Matrix

### Why Pit Four Protocols Head-to-Head?

We evaluated three strategies to replace Rosetta's missing `BackrubProtocol` in `tmol`, plus the A+C hybrid:

| Protocol ID | Phase 1 (Ensemble Generator) | Phase 2 (Refinement & Scoring) | Force Fields | Amortizes WT Phase 1? | Handles Bulky / Multi-Site Backbone Accommodation? | Primary Trade-off |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **A (`openmm_md`)** | Restrained OpenMM MD on WT complex (`gbn2` implicit or `tip3pfb` explicit) $\rightarrow$ `tmol` settle | Single full-repulsion 8.0 Å `tmol` pack + shell-masked Cartesian L-BFGS under $C_\alpha$–$C_\alpha$ restraints | AMBER14 $\rightarrow$ `tmol` `beta2016` | Yes (once/round) | Moderate (via MD loop states + local shell minimization) | Strong physical CDR loop sampling; requires MD topology prep + brief `beta2016` frame settle. |
| **B (`tmol_backrub`)** | Batched PyTorch/`tmol` GPU Backrub MC ($N$ chains in lockstep `PoseStack`, scaled to active region + short/MALA ablations) | Identical to Protocol A | Pure `tmol` `beta2016` | Yes (once/round) | Moderate (rigid $C_\alpha$–$C_\alpha$ pivots) | Faithful single-force-field port of Barlow et al.; sequential whole-pose GPU kernel launches (~30–90 s per 35k run) unless shortened/MALA-accelerated. |
| **C (`tmol_fastrelax`)** | Multi-start perturbed `tmol` `FastRelax` (thermal torsion/coord kicks + ramped `fa_rep`) | **`C-pre`**: standard Phase 2 on WT ensemble.<br>**`C-post`**: per-variant perturbed `FastRelax` ensemble. | Pure `tmol` `beta2016` | `C-pre`: Yes<br>`C-post`: No (per variant) | High in `C-post`; Moderate in `C-pre` | Fastest pure-`tmol` option (`C-pre`), and `C-post` allows post-mutation backbone reshaping; heuristic basin-hopping rather than Boltzmann sampling. |
| **D (`openmm_md_fastrelax`, A+C Hybrid)** | Identical to Protocol A (OpenMM restrained MD WT ensemble) | 8.0 Å shell **repulsive-ramped local `FastRelax`** (2–4 cycles of ramped `fa_rep` pack + shell-masked Cartesian L-BFGS) on WT & Mutant branches | AMBER14 $\rightarrow$ `tmol` `beta2016` | Yes (once/round) | **Highest** (physical equilibrium loop states + soft-core mutant backbone accommodation) | ~2–4× slower Phase 2 than Protocol A, but directly targets bulky small-to-large and multi-site CDR mutations. |

*Decision:* Implement all four protocols (including `A-gbn2` vs. `A-tip3p`, `B-35k` vs. `B-short/MALA`, and `C-pre` vs. `C-post` ablations) behind one shared `EnsembleGenerator` + `Phase2Refiner` contract, and expose the empirically validated SKEMPI v2 / AB-Bind Pareto winners as three top-level runtime modes:
- **`--mode fast`:** `B-short(5) + C-pre(5)` (`10` frames, pure `tmol`).
- **`--mode default`:** `B-short(15) + C-pre(15)` (`30` frames, pure `tmol`).
- **`--mode accurate`:** Two-stage top-25% multi-physics funnel — Stage 1 screens all candidates on 5 equispaced frames subsampled from `B-short(15)` and `C-pre(15)` (`10` frames), then Stage 2 promotes the top `max(16, ceil(0.25 * M))` candidates (automatically skipping Stage 1 when `M <= 16`) to `B-short(15) + C-pre(15) + D-gbn2(15)` (`45` frames, reusing the cached `B-short(15)` and `C-pre(15)` ensembles; `--no-funnel` scores all candidates on all `45` frames). Requires `boundry[md]` (`openmm` + `pdbfixer`).

---

### Detailed Protocol Specifications

#### Protocol A — `openmm_md`
1. **Topology prep:** Repair missing heavy atoms/hydrogens (preserving input numbering map), detect disulfides (`CYX`), assign standard pH 7.0 protonation states.
2. **Solvent presets (both benchmarked):**
   - `gbn2` (fast preset): `amber14-all.xml` + `implicit/gbn2.xml`, 2 fs timestep, 0.4 ns equilibration (`200,000` steps) + 2.0 ns production (`1,000,000` steps) at 300 K (`LangevinMiddleIntegrator`, friction $1.0\text{ ps}^{-1}$).
   - `tip3pfb` (explicit gold preset): `amber14-all.xml` + `amber14/tip3pfb.xml`, 10 Å padded cubic/rhombic box, 150 mM NaCl neutralizing ions, PME electrostatics, hydrogen mass repartitioning (HMR, 4 fs timestep), 0.4 ns NPT equilibration (`100,000` steps) + 2.0 ns production (`500,000` steps).
3. **Interface-aware restraints:** Identify active mobile region = all residues within $R_{\text{md}} = 12.0\,\text{\AA}$ (heavy-atom distance) of the inter-partner interface (or explicit user-supplied CDR/target mask). Apply flat-bottom harmonic restraints ($k = 5.0\text{ kcal mol}^{-1}\text{ \AA}^{-2}$, flat-bottom radius $0.5\,\text{\AA}$) to backbone heavy atoms (`N, CA, C, O`) **outside** the mobile region; leave interface/CDR loops completely unrestrained.
4. **Frame extraction & `tmol` settle:** Discard equilibration prefix (first 20%), extract $N = 35\text{–}50$ equispaced frames, strip solvent/ions, deterministically map histidine tautomers (`HID`/`HIE`/`HIP` $\rightarrow$ `tmol` `HIS_D`/`HIS`) and cysteine disulfides (`CYX` $\rightarrow$ `CYD`), load as a single `PoseStack` of shape `[N, max_atoms, 3]`, and run one batched $C_\alpha$–$C_\alpha$-restrained `tmol` `beta2016` L-BFGS minimization so bond lengths/angles settle into `tmol`'s energy basin before Phase 2.
5. **Phase 2:** Standard single-cycle full-repulsion 8.0 Å `tmol` pack + shell-masked Cartesian L-BFGS under $C_\alpha$–$C_\alpha$ restraints (see §5.4).

#### Protocol B — `tmol_backrub`
1. **Initialization & active-region scope:** Run initial $C_\alpha$–$C_\alpha$-restrained `tmol` minimization on the prepared WT structure, then broadcast into a lockstep `PoseStack` of $N = 35\text{–}50$ independent Markov chains (`coords: [N, A, 3]`). To preserve complex-level `EnsembleCache` amortization across all queried mutations, the default Phase-1 active region matches Protocol A's complex-level interface mask ($R_{\text{active}} = 12.0\,\text{\AA}$ from opposing partner, or an explicit user-supplied `active_region_mask`). Mutations sitting outside the 12.0 Å interface still undergo full Phase-2 8.0 Å shell repacking and minimization on the cached ensemble (callers wanting Phase-1 sampling around a distal allosteric site pass an expanded `active_region_mask`). An optional unamortized `per_site_shell=True` mode is supported inside `boundry.benchmarks` to verify strict parity against single-site 8.0 Å Backrub on ZEMu.
2. **Active segment enumeration:** Precompute all valid contiguous intra-chain backbone segments $(i, j)$ within the active region satisfying $2 \le j - i \le 12$, avoiding chain breaks and proline $N$-pivot distortions.
3. **Lockstep Batched Monte Carlo Loop ($k_B T = 1.2$):** Because a complex-level 12.0 Å interface contains ~3–4× more residues than a single-site 8.0 Å bubble, default trial count scales with active-region size (`steps_per_active_residue = 1500`, capped/configurable) alongside fixed-step ablations (`5,000`, `10,000`, and `35,000` trials):
   - Each step proposes independently per replica $b \in \{0..N-1\}$:
     - **75% Backrub backbone move:** Randomly sample valid segment $(i_b, j_b)$; compute unit axis $\hat{u}_b = (\vec{r}_{C_\alpha(j_b)} - \vec{r}_{C_\alpha(i_b)}) / \|\vec{r}_{C_\alpha(j_b)} - \vec{r}_{C_\alpha(i_b)}\|$ and Gaussian rotation angle $\Delta\theta_b$ (std scaled inversely with segment length, following Smith & Kortemme 2008); apply batched Rodrigues rigid-body rotation to all backbone and side-chain atoms strictly between $C_\alpha(i_b)$ and $C_\alpha(j_b)$ plus peptide carbonyl `C, O` of $i_b$ and amide `N, H` of $j_b$ (leaving pivot $C_\alpha(i_b)$ and $C_\alpha(j_b)$ coordinates fixed).
     - **25% Continuous side-chain move:** Randomly pick a non-Ala/Gly residue inside the active shell and apply a continuous off-rotamer $\chi$-angle perturbation (sampled from Dunbrack rotamer wells / local Gaussian kick) via `KinForest` forward kinematics.
   - **Scoring:** Evaluate batched `tmol` `beta2016` energy (`gen_bonded`/`cart_bonded` naturally penalizes $N\text{–}C_\alpha\text{–}C$ angle strain at pivot $C_\alpha$ atoms, replacing Rosetta's legacy `mm_bend`).
   - **Vectorized Metropolis accept/reject:** Compute $\Delta E_b = E_b^{\text{prop}} - E_b^{\text{curr}}$; accept where $\Delta E_b \le 0$ or $u_b < \exp(-\Delta E_b / k_B T)$; restore rejected rows in-place on GPU (`coords[~accept] = prev_coords[~accept]`).
4. **Optional Gradient-Assisted Ablation (`B-mala`):** Replace random-walk proposals with short batched Metropolis-Adjusted Langevin Algorithm (MALA) steps using `tmol`'s analytic coordinate gradients inside the active shell (500–2,000 steps) to test whether gradient guidance achieves equivalent diversity in 10–30× fewer GPU kernel launches.
5. **Phase 2:** Identical to Protocol A.

#### Protocol C — `tmol_fastrelax`
1. **Conformer perturbation:** Broadcast starting structure into a `PoseStack` of $N = 35\text{–}50$ replicas. In `C-pre`, the active region is the same complex-level 12.0 Å interface mask used by Protocols A and B (preserving `EnsembleCache` invariance); in `C-post`, the active region is the variant's 8.0 Å mutation shell. Apply independent small Gaussian perturbations to active-region backbone coordinates ($\sigma \approx 0.25\,\text{\AA}$ local Cartesian kicks followed by bonded projection, or $\sigma \approx 3\text{–}5^\circ$ local torsion perturbations) and randomize starting rotamer states inside the active region.
2. **Repulsive-ramped `FastRelax`:** Run 4-stage repulsive-ramped packing + shell-masked Cartesian L-BFGS minimization (`fa_rep` weight ramp: `0.02 -> 0.25 -> 0.55 -> 1.0`, matching standard Rosetta `FastRelax` ramping schedules) strictly inside the active region under $C_\alpha$–$C_\alpha$ restraints.
3. **Sub-modes:**
   - **`C-pre`:** Run steps 1–2 once on WT to produce the cached $N$-frame ensemble, then score all mutations via standard Phase 2 (fast, amortized).
   - **`C-post`:** Introduce each variant's mutation(s) *first*, then run steps 1–2 independently on both WT (once per unique 8.0 Å shell) and Mutant across $N$ replicas so bulky or multi-site mutations can reorganize the CDR loop directly during soft-core `fa_rep=0.02` stages.

#### Protocol D — `openmm_md_fastrelax` (A+C Hybrid)
1. **Phase 1:** Reuse Protocol A's OpenMM restrained MD ensemble (`gbn2` or `tip3pfb`, $N = 35\text{–}50$ frames, settled in `tmol` `beta2016`).
2. **Phase 2:** Replace single full-repulsion pack+min with **local 8.0 Å shell repulsive-ramped `FastRelax`** (configurable 2- or 4-stage `fa_rep` ramp: e.g., `0.10 -> 0.55 -> 1.0` or `0.02 -> 0.25 -> 0.55 -> 1.0`) using shell-masked Cartesian L-BFGS on both the WT shell reference branch and the Mutant branch, with $C_\alpha$–$C_\alpha$ distance restraints anchored to each MD snapshot's own backbone coordinates. This lets steric substitutions (e.g., Gly/Ala $\rightarrow$ Trp/Tyr/Arg) smoothly adjust local CDR geometry around each MD equilibrium state without drifting away from the sampled sub-state or perturbing distant residues.

---

## 5. Shared Core Pipeline & Engineering Details

### 5.1 Data Flow

```text
Input PDB/mmCIF + ComplexSpec (paratope_chains=["H","L"], antigen_chains=["A"])
       │
       ▼
[1. Structure Prep & NumberingMap (Chemical-Block-Agnostic)]
   - Lossless (chain, resseq, icode) <-> canonical block index map
   - Missing heavy atoms / H addition, CovalentLink (disulfides + N-/O-glycans), HetatmPolicy, crop
       │
       ▼
[2. Phase 1: EnsembleGenerator]  ──► EnsembleCache (content-addressed disk cache)
   - Protocol A (OpenMM MD) | Protocol B (tmol Backrub) | Protocol C (tmol FastRelax) | Protocol D (OpenMM MD)
   - Output: WT PoseStack of shape [N, max_atoms, 3]
       │
       ▼
[3. Phase 2: Batched tmol ΔΔG Engine]
   - Shell Resolver: 8.0 Å heavy-atom neighborhood per MutationSet (all chemical blocks)
   - Group MutationSets by identical shell_mask -> run WT Phase 2 ONCE per unique shell
   - Batched tmol.pack (shell=NATAA/mutated, exterior=NATRO)
   - Batched shell-masked Cartesian L-BFGS (Protocols A/B/C-pre) or ramped local FastRelax (Protocol D)
   - Rigid-body unbound separation (+10,000 Å translation, no unbound repacking)
   - Extract per-frame, per-term beta2016 interface ΔΔE_t^(k) AND unbound stability ΔE_t^(k)
       │
       ▼
[4. Aggregation & Multi-Protocol Funnel Combination (Raw REU)]
   - Raw mean/median/std/sem interface ΔΔG + stability ΔΔG + per-term deltas (in beta2016 REU)
       │
       ▼
[5. Workflows: score_mutations / run_oracle_shard (boundry score) | optimize_interface (boundry optimize)]
```

### 5.2 Core Data Models, Glycan/HETATM Scoring & Structure-Prep Policy
Core containers and structure preparation handle both standard polymers and preserved non-polymer chemical blocks (epitope/paratope glycans, monatomic structural metal/halide ions, and pure-`tmol` organic ligands) uniformly:

- **Chemical-block generality & covalent link graph:** Core types identify monomers by open string block names (`block_type: str`, e.g., `"TYR"`, `"NAG"`, `"FUC"`, `"SIA"`, `"ZN"`) and track inter-block covalent bonds explicitly via `CovalentLink(block_a, atom_a, block_b, atom_b, link_type)` covering disulfide `SG–SG` bonds (`<= 2.3 Å`) and aldose (`C1`) / ketose (`C2` on `SIA`/`SLB`) `glycosidic` linkages (`ASN:ND2`, `SER:OG`, `THR:OG1`, and sugar exocyclic oxygens `O1`/`O2`/`O3`/`O4`/`O6`/`O7`/`O8`/`O9` within `1.85 Å`, single closest parent per anomeric carbon, with automatic cleanup of residual unlinked leaving `O1`/`O2` atoms on covalently linked child sugars). Integer 20-AA lookups (`0..19`) are strictly forbidden in structure, topology, shell, and `PoseStack` abstractions (restricted exclusively to amino-acid mutation scan palettes).
- `ResidueId(chain: str, resseq: int, icode: str = "")`: Immutable identifier supporting antibody numbering schemes (`"H:Y100AW"` parses to `Mutation(ResidueId("H", 100, "A"), wt_block="TYR", mut_block="TRP")`, while 3-letter names work uniformly for non-canonical blocks).
- `HetatmPolicy(StrEnum)`: `STRICT` | `WARN_AND_STRIP` | `PRESERVE`.
- **Transitive glycosidic partner assignment & `ComplexSpec` cropping:** `ComplexSpec(structure_path, paratope_chains: tuple[str, ...], antigen_chains: tuple[str, ...], crop_mode: Literal["none", "chains", "domains"] = "chains", crop_radius_angstrom: float | None = None)` seeds partner labels from `paratope_chains` / `antigen_chains` and runs BFS strictly over `glycosidic` `CovalentLink` edges **before** cropping:
  - Separate-chain wwPDB oligosaccharides covalently attached to `paratope_chains` or `antigen_chains` automatically inherit their host partner without requiring users to enumerate oligosaccharide chain IDs (inter-partner glycosidic cross-links raise `ValidationError`; `disulfide` links retain existing protein-only semantics).
  - Under `crop_mode="none"` + `HetatmPolicy.PRESERVE`, any unpartitioned non-polymer block raises `ValidationError` so untethered HETATMs are never left stationary during `+10,000 Å` rigid-body unbinding.
  - `crop_mode="chains"` retains all blocks assigned to `"paratope"` or `"antigen"` (keeping separate-chain covalent glycans attached to partner chains while automatically dropping unrelated chains and their glycans).
  - `crop_mode="domains"` trims giant multi-domain antigens (>1,000 residues) outside `crop_radius_angstrom` (e.g., 25 Å from all `"paratope"`-assigned blocks, including Fab V-region glycans), rescues complete `glycosidic` connected components atomically whenever any block in a covalent glycan tree is kept, stitches `<= 2`-residue internal gaps and pads isolated 1-residue islands to length `>= 2` for clean OpenMM `TER` terminal templates, and applies tight harmonic restraints (`k = 10.0 kcal/mol/Å²`) to the `<= 3` residues flanking every internal and terminal artificial cut during OpenMM MD so truncated domains never unravel.
- **Structure-prep policy (`core/prep.py`) for real-world PDBs:**
  - *Missing atoms & chain breaks:* Rebuild missing side-chain heavy atoms and hydrogens on existing residues only; **do not** synthesize missing internal loops (synthetic loop coordinates inside/near CDRs distort $\Delta\Delta G$). Treat genuine missing internal loops as capped chain breaks (`ACE`/`NME` or neutral termini in OpenMM with positional restraints on flanking gap residues during MD). If a chain break lies within 8.0 Å of a target mutation site, fail-fast (`InterfaceChainBreakError`) by default (with an explicit `allow_interface_breaks=False` override for diagnostic inspection).
  - *HETATMs & modified residues:* Automatically map `MSE` $\rightarrow$ `MET` and strip crystallographic waters. Non-water HETATMs (glycans, structural metal ions, organic ligands) are classified using their resolved transitive partner and routed through `HetatmPolicy`:
    - `STRICT` (default): strip distal HETATMs with warning; raise `InterfaceHetatmError` if any non-water HETATM lies within 5.0 Å of the opposing partner or 8.0 Å of a target mutation.
    - `WARN_AND_STRIP`: log warning and strip interface HETATMs for exploratory runs.
    - `PRESERVE`: retain non-polymer blocks and their `CovalentLink` records intact across two capability tiers:
      - *All protocols & modes (including OpenMM MD `gbn2`/`tip3pfb` and `--mode accurate`):* Native `amber14/GLYCAM_06j-1.xml` parameterization for branched `N`-/`O`-glycans (`NLN`/`OLS`/`OLT` + terminal variants) and free reducing oligosaccharides (ephemeral `ROH` split/merge), plus the 17 end-to-end supported `amber14/tip3pfb.xml` monatomic structural metal/halide ions (`CA`, `CD`, `CO`, `CU`, `FE`, `FE2`, `HG`, `K`, `MG`, `MN`, `NA`, `NI`, `ZN`, `CL`, `BR`, `F`, `IOD`). Covalently anchored active-region glycans stay unrestrained during OpenMM MD, while exterior glycan rings, active-region free reducing sugars, and all monatomic structural ions receive flat-bottom harmonic restraints (`k = 5.0 kcal/mol/Å²`, `r0 = 0.5 Å`).
      - *Pure-`tmol` protocols & modes (`--mode fast`, `--mode default`, `B`, `C`, `single_frame`):* Arbitrary non-GLYCAM organic small-molecule ligands and cofactors as well, via one cached deterministic `tmol` `PoseBuildContext(prepare_ligands=True, ligand_seed=0)` per `(PreparedComplex, device)`. When OpenMM MD is required, pure-Python preflight (`validate_openmm_nonpolymers`) rejects unmatched non-GLYCAM small molecules in `<1 ms` with a hint to use `--mode default`/`fast` or `--hetatm-policy warn_and_strip` (plug-in seam for follow-up Issue `#12` `openmmforcefields`).
- **Atomic glycan shell/active-region expansion & non-bonded metal handling in `tmol`:**
  - `resolve_shell` / `group_mutations_by_shell` (8.0 Å Phase-2 shells) and `resolve_interface_active_region` (12.0 Å Phase-1 active regions) expand transitively over `glycosidic` connected components so every glycan tree touching a shell or active region relaxes atomically with its host `ASN`/`SER`/`THR` (preserving `0.0 Å` exterior drift and bit-for-bit invariance on protein-only complexes). Protocol B Backrub rigidly co-rotates interior glycosylated hosts together with their attached glycan trees around the `CA_i -> CA_j` pivot axis.
  - All `tmol.pose_stack_from_atom_array` calls pass `find_additional_metal_coordination=False` (and never add `metalc` bonds): `tmol` assigns its built-in metal block types (`ZN_tetrahedral`, `CA_irregular`, `MG_octahedral`, etc.) and evaluates full `beta2016` non-bonded electrostatics, Lennard-Jones, and LK solvation while preventing artificial cross-interface metal bonds from stretching during `+10,000 Å` rigid-body unbinding and keeping metal-adjacent polymer residues freely mutable in `PackerPalette`.
  - Lead structure export (`materialize_lead_pdb`) preserves original CCD residue names and `(chain, resseq, icode)` numbering, automatically switching to lossless `lead_<k>.cif` mmCIF export in `optimize_interface` whenever any preserved chain ID has length `> 1` or any residue name has length `> 3`.
- `MutationSet(mutations: tuple[Mutation, ...], label: str | None = None)`: Supports single-point and arbitrary combinatorial multi-point mutations uniformly.
- `EnsembleCache`: Content-addressed on-disk cache keyed by `sha256(canonical_structure_bytes, protocol_config_json, active_region_indices)`. Stores ensemble coordinates `[N, A, 3]`, numbering metadata, and per-frame metadata so repeated calls or resumed campaigns never recompute Phase 1. Cache writes use atomic temp-file-then-rename for safe concurrent multi-process execution.
- `DdGResult`:
  - `mutation_set: MutationSet`
  - `ddg_raw: float` (ensemble mean raw `beta2016` interface $\Delta\Delta G$, in REU)
  - `ddg_stability_raw: float` (ensemble mean unbound/monomer stability delta $\Delta E_{\text{unbound}} = E_{\text{unbound,mut}} - E_{\text{unbound,wt}}$, capturing intra-paratope clashes, `dunbrack_rot` rotamer strain, and bonded distortion)
  - `ddg_std: float` & `ddg_sem: float` (standard deviation / standard error of interface $\Delta\Delta G$ across $N$ frames)
  - `ddg_median: float` (outlier-robust summary)
  - `per_frame_ddg: list[float]`
  - `per_term_interface_deltas: dict[str, float]` (ensemble-mean non-zero inter-partner $\Delta\Delta E_{t,\text{iface}}$ terms)
  - `per_term_stability_deltas: dict[str, float]` (ensemble-mean intra-partner/one-body $\Delta E_{t,\text{unbound}}$ terms, including `dunbrack_rot`, `cart_lengths`, `cart_angles`, `rama`, `fa_ljrep`, `hbond`)

### 5.3 8.0 Å Shell Resolution, 19× WT Amortization & Multi-GPU-Tier Batch Sizing
- **Block-agnostic shell definition:** For a `MutationSet` targeting block indices $T$, the active neighborhood shell $S(T)$ is the set of all chemical blocks (polymer and non-polymer, across both paratope and antigen) having any heavy atom within **$8.0\,\text{\AA}$** of any heavy atom of any block in $T$ (evaluated as the union across the $N$ ensemble frames so $S(T)$ is strictly identical between WT and Mutant branches).
- **Shell-mask grouping:** Given a batch of $M$ `MutationSet`s (e.g., 60 CDR sites $\times$ 19 amino acids $= 1{,}140$ variants), partition the batch by canonical `frozenset(S(T))`.
  - All 19 point substitutions at position $p$ share the exact same shell $S(\{p\})$.
  - The WT Phase-2 branch (repack $S(\{p\})$ as `NATAA`, restrain + minimize, score bound/unbound across $N$ frames) executes **once per unique shell** (60 times instead of 1,140 times—a **19× reduction** in WT Phase-2 compute).
- **VRAM-adaptive `PoseStack` chunking:** Pack and minimize mutant variants across all $N$ frames in batched `PoseStack` chunks bounded by `max_poses_per_batch`, dynamically auto-scaled from `torch.cuda.get_device_properties(device).total_memory` and complex atom count (~128–256 poses on 24 GB GPUs, ~256–512 on 48 GB GPUs, ~512–1024 on 80 GB GPUs, and $\ge 1024\text{–}2048$ on 192 GB GPUs).

### 5.4 Phase-2 Minimization Space & Pairwise $C_\alpha$–$C_\alpha$ Restraints
To guarantee **strict zero distant-atom drift**, exact energy cancellation outside the 8.0 Å shell, and clean handling of chain breaks/cropped domains without torsion lever-arm amplification across whole Ig domains, Phase-2 minimization runs by default in **shell-masked Cartesian space** (`CartesianSfxnNetwork` with `cart_bonded`/`gen_bonded` enabled and coordinate gradients zeroed for all atoms outside the 8.0 Å shell; an optional `min_space="torsion_global"` config ablation is reserved for benchmarking against legacy Rosetta's global restrained `bb`+`chi`+jump minimization).

Within the mobile 8.0 Å shell, backbone motion is regularized by pairwise $C_\alpha$–$C_\alpha$ harmonic distance restraints matching `ddG-backrub.xml`'s `AddConstraintsToCurrentConformationMover` (`CA_only=true`, `max_distance=9.0`, `coord_dev=0.5`, $w_{\text{cst}} = 1.0$):
$$E_{\text{cst}}(x) = w_{\text{cst}} \sum_{(i,j) \in \mathcal{P}} \left(\frac{\|x_{C_\alpha,i} - x_{C_\alpha,j}\|_2 - d_{ij}^{(0)}}{0.5\,\text{\AA}}\right)^2, \quad \mathcal{P} = \big\{(i,j) : d_{ij}^{(0)} \le 9.0\,\text{\AA} \text{ and } \{i,j\} \cap S(T) \neq \emptyset\big\}$$
Here $\mathcal{P}$ includes both **intra-partner and cross-interface** $C_\alpha$ pairs within $9.0\,\text{\AA}$ involving at least one shell residue (preventing artificial partner separation or local loop collapse). Each snapshot $k$ anchors $d_{ij}^{(0)}$ to its *own* pre-Phase-2 backbone coordinates. The restraint energy $E_{\text{cst}}$ is implemented via ~10 lines of sparse PyTorch tensor indexing with analytic `torch.autograd` gradients summed into L-BFGS, and is **strictly excluded** from the final bound/unbound $\Delta\Delta G$ score evaluation.

### 5.5 Unbound State Evaluation, Interface vs. Stability Decomposition
Following `InterfaceDdGMover` in `flex_ddG`, the unbound state is evaluated **without unbound repacking or unbound minimization** by translating all `antigen_chains` (and attached antigen non-polymer blocks) rigidly by $+10{,}000\,\text{\AA}$ (exceeding all `tmol` pair cutoffs; equivalently verified against separate-chain `PoseStack` scoring in unit tests).

Because rigid-body unbinding causes all one-body and intra-partner score terms (`fa_dun_*`, `p_aa_pp`, `rama_prepro`, `omega`, `cart_bonded`/`gen_bonded`, `ref`, `hbond_sr_bb`, and intra-partner pairwise terms) to cancel identically to `0.0` in $\Delta G_{\text{bind}} = E_{\text{bound}} - E_{\text{unbound}}$, `boundry` separates every evaluation cleanly into **two physical decompositions at zero extra scoring cost** (since $E_{\text{bound}}$ and $E_{\text{unbound}}$ are both already computed):

1. **Interface Binding Deltas (`per_term_interface_deltas` — surviving non-zero inter-partner terms: `fa_atr`, `fa_rep`, `fa_sol`, `lk_ball`, `lk_ball_iso`, `lk_ball_bridge`, `lk_ball_bridge_uncpl`, `fa_elec`, `hbond_lr_bb`, `hbond_bb_sc`, `hbond_sc`):**
   $$\Delta G_{t,\text{state}}^{(k)} = E_{t,\text{bound,state}}^{(k)} - E_{t,\text{unbound,state}}^{(k)}, \qquad \Delta\Delta E_{t,\text{iface}}^{(k)} = \Delta G_{t,\text{mut}}^{(k)} - \Delta G_{t,\text{wt}}^{(k)}$$
   The raw interface $\Delta\Delta G$ (`ddg_raw`) is the ensemble mean over $k = 1 \dots N$ of $\sum_{t \in \mathcal{T}_{\text{iface}}} w_t^{\text{beta2016}} \Delta\Delta E_{t,\text{iface}}^{(k)}$.
2. **Monomer / Paratope Stability Deltas (`per_term_stability_deltas` & `ddg_stability_raw`):**
   $$\Delta E_{t,\text{unbound}}^{(k)} = E_{t,\text{unbound,mut}}^{(k)} - E_{t,\text{unbound,wt}}^{(k)}$$
   This retains `dunbrack_rot`, `cart_lengths`/`cart_angles`, `rama`, `ref`, and intra-CDR steric clashes (`fa_ljrep`) as explicit diagnostics for Mode 1 filtering, Mode 2 fold-stability guarding, and Mode 3 multi-task oracle labels.

### 5.6 Energy Units & Scale Convention (`beta2016` REU)
Empirical head-to-head benchmarking on AB-Bind/SKEMPI v2 showed that raw `tmol` `beta2016` REU sums match or outperform spline GAM reweighting on antibody–antigen ranking while eliminating overfitting and calibration-artifact maintenance. Accordingly, `boundry` operates strictly in raw `tmol` `beta2016` REU across every scoring, optimization, oracle, and benchmark workflow (with zero scalar rescaling in code). When comparing REU magnitudes qualitatively to experimental $\text{kcal/mol}$, an empirical rule of thumb on antibody–antigen interfaces is $\approx 0.43\text{ kcal/mol per REU}$.

---

## 6. Interaction Surface & Downstream Workflows

### 6.1 Agent-First `typer` CLI Design
`boundry` ships a clean, scheduler-agnostic 5-command `typer` CLI (`manual`, `doctor`, `score`, `optimize`, `benchmark`) designed equally for interactive researchers, batch pipelines, and autonomous coding/research agents:

- **`boundry manual [topic]`:** Emits version-matched, plain-text Markdown documentation directly to `stdout` (zero ANSI escape codes or box-drawing chrome) from packaged manual pages (`overview` default, `cli`, `protocols`, `workflows`, `benchmarks`, `schemas`). Any agent or human can discover exact flags, mutation syntax (`H:Y100AW`), output schemas, sharding idioms, and exit codes in one command without reading source files.
- **`boundry doctor [--device ...] [--json]`:** Instant environment & hardware check reporting Python/PyTorch/`tmol`/OpenMM availability, detected GPU model, CUDA `sm_arch`, VRAM bytes, and recommended `PoseStack` batch size.
- **Strict stdout/stderr separation & `--json` mode:** `stdout` carries only requested payloads (Markdown manual, `--json` records, or tables); all logs, warnings, and progress output write exclusively to `stderr` so piping `boundry score ... --json` never breaks parsers.
- **Fast CPU preflight (`--check`):** Validates structure or manifest files, runtime mode / OpenMM availability, partner chains, `HetatmPolicy`, chain breaks, WT amino-acid matches across all mutations, unique 8.0 Å shell count, and estimated `PoseStack` batch size in milliseconds on CPU before committing GPU time.
- **Actionable errors & stable exit codes:** Every domain exception (`WildTypeMismatchError`, `InterfaceHetatmError`, `InterfaceChainBreakError`, `ResidueNotFoundError`) includes a machine-readable `error_code` and a concrete remediation hint. Exit codes are deterministic: `0` success, `2` CLI usage error, `3` structure/mutation validation error, `4` runtime/device failure.
- **Stateless explicit paths & sharding:** All commands accept explicit `--output`, `--cache-dir`, and `--data-dir` paths (zero hidden `$HOME` requirements) and manifest/benchmark runners accept `--shard-index` / `--num-shards` with atomic per-complex writes for trivial external parallelization.

### 6.2 Unified Batch & Multi-Complex Scoring (`boundry score`)
- **Auto-detection (`detect_score_input_kind`):** Inspects `INPUT` by extension and file content (including extensionless files) to dispatch between:
  - **Single-structure mode (`boundry.score_mutations`):** Accepts a PDB/mmCIF complex with `--paratope`, `--antigen`, and either `--mutations` or `--scan paratope_saturation|interface_saturation`, writing `.json`, `.csv`, or canonical 16-column `.parquet` outputs.
  - **Multi-complex manifest mode (`boundry.run_oracle_shard`):** Accepts `.json`, `.jsonl`, `.ndjson`, `.csv`, `.tsv`, or `.parquet`/`.pq` manifests with stateless `--shard-index` / `--num-shards` sharding, footer-validated atomic per-complex resume into `--output <dir>`, or single-file `.parquet`/`.csv`/`.json` output when `--num-shards 1`.
- **Runtime modes:** Uses `--mode default` (`B-short(15) + C-pre(15)`, 30 frames) unless `--mode fast`, `--mode accurate` (two-stage top-25% funnel with `D-gbn2(15)`), or an expert `--protocol` override is given.

### 6.3 Mode 2: Iterative Beam-Search Affinity Optimizer (`boundry.optimize_interface` / `boundry optimize`)
- **Inputs:** `ComplexSpec`, target designable positions (explicit list or auto-selected paratope residues within e.g. 6.0 Å of antigen), `rounds`, `beam_width` ($B$), `mutations_per_round` ($m \ge 1$), `max_stability_ddg` (intra-paratope stability guardrail, default `+2.5` REU on `ddg_stability_raw` so beam search cannot trade antibody unfolding/internal CDR clashes for artificial inter-chain `fa_ljatr`), optional sequence liability filter (`exclude_unpaired_cys=True`, `exclude_n_glycan_motif=True`, `exclude_pro_in_helix=False`), runtime mode (`--mode fast|default|accurate`, default `default`) or `--protocol` override, and an optional `ProposalGenerator` protocol (`propose(lead: BeamLead, round_history: RoundHistory) -> list[MutationSet]`).
- **Round loop:**
  1. Generate/load WT ensemble(s) for each active beam lead (up to $B$ leads; Round 1 starts from input WT).
  2. **Proposal step:**
     - If a `ProposalGenerator` is supplied, invoke `propose(lead, round_history)` **once per active beam lead**, emitting incremental `MutationSet`s relative to that lead's current sequence.
     - Otherwise, when `mutations_per_round == 1`, run an exhaustive single-site saturation scan over all designable positions ($\approx 1{,}000$ mutations/lead, leveraging 19× WT shell amortization). When `mutations_per_round > 1`, run a two-stage round: (i) full single-site saturation scan $\rightarrow$ retain top-$K$ stabilizing single mutations ($K = 15$ default), then (ii) score combinatorial $2 \dots m$-tuples of those top-$K$ hits to capture epistasis directly.
  3. **Selection & cross-lead ranking:** Filter out liability violations and any variant exceeding `max_stability_ddg`. Rank candidates across all beam leads in raw REU by **cumulative $\Delta\Delta G$ relative to Round-0 WT** (`parent.cumulative_ddg + candidate.ddg_raw`) paired with a regression guard, Stage-2 tier priority under `--mode accurate` funneling (without shifting physical REU scores), and optional $\text{mean} + \lambda \cdot \text{SEM}$ upper-confidence-bound penalty against noisy outliers. (Optional `reanchor_every_n_rounds` scores cumulative `MutationSet`s directly against Round-0's cached WT ensemble(s) to check drift.)
  4. **Targeted lead materialization:** Scanning stores only scalar `DdGResult` metrics (never holding $1{,}140 \times 45$ full-atom structures in RAM). For only the top $B$ selected winners, materialize Round $r+1$'s canonical lead PDB by applying the winning mutation(s) onto the parent round's prepared reference backbone followed by a single 8.0 Å shell pack + restrained minimize (`lead_materialization="parent_backbone_relax"`, preventing multi-round cumulative coordinate drift; `"medoid_frame"` available as a configurable option). Log full lineage (`round_history.parquet`, `round_history.csv`, `summary.json`, and lead PDBs with preserved original antibody numbering).

### 6.4 Mode 3: High-Throughput Oracle Dataset Generation (`boundry.run_oracle_shard` / `boundry score <manifest>`)
- **Inputs:** Manifest (`.json`, `.jsonl`, `.csv`, `.tsv`, `.parquet`) of `(ComplexSpec, mutation_manifest_or_scan_policy)` across many PDB/SAbDab complexes, runtime mode (`--mode fast|default|accurate`) or `--protocol`, stateless shard flags (`--shard-index`, `--num-shards`), and explicit `--output` / `--cache-dir`.
- **Behavior:** Runs single-GPU per process with deterministic manifest sharding and atomic per-complex Parquet checkpointing (skipping completed shards on restart). Streams structured 16-column **Parquet/Arrow** shards (`ORACLE_SCHEMA_VERSION = "2.0"`) containing complex ID, canonical mutation list, `protocol_id`, per-row `num_frames`, `ddg_raw`, `ddg_stability_raw`, `ddg_std`, `ddg_sem`, `ddg_median`, `per_term_interface_deltas`, and `per_term_stability_deltas`—ready for supervised regression, preference/DPO ranking, or RL reward modeling.

---

## 7. Head-to-Head Benchmark Design

Benchmarking is a first-class subpackage (`boundry.benchmarks`), not ad-hoc scripts.

### Benchmark Datasets, Staging & Curation Rules
- **Explicit dataset staging:** `benchmarks/skempi.py` reads from an explicit `--data-dir` (or `BOUNDRY_BENCHMARK_DATA`) so batch compute jobs work cleanly with pre-staged directories or shared dataset mounts without relying on personal home directories; a separate `boundry benchmark fetch-data` helper downloads and normalizes archives into `--data-dir`.
- **Curation & deduplication rules (matching Barlow et al. 2018 & SKEMPI v2 best practices):**
  - Use the official **SKEMPI v2 curated PDB set** (exact match to SKEMPI chain IDs and residue numbering rather than raw RCSB PDBs).
  - Aggregate replicate $(PDB, \text{mutations})$ measurements by arithmetic mean of $\Delta\Delta G_{\text{exp}}$ (geometric mean of $K_d$). Exclude censored (`>`/`<`) affinity bounds from continuous $r$/MAE metrics (retain optionally for unambiguous binary classification).
  - Deduplicate AB-Bind overlap against SKEMPI v2 by `(pdb_id, canonical_mutations)` and report AB-Bind **crystal structures** on the primary leaderboard separately from AB-Bind **homology models**.
- **Splits:**
  1. **Antibody–Antigen Primary Split (SKEMPI v2 Antibody + AB-Bind Crystal):** Primary decision benchmark for antibody optimization.
  2. **ZEMu 1,240-Mutation Reference Split:** Exact mutation subset benchmarked in Barlow et al. (2018), enabling direct apples-to-apples comparison against published legacy Rosetta `flex_ddG` Pearson $r$ and MAE without running commercial Rosetta.
  3. **Full Curated SKEMPI v2 (~7,085 mutations):** Used in Tier 2 cross-interface validation.
  4. **Diagnostic Stratifications:** Single-point vs. multi-point epistatic mutations; small-to-large steric substitutions ($\Delta V_{\text{sidechain}} > 0$, e.g., Ala/Gly $\rightarrow$ Trp/Tyr/Phe/Arg); affinity-improving mutations ($\Delta\Delta G_{\text{exp}} \le -1.0\text{ kcal/mol}$).

### Tiered Evaluation Matrix (Compute-Bounded)
- **Tier 1 — Full 9-Variant Head-to-Head Sweep (Ab–Ag / AB-Bind Crystal + ZEMu 1,240):**
  - Protocols: `A-gbn2`, `A-tip3p`, `B-35k` (plus scaled-by-active-region & per-site parity check), `B-short` (5k–10k), `B-mala`, `C-pre`, `C-post`, `D-gbn2`, `D-tip3p`.
  - Ensemble-size ablation: $N \in \{1, 5, 15, 35, 50\}$ (directly quantifies the speed–accuracy curve for Mode 3 fast-oracle presets).
  - Scoring head: Raw `tmol` `beta2016` REU (`ddg_raw`).
- **Tier 2 — Multi-Protocol Ensemble & Funnel Validation:** Validate the top Pareto winners and multi-physics combinations (`B-short + C-pre` and two-stage `B-short + C-pre + D-gbn2` funnel) to lock in shipped `fast`, `default`, and `accurate` runtime modes.

### Leaderboard Metrics
- **Per-complex mean Pearson $r$ & Spearman $\rho$** (primary ranking metric so large single-complex mutational scans do not dominate global statistics).
- **Global Pearson $r$, Spearman $\rho$, MAE, and RMSE** (kcal/mol).
- **Stabilizing-mutation enrichment:** AUROC and Precision@Top-10% for identifying $\Delta\Delta G_{\text{exp}} \le -1.0\text{ kcal/mol}$ mutations.
- **Throughput:** GPU wall-clock seconds per mutation per reference GPU tier (24 / 48 / 80 / 192 GB), reported both **cold** (including Phase 1) and **warm** (amortized over a 100- and 1,000-mutation scan).

---

## 8. Proposed Package Layout

```text
src/boundry/
├── __init__.py              # Public high-level API (score_mutations, check_mutations, optimize_interface, ...)
├── cli.py                   # Agent-first typer CLI (manual, doctor, score, optimize, benchmark)
├── manual.py                # Packaged Markdown manual loader for `boundry manual [topic]`
├── core/
│   ├── errors.py            # Actionable domain exceptions (error_code, hint, exit_code)
│   ├── runtime.py           # Device detection (CPU / CUDA SM arch / VRAM) & adaptive batch sizer
│   ├── types.py             # ComplexSpec, ResidueId, CovalentLink, HetatmPolicy, Mutation, MutationSet, DdGResult
│   ├── numbering.py         # Lossless PDB/mmCIF <-> canonical block index & insertion-code map
│   ├── prep.py              # Structure cleanup, H/disulfide/His normalization, HetatmPolicy, domain crop
│   └── cache.py             # Content-addressed EnsembleCache (atomic temp-file writes)
├── ensembles/
│   ├── base.py              # EnsembleGenerator protocol, RuntimeMode & EnsembleConfig dataclasses
│   ├── openmm_md.py         # Protocols A & D Phase 1 (GBn2 & TIP3P-FB restrained MD)
│   ├── tmol_backrub.py      # Protocol B Phase 1 (batched PyTorch Backrub MC + MALA)
│   └── tmol_fastrelax.py    # Protocol C (perturbed FastRelax, C-pre & C-post)
├── scoring/
│   ├── shell.py             # Block-agnostic 8.0 Å heavy-atom shell resolver & identical-shell grouper
│   ├── restraints.py        # Pairwise CA-CA PyTorch autograd restraints (<= 9.0 Å)
│   └── phase2.py            # Batched tmol PoseStack packer, shell-masked L-BFGS / FastRelax, unbound dG
├── data/
│   └── manual/              # Plain-Markdown manual pages (overview, cli, protocols, workflows, benchmarks, schemas)
├── workflows/
│   ├── design.py            # Designable position selection, liability filtering, lead materialization
│   ├── score.py             # Runtime modes, two-stage funnel, and single-structure scoring
│   ├── optimize.py          # Mode 2: multi-round beam search, ProposalGenerator hook, liability & stability guards
│   └── oracle.py            # Multi-complex manifest auto-detection & streaming Parquet/Arrow scoring
└── benchmarks/
    ├── skempi.py            # SKEMPI v2 / AB-Bind / ZEMu dataset loader & cluster splitter
    ├── metrics.py           # Per-complex r/rho, MAE/RMSE, enrichment@K, timing summaries
    └── runner.py            # Head-to-head matrix runner & Markdown/CSV leaderboard generator
```

---

## 9. Architectural Calls vs. Builder Discretion

### Approved Architectural Calls
1. **No bundled neural sequence generators:** External mutation generators integrate cleanly via `score_mutations` or Mode 2's `ProposalGenerator` hook.
2. **Glycan & HETATM interface scoring (`HetatmPolicy.PRESERVE`):** Chemical-block string names, explicit `CovalentLink` records (disulfides + aldose/ketose glycosidic links), transitive glycosidic partner assignment, atomic 8.0 Å glycan shells, non-bonded `tmol` structural metals, and native OpenMM `GLYCAM_06j-1` + `amber14/tip3pfb.xml` ion support (`STRICT` stays default; Issue `#12` tracks OpenMM GAFF2/OpenFF small-molecule support).
3. **Shell-masked Cartesian Phase-2 minimization (`cart_bonded`/`gen_bonded`) + pairwise $C_\alpha$–$C_\alpha$ restraints ($\le 9.0\,\text{\AA}$, $\sigma = 0.5\,\text{\AA}$, $w_{\text{cst}}=1.0$, excluded from final $\Delta\Delta G$):** Guarantees strictly zero distant-atom drift and avoids torsion lever-arm propagation across Ig domains while restraining both intra-partner and cross-interface shell geometry.
4. **Rigid-body unbound separation + dual interface/stability energy decomposition:** Preserves Barlow et al.'s rigid-unbound `InterfaceDdGMover` cycle while also exposing unbound monomer stability deltas (`ddg_stability_raw`, `dunbrack_rot`, `cart_lengths`, intra-CDR `fa_ljrep`) at zero extra compute cost—powering Mode 2's fold-stability guardrail and Mode 3 multi-task labels.
5. **Complex-level 12.0 Å Phase-1 active regions across A, B, `C-pre`, and D (with scaled Backrub trials + benchmark per-site parity check):** Keeps `EnsembleCache` keys invariant across incremental mutation queries.
6. **Mode 2 cumulative-WT ranking & targeted parent-backbone lead materialization:** Avoids RAM explosion during saturation scans, prevents multi-round structural drift, and ranks beam leads consistently against Round-0 WT.
7. **Strict PDB prep defaults (no synthetic loop building; fail/flag interface chain breaks & interface HETATMs/glycans/metals by default):** Prevents silent biophysical artifacts on real SAbDab/SKEMPI PDBs.
8. **Raw `beta2016` REU scoring + empirically validated runtime modes (`fast`, `default`, `accurate`):** Keeps all scoring scale-consistent in raw REU without GAM overfitting or calibration artifact drift, while offering a two-stage top-25% multi-physics funnel for `--mode accurate`.
9. **Agent-first `typer` CLI & scheduler-agnostic execution:** `boundry` ships five `typer` commands (`manual`, `doctor`, `score`, `optimize`, `benchmark`) with ANSI-free packaged Markdown manuals, auto-detected single-structure vs. multi-complex manifest scoring, `--check` CPU preflight, strict stdout/stderr separation, semantic exit codes (`0`/`2`/`3`/`4`), and stateless `--shard-index`/`--num-shards` scaling—remaining amenable to any scheduler or agent orchestrator without baking scheduler-specific dependencies into `boundry`.
10. **Tiered M3 benchmark sweep:** Runs the full 9-variant sweep on Ab–Ag + ZEMu first, then scales the top 2 winners to full SKEMPI v2.

### Left to the Builder
- Exact on-disk tensor format inside `EnsembleCache` (`safetensors` vs. `HDF5` vs. `.pt`).
- Exact VRAM-to-`max_poses_per_batch` heuristic constants and PyTorch CUDA memory cleanup cadence between chunks.
- Exact `biotite` vs. `pdbfixer` split for non-MD structure preparation in pure-`tmol` runs (Protocols B & C should not require an OpenMM runtime if the user only installs core `tmol`).
