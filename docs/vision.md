# Boundry — Vision

## 1. Mission

**`boundry`** is a GPU-accelerated, permissively licensed conformational-ensemble $\Delta\Delta G$ engine and iterative affinity-maturation framework designed primarily for **antibody–antigen interfaces** (and general protein–protein interfaces).

It recreates and generalizes the Kortemme Lab's [`flex_ddG`](https://pubmed.ncbi.nlm.nih.gov/29401388/) protocol (Barlow et al., *J. Phys. Chem. B* 2018) on top of [`tmol`](https://github.com/RosettaCommons/tmol) (BSD-3-Clause) and [OpenMM](https://openmm.org/) (MIT/LGPL), replacing legacy single-threaded Rosetta CPU pipelines with a batched PyTorch/CUDA stack free of commercial Rosetta licensing constraints.

---

## 2. Why `tmol` + Conformational Ensembles for Antibody $\Delta\Delta G$?

Accurate, high-throughput mutational $\Delta\Delta G$ estimation at antibody–antigen interfaces rests on four biophysical and engineering principles:

- **One unified hybrid physical + statistical GPU energy function:** Fast endpoint mutational $\Delta\Delta G$ estimation depends on terms beyond standard fixed-sequence molecular mechanics—specifically Dunbrack rotamer statistical potentials (`fa_dun`), orientation-dependent hydrogen bonding (`hbond_sc`, `hbond_bb_sc`, `hbond_lr_bb`), anisotropic polar solvation (`lk_ball`), softened steric repulsion, and per-residue reference baselines (`ref`). `tmol` implements Rosetta's `beta2016` (`RosettaGenFF`) natively in PyTorch/CUDA so side-chain packing, local relaxation, and interface scoring all optimize the exact same all-atom energy function.
- **Strict 8.0 Å neighborhood isolation:** Packing and Cartesian-masked relaxation are confined strictly to the 8.0 Å heavy-atom shell around mutated residue(s). Distant atoms remain frozen so non-local energies cancel identically between mutant and wild-type branches, preventing distant rotamer noise from swamping 0.5–2.0 kcal/mol interface signals.
- **Explicit near-native conformational ensembles:** Antibody complementarity-determining region (CDR) loops undergo induced fit and local breathing. Averaging over $N = 35\text{–}50$ near-native conformations reduces starting-structure sensitivity and accommodates steric small-to-large substitutions.
- **Clean decoupling between scoring and sequence proposal:** `boundry` bundles no neural sequence generators and couples to no specific cluster scheduler. It exposes a clean Python API and an agent-friendly `typer` CLI (`boundry manual`, `--json`, `--check`, stateless path/sharding flags) so humans, Slurm/container workflows, and autonomous agents can all drive it cleanly as a filter, standalone optimizer, or training oracle.

---

## 3. The Four-Way Head-to-Head Thesis

`tmol` natively covers ~95% of `flex_ddG`'s per-mutation inner loop (Phase 2: repacking, restrained minimization, and batched scoring), but it does **not** ship Rosetta's `BackrubProtocol` for Phase 1 conformational ensemble generation.

Rather than guessing which GPU-friendly ensemble strategy best predicts antibody affinity changes, `boundry` implements **four protocols behind one unified interface** and pits them head-to-head on experimental benchmarks (accuracy vs. GPU wall-clock time):

| Protocol | Phase 1 (Ensemble Generation) | Phase 2 (Per-Variant Refinement & Scoring) | Core Hypothesis |
| :--- | :--- | :--- | :--- |
| **A (`openmm_md`)** | Short restrained OpenMM MD on WT complex (framework tethered, CDRs/interface free) $\rightarrow$ `tmol` `beta2016` frame settle | Standard `flex_ddG` Phase 2 in `tmol`: single full-weight 8.0 Å repack + shell-masked Cartesian L-BFGS under $C_\alpha$–$C_\alpha$ restraints | Physical MD samples concerted CDR loop motions (especially CDR-H3) better than rigid Backrub pivots, amortized once per round. |
| **B (`tmol_backrub`)** | Native PyTorch/`tmol` lockstep batched GPU Backrub MC ($C_\alpha$–$C_\alpha$ Rodrigues rotations + Dunbrack $\chi$ moves, $k_B T = 1.2$) | Standard `flex_ddG` Phase 2 in `tmol` | Faithful pure-`tmol` single-force-field port of Barlow et al. (2018) with zero MD topology setup or force-field handoff. |
| **C (`tmol_fastrelax`)** | Pure-`tmol` perturbed `FastRelax` / thermal torsion-coordinate kicks + repulsive-ramped minimization (`C-pre` WT ensemble & `C-post` per-variant ensemble) | Standard Phase 2 (`C-pre`) or direct post-mutation relaxed ensemble (`C-post`) | Fastest pure-`tmol` approach; `C-post` uniquely allows multi-site mutations to reshape the loop backbone after mutagenesis. |
| **D (`openmm_md_fastrelax`, A+C Hybrid)** | Protocol A's restrained OpenMM MD WT ensemble | Repulsive-ramped 8.0 Å local `FastRelax` in `tmol` (2–4 cycles of ramped `fa_rep` packing + local shell-masked Cartesian L-BFGS) | Combines physical equilibrium CDR loop sampling (OpenMM) with soft-core local backbone accommodation for bulky small-to-large substitutions (e.g., Ala$\rightarrow$Trp). |

All four protocols share the exact same structure-prep layer, 8.0 Å shell masking, batched `tmol` `PoseStack` scoring, rigid-body unbound separation, and raw `tmol` `beta2016` REU energy reporting—ensuring a fair, apples-to-apples comparison. Based on head-to-head SKEMPI v2 / AB-Bind / ZEMu benchmarking, `boundry` ships three empirically calibrated runtime modes (`--mode fast`, `--mode default`, and `--mode accurate`) directly on top of these building blocks.

---

## 4. Three Deployment Modes & Throughput Economics

Legacy Rosetta `flex_ddG` re-ran 35,000 WT Backrub Monte Carlo steps serially on CPU for every `.resfile`. In `boundry`, two architectural amortizations unlock orders-of-magnitude higher throughput:

1. **Once-per-round WT ensemble amortization:** Because `flex_ddG`'s conformational sampling runs on the wild-type complex *before* mutation, one cached $N = 35\text{–}50$ WT paratope/epitope ensemble serves hundreds or thousands of candidate mutations in a round.
2. **19× per-position WT Phase-2 shell sharing:** All 19 single-point substitutions at a given residue $p$ share the exact same 8.0 Å neighborhood shell. The WT Phase-2 branch (repack + minimize + unbound score) runs **once per position** instead of once per mutant, while all $19 \times N$ mutant conformations evaluate simultaneously in batched GPU `PoseStack`s.

This unlocks a three-tier progression for iterative antibody engineering:

### Mode 1 — Downstream Biophysical Scorer & Re-Ranker ($10^1\text{–}10^2$ candidates/round)
- Screens variants proposed by an external upstream mutation generator (e.g., inverse-folding models, PLM-guided or active-learning proposers).
- Returns interface $\Delta\Delta G$ (`ddg_raw`, in raw `tmol` `beta2016` REU), per-term inter-partner physical energy deltas (sterics, electrostatics, H-bonds, desolvation), **monomer/paratope stability deltas** (capturing rotamer strain `dunbrack_rot`, bonded distortion, and intra-CDR clashes that otherwise cancel in rigid-body unbinding), and cross-ensemble standard deviation as an explicit uncertainty signal.

### Mode 2 — Standalone Saturation Scanner & Multi-Round Beam-Search Optimizer ($10^3\text{–}10^4$ evaluations/campaign)
- If GPU throughput and accuracy meet targets, eliminates the need for an upstream generator altogether.
- Evaluates full paratope/CDR saturation scans (~40–60 positions $\times$ 19 AAs $\approx$ 760–1,140 single mutants) in minutes on a single NVIDIA GPU, then iterates across rounds via beam search—combining top stabilizing hits to capture epistasis while enforcing intra-paratope fold-stability guards and antibody developability filters (no unpaired Cys, no `N-X-S/T` glycosylation motifs, optional Pro/Gly guardrails).

### Mode 3 — High-Throughput Training & Alignment Oracle ($10^5\text{–}10^6+$ evaluations)
- Uses the amortized engine (for example `--mode fast` or `--mode default` via unified `boundry score <manifest>`) to generate dense, physics-grounded $\Delta\Delta G$ landscapes in REU across hundreds of SAbDab antibody–antigen complexes.
- Exports Parquet/Arrow datasets (including decomposed per-term energy vectors) to train, fine-tune, or RL/DPO-align an upstream mutation generator—whose inference-time proposals are then re-verified with the full-ensemble Mode 1 scorer.

---

## 5. Phased Roadmap & Success Criteria

| Milestone | Scope | Exit Criteria |
| :--- | :--- | :--- |
| **M1: Shared `tmol` Core & Agent-First CLI** | Environment validation (`tmol[cu12]` + `openmm`), glycan-extensible structure/numbering layer, 8.0 Å shell resolver with WT amortization, `tmol` Phase-2 `PoseStack` scorer + pairwise $C_\alpha$–$C_\alpha$ restraints, and core `typer` CLI (`manual`, `doctor`, `score` with `--check` & `--json`). | Deterministic $\Delta\Delta G$ agreement on unit/null-mutation checks; zero distant-atom drift; exact insertion-code round-trip on Chothia/Kabat antibodies; clean CLI verification across CPU and NVIDIA GPU tiers. |
| **M2: Four Protocols Behind One API** | Implement Protocols A (`openmm_md`), B (`tmol_backrub`), C (`tmol_fastrelax` pre/post), and D (`openmm_md_fastrelax`) with on-disk `EnsembleCache`. | All four protocols pass CPU smoke tests and NVIDIA GPU batch integration tests on an antibody–antigen complex. |
| **M3: Head-to-Head Benchmark & Runtime Modes** | Run all protocols across SKEMPI v2 (AB-Bind/Antibody split, ZEMu 1,240-mutation split, multi-mutation & small-to-large steric splits) and select empirically optimal runtime modes (`fast`, `default`, `accurate` two-stage funnel). | Match or exceed published Rosetta `flex_ddG` correlation (Barlow et al., 2018) on ZEMu and antibody–antigen splits at **$\ge 50\text{–}200\times$ higher throughput** per GPU; publish Pareto curve (accuracy vs. GPU-s/mutant) and bake in `fast`, `default`, and `accurate` modes. |
| **M4: Iterative Workflows (Modes 1–3)** | Productionize multi-round `optimize_interface` (beam search + `ProposalGenerator` hook + liability & stability guards), unified single-structure & multi-complex manifest scoring (`boundry score`), and full CLI subcommands + manual pages. | End-to-end multi-round antibody affinity maturation demo and multi-complex Parquet oracle generation verified on NVIDIA GPU hardware. |
