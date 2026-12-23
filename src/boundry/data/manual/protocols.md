# Boundry Runtime Modes, Phase-1 Protocols & Caching

Boundry exposes three empirically calibrated runtime modes (`--mode fast | default | accurate`) built on top of four modular Phase-1 conformational ensemble protocols (A, B, C, and D) plus a `single_frame` baseline. All protocols feed the same batched Phase-2 `tmol` `beta2016` packing, restrained Cartesian L-BFGS minimization, and REU ddG scoring engine.

## Runtime Modes (`--mode`)

| Mode | Composition | Frames per Variant | Backend | Intended Use |
| --- | --- | --- | --- | --- |
| `fast` | `B-short(5) + C-pre(5)` | `10` | Pure `tmol` | High-throughput screening, large saturation scans, and fast oracle dataset labeling. |
| `default` | `B-short(15) + C-pre(15)` | `30` | Pure `tmol` | Balanced everyday scoring and iterative affinity maturation (used when neither `--mode` nor `--protocol` is passed). |
| `accurate` | Stage 1: `B-short(5) + C-pre(5)` (subsampled from 15-frame ensembles) -> Stage 2 top 25%: `B-short(15) + C-pre(15) + D-gbn2(15)` | `10` (Stage 1) / `45` (promoted Stage 2; `45` for all under `--no-funnel`) | `tmol` + OpenMM (`boundry[md]`) | Highest-accuracy antibody-antigen ranking via two-stage multi-physics funneling. |

### Two-Stage Funnel Details (`--mode accurate`)

- When `M > 16` and `funnel_fraction < 1.0` (default `0.25`):
  1. Boundry generates (or loads from `--cache-dir`) `B-short(15)` and `C-pre(15)` once, then deterministically subsamples 5 equispaced frames (`0, 3, 7, 10, 14`) from each for Stage 1 (`10` frames total).
  2. Stage 1 ranks all `M` candidates and promotes the top `max(16, ceil(funnel_fraction * M))` candidates to Stage 2.
  3. Stage 2 reuses the already-generated 15-frame `B-short(15)` and `C-pre(15)` ensembles, generates (or loads from `--cache-dir`) the 15-frame `D-gbn2(15)` OpenMM MD ensemble, and averages all `45` per-frame interface/stability deltas (`combine_protocol_ddg_results`).
- Small targeted panels (`M <= 16`) automatically bypass Stage 1 and evaluate every candidate on all `45` frames so small mutational panels and homology models do not lose Stage-2 MD rescue to premature Stage-1 filtering.
- Unpromoted Stage-1 candidates keep their physical 10-frame REU scores (`len(per_frame_ddg) == 10`); promoted Stage-2 candidates report their physical 45-frame REU scores (`len(per_frame_ddg) == 45`). Pass `--no-funnel` (or `--funnel-fraction 1.0`) to skip Stage 1 and evaluate all candidates on all `45` frames.
- **Glycan-shell clash relief (`(0.25, 1.0)` `fa_ljrep` ramp)**: Under `--mode accurate`, the pure-`tmol` legs (`B-short` and `C-pre` across Stage 1 and Stage 2, plus lead materialization) apply a two-stage `(0.25, 1.0)` `fa_ljrep` ramp on `8.0 A` shells containing preserved `GLYCAM_06j-1` glycans, with zero overhead on non-glycan shells (which stay at `(1.0,)`), while `D-gbn2` retains its full `(0.02, 0.25, 0.55, 1.0)` ramp.
- If `openmm` or `pdbfixer` is not installed, `--mode accurate` fails fast with `RUNTIME_ENVIRONMENT_ERROR` (exit `4`) and recommends `pip install 'boundry[md]'` or `--mode default`.

## Predicted & Homology Structure Gating

Empirical stress-testing across co-folded complexes (`OpenDDE v2`, `ESMFold2`, `AlphaFold3`) and AB-Bind homology models establishes three confidence tiers for predicted inputs (evaluated from co-folding `ipTM` and 5-sample interface self-consistency `ssRMSD`):

- **Green light (`ipTM >= 0.80` and `ssRMSD < 1.5 A`)**: Crystal-parity mutational ranking (`r_cx ~ 0.47`). Both `--mode default` and `--mode accurate` perform strongly (`--mode accurate` recommended for highest ranking accuracy).
- **Caution zone (`0.60 <= ipTM < 0.80`, `1.5 A <= ssRMSD < 3.0 A`, or comparative homology models)**: Always use `--mode accurate` (or `--mode accurate --no-funnel`). OpenMM `D-gbn2` MD + repulsive-ramped `FastRelax` rescues distorted interface backbones substantially over pure-`tmol` modes (`+0.12` to `+0.27` per-complex Pearson r gain). Pass `--allow-interface-breaks` only if minor predicted C-N bond stretches (`> 1.8 A`) occur near a target mutation.
- **Hard reject (`ipTM < 0.60` or `ssRMSD >= 3.0 A`)**: Co-folding failed to resolve the binding mode (`r_cx ~ 0`). Do not run mutational ddG scoring without experimental structure determination or docking restraints.

## Expert Single-Protocol Overrides (`--protocol`)

Pass `--protocol <name>` (mutually exclusive with `--mode`, optionally paired with `--num-frames N`) to run a single Phase-1 protocol directly:

| Preset / Name | Config Class | Backend | Summary |
| --- | --- | --- | --- |
| `single_frame` | `SingleFrameConfig` | `tmol` | Single C-alpha-restrained `beta2016` settle (`num_frames=1`, `settle_max_iter=200`). |
| `openmm_md`, `A-gbn2` | `OpenMMMdConfig` | OpenMM + `tmol` | Restrained implicit-solvent (`gbn2`, `2.0 fs` timestep, `0.4 ns` equilibration + `2.0 ns` production = `200,000` / `1,000,000` steps) MD + `tmol` settle (`num_frames=35`). |
| `A-tip3p` | `OpenMMMdConfig` | OpenMM + `tmol` | Restrained explicit-solvent (`tip3pfb`, `0.15 M` salt, `4.0 fs` HMR timestep, `0.4 ns` equilibration + `2.0 ns` production = `100,000` / `500,000` steps, minimum-image re-imaging) MD + `tmol` settle (`num_frames=35`). |
| `tmol_backrub` | `TmolBackrubConfig` | `tmol` | Batched Backrub MC + side-chain chi sampling (`steps_per_active_residue=1500`, `num_frames=35`). |
| `B-35k` | `TmolBackrubConfig` | `tmol` | Batched Backrub MC fixed at `35000` steps (`num_frames=35`). |
| `B-short` | `TmolBackrubConfig` | `tmol` | Short batched Backrub MC (`10000` steps, `num_frames=35`). |
| `B-mala` | `TmolBackrubConfig` | `tmol` | Cartesian MALA ablation (`1000` gradient-informed Langevin steps with C-alpha pair restraints). |
| `tmol_fastrelax`, `C-pre` | `TmolFastRelaxConfig` | `tmol` | Perturbed (`0.25 A`), `fa_ljrep`-ramped `(0.02, 0.25, 0.55, 1.0)` `tmol` FastRelax on WT in Phase 1 (`mode="pre"`). |
| `C-post` | `TmolFastRelaxConfig` | `tmol` | Replicates settled WT in Phase 1 and applies `fa_ljrep`-ramped perturbed FastRelax independently to WT and mutant branches per shell in Phase 2 (`mode="post"`). |
| `openmm_md_fastrelax`, `D-gbn2` | `OpenMMMdFastRelaxConfig` | OpenMM + `tmol` | Hybrid A+C (`gbn2`, `0.4 ns` eq + `2.0 ns` prod): reuses Protocol A MD ensemble (and cache) with Phase-2 `fa_ljrep` ramping `(0.02, 0.25, 0.55, 1.0)`. |
| `D-tip3p` | `OpenMMMdFastRelaxConfig` | OpenMM + `tmol` | Hybrid A+C (`tip3pfb`, `0.4 ns` eq + `2.0 ns` prod): reuses Protocol A explicit-solvent MD ensemble (and cache) with Phase-2 `fa_ljrep` ramping. |

## Active Region, Restraints & Glycan/HETATM Handling

- **Interface active region (`12.0 A`) & atomic glycan expansion**: Heavy atoms across `--paratope` and `--antigen` within `12.0 A` define the flexible Phase-1 active region (or pass explicit `ResidueId` targets via `generate_ensemble(..., active_residues=...)`). Whenever any block of a covalent `glycosidic` tree lies within the `12.0 A` active region or an `8.0 A` Phase-2 mutation shell, the entire `glycosidic` connected component (host `ASN`/`SER`/`THR` + all attached sugar blocks) is included atomically so host sidechains and branched glycans relax together with `0.0 A` exterior drift.
- **Protocols A & D (OpenMM `GLYCAM_06j-1` + structural ions)**: Both `gbn2` (`amber14-all.xml`, `amber14/GLYCAM_06j-1.xml`, `amber14/tip3pfb.xml`, `implicit/gbn2.xml`) and `tip3pfb` (`amber14-all.xml`, `amber14/GLYCAM_06j-1.xml`, `amber14/tip3pfb.xml`) natively parameterize branched `N`-/`O`-glycans (`NLN`/`OLS`/`OLT` + terminal variants), free reducing `GLYCAM_06j-1` oligosaccharides (via ephemeral `ROH` split/merge), and the 17 end-to-end supported Amber monatomic structural metal/halide ions (`CA`, `CD`, `CO`, `CU`, `FE`, `FE2`, `HG`, `K`, `MG`, `MN`, `NA`, `NI`, `ZN`, `CL`, `BR`, `F`, `IOD`). Active-region polymer residues and covalently anchored active-region glycans stay unrestrained during MD; exterior polymer backbone heavy atoms (`N`, `CA`, `C`, `O`), exterior glycan pyranose/sialic rings, active-region non-covalent free reducing sugars, and all monatomic structural ions use flat-bottom harmonic restraints (`k = 5.0 kcal/mol/A^2`, `r0 = 0.5 A`); the `<= 3` residues flanking internal chain breaks and artificial domain-crop cuts (`--crop-mode domains --crop-radius 25.0`, which atomically rescues touched covalent glycan trees, stitches `<= 2`-residue gaps, and avoids 1-residue fragments) use tight harmonic restraints (`k = 10.0 kcal/mol/A^2`).
- **Protocols B & C-pre**: Exterior residues outside the active region remain strictly frozen (`0.0 A` drift). In Protocol B (`tmol_backrub`), Backrub pivot segments whose interior includes a covalently glycosylated host residue rigidly co-rotate the entire attached glycan tree with the host so glycosidic bonds never shear.
- **Preserved HETATM capability tiers (`--hetatm-policy preserve_glycans | preserve`)**:
  - *Glycan-only mode (`--hetatm-policy preserve_glycans`)*: Retains intact covalently linked `N`-/`O`-glycans and free reducing `GLYCAM_06j-1` oligosaccharides across all modes (`fast`, `default`, `accurate`), while stripping crystallization buffers, non-glycan ligands/cofactors, bare metal salts, and severed or incomplete glycan stubs with warnings.
  - *All modes & protocols under `--hetatm-policy preserve` (including `--mode accurate` and `A`/`D` OpenMM MD)*: Covalently linked `N`-/`O`-glycans, free reducing `GLYCAM_06j-1` sugars, and monatomic structural metal/halide ions.
  - *Pure-`tmol` modes & protocols under `--hetatm-policy preserve` (`--mode fast`, `--mode default`, `B`, `C`, `single_frame`)*: Arbitrary non-GLYCAM organic small-molecule ligands and cofactors as well, parameterized once per complex via a cached deterministic `tmol` `PoseBuildContext(prepare_ligands=True, ligand_seed=0)`. Unmatched non-GLYCAM organic small molecules fail fast in `<1 ms` during OpenMM preflight with a hint to use `--mode default`/`fast` or `--hetatm-policy preserve_glycans`/`warn_and_strip` (OpenMM organic small-molecule force fields are tracked in Issue `#12`).
  - *Non-bonded structural metals in `tmol`*: All `tmol` `PoseStack` builds use `find_additional_metal_coordination=False` so structural metals keep `tmol` metal block types and full `beta2016` non-bonded scoring (`fa_ljatr`, `fa_ljrep`, `fa_lk`, `fa_elec`) without creating cross-interface coordination bonds that would break `+10,000 A` rigid-body unbinding or lock metal-adjacent polymer residues out of `PackerPalette`. Preflight and scoring emit a warning whenever a target mutation lies within `<= 2.6 A` of a preserved transition-metal ion (`ZN`, `CD`, `CU`, `NI`, `CO`, `FE`, `FE2`, `HG`, `MN`).
- **Phase-2 `beta2016` score terms**: Interface and stability decompositions use exact `tmol` `beta2016` term names (`fa_ljatr`, `fa_ljrep`, `fa_lk`, `fa_elec`, `lk_ball`, `hbond`, `dunbrack_rot`, `cart_lengths`, etc.). During FastRelax ramping, `tmol.ScoreType.fa_ljrep` is scaled across the ramp stages and restored cleanly.

## On-Disk `EnsembleCache` (`--cache-dir`)

- Pass `--cache-dir <dir>` on the CLI (or `cache_dir=<dir>` to `score_mutations` / `generate_ensemble`) to enable content-addressed atomic disk caching (`<sha256>.tensors.npz` and `<sha256>.meta.json`).
- Cache keys hash the prepared structure (coordinates, residue IDs, block types, atom names, covalent links, partner blocks, chain breaks), protocol `cache_config_dict()`, and active region indices.
- **Tautomer safety**: Cached `PoseStack` serialization records per-frame active `PackedBlockTypes` names so frames with mixed `HIS` / `HIS_D` / `HIS_POS` protonation states round-trip without schema mismatch.
- **Shared A/D cache and mode reuse**: `OpenMMMdFastRelaxConfig.cache_config_dict()` delegates to `OpenMMMdConfig.cache_config_dict()`, so `D-gbn2` reuses `A-gbn2` trajectories automatically. Similarly, running `--mode accurate` after `--mode default` with the same `--cache-dir` hits both `B-short(15)` and `C-pre(15)` cache entries and only runs `D-gbn2(15)`.

## CLI & Python Examples

```bash
# Score with the default pure-tmol mode and persist WT ensembles in ./cache
boundry score complex.pdb --paratope H,L --antigen A --mutations H:Y100AW \
  --mode default --cache-dir ./cache --seed 0 --json

# Upgrade to --mode accurate (reuses cached B-short(15) + C-pre(15), adds D-gbn2(15))
boundry score complex.pdb --paratope H,L --antigen A --mutations mutations.txt \
  --mode accurate --cache-dir ./cache --seed 0 --json

# Expert single-protocol override
boundry score complex.pdb --paratope H,L --antigen A --mutations H:Y100AF \
  --protocol C-pre --num-frames 10 --cache-dir ./cache --json
```

```python
import boundry

ens = boundry.generate_ensemble(spec, protocol="B-short", cache_dir="./cache", device="cpu")
results = boundry.score_mutations(spec, ["H:A3W"], mode="default", cache_dir="./cache", device="cpu")
```
