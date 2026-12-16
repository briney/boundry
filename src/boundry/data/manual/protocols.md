# Boundry Phase-1 Ensemble Protocols & Caching

Boundry supports a baseline single-frame mode and four conformational-ensemble Phase-1 protocols (A, B, C, and D) that generate wild-type `PoseStack` ensembles before batched Phase-2 `tmol` `beta2016` packing, restrained L-BFGS minimization, and ddG scoring.

## Protocol Presets (`--protocol`)

| Preset / Name | Config Class | Backend | Summary |
| --- | --- | --- | --- |
| `single_frame` | `SingleFrameConfig` | `tmol` | Single C-alpha-restrained `beta2016` settle (`num_frames=1`, `settle_max_iter=200`). |
| `openmm_md`, `A-gbn2` | `OpenMMMdConfig` | OpenMM + `tmol` | Restrained implicit-solvent (`gbn2`, `2.0 fs` timestep) MD + `tmol` settle (`num_frames=35`). |
| `A-tip3p` | `OpenMMMdConfig` | OpenMM + `tmol` | Restrained explicit-solvent (`tip3pfb`, `0.15 M` salt, `4.0 fs` HMR timestep, minimum-image re-imaging) MD + `tmol` settle (`num_frames=35`). |
| `tmol_backrub` | `TmolBackrubConfig` | `tmol` | Batched Backrub MC + side-chain chi sampling (`steps_per_active_residue=1500`, `num_frames=35`). |
| `B-35k` | `TmolBackrubConfig` | `tmol` | Batched Backrub MC fixed at `35000` steps (`num_frames=35`). |
| `B-short` | `TmolBackrubConfig` | `tmol` | Short batched Backrub MC (`10000` steps, `num_frames=35`). |
| `B-mala` | `TmolBackrubConfig` | `tmol` | Cartesian MALA ablation (`1000` gradient-informed Langevin steps with C-alpha pair restraints). |
| `tmol_fastrelax`, `C-pre` | `TmolFastRelaxConfig` | `tmol` | Perturbed (`0.25 A`), `fa_ljrep`-ramped `(0.02, 0.25, 0.55, 1.0)` `tmol` FastRelax on WT in Phase 1 (`mode="pre"`). |
| `C-post` | `TmolFastRelaxConfig` | `tmol` | Replicates settled WT in Phase 1 and applies `fa_ljrep`-ramped perturbed FastRelax independently to WT and mutant branches per shell in Phase 2 (`mode="post"`). |
| `openmm_md_fastrelax`, `D-gbn2` | `OpenMMMdFastRelaxConfig` | OpenMM + `tmol` | Hybrid A+C (`gbn2`): reuses Protocol A MD ensemble (and cache) with Phase-2 `fa_ljrep` ramping `(0.02, 0.25, 0.55, 1.0)`. |
| `D-tip3p` | `OpenMMMdFastRelaxConfig` | OpenMM + `tmol` | Hybrid A+C (`tip3pfb`): reuses Protocol A explicit-solvent MD ensemble (and cache) with Phase-2 `fa_ljrep` ramping. |

## Active Region & Restraints

- **Interface active region (`12.0 A`)**: Heavy atoms across `--paratope` and `--antigen` within `12.0 A` define the flexible Phase-1 active region (or pass explicit `ResidueId` targets via `generate_ensemble(..., active_residues=...)`).
- **Protocols A & D**: Active-region residues are unrestrained during OpenMM MD; exterior polymer backbone heavy atoms (`N`, `CA`, `C`, `O`) use flat-bottom harmonic restraints (`k = 5.0 kcal/mol/A^2`, `r0 = 0.5 A`); residues flanking internal chain breaks use tight harmonic restraints (`k = 10.0 kcal/mol/A^2`).
- **Protocols B & C-pre**: Exterior residues outside the active region remain strictly frozen (`0.0 A` drift).
- **Phase-2 `beta2016` score terms**: Interface and stability decompositions use exact `tmol` `beta2016` term names (`fa_ljatr`, `fa_ljrep`, `fa_elec`, `fa_sol`, `lk_ball`, `hbond`, `dunbrack_rot`, etc.). During FastRelax ramping, `tmol.ScoreType.fa_ljrep` is scaled across the ramp stages and restored cleanly.

## On-Disk `EnsembleCache` (`--cache-dir`)

- Pass `--cache-dir <dir>` on the CLI (or `cache_dir=<dir>` to `score_mutations` / `generate_ensemble`) to enable content-addressed atomic disk caching (`<sha256>.tensors.npz` and `<sha256>.meta.json`).
- Cache keys hash the prepared structure (coordinates, residue IDs, block types, atom names, covalent links, partner blocks, chain breaks), protocol `cache_config_dict()`, and active region indices.
- **Tautomer safety**: Cached `PoseStack` serialization records per-frame active `PackedBlockTypes` names so frames with mixed `HIS` / `HIS_D` / `HIS_POS` protonation states round-trip without schema mismatch.
- **Shared A/D cache**: `OpenMMMdFastRelaxConfig.cache_config_dict()` delegates to `OpenMMMdConfig.cache_config_dict()`, so running `D-gbn2` or `D-tip3p` after `A-gbn2` or `A-tip3p` with the same `--cache-dir`, `--num-frames`, and `--seed` hits the cached MD trajectory without re-running OpenMM.

## CLI & Python Examples

```bash
# Score with Protocol C-pre and persist the WT ensemble in ./cache
boundry score complex.pdb --paratope H,L --antigen A --mutations H:Y100AW \
  --protocol C-pre --num-frames 10 --cache-dir ./cache --seed 0 --json

# Run Protocol A (gbn2), then reuse its cached MD ensemble in Protocol D
boundry score complex.pdb --paratope H,L --antigen A --mutations H:Y100AW \
  --protocol A-gbn2 --num-frames 10 --cache-dir ./cache --json
boundry score complex.pdb --paratope H,L --antigen A --mutations H:Y100AF \
  --protocol D-gbn2 --num-frames 10 --cache-dir ./cache --json
```

```python
import boundry

ens = boundry.generate_ensemble(spec, protocol="B-35k", cache_dir="./cache", device="cpu")
results = boundry.score_mutations(spec, ["H:A3W"], protocol="C-post", cache_dir="./cache", device="cpu")
```
