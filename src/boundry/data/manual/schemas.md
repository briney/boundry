# Boundry JSON & CSV Schemas

When `--json` is passed, `stdout` receives strict UTF-8 JSON and `stderr` receives any warnings or structured error JSON.

## `RuntimeInfo` (`boundry runtime --json`)

```json
{
  "device": "cpu",
  "device_name": "x86_64",
  "vram_bytes": null,
  "sm_arch": null,
  "has_cuda": false,
  "has_tmol": true,
  "has_openmm": false,
  "has_tmol_cuda": false
}
```

- `device`: Canonical PyTorch device string (`"cpu"`, `"cuda:0"`, etc.).
- `vram_bytes`: Total GPU VRAM in bytes, or `null` on CPU.
- `sm_arch`: CUDA SM architecture string (e.g., `"sm_89"`), or `null` on CPU.
- `has_tmol_cuda`: Whether the active `tmol` installation includes compiled CUDA kernels.

## `PreflightReport` (`boundry score --check --json`)

```json
{
  "structure_path": "complex.pdb",
  "num_blocks": 214,
  "num_atoms": 3290,
  "num_mutations": 2,
  "num_unique_shells": 1,
  "recommended_max_poses_per_batch": 32,
  "warnings": []
}
```

## `DdGResult` List (`boundry score --json`)

`boundry score --json` emits a JSON array of `DdGResult` objects in input order:

```json
[
  {
    "mutation_set": {
      "label": null,
      "mutations": [
        {
          "residue_id": "H:3",
          "chain": "H",
          "resseq": 3,
          "icode": "",
          "wt_block": "ALA",
          "mut_block": "TRP"
        }
      ]
    },
    "ddg_raw": -1.42,
    "ddg_gam": null,
    "ddg_stability_raw": 0.35,
    "ddg_std": 0.0,
    "ddg_sem": 0.0,
    "ddg_median": -1.42,
    "per_frame_ddg": [-1.42],
    "per_term_interface_deltas": {
      "fa_ljatr": -1.80,
      "fa_ljrep": 0.25
    },
    "per_term_stability_deltas": {
      "fa_ljatr": -0.40,
      "dunbrack_rot": 0.12
    }
  }
]
```

- `ddg_raw`: Mean interface binding ddG in REU (`dG_bind(mut) - dG_bind(wt)`). Negative values indicate predicted affinity improvement.
- `ddg_gam`: Reserved calibration field (`null` until GAM calibration artifacts are loaded).
- `ddg_stability_raw`: Mean unbound monomer stability delta in REU (`E_unbound(mut) - E_unbound(wt)`).
- `per_term_interface_deltas`: Per-term mean interface deltas excluding strictly intra-molecular/1-body terms and `constraint`.
- `per_term_stability_deltas`: Per-term mean unbound stability deltas across all score types excluding `constraint`.

## `BoundryError` (`stderr` with `--json`)

```json
{
  "error_code": "WILD_TYPE_MISMATCH",
  "message": "Residue H:3 is ALA in input structure, not TRP.",
  "hint": "Verify wild-type residue identity against the input structure.",
  "exit_code": 3
}
```

- Exit `3` error codes: `VALIDATION_ERROR`, `RESIDUE_NOT_FOUND`, `WILD_TYPE_MISMATCH`, `INTERFACE_HETATM`, `INTERFACE_CHAIN_BREAK`.
- Exit `4` error codes: `RUNTIME_ENVIRONMENT_ERROR`.

## CSV Output (`boundry score --output results.csv`)

Columns written per `DdGResult` row:

`mutations,label,ddg_raw,ddg_gam,ddg_stability_raw,ddg_std,ddg_sem,ddg_median,n_frames,per_frame_ddg,per_term_interface_deltas,per_term_stability_deltas`
