# Boundry Manual

Boundry (`v0.0.1`, Milestone 1) is a GPU-accelerated conformational-ensemble ddG engine for antibody-antigen interfaces built on `tmol`.

## Capabilities (M1)

- **Structure preparation & validation**: Reads `.pdb`, `.cif`, `.mmcif`, `.pdbx`, and `.bcif` complexes, maps residue numbering losslessly (negative residue numbers and insertion codes), crops to partner chains (`--paratope` and `--antigen`), strips crystallographic waters, maps `MSE` to `MET`, and detects disulfide and glycosidic covalent links.
- **HETATM policy (`HetatmPolicy`)**:
  - `strict` (default): Fails with `INTERFACE_HETATM` (exit `3`) if any non-water `HETATM` lies within `5.0 A` of the opposing partner; strips distal `HETATM` blocks with a warning on `stderr`.
  - `warn_and_strip`: Strips all non-water `HETATM` blocks and logs warnings to `stderr`.
  - `preserve`: Retains interface non-polymer `HETATM` blocks and parameterizes them via `tmol` ligand preparation.
- **Fast CPU preflight (`--check`)**: Validates the structure, partner chains, mutation syntax, wild-type residue identity, and interface chain-break rules; counts unique `8.0 A` heavy-atom neighborhood shells; and recommends VRAM-bounded `PoseStack` batch sizes without invoking `tmol` scoring kernels.
- **Phase-2 ensemble ddG scoring**: Runs an initial C-alpha-restrained `beta2016` settle minimization, packs WT + mutant rotamers deterministically per shell, runs shell-masked Cartesian L-BFGS minimization with SE(3)-invariant C-alpha pair restraints, and computes both interface binding ddG (`ddg_raw`) and unbound monomer stability delta (`ddg_stability_raw`) with per-term decompositions.

## Manual Topics

Run `boundry manual <topic>` for focused reference pages:

- `overview` (default): Architecture, policies, and exit codes.
- `cli`: Exact command syntax, mutation grammar, and flags.
- `schemas`: JSON and CSV output schemas and structured error payloads.

## Stream Hygiene & Exit Codes

- `stdout` receives only the requested payload (plain Markdown for `manual`, strict JSON for `--json`, or clean summary text).
- Warnings and structured errors are written exclusively to `stderr`.
- Exit codes:
  - `0`: Success.
  - `2`: CLI usage error or unknown manual topic.
  - `3`: Input validation error (`ValidationError`, `ResidueNotFoundError`, `WildTypeMismatchError`, `InterfaceHetatmError`, `InterfaceChainBreakError`).
  - `4`: Runtime or compute device error (`RuntimeEnvironmentError`, missing `tmol` or unavailable CUDA device).
