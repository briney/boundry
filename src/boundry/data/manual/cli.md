# Boundry CLI Reference

All commands support clean `stdout`/`stderr` separation and emit zero ANSI escape codes in `manual` and `--json` outputs.

## `boundry manual [topic]`

Print packaged Markdown documentation to `stdout`.

- `topic` (optional, default `overview`): One of `overview`, `cli`, `protocols`, `schemas`.
- Unknown topics print the valid topic list to `stderr` and exit with code `2`.

## `boundry runtime`

Inspect compute device capabilities and installed molecular backends (`tmol`, `openmm`).

```text
boundry runtime [--device DEVICE] [--json]
```

- `--device`: Target compute device (`cpu`, `cuda`, `cuda:<index>`). Defaults to `cuda:0` when CUDA is available, else `cpu`.
- `--json`: Emit `RuntimeInfo` JSON to `stdout`.

## `boundry score`

Validate or score mutations on an antibody-antigen complex.

```text
boundry score STRUCTURE \
  --paratope CHAINS \
  --antigen CHAINS \
  --mutations SPEC_OR_PATH \
  [--protocol NAME] \
  [--num-frames N] \
  [--cache-dir DIR] \
  [--seed S] \
  [--hetatm-policy strict|warn_and_strip|preserve] \
  [--allow-interface-breaks] \
  [--max-poses-per-batch N] \
  [--device DEVICE] \
  [--output PATH] \
  [--check] \
  [--json]
```

### Arguments & Flags

- `STRUCTURE`: Path to `.pdb`, `.cif`, `.mmcif`, `.pdbx`, or `.bcif`.
- `--paratope`: Comma-separated paratope chain IDs (e.g., `H,L`). Must not overlap `--antigen`.
- `--antigen`: Comma-separated antigen chain IDs (e.g., `A`).
- `--mutations`: Mutation specification(s) or path to a mutation file (may be repeated).
- `--protocol`: Phase-1 ensemble protocol or preset (`single_frame`, `A-gbn2`, `A-tip3p`, `B-35k`, `B-short`, `B-mala`, `C-pre`, `C-post`, `D-gbn2`, `D-tip3p`, or canonical names `openmm_md`, `tmol_backrub`, `tmol_fastrelax`, `openmm_md_fastrelax`). Defaults to `single_frame`.
- `--num-frames`: Optional positive integer override for the number of Phase-1 ensemble frames.
- `--cache-dir`: Optional directory for content-addressed `EnsembleCache` storage of Phase-1 wild-type `PoseStack` ensembles.
- `--seed`: Optional integer random seed override for Phase-1 sampling and Phase-2 packing/perturbation.
- `--hetatm-policy`: `strict` (default), `warn_and_strip`, or `preserve`.
- `--allow-interface-breaks`: Allow polymer chain breaks within the `8.0 A` active shell around a target mutation.
- `--max-poses-per-batch`: Positive integer override for `PoseStack` batch size.
- `--device`: Compute device (`cpu`, `cuda`, `cuda:<index>`).
- `--output`: Write results atomically to `.json` or `.csv`.
- `--check`: Run CPU preflight validation only and emit a `PreflightReport`.
- `--json`: Emit strict JSON to `stdout` (and structured `BoundryError` JSON to `stderr` on failure).

### Mutation Grammar

Single mutation syntax:

```text
<chain>:<wt><resseq>[<icode>]<mut>
```

- `<wt>` and `<mut>` may be 1-letter standard amino-acid codes (`A`-`Y`) or 3-letter chemical-block names (e.g., `H:Y100AW`, `H:TYR100ATRP`, `A:G-2A`).
- **Inline `--mutations`**:
  - Comma-separated single-site mutations: `--mutations H:A3A,H:A3W` (2 `MutationSet`s).
  - Semicolon-separated `MutationSet` groups (for multi-site mutations inline): `--mutations "H:A3A;H:Y100AW,L:S91A"` (2 `MutationSet`s, where the second contains 2 simultaneous substitutions).
- **Mutation file (`--mutations path/to/muts.txt`)**:
  - One `MutationSet` per non-empty line; blank lines and `#` comment lines are ignored.
  - Comma-separated substitutions on a single line (e.g., `H:Y100AW,L:S91A`) form one multi-site `MutationSet`.

### Examples

```bash
boundry manual protocols
boundry runtime --json
boundry score complex.pdb --paratope H,L --antigen A --mutations H:Y100AW --check --json
boundry score complex.pdb --paratope H --antigen A --mutations mutations.txt --hetatm-policy warn_and_strip --output results.json --json
boundry score complex.pdb --paratope H,L --antigen A --mutations H:Y100AW --protocol C-pre --num-frames 10 --cache-dir ./cache --seed 0 --json
```
