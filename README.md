# boundry

GPU-accelerated conformational-ensemble $\Delta\Delta G$ engine and iterative affinity-maturation framework for antibody–antigen and protein–protein interfaces, built on [`tmol`](https://github.com/RosettaCommons/tmol) and optional [OpenMM](https://openmm.org/).

## Overview

`boundry` recreates and generalizes the `flex_ddG` protocol on PyTorch/CUDA with:
- Empirically calibrated runtime modes (`--mode fast | default | accurate`), including a pure-`tmol` `B-short(15) + C-pre(15)` default and a two-stage top-25% multi-physics funnel (`B-short(15) + C-pre(15) + D-gbn2(15)`).
- Unified `tmol` `beta2016` (`RosettaGenFF`) scoring in raw REU (interface binding $\Delta\Delta G$ and unbound monomer stability deltas), 8.0 Å shell-masked packing, and Cartesian L-BFGS minimization.
- Amortized wild-type conformational ensembles and 19× per-position WT Phase-2 shell sharing across saturation scans.
- Lossless antibody numbering (Chothia/IMGT/Kabat insertion codes) and multi-chain partner partitioning.
- An agent-friendly `typer` CLI (`boundry manual`, `doctor`, `score`, `optimize`, `benchmark`) where `boundry score` auto-detects single structures vs. multi-complex manifests and supports structured JSON, CSV, and Arrow/Parquet outputs.

## Quickstart

```bash
boundry doctor --json
boundry manual overview
boundry score complex.pdb --paratope H,L --antigen A --mutations H:Y100AW --mode default --json
boundry score manifest.json --output ./oracle_out --mode fast --json
boundry optimize complex.pdb --paratope H,L --antigen A --rounds 3 --beam-width 4 --output-dir ./opt_run --json
```

For `--mode accurate` or OpenMM MD protocols (`A-*`, `D-*`), install the optional MD extra:

```bash
pip install 'boundry[md]'
```

## Documentation

- [Vision](docs/vision.md)
- [Technical Design](docs/technical-design.md)
