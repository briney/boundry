# boundry

GPU-accelerated conformational-ensemble $\Delta\Delta G$ engine and iterative affinity-maturation framework for antibody–antigen and protein–protein interfaces, built on [`tmol`](https://github.com/RosettaCommons/tmol) and [OpenMM](https://openmm.org/).

## Overview

`boundry` recreates and generalizes the `flex_ddG` protocol on PyTorch/CUDA with:
- Unified `tmol` `beta2016` (`RosettaGenFF`) scoring, 8.0 Å shell-masked packing, and Cartesian L-BFGS minimization.
- Amortized wild-type conformational ensembles and 19× per-position WT Phase-2 shell sharing across saturation scans.
- Lossless antibody numbering (Chothia/IMGT/Kabat insertion codes) and multi-chain partner partitioning.
- An agent-friendly `typer` CLI (`boundry`) with structured JSON outputs and preflight checks.

## Documentation

- [Vision](docs/vision.md)
- [Technical Design](docs/technical-design.md)
