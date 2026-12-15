"""High-level public workflows for preflight validation and Phase-2 ddG scoring."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from boundry.core.errors import RuntimeEnvironmentError, ValidationError
from boundry.core.prep import (
    PreparedComplex,
    _heavy_atom_mask,
    _residue_spans,
    prepare_complex,
    validate_mutation_set,
)
from boundry.core.runtime import (
    RuntimeInfo,
    detect_runtime,
    recommend_max_poses_per_batch,
)
from boundry.core.types import (
    ComplexSpec,
    DdGResult,
    HetatmPolicy,
    MutationSet,
    PreflightReport,
    parse_mutation_set,
)
from boundry.scoring.phase2 import (
    Phase2Config,
    score_phase2_ensemble,
    settle_pose_stack,
    validate_phase2_mutation_targets,
)
from boundry.scoring.shell import group_mutations_by_shell


def _detect_runtime_or_raise(device: str | torch.device | None) -> RuntimeInfo:
    try:
        return detect_runtime(device)
    except RuntimeError as exc:
        raise RuntimeEnvironmentError(
            str(exc),
            hint="Use device='cpu' or verify CUDA availability and device index.",
        ) from exc
    except ValueError as exc:
        raise ValidationError(
            str(exc),
            hint="Specify device as 'cpu', 'cuda', 'cuda:<index>', or None.",
        ) from exc


def _normalize_mutation_sets(mutations: Sequence[MutationSet | str]) -> list[MutationSet]:
    if isinstance(mutations, (str, bytes)):
        raise ValidationError(
            "mutations must be a sequence of mutation strings or MutationSet objects, not a bare string.",
            hint="Pass a sequence such as ['H:A3W'] instead of 'H:A3W'.",
        )
    normalized: list[MutationSet] = []
    for item in mutations:
        if isinstance(item, MutationSet):
            normalized.append(item)
        elif isinstance(item, str):
            normalized.append(parse_mutation_set(item))
        else:
            raise TypeError(
                f"mutations entries must be MutationSet or str, got {type(item).__name__}."
            )
    return normalized


def _extract_heavy_coords_and_blocks(
    prepared: PreparedComplex,
) -> tuple[torch.Tensor, torch.Tensor]:
    atom_array = prepared.atom_array
    starts = _residue_spans(atom_array)
    atom_block_idx = np.empty(atom_array.array_length(), dtype=np.int64)
    for b_idx in range(len(starts) - 1):
        atom_block_idx[int(starts[b_idx]) : int(starts[b_idx + 1])] = b_idx

    heavy_mask = _heavy_atom_mask(atom_array)
    if not np.any(heavy_mask):
        heavy_mask = np.ones(atom_array.array_length(), dtype=bool)
    heavy_coords = torch.as_tensor(atom_array.coord[heavy_mask], dtype=torch.float32)
    heavy_block_idx = torch.as_tensor(atom_block_idx[heavy_mask], dtype=torch.long)
    return heavy_coords, heavy_block_idx


def _settle_initial_pose_stack(
    prepared: PreparedComplex,
    config: Phase2Config,
    device: torch.device,
) -> Any:
    """Build an N=1 PoseStack from prepared coords and run Ca-Ca-restrained minimization."""
    coords = torch.as_tensor(prepared.atom_array.coord, dtype=torch.float32)
    return settle_pose_stack(prepared, coords, config, device)


def check_mutations(
    complex_spec: ComplexSpec,
    mutations: Sequence[MutationSet | str],
    *,
    hetatm_policy: HetatmPolicy = HetatmPolicy.STRICT,
    allow_interface_breaks: bool = False,
    shell_radius: float = 8.0,
    device: str | torch.device | None = None,
) -> PreflightReport:
    """Validate structure, mutations, unique neighborhood shells, and batch sizing on CPU."""
    if (
        isinstance(shell_radius, bool)
        or not isinstance(shell_radius, (int, float))
        or not math.isfinite(shell_radius)
        or shell_radius <= 0.0
    ):
        raise ValueError(
            f"shell_radius must be a finite positive number, got {shell_radius!r}."
        )

    runtime = _detect_runtime_or_raise(device)
    mutation_sets = _normalize_mutation_sets(mutations)

    prepared = prepare_complex(complex_spec, hetatm_policy=hetatm_policy)
    for mut_set in mutation_sets:
        validate_mutation_set(
            prepared,
            mut_set,
            allow_interface_breaks=allow_interface_breaks,
            break_radius_angstrom=float(shell_radius),
        )
    validate_phase2_mutation_targets(prepared, mutation_sets)

    heavy_coords, heavy_block_idx = _extract_heavy_coords_and_blocks(prepared)
    shell_groups = group_mutations_by_shell(
        mutation_sets=mutation_sets,
        numbering_map=prepared.numbering_map,
        heavy_coords=heavy_coords,
        heavy_block_idx=heavy_block_idx,
        radius_angstrom=float(shell_radius),
    )

    num_atoms = prepared.atom_array.array_length()
    recommended_batch = recommend_max_poses_per_batch(
        n_atoms=num_atoms,
        vram_bytes=runtime.vram_bytes,
    )
    return PreflightReport(
        structure_path=str(complex_spec.structure_path),
        num_blocks=len(prepared.numbering_map),
        num_atoms=num_atoms,
        num_mutations=len(mutation_sets),
        num_unique_shells=len(shell_groups),
        recommended_max_poses_per_batch=recommended_batch,
        warnings=prepared.warnings,
    )


def score_mutations(
    complex_spec: ComplexSpec,
    mutations: Sequence[MutationSet | str],
    *,
    ensemble_pose_stack: Any = None,
    phase2_config: Phase2Config | None = None,
    hetatm_policy: HetatmPolicy = HetatmPolicy.STRICT,
    allow_interface_breaks: bool = False,
    device: str | torch.device | None = None,
) -> list[DdGResult]:
    """Prepare complex, run initial Ca-restrained settle when needed, and score via Phase 2."""
    config = Phase2Config() if phase2_config is None else phase2_config
    if not isinstance(config, Phase2Config):
        raise TypeError(
            f"phase2_config must be a Phase2Config, got {type(config).__name__}."
        )

    effective_device = (
        device
        if device is not None or ensemble_pose_stack is None
        else getattr(ensemble_pose_stack, "device", None)
    )
    runtime = _detect_runtime_or_raise(effective_device)
    if not runtime.has_tmol:
        raise RuntimeEnvironmentError(
            "tmol is required for score_mutations, but it is not installed.",
            hint="Install tmol in the active Python environment.",
        )
    if runtime.device.type == "cuda" and not runtime.has_tmol_cuda:
        raise RuntimeEnvironmentError(
            f"CUDA device '{runtime.device}' requested, but the installed tmol build lacks CUDA support.",
            hint="Reinstall tmol with CUDA support (e.g., pip install 'tmol[cu12]' or 'tmol[cu13]') or use device='cpu'.",
        )

    mutation_sets = _normalize_mutation_sets(mutations)

    prepared = prepare_complex(complex_spec, hetatm_policy=hetatm_policy)
    for mut_set in mutation_sets:
        validate_mutation_set(
            prepared,
            mut_set,
            allow_interface_breaks=allow_interface_breaks,
            break_radius_angstrom=config.shell_radius,
        )
    validate_phase2_mutation_targets(prepared, mutation_sets)

    if not mutation_sets:
        if ensemble_pose_stack is not None:
            results, _ = score_phase2_ensemble(
                prepared=prepared,
                ensemble_pose_stack=ensemble_pose_stack,
                mutation_sets=mutation_sets,
                config=config,
                device=runtime.device,
                allow_interface_breaks=allow_interface_breaks,
            )
            return results
        return []

    pose_stack = (
        _settle_initial_pose_stack(prepared, config, runtime.device)
        if ensemble_pose_stack is None
        else ensemble_pose_stack
    )
    results, _ = score_phase2_ensemble(
        prepared=prepared,
        ensemble_pose_stack=pose_stack,
        mutation_sets=mutation_sets,
        config=config,
        device=runtime.device,
        allow_interface_breaks=allow_interface_breaks,
    )
    return results
