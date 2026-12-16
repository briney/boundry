"""High-level public workflows for preflight validation, ensemble generation, and Phase-2 ddG scoring."""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tmol.pose._pose_stack_builder import PoseStackBuilder

from boundry.core.cache import EnsembleCache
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
    ResidueId,
    parse_mutation_set,
)
from boundry.ensembles.base import (
    EnsembleResult,
    OpenMMMdConfig,
    OpenMMMdFastRelaxConfig,
    ProtocolConfig,
    SingleFrameConfig,
    TmolBackrubConfig,
    TmolFastRelaxConfig,
    normalize_active_region,
    parse_protocol_config,
    resolve_interface_active_region,
)
from boundry.ensembles.openmm_md import OpenMMMdFastRelaxGenerator, OpenMMMdGenerator
from boundry.ensembles.tmol_backrub import TmolBackrubGenerator
from boundry.ensembles.tmol_fastrelax import TmolFastRelaxGenerator
from boundry.scoring.gam import (
    GamModel,
    load_gam_artifact,
    load_gam_from_path,
    normalize_gam_protocol_id,
    normalize_gam_split,
)
from boundry.scoring.phase2 import (
    Phase2Config,
    evaluate_pose_stack_energies,
    score_phase2_ensemble,
    settle_pose_stack,
    validate_phase2_mutation_targets,
)
from boundry.scoring.shell import group_mutations_by_shell

_GAM_LOGGER = logging.getLogger("boundry.scoring.gam")


def _resolve_gam_model(
    gam: GamModel | Path | str | None,
    *,
    proto_cfg: ProtocolConfig,
    gam_split: str,
) -> tuple[GamModel | None, tuple[str, str] | None]:
    """Validate and resolve GAM calibration input without emitting premature warnings."""
    norm_split = normalize_gam_split(gam_split)

    if gam is None:
        return None, None
    if isinstance(gam, GamModel):
        return gam, None
    if isinstance(gam, Path):
        return load_gam_from_path(gam), None
    if isinstance(gam, str):
        cleaned = gam.strip()
        if not cleaned:
            raise ValidationError(
                "gam specification cannot be empty.",
                hint="Pass 'auto', 'none', or a path to a calibrated GAM JSON artifact.",
            )
        lowered = cleaned.lower()
        if lowered == "none":
            return None, None
        if lowered == "auto":
            protocol_id = normalize_gam_protocol_id(proto_cfg)
            model = load_gam_artifact(protocol_id, norm_split)
            if model is None:
                return None, (protocol_id, norm_split)
            return model, None
        return load_gam_from_path(Path(cleaned)), None

    raise TypeError(
        f"gam must be a GamModel, Path, str, or None, got {type(gam).__name__}."
    )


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


def _require_tmol_runtime(runtime: RuntimeInfo, *, caller: str) -> None:
    if not runtime.has_tmol:
        raise RuntimeEnvironmentError(
            f"tmol is required for {caller}, but it is not installed.",
            hint="Install tmol in the active Python environment.",
        )
    if runtime.device.type == "cuda" and not runtime.has_tmol_cuda:
        raise RuntimeEnvironmentError(
            f"CUDA device '{runtime.device}' requested, but the installed tmol build lacks CUDA support.",
            hint="Reinstall tmol with CUDA support (e.g., pip install 'tmol[cu12]' or 'tmol[cu13]') or use device='cpu'.",
        )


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


def _generate_single_frame_ensemble(
    prepared: PreparedComplex,
    proto_cfg: SingleFrameConfig,
    device: torch.device,
    *,
    active_region: frozenset[int] | None = None,
    cache: EnsembleCache | None = None,
) -> EnsembleResult:
    resolved_active = normalize_active_region(
        prepared,
        active_region,
        default_radius_angstrom=12.0,
    )
    cache_key: str | None = None
    if cache is not None:
        cache_key = cache.compute_key(
            prepared, proto_cfg.cache_config_dict(), resolved_active
        )
        cached = cache.get(cache_key, prepared, device)
        if cached is not None:
            cached_ps, cached_energies = cached
            return EnsembleResult(
                pose_stack=cached_ps,
                frame_energies=cached_energies,
                active_region_indices=resolved_active,
                cache_key=cache_key,
                cache_hit=True,
                phase2_override={},
            )

    settled_1 = _settle_initial_pose_stack(
        prepared,
        Phase2Config(max_min_iter=proto_cfg.settle_max_iter, seed=proto_cfg.seed),
        device,
    )
    pose_stack = (
        settled_1
        if proto_cfg.num_frames == 1
        else PoseStackBuilder.from_poses([settled_1] * proto_cfg.num_frames, device=device)
    )

    frame_energies = evaluate_pose_stack_energies(pose_stack, device)

    if cache is not None:
        assert cache_key is not None
        cache.put(
            cache_key,
            prepared,
            pose_stack,
            frame_energies,
            metadata={"protocol": proto_cfg.protocol.value},
        )

    return EnsembleResult(
        pose_stack=pose_stack,
        frame_energies=frame_energies,
        active_region_indices=resolved_active,
        cache_key=cache_key,
        cache_hit=False,
        phase2_override={},
    )


def _generate_from_prepared(
    prepared: PreparedComplex,
    proto_cfg: ProtocolConfig,
    device: torch.device,
    *,
    active_region: frozenset[int] | None = None,
    cache: EnsembleCache | None = None,
) -> EnsembleResult:
    if isinstance(proto_cfg, SingleFrameConfig):
        return _generate_single_frame_ensemble(
            prepared,
            proto_cfg,
            device,
            active_region=active_region,
            cache=cache,
        )
    if isinstance(proto_cfg, OpenMMMdConfig):
        return OpenMMMdGenerator(proto_cfg).generate(
            prepared, device, active_region=active_region, cache=cache
        )
    if isinstance(proto_cfg, TmolBackrubConfig):
        return TmolBackrubGenerator(proto_cfg).generate(
            prepared, device, active_region=active_region, cache=cache
        )
    if isinstance(proto_cfg, TmolFastRelaxConfig):
        return TmolFastRelaxGenerator(proto_cfg).generate(
            prepared, device, active_region=active_region, cache=cache
        )
    if isinstance(proto_cfg, OpenMMMdFastRelaxConfig):
        return OpenMMMdFastRelaxGenerator(proto_cfg).generate(
            prepared, device, active_region=active_region, cache=cache
        )
    raise TypeError(f"Unsupported protocol config type: {type(proto_cfg).__name__}.")


def _merge_phase2_config(
    base_config: Phase2Config,
    phase2_override: Mapping[str, Any],
    protocol_config: ProtocolConfig,
) -> Phase2Config:
    """Merge generator phase2_override onto base_config while preserving caller overrides."""
    default_cfg = Phase2Config()
    valid_fields = {f.name for f in fields(Phase2Config)}
    updates: dict[str, Any] = {}
    for key, val in phase2_override.items():
        if key in valid_fields and getattr(base_config, key) == getattr(default_cfg, key):
            updates[key] = val

    if (
        isinstance(protocol_config, OpenMMMdFastRelaxConfig)
        and "max_min_iter" not in updates
        and protocol_config.max_min_iter != OpenMMMdFastRelaxConfig().max_min_iter
        and base_config.max_min_iter == default_cfg.max_min_iter
    ):
        updates["max_min_iter"] = protocol_config.max_min_iter

    if (
        "seed" not in updates
        and base_config.seed == default_cfg.seed
        and protocol_config.seed != 0
    ):
        updates["seed"] = protocol_config.seed

    return replace(base_config, **updates) if updates else base_config


def generate_ensemble(
    complex_spec: ComplexSpec,
    protocol: ProtocolConfig | str = "single_frame",
    *,
    cache_dir: Path | str | None = None,
    hetatm_policy: HetatmPolicy = HetatmPolicy.STRICT,
    device: str | torch.device | None = None,
    active_residues: Sequence[ResidueId] | None = None,
) -> EnsembleResult:
    """Prepare a complex and generate or load a Phase-1 WT PoseStack ensemble."""
    proto_cfg = parse_protocol_config(protocol)
    runtime = _detect_runtime_or_raise(device)
    _require_tmol_runtime(runtime, caller="generate_ensemble")

    prepared = prepare_complex(complex_spec, hetatm_policy=hetatm_policy)
    active_region = (
        resolve_interface_active_region(prepared, explicit_residues=active_residues)
        if active_residues is not None
        else None
    )
    cache = EnsembleCache(Path(cache_dir)) if cache_dir is not None else None
    return _generate_from_prepared(
        prepared,
        proto_cfg,
        runtime.device,
        active_region=active_region,
        cache=cache,
    )


def check_mutations(
    complex_spec: ComplexSpec,
    mutations: Sequence[MutationSet | str],
    *,
    protocol: ProtocolConfig | str = "single_frame",
    hetatm_policy: HetatmPolicy = HetatmPolicy.STRICT,
    allow_interface_breaks: bool = False,
    shell_radius: float = 8.0,
    device: str | torch.device | None = None,
) -> PreflightReport:
    """Validate structure, protocol, mutations, unique neighborhood shells, and batch sizing on CPU."""
    parse_protocol_config(protocol)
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
    protocol: ProtocolConfig | str = "single_frame",
    cache_dir: Path | str | None = None,
    ensemble_pose_stack: Any = None,
    phase2_config: Phase2Config | None = None,
    hetatm_policy: HetatmPolicy = HetatmPolicy.STRICT,
    allow_interface_breaks: bool = False,
    device: str | torch.device | None = None,
    gam: GamModel | Path | str | None = "auto",
    gam_split: str = "ab_bind",
) -> list[DdGResult]:
    """Prepare complex, generate or settle Phase-1 ensemble, and score via Phase 2."""
    config = Phase2Config() if phase2_config is None else phase2_config
    if not isinstance(config, Phase2Config):
        raise TypeError(
            f"phase2_config must be a Phase2Config, got {type(config).__name__}."
        )
    proto_cfg = parse_protocol_config(protocol)
    gam_model, missing_auto_gam = _resolve_gam_model(
        gam,
        proto_cfg=proto_cfg,
        gam_split=gam_split,
    )

    effective_device = (
        device
        if device is not None or ensemble_pose_stack is None
        else getattr(ensemble_pose_stack, "device", None)
    )
    runtime = _detect_runtime_or_raise(effective_device)
    _require_tmol_runtime(runtime, caller="score_mutations")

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

    if missing_auto_gam is not None:
        proto_id, split_id = missing_auto_gam
        _GAM_LOGGER.warning(
            "No calibrated GAM artifact found for protocol '%s' and split '%s'; "
            "leaving ddg_gam=None. Pass --gam none (gam='none') to suppress this warning.",
            proto_id,
            split_id,
        )

    if ensemble_pose_stack is not None:
        pose_stack = ensemble_pose_stack
        effective_config = config
    elif isinstance(proto_cfg, SingleFrameConfig) and cache_dir is None and proto_cfg.num_frames == 1:
        settle_cfg = (
            replace(config, max_min_iter=proto_cfg.settle_max_iter)
            if (
                config.max_min_iter == Phase2Config().max_min_iter
                and proto_cfg.settle_max_iter != SingleFrameConfig().settle_max_iter
            )
            else config
        )
        pose_stack = _settle_initial_pose_stack(prepared, settle_cfg, runtime.device)
        effective_config = _merge_phase2_config(config, {}, proto_cfg)
    else:
        cache = EnsembleCache(Path(cache_dir)) if cache_dir is not None else None
        ensemble_result = _generate_from_prepared(
            prepared,
            proto_cfg,
            runtime.device,
            active_region=None,
            cache=cache,
        )
        pose_stack = ensemble_result.pose_stack
        effective_config = _merge_phase2_config(
            config, ensemble_result.phase2_override, proto_cfg
        )

    results, _ = score_phase2_ensemble(
        prepared=prepared,
        ensemble_pose_stack=pose_stack,
        mutation_sets=mutation_sets,
        config=effective_config,
        device=runtime.device,
        allow_interface_breaks=allow_interface_breaks,
    )
    if gam_model is not None:
        results = gam_model.apply_to_results(results)
    return results
