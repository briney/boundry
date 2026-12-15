"""Protocol C Phase-1 ensemble generator: tmol FastRelax (C-pre and C-post)."""

from __future__ import annotations

from collections.abc import Iterable
from numbers import Integral
from typing import Any

import attr
import tmol
import torch
from tmol.pose._pose_stack_builder import PoseStackBuilder

from boundry.core.cache import EnsembleCache
from boundry.core.prep import PreparedComplex
from boundry.ensembles.base import (
    EnsembleResult,
    TmolFastRelaxConfig,
    resolve_interface_active_region,
)
from boundry.scoring.phase2 import (
    Phase2Config,
    _build_block_type_metadata,
    _build_packer_task_for_chunk,
    _coerce_device,
    _extract_ca_anchors,
    _map_pose_atoms_to_blocks,
    _minimize_pose_stack_restrained,
    _pack_poses_deterministically,
    _perturb_shell_atoms,
    _pose_ca_atom_indices,
    _resolve_batch_size,
    _score_function_for_pbt,
    settle_pose_stack,
)
from boundry.scoring.restraints import CaPairRestraints


def _normalize_active_region(
    active_region: Iterable[int],
    n_blocks: int,
) -> frozenset[int]:
    if isinstance(active_region, (str, bytes)) or not isinstance(active_region, Iterable):
        raise TypeError(
            f"active_region must be an iterable of block indices, got {type(active_region).__name__}."
        )
    validated: list[int] = []
    for raw_idx in active_region:
        if isinstance(raw_idx, bool) or not isinstance(raw_idx, Integral):
            raise TypeError(
                f"active_region indices must be integers, got {type(raw_idx).__name__}."
            )
        idx = int(raw_idx)
        if not (0 <= idx < n_blocks):
            raise ValueError(
                f"active_region index {idx} out of valid block range [0, {n_blocks})."
            )
        validated.append(idx)
    return frozenset(validated)


def _evaluate_full_energies(
    pose_stack: Any,
    sfxn: Any,
    device: torch.device,
) -> tuple[float, ...]:
    """Evaluate unmasked full-weight beta2016 energies in float64."""
    eval_sfxn = (
        sfxn
        if sfxn is not None
        else _score_function_for_pbt(pose_stack.packed_block_types, device)
    )
    wpsm = eval_sfxn.render_whole_pose_scoring_module(pose_stack, cuda_graph=False)
    if hasattr(wpsm, "_cpu_pair_shards"):
        wpsm._cpu_pair_shards = 0
    with torch.no_grad():
        energies = wpsm(pose_stack.coords.detach().to(dtype=torch.float64)).detach()
    return tuple(float(val) for val in energies.tolist())


class TmolFastRelaxGenerator:
    """Protocol C Phase-1 generator for C-pre (amortized WT) and C-post (Phase-2 override)."""

    def __init__(self, config: TmolFastRelaxConfig | None = None) -> None:
        if config is None:
            config = TmolFastRelaxConfig()
        if not isinstance(config, TmolFastRelaxConfig):
            raise TypeError(
                f"config must be a TmolFastRelaxConfig, got {type(config).__name__}."
            )
        self.config = config

    def _phase2_override(self) -> dict[str, Any]:
        if self.config.mode == "pre":
            return {}
        return {
            "fa_rep_ramp": self.config.fa_rep_ramp,
            "perturbation_sigma_angstrom": self.config.perturbation_sigma_angstrom,
            "max_min_iter": self.config.max_min_iter,
        }

    def _run_pre_fastrelax(
        self,
        *,
        prepared: PreparedComplex,
        settled_1: Any,
        pose_stack: Any,
        resolved_active: frozenset[int],
        sfxn: Any,
        target_device: torch.device,
    ) -> Any:
        n_frames = self.config.num_frames
        n_blocks = len(prepared.numbering_map)
        pbt = pose_stack.packed_block_types
        bt_meta = _build_block_type_metadata(pbt, target_device)

        active_block_mask = torch.zeros((n_blocks,), dtype=torch.bool, device=target_device)
        active_block_mask[sorted(resolved_active)] = True
        has_nucleic_acids = any(
            bt.properties.polymer.polymer_type in ("rna", "dna")
            for bt in pbt.active_block_types
        )

        relax_cfg = Phase2Config(
            max_min_iter=self.config.max_min_iter,
            seed=self.config.seed,
        )
        ca_block_indices, wt_ca_atom_indices = _extract_ca_anchors(
            settled_1, prepared, bt_meta
        )
        restraints = CaPairRestraints.from_reference_coords(
            ref_coords=settled_1.coords,
            ca_atom_indices=wt_ca_atom_indices,
            ca_block_indices=ca_block_indices,
            shell_indices=resolved_active,
            max_distance=relax_cfg.restraint_max_distance,
            coord_dev=relax_cfg.restraint_coord_dev,
            weight=relax_cfg.restraint_weight,
        )

        batch_size = _resolve_batch_size(
            max_n_pose_atoms=pose_stack.max_n_pose_atoms,
            config=relax_cfg,
            target_device=target_device,
        )

        fa_rep_start = float(sfxn.get_weight(tmol.ScoreType.fa_ljrep).item())
        adjust_fa_rep = (
            len(self.config.fa_rep_ramp) > 1 or self.config.fa_rep_ramp[0] != 1.0
        )

        relaxed_chunks: list[Any] = []
        try:
            for start in range(0, n_frames, batch_size):
                stop = min(start + batch_size, n_frames)
                chunk_frame_indices = list(range(start, stop))
                chunk_size = len(chunk_frame_indices)

                chunk_init_ps = (
                    settled_1.clone()
                    if chunk_size == 1
                    else PoseStackBuilder.from_poses(
                        [settled_1] * chunk_size, device=target_device
                    )
                )
                if self.config.perturbation_sigma_angstrom > 0.0:
                    chunk_init_ps = _perturb_shell_atoms(
                        chunk_init_ps,
                        bt_meta,
                        active_block_mask,
                        chunk_frame_indices,
                        seed=self.config.seed,
                        sigma_angstrom=self.config.perturbation_sigma_angstrom,
                    )

                restraint_frame_indices = torch.zeros(
                    (chunk_size,), dtype=torch.long, device=target_device
                )
                current_ps = chunk_init_ps
                for stage_idx, frac in enumerate(self.config.fa_rep_ramp):
                    if adjust_fa_rep:
                        sfxn.set_weight(tmol.ScoreType.fa_ljrep, fa_rep_start * frac)
                    stage_seed = self.config.seed + stage_idx * 10_007
                    packer_task = _build_packer_task_for_chunk(
                        chunk_init_ps=current_ps,
                        sfxn=sfxn,
                        prepared=prepared,
                        shell_block_mask=active_block_mask,
                        chunk_mut_sets=[None] * chunk_size,
                        has_nucleic_acids=has_nucleic_acids,
                    )
                    packed_ps = _pack_poses_deterministically(
                        current_ps,
                        sfxn,
                        packer_task,
                        base_seed=stage_seed,
                        frame_indices=chunk_frame_indices,
                    )

                    pack_bt_meta = (
                        bt_meta
                        if packed_ps.packed_block_types is pbt
                        else _build_block_type_metadata(
                            packed_ps.packed_block_types, target_device
                        )
                    )
                    atom_block_idx, _ = _map_pose_atoms_to_blocks(packed_ps, pack_bt_meta)
                    real_atom_mask = atom_block_idx >= 0
                    coord_mask = real_atom_mask & active_block_mask[atom_block_idx.clamp_min(0)]

                    if self.config.max_min_iter > 0 and bool(coord_mask.any().item()):
                        ca_atom_indices_2d = _pose_ca_atom_indices(
                            packed_ps, ca_block_indices, pack_bt_meta
                        )
                        current_ps = _minimize_pose_stack_restrained(
                            sfxn=sfxn,
                            pose_stack=packed_ps,
                            coord_mask=coord_mask,
                            restraints=restraints,
                            frame_indices=restraint_frame_indices,
                            ca_atom_indices_2d=ca_atom_indices_2d,
                            config=relax_cfg,
                        )
                    else:
                        current_ps = packed_ps

                relaxed_chunks.append(current_ps)
        finally:
            if adjust_fa_rep:
                sfxn.set_weight(tmol.ScoreType.fa_ljrep, fa_rep_start)

        if len(relaxed_chunks) == 1:
            combined = relaxed_chunks[0]
        else:
            combined = PoseStackBuilder.from_poses(relaxed_chunks, device=target_device)

        if combined.coords.dtype != pose_stack.coords.dtype:
            combined = attr.evolve(
                combined, coords=combined.coords.to(dtype=pose_stack.coords.dtype)
            )
        return attr.evolve(combined, coords=combined.coords.detach())

    def generate(
        self,
        prepared: PreparedComplex,
        device: torch.device,
        *,
        active_region: frozenset[int] | None = None,
        cache: EnsembleCache | None = None,
    ) -> EnsembleResult:
        """Generate or load a WT PoseStack ensemble via C-pre or C-post FastRelax."""
        if not isinstance(prepared, PreparedComplex):
            raise TypeError(
                f"prepared must be a PreparedComplex, got {type(prepared).__name__}."
            )
        if cache is not None and not isinstance(cache, EnsembleCache):
            raise TypeError(f"cache must be an EnsembleCache or None, got {type(cache).__name__}.")

        target_device = _coerce_device(device)
        n_blocks = len(prepared.numbering_map)
        if active_region is None:
            resolved_active = resolve_interface_active_region(
                prepared, radius_angstrom=self.config.active_region_radius_angstrom
            )
        else:
            resolved_active = _normalize_active_region(active_region, n_blocks)

        phase2_override = self._phase2_override()
        cache_key: str | None = None
        if cache is not None:
            cache_key = cache.compute_key(
                prepared, self.config.cache_config_dict(), resolved_active
            )
            cached = cache.get(cache_key, prepared, target_device)
            if cached is not None:
                cached_ps, cached_energies = cached
                return EnsembleResult(
                    pose_stack=cached_ps,
                    frame_energies=cached_energies,
                    active_region_indices=resolved_active,
                    cache_key=cache_key,
                    cache_hit=True,
                    phase2_override=phase2_override,
                )

        base_coords = torch.as_tensor(prepared.atom_array.coord, dtype=torch.float32)
        settled_1 = settle_pose_stack(
            prepared,
            base_coords,
            Phase2Config(max_min_iter=self.config.settle_max_iter),
            target_device,
        )
        n_frames = self.config.num_frames
        pose_stack = (
            settled_1.clone()
            if n_frames == 1
            else PoseStackBuilder.from_poses([settled_1] * n_frames, device=target_device)
        )

        sfxn = _score_function_for_pbt(pose_stack.packed_block_types, target_device)
        if self.config.mode == "pre" and resolved_active:
            final_ps = self._run_pre_fastrelax(
                prepared=prepared,
                settled_1=settled_1,
                pose_stack=pose_stack,
                resolved_active=resolved_active,
                sfxn=sfxn,
                target_device=target_device,
            )
        else:
            final_ps = attr.evolve(pose_stack, coords=pose_stack.coords.detach())

        eval_sfxn = (
            sfxn
            if final_ps.packed_block_types is pose_stack.packed_block_types
            else _score_function_for_pbt(final_ps.packed_block_types, target_device)
        )
        frame_energies = _evaluate_full_energies(final_ps, eval_sfxn, target_device)

        if cache is not None:
            assert cache_key is not None
            cache.put(
                cache_key,
                prepared,
                final_ps,
                frame_energies,
                metadata={
                    "protocol": self.config.protocol.value,
                    "mode": self.config.mode,
                    "fa_rep_ramp": list(self.config.fa_rep_ramp),
                },
            )

        return EnsembleResult(
            pose_stack=final_ps,
            frame_energies=frame_energies,
            active_region_indices=resolved_active,
            cache_key=cache_key,
            cache_hit=False,
            phase2_override=phase2_override,
        )


__all__ = ["TmolFastRelaxGenerator"]
