"""Protocol B Phase-1 ensemble generator: batched tmol Backrub MC and MALA."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from numbers import Integral
from typing import Any

import attr
import torch
from tmol.pose._pose_stack_builder import PoseStackBuilder

from boundry.core.cache import EnsembleCache
from boundry.core.prep import PreparedComplex
from boundry.ensembles.base import (
    EnsembleResult,
    TmolBackrubConfig,
    normalize_active_region,
)
from boundry.scoring.phase2 import (
    Phase2Config,
    _build_block_type_metadata,
    _coerce_device,
    _extract_ca_anchors,
    _map_pose_atoms_to_blocks,
    _pose_ca_atom_indices,
    _score_function_for_pbt,
    evaluate_pose_stack_energies,
    settle_pose_stack,
)
from boundry.scoring.restraints import CaPairRestraints
from boundry.scoring.shell import expand_glycosidic_components

_CHI_JUMP_PROB: float = 0.15
_MIN_AXIS_NORM: float = 1e-8
_EXCLUDED_CHI_NAME3S: frozenset[str] = frozenset({"GLY", "ALA", "PRO", "DPR"})
_EXCLUDED_BACKRUB_END_NAME3S: frozenset[str] = frozenset({"PRO", "DPR"})


@dataclass(frozen=True)
class BackrubSegment:
    """Contiguous intra-chain backbone segment eligible for C-alpha pivot rotation."""

    start_block: int
    end_block: int
    ca_i_atom: int
    ca_j_atom: int
    moved_atom_mask: torch.Tensor
    angle_std_rad: float


@dataclass(frozen=True)
class _ChiBondMove:
    """Rotatable intra-residue side-chain chi bond and downstream atom mask."""

    block_idx: int
    b_atom: int
    c_atom: int
    moved_atom_mask: torch.Tensor


def _validate_pose_stack_for_prepared(prepared: PreparedComplex, pose_stack: Any) -> None:
    if not isinstance(prepared, PreparedComplex):
        raise TypeError(
            f"prepared must be a PreparedComplex, got {type(prepared).__name__}."
        )
    if getattr(pose_stack, "n_poses", 0) < 1:
        raise ValueError("pose_stack must contain at least one pose (n_poses >= 1).")
    if pose_stack.max_n_blocks != len(prepared.numbering_map):
        raise ValueError(
            f"pose_stack block count ({pose_stack.max_n_blocks}) does not match "
            f"PreparedComplex block count ({len(prepared.numbering_map)})."
        )


def enumerate_backrub_segments(
    prepared: PreparedComplex,
    pose_stack: Any,
    active_region: frozenset[int],
    *,
    min_sep: int = 2,
    max_sep: int = 12,
) -> list[BackrubSegment]:
    """Enumerate valid intra-chain Backrub segments contained strictly inside ``active_region``."""
    _validate_pose_stack_for_prepared(prepared, pose_stack)
    if isinstance(min_sep, bool) or not isinstance(min_sep, Integral) or int(min_sep) < 2:
        raise ValueError(f"min_sep must be an integer >= 2, got {min_sep!r}.")
    if isinstance(max_sep, bool) or not isinstance(max_sep, Integral) or int(max_sep) < int(min_sep):
        raise ValueError(f"max_sep must be an integer >= min_sep ({min_sep}), got {max_sep!r}.")
    min_s = int(min_sep)
    max_s = int(max_sep)

    if active_region is None:
        raise TypeError("active_region must be an iterable of block indices, got NoneType.")

    n_blocks = pose_stack.max_n_blocks
    active_set = normalize_active_region(
        prepared,
        active_region,
        default_radius_angstrom=12.0,
    )
    if not active_set or n_blocks < min_s + 1:
        return []

    if pose_stack.n_poses > 1:
        bt_all = pose_stack.block_type_ind64
        off_all = pose_stack.block_coord_offset64
        if not (
            torch.equal(bt_all, bt_all[0:1].expand_as(bt_all))
            and torch.equal(off_all, off_all[0:1].expand_as(off_all))
        ):
            raise ValueError(
                "enumerate_backrub_segments requires all poses in pose_stack to share identical "
                "block_type_ind64 and block_coord_offset64."
            )

    pbt = pose_stack.packed_block_types
    bt_ind0 = pose_stack.block_type_ind64[0].detach().to(device="cpu").tolist()
    offset0 = pose_stack.block_coord_offset64[0].detach().to(device="cpu").tolist()
    chain0 = pose_stack.chain_id64[0].detach().to(device="cpu").tolist()
    max_pose_atoms = int(pose_stack.max_n_pose_atoms)
    device = pose_stack.device

    block_types_rt: list[Any | None] = [
        pbt.active_block_types[bt_idx] if bt_idx >= 0 else None for bt_idx in bt_ind0
    ]
    chains = [prepared.numbering_map.to_residue_id(k).chain for k in range(n_blocks)]
    is_eligible = [
        (k in active_set)
        and bool(prepared.is_polymer[k])
        and ((bt := block_types_rt[k]) is not None)
        and ("CA" in bt.atom_to_idx)
        for k in range(n_blocks)
    ]

    glycosidic_hosts = {
        b_idx
        for link in prepared.covalent_links
        if link.link_type == "glycosidic"
        for b_idx in (link.block_a, link.block_b)
        if 0 <= b_idx < n_blocks and bool(prepared.is_polymer[b_idx])
    }
    attached_glycan_blocks: dict[int, frozenset[int]] = {}
    for host in glycosidic_hosts:
        sugars = frozenset(
            g
            for g in expand_glycosidic_components((host,), prepared.covalent_links)
            if g != host and 0 <= g < n_blocks and not bool(prepared.is_polymer[g])
        )
        if sugars:
            attached_glycan_blocks[host] = sugars

    segments: list[BackrubSegment] = []
    for i in range(n_blocks):
        if not is_eligible[i]:
            continue
        bt_i = block_types_rt[i]
        assert bt_i is not None
        off_i = int(offset0[i])
        ca_i_atom = off_i + int(bt_i.atom_to_idx["CA"])

        # Require every block i..j in active_region so exterior blocks stay strictly untouched.
        stop_j = min(n_blocks, i + max_s + 1)
        for j in range(i + 1, stop_j):
            if (j - 1) in prepared.chain_break_after_indices:
                break
            if not is_eligible[j] or chains[j] != chains[i] or chain0[j] != chain0[i]:
                break
            if j - i < min_s:
                continue

            incomplete_interior_glycan = False
            interior_glycans: list[int] = []
            if attached_glycan_blocks:
                for k in range(i + 1, j):
                    sugars = attached_glycan_blocks.get(k)
                    if sugars is None:
                        continue
                    if not sugars.issubset(active_set):
                        incomplete_interior_glycan = True
                        break
                    interior_glycans.extend(sugars)
            if incomplete_interior_glycan:
                break

            bt_j = block_types_rt[j]
            assert bt_j is not None
            if (
                prepared.block_types[j].upper() in _EXCLUDED_BACKRUB_END_NAME3S
                or bt_j.name3 in _EXCLUDED_BACKRUB_END_NAME3S
            ):
                continue

            moved_mask = torch.zeros((max_pose_atoms,), dtype=torch.bool, device=device)
            for atom_name in ("C", "O"):
                local_idx = bt_i.atom_to_idx.get(atom_name)
                if local_idx is not None:
                    moved_mask[off_i + int(local_idx)] = True

            for k in range(i + 1, j):
                bt_k = block_types_rt[k]
                assert bt_k is not None
                off_k = int(offset0[k])
                moved_mask[off_k : off_k + bt_k.n_atoms] = True

            for g in interior_glycans:
                bt_g = block_types_rt[g]
                if bt_g is not None:
                    off_g = int(offset0[g])
                    moved_mask[off_g : off_g + bt_g.n_atoms] = True

            off_j = int(offset0[j])
            for atom_name in ("N", "H"):
                local_idx = bt_j.atom_to_idx.get(atom_name)
                if local_idx is not None:
                    moved_mask[off_j + int(local_idx)] = True

            ca_j_atom = off_j + int(bt_j.atom_to_idx["CA"])
            segments.append(
                BackrubSegment(
                    start_block=i,
                    end_block=j,
                    ca_i_atom=ca_i_atom,
                    ca_j_atom=ca_j_atom,
                    moved_atom_mask=moved_mask,
                    angle_std_rad=math.radians(11.0 / math.sqrt(j - i)),
                )
            )

    return segments


def _local_rotatable_chis(bt: Any) -> list[tuple[int, int, tuple[int, ...]]]:
    """Identify acyclic intra-block chi bonds and their downstream local atom indices."""
    adj: list[list[int]] = [[] for _ in range(bt.n_atoms)]
    for u, v in bt.bond_indices.tolist():
        adj[u].append(v)

    chi_specs: list[tuple[int, int, tuple[int, ...]]] = []
    chi_names = sorted(name for name in bt.torsion_to_uaids if name.startswith("chi"))
    for chi_name in chi_names:
        uaids = bt.torsion_to_uaids[chi_name]
        if len(uaids) < 3:
            continue
        b_uaid, c_uaid = uaids[1], uaids[2]
        if b_uaid[1] >= 0 or c_uaid[1] >= 0 or b_uaid[0] < 0 or c_uaid[0] < 0:
            continue

        b_local = int(b_uaid[0])
        c_local = int(c_uaid[0])
        visited = {c_local}
        queue = deque([c_local])
        cyclic = False
        while queue:
            cur = queue.popleft()
            for nbr in adj[cur]:
                if (cur == c_local and nbr == b_local) or (cur == b_local and nbr == c_local):
                    continue
                if nbr == b_local:
                    cyclic = True
                    break
                if nbr not in visited:
                    visited.add(nbr)
                    queue.append(nbr)
            if cyclic:
                break

        if cyclic:
            continue
        downstream = tuple(sorted(idx for idx in visited if idx != c_local))
        if downstream:
            chi_specs.append((b_local, c_local, downstream))

    return chi_specs


def _enumerate_chi_moves(
    prepared: PreparedComplex,
    pose_stack: Any,
    active_set: frozenset[int],
) -> list[_ChiBondMove]:
    """Precompute rotatable side-chain chi bond moves on active polymer residues."""
    if not active_set:
        return []

    pbt = pose_stack.packed_block_types
    bt_ind0 = pose_stack.block_type_ind64[0].detach().to(device="cpu").tolist()
    offset0 = pose_stack.block_coord_offset64[0].detach().to(device="cpu").tolist()
    max_pose_atoms = int(pose_stack.max_n_pose_atoms)
    device = pose_stack.device

    covalent_blocks = {
        b_idx
        for link in prepared.covalent_links
        for b_idx in (link.block_a, link.block_b)
    }

    chi_cache: dict[int, list[tuple[int, int, tuple[int, ...]]]] = {}
    moves: list[_ChiBondMove] = []
    for b_idx in sorted(active_set):
        if not bool(prepared.is_polymer[b_idx]) or b_idx in covalent_blocks:
            continue
        if prepared.block_types[b_idx].upper() in _EXCLUDED_CHI_NAME3S:
            continue
        bt_idx = int(bt_ind0[b_idx])
        if bt_idx < 0:
            continue
        bt = pbt.active_block_types[bt_idx]
        if bt.name3 in _EXCLUDED_CHI_NAME3S or "CA" not in bt.atom_to_idx:
            continue

        if bt_idx not in chi_cache:
            chi_cache[bt_idx] = _local_rotatable_chis(bt)

        off_b = int(offset0[b_idx])
        for b_local, c_local, downstream in chi_cache[bt_idx]:
            mask = torch.zeros((max_pose_atoms,), dtype=torch.bool, device=device)
            down_idx = torch.tensor(
                [off_b + idx for idx in downstream], dtype=torch.long, device=device
            )
            mask[down_idx] = True
            moves.append(
                _ChiBondMove(
                    block_idx=b_idx,
                    b_atom=off_b + b_local,
                    c_atom=off_b + c_local,
                    moved_atom_mask=mask,
                )
            )
    return moves


def _broadcast_vec3(vec: torch.Tensor, n_poses: int, name: str, device: torch.device) -> torch.Tensor:
    if not isinstance(vec, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(vec).__name__}.")
    t = vec.to(device=device)
    if t.ndim == 1:
        if t.shape != (3,):
            raise ValueError(f"{name} must have shape [3] or [{n_poses}, 3], got {tuple(vec.shape)}.")
        return t.unsqueeze(0).expand(n_poses, 3)
    if t.ndim == 2 and t.shape[1] == 3:
        if t.shape[0] == 1 and n_poses > 1:
            return t.expand(n_poses, 3)
        if t.shape[0] == n_poses:
            return t
    raise ValueError(f"{name} must have shape [3] or [{n_poses}, 3], got {tuple(vec.shape)}.")


def _broadcast_angles(
    angles_rad: torch.Tensor, n_poses: int, device: torch.device
) -> torch.Tensor:
    if not isinstance(angles_rad, torch.Tensor):
        raise TypeError(f"angles_rad must be a torch.Tensor, got {type(angles_rad).__name__}.")
    t = angles_rad.to(device=device)
    if t.ndim == 0:
        return t.view(1).expand(n_poses)
    if t.ndim == 1:
        if t.shape[0] == 1 and n_poses > 1:
            return t.expand(n_poses)
        if t.shape[0] == n_poses:
            return t
    if t.ndim == 2 and t.shape == (n_poses, 1):
        return t.squeeze(-1)
    raise ValueError(f"angles_rad must have shape [] or [{n_poses}], got {tuple(angles_rad.shape)}.")


def _broadcast_atom_mask(
    atom_mask: torch.Tensor, n_poses: int, n_atoms: int, device: torch.device
) -> torch.Tensor:
    if not isinstance(atom_mask, torch.Tensor):
        raise TypeError(f"atom_mask must be a torch.Tensor, got {type(atom_mask).__name__}.")
    t = atom_mask.to(device=device, dtype=torch.bool)
    if t.ndim == 1:
        if t.shape != (n_atoms,):
            raise ValueError(
                f"atom_mask must have shape [{n_atoms}] or [{n_poses}, {n_atoms}], got {tuple(atom_mask.shape)}."
            )
        return t.unsqueeze(0).expand(n_poses, n_atoms)
    if t.ndim == 2 and t.shape[1] == n_atoms:
        if t.shape[0] == 1 and n_poses > 1:
            return t.expand(n_poses, n_atoms)
        if t.shape[0] == n_poses:
            return t
    raise ValueError(
        f"atom_mask must have shape [{n_atoms}] or [{n_poses}, {n_atoms}], got {tuple(atom_mask.shape)}."
    )


def rotate_around_axes(
    coords: torch.Tensor,
    origins: torch.Tensor,
    axes: torch.Tensor,
    angles_rad: torch.Tensor,
    atom_mask: torch.Tensor,
) -> torch.Tensor:
    """Apply batched Rodrigues rigid-body rotation strictly to ``atom_mask`` atoms."""
    if not isinstance(coords, torch.Tensor):
        raise TypeError(f"coords must be a torch.Tensor, got {type(coords).__name__}.")
    if coords.ndim not in (2, 3) or coords.shape[-1] != 3:
        raise ValueError(
            f"coords must have shape [A, 3] or [N, A, 3], got {tuple(coords.shape)}."
        )
    if not coords.is_floating_point():
        raise ValueError(f"coords must have a floating-point dtype, got {coords.dtype}.")

    was_2d = coords.ndim == 2
    coords_3d = coords.unsqueeze(0) if was_2d else coords
    n_poses, n_atoms, _ = coords_3d.shape
    device = coords_3d.device

    origins_2d = _broadcast_vec3(origins, n_poses, "origins", device)
    axes_2d = _broadcast_vec3(axes, n_poses, "axes", device)
    angles_1d = _broadcast_angles(angles_rad, n_poses, device)
    mask_2d = _broadcast_atom_mask(atom_mask, n_poses, n_atoms, device)

    calc_dtype = (
        torch.float32
        if coords_3d.dtype in (torch.float16, torch.bfloat16, torch.float32)
        else coords_3d.dtype
    )
    coords_c = coords_3d if coords_3d.dtype == calc_dtype else coords_3d.to(dtype=calc_dtype)
    origins_c = origins_2d.to(dtype=calc_dtype)
    axes_c = axes_2d.to(dtype=calc_dtype)
    angles_c = angles_1d.to(dtype=calc_dtype)

    norms = torch.linalg.vector_norm(axes_c, dim=-1, keepdim=True)
    valid_axis = norms.squeeze(-1) >= _MIN_AXIS_NORM
    unit_axes = torch.where(
        valid_axis.unsqueeze(-1),
        axes_c / norms.clamp_min(_MIN_AXIS_NORM),
        torch.zeros_like(axes_c),
    )
    safe_angles = torch.where(valid_axis, angles_c, torch.zeros_like(angles_c))
    cos_t = torch.cos(safe_angles).view(n_poses, 1, 1)
    sin_t = torch.sin(safe_angles).view(n_poses, 1, 1)

    v = coords_c - origins_c.unsqueeze(1)
    k = unit_axes.unsqueeze(1)
    k_cross_v = torch.linalg.cross(k.expand_as(v), v, dim=-1)
    k_dot_v = (k * v).sum(dim=-1, keepdim=True)
    v_rot = v * cos_t + k_cross_v * sin_t + k * (k_dot_v * (1.0 - cos_t))
    rotated = v_rot + origins_c.unsqueeze(1)
    if rotated.dtype != coords_3d.dtype:
        rotated = rotated.to(dtype=coords_3d.dtype)

    effective_mask = mask_2d & valid_axis.unsqueeze(-1) & (safe_angles != 0.0).unsqueeze(-1)
    result = torch.where(effective_mask.unsqueeze(-1), rotated, coords_3d)
    return result.squeeze(0) if was_2d else result


def _disable_cpu_pair_shards(wpsm: Any) -> Any:
    if hasattr(wpsm, "_cpu_pair_shards"):
        wpsm._cpu_pair_shards = 0
    return wpsm


def _eval_mala_energy_and_grad(
    coords: torch.Tensor,
    wpsm: Any,
    restraints: CaPairRestraints,
    frame_indices: torch.Tensor,
    ca_atom_indices_2d: torch.Tensor,
    active_coord_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    x = coords.detach().requires_grad_(True)
    energies = wpsm(x)
    if restraints.num_pairs > 0 and restraints.weight != 0.0:
        energies = energies + restraints(
            x,
            frame_indices=frame_indices,
            ca_atom_indices=ca_atom_indices_2d,
            validate=False,
        )
    (grad_x,) = torch.autograd.grad(energies.sum(), x, allow_unused=True)
    if grad_x is None:
        grad_masked = torch.zeros_like(x)
    else:
        grad_masked = torch.where(
            active_coord_mask.unsqueeze(-1),
            grad_x.detach(),
            torch.zeros_like(grad_x),
        )
    return energies.detach(), grad_masked


class TmolBackrubGenerator:
    """Protocol B Phase-1 conformational ensemble generator (tmol Backrub MC / MALA)."""

    def __init__(self, config: TmolBackrubConfig | None = None) -> None:
        if config is None:
            config = TmolBackrubConfig()
        if not isinstance(config, TmolBackrubConfig):
            raise TypeError(
                f"config must be a TmolBackrubConfig, got {type(config).__name__}."
            )
        self.config = config

    def _run_mc(
        self,
        *,
        pose_stack: Any,
        prepared: PreparedComplex,
        resolved_active: frozenset[int],
        active_coord_mask: torch.Tensor,
        sfxn: Any,
        effective_steps: int,
    ) -> torch.Tensor:
        current_coords = pose_stack.coords.detach().clone()
        if effective_steps <= 0 or not bool(active_coord_mask.any().item()):
            return current_coords

        segments = enumerate_backrub_segments(
            prepared,
            pose_stack,
            resolved_active,
            min_sep=self.config.min_segment_sep,
            max_sep=self.config.max_segment_sep,
        )
        chi_moves = _enumerate_chi_moves(prepared, pose_stack, resolved_active)
        n_segs = len(segments) if self.config.backrub_prob > 0.0 else 0
        n_chis = len(chi_moves) if self.config.backrub_prob < 1.0 else 0
        if n_segs == 0 and n_chis == 0:
            return current_coords

        device = pose_stack.device
        n_frames = pose_stack.n_poses
        pose_rows = torch.arange(n_frames, dtype=torch.long, device=device)

        if n_segs > 0:
            seg_ca_i = torch.tensor([s.ca_i_atom for s in segments], dtype=torch.long, device=device)
            seg_ca_j = torch.tensor([s.ca_j_atom for s in segments], dtype=torch.long, device=device)
            seg_masks = torch.stack([s.moved_atom_mask for s in segments], dim=0)
            seg_stds = torch.tensor(
                [s.angle_std_rad for s in segments], dtype=torch.float32, device=device
            )
        if n_chis > 0:
            chi_b = torch.tensor([c.b_atom for c in chi_moves], dtype=torch.long, device=device)
            chi_c = torch.tensor([c.c_atom for c in chi_moves], dtype=torch.long, device=device)
            chi_masks = torch.stack([c.moved_atom_mask for c in chi_moves], dim=0)

        wpsm = _disable_cpu_pair_shards(
            sfxn.render_whole_pose_scoring_module(
                pose_stack,
                cuda_graph=False,
                movable_blocks=active_coord_mask,
                include_frozen_energy=False,
            )
        )
        gen = torch.Generator(device=device).manual_seed(int(self.config.seed))

        with torch.no_grad():
            e_curr = wpsm(current_coords).detach()
            for _ in range(effective_steps):
                if n_segs > 0 and n_chis > 0:
                    do_backrub = (
                        torch.rand((n_frames,), generator=gen, device=device)
                        < self.config.backrub_prob
                    )
                elif n_segs > 0:
                    do_backrub = torch.ones((n_frames,), dtype=torch.bool, device=device)
                else:
                    do_backrub = torch.zeros((n_frames,), dtype=torch.bool, device=device)

                if n_segs > 0:
                    seg_idx = torch.randint(0, n_segs, (n_frames,), generator=gen, device=device)
                    br_origins = current_coords[pose_rows, seg_ca_i[seg_idx]]
                    br_axes = current_coords[pose_rows, seg_ca_j[seg_idx]] - br_origins
                    br_angles = (
                        torch.randn(
                            (n_frames,), generator=gen, device=device, dtype=torch.float32
                        )
                        * seg_stds[seg_idx]
                    )
                    br_masks = seg_masks[seg_idx]

                if n_chis > 0:
                    chi_idx = torch.randint(0, n_chis, (n_frames,), generator=gen, device=device)
                    chi_origins = current_coords[pose_rows, chi_b[chi_idx]]
                    chi_axes = current_coords[pose_rows, chi_c[chi_idx]] - chi_origins
                    chi_masks_sel = chi_masks[chi_idx]
                    if self.config.chi_kick_sigma_rad == 0.0:
                        chi_angles = torch.zeros(
                            (n_frames,), device=device, dtype=torch.float32
                        )
                    else:
                        is_jump = (
                            torch.rand((n_frames,), generator=gen, device=device)
                            < _CHI_JUMP_PROB
                        )
                        gauss = (
                            torch.randn(
                                (n_frames,), generator=gen, device=device, dtype=torch.float32
                            )
                            * self.config.chi_kick_sigma_rad
                        )
                        jump = (
                            torch.rand(
                                (n_frames,), generator=gen, device=device, dtype=torch.float32
                            )
                            * 2.0
                            - 1.0
                        ) * math.pi
                        chi_angles = torch.where(is_jump, jump, gauss)

                if n_segs > 0 and n_chis > 0:
                    origins = torch.where(do_backrub.unsqueeze(-1), br_origins, chi_origins)
                    axes = torch.where(do_backrub.unsqueeze(-1), br_axes, chi_axes)
                    angles = torch.where(do_backrub, br_angles, chi_angles)
                    atom_mask = torch.where(do_backrub.unsqueeze(-1), br_masks, chi_masks_sel)
                elif n_segs > 0:
                    origins, axes, angles, atom_mask = br_origins, br_axes, br_angles, br_masks
                else:
                    origins, axes, angles, atom_mask = (
                        chi_origins,
                        chi_axes,
                        chi_angles,
                        chi_masks_sel,
                    )

                atom_mask = atom_mask & active_coord_mask
                proposed = rotate_around_axes(current_coords, origins, axes, angles, atom_mask)

                e_prop = wpsm(proposed).detach()
                delta_e = e_prop - e_curr
                u_acc = torch.rand(
                    (n_frames,), generator=gen, device=device, dtype=delta_e.dtype
                )
                accept = torch.isfinite(e_prop) & (
                    (delta_e <= 0.0)
                    | (u_acc < torch.exp((-delta_e / self.config.kbt).clamp(max=0.0)))
                )
                current_coords = torch.where(accept[:, None, None], proposed, current_coords)
                e_curr = torch.where(accept, e_prop, e_curr)

        return current_coords

    def _run_mala(
        self,
        *,
        pose_stack: Any,
        settled_1: Any,
        prepared: PreparedComplex,
        resolved_active: frozenset[int],
        active_coord_mask: torch.Tensor,
        bt_meta: Any,
        sfxn: Any,
        effective_steps: int,
    ) -> torch.Tensor:
        current_coords = pose_stack.coords.detach().clone()
        if effective_steps <= 0 or not bool(active_coord_mask.any().item()):
            return current_coords

        device = pose_stack.device
        n_frames = pose_stack.n_poses

        wpsm = _disable_cpu_pair_shards(
            sfxn.render_whole_pose_scoring_module(
                pose_stack,
                cuda_graph=False,
                movable_blocks=active_coord_mask,
                include_frozen_energy=False,
            )
        )

        ca_block_indices, wt_ca_atom_indices = _extract_ca_anchors(
            settled_1, prepared, bt_meta
        )
        restraints = CaPairRestraints.from_reference_coords(
            ref_coords=settled_1.coords,
            ca_atom_indices=wt_ca_atom_indices,
            ca_block_indices=ca_block_indices,
            shell_indices=resolved_active,
        )
        frame_indices = torch.zeros((n_frames,), dtype=torch.long, device=device)
        ca_atom_indices_2d = _pose_ca_atom_indices(pose_stack, ca_block_indices, bt_meta)

        tau = float(self.config.mala_step_size)
        kbt = float(self.config.kbt)
        sigma = math.sqrt(2.0 * tau * kbt)
        denom = 4.0 * tau * kbt
        active_3d = active_coord_mask.unsqueeze(-1)
        gen = torch.Generator(device=device).manual_seed(int(self.config.seed))

        e_curr, g_curr = _eval_mala_energy_and_grad(
            current_coords, wpsm, restraints, frame_indices, ca_atom_indices_2d, active_coord_mask
        )

        for _ in range(effective_steps):
            xi = torch.randn(
                current_coords.shape,
                generator=gen,
                device=device,
                dtype=current_coords.dtype,
            )
            xi = torch.where(active_3d, xi, torch.zeros_like(xi))
            mean_fwd = current_coords - tau * g_curr
            proposed = torch.where(active_3d, mean_fwd + sigma * xi, current_coords)
            prop_finite = torch.isfinite(proposed).all(dim=(-2, -1))
            safe_proposed = torch.where(prop_finite[:, None, None], proposed, current_coords)

            e_prop, g_prop = _eval_mala_energy_and_grad(
                safe_proposed, wpsm, restraints, frame_indices, ca_atom_indices_2d, active_coord_mask
            )

            with torch.no_grad():
                fwd_diff = torch.where(active_3d, safe_proposed - mean_fwd, 0.0).to(torch.float64)
                mean_rev = safe_proposed - tau * g_prop
                rev_diff = torch.where(active_3d, current_coords - mean_rev, 0.0).to(torch.float64)
                log_q_fwd = -(fwd_diff * fwd_diff).sum(dim=(-2, -1)) / denom
                log_q_rev = -(rev_diff * rev_diff).sum(dim=(-2, -1)) / denom
                log_alpha = (
                    -(e_prop.to(torch.float64) - e_curr.to(torch.float64)) / kbt
                    + (log_q_rev - log_q_fwd)
                )
                valid_prop = (
                    prop_finite
                    & torch.isfinite(e_prop)
                    & torch.isfinite(g_prop.reshape(n_frames, -1)).all(dim=-1)
                    & torch.isfinite(log_alpha)
                )
                u_acc = (
                    torch.rand((n_frames,), generator=gen, device=device, dtype=torch.float64)
                    .clamp_min(1e-30)
                )
                accept = valid_prop & (
                    (log_alpha >= 0.0) | (torch.log(u_acc) < log_alpha)
                )
                current_coords = torch.where(accept[:, None, None], safe_proposed, current_coords)
                e_curr = torch.where(accept, e_prop, e_curr)
                g_curr = torch.where(accept[:, None, None], g_prop, g_curr)

        return current_coords

    def generate(
        self,
        prepared: PreparedComplex,
        device: torch.device,
        *,
        active_region: frozenset[int] | None = None,
        cache: EnsembleCache | None = None,
    ) -> EnsembleResult:
        """Generate or load a WT PoseStack ensemble via batched Backrub MC or MALA."""
        if not isinstance(prepared, PreparedComplex):
            raise TypeError(
                f"prepared must be a PreparedComplex, got {type(prepared).__name__}."
            )
        if cache is not None and not isinstance(cache, EnsembleCache):
            raise TypeError(f"cache must be an EnsembleCache or None, got {type(cache).__name__}.")

        target_device = _coerce_device(device)
        n_blocks = len(prepared.numbering_map)
        resolved_active = normalize_active_region(
            prepared,
            active_region,
            default_radius_angstrom=self.config.active_region_radius_angstrom,
        )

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
                    phase2_override={},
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

        pbt = pose_stack.packed_block_types
        sfxn = _score_function_for_pbt(pbt, target_device)
        bt_meta = _build_block_type_metadata(pbt, target_device)
        atom_block_idx, _ = _map_pose_atoms_to_blocks(pose_stack, bt_meta)
        real_atom_mask = atom_block_idx >= 0
        active_block_mask = torch.zeros((n_blocks,), dtype=torch.bool, device=target_device)
        if resolved_active:
            active_block_mask[sorted(resolved_active)] = True
        active_coord_mask = real_atom_mask & active_block_mask[atom_block_idx.clamp_min(0)]

        effective_steps = (
            self.config.num_steps
            if self.config.num_steps is not None
            else len(resolved_active) * self.config.steps_per_active_residue
        )

        if self.config.sampler == "mc":
            final_coords = self._run_mc(
                pose_stack=pose_stack,
                prepared=prepared,
                resolved_active=resolved_active,
                active_coord_mask=active_coord_mask,
                sfxn=sfxn,
                effective_steps=effective_steps,
            )
        else:
            final_coords = self._run_mala(
                pose_stack=pose_stack,
                settled_1=settled_1,
                prepared=prepared,
                resolved_active=resolved_active,
                active_coord_mask=active_coord_mask,
                bt_meta=bt_meta,
                sfxn=sfxn,
                effective_steps=effective_steps,
            )

        final_ps = attr.evolve(pose_stack, coords=final_coords.detach())
        frame_energies = evaluate_pose_stack_energies(final_ps, target_device, sfxn=sfxn)

        if cache is not None:
            assert cache_key is not None
            cache.put(
                cache_key,
                prepared,
                final_ps,
                frame_energies,
                metadata={
                    "protocol": self.config.protocol.value,
                    "sampler": self.config.sampler,
                    "effective_steps": effective_steps,
                },
            )

        return EnsembleResult(
            pose_stack=final_ps,
            frame_energies=frame_energies,
            active_region_indices=resolved_active,
            cache_key=cache_key,
            cache_hit=False,
            phase2_override={},
        )


__all__ = [
    "BackrubSegment",
    "TmolBackrubGenerator",
    "enumerate_backrub_segments",
    "rotate_around_axes",
]
