"""Chemical-block-agnostic neighborhood shell resolution and WT shell grouping."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import torch

from boundry.core.errors import ValidationError
from boundry.core.numbering import NumberingMap
from boundry.core.types import CovalentLink, MutationSet


@dataclass(frozen=True)
class ShellGroup:
    """Mutations sharing an identical neighborhood shell of chemical blocks."""

    shell_indices: frozenset[int]
    mutation_sets: tuple[MutationSet, ...]


def _validate_shell_inputs(
    heavy_coords: torch.Tensor,
    heavy_block_idx: torch.Tensor,
    radius_angstrom: float,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Normalize coordinates to [N, A_heavy, 3] and validate tensor shapes and radius."""
    if (
        isinstance(radius_angstrom, bool)
        or not isinstance(radius_angstrom, (int, float))
        or not math.isfinite(radius_angstrom)
        or radius_angstrom <= 0.0
    ):
        raise ValueError(
            f"radius_angstrom must be a finite positive number, got {radius_angstrom!r}."
        )

    if not isinstance(heavy_coords, torch.Tensor):
        raise TypeError(
            f"heavy_coords must be a torch.Tensor, got {type(heavy_coords).__name__}."
        )
    if heavy_coords.ndim == 2:
        coords = heavy_coords.unsqueeze(0)
    elif heavy_coords.ndim == 3:
        coords = heavy_coords
    else:
        raise ValueError(
            f"heavy_coords must have shape [N, A_heavy, 3] or [A_heavy, 3], got {tuple(heavy_coords.shape)}."
        )
    if coords.shape[-1] != 3:
        raise ValueError(
            f"heavy_coords last dimension must be 3, got {tuple(heavy_coords.shape)}."
        )
    if coords.shape[0] == 0:
        raise ValueError("heavy_coords must contain at least one frame (N >= 1).")

    if not coords.is_floating_point() or coords.dtype in (torch.float16, torch.bfloat16):
        coords = coords.to(dtype=torch.float32)

    if coords.numel() > 0 and not bool(torch.isfinite(coords).all().item()):
        raise ValueError("heavy_coords must contain only finite coordinates.")

    if not isinstance(heavy_block_idx, torch.Tensor):
        raise TypeError(
            f"heavy_block_idx must be a torch.Tensor, got {type(heavy_block_idx).__name__}."
        )
    if heavy_block_idx.ndim != 1:
        raise ValueError(
            f"heavy_block_idx must be 1D with shape [A_heavy], got {tuple(heavy_block_idx.shape)}."
        )
    if heavy_block_idx.shape[0] != coords.shape[1]:
        raise ValueError(
            f"heavy_block_idx length ({heavy_block_idx.shape[0]}) must match "
            f"heavy_coords atom count ({coords.shape[1]})."
        )
    if heavy_block_idx.is_floating_point() or heavy_block_idx.dtype == torch.bool:
        raise ValueError(
            f"heavy_block_idx must have an integer dtype, got {heavy_block_idx.dtype}."
        )

    block_idx = heavy_block_idx.to(device=coords.device, dtype=torch.long)
    if block_idx.numel() > 0 and bool((block_idx < 0).any().item()):
        raise ValueError("heavy_block_idx must contain only non-negative block indices.")

    return coords, block_idx, float(radius_angstrom)


def expand_glycosidic_components(
    block_indices: Iterable[int],
    covalent_links: Sequence[CovalentLink],
) -> frozenset[int]:
    """Expand block indices transitively over glycosidic CovalentLink edges only."""
    seed = frozenset(int(idx) for idx in block_indices)
    if not seed or not covalent_links:
        return seed

    adj: dict[int, list[int]] = {}
    for link in covalent_links:
        if link.link_type != "glycosidic":
            continue
        a = int(link.block_a)
        b = int(link.block_b)
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)

    if not adj:
        return seed

    visited = set(seed)
    queue: deque[int] = deque(idx for idx in seed if idx in adj)
    while queue:
        curr = queue.popleft()
        for nbr in adj[curr]:
            if nbr not in visited:
                visited.add(nbr)
                queue.append(nbr)
    return frozenset(visited)


def _resolve_shell_validated(
    coords: torch.Tensor,
    block_idx: torch.Tensor,
    target_block_indices: Sequence[int],
    radius: float,
    *,
    covalent_links: Sequence[CovalentLink] = (),
) -> frozenset[int]:
    target_set = frozenset(int(idx) for idx in target_block_indices)
    if any(idx < 0 for idx in target_set):
        raise ValueError("target_block_indices must contain only non-negative block indices.")
    if not target_set or coords.shape[1] == 0:
        return (
            expand_glycosidic_components(target_set, covalent_links)
            if covalent_links
            else target_set
        )

    target_tensor = torch.tensor(sorted(target_set), dtype=torch.long, device=coords.device)
    target_mask = torch.isin(block_idx, target_tensor)
    if not bool(target_mask.any().item()):
        return (
            expand_glycosidic_components(target_set, covalent_links)
            if covalent_links
            else target_set
        )

    target_coords = coords[:, target_mask, :]
    # Exact Euclidean distance avoids matmul cancellation at cutoff boundaries on large coords.
    dists = torch.cdist(
        target_coords,
        coords,
        compute_mode="donot_use_mm_for_euclid_dist",
    )
    in_shell_atoms = (dists <= radius).any(dim=(0, 1))
    shell_blocks = torch.unique(block_idx[in_shell_atoms]).tolist()
    shell = frozenset(shell_blocks) | target_set
    if covalent_links:
        return expand_glycosidic_components(shell, covalent_links)
    return shell


def resolve_shell(
    heavy_coords: torch.Tensor,
    heavy_block_idx: torch.Tensor,
    target_block_indices: Sequence[int],
    radius_angstrom: float = 8.0,
    *,
    covalent_links: Sequence[CovalentLink] = (),
) -> frozenset[int]:
    """Return block indices with any heavy atom within radius_angstrom across any frame."""
    coords, block_idx, radius = _validate_shell_inputs(
        heavy_coords=heavy_coords,
        heavy_block_idx=heavy_block_idx,
        radius_angstrom=radius_angstrom,
    )
    return _resolve_shell_validated(
        coords=coords,
        block_idx=block_idx,
        target_block_indices=target_block_indices,
        radius=radius,
        covalent_links=covalent_links,
    )


def group_mutations_by_shell(
    mutation_sets: Sequence[MutationSet],
    numbering_map: NumberingMap,
    heavy_coords: torch.Tensor,
    heavy_block_idx: torch.Tensor,
    radius_angstrom: float = 8.0,
    *,
    covalent_links: Sequence[CovalentLink] = (),
) -> list[ShellGroup]:
    """Group MutationSets sharing identical neighborhood shells in first-seen shell order."""
    coords, block_idx, radius = _validate_shell_inputs(
        heavy_coords=heavy_coords,
        heavy_block_idx=heavy_block_idx,
        radius_angstrom=radius_angstrom,
    )
    if block_idx.numel() > 0 and int(block_idx.max().item()) >= len(numbering_map):
        raise ValueError(
            f"heavy_block_idx contains block index {int(block_idx.max().item())} "
            f"outside NumberingMap length ({len(numbering_map)})."
        )

    if not mutation_sets:
        return []

    shell_cache: dict[frozenset[int], frozenset[int]] = {}
    grouped: dict[frozenset[int], list[MutationSet]] = {}

    for mutation_set in mutation_sets:
        if not mutation_set.mutations:
            raise ValidationError(
                "MutationSet must contain at least one mutation.",
                hint="Provide one or more mutations per MutationSet.",
            )
        target_indices = tuple(
            numbering_map.to_index(mut.residue_id) for mut in mutation_set.mutations
        )
        target_key = frozenset(target_indices)
        shell = shell_cache.get(target_key)
        if shell is None:
            shell = _resolve_shell_validated(
                coords=coords,
                block_idx=block_idx,
                target_block_indices=target_indices,
                radius=radius,
                covalent_links=covalent_links,
            )
            shell_cache[target_key] = shell
        grouped.setdefault(shell, []).append(mutation_set)

    return [
        ShellGroup(shell_indices=shell, mutation_sets=tuple(items))
        for shell, items in grouped.items()
    ]
