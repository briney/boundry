"""SE(3)-invariant pairwise C-alpha harmonic distance restraints with PyTorch autograd."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from numbers import Integral

import torch

_DIST_EPS: float = 1e-12


def _validate_scalar(value: float, name: str, *, allow_zero: bool = False) -> float:
    """Validate that a restraint hyperparameter is a finite real scalar."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    if allow_zero:
        if value < 0.0:
            raise ValueError(f"{name} must be non-negative, got {value!r}.")
    elif value <= 0.0:
        raise ValueError(f"{name} must be positive, got {value!r}.")
    return float(value)


def _normalize_coords(
    coords: torch.Tensor,
    name: str,
    *,
    promote_half: bool,
) -> torch.Tensor:
    """Validate coordinate rank/last-dim/floating dtype and normalize [A, 3] to [1, A, 3]."""
    if not isinstance(coords, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(coords).__name__}.")
    if coords.ndim == 2:
        norm = coords.unsqueeze(0)
    elif coords.ndim == 3:
        norm = coords
    else:
        raise ValueError(
            f"{name} must have shape [B, A, 3] or [A, 3], got {tuple(coords.shape)}."
        )
    if norm.shape[-1] != 3:
        raise ValueError(f"{name} last dimension must be 3, got {tuple(coords.shape)}.")
    if not norm.is_floating_point():
        raise ValueError(f"{name} must have a floating-point dtype, got {norm.dtype}.")
    if promote_half and norm.dtype in (torch.float16, torch.bfloat16):
        norm = norm.to(dtype=torch.float32)
    return norm


def _validate_index_tensor(
    tensor: torch.Tensor,
    name: str,
    *,
    allowed_ndims: tuple[int, ...] = (1,),
) -> None:
    """Validate that an index tensor has integer dtype and expected rank."""
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}.")
    if tensor.ndim not in allowed_ndims:
        raise ValueError(
            f"{name} must have rank in {allowed_ndims}, got shape {tuple(tensor.shape)}."
        )
    if tensor.is_floating_point() or tensor.is_complex() or tensor.dtype == torch.bool:
        raise ValueError(f"{name} must have an integer dtype, got {tensor.dtype}.")


def _validate_bounds(
    tensor: torch.Tensor,
    name: str,
    *,
    min_val: int = 0,
    max_exclusive: int | None = None,
) -> None:
    """Validate integer index bounds with at most one tensor reduction."""
    if tensor.numel() == 0:
        return
    out_of_bounds = tensor < min_val
    if max_exclusive is not None:
        out_of_bounds = out_of_bounds | (tensor >= max_exclusive)
    if bool(out_of_bounds.any().item()):
        bound_desc = f">= {min_val}" if max_exclusive is None else f"in [{min_val}, {max_exclusive})"
        raise ValueError(f"{name} contains indices outside valid range {bound_desc}.")


@dataclass(frozen=True)
class CaPairRestraints:
    """SE(3)-invariant pairwise C-alpha harmonic restraints anchored per reference frame."""

    pair_ca_i: torch.Tensor
    pair_ca_j: torch.Tensor
    pair_atom_i: torch.Tensor
    pair_atom_j: torch.Tensor
    ca_atom_indices: torch.Tensor
    ca_block_indices: torch.Tensor
    ref_dists: torch.Tensor
    shell_indices: frozenset[int]
    max_distance: float = 9.0
    coord_dev: float = 0.5
    weight: float = 1.0
    _max_pair_atom_idx: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        max_idx = -1
        if self.pair_atom_i.numel() > 0:
            max_idx = max(
                int(self.pair_atom_i.max().item()),
                int(self.pair_atom_j.max().item()),
            )
        object.__setattr__(self, "_max_pair_atom_idx", max_idx)

    @property
    def num_pairs(self) -> int:
        """Number of restrained upper-triangle C-alpha pairs."""
        return int(self.ref_dists.shape[1])

    @property
    def num_frames(self) -> int:
        """Number of reference frames cached in ref_dists."""
        return int(self.ref_dists.shape[0])

    @property
    def num_ca(self) -> int:
        """Total number of indexed C-alpha positions per pose."""
        return int(self.ca_atom_indices.shape[0])

    @property
    def device(self) -> torch.device:
        """Device holding the restraint tensors."""
        return self.ref_dists.device

    @property
    def dtype(self) -> torch.dtype:
        """Floating-point dtype of cached reference distances."""
        return self.ref_dists.dtype

    @property
    def pair_block_i(self) -> torch.Tensor:
        """Block index of the first C-alpha in each restrained pair."""
        return self.ca_block_indices[self.pair_ca_i]

    @property
    def pair_block_j(self) -> torch.Tensor:
        """Block index of the second C-alpha in each restrained pair."""
        return self.ca_block_indices[self.pair_ca_j]

    def to(self, device: str | torch.device) -> CaPairRestraints:
        """Return a copy of these restraints on the target device."""
        target = torch.device(device)
        if target == self.device:
            return self
        return CaPairRestraints(
            pair_ca_i=self.pair_ca_i.to(device=target),
            pair_ca_j=self.pair_ca_j.to(device=target),
            pair_atom_i=self.pair_atom_i.to(device=target),
            pair_atom_j=self.pair_atom_j.to(device=target),
            ca_atom_indices=self.ca_atom_indices.to(device=target),
            ca_block_indices=self.ca_block_indices.to(device=target),
            ref_dists=self.ref_dists.to(device=target),
            shell_indices=self.shell_indices,
            max_distance=self.max_distance,
            coord_dev=self.coord_dev,
            weight=self.weight,
        )

    @classmethod
    def from_reference_coords(
        cls,
        ref_coords: torch.Tensor,
        ca_atom_indices: torch.Tensor,
        ca_block_indices: torch.Tensor,
        shell_indices: frozenset[int],
        max_distance: float = 9.0,
        coord_dev: float = 0.5,
        weight: float = 1.0,
    ) -> CaPairRestraints:
        """Build restraints for unique (i < j) C-alpha pairs touching shell_indices within max_distance."""
        max_dist = _validate_scalar(max_distance, "max_distance", allow_zero=False)
        dev = _validate_scalar(coord_dev, "coord_dev", allow_zero=False)
        wt = _validate_scalar(weight, "weight", allow_zero=True)

        ref = _normalize_coords(ref_coords, "ref_coords", promote_half=True)
        n_frames, n_atoms, _ = ref.shape
        if n_frames == 0:
            raise ValueError("ref_coords must contain at least one frame (N >= 1).")
        if ref.numel() > 0 and not bool(torch.isfinite(ref).all().item()):
            raise ValueError("ref_coords must contain only finite coordinates.")

        _validate_index_tensor(ca_atom_indices, "ca_atom_indices", allowed_ndims=(1,))
        _validate_index_tensor(ca_block_indices, "ca_block_indices", allowed_ndims=(1,))
        if ca_block_indices.shape[0] != ca_atom_indices.shape[0]:
            raise ValueError(
                f"ca_block_indices length ({ca_block_indices.shape[0]}) must match "
                f"ca_atom_indices length ({ca_atom_indices.shape[0]})."
            )

        if not isinstance(shell_indices, Iterable) or isinstance(shell_indices, (str, bytes)):
            raise TypeError(
                f"shell_indices must be a collection of non-negative ints, got {type(shell_indices).__name__}."
            )
        validated_shell: list[int] = []
        for idx in shell_indices:
            if isinstance(idx, bool) or not isinstance(idx, Integral) or int(idx) < 0:
                raise ValueError(
                    f"shell_indices must contain only non-negative integers, got {idx!r}."
                )
            validated_shell.append(int(idx))
        shell_set = frozenset(validated_shell)

        ca_atom_idx = ca_atom_indices.to(device=ref.device, dtype=torch.long)
        ca_block_idx = ca_block_indices.to(device=ref.device, dtype=torch.long)
        _validate_bounds(ca_atom_idx, "ca_atom_indices", min_val=0, max_exclusive=n_atoms)
        _validate_bounds(ca_block_idx, "ca_block_indices", min_val=0)

        n_ca = ca_atom_idx.shape[0]
        with torch.no_grad():
            if n_ca < 2 or not shell_set:
                pair_ca_i = torch.empty((0,), dtype=torch.long, device=ref.device)
                pair_ca_j = torch.empty((0,), dtype=torch.long, device=ref.device)
            else:
                shell_tensor = torch.tensor(sorted(shell_set), dtype=torch.long, device=ref.device)
                in_shell = torch.isin(ca_block_idx, shell_tensor)
                shell_ca_pos = torch.nonzero(in_shell, as_tuple=False).squeeze(-1)

                if shell_ca_pos.numel() == 0:
                    pair_ca_i = torch.empty((0,), dtype=torch.long, device=ref.device)
                    pair_ca_j = torch.empty((0,), dtype=torch.long, device=ref.device)
                else:
                    ca_coords = ref[:, ca_atom_idx, :].detach()
                    # Exact Euclidean cdist avoids matmul cancellation at the 9.0 A cutoff.
                    dists = torch.cdist(
                        ca_coords[:, shell_ca_pos, :],
                        ca_coords,
                        compute_mode="donot_use_mm_for_euclid_dist",
                    )
                    within = (dists <= max_dist).any(dim=0)
                    row_idx, col_idx = torch.nonzero(within, as_tuple=True)
                    cand_i = shell_ca_pos[row_idx]
                    lo = torch.minimum(cand_i, col_idx)
                    hi = torch.maximum(cand_i, col_idx)
                    off_diag = lo < hi
                    lo = lo[off_diag]
                    hi = hi[off_diag]
                    if lo.numel() == 0:
                        pair_ca_i = torch.empty((0,), dtype=torch.long, device=ref.device)
                        pair_ca_j = torch.empty((0,), dtype=torch.long, device=ref.device)
                    else:
                        unique_pairs = torch.unique(torch.stack((lo, hi), dim=1), dim=0)
                        pair_ca_i = unique_pairs[:, 0]
                        pair_ca_j = unique_pairs[:, 1]

            pair_atom_i = ca_atom_idx[pair_ca_i]
            pair_atom_j = ca_atom_idx[pair_ca_j]

            if pair_ca_i.numel() == 0:
                ref_dists = torch.empty((n_frames, 0), dtype=ref.dtype, device=ref.device)
            else:
                ca_coords = ref[:, ca_atom_idx, :].detach()
                delta = ca_coords[:, pair_ca_i, :] - ca_coords[:, pair_ca_j, :]
                # Match the smoothed sqrt formula used in __call__ so exact ref_coords evaluate to 0.0.
                ref_dists = torch.sqrt((delta * delta).sum(dim=-1) + _DIST_EPS)

        return cls(
            pair_ca_i=pair_ca_i,
            pair_ca_j=pair_ca_j,
            pair_atom_i=pair_atom_i,
            pair_atom_j=pair_atom_j,
            ca_atom_indices=ca_atom_idx,
            ca_block_indices=ca_block_idx,
            ref_dists=ref_dists,
            shell_indices=shell_set,
            max_distance=max_dist,
            coord_dev=dev,
            weight=wt,
        )

    def validate_call_inputs(
        self,
        coords: torch.Tensor,
        frame_indices: torch.Tensor | None = None,
        ca_atom_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Validate coordinate and optional frame/C-alpha index tensors."""
        coords_3d = _normalize_coords(coords, "coords", promote_half=False)
        batch_size, num_atoms, _ = coords_3d.shape

        if frame_indices is None:
            if batch_size != self.num_frames:
                raise ValueError(
                    f"When frame_indices is None, coords batch size ({batch_size}) "
                    f"must equal num_frames ({self.num_frames})."
                )
            frame_idx: torch.Tensor | None = None
        else:
            _validate_index_tensor(frame_indices, "frame_indices", allowed_ndims=(1,))
            if frame_indices.shape[0] != batch_size:
                raise ValueError(
                    f"frame_indices length ({frame_indices.shape[0]}) must match "
                    f"coords batch size ({batch_size})."
                )
            frame_idx = frame_indices.to(device=coords_3d.device, dtype=torch.long)
            _validate_bounds(frame_idx, "frame_indices", min_val=0, max_exclusive=self.num_frames)

        ca_idx: torch.Tensor | None = None
        if ca_atom_indices is None:
            if self.num_pairs > 0 and self._max_pair_atom_idx >= num_atoms:
                raise ValueError(
                    f"coords atom count ({num_atoms}) is smaller than max restrained "
                    f"C-alpha atom index ({self._max_pair_atom_idx})."
                )
        else:
            _validate_index_tensor(ca_atom_indices, "ca_atom_indices", allowed_ndims=(1, 2))
            if ca_atom_indices.ndim == 1:
                if ca_atom_indices.shape[0] != self.num_ca:
                    raise ValueError(
                        f"1D ca_atom_indices length ({ca_atom_indices.shape[0]}) must match "
                        f"num_ca ({self.num_ca})."
                    )
            elif ca_atom_indices.shape != (batch_size, self.num_ca):
                raise ValueError(
                    f"2D ca_atom_indices shape {tuple(ca_atom_indices.shape)} must match "
                    f"({batch_size}, {self.num_ca})."
                )
            ca_idx = ca_atom_indices.to(device=coords_3d.device, dtype=torch.long)
            _validate_bounds(ca_idx, "ca_atom_indices", min_val=0, max_exclusive=num_atoms)

        return coords_3d, frame_idx, ca_idx

    def __call__(
        self,
        coords: torch.Tensor,
        frame_indices: torch.Tensor | None = None,
        ca_atom_indices: torch.Tensor | None = None,
        *,
        validate: bool = True,
    ) -> torch.Tensor:
        """Compute per-pose C-alpha restraint energies [B] anchored to reference frames."""
        if validate:
            coords_3d, frame_idx, ca_idx = self.validate_call_inputs(
                coords,
                frame_indices=frame_indices,
                ca_atom_indices=ca_atom_indices,
            )
        else:
            coords_3d = coords.unsqueeze(0) if coords.ndim == 2 else coords
            frame_idx = (
                None
                if frame_indices is None
                else frame_indices.to(device=coords_3d.device, dtype=torch.long)
            )
            ca_idx = (
                None
                if ca_atom_indices is None
                else ca_atom_indices.to(device=coords_3d.device, dtype=torch.long)
            )
        batch_size = coords_3d.shape[0]

        if self.num_pairs == 0:
            # Slice empty atom axis so zero output stays on coords' device/dtype and grad graph.
            return (coords_3d[:, :0, :] * 0.0).sum(dim=(-2, -1))

        calc_dtype = (
            torch.float32
            if coords_3d.dtype in (torch.float16, torch.bfloat16)
            else coords_3d.dtype
        )
        coords_calc = coords_3d if coords_3d.dtype == calc_dtype else coords_3d.to(dtype=calc_dtype)

        if ca_idx is None:
            pair_i = self.pair_atom_i.to(device=coords_calc.device)
            pair_j = self.pair_atom_j.to(device=coords_calc.device)
        else:
            pair_ca_i = self.pair_ca_i.to(device=coords_calc.device)
            pair_ca_j = self.pair_ca_j.to(device=coords_calc.device)
            if ca_idx.ndim == 1:
                pair_i = ca_idx[pair_ca_i]
                pair_j = ca_idx[pair_ca_j]
            else:
                pair_i = ca_idx[:, pair_ca_i]
                pair_j = ca_idx[:, pair_ca_j]

        if pair_i.ndim == 1:
            pos_i = coords_calc[:, pair_i, :]
            pos_j = coords_calc[:, pair_j, :]
        else:
            batch_idx = torch.arange(
                batch_size, device=coords_calc.device, dtype=torch.long
            ).unsqueeze(1)
            pos_i = coords_calc[batch_idx, pair_i]
            pos_j = coords_calc[batch_idx, pair_j]

        delta = pos_i - pos_j
        dist = torch.sqrt((delta * delta).sum(dim=-1) + _DIST_EPS)
        ref_dists = self.ref_dists.to(device=coords_calc.device, dtype=calc_dtype)
        target_dists = ref_dists if frame_idx is None else ref_dists[frame_idx]

        energy = self.weight * ((dist - target_dists) / self.coord_dev).pow(2).sum(dim=-1)
        return energy if energy.dtype == coords_3d.dtype else energy.to(dtype=coords_3d.dtype)
