"""Content-addressed atomic disk cache for Phase-1 wild-type PoseStack ensembles."""

from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
import zipfile
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import attr
import numpy as np
import torch

from boundry.core.prep import PreparedComplex

_CACHE_VERSION = "v2"
_SAFE_KEY_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


def _validate_cache_key(key: str) -> str:
    if not isinstance(key, str) or _SAFE_KEY_RE.fullmatch(key) is None:
        raise ValueError(
            f"Invalid cache key {key!r}; expected 1-128 alphanumeric/'-'/'_' characters."
        )
    return key


def _canonical_residue_ids(prepared: PreparedComplex) -> list[list[str | int]]:
    return [[rid.chain, int(rid.resseq), rid.icode] for rid in prepared.numbering_map.residue_ids]


def _resize_pdb_atom_array(arr: np.ndarray, n_frames: int, n_atoms: int) -> np.ndarray:
    if arr.shape == (n_frames, n_atoms):
        return arr.copy()
    resized = np.zeros((n_frames, n_atoms), dtype=arr.dtype)
    copy_rows = min(arr.shape[0], n_frames)
    copy_cols = min(arr.shape[1], n_atoms)
    if copy_rows > 0 and copy_cols > 0:
        resized[:copy_rows, :copy_cols] = arr[:copy_rows, :copy_cols]
    return resized


class EnsembleCache:
    """Content-addressed on-disk cache storing Phase-1 WT PoseStack ensembles atomically."""

    def __init__(self, cache_dir: Path | str) -> None:
        self.cache_dir = Path(cache_dir)

    @staticmethod
    def compute_key(
        prepared: PreparedComplex,
        cache_config_dict: Mapping[str, Any],
        active_region_indices: Iterable[int],
    ) -> str:
        """Compute deterministic SHA-256 cache key from structure, config, and active region."""
        if not isinstance(prepared, PreparedComplex):
            raise TypeError(
                f"prepared must be a PreparedComplex, got {type(prepared).__name__}."
            )

        coords_f32 = np.ascontiguousarray(prepared.atom_array.coord, dtype=np.float32)
        coords_f32 = np.where(coords_f32 == 0.0, np.float32(0.0), coords_f32)

        structure_payload = {
            "cache_version": _CACHE_VERSION,
            "n_atoms": int(prepared.atom_array.array_length()),
            "residue_ids": _canonical_residue_ids(prepared),
            "block_types": list(prepared.block_types),
            "atom_names": [str(name) for name in prepared.atom_array.atom_name],
            "elements": [str(elem) for elem in prepared.atom_array.element],
            "hetero": [bool(flag) for flag in prepared.atom_array.hetero],
            "covalent_links": [
                [link.block_a, link.atom_a, link.block_b, link.atom_b, link.link_type]
                for link in prepared.covalent_links
            ],
            "paratope_block_indices": sorted(int(idx) for idx in prepared.paratope_block_indices),
            "antigen_block_indices": sorted(int(idx) for idx in prepared.antigen_block_indices),
            "chain_break_after_indices": sorted(
                int(idx) for idx in prepared.chain_break_after_indices
            ),
        }
        if prepared.artificial_cut_block_indices:
            structure_payload["artificial_cut_block_indices"] = sorted(
                int(idx) for idx in prepared.artificial_cut_block_indices
            )

        structure_json = json.dumps(
            structure_payload, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        config_json = json.dumps(
            dict(cache_config_dict), sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        active_json = json.dumps(
            sorted({int(idx) for idx in active_region_indices}),
            separators=(",", ":"),
            allow_nan=False,
        )

        hasher = hashlib.sha256()
        for part in (
            _CACHE_VERSION.encode("utf-8"),
            structure_json.encode("utf-8"),
            coords_f32.tobytes(),
            config_json.encode("utf-8"),
            active_json.encode("utf-8"),
        ):
            hasher.update(len(part).to_bytes(8, "little"))
            hasher.update(part)
        return hasher.hexdigest()

    def put(
        self,
        key: str,
        prepared: PreparedComplex,
        pose_stack: Any,
        frame_energies: Sequence[float],
        metadata: Mapping[str, Any] | None = None,
    ) -> Path:
        """Atomically persist ensemble tensors and metadata for ``key``."""
        valid_key = _validate_cache_key(key)
        if not isinstance(prepared, PreparedComplex):
            raise TypeError(
                f"prepared must be a PreparedComplex, got {type(prepared).__name__}."
            )
        if pose_stack.n_poses < 1:
            raise ValueError("pose_stack must contain at least one pose.")
        if pose_stack.max_n_blocks != len(prepared.numbering_map):
            raise ValueError(
                f"pose_stack block count ({pose_stack.max_n_blocks}) does not match "
                f"prepared.numbering_map ({len(prepared.numbering_map)})."
            )

        energies_np = np.asarray(list(frame_energies), dtype=np.float64)
        if energies_np.shape != (pose_stack.n_poses,):
            raise ValueError(
                f"frame_energies length ({energies_np.shape}) must match pose_stack.n_poses ({pose_stack.n_poses})."
            )

        coords_np = np.ascontiguousarray(
            pose_stack.coords.detach().to(device="cpu", dtype=torch.float32).numpy(),
            dtype=np.float32,
        )
        offset_np = np.ascontiguousarray(
            pose_stack.block_coord_offset.detach().to(device="cpu", dtype=torch.int32).numpy(),
            dtype=np.int32,
        )
        bt_ind_np = np.ascontiguousarray(
            pose_stack.block_type_ind.detach().to(device="cpu", dtype=torch.int32).numpy(),
            dtype=np.int32,
        )
        irc_np = np.ascontiguousarray(
            pose_stack.inter_residue_connections.detach()
            .to(device="cpu", dtype=torch.int32)
            .numpy(),
            dtype=np.int32,
        )

        meta_payload = {
            "cache_version": _CACHE_VERSION,
            "active_block_type_names": [
                bt.name for bt in pose_stack.packed_block_types.active_block_types
            ],
            "residue_ids": _canonical_residue_ids(prepared),
            "block_types": list(prepared.block_types),
            "num_frames": int(pose_stack.n_poses),
            "metadata": dict(metadata) if metadata is not None else {},
        }

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        unique_suffix = f"{os.getpid()}.{uuid.uuid4().hex}"
        tmp_npz = self.cache_dir / f"{valid_key}.{unique_suffix}.tmp.npz"
        final_npz = self.cache_dir / f"{valid_key}.tensors.npz"
        tmp_json = self.cache_dir / f"{valid_key}.{unique_suffix}.tmp.json"
        final_json = self.cache_dir / f"{valid_key}.meta.json"

        try:
            with open(tmp_npz, "wb") as npz_handle:
                np.savez(
                    npz_handle,
                    coords=coords_np,
                    block_coord_offset=offset_np,
                    block_type_ind=bt_ind_np,
                    inter_residue_connections=irc_np,
                    frame_energies=energies_np,
                )
                npz_handle.flush()
                os.fsync(npz_handle.fileno())
            os.replace(tmp_npz, final_npz)

            with open(tmp_json, "w", encoding="utf-8") as json_handle:
                json.dump(meta_payload, json_handle, sort_keys=True, separators=(",", ":"))
                json_handle.flush()
                os.fsync(json_handle.fileno())
            os.replace(tmp_json, final_json)
        finally:
            for leftover in (tmp_npz, tmp_json):
                try:
                    leftover.unlink(missing_ok=True)
                except OSError:
                    pass

        return final_json

    def get(
        self,
        key: str,
        prepared: PreparedComplex,
        device: torch.device | str,
    ) -> tuple[Any, tuple[float, ...]] | None:
        """Load and validate a cached PoseStack on ``device``; return ``None`` on miss or corruption."""
        valid_key = _validate_cache_key(key)
        if not isinstance(prepared, PreparedComplex):
            raise TypeError(
                f"prepared must be a PreparedComplex, got {type(prepared).__name__}."
            )

        meta_path = self.cache_dir / f"{valid_key}.meta.json"
        tensors_path = self.cache_dir / f"{valid_key}.tensors.npz"
        if not meta_path.is_file() or not tensors_path.is_file():
            return None

        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
            return None

        if not isinstance(meta, dict):
            return None
        if meta.get("cache_version") != _CACHE_VERSION:
            return None
        if meta.get("residue_ids") != _canonical_residue_ids(prepared):
            return None
        if meta.get("block_types") != list(prepared.block_types):
            return None

        num_frames = meta.get("num_frames")
        active_bt_names = meta.get("active_block_type_names")
        if (
            isinstance(num_frames, bool)
            or not isinstance(num_frames, int)
            or num_frames < 1
            or not isinstance(active_bt_names, list)
            or not all(isinstance(name, str) for name in active_bt_names)
        ):
            return None

        n_blocks = len(prepared.numbering_map)
        try:
            with np.load(tensors_path, allow_pickle=False) as archive:
                required = {
                    "coords",
                    "block_coord_offset",
                    "block_type_ind",
                    "inter_residue_connections",
                    "frame_energies",
                }
                if not required.issubset(archive.files):
                    return None
                coords_raw = archive["coords"]
                offset_raw = archive["block_coord_offset"]
                bt_ind_raw = archive["block_type_ind"]
                irc_raw = archive["inter_residue_connections"]
                energies_raw = archive["frame_energies"]
        except (OSError, ValueError, EOFError, zipfile.BadZipFile, KeyError):
            return None

        if (
            coords_raw.dtype.kind not in ("f",)
            or coords_raw.ndim != 3
            or coords_raw.shape[0] != num_frames
            or coords_raw.shape[2] != 3
            or offset_raw.dtype.kind not in ("i", "u")
            or offset_raw.shape != (num_frames, n_blocks)
            or bt_ind_raw.dtype.kind not in ("i", "u")
            or bt_ind_raw.shape != (num_frames, n_blocks)
            or irc_raw.dtype.kind not in ("i", "u")
            or irc_raw.ndim != 4
            or irc_raw.shape[:2] != (num_frames, n_blocks)
            or irc_raw.shape[3] != 2
            or energies_raw.dtype.kind not in ("f", "i", "u")
            or energies_raw.shape != (num_frames,)
        ):
            return None

        coords_np = np.ascontiguousarray(coords_raw, dtype=np.float32)
        offset_np = np.ascontiguousarray(offset_raw, dtype=np.int64)
        bt_ind_np = np.ascontiguousarray(bt_ind_raw, dtype=np.int64)
        irc_np = np.ascontiguousarray(irc_raw, dtype=np.int64)
        energies_np = np.ascontiguousarray(energies_raw, dtype=np.float64)

        if not (np.isfinite(coords_np).all() and np.isfinite(energies_np).all()):
            return None

        # Check block_type_ind range against active_block_type_names before remapping.
        if bt_ind_np.size > 0 and (
            int(bt_ind_np.min()) < -1 or int(bt_ind_np.max()) >= len(active_bt_names)
        ):
            return None

        from tmol.pose._pose_stack_builder import PoseStackBuilder

        from boundry.scoring.phase2 import (
            _coerce_device,
            build_pose_stack_from_prepared,
        )

        target_device = _coerce_device(device)
        base_coords = torch.as_tensor(prepared.atom_array.coord, dtype=torch.float32)
        base_ps = build_pose_stack_from_prepared(prepared, base_coords, target_device)

        base_pbt = base_ps.packed_block_types
        max_conn = int(base_pbt.max_n_conn)
        if irc_np.shape[2] != max_conn:
            return None

        irc_blocks = irc_np[..., 0]
        irc_conns = irc_np[..., 1]
        if irc_np.size > 0 and not bool(
            np.all((irc_blocks == -1) | ((irc_blocks >= 0) & (irc_blocks < n_blocks)))
            and np.all((irc_conns == -1) | ((irc_conns >= 0) & (irc_conns < max_conn)))
            and np.all((irc_blocks < 0) | (irc_conns >= 0))
        ):
            return None

        base_idx_by_name = {
            bt.name: idx for idx, bt in enumerate(base_pbt.active_block_types)
        }
        remap_table = np.full((len(active_bt_names),), -1, dtype=np.int64)
        for cached_idx, bt_name in enumerate(active_bt_names):
            mapped = base_idx_by_name.get(bt_name)
            if mapped is not None:
                remap_table[cached_idx] = mapped

        valid_block_mask = bt_ind_np >= 0
        remapped_bt_ind = np.full_like(bt_ind_np, -1)
        if valid_block_mask.any():
            mapped_vals = remap_table[bt_ind_np[valid_block_mask]]
            if (mapped_vals < 0).any():
                return None
            remapped_bt_ind[valid_block_mask] = mapped_vals

            # Verify cached atom offsets fit inside cached coords width.
            base_n_atoms = base_pbt.n_atoms.detach().to(device="cpu").numpy().astype(np.int64)
            block_n_atoms = base_n_atoms[mapped_vals]
            block_offsets = offset_np[valid_block_mask]
            if (block_offsets < 0).any() or (block_offsets + block_n_atoms > coords_np.shape[1]).any():
                return None

        if irc_np.size > 0:
            base_n_conn = base_pbt.n_conn.detach().to(device="cpu").numpy().astype(np.int64)
            block_n_conn = np.where(
                valid_block_mask,
                base_n_conn[np.maximum(remapped_bt_ind, 0)],
                0,
            )
            connected_mask = irc_blocks >= 0
            if connected_mask.any():
                p_idx, b_idx, c_idx = np.nonzero(connected_mask)
                partner_b = irc_blocks[p_idx, b_idx, c_idx]
                partner_c = irc_conns[p_idx, b_idx, c_idx]
                if not bool(
                    np.all(c_idx < block_n_conn[p_idx, b_idx])
                    and np.all(partner_c < block_n_conn[p_idx, partner_b])
                ):
                    return None

        broadcast_ps = (
            base_ps
            if num_frames == 1
            else PoseStackBuilder.from_poses([base_ps] * num_frames, device=target_device)
        )

        coords_t = torch.as_tensor(coords_np, dtype=torch.float32, device=target_device)
        offset64_t = torch.as_tensor(offset_np, dtype=torch.int64, device=target_device)
        offset32_t = offset64_t.to(dtype=torch.int32)
        bt64_t = torch.as_tensor(remapped_bt_ind, dtype=torch.int64, device=target_device)
        bt32_t = bt64_t.to(dtype=torch.int32)
        irc64_t = torch.as_tensor(irc_np, dtype=torch.int64, device=target_device)
        irc32_t = irc64_t.to(dtype=torch.int32)

        n_cached_atoms = int(coords_t.shape[1])
        new_pdb_info = attr.evolve(
            broadcast_ps.pdb_info,
            atom_occupancy=_resize_pdb_atom_array(
                broadcast_ps.pdb_info.atom_occupancy, num_frames, n_cached_atoms
            ),
            atom_b_factor=_resize_pdb_atom_array(
                broadcast_ps.pdb_info.atom_b_factor, num_frames, n_cached_atoms
            ),
        )
        evolve_kwargs: dict[str, Any] = {
            "coords": coords_t,
            "block_coord_offset": offset32_t,
            "block_coord_offset64": offset64_t,
            "block_type_ind": bt32_t,
            "block_type_ind64": bt64_t,
            "pdb_info": new_pdb_info,
        }
        if not torch.equal(irc32_t, broadcast_ps.inter_residue_connections):
            rebuilt_bondsep = PoseStackBuilder._inter_block_bondsep_from_connections(
                base_pbt,
                bt64_t,
                bt64_t >= 0,
                irc64_t,
            )
            evolve_kwargs["inter_residue_connections"] = irc32_t
            evolve_kwargs["inter_residue_connections64"] = irc64_t
            evolve_kwargs["inter_block_bondsep"] = rebuilt_bondsep

        restored_ps = attr.evolve(broadcast_ps, **evolve_kwargs)
        return restored_ps, tuple(float(val) for val in energies_np.tolist())


__all__ = ["EnsembleCache"]
