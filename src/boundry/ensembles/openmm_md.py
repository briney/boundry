"""Protocols A and D Phase-1 ensemble generators: OpenMM restrained MD and A+C hybrid."""

from __future__ import annotations

import inspect
import os
import random
import tempfile
from collections import deque
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import attr
import biotite.structure as struc
import numpy as np
import tmol
import torch
from tmol.pose._pose_stack_builder import PoseStackBuilder

from boundry.core.cache import EnsembleCache
from boundry.core.errors import RuntimeEnvironmentError, ValidationError
from boundry.core.prep import PreparedComplex, _heavy_atom_mask, _residue_spans
from boundry.ensembles.base import (
    EnsembleResult,
    OpenMMMdConfig,
    OpenMMMdFastRelaxConfig,
    normalize_active_region,
)
from boundry.scoring.phase2 import (
    Phase2Config,
    _add_covalent_links_to_bond_list,
    _build_block_type_metadata,
    _coerce_device,
    _ensure_biotite_get_residue_starts_compat,
    _extract_ca_anchors,
    _map_pose_atoms_to_blocks,
    _minimize_pose_stack_restrained,
    _pose_ca_atom_indices,
    _register_param_db,
    _resolve_batch_size,
    _score_function_for_pbt,
    evaluate_pose_stack_energies,
)
from boundry.scoring.restraints import CaPairRestraints

_KCAL_MOL_A2_TO_KJ_MOL_NM2: float = 418.4
_ANGSTROM_TO_NM: float = 0.1
_NM_TO_ANGSTROM: float = 10.0
_BACKBONE_HEAVY_ATOMS: frozenset[str] = frozenset({"N", "CA", "C", "O"})
_BAROSTAT_PRESSURE_BAR: float = 1.0
_BAROSTAT_FREQUENCY: int = 25
_PME_CUTOFF_NM: float = 1.0
_NEIGHBOR_CELL_OFFSETS = np.array(
    [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)],
    dtype=np.float64,
)


def _import_openmm() -> tuple[Any, Any, Any, Any]:
    """Lazy-import OpenMM and PDBFixer so non-MD workflows require no MD extras."""
    try:
        import openmm
        import pdbfixer
        from openmm import app, unit
    except ImportError as exc:
        raise RuntimeEnvironmentError(
            f"OpenMM and PDBFixer are required for OpenMM MD ensemble generation: {exc}",
            hint="Install OpenMM extras via: pip install 'boundry[md]'",
        ) from exc
    return openmm, app, unit, pdbfixer


def _openmm_nonzero_seed(seed: int, offset: int = 0) -> int:
    """Map an arbitrary integer seed deterministically into [1, 2^31 - 1] (OpenMM treats 0 as random)."""
    mixed = ((int(seed) + offset) * 0x9E3779B1 + 0x7F4A7C15) & 0x7FFFFFFF
    return mixed if mixed != 0 else 1


def _select_openmm_platform(openmm_mod: Any, device: torch.device) -> tuple[Any, dict[str, str]]:
    """Select OpenMM CUDA (mixed precision) or CPU platform matching ``device``."""
    if device.type == "cuda":
        dev_idx = 0 if device.index is None else int(device.index)
        try:
            platform = openmm_mod.Platform.getPlatformByName("CUDA")
        except Exception as exc:
            raise RuntimeEnvironmentError(
                f"OpenMM CUDA platform is unavailable for device '{device}': {exc}",
                hint="Ensure OpenMM CUDA platform is available or run with device='cpu'.",
            ) from exc
        return platform, {"DeviceIndex": str(dev_idx), "Precision": "mixed"}

    if device.type == "cpu":
        try:
            platform = openmm_mod.Platform.getPlatformByName("CPU")
        except Exception as exc:
            raise RuntimeEnvironmentError(
                f"OpenMM CPU platform is unavailable: {exc}",
                hint="Install OpenMM extras via: pip install 'boundry[md]'",
            ) from exc
        cpu_threads = os.environ.get("OPENMM_CPU_THREADS", "").strip()
        return (platform, {"Threads": cpu_threads}) if cpu_threads else (platform, {})

    raise ValueError(f"Unsupported device type '{device.type}'; expected 'cpu' or 'cuda'.")


def _polymer_segment_lengths(prepared: PreparedComplex) -> list[int]:
    """Compute contiguous intra-chain non-broken polymer segment length for each block."""
    n_blocks = len(prepared.numbering_map)
    lengths = [0] * n_blocks
    chains = [prepared.numbering_map.to_residue_id(b).chain for b in range(n_blocks)]
    b = 0
    while b < n_blocks:
        if not bool(prepared.is_polymer[b]):
            b += 1
            continue
        end = b
        while (
            end + 1 < n_blocks
            and bool(prepared.is_polymer[end + 1])
            and chains[end + 1] == chains[end]
            and end not in prepared.chain_break_after_indices
        ):
            end += 1
        seg_len = end - b + 1
        for k in range(b, end + 1):
            lengths[k] = seg_len
        b = end + 1
    return lengths


def _write_prepared_pdb_for_pdbfixer(prepared: PreparedComplex, pdb_path: Path) -> None:
    """Write prepared structure via NumberingMap and insert TER at chain boundaries/breaks.

    Polymer hydrogens are stripped so PDBFixer and OpenMM Modeller add canonical
    protonation templates cleanly, while non-polymer HETATM blocks retain all atoms.
    """
    n_blocks = len(prepared.numbering_map)
    heavy = _heavy_atom_mask(prepared.atom_array)
    spans_orig = _residue_spans(prepared.atom_array)
    keep_mask = np.zeros(prepared.atom_array.array_length(), dtype=bool)
    for b in range(n_blocks):
        s, e = int(spans_orig[b]), int(spans_orig[b + 1])
        if bool(prepared.is_polymer[b]):
            keep_mask[s:e] = heavy[s:e]
        else:
            keep_mask[s:e] = True
    export_array = (
        prepared.atom_array if bool(np.all(keep_mask)) else prepared.atom_array[keep_mask]
    )
    prepared.numbering_map.write_pdb(export_array, export_array.coord, pdb_path)

    if n_blocks <= 1:
        return

    seg_lengths = _polymer_segment_lengths(prepared)
    chains = [prepared.numbering_map.to_residue_id(b).chain for b in range(n_blocks)]
    ter_after: set[int] = set()
    for b in range(n_blocks - 1):
        poly_cur = bool(prepared.is_polymer[b])
        poly_next = bool(prepared.is_polymer[b + 1])
        if poly_cur != poly_next or chains[b] != chains[b + 1]:
            ter_after.add(b)
        elif (
            poly_cur
            and b in prepared.chain_break_after_indices
            and seg_lengths[b] >= 2
            and seg_lengths[b + 1] >= 2
        ):
            # Splitting broken segments >= 2 residues prevents artificial multi-Angstrom C-N bonds.
            ter_after.add(b)

    if not ter_after:
        return

    spans = _residue_spans(export_array)
    block_atom_counts = [int(spans[b + 1] - spans[b]) for b in range(n_blocks)]
    raw_lines = pdb_path.read_text(encoding="utf-8").splitlines()

    rewritten: list[str] = []
    cur_block = 0
    emitted_in_block = 0
    for line in raw_lines:
        if line.startswith(("ATOM  ", "HETATM")):
            rewritten.append(line)
            emitted_in_block += 1
            while cur_block < n_blocks and emitted_in_block >= block_atom_counts[cur_block]:
                if cur_block in ter_after:
                    rewritten.append("TER")
                emitted_in_block -= block_atom_counts[cur_block]
                cur_block += 1
        elif line.startswith("TER"):
            continue
        else:
            rewritten.append(line)

    pdb_path.write_text("\n".join(rewritten) + "\n", encoding="utf-8")


def _chain_break_flanking_blocks(prepared: PreparedComplex) -> frozenset[int]:
    """Return the <= 3 polymer residues on each side of internal chain breaks and artificial domain cuts."""
    n_blocks = len(prepared.numbering_map)
    flanking: set[int] = set()
    for brk in prepared.chain_break_after_indices:
        if not (0 <= brk < n_blocks - 1):
            continue
        left_chain = prepared.numbering_map.to_residue_id(brk).chain
        for offset in range(3):
            idx = brk - offset
            if idx < 0 or not bool(prepared.is_polymer[idx]):
                break
            if prepared.numbering_map.to_residue_id(idx).chain != left_chain:
                break
            if offset > 0 and idx in prepared.chain_break_after_indices:
                break
            flanking.add(idx)

        right_chain = prepared.numbering_map.to_residue_id(brk + 1).chain
        for offset in range(3):
            idx = brk + 1 + offset
            if idx >= n_blocks or not bool(prepared.is_polymer[idx]):
                break
            if prepared.numbering_map.to_residue_id(idx).chain != right_chain:
                break
            if offset > 0 and (idx - 1) in prepared.chain_break_after_indices:
                break
            flanking.add(idx)

    for cut_idx in prepared.artificial_cut_block_indices:
        if not (0 <= cut_idx < n_blocks) or not bool(prepared.is_polymer[cut_idx]):
            continue
        cut_chain = prepared.numbering_map.to_residue_id(cut_idx).chain
        for offset in range(3):
            idx = cut_idx - offset
            if idx < 0 or not bool(prepared.is_polymer[idx]):
                break
            if prepared.numbering_map.to_residue_id(idx).chain != cut_chain:
                break
            if offset > 0 and idx in prepared.chain_break_after_indices:
                break
            flanking.add(idx)
        for offset in range(3):
            idx = cut_idx + offset
            if idx >= n_blocks or not bool(prepared.is_polymer[idx]):
                break
            if prepared.numbering_map.to_residue_id(idx).chain != cut_chain:
                break
            if offset > 0 and (idx - 1) in prepared.chain_break_after_indices:
                break
            flanking.add(idx)

    return frozenset(flanking)


def _add_positional_restraints(
    *,
    openmm_mod: Any,
    system: Any,
    solute_residues: Sequence[Any],
    ref_positions_nm: np.ndarray,
    prepared: PreparedComplex,
    active_region: frozenset[int],
    config: OpenMMMdConfig,
) -> None:
    """Attach flat-bottom exterior backbone restraints and tight chain-break flanking restraints."""
    use_pbc = config.solvent == "tip3pfb"
    k_ext = config.restraint_k_kcal_mol_a2 * _KCAL_MOL_A2_TO_KJ_MOL_NM2
    r0_ext = config.restraint_flat_bottom_angstrom * _ANGSTROM_TO_NM
    k_brk = config.chain_break_restraint_k_kcal_mol_a2 * _KCAL_MOL_A2_TO_KJ_MOL_NM2

    if k_ext == 0.0 and k_brk == 0.0:
        return

    if use_pbc:
        harmonic_expr = "0.5 * k * periodicdistance(x, y, z, x0, y0, z0)^2"
        flat_expr = (
            "select(step(d - r0), 0.5 * k * (d - r0)^2, 0); "
            "d = periodicdistance(x, y, z, x0, y0, z0)"
        )
    else:
        harmonic_expr = "0.5 * k * ((x - x0)^2 + (y - y0)^2 + (z - z0)^2)"
        # Regularize sqrt at d == 0 so GPU/CPU JIT never evaluates 0 / 0 inside select().
        flat_expr = (
            "select(step(d - r0), 0.5 * k * (d - r0)^2, 0); "
            "d = sqrt((x - x0)^2 + (y - y0)^2 + (z - z0)^2 + 1e-24)"
        )

    harmonic_force = openmm_mod.CustomExternalForce(harmonic_expr)
    for param in ("x0", "y0", "z0", "k"):
        harmonic_force.addPerParticleParameter(param)

    flat_force = openmm_mod.CustomExternalForce(flat_expr)
    for param in ("x0", "y0", "z0", "k", "r0"):
        flat_force.addPerParticleParameter(param)

    flanking_blocks = _chain_break_flanking_blocks(prepared)
    for b_idx, res in enumerate(solute_residues):
        if not bool(prepared.is_polymer[b_idx]):
            continue
        is_break_flank = b_idx in flanking_blocks
        is_exterior = b_idx not in active_region
        if not is_break_flank and not is_exterior:
            continue

        if is_break_flank and k_brk > 0.0:
            target_k, target_r0 = k_brk, 0.0
        elif is_exterior and k_ext > 0.0:
            target_k, target_r0 = k_ext, r0_ext
        else:
            continue

        for atom in res.atoms():
            if atom.name not in _BACKBONE_HEAVY_ATOMS:
                continue
            xyz = ref_positions_nm[atom.index]
            if target_r0 == 0.0:
                harmonic_force.addParticle(
                    atom.index,
                    [float(xyz[0]), float(xyz[1]), float(xyz[2]), float(target_k)],
                )
            else:
                flat_force.addParticle(
                    atom.index,
                    [
                        float(xyz[0]),
                        float(xyz[1]),
                        float(xyz[2]),
                        float(target_k),
                        float(target_r0),
                    ],
                )

    if harmonic_force.getNumParticles() > 0:
        system.addForce(harmonic_force)
    if flat_force.getNumParticles() > 0:
        system.addForce(flat_force)


def _minimum_image_shift_nm(
    delta_nm: np.ndarray,
    box_vectors_nm: np.ndarray,
) -> np.ndarray:
    """Return lattice vector n @ B shifting ``delta_nm`` to its nearest periodic copy."""
    frac = np.linalg.solve(box_vectors_nm.T, delta_nm)
    base_n = -np.round(frac)
    cand_n = base_n[None, :] + _NEIGHBOR_CELL_OFFSETS
    cand_shifts = cand_n @ box_vectors_nm
    cand_dists = np.linalg.norm(delta_nm[None, :] + cand_shifts, axis=1)
    return cand_shifts[int(np.argmin(cand_dists))]


def _reimage_complex_coords(
    solute_coords_nm: np.ndarray,
    box_vectors_nm: np.ndarray,
    paratope_atom_mask: np.ndarray,
    chain_atom_groups: Sequence[Sequence[int] | np.ndarray],
) -> np.ndarray:
    """Wrap each non-paratope chain's centroid to the periodic copy closest to the paratope centroid."""
    coords = np.asarray(solute_coords_nm, dtype=np.float64)
    box = np.asarray(box_vectors_nm, dtype=np.float64)
    para_mask = np.asarray(paratope_atom_mask, dtype=bool)

    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError(
            f"solute_coords_nm must have shape [A, 3], got {coords.shape}."
        )
    if box.shape != (3, 3):
        raise ValueError(f"box_vectors_nm must have shape (3, 3), got {box.shape}.")
    if para_mask.shape != (coords.shape[0],):
        raise ValueError(
            f"paratope_atom_mask shape {para_mask.shape} does not match {coords.shape[0]} atoms."
        )

    out = coords.copy()
    if coords.shape[0] == 0 or not np.any(para_mask):
        return out

    paratope_centroid = out[para_mask].mean(axis=0)
    for group in chain_atom_groups:
        idx = np.asarray(list(group), dtype=np.int64)
        if idx.size == 0 or np.any(para_mask[idx]):
            continue
        group_centroid = out[idx].mean(axis=0)
        shift_nm = _minimum_image_shift_nm(group_centroid - paratope_centroid, box)
        out[idx] = out[idx] + shift_nm
    return out


def _solute_connected_components(
    topology: Any,
    n_solute_atoms: int,
) -> list[np.ndarray]:
    """Return connected bonded atom groups within ``0..n_solute_atoms - 1``."""
    adj: list[list[int]] = [[] for _ in range(n_solute_atoms)]
    for atom_a, atom_b in topology.bonds():
        idx_a, idx_b = atom_a.index, atom_b.index
        if idx_a < n_solute_atoms and idx_b < n_solute_atoms:
            adj[idx_a].append(idx_b)
            adj[idx_b].append(idx_a)

    visited = [False] * n_solute_atoms
    components: list[np.ndarray] = []
    for start in range(n_solute_atoms):
        if visited[start]:
            continue
        visited[start] = True
        queue = deque([start])
        members = [start]
        while queue:
            cur = queue.popleft()
            for nbr in adj[cur]:
                if not visited[nbr]:
                    visited[nbr] = True
                    queue.append(nbr)
                    members.append(nbr)
        components.append(np.asarray(sorted(members), dtype=np.int64))
    return components


def _reimage_solute_frame_nm(
    solute_coords_nm: np.ndarray,
    box_vectors_nm: np.ndarray,
    paratope_atom_mask: np.ndarray,
    paratope_components: Sequence[np.ndarray],
    non_paratope_components: Sequence[np.ndarray],
) -> np.ndarray:
    """Ensure multi-chain/broken paratope stays unified before re-imaging non-paratope groups."""
    reimaged = np.asarray(solute_coords_nm, dtype=np.float64).copy()
    if len(paratope_components) > 1:
        anchor_centroid = reimaged[paratope_components[0]].mean(axis=0)
        for comp in paratope_components[1:]:
            comp_centroid = reimaged[comp].mean(axis=0)
            shift_nm = _minimum_image_shift_nm(comp_centroid - anchor_centroid, box_vectors_nm)
            reimaged[comp] = reimaged[comp] + shift_nm

    return _reimage_complex_coords(
        reimaged,
        box_vectors_nm,
        paratope_atom_mask,
        non_paratope_components,
    )


def _solute_frames_to_pose_stack(
    prepared: PreparedComplex,
    solute_residues: Sequence[tuple[str, Sequence[tuple[int, str, str]]]],
    coords_frames_ang: np.ndarray,
    device: torch.device,
) -> Any:
    """Convert residue-aligned OpenMM solute frames into a tmol PoseStack."""
    n_blocks = len(prepared.numbering_map)
    if len(solute_residues) != n_blocks:
        raise RuntimeError(
            f"OpenMM solute residue count ({len(solute_residues)}) does not match "
            f"prepared.numbering_map ({n_blocks})."
        )

    coords_arr = np.asarray(coords_frames_ang, dtype=np.float32)
    if coords_arr.ndim != 3 or coords_arr.shape[0] < 1 or coords_arr.shape[2] != 3:
        raise ValueError(
            f"coords_frames_ang must have shape [N, A, 3] with N >= 1, got {coords_arr.shape}."
        )

    kept_indices: list[int] = []
    template_atoms: list[struc.Atom] = []
    for b_idx, (raw_res_name, raw_atoms) in enumerate(solute_residues):
        rid = prepared.numbering_map.to_residue_id(b_idx)
        is_poly = bool(prepared.is_polymer[b_idx])
        res_name = raw_res_name.strip().upper()
        atom_names = {aname.strip() for _, aname, _ in raw_atoms}

        drop_hd1 = False
        if res_name in {"HIS", "HID", "HIE", "HIP"}:
            # Drop HD1 on doubly protonated HIP so tmol loads neutral HIS (packable by PackerPalette).
            if "HD1" in atom_names and "HE2" in atom_names:
                drop_hd1 = True
            res_name = "HIS"
        elif res_name == "CYX":
            res_name = "CYS"

        fix_nterm_h = (
            is_poly
            and ("H2" in atom_names or "H3" in atom_names)
            and ("H1" not in atom_names)
        )

        for atom_idx, raw_aname, elem in raw_atoms:
            aname = raw_aname.strip()
            if drop_hd1 and aname == "HD1":
                continue
            if fix_nterm_h and aname == "H":
                aname = "H1"
            kept_indices.append(int(atom_idx))
            template_atoms.append(
                struc.Atom(
                    coords_arr[0, int(atom_idx)],
                    chain_id=rid.chain,
                    res_id=rid.resseq,
                    ins_code=rid.icode,
                    res_name=res_name,
                    atom_name=aname,
                    element=(elem or "C").strip().upper(),
                    hetero=not is_poly,
                )
            )

    target_device = _coerce_device(device)
    base_array = struc.array(template_atoms)
    needs_ligand_prep = not bool(np.all(prepared.is_polymer))

    _ensure_biotite_get_residue_starts_compat()
    if needs_ligand_prep and base_array.bonds is None:
        base_array.bonds = struc.connect_via_residue_names(base_array, inter_residue=False)
        _add_covalent_links_to_bond_list(base_array, prepared.covalent_links)

    kept_idx_arr = np.asarray(kept_indices, dtype=np.int64)
    frame_coords_kept = coords_arr[:, kept_idx_arr, :]

    n_frames = frame_coords_kept.shape[0]
    if n_frames == 1:
        frame_array = base_array.copy()
        frame_array.coord = frame_coords_kept[0]
        biotite_struct: struc.AtomArray | struc.AtomArrayStack = frame_array
    else:
        frames: list[struc.AtomArray] = []
        for frame_xyz in frame_coords_kept:
            frame_array = base_array.copy()
            frame_array.coord = frame_xyz
            frames.append(frame_array)
        stacked = struc.stack(frames)
        if base_array.bonds is not None:
            stacked.bonds = base_array.bonds.copy()
        biotite_struct = stacked

    try:
        if needs_ligand_prep:
            pose_stack, build_context = tmol.pose_stack_from_atom_array(
                biotite_struct,
                optimize_hydrogens=False,
                prepare_ligands=True,
                return_context=True,
                device=target_device,
            )
            _register_param_db(
                pose_stack.packed_block_types, build_context.parameter_database
            )
            return pose_stack

        return tmol.pose_stack_from_atom_array(
            biotite_struct,
            optimize_hydrogens=False,
            device=target_device,
        )
    finally:
        _ensure_biotite_get_residue_starts_compat()


def _settle_built_pose_stack(
    prepared: PreparedComplex,
    init_ps: Any,
    *,
    settle_max_iter: int,
    target_device: torch.device,
) -> Any:
    """Run Ca-Ca-restrained beta2016 minimization on an already-constructed PoseStack."""
    if settle_max_iter <= 0:
        return attr.evolve(init_ps, coords=init_ps.coords.detach())

    settle_cfg = Phase2Config(max_min_iter=settle_max_iter)
    pbt = init_ps.packed_block_types
    sfxn = _score_function_for_pbt(pbt, target_device)
    bt_meta = _build_block_type_metadata(pbt, target_device)
    atom_block_idx, _ = _map_pose_atoms_to_blocks(init_ps, bt_meta)
    coord_mask = atom_block_idx >= 0
    if not bool(coord_mask.any().item()):
        return attr.evolve(init_ps, coords=init_ps.coords.detach())

    ca_block_indices, wt_ca_atom_indices = _extract_ca_anchors(init_ps, prepared, bt_meta)
    wt_ca_atom_indices_2d = _pose_ca_atom_indices(init_ps, ca_block_indices, bt_meta)
    n_frames = init_ps.n_poses
    if bool((wt_ca_atom_indices_2d == wt_ca_atom_indices.unsqueeze(0)).all().item()):
        restraint_ref_coords = init_ps.coords
        restraint_ca_atom_indices = wt_ca_atom_indices
    else:
        batch_rows = torch.arange(n_frames, dtype=torch.long, device=target_device).unsqueeze(1)
        restraint_ref_coords = init_ps.coords[batch_rows, wt_ca_atom_indices_2d]
        restraint_ca_atom_indices = torch.arange(
            ca_block_indices.numel(), dtype=torch.long, device=target_device
        )

    all_blocks = frozenset(range(init_ps.max_n_blocks))
    restraints = CaPairRestraints.from_reference_coords(
        ref_coords=restraint_ref_coords,
        ca_atom_indices=restraint_ca_atom_indices,
        ca_block_indices=ca_block_indices,
        shell_indices=all_blocks,
        max_distance=settle_cfg.restraint_max_distance,
        coord_dev=settle_cfg.restraint_coord_dev,
        weight=settle_cfg.restraint_weight,
    )
    frame_tensor = torch.arange(n_frames, dtype=torch.long, device=target_device)
    batch_size = _resolve_batch_size(
        max_n_pose_atoms=init_ps.max_n_pose_atoms,
        config=settle_cfg,
        target_device=target_device,
    )

    if n_frames <= batch_size:
        settled = _minimize_pose_stack_restrained(
            sfxn=sfxn,
            pose_stack=init_ps,
            coord_mask=coord_mask,
            restraints=restraints,
            frame_indices=frame_tensor,
            ca_atom_indices_2d=wt_ca_atom_indices_2d,
            config=settle_cfg,
        )
        return attr.evolve(settled, coords=settled.coords.detach())

    settled_chunks: list[Any] = []
    for start in range(0, n_frames, batch_size):
        stop = min(start + batch_size, n_frames)
        sub_ps = PoseStackBuilder.from_poses(
            [init_ps.split(idx) for idx in range(start, stop)],
            device=target_device,
        )
        sub_atom_block_idx, _ = _map_pose_atoms_to_blocks(sub_ps, bt_meta)
        sub_coord_mask = sub_atom_block_idx >= 0
        sub_ca_atom_indices_2d = _pose_ca_atom_indices(sub_ps, ca_block_indices, bt_meta)
        settled_chunks.append(
            _minimize_pose_stack_restrained(
                sfxn=sfxn,
                pose_stack=sub_ps,
                coord_mask=sub_coord_mask,
                restraints=restraints,
                frame_indices=frame_tensor[start:stop],
                ca_atom_indices_2d=sub_ca_atom_indices_2d,
                config=settle_cfg,
            )
        )
    combined = PoseStackBuilder.from_poses(settled_chunks, device=target_device)
    return attr.evolve(combined, coords=combined.coords.detach())


class OpenMMMdGenerator:
    """Protocol A Phase-1 conformational ensemble generator (restrained OpenMM MD + tmol settle)."""

    def __init__(self, config: OpenMMMdConfig | None = None) -> None:
        if config is None:
            config = OpenMMMdConfig()
        if not isinstance(config, OpenMMMdConfig):
            raise TypeError(
                f"config must be an OpenMMMdConfig, got {type(config).__name__}."
            )
        self.config = config

    def _run_openmm_md(
        self,
        *,
        prepared: PreparedComplex,
        resolved_active: frozenset[int],
        target_device: torch.device,
    ) -> tuple[list[tuple[str, list[tuple[int, str, str]]]], np.ndarray]:
        openmm, app, unit, pdbfixer = _import_openmm()

        with tempfile.TemporaryDirectory() as tmp_dir:
            pdb_path = Path(tmp_dir) / "input_complex.pdb"
            _write_prepared_pdb_for_pdbfixer(prepared, pdb_path)
            fixer = pdbfixer.PDBFixer(filename=str(pdb_path))

        # Never synthesize missing internal loops; rebuild only missing atoms on existing residues.
        fixer.missingResidues = {}
        fixer.findMissingAtoms()

        if self.config.solvent == "gbn2":
            forcefield = app.ForceField("amber14-all.xml", "implicit/gbn2.xml")
        else:
            forcefield = app.ForceField("amber14-all.xml", "amber14/tip3pfb.xml")

        # PDBFixer.addMissingAtoms, Modeller.addHydrogens, and Modeller._addIons draw from
        # Python's stdlib RNG and OpenMM's default CPU platform; pin CPU deterministic forces
        # and seed stdlib RNG from config.seed, restoring global defaults/state on exit.
        cpu_plat: Any | None = next(
            (
                openmm.Platform.getPlatform(i)
                for i in range(openmm.Platform.getNumPlatforms())
                if openmm.Platform.getPlatform(i).getName() == "CPU"
            ),
            None,
        )

        prev_cpu_props: dict[str, str] = {}
        prev_py_rng = random.getstate()
        random.seed(_openmm_nonzero_seed(self.config.seed, 4))
        try:
            if cpu_plat is not None:
                prop_names = set(cpu_plat.getPropertyNames())
                if "DeterministicForces" in prop_names:
                    prev_cpu_props["DeterministicForces"] = str(
                        cpu_plat.getPropertyDefaultValue("DeterministicForces")
                    )
                    cpu_plat.setPropertyDefaultValue("DeterministicForces", "true")
                env_threads = os.environ.get("OPENMM_CPU_THREADS", "").strip()
                if env_threads and "Threads" in prop_names:
                    prev_cpu_props["Threads"] = str(cpu_plat.getPropertyDefaultValue("Threads"))
                    cpu_plat.setPropertyDefaultValue("Threads", env_threads)
                fixer.platform = cpu_plat

            fixer.addMissingAtoms(seed=_openmm_nonzero_seed(self.config.seed, 3))

            modeller = app.Modeller(fixer.topology, fixer.positions)
            add_h_kwargs: dict[str, Any] = {"pH": 7.0}
            if (
                cpu_plat is not None
                and "platform" in inspect.signature(modeller.addHydrogens).parameters
            ):
                add_h_kwargs["platform"] = cpu_plat
            try:
                modeller.addHydrogens(forcefield, **add_h_kwargs)
            except ValueError as exc:
                raise ValidationError(
                    f"Failed to parameterize structure for OpenMM MD: {exc}",
                    hint="Ensure all preserved residues have valid AMBER14 force-field templates.",
                ) from exc

            n_blocks = len(prepared.numbering_map)
            solute_residues_omm = list(modeller.topology.residues())
            if len(solute_residues_omm) != n_blocks:
                raise RuntimeError(
                    f"PDBFixer/Modeller residue count ({len(solute_residues_omm)}) does not match "
                    f"prepared.numbering_map ({n_blocks})."
                )
            for b_idx, res in enumerate(solute_residues_omm):
                rid = prepared.numbering_map.to_residue_id(b_idx)
                if (
                    int(res.id) != rid.resseq
                    or res.insertionCode.strip() != rid.icode
                    or (len(rid.chain) == 1 and res.chain.id.strip() != rid.chain)
                ):
                    raise RuntimeError(
                        f"OpenMM residue {b_idx} ({res.chain.id}:{res.id}{res.insertionCode.strip()}) "
                        f"misaligned with prepared.numbering_map ({rid.format()})."
                    )
            n_solute_atoms = modeller.topology.getNumAtoms()
            solute_spec: list[tuple[str, list[tuple[int, str, str]]]] = [
                (
                    res.name,
                    [
                        (
                            atom.index,
                            atom.name,
                            atom.element.symbol if atom.element is not None else "C",
                        )
                        for atom in res.atoms()
                    ],
                )
                for res in solute_residues_omm
            ]

            paratope_atom_mask = np.zeros((n_solute_atoms,), dtype=bool)
            for b_idx in prepared.paratope_block_indices:
                for atom in solute_residues_omm[b_idx].atoms():
                    paratope_atom_mask[atom.index] = True

            solute_components = _solute_connected_components(modeller.topology, n_solute_atoms)
            paratope_components = [
                comp for comp in solute_components if bool(np.any(paratope_atom_mask[comp]))
            ]
            non_paratope_components = [
                comp for comp in solute_components if not bool(np.any(paratope_atom_mask[comp]))
            ]

            if self.config.solvent == "tip3pfb":
                modeller.addSolvent(
                    forcefield,
                    model="tip3p",
                    padding=(self.config.box_padding_angstrom * _ANGSTROM_TO_NM) * unit.nanometer,
                    ionicStrength=self.config.ionic_strength_molar * unit.molar,
                )
        finally:
            if cpu_plat is not None:
                for prop_key, prop_val in prev_cpu_props.items():
                    cpu_plat.setPropertyDefaultValue(prop_key, prop_val)
            random.setstate(prev_py_rng)

        ref_positions_nm = np.asarray(
            modeller.positions.value_in_unit(unit.nanometer), dtype=np.float64
        )

        try:
            if self.config.solvent == "gbn2":
                system = forcefield.createSystem(
                    modeller.topology,
                    nonbondedMethod=app.NoCutoff,
                    constraints=app.HBonds,
                    rigidWater=True,
                )
            else:
                system = forcefield.createSystem(
                    modeller.topology,
                    nonbondedMethod=app.PME,
                    nonbondedCutoff=_PME_CUTOFF_NM * unit.nanometer,
                    constraints=app.HBonds,
                    hydrogenMass=self.config.hmr_mass_amu * unit.amu,
                    rigidWater=True,
                )
        except ValueError as exc:
            raise ValidationError(
                f"Failed to create OpenMM system: {exc}",
                hint="Verify residue templates and protonation/disulfide chemistry in the input structure.",
            ) from exc

        _add_positional_restraints(
            openmm_mod=openmm,
            system=system,
            solute_residues=solute_residues_omm,
            ref_positions_nm=ref_positions_nm,
            prepared=prepared,
            active_region=resolved_active,
            config=self.config,
        )

        integrator = openmm.LangevinMiddleIntegrator(
            self.config.temperature_kelvin * unit.kelvin,
            self.config.friction_per_ps / unit.picosecond,
            self.config.effective_timestep_fs * unit.femtoseconds,
        )
        integrator.setRandomNumberSeed(_openmm_nonzero_seed(self.config.seed, 0))

        platform, platform_props = _select_openmm_platform(openmm, target_device)
        simulation = app.Simulation(
            modeller.topology, system, integrator, platform, platform_props
        )
        simulation.context.setPositions(modeller.positions)
        simulation.minimizeEnergy()
        simulation.context.setVelocitiesToTemperature(
            self.config.temperature_kelvin * unit.kelvin,
            _openmm_nonzero_seed(self.config.seed, 1),
        )

        cfg_eq_steps = self.config.equilibration_steps
        cfg_prod_steps = self.config.production_steps
        assert cfg_eq_steps is not None and cfg_prod_steps is not None
        eq_steps = int(cfg_eq_steps)
        if self.config.solvent == "gbn2":
            if eq_steps > 0:
                simulation.step(eq_steps)
        else:
            nvt_steps = eq_steps // 2
            npt_steps = eq_steps - nvt_steps
            if nvt_steps > 0:
                simulation.step(nvt_steps)
            barostat = openmm.MonteCarloBarostat(
                _BAROSTAT_PRESSURE_BAR * unit.bar,
                self.config.temperature_kelvin * unit.kelvin,
                _BAROSTAT_FREQUENCY,
            )
            barostat.setRandomNumberSeed(_openmm_nonzero_seed(self.config.seed, 2))
            system.addForce(barostat)
            simulation.context.reinitialize(preserveState=True)
            if npt_steps > 0:
                simulation.step(npt_steps)

        prod_steps = int(cfg_prod_steps)
        checkpoints = np.linspace(0, prod_steps, self.config.num_frames + 1, dtype=np.int64)[1:]
        prev_step = 0
        frames_ang: list[np.ndarray] = []
        enforce_pbc = self.config.solvent == "tip3pfb"

        for target_step in checkpoints.tolist():
            delta = int(target_step) - prev_step
            if delta > 0:
                simulation.step(delta)
            prev_step = int(target_step)

            state = simulation.context.getState(
                getPositions=True,
                enforcePeriodicBox=enforce_pbc,
            )
            solute_nm = np.asarray(
                state.getPositions(asNumpy=True).value_in_unit(unit.nanometer),
                dtype=np.float64,
            )[:n_solute_atoms]

            if enforce_pbc:
                box_nm = np.asarray(
                    state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer),
                    dtype=np.float64,
                )
                solute_nm = _reimage_solute_frame_nm(
                    solute_nm,
                    box_nm,
                    paratope_atom_mask,
                    paratope_components,
                    non_paratope_components,
                )

            frames_ang.append(solute_nm * _NM_TO_ANGSTROM)

        return solute_spec, np.stack(frames_ang, axis=0)

    def generate(
        self,
        prepared: PreparedComplex,
        device: torch.device,
        *,
        active_region: frozenset[int] | None = None,
        cache: EnsembleCache | None = None,
    ) -> EnsembleResult:
        """Generate or load a WT PoseStack ensemble via restrained OpenMM MD + tmol settle."""
        if not isinstance(prepared, PreparedComplex):
            raise TypeError(
                f"prepared must be a PreparedComplex, got {type(prepared).__name__}."
            )
        if cache is not None and not isinstance(cache, EnsembleCache):
            raise TypeError(f"cache must be an EnsembleCache or None, got {type(cache).__name__}.")

        target_device = _coerce_device(device)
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

        solute_spec, frames_ang = self._run_openmm_md(
            prepared=prepared,
            resolved_active=resolved_active,
            target_device=target_device,
        )
        init_ps = _solute_frames_to_pose_stack(
            prepared=prepared,
            solute_residues=solute_spec,
            coords_frames_ang=frames_ang,
            device=target_device,
        )
        settled_ps = _settle_built_pose_stack(
            prepared,
            init_ps,
            settle_max_iter=self.config.settle_max_iter,
            target_device=target_device,
        )
        frame_energies = evaluate_pose_stack_energies(settled_ps, target_device)

        if cache is not None:
            assert cache_key is not None
            cache.put(
                cache_key,
                prepared,
                settled_ps,
                frame_energies,
                metadata={
                    "protocol": self.config.protocol.value,
                    "solvent": self.config.solvent,
                },
            )

        return EnsembleResult(
            pose_stack=settled_ps,
            frame_energies=frame_energies,
            active_region_indices=resolved_active,
            cache_key=cache_key,
            cache_hit=False,
            phase2_override={},
        )


class OpenMMMdFastRelaxGenerator:
    """Protocol D Phase-1 generator: shares Protocol A MD ensemble and adds Phase-2 fa_rep_ramp."""

    def __init__(self, config: OpenMMMdFastRelaxConfig | None = None) -> None:
        if config is None:
            config = OpenMMMdFastRelaxConfig()
        if not isinstance(config, OpenMMMdFastRelaxConfig):
            raise TypeError(
                f"config must be an OpenMMMdFastRelaxConfig, got {type(config).__name__}."
            )
        self.config = config

    def generate(
        self,
        prepared: PreparedComplex,
        device: torch.device,
        *,
        active_region: frozenset[int] | None = None,
        cache: EnsembleCache | None = None,
    ) -> EnsembleResult:
        """Reuse Protocol A Phase-1 MD ensemble (and cache) and configure Phase-2 fa_rep_ramp."""
        base_result = OpenMMMdGenerator(self.config.md_config).generate(
            prepared,
            device,
            active_region=active_region,
            cache=cache,
        )
        return replace(
            base_result,
            phase2_override={"fa_rep_ramp": self.config.fa_rep_ramp},
        )


__all__ = ["OpenMMMdFastRelaxGenerator", "OpenMMMdGenerator"]
