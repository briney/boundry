"""Lossless mapping between PDB/mmCIF residue numbering and contiguous block indices."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import biotite.structure as struc
import numpy as np
from biotite.structure.io.pdb import PDBFile
from biotite.structure.segments import get_segment_starts

from boundry.core.errors import ResidueNotFoundError, ValidationError
from boundry.core.types import ResidueId


def residue_starts(
    atom_array: struc.AtomArray | struc.AtomArrayStack,
    *,
    add_exclusive_stop: bool = False,
) -> np.ndarray:
    """Return residue start indices splitting on res_name and optional sym_id.

    Uses ``biotite.structure.segments.get_segment_starts`` directly so ``core``
    matches native Biotite 2.0.0 semantics even if ``atomworks`` monkey-patches
    ``biotite.structure.get_residue_starts``.
    """
    categories = ["chain_id", "res_id", "ins_code", "res_name"]
    if "sym_id" in atom_array.get_annotation_categories():
        categories.append("sym_id")
    return get_segment_starts(
        atom_array,
        add_exclusive_stop=add_exclusive_stop,
        equal_categories=categories,
    )


class NumberingMap:
    """Order-preserving bidirectional map between ResidueId and contiguous block index."""

    def __init__(
        self,
        residue_ids: tuple[ResidueId, ...],
        block_types: tuple[str, ...],
    ) -> None:
        if len(residue_ids) != len(block_types):
            raise ValueError(
                f"residue_ids ({len(residue_ids)}) and block_types ({len(block_types)}) must have equal length."
            )
        self._residue_ids = residue_ids
        self._block_types = block_types
        self._index_by_residue_id: dict[ResidueId, int] = {
            rid: idx for idx, rid in enumerate(residue_ids)
        }

    @classmethod
    def from_atom_array(cls, atom_array: struc.AtomArray) -> NumberingMap:
        """Construct a NumberingMap preserving exact array-order block indices."""
        if atom_array.array_length() == 0:
            return cls(residue_ids=(), block_types=())

        starts = residue_starts(atom_array)
        residue_ids: list[ResidueId] = []
        block_types: list[str] = []
        seen: set[ResidueId] = set()

        for start in starts:
            rid = ResidueId(
                chain=str(atom_array.chain_id[start]).strip(),
                resseq=int(atom_array.res_id[start]),
                icode=str(atom_array.ins_code[start]).strip(),
            )
            if rid in seen:
                raise ValidationError(
                    f"Duplicate residue identifier {rid.format()} in structure.",
                    hint="Ensure alternate locations and non-contiguous duplicate residue records are resolved.",
                )
            seen.add(rid)
            residue_ids.append(rid)
            block_types.append(str(atom_array.res_name[start]).strip().upper())

        return cls(residue_ids=tuple(residue_ids), block_types=tuple(block_types))

    @property
    def block_types(self) -> tuple[str, ...]:
        """Tuple of uppercase chemical-block names indexed by block_idx."""
        return self._block_types

    @property
    def residue_ids(self) -> tuple[ResidueId, ...]:
        """Tuple of ResidueId records indexed by block_idx."""
        return self._residue_ids

    def __len__(self) -> int:
        return len(self._residue_ids)

    def __contains__(self, residue_id: ResidueId) -> bool:
        return residue_id in self._index_by_residue_id

    def to_index(self, residue_id: ResidueId) -> int:
        """Map a ResidueId to its 0-based block index."""
        idx = self._index_by_residue_id.get(residue_id)
        if idx is None:
            raise ResidueNotFoundError(
                f"Residue {residue_id.format()} not found in structure.",
                hint="Verify chain ID, residue number, and insertion code against the input structure.",
            )
        return idx

    def to_residue_id(self, block_idx: int) -> ResidueId:
        """Map a 0-based block index back to its original ResidueId."""
        if not (0 <= block_idx < len(self._residue_ids)):
            raise IndexError(
                f"Block index {block_idx} out of range [0, {len(self._residue_ids)})."
            )
        return self._residue_ids[block_idx]

    def write_pdb(
        self,
        atom_array: struc.AtomArray,
        coords: np.ndarray | Any,
        path: Path | str,
    ) -> None:
        """Write coordinates back to a PDB file while preserving original numbering and HETATMs."""
        detach_fn = getattr(coords, "detach", None)
        raw_coords = detach_fn().cpu().numpy() if callable(detach_fn) else coords
        coords_arr = np.asarray(raw_coords, dtype=np.float32)
        expected_shape = (atom_array.array_length(), 3)
        if coords_arr.shape != expected_shape:
            raise ValueError(
                f"Expected coords shape {expected_shape}, got {coords_arr.shape}."
            )

        out_array = atom_array.copy()
        out_array.coord = coords_arr

        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pdb_file = PDBFile()
        pdb_file.set_structure(out_array)
        pdb_file.write(out_path)
