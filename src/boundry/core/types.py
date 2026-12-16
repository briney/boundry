"""Chemical-block-agnostic core data models and mutation specification parsers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from boundry.core.errors import ValidationError

AA_1TO3: dict[str, str] = {
    "A": "ALA",
    "C": "CYS",
    "D": "ASP",
    "E": "GLU",
    "F": "PHE",
    "G": "GLY",
    "H": "HIS",
    "I": "ILE",
    "K": "LYS",
    "L": "LEU",
    "M": "MET",
    "N": "ASN",
    "P": "PRO",
    "Q": "GLN",
    "R": "ARG",
    "S": "SER",
    "T": "THR",
    "V": "VAL",
    "W": "TRP",
    "Y": "TYR",
}

_MUTATION_BODY_RE = re.compile(
    r"^([A-Za-z]{3}|[A-Za-z])(-?\d+)([A-Za-z]?)([A-Za-z][A-Za-z0-9]{2}|[A-Za-z])$"
)


class HetatmPolicy(StrEnum):
    """Policy governing non-water HETATM blocks near the binding interface."""

    STRICT = "strict"
    WARN_AND_STRIP = "warn_and_strip"
    PRESERVE = "preserve"


@dataclass(frozen=True)
class ResidueId:
    """Lossless residue/block identifier supporting negative resseq and insertion codes."""

    chain: str
    resseq: int
    icode: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "chain", self.chain.strip())
        object.__setattr__(self, "icode", self.icode.strip())

    def format(self) -> str:
        """Format as canonical '<chain>:<resseq><icode>' string."""
        return f"{self.chain}:{self.resseq}{self.icode}"

    def __str__(self) -> str:
        return self.format()


@dataclass(frozen=True)
class CovalentLink:
    """Explicit inter-block covalent bond (e.g., disulfide or glycosidic linkage)."""

    block_a: int
    atom_a: str
    block_b: int
    atom_b: str
    link_type: str


@dataclass(frozen=True)
class Mutation:
    """Single-site chemical-block substitution."""

    residue_id: ResidueId
    wt_block: str
    mut_block: str

    def to_dict(self) -> dict[str, str | int]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "residue_id": self.residue_id.format(),
            "chain": self.residue_id.chain,
            "resseq": self.residue_id.resseq,
            "icode": self.residue_id.icode,
            "wt_block": self.wt_block,
            "mut_block": self.mut_block,
        }


@dataclass(frozen=True)
class MutationSet:
    """One or more simultaneous substitutions evaluated together."""

    mutations: tuple[Mutation, ...]
    label: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "label": self.label,
            "mutations": [m.to_dict() for m in self.mutations],
        }


def _resolve_block_name(token: str, role: str, spec: str) -> str:
    """Convert 1-letter standard AA shorthand to 3-letter name; uppercase 3-letter blocks."""
    upper = token.upper()
    if len(upper) == 1:
        block = AA_1TO3.get(upper)
        if block is None:
            raise ValidationError(
                f"Unknown 1-letter {role} amino acid '{token}' in mutation '{spec}'.",
                hint=(
                    "Use one of the 20 standard 1-letter amino-acid codes "
                    "(ACDEFGHIKLMNPQRSTVWY) or a 3-letter chemical-block name."
                ),
            )
        return block
    if len(upper) == 3:
        return upper
    raise ValidationError(
        f"Invalid {role} block '{token}' in mutation '{spec}'.",
        hint="Specify a 1-letter amino acid or 3-letter chemical-block name.",
    )


def parse_mutation(spec: str) -> Mutation:
    """Parse '<chain>:<wt><resseq>[<icode>]<mut>' into a chemical-block Mutation."""
    cleaned = spec.strip()
    if ":" not in cleaned:
        raise ValidationError(
            f"Invalid mutation specification '{spec}': missing ':' chain separator.",
            hint="Use '<chain>:<wt><resseq>[<icode>]<mut>', e.g. 'H:Y100AW' or 'H:TYR100ATRP'.",
        )

    chain, body = cleaned.split(":", 1)
    chain = chain.strip()
    body = body.strip()
    if not chain:
        raise ValidationError(
            f"Invalid mutation specification '{spec}': empty chain identifier.",
            hint="Prefix the mutation with a chain ID, e.g. 'H:Y100AW'.",
        )

    match = _MUTATION_BODY_RE.fullmatch(body)
    if match is None:
        raise ValidationError(
            f"Invalid mutation specification '{spec}'.",
            hint="Use '<chain>:<wt><resseq>[<icode>]<mut>', e.g. 'H:Y100AW' or 'A:G-2A'.",
        )

    wt_raw, resseq_raw, icode, mut_raw = match.groups()
    wt_block = _resolve_block_name(wt_raw, "wild-type", spec)
    mut_block = _resolve_block_name(mut_raw, "mutant", spec)
    residue_id = ResidueId(chain=chain, resseq=int(resseq_raw), icode=icode)
    return Mutation(residue_id=residue_id, wt_block=wt_block, mut_block=mut_block)


def parse_mutation_set(spec: str, *, label: str | None = None) -> MutationSet:
    """Parse a comma-separated list of mutations into a MutationSet."""
    cleaned = spec.strip()
    if not cleaned:
        raise ValidationError(
            "Empty mutation set specification.",
            hint="Provide one or more comma-separated mutations, e.g. 'H:Y100AW,L:S91A'.",
        )

    raw_items = [item.strip() for item in cleaned.split(",")]
    if any(not item for item in raw_items):
        raise ValidationError(
            f"Malformed mutation set '{spec}': empty entry between commas.",
            hint="Remove leading, trailing, or consecutive commas.",
        )

    mutations = tuple(parse_mutation(item) for item in raw_items)
    seen: set[ResidueId] = set()
    for mut in mutations:
        if mut.residue_id in seen:
            raise ValidationError(
                f"Duplicate target residue {mut.residue_id.format()} in mutation set '{spec}'.",
                hint="Each residue may appear at most once in a single MutationSet.",
            )
        seen.add(mut.residue_id)

    return MutationSet(mutations=mutations, label=label)


@dataclass(frozen=True)
class ComplexSpec:
    """Input structure and antibody/antigen partner chain specification."""

    structure_path: Path
    paratope_chains: tuple[str, ...]
    antigen_chains: tuple[str, ...]
    crop_mode: Literal["none", "chains", "domains"] = "chains"
    crop_radius_angstrom: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.structure_path, Path):
            object.__setattr__(self, "structure_path", Path(self.structure_path))


@dataclass(frozen=True)
class DdGResult:
    """Predicted interface ddG, monomer stability delta, and per-term decomposition."""

    mutation_set: MutationSet
    ddg_raw: float
    ddg_gam: float | None
    ddg_stability_raw: float
    ddg_std: float
    ddg_sem: float
    ddg_median: float
    per_frame_ddg: list[float]
    per_term_interface_deltas: dict[str, float]
    per_term_stability_deltas: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "mutation_set": self.mutation_set.to_dict(),
            "ddg_raw": self.ddg_raw,
            "ddg_gam": self.ddg_gam,
            "ddg_stability_raw": self.ddg_stability_raw,
            "ddg_std": self.ddg_std,
            "ddg_sem": self.ddg_sem,
            "ddg_median": self.ddg_median,
            "per_frame_ddg": list(self.per_frame_ddg),
            "per_term_interface_deltas": dict(self.per_term_interface_deltas),
            "per_term_stability_deltas": dict(self.per_term_stability_deltas),
        }


@dataclass(frozen=True)
class PreflightReport:
    """Fast CPU validation summary before committing GPU scoring."""

    structure_path: str
    num_blocks: int
    num_atoms: int
    num_mutations: int
    num_unique_shells: int
    recommended_max_poses_per_batch: int
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "structure_path": self.structure_path,
            "num_blocks": self.num_blocks,
            "num_atoms": self.num_atoms,
            "num_mutations": self.num_mutations,
            "num_unique_shells": self.num_unique_shells,
            "recommended_max_poses_per_batch": self.recommended_max_poses_per_batch,
            "warnings": list(self.warnings),
        }
