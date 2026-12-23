"""Mode 3 high-throughput streaming Parquet/Arrow oracle dataset generator."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from numbers import Integral, Real
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import torch

from boundry.benchmarks.runner import (
    _atomic_write_json,
    _is_per_complex_failure,
    _sanitize_filename_token,
)
from boundry.core.cache import EnsembleCache
from boundry.core.errors import RuntimeEnvironmentError, ValidationError
from boundry.core.prep import PreparedComplex, prepare_complex, validate_mutation_set
from boundry.core.types import (
    ComplexSpec,
    DdGResult,
    HetatmPolicy,
    Mutation,
    MutationSet,
    ResidueId,
    parse_mutation_set,
)
from boundry.ensembles._glycam import validate_openmm_nonpolymers
from boundry.ensembles.base import ProtocolConfig, RuntimeMode, parse_protocol_config
from boundry.scoring.phase2 import (
    Phase2Config,
    score_phase2_ensemble,
    validate_phase2_mutation_targets,
)
from boundry.workflows.design import (
    STANDARD_AMINO_ACIDS_3,
    LiabilityFilterConfig,
    enumerate_single_site_mutations,
    normalize_allowed_amino_acids,
    parse_residue_id,
    resolve_designable_positions,
)
from boundry.workflows.score import (
    DEFAULT_FUNNEL_FRACTION,
    DEFAULT_MIN_PROMOTED,
    PreparedScoringPlan,
    ScoringPlan,
    _detect_runtime_or_raise,
    _generate_from_prepared,
    _require_openmm_runtime,
    _require_tmol_runtime,
    resolve_scoring_mode,
)

if TYPE_CHECKING:
    import pyarrow as pa

ORACLE_SCHEMA_VERSION = "2.0"

OracleScanPolicy = Literal["explicit", "paratope_saturation", "interface_saturation"]

ORACLE_COLUMN_NAMES: tuple[str, ...] = (
    "complex_id",
    "structure_path",
    "paratope_chains",
    "antigen_chains",
    "protocol_id",
    "num_frames",
    "mutations",
    "mutation_list",
    "num_mutations",
    "ddg_raw",
    "ddg_stability_raw",
    "ddg_std",
    "ddg_sem",
    "ddg_median",
    "per_term_interface_deltas",
    "per_term_stability_deltas",
)

_STRUCTURE_SUFFIXES: frozenset[str] = frozenset(
    (".pdb", ".ent", ".cif", ".mmcif", ".pdbx", ".bcif")
)
_MANIFEST_TEXT_SUFFIXES: frozenset[str] = frozenset(
    (".json", ".jsonl", ".ndjson", ".csv", ".tsv")
)
_MANIFEST_PARQUET_SUFFIXES: frozenset[str] = frozenset((".parquet", ".pq"))
_PDB_RECORD_PREFIXES: tuple[str, ...] = (
    "ATOM  ",
    "HETATM",
    "HEADER",
    "TITLE ",
    "COMPND",
    "REMARK",
    "CRYST1",
    "MODEL ",
    "SEQRES",
    "DBREF ",
)
_MMCIF_LINE_PREFIXES: tuple[str, ...] = (
    "data_",
    "loop_",
    "_atom_site.",
    "_entry.id",
)
_VALID_SCAN_POLICIES: frozenset[str] = frozenset(
    ("explicit", "paratope_saturation", "interface_saturation")
)
_VALID_ERROR_POLICIES: frozenset[str] = frozenset(("record", "raise"))
_VALID_CROP_MODES: frozenset[str] = frozenset(("none", "chains", "domains"))
_REQUIRED_MANIFEST_FIELDS: tuple[str, ...] = (
    "complex_id",
    "structure_path",
    "paratope_chains",
    "antigen_chains",
)


def _require_pyarrow() -> tuple[Any, Any]:
    """Lazily import pyarrow and pyarrow.parquet, raising RuntimeEnvironmentError if absent."""
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeEnvironmentError(
            "pyarrow is required for Mode 3 oracle Parquet/Arrow operations, but it is not installed.",
            hint="Install pyarrow in the active Python environment (e.g., pip install pyarrow).",
        ) from exc
    return pa, pq


def build_oracle_arrow_schema() -> pa.Schema:
    """Build the canonical Mode 3 Arrow schema for oracle Parquet datasets."""
    pa, _ = _require_pyarrow()
    return pa.schema(
        [
            pa.field("complex_id", pa.string(), nullable=False),
            pa.field("structure_path", pa.string(), nullable=False),
            pa.field("paratope_chains", pa.list_(pa.string()), nullable=False),
            pa.field("antigen_chains", pa.list_(pa.string()), nullable=False),
            pa.field("protocol_id", pa.string(), nullable=False),
            pa.field("num_frames", pa.int32(), nullable=False),
            pa.field("mutations", pa.string(), nullable=False),
            pa.field("mutation_list", pa.list_(pa.string()), nullable=False),
            pa.field("num_mutations", pa.int32(), nullable=False),
            pa.field("ddg_raw", pa.float64(), nullable=False),
            pa.field("ddg_stability_raw", pa.float64(), nullable=False),
            pa.field("ddg_std", pa.float64(), nullable=False),
            pa.field("ddg_sem", pa.float64(), nullable=False),
            pa.field("ddg_median", pa.float64(), nullable=False),
            pa.field(
                "per_term_interface_deltas",
                pa.map_(pa.string(), pa.float64()),
                nullable=False,
            ),
            pa.field(
                "per_term_stability_deltas",
                pa.map_(pa.string(), pa.float64()),
                nullable=False,
            ),
        ]
    )


def _validate_non_empty_path(value: Any, *, name: str) -> Path:
    if isinstance(value, Path):
        if not str(value).strip():
            raise ValidationError(
                f"{name} cannot be empty.",
                hint=f"Provide a valid filesystem path for {name}.",
            )
        return value
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            raise ValidationError(
                f"{name} cannot be empty.",
                hint=f"Provide a valid filesystem path for {name}.",
            )
        return Path(cleaned)
    raise ValidationError(
        f"{name} must be a Path or str, got {type(value).__name__}.",
        hint=f"Provide a valid filesystem path for {name}.",
    )


def _validate_optional_path(value: Any, *, name: str) -> Path | None:
    if value is None:
        return None
    return _validate_non_empty_path(value, name=name)


def _validate_int_bound(value: Any, *, name: str, min_val: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValidationError(
            f"{name} must be an integer, got {type(value).__name__}.",
            hint=f"Specify an integer >= {min_val} for {name}.",
        )
    ival = int(value)
    if ival < min_val:
        raise ValidationError(
            f"{name} must be >= {min_val}, got {ival}.",
            hint=f"Specify an integer >= {min_val} for {name}.",
        )
    return ival


def _validate_finite_float(
    value: Any,
    *,
    name: str,
    strictly_positive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
        raise ValidationError(
            f"{name} must be a finite real number, got {value!r}.",
            hint=f"Provide a finite number for {name}.",
        )
    fval = float(value)
    if strictly_positive and fval <= 0.0:
        raise ValidationError(
            f"{name} must be positive, got {fval!r}.",
            hint=f"Provide a positive value for {name}.",
        )
    return fval


def _coerce_hetatm_policy(value: Any) -> HetatmPolicy:
    if isinstance(value, HetatmPolicy):
        return value
    if isinstance(value, str):
        try:
            return HetatmPolicy(value.strip().lower())
        except ValueError as exc:
            raise ValidationError(
                f"Unsupported hetatm_policy {value!r}.",
                hint="Choose 'strict', 'warn_and_strip', 'preserve_glycans', or 'preserve'.",
            ) from exc
    raise ValidationError(
        f"hetatm_policy must be a HetatmPolicy or str, got {type(value).__name__}.",
        hint="Choose 'strict', 'warn_and_strip', 'preserve_glycans', or 'preserve'.",
    )


def _ensure_writable_dir(path: Path, *, name: str) -> Path:
    if path.exists() and not path.is_dir():
        raise ValidationError(
            f"{name} path '{path}' exists and is not a directory.",
            hint=f"Specify a writable directory path for {name}.",
        )
    return path


def _reject_json_constant(token: str) -> Any:
    raise ValidationError(
        f"Invalid non-finite JSON constant {token!r} in oracle manifest.",
        hint="Oracle manifest files must contain only finite JSON values.",
    )


def _format_mutation(mut: Mutation) -> str:
    return f"{mut.residue_id.format()}:{mut.wt_block.upper()}->{mut.mut_block.upper()}"


def _format_mutation_list(mut_set: MutationSet) -> list[str]:
    return [_format_mutation(m) for m in mut_set.mutations]


def _format_mutation_set(mut_set: MutationSet) -> str:
    return ",".join(_format_mutation_list(mut_set))


def _mutation_set_canonical_key(
    mut_set: MutationSet,
) -> frozenset[tuple[ResidueId, str, str]]:
    return frozenset(
        (m.residue_id, m.wt_block.upper(), m.mut_block.upper())
        for m in mut_set.mutations
    )


def _deduplicate_mutation_sets(
    mutation_sets: Sequence[MutationSet],
) -> list[MutationSet]:
    deduped: list[MutationSet] = []
    seen: set[frozenset[tuple[ResidueId, str, str]]] = set()
    for mut_set in mutation_sets:
        key = _mutation_set_canonical_key(mut_set)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(mut_set)
    return deduped


def _compute_mutations_sha256(mutation_sets: Sequence[MutationSet]) -> str:
    hasher = hashlib.sha256()
    for mut_set in mutation_sets:
        hasher.update(_format_mutation_set(mut_set).encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def _part_filename(complex_id: str) -> str:
    return f"part_{_sanitize_filename_token(complex_id)}.parquet"


def detect_score_input_kind(path: Path | str) -> Literal["structure", "manifest"]:
    """Sniff whether an input file is a structure (PDB/mmCIF) or a multi-complex manifest."""
    resolved = _validate_non_empty_path(path, name="input")
    if not resolved.exists():
        raise ValidationError(
            f"Input file not found: '{resolved}'.",
            hint=(
                "Provide an existing structure (.pdb, .cif, .mmcif, .bcif) or "
                "manifest (.json, .jsonl, .csv, .tsv, .parquet) file."
            ),
        )
    if resolved.is_dir():
        raise ValidationError(
            f"Input path '{resolved}' is a directory, not a file.",
            hint=(
                "Provide a structure file (.pdb, .cif, .mmcif, .bcif) or "
                "a complex manifest file (.json, .jsonl, .csv, .tsv, .parquet)."
            ),
        )

    try:
        with resolved.open("rb") as handle:
            head_bytes = handle.read(4096)
    except OSError as exc:
        raise ValidationError(
            f"Failed to read input file '{resolved}': {exc}",
            hint="Verify file permissions and path.",
        ) from exc

    suffix = resolved.suffix.lower()
    if head_bytes.startswith(b"PAR1") or suffix in _MANIFEST_PARQUET_SUFFIXES:
        return "manifest"
    if suffix in _STRUCTURE_SUFFIXES:
        return "structure"
    if suffix in _MANIFEST_TEXT_SUFFIXES:
        return "manifest"

    head_text = head_bytes.decode("utf-8-sig", errors="ignore")
    stripped = head_text.lstrip()
    if stripped.startswith(("{", "[")) and any(
        token in head_text for token in ('"structure_path"', '"complex_id"', '"complexes"')
    ):
        return "manifest"

    non_empty_lines = [line for line in head_text.splitlines() if line.strip()]
    for line in non_empty_lines:
        if line.startswith(_PDB_RECORD_PREFIXES):
            return "structure"
        sline = line.lstrip()
        if sline.startswith(_MMCIF_LINE_PREFIXES):
            return "structure"

    if non_empty_lines:
        header_line = non_empty_lines[0]
        delimiter = "\t" if "\t" in header_line and "," not in header_line else ","
        header_cols = {
            tok.strip().strip('"').strip("'")
            for tok in header_line.split(delimiter)
        }
        if {"complex_id", "structure_path"}.issubset(header_cols):
            return "manifest"

    raise ValidationError(
        f"Could not determine whether '{resolved}' is a structure file or a manifest file.",
        hint=(
            "Pass a PDB/mmCIF structure (.pdb, .cif, .mmcif, .bcif) or a complex manifest "
            "(.json, .jsonl, .csv, .tsv, .parquet) containing 'complex_id' and 'structure_path'."
        ),
    )


@dataclass(frozen=True)
class OracleComplexEntry:
    """Single complex specification and mutation scan policy loaded from an oracle manifest."""

    complex_id: str
    complex_spec: ComplexSpec
    scan_policy: OracleScanPolicy = "paratope_saturation"
    mutations: tuple[MutationSet, ...] = ()
    designable_positions: tuple[ResidueId, ...] | None = None
    design_radius_angstrom: float = 6.0

    def __post_init__(self) -> None:
        if not isinstance(self.complex_id, str) or not self.complex_id.strip():
            raise ValidationError(
                f"complex_id must be a non-empty string, got {self.complex_id!r}.",
                hint="Assign a unique non-empty complex_id to every manifest entry.",
            )
        object.__setattr__(self, "complex_id", self.complex_id.strip())

        if not isinstance(self.complex_spec, ComplexSpec):
            raise TypeError(
                f"complex_spec must be a ComplexSpec, got {type(self.complex_spec).__name__}."
            )
        if not self.complex_spec.paratope_chains:
            raise ValidationError(
                f"Complex '{self.complex_id}' must specify at least one paratope chain.",
                hint="Provide non-empty paratope_chains (e.g. ['H', 'L']).",
            )
        if not self.complex_spec.antigen_chains:
            raise ValidationError(
                f"Complex '{self.complex_id}' must specify at least one antigen chain.",
                hint="Provide non-empty antigen_chains (e.g. ['A']).",
            )

        if self.scan_policy not in _VALID_SCAN_POLICIES:
            raise ValidationError(
                f"Unsupported scan_policy {self.scan_policy!r} for complex '{self.complex_id}'.",
                hint="Choose 'explicit', 'paratope_saturation', or 'interface_saturation'.",
            )

        if isinstance(self.mutations, (str, bytes)) or not isinstance(self.mutations, Sequence):
            raise ValidationError(
                f"mutations for complex '{self.complex_id}' must be a sequence of MutationSet objects.",
                hint="Pass a tuple of MutationSet objects.",
            )
        validated_muts: list[MutationSet] = []
        for idx, mut_set in enumerate(self.mutations):
            if not isinstance(mut_set, MutationSet):
                raise TypeError(
                    f"mutations[{idx}] for complex '{self.complex_id}' must be a MutationSet, "
                    f"got {type(mut_set).__name__}."
                )
            if not mut_set.mutations:
                raise ValidationError(
                    f"mutations[{idx}] for complex '{self.complex_id}' cannot be empty.",
                    hint="Provide at least one substitution per MutationSet.",
                )
            validated_muts.append(mut_set)
        muts_tuple = tuple(validated_muts)
        if self.scan_policy == "explicit" and not muts_tuple:
            raise ValidationError(
                f"Complex '{self.complex_id}' uses scan_policy='explicit' without mutations.",
                hint="Provide at least one mutation in 'mutations' or switch to a saturation scan_policy.",
            )
        if self.scan_policy != "explicit" and muts_tuple:
            raise ValidationError(
                f"Complex '{self.complex_id}' specifies explicit mutations with scan_policy='{self.scan_policy}'.",
                hint="Use scan_policy='explicit' when providing an explicit mutations list.",
            )
        object.__setattr__(self, "mutations", muts_tuple)

        if self.designable_positions is not None:
            if isinstance(self.designable_positions, (str, bytes)):
                raise ValidationError(
                    "designable_positions must be a sequence of ResidueId objects, not a bare string.",
                    hint="Pass a sequence such as (ResidueId('H', 100, 'A'),).",
                )
            if not isinstance(self.designable_positions, Sequence):
                raise TypeError(
                    f"designable_positions must be a sequence or None, got {type(self.designable_positions).__name__}."
                )
            parsed_pos = tuple(parse_residue_id(pos) for pos in self.designable_positions)
            if not parsed_pos:
                raise ValidationError(
                    f"designable_positions for complex '{self.complex_id}' cannot be empty when specified.",
                    hint="Provide at least one residue identifier or set designable_positions=None.",
                )
            object.__setattr__(self, "designable_positions", parsed_pos)

        object.__setattr__(
            self,
            "design_radius_angstrom",
            _validate_finite_float(
                self.design_radius_angstrom,
                name="design_radius_angstrom",
                strictly_positive=True,
            ),
        )


@dataclass(frozen=True)
class OracleConfig:
    """Configuration for a stateless, complex-sharded manifest scoring run."""

    manifest_path: Path | str
    output_dir: Path | str
    structures_dir: Path | str | None = None
    mode: RuntimeMode | None = None
    protocol: ProtocolConfig | str | None = None
    funnel_fraction: float = DEFAULT_FUNNEL_FRACTION
    phase2_config: Phase2Config | None = None
    cache_dir: Path | str | None = None
    shard_index: int = 0
    num_shards: int = 1
    allowed_amino_acids: tuple[str, ...] = STANDARD_AMINO_ACIDS_3
    liability_filter: LiabilityFilterConfig | None = None
    hetatm_policy: HetatmPolicy = HetatmPolicy.STRICT
    allow_interface_breaks: bool = False
    on_complex_error: Literal["record", "raise"] = "record"
    resume: bool = True
    device: str | torch.device | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "manifest_path",
            _validate_non_empty_path(self.manifest_path, name="manifest_path"),
        )
        object.__setattr__(
            self,
            "output_dir",
            _validate_non_empty_path(self.output_dir, name="output_dir"),
        )
        object.__setattr__(
            self,
            "structures_dir",
            _validate_optional_path(self.structures_dir, name="structures_dir"),
        )
        if self.phase2_config is not None and not isinstance(self.phase2_config, Phase2Config):
            raise TypeError(
                f"phase2_config must be a Phase2Config or None, got {type(self.phase2_config).__name__}."
            )
        object.__setattr__(
            self,
            "cache_dir",
            _validate_optional_path(self.cache_dir, name="cache_dir"),
        )

        num_shards = _validate_int_bound(self.num_shards, name="num_shards", min_val=1)
        shard_index = _validate_int_bound(self.shard_index, name="shard_index", min_val=0)
        if shard_index >= num_shards:
            raise ValidationError(
                f"shard_index ({shard_index}) must satisfy 0 <= shard_index < num_shards ({num_shards}).",
                hint=f"Specify shard_index in [0, {num_shards - 1}].",
            )
        object.__setattr__(self, "num_shards", num_shards)
        object.__setattr__(self, "shard_index", shard_index)

        object.__setattr__(
            self,
            "allowed_amino_acids",
            normalize_allowed_amino_acids(self.allowed_amino_acids),
        )
        if self.liability_filter is not None and not isinstance(
            self.liability_filter, LiabilityFilterConfig
        ):
            raise TypeError(
                "liability_filter must be a LiabilityFilterConfig or None, "
                f"got {type(self.liability_filter).__name__}."
            )
        object.__setattr__(self, "hetatm_policy", _coerce_hetatm_policy(self.hetatm_policy))
        if not isinstance(self.allow_interface_breaks, bool):
            raise TypeError(
                "allow_interface_breaks must be a bool, "
                f"got {type(self.allow_interface_breaks).__name__}."
            )
        if self.on_complex_error not in _VALID_ERROR_POLICIES:
            raise ValidationError(
                f"Invalid on_complex_error {self.on_complex_error!r}.",
                hint="Choose 'record' or 'raise'.",
            )
        if not isinstance(self.resume, bool):
            raise TypeError(f"resume must be a bool, got {type(self.resume).__name__}.")
        if self.device is not None and not isinstance(self.device, (str, torch.device)):
            raise TypeError(
                f"device must be a str, torch.device, or None, got {type(self.device).__name__}."
            )
        if isinstance(self.seed, bool) or not isinstance(self.seed, Integral):
            raise ValidationError(
                f"seed must be an integer, got {type(self.seed).__name__}.",
                hint="Specify an integer RNG seed.",
            )
        object.__setattr__(self, "seed", int(self.seed))
        plan = resolve_scoring_mode(
            mode=self.mode,
            protocol=self.protocol,
            funnel_fraction=self.funnel_fraction,
        )
        if self.mode is not None:
            object.__setattr__(self, "mode", plan.mode)
        object.__setattr__(self, "funnel_fraction", float(self.funnel_fraction))


@dataclass(frozen=True)
class OracleShardPreflight:
    """Fast CPU preflight report summarizing a Mode 3 oracle shard."""

    manifest_path: str
    total_complexes: int
    shard_complexes: int
    estimated_shard_mutations: int
    protocol_id: str
    num_frames: int
    shard_index: int
    num_shards: int

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable preflight dictionary."""
        return {
            "manifest_path": self.manifest_path,
            "total_complexes": int(self.total_complexes),
            "shard_complexes": int(self.shard_complexes),
            "estimated_shard_mutations": int(self.estimated_shard_mutations),
            "protocol_id": self.protocol_id,
            "num_frames": int(self.num_frames),
            "shard_index": int(self.shard_index),
            "num_shards": int(self.num_shards),
        }


@dataclass(frozen=True)
class OracleShardSummary:
    """Execution summary returned by run_oracle_shard."""

    output_dir: Path
    shard_parquet_path: Path | None
    shard_index: int
    num_shards: int
    completed_complexes: int
    skipped_complexes: int
    failed_complexes: int
    total_rows_written: int
    part_paths: tuple[Path, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable shard execution summary."""
        return {
            "output_dir": str(self.output_dir),
            "shard_parquet_path": (
                None if self.shard_parquet_path is None else str(self.shard_parquet_path)
            ),
            "shard_index": int(self.shard_index),
            "num_shards": int(self.num_shards),
            "completed_complexes": int(self.completed_complexes),
            "skipped_complexes": int(self.skipped_complexes),
            "failed_complexes": int(self.failed_complexes),
            "total_rows_written": int(self.total_rows_written),
            "part_paths": [str(p) for p in self.part_paths],
        }


def _split_delimited_tokens(raw: str, *, field_name: str, context: str) -> list[str]:
    cleaned = raw.strip()
    if not cleaned:
        return []
    if cleaned.startswith("["):
        try:
            parsed = json.loads(cleaned, parse_constant=_reject_json_constant)
        except json.JSONDecodeError as exc:
            raise ValidationError(
                f"Malformed JSON array in '{field_name}' ({context}): {exc}",
                hint=f"Provide a valid JSON list or delimited string for '{field_name}'.",
            ) from exc
        if not isinstance(parsed, list):
            raise ValidationError(
                f"Field '{field_name}' ({context}) must be a list of strings.",
                hint=f"Provide a JSON list or delimited string for '{field_name}'.",
            )
        tokens: list[str] = []
        for idx, item in enumerate(parsed):
            if not isinstance(item, str) or not item.strip():
                raise ValidationError(
                    f"Field '{field_name}[{idx}]' ({context}) must be a non-empty string.",
                    hint=f"Ensure every entry in '{field_name}' is a non-empty string.",
                )
            tokens.append(item.strip())
        return tokens

    delimiter = ";" if ";" in cleaned else ","
    parts = [part.strip() for part in cleaned.split(delimiter)]
    if any(not part for part in parts):
        raise ValidationError(
            f"Malformed '{field_name}' value {raw!r} ({context}): empty item between delimiters.",
            hint=f"Remove leading, trailing, or consecutive '{delimiter}' delimiters.",
        )
    return parts


def _parse_manifest_chains(raw: Any, *, field_name: str, context: str) -> tuple[str, ...]:
    if raw is None:
        raise ValidationError(
            f"Missing required field '{field_name}' ({context}).",
            hint=f"Specify non-empty '{field_name}' for every complex in the oracle manifest.",
        )
    if isinstance(raw, str):
        tokens = _split_delimited_tokens(raw, field_name=field_name, context=context)
    elif isinstance(raw, Sequence) and not isinstance(raw, bytes):
        tokens = []
        for idx, item in enumerate(raw):
            if not isinstance(item, str) or not item.strip():
                raise ValidationError(
                    f"Invalid '{field_name}[{idx}]' ({context}): expected non-empty string, got {item!r}.",
                    hint=f"Provide non-empty chain IDs for '{field_name}', e.g. ['H', 'L'].",
                )
            tokens.append(item.strip())
    else:
        raise ValidationError(
            f"Field '{field_name}' ({context}) must be a list of chain IDs or delimited string, "
            f"got {type(raw).__name__}.",
            hint=f"Specify '{field_name}' such as ['H', 'L'] or 'H,L'.",
        )
    if not tokens:
        raise ValidationError(
            f"Field '{field_name}' ({context}) cannot be empty.",
            hint=f"Specify at least one chain ID in '{field_name}'.",
        )
    return tuple(tokens)


def _parse_manifest_mutations(raw: Any, *, context: str) -> tuple[MutationSet, ...]:
    if raw is None:
        return ()
    if isinstance(raw, str):
        cleaned = raw.strip()
        if not cleaned:
            return ()
        if cleaned.startswith("["):
            try:
                parsed = json.loads(cleaned, parse_constant=_reject_json_constant)
            except json.JSONDecodeError as exc:
                raise ValidationError(
                    f"Malformed JSON array in 'mutations' ({context}): {exc}",
                    hint="Provide a JSON list of mutation strings or semicolon-separated mutation sets.",
                ) from exc
            if not isinstance(parsed, list):
                raise ValidationError(
                    f"Field 'mutations' ({context}) must be a list of mutation specs.",
                    hint="Provide e.g. ['H:A3W', 'H:A3W,H:D4A'].",
                )
            items: Sequence[Any] = parsed
        else:
            groups = [group.strip() for group in cleaned.split(";")]
            if any(not group for group in groups):
                raise ValidationError(
                    f"Malformed 'mutations' specification {raw!r} ({context}): empty entry between semicolons.",
                    hint="Use ';' between mutation sets and ',' within multi-site mutation sets.",
                )
            items = groups
    elif isinstance(raw, Sequence) and not isinstance(raw, bytes):
        items = raw
    else:
        raise ValidationError(
            f"Field 'mutations' ({context}) must be a sequence or string, got {type(raw).__name__}.",
            hint="Provide a list of mutation specs (e.g. ['H:A3W']) or semicolon-separated string.",
        )

    parsed_sets: list[MutationSet] = []
    for idx, item in enumerate(items):
        if isinstance(item, MutationSet):
            parsed_sets.append(item)
        elif isinstance(item, str):
            parsed_sets.append(parse_mutation_set(item))
        else:
            raise ValidationError(
                f"mutations[{idx}] ({context}) must be a mutation string, got {type(item).__name__}.",
                hint="Provide mutation specs such as 'H:A3W' or 'H:A3W,H:D4A'.",
            )
    return tuple(parsed_sets)


def _parse_manifest_positions(
    raw: Any,
    *,
    from_csv: bool,
    context: str,
) -> tuple[ResidueId, ...] | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        cleaned = raw.strip()
        if not cleaned:
            if from_csv:
                return None
            raise ValidationError(
                f"designable_positions ({context}) cannot be an empty string.",
                hint="Provide residue identifiers such as ['H:100A'] or omit/null the field.",
            )
        tokens = _split_delimited_tokens(
            cleaned, field_name="designable_positions", context=context
        )
        if not tokens:
            raise ValidationError(
                f"designable_positions ({context}) cannot be empty when explicitly specified.",
                hint="Provide residue identifiers such as ['H:100A'] or omit/null the field.",
            )
        return tuple(parse_residue_id(tok) for tok in tokens)
    if isinstance(raw, Sequence) and not isinstance(raw, bytes):
        if len(raw) == 0:
            raise ValidationError(
                f"designable_positions ({context}) cannot be empty when explicitly specified.",
                hint="Provide residue identifiers such as ['H:100A'] or set designable_positions to null.",
            )
        parsed: list[ResidueId] = []
        for idx, item in enumerate(raw):
            if not isinstance(item, (ResidueId, str)):
                raise ValidationError(
                    f"designable_positions[{idx}] ({context}) must be a residue string, got {type(item).__name__}.",
                    hint="Use '<chain>:<resseq>[<icode>]', e.g. 'H:100A'.",
                )
            parsed.append(parse_residue_id(item))
        return tuple(parsed)
    raise ValidationError(
        f"Field 'designable_positions' ({context}) must be a list, string, or null, "
        f"got {type(raw).__name__}.",
        hint="Provide residue identifiers such as ['H:100A'] or omit the field.",
    )


def _parse_manifest_radius(
    raw: Any,
    *,
    field_name: str,
    default: float | None,
    context: str,
) -> float | None:
    if raw is None:
        return default
    if isinstance(raw, str):
        cleaned = raw.strip()
        if not cleaned:
            return default
        try:
            parsed = float(cleaned)
        except ValueError as exc:
            raise ValidationError(
                f"Field '{field_name}' ({context}) must be a finite positive float, got {raw!r}.",
                hint=f"Provide a positive numeric radius for '{field_name}'.",
            ) from exc
        return _validate_finite_float(parsed, name=f"{field_name} ({context})", strictly_positive=True)
    return _validate_finite_float(raw, name=f"{field_name} ({context})", strictly_positive=True)


def _parse_manifest_record(
    raw: Mapping[str, Any],
    *,
    base_dir: Path,
    from_csv: bool,
    context: str,
) -> OracleComplexEntry:
    for req_field in _REQUIRED_MANIFEST_FIELDS:
        if req_field not in raw or raw[req_field] is None:
            raise ValidationError(
                f"Missing required field '{req_field}' ({context}).",
                hint=(
                    "Each oracle manifest record must include: "
                    f"{', '.join(_REQUIRED_MANIFEST_FIELDS)}."
                ),
            )

    raw_cid = raw["complex_id"]
    if not isinstance(raw_cid, str) or not raw_cid.strip():
        raise ValidationError(
            f"Field 'complex_id' ({context}) must be a non-empty string, got {raw_cid!r}.",
            hint="Provide a unique non-empty string complex_id.",
        )
    complex_id = raw_cid.strip()

    raw_struct = raw["structure_path"]
    if not isinstance(raw_struct, str) or not raw_struct.strip():
        raise ValidationError(
            f"Field 'structure_path' ({context}) must be a non-empty string, got {raw_struct!r}.",
            hint="Provide a PDB or mmCIF path (absolute or relative to structures_dir/manifest parent).",
        )
    struct_path = Path(raw_struct.strip())
    if not struct_path.is_absolute():
        struct_path = (base_dir / struct_path).resolve()

    paratope_chains = _parse_manifest_chains(
        raw["paratope_chains"], field_name="paratope_chains", context=context
    )
    antigen_chains = _parse_manifest_chains(
        raw["antigen_chains"], field_name="antigen_chains", context=context
    )

    raw_crop_mode = raw.get("crop_mode")
    if raw_crop_mode is None or (isinstance(raw_crop_mode, str) and not raw_crop_mode.strip()):
        crop_mode: Literal["none", "chains", "domains"] = "chains"
    elif isinstance(raw_crop_mode, str) and raw_crop_mode.strip() in _VALID_CROP_MODES:
        crop_mode = raw_crop_mode.strip()  # type: ignore[assignment]
    else:
        raise ValidationError(
            f"Invalid crop_mode {raw_crop_mode!r} ({context}).",
            hint="Choose one of: none, chains, domains.",
        )

    crop_radius = _parse_manifest_radius(
        raw.get("crop_radius_angstrom"),
        field_name="crop_radius_angstrom",
        default=None,
        context=context,
    )

    raw_policy = raw.get("scan_policy")
    if raw_policy is None or (isinstance(raw_policy, str) and not raw_policy.strip()):
        scan_policy: OracleScanPolicy = "paratope_saturation"
    elif isinstance(raw_policy, str):
        cleaned_policy = raw_policy.strip()
        if cleaned_policy not in _VALID_SCAN_POLICIES:
            raise ValidationError(
                f"Unsupported scan_policy {raw_policy!r} ({context}).",
                hint="Choose 'explicit', 'paratope_saturation', or 'interface_saturation'.",
            )
        scan_policy = cleaned_policy  # type: ignore[assignment]
    else:
        raise ValidationError(
            f"Field 'scan_policy' ({context}) must be a string, got {type(raw_policy).__name__}.",
            hint="Choose 'explicit', 'paratope_saturation', or 'interface_saturation'.",
        )

    mutations = _parse_manifest_mutations(raw.get("mutations"), context=context)
    designable_positions = _parse_manifest_positions(
        raw.get("designable_positions"), from_csv=from_csv, context=context
    )
    design_radius = _parse_manifest_radius(
        raw.get("design_radius_angstrom"),
        field_name="design_radius_angstrom",
        default=6.0,
        context=context,
    )
    assert design_radius is not None

    complex_spec = ComplexSpec(
        structure_path=struct_path,
        paratope_chains=paratope_chains,
        antigen_chains=antigen_chains,
        crop_mode=crop_mode,
        crop_radius_angstrom=crop_radius,
    )
    return OracleComplexEntry(
        complex_id=complex_id,
        complex_spec=complex_spec,
        scan_policy=scan_policy,
        mutations=mutations,
        designable_positions=designable_positions,
        design_radius_angstrom=design_radius,
    )


def _sniff_manifest_format(path: Path) -> Literal["json", "jsonl", "csv", "tsv", "parquet"]:
    suffix = path.suffix.lower()
    if suffix == ".json":
        return "json"
    if suffix in {".jsonl", ".ndjson"}:
        return "jsonl"
    if suffix == ".csv":
        return "csv"
    if suffix == ".tsv":
        return "tsv"
    if suffix in _MANIFEST_PARQUET_SUFFIXES:
        return "parquet"

    try:
        with path.open("rb") as handle:
            head_bytes = handle.read(4096)
    except OSError as exc:
        raise ValidationError(
            f"Failed to read manifest '{path}': {exc}",
            hint="Verify file permissions and path.",
        ) from exc

    if head_bytes.startswith(b"PAR1"):
        return "parquet"

    head_text = head_bytes.decode("utf-8-sig", errors="ignore")
    stripped = head_text.lstrip()
    if stripped.startswith("["):
        return "json"
    if stripped.startswith("{"):
        non_empty = [line.strip() for line in head_text.splitlines() if line.strip()]
        if (
            (len(non_empty) >= 2 and non_empty[0].startswith("{") and non_empty[0].endswith("}"))
            or ('"complexes"' not in head_text and ('"complex_id"' in head_text or '"structure_path"' in head_text))
        ):
            return "jsonl"
        return "json"

    first_line = next((line for line in head_text.splitlines() if line.strip()), "")
    if "\t" in first_line and "," not in first_line:
        return "tsv"
    if "," in first_line:
        return "csv"

    raise ValidationError(
        f"Unsupported manifest format '{suffix}' for '{path}'.",
        hint="Use a .json, .jsonl, .csv, .tsv, or .parquet manifest file.",
    )


def load_oracle_manifest(
    manifest_path: Path | str,
    *,
    structures_dir: Path | str | None = None,
) -> list[OracleComplexEntry]:
    """Load and validate a complex manifest from .json, .jsonl, .csv, .tsv, or .parquet."""
    path = _validate_non_empty_path(manifest_path, name="manifest_path")
    if not path.exists() or not path.is_file():
        raise ValidationError(
            f"Manifest file not found: '{path}'.",
            hint="Provide an existing .json, .jsonl, .csv, .tsv, or .parquet manifest path.",
        )

    sdir = _validate_optional_path(structures_dir, name="structures_dir")
    if sdir is not None and sdir.exists() and not sdir.is_dir():
        raise ValidationError(
            f"structures_dir '{sdir}' exists and is not a directory.",
            hint="Provide a directory path containing structure files or omit structures_dir.",
        )
    base_dir = sdir if sdir is not None else path.parent

    fmt = _sniff_manifest_format(path)
    raw_records: list[tuple[Mapping[str, Any], bool, str]] = []

    if fmt == "json":
        try:
            text = path.read_text(encoding="utf-8")
            payload = json.loads(text, parse_constant=_reject_json_constant)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValidationError(
                f"Failed to parse JSON manifest '{path}': {exc}",
                hint="Verify the manifest is valid UTF-8 JSON (list of complex objects or {'complexes': [...]}).",
            ) from exc

        if isinstance(payload, dict):
            if "complexes" not in payload or not isinstance(payload["complexes"], list):
                raise ValidationError(
                    f"JSON object manifest '{path}' must contain a 'complexes' list.",
                    hint="Use a top-level JSON list of complex records or {'complexes': [...]}.",
                )
            items = payload["complexes"]
        elif isinstance(payload, list):
            items = payload
        else:
            raise ValidationError(
                f"JSON manifest '{path}' must be a list or object with 'complexes', "
                f"got {type(payload).__name__}.",
                hint="Use a top-level JSON list of complex records or {'complexes': [...]}.",
            )

        for idx, item in enumerate(items):
            if not isinstance(item, Mapping):
                raise ValidationError(
                    f"Manifest entry {idx} in '{path}' must be a JSON object, got {type(item).__name__}.",
                    hint="Each complex entry must be a JSON dictionary.",
                )
            raw_records.append((cast(Mapping[str, Any], item), False, f"{path.name}[{idx}]"))

    elif fmt == "jsonl":
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError) as exc:
            raise ValidationError(
                f"Failed to read JSONL manifest '{path}': {exc}",
                hint="Verify file permissions and UTF-8 encoding.",
            ) from exc

        for line_no, raw_line in enumerate(lines, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                item = json.loads(stripped, parse_constant=_reject_json_constant)
            except json.JSONDecodeError as exc:
                raise ValidationError(
                    f"Invalid JSON on line {line_no} of '{path}': {exc}",
                    hint="Each non-empty line in a .jsonl manifest must be a valid JSON object.",
                ) from exc
            if not isinstance(item, Mapping):
                raise ValidationError(
                    f"Line {line_no} of '{path}' must be a JSON object, got {type(item).__name__}.",
                    hint="Each non-empty line in a .jsonl manifest must be a JSON dictionary.",
                )
            raw_records.append((item, False, f"{path.name}:{line_no}"))

    elif fmt in ("csv", "tsv"):
        delimiter = "\t" if fmt == "tsv" else ","
        label_fmt = fmt.upper()
        try:
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle, delimiter=delimiter)
                if reader.fieldnames is None:
                    raise ValidationError(
                        f"{label_fmt} manifest '{path}' is missing a header row.",
                        hint=(
                            "Include a header with at least: "
                            f"{', '.join(_REQUIRED_MANIFEST_FIELDS)}."
                        ),
                    )
                headers = [h.strip() if isinstance(h, str) else "" for h in reader.fieldnames]
                missing_cols = [col for col in _REQUIRED_MANIFEST_FIELDS if col not in headers]
                if missing_cols:
                    raise ValidationError(
                        f"{label_fmt} manifest '{path}' is missing required column(s): "
                        f"{', '.join(missing_cols)}.",
                        hint=(
                            "Include columns: "
                            f"{', '.join(_REQUIRED_MANIFEST_FIELDS)}."
                        ),
                    )
                for row_no, row in enumerate(reader, start=2):
                    if row.get(None):
                        raise ValidationError(
                            f"{label_fmt} row {row_no} in '{path}' has extra unkeyed columns.",
                            hint="Ensure embedded delimiters inside cells are properly quoted.",
                        )
                    cleaned_row = {
                        k.strip(): (v if v is not None else "")
                        for k, v in row.items()
                        if k is not None
                    }
                    if all(not str(v).strip() for v in cleaned_row.values()):
                        continue
                    raw_records.append((cleaned_row, True, f"{path.name}:{row_no}"))
        except (OSError, UnicodeDecodeError, csv.Error) as exc:
            raise ValidationError(
                f"Failed to read {label_fmt} manifest '{path}': {exc}",
                hint=f"Verify the {label_fmt} file is readable UTF-8 with properly quoted fields.",
            ) from exc

    elif fmt == "parquet":
        pa, pq = _require_pyarrow()
        try:
            table = pq.read_table(path)
        except (pa.ArrowInvalid, OSError) as exc:
            raise ValidationError(
                f"Failed to read Parquet manifest '{path}': {exc}",
                hint="Verify the manifest is a valid Apache Parquet file.",
            ) from exc
        missing_cols = [col for col in _REQUIRED_MANIFEST_FIELDS if col not in table.column_names]
        if missing_cols:
            raise ValidationError(
                f"Parquet manifest '{path}' is missing required column(s): {', '.join(missing_cols)}.",
                hint=f"Include columns: {', '.join(_REQUIRED_MANIFEST_FIELDS)}.",
            )
        for idx, row in enumerate(table.to_pylist()):
            raw_records.append((row, False, f"{path.name}[{idx}]"))

    entries: list[OracleComplexEntry] = []
    seen_ids: set[str] = set()
    seen_part_names: dict[str, str] = {}

    for rec, from_csv, context in raw_records:
        entry = _parse_manifest_record(
            rec,
            base_dir=base_dir,
            from_csv=from_csv,
            context=context,
        )
        if entry.complex_id in seen_ids:
            raise ValidationError(
                f"Duplicate complex_id '{entry.complex_id}' in oracle manifest '{path}' ({context}).",
                hint="Assign a unique complex_id to every entry in the manifest.",
            )
        seen_ids.add(entry.complex_id)

        part_name = _part_filename(entry.complex_id)
        prev_cid = seen_part_names.get(part_name)
        if prev_cid is not None:
            raise ValidationError(
                f"Complex IDs '{prev_cid}' and '{entry.complex_id}' collide on part filename '{part_name}'.",
                hint="Use distinct alphanumeric/hyphen/underscore complex_id values.",
            )
        seen_part_names[part_name] = entry.complex_id
        entries.append(entry)

    return entries


def _partition_manifest_entries(
    entries: Sequence[OracleComplexEntry],
    *,
    shard_index: int,
    num_shards: int,
) -> tuple[list[OracleComplexEntry], list[OracleComplexEntry]]:
    sorted_entries = sorted(entries, key=lambda entry: entry.complex_id)
    shard_entries = [
        entry
        for idx, entry in enumerate(sorted_entries)
        if idx % num_shards == shard_index
    ]
    return sorted_entries, shard_entries


def _resolve_plan_and_phase2_bases(
    cfg: OracleConfig,
) -> tuple[ScoringPlan, Phase2Config]:
    if cfg.protocol is not None:
        proto_cfg = parse_protocol_config(cfg.protocol)
        if cfg.seed != 0 and proto_cfg.seed == 0:
            proto_cfg = parse_protocol_config(proto_cfg, seed=cfg.seed)
        plan = resolve_scoring_mode(
            mode=None,
            protocol=proto_cfg,
            funnel_fraction=cfg.funnel_fraction,
        )
    else:
        plan = resolve_scoring_mode(
            mode=cfg.mode,
            protocol=None,
            funnel_fraction=cfg.funnel_fraction,
            seed=cfg.seed,
        )

    base_phase2 = Phase2Config() if cfg.phase2_config is None else cfg.phase2_config
    if cfg.seed != 0 and base_phase2.seed == Phase2Config().seed:
        base_phase2 = replace(base_phase2, seed=cfg.seed)
    return plan, base_phase2


def _resolve_entry_mutations(
    entry: OracleComplexEntry,
    prepared: PreparedComplex,
    *,
    cfg: OracleConfig,
    shell_radius: float,
) -> list[MutationSet]:
    if entry.scan_policy == "explicit":
        return _deduplicate_mutation_sets(entry.mutations)

    partner: Literal["paratope", "interface"] = (
        "paratope" if entry.scan_policy == "paratope_saturation" else "interface"
    )
    positions = resolve_designable_positions(
        prepared,
        explicit_positions=entry.designable_positions,
        partner=partner,
        design_radius_angstrom=entry.design_radius_angstrom,
        shell_radius_angstrom=shell_radius,
        allow_interface_breaks=cfg.allow_interface_breaks,
    )
    mut_sets, _n_filtered = enumerate_single_site_mutations(
        prepared,
        positions,
        allowed_amino_acids=cfg.allowed_amino_acids,
        liability_config=cfg.liability_filter,
    )
    return mut_sets


def check_oracle_shard(config: OracleConfig) -> OracleShardPreflight:
    """Validate manifest and estimate per-shard complex/mutation counts on CPU."""
    if not isinstance(config, OracleConfig):
        raise TypeError(
            f"config must be an OracleConfig, got {type(config).__name__}."
        )

    plan, base_phase2 = _resolve_plan_and_phase2_bases(config)
    protocol_id = plan.protocol_id
    num_frames = int(plan.total_frames)
    runtime = _detect_runtime_or_raise(config.device)
    if plan.requires_openmm:
        _require_openmm_runtime(
            runtime,
            caller=f"mode='{plan.mode}'" if plan.mode else plan.protocol_id,
        )

    entries = load_oracle_manifest(
        config.manifest_path,
        structures_dir=config.structures_dir,
    )
    sorted_entries, shard_entries = _partition_manifest_entries(
        entries,
        shard_index=config.shard_index,
        num_shards=config.num_shards,
    )

    estimated_mutations = 0
    for entry in shard_entries:
        if entry.scan_policy == "explicit":
            estimated_mutations += len(_deduplicate_mutation_sets(entry.mutations))
            continue
        try:
            prepared = prepare_complex(
                entry.complex_spec,
                hetatm_policy=config.hetatm_policy,
            )
            if plan.requires_openmm:
                validate_openmm_nonpolymers(prepared)
            mut_sets = _resolve_entry_mutations(
                entry,
                prepared,
                cfg=config,
                shell_radius=base_phase2.shell_radius,
            )
            estimated_mutations += len(mut_sets)
        except RuntimeEnvironmentError:
            raise
        except Exception as exc:
            if not _is_per_complex_failure(exc) or config.on_complex_error == "raise":
                raise

    return OracleShardPreflight(
        manifest_path=str(config.manifest_path),
        total_complexes=len(sorted_entries),
        shard_complexes=len(shard_entries),
        estimated_shard_mutations=estimated_mutations,
        protocol_id=protocol_id,
        num_frames=num_frames,
        shard_index=config.shard_index,
        num_shards=config.num_shards,
    )


@dataclass(frozen=True)
class _PartFooterInfo:
    complex_id: str | None
    protocol_id: str | None
    num_frames: int | None
    expected_mutations_sha256: str | None
    num_rows: int
    schema_matches: bool


def _decode_meta_str(meta: Mapping[bytes, bytes], key: bytes) -> str | None:
    raw = meta.get(key)
    if raw is None:
        return None
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _inspect_part_footer(
    part_path: Path,
    *,
    expected_schema: Any,
    protocol_id: str,
    num_frames: int,
    pa: Any,
    pq: Any,
) -> _PartFooterInfo | None:
    """Read Parquet footer metadata only; raise ValidationError on protocol/num_frames mismatch."""
    if not part_path.is_file() or part_path.name.startswith(".") or part_path.suffix != ".parquet":
        return None

    try:
        pf = pq.ParquetFile(part_path)
        part_schema = pf.schema_arrow
        num_rows = int(pf.metadata.num_rows)
    except (pa.ArrowInvalid, OSError):
        return None

    meta = part_schema.metadata or {}
    meta_version = _decode_meta_str(meta, b"boundry_oracle_schema_version")
    meta_protocol = _decode_meta_str(meta, b"protocol_id")
    meta_num_frames_raw = _decode_meta_str(meta, b"num_frames")
    meta_complex_id = _decode_meta_str(meta, b"complex_id")
    meta_sha256 = _decode_meta_str(meta, b"expected_mutations_sha256")

    if meta_version is not None and meta_version != ORACLE_SCHEMA_VERSION:
        raise ValidationError(
            f"Existing oracle part file '{part_path}' has schema version '{meta_version}', "
            f"which conflicts with expected version '{ORACLE_SCHEMA_VERSION}'.",
            hint="Use a clean --output directory when upgrading dataset schema versions.",
        )
    if meta_protocol is not None and meta_protocol != protocol_id:
        raise ValidationError(
            f"Existing oracle part file '{part_path}' has protocol_id '{meta_protocol}', "
            f"which conflicts with configured protocol_id '{protocol_id}'.",
            hint=(
                "Use a separate --output directory per mode/protocol so incompatible labels "
                "are never mixed."
            ),
        )
    if meta_num_frames_raw is not None and meta_num_frames_raw != str(num_frames):
        raise ValidationError(
            f"Existing oracle part file '{part_path}' has num_frames={meta_num_frames_raw!r}, "
            f"which conflicts with configured num_frames={num_frames}.",
            hint=(
                "Use a separate --output directory per num_frames setting so incompatible "
                "labels are never mixed."
            ),
        )

    meta_num_frames = int(meta_num_frames_raw) if meta_num_frames_raw is not None else None
    schema_matches = bool(part_schema.equals(expected_schema, check_metadata=False))
    return _PartFooterInfo(
        complex_id=meta_complex_id,
        protocol_id=meta_protocol,
        num_frames=meta_num_frames,
        expected_mutations_sha256=meta_sha256,
        num_rows=num_rows,
        schema_matches=schema_matches,
    )


def _footer_matches_expected(
    footer: _PartFooterInfo | None,
    *,
    complex_id: str,
    protocol_id: str,
    num_frames: int,
    expected_mutations_sha256: str,
    expected_num_rows: int,
) -> bool:
    if footer is None:
        return False
    return (
        footer.schema_matches
        and footer.complex_id == complex_id
        and footer.protocol_id == protocol_id
        and footer.num_frames == num_frames
        and footer.expected_mutations_sha256 == expected_mutations_sha256
        and footer.num_rows == expected_num_rows
    )


def _validate_delta_map(
    raw: Mapping[str, float],
    *,
    name: str,
) -> list[tuple[str, float]]:
    items: list[tuple[str, float]] = []
    for key in sorted(raw):
        if not isinstance(key, str) or not key:
            raise ValidationError(
                f"{name} contains invalid term key {key!r}.",
                hint="Score-term names must be non-empty strings.",
            )
        fval = _validate_finite_float(raw[key], name=f"{name}[{key!r}]")
        items.append((key, fval))
    return items


def _build_complex_arrow_table(
    *,
    entry: OracleComplexEntry,
    results: Sequence[DdGResult],
    protocol_id: str,
    num_frames: int,
    expected_mutations_sha256: str,
    base_schema: Any,
    pa: Any,
) -> Any:
    n_rows = len(results)
    structure_path_str = str(entry.complex_spec.structure_path)
    paratope_list = list(entry.complex_spec.paratope_chains)
    antigen_list = list(entry.complex_spec.antigen_chains)

    num_frames_col: list[int] = []
    mutations_col: list[str] = []
    mutation_list_col: list[list[str]] = []
    num_mutations_col: list[int] = []
    ddg_raw_col: list[float] = []
    ddg_stab_col: list[float] = []
    ddg_std_col: list[float] = []
    ddg_sem_col: list[float] = []
    ddg_median_col: list[float] = []
    iface_deltas_col: list[list[tuple[str, float]]] = []
    stab_deltas_col: list[list[tuple[str, float]]] = []

    for res in results:
        mut_tokens = _format_mutation_list(res.mutation_set)
        row_frames = len(res.per_frame_ddg) if res.per_frame_ddg else int(num_frames)
        num_frames_col.append(int(row_frames))
        mutations_col.append(",".join(mut_tokens))
        mutation_list_col.append(mut_tokens)
        num_mutations_col.append(len(mut_tokens))
        ddg_raw_col.append(_validate_finite_float(res.ddg_raw, name="ddg_raw"))
        ddg_stab_col.append(
            _validate_finite_float(res.ddg_stability_raw, name="ddg_stability_raw")
        )
        ddg_std_col.append(_validate_finite_float(res.ddg_std, name="ddg_std"))
        ddg_sem_col.append(_validate_finite_float(res.ddg_sem, name="ddg_sem"))
        ddg_median_col.append(_validate_finite_float(res.ddg_median, name="ddg_median"))
        iface_deltas_col.append(
            _validate_delta_map(
                res.per_term_interface_deltas,
                name="per_term_interface_deltas",
            )
        )
        stab_deltas_col.append(
            _validate_delta_map(
                res.per_term_stability_deltas,
                name="per_term_stability_deltas",
            )
        )

    part_schema = base_schema.with_metadata(
        {
            b"boundry_oracle_schema_version": ORACLE_SCHEMA_VERSION.encode("utf-8"),
            b"complex_id": entry.complex_id.encode("utf-8"),
            b"protocol_id": protocol_id.encode("utf-8"),
            b"num_frames": str(num_frames).encode("utf-8"),
            b"expected_mutations_sha256": expected_mutations_sha256.encode("utf-8"),
        }
    )

    columns = {
        "complex_id": [entry.complex_id] * n_rows,
        "structure_path": [structure_path_str] * n_rows,
        "paratope_chains": [paratope_list] * n_rows,
        "antigen_chains": [antigen_list] * n_rows,
        "protocol_id": [protocol_id] * n_rows,
        "num_frames": num_frames_col,
        "mutations": mutations_col,
        "mutation_list": mutation_list_col,
        "num_mutations": num_mutations_col,
        "ddg_raw": ddg_raw_col,
        "ddg_stability_raw": ddg_stab_col,
        "ddg_std": ddg_std_col,
        "ddg_sem": ddg_sem_col,
        "ddg_median": ddg_median_col,
        "per_term_interface_deltas": iface_deltas_col,
        "per_term_stability_deltas": stab_deltas_col,
    }
    return pa.table(columns, schema=part_schema)


def write_single_complex_parquet(
    *,
    complex_id: str,
    complex_spec: ComplexSpec,
    results: Sequence[DdGResult],
    output_path: Path,
    protocol_id: str,
    total_frames: int,
) -> Path:
    """Write single-complex scoring results atomically using the canonical 16-column Arrow schema."""
    pa, pq = _require_pyarrow()
    base_schema = build_oracle_arrow_schema()
    mut_sets = [res.mutation_set for res in results]
    entry = OracleComplexEntry(
        complex_id=complex_id,
        complex_spec=complex_spec,
        scan_policy="explicit" if mut_sets else "paratope_saturation",
        mutations=tuple(mut_sets),
    )
    table = _build_complex_arrow_table(
        entry=entry,
        results=results,
        protocol_id=protocol_id,
        num_frames=total_frames,
        expected_mutations_sha256=_compute_mutations_sha256(mut_sets),
        base_schema=base_schema,
        pa=pa,
    )
    return _atomic_write_parquet_table(table, output_path, pq=pq)


def _atomic_write_parquet_table(table: Any, target_path: Path, *, pq: Any) -> Path:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target_path.name}.",
        suffix=".tmp",
        dir=str(target_path.parent),
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        pq.write_table(table, tmp_path)
        with tmp_path.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return target_path


def _consolidate_part_parquets_streaming(
    part_paths: Sequence[Path],
    target_path: Path,
    *,
    shard_schema: Any,
    pq: Any,
) -> int:
    """Consolidate part Parquet files row-group-by-row-group in O(1 complex) memory."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target_path.name}.",
        suffix=".tmp",
        dir=str(target_path.parent),
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    total_rows = 0
    try:
        with pq.ParquetWriter(tmp_path, shard_schema) as writer:
            for part_path in part_paths:
                pf = pq.ParquetFile(part_path)
                for rg_idx in range(pf.num_row_groups):
                    rg_table = pf.read_row_group(rg_idx)
                    if not rg_table.schema.equals(shard_schema, check_metadata=False):
                        raise ValidationError(
                            f"Part Parquet file '{part_path}' schema does not match canonical oracle schema.",
                            hint="Re-run with resume=False or use a clean output directory.",
                        )
                    rg_table = rg_table.replace_schema_metadata(shard_schema.metadata)
                    writer.write_table(rg_table)
                    total_rows += int(rg_table.num_rows)
                    del rg_table
        with tmp_path.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return total_rows


def _append_oracle_shard_error(
    errors_path: Path,
    *,
    entry: OracleComplexEntry,
    shard_index: int,
    num_shards: int,
    protocol_id: str,
    num_frames: int,
    exc: Exception,
) -> None:
    errors_path.parent.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        "complex_id": entry.complex_id,
        "structure_path": str(entry.complex_spec.structure_path),
        "paratope_chains": list(entry.complex_spec.paratope_chains),
        "antigen_chains": list(entry.complex_spec.antigen_chains),
        "scan_policy": entry.scan_policy,
        "shard_index": int(shard_index),
        "num_shards": int(num_shards),
        "protocol_id": protocol_id,
        "num_frames": int(num_frames),
        "error_type": type(exc).__name__,
        "error_code": getattr(exc, "error_code", None),
        "message": str(exc),
        "hint": getattr(exc, "hint", ""),
    }
    line = json.dumps(record, sort_keys=True) + "\n"
    with errors_path.open("a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def run_oracle_shard(config: OracleConfig) -> OracleShardSummary:
    """Execute one deterministic complex shard and stream Arrow/Parquet scoring datasets."""
    if not isinstance(config, OracleConfig):
        raise TypeError(
            f"config must be an OracleConfig, got {type(config).__name__}."
        )

    pa, pq = _require_pyarrow()
    base_schema = build_oracle_arrow_schema()

    plan, base_phase2 = _resolve_plan_and_phase2_bases(config)
    protocol_id = plan.protocol_id
    num_frames = int(plan.total_frames)

    runtime = _detect_runtime_or_raise(config.device)
    _require_tmol_runtime(runtime, caller="run_oracle_shard")
    if plan.requires_openmm:
        _require_openmm_runtime(
            runtime,
            caller=f"mode='{plan.mode}'" if plan.mode else plan.protocol_id,
        )

    entries = load_oracle_manifest(
        config.manifest_path,
        structures_dir=config.structures_dir,
    )
    _sorted_entries, shard_entries = _partition_manifest_entries(
        entries,
        shard_index=config.shard_index,
        num_shards=config.num_shards,
    )

    output_dir = _ensure_writable_dir(Path(config.output_dir), name="output_dir")
    parts_dir = output_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    errors_path = output_dir / f"errors_shard_{config.shard_index}.jsonl"
    cache = (
        EnsembleCache(_ensure_writable_dir(Path(config.cache_dir), name="cache_dir"))
        if config.cache_dir is not None
        else None
    )

    # Pre-check existing non-hidden .parquet part files in parts_dir before any scoring so
    # incompatible protocol_id / num_frames runs fail fast and never mix labels.
    cached_footers: dict[Path, _PartFooterInfo | None] = {}
    for candidate_path in sorted(parts_dir.iterdir()):
        if (
            not candidate_path.is_file()
            or candidate_path.name.startswith(".")
            or candidate_path.suffix != ".parquet"
        ):
            continue
        cached_footers[candidate_path] = _inspect_part_footer(
            candidate_path,
            expected_schema=base_schema,
            protocol_id=protocol_id,
            num_frames=num_frames,
            pa=pa,
            pq=pq,
        )

    completed_complexes = 0
    skipped_complexes = 0
    failed_complexes = 0
    part_paths: list[Path] = []

    for entry in shard_entries:
        part_path = parts_dir / _part_filename(entry.complex_id)
        if part_path in cached_footers:
            footer = cached_footers[part_path]
        else:
            footer = _inspect_part_footer(
                part_path,
                expected_schema=base_schema,
                protocol_id=protocol_id,
                num_frames=num_frames,
                pa=pa,
                pq=pq,
            )

        if config.resume and entry.scan_policy == "explicit":
            deduped_explicit = _deduplicate_mutation_sets(entry.mutations)
            explicit_sha = _compute_mutations_sha256(deduped_explicit)
            if _footer_matches_expected(
                footer,
                complex_id=entry.complex_id,
                protocol_id=protocol_id,
                num_frames=num_frames,
                expected_mutations_sha256=explicit_sha,
                expected_num_rows=len(deduped_explicit),
            ):
                skipped_complexes += 1
                part_paths.append(part_path)
                continue

        try:
            prepared = prepare_complex(
                entry.complex_spec,
                hetatm_policy=config.hetatm_policy,
            )
            mutation_sets = _resolve_entry_mutations(
                entry,
                prepared,
                cfg=config,
                shell_radius=base_phase2.shell_radius,
            )
            expected_sha = _compute_mutations_sha256(mutation_sets)

            if config.resume and _footer_matches_expected(
                footer,
                complex_id=entry.complex_id,
                protocol_id=protocol_id,
                num_frames=num_frames,
                expected_mutations_sha256=expected_sha,
                expected_num_rows=len(mutation_sets),
            ):
                skipped_complexes += 1
                part_paths.append(part_path)
                continue

            if plan.requires_openmm:
                validate_openmm_nonpolymers(prepared)

            for mut_set in mutation_sets:
                validate_mutation_set(
                    prepared,
                    mut_set,
                    allow_interface_breaks=config.allow_interface_breaks,
                    break_radius_angstrom=base_phase2.shell_radius,
                )
            if mutation_sets:
                validate_phase2_mutation_targets(prepared, mutation_sets)

            results: list[DdGResult]
            if mutation_sets:
                runner = PreparedScoringPlan(
                    prepared=prepared,
                    plan=plan,
                    base_phase2=base_phase2,
                    device=runtime.device,
                    cache=cache,
                    allow_interface_breaks=config.allow_interface_breaks,
                    generate_fn=_generate_from_prepared,
                    score_fn=score_phase2_ensemble,
                )
                results, _promoted = runner.score_batch(
                    mutation_sets,
                    min_promoted=DEFAULT_MIN_PROMOTED,
                )
                del runner
            else:
                results = []

            part_table = _build_complex_arrow_table(
                entry=entry,
                results=results,
                protocol_id=protocol_id,
                num_frames=num_frames,
                expected_mutations_sha256=expected_sha,
                base_schema=base_schema,
                pa=pa,
            )
            _atomic_write_parquet_table(part_table, part_path, pq=pq)
            del part_table
            del results
            completed_complexes += 1
            part_paths.append(part_path)
        except RuntimeEnvironmentError:
            raise
        except Exception as exc:
            if not _is_per_complex_failure(exc) or config.on_complex_error == "raise":
                raise
            failed_complexes += 1
            _append_oracle_shard_error(
                errors_path,
                entry=entry,
                shard_index=config.shard_index,
                num_shards=config.num_shards,
                protocol_id=protocol_id,
                num_frames=num_frames,
                exc=exc,
            )

    shard_parquet_path: Path | None = None
    total_rows_written = 0
    target_shard_parquet = (
        output_dir / f"shard_{config.shard_index}_of_{config.num_shards}.parquet"
    )
    if part_paths:
        shard_parquet_path = target_shard_parquet
        shard_schema = base_schema.with_metadata(
            {
                b"boundry_oracle_schema_version": ORACLE_SCHEMA_VERSION.encode("utf-8"),
                b"protocol_id": protocol_id.encode("utf-8"),
                b"num_frames": str(num_frames).encode("utf-8"),
                b"shard_index": str(config.shard_index).encode("utf-8"),
                b"num_shards": str(config.num_shards).encode("utf-8"),
            }
        )
        total_rows_written = _consolidate_part_parquets_streaming(
            part_paths,
            shard_parquet_path,
            shard_schema=shard_schema,
            pq=pq,
        )
    else:
        target_shard_parquet.unlink(missing_ok=True)

    summary = OracleShardSummary(
        output_dir=output_dir,
        shard_parquet_path=shard_parquet_path,
        shard_index=config.shard_index,
        num_shards=config.num_shards,
        completed_complexes=completed_complexes,
        skipped_complexes=skipped_complexes,
        failed_complexes=failed_complexes,
        total_rows_written=total_rows_written,
        part_paths=tuple(part_paths),
    )
    _atomic_write_json(
        output_dir / f"shard_{config.shard_index}_summary.json",
        summary.to_dict(),
    )
    return summary
