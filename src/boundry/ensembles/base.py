"""Unified Phase-1 protocol configurations, active-region resolver, and EnsembleGenerator contract."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from numbers import Integral, Real
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

import numpy as np
import torch

from boundry.core.errors import ValidationError
from boundry.core.prep import PreparedComplex, _heavy_atom_mask, _residue_spans
from boundry.core.types import ResidueId
from boundry.scoring.shell import expand_glycosidic_components

if TYPE_CHECKING:
    from boundry.core.cache import EnsembleCache


class ProtocolName(StrEnum):
    """Canonical identifiers for boundry Phase-1 conformational ensemble protocols."""

    SINGLE_FRAME = "single_frame"
    OPENMM_MD = "openmm_md"
    TMOL_BACKRUB = "tmol_backrub"
    TMOL_FASTRELAX = "tmol_fastrelax"
    OPENMM_MD_FASTRELAX = "openmm_md_fastrelax"


def _validate_int(value: int, name: str, *, min_val: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}.")
    ival = int(value)
    if ival < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {ival}.")
    return ival


def _validate_seed(value: int, name: str = "seed") -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}.")
    return int(value)


def _validate_float(
    value: float,
    name: str,
    *,
    strictly_positive: bool = False,
    non_negative: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    fval = float(value)
    if strictly_positive and fval <= 0.0:
        raise ValueError(f"{name} must be positive, got {fval!r}.")
    if non_negative and fval < 0.0:
        raise ValueError(f"{name} must be non-negative, got {fval!r}.")
    return fval


def _validate_fa_rep_ramp(ramp: Sequence[float]) -> tuple[float, ...]:
    if isinstance(ramp, (str, bytes)) or not isinstance(ramp, Sequence):
        raise TypeError(
            f"fa_rep_ramp must be a non-empty sequence of floats, got {type(ramp).__name__}."
        )
    validated: list[float] = []
    for idx, raw_val in enumerate(ramp):
        if isinstance(raw_val, bool) or not isinstance(raw_val, Real) or not math.isfinite(float(raw_val)):
            raise ValueError(f"fa_rep_ramp[{idx}] must be a finite number, got {raw_val!r}.")
        fval = float(raw_val)
        if not (0.0 < fval <= 1.0):
            raise ValueError(f"fa_rep_ramp[{idx}] must be in (0.0, 1.0], got {fval!r}.")
        validated.append(fval)
    if not validated:
        raise ValueError("fa_rep_ramp must be non-empty.")
    if abs(validated[-1] - 1.0) > 1e-6:
        raise ValueError(
            f"fa_rep_ramp final entry must be 1.0 (within 1e-6), got {validated[-1]!r}."
        )
    return tuple(validated)


@dataclass(frozen=True)
class SingleFrameConfig:
    """Baseline settled WT Phase-1 configuration (no Phase-1 conformational sampling)."""

    num_frames: int = 1
    settle_max_iter: int = 200
    seed: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "num_frames", _validate_int(self.num_frames, "num_frames", min_val=1))
        object.__setattr__(
            self, "settle_max_iter", _validate_int(self.settle_max_iter, "settle_max_iter", min_val=0)
        )
        object.__setattr__(self, "seed", _validate_seed(self.seed))

    @property
    def protocol(self) -> ProtocolName:
        return ProtocolName.SINGLE_FRAME

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable configuration dictionary."""
        return {
            "protocol": self.protocol.value,
            "num_frames": self.num_frames,
            "settle_max_iter": self.settle_max_iter,
            "seed": self.seed,
        }

    def cache_config_dict(self) -> dict[str, Any]:
        """Return the canonical Phase-1 cache key configuration dictionary."""
        return self.to_dict()


@dataclass(frozen=True)
class OpenMMMdConfig:
    """Protocol A configuration: restrained OpenMM MD followed by tmol settle."""

    solvent: Literal["gbn2", "tip3pfb"] = "gbn2"
    num_frames: int = 35
    temperature_kelvin: float = 300.0
    friction_per_ps: float = 1.0
    timestep_fs: float | None = None
    equilibration_steps: int | None = None
    production_steps: int | None = None
    active_region_radius_angstrom: float = 12.0
    restraint_k_kcal_mol_a2: float = 5.0
    restraint_flat_bottom_angstrom: float = 0.5
    chain_break_restraint_k_kcal_mol_a2: float = 10.0
    box_padding_angstrom: float = 10.0
    ionic_strength_molar: float = 0.15
    hmr_mass_amu: float = 1.5
    settle_max_iter: int = 200
    seed: int = 0

    def __post_init__(self) -> None:
        if self.solvent not in ("gbn2", "tip3pfb"):
            raise ValueError(f"solvent must be 'gbn2' or 'tip3pfb', got {self.solvent!r}.")
        object.__setattr__(self, "num_frames", _validate_int(self.num_frames, "num_frames", min_val=1))
        object.__setattr__(
            self,
            "temperature_kelvin",
            _validate_float(self.temperature_kelvin, "temperature_kelvin", strictly_positive=True),
        )
        object.__setattr__(
            self,
            "friction_per_ps",
            _validate_float(self.friction_per_ps, "friction_per_ps", strictly_positive=True),
        )
        if self.timestep_fs is not None:
            object.__setattr__(
                self,
                "timestep_fs",
                _validate_float(self.timestep_fs, "timestep_fs", strictly_positive=True),
            )
        default_eq_steps = 200_000 if self.solvent == "gbn2" else 100_000
        default_prod_steps = 1_000_000 if self.solvent == "gbn2" else 500_000
        eq_steps = default_eq_steps if self.equilibration_steps is None else self.equilibration_steps
        prod_steps = default_prod_steps if self.production_steps is None else self.production_steps
        object.__setattr__(
            self,
            "equilibration_steps",
            _validate_int(eq_steps, "equilibration_steps", min_val=0),
        )
        object.__setattr__(
            self,
            "production_steps",
            _validate_int(prod_steps, "production_steps", min_val=1),
        )
        object.__setattr__(
            self,
            "active_region_radius_angstrom",
            _validate_float(
                self.active_region_radius_angstrom,
                "active_region_radius_angstrom",
                strictly_positive=True,
            ),
        )
        object.__setattr__(
            self,
            "restraint_k_kcal_mol_a2",
            _validate_float(self.restraint_k_kcal_mol_a2, "restraint_k_kcal_mol_a2", non_negative=True),
        )
        object.__setattr__(
            self,
            "restraint_flat_bottom_angstrom",
            _validate_float(
                self.restraint_flat_bottom_angstrom,
                "restraint_flat_bottom_angstrom",
                non_negative=True,
            ),
        )
        object.__setattr__(
            self,
            "chain_break_restraint_k_kcal_mol_a2",
            _validate_float(
                self.chain_break_restraint_k_kcal_mol_a2,
                "chain_break_restraint_k_kcal_mol_a2",
                non_negative=True,
            ),
        )
        object.__setattr__(
            self,
            "box_padding_angstrom",
            _validate_float(self.box_padding_angstrom, "box_padding_angstrom", strictly_positive=True),
        )
        object.__setattr__(
            self,
            "ionic_strength_molar",
            _validate_float(self.ionic_strength_molar, "ionic_strength_molar", non_negative=True),
        )
        object.__setattr__(
            self,
            "hmr_mass_amu",
            _validate_float(self.hmr_mass_amu, "hmr_mass_amu", strictly_positive=True),
        )
        object.__setattr__(
            self, "settle_max_iter", _validate_int(self.settle_max_iter, "settle_max_iter", min_val=0)
        )
        object.__setattr__(self, "seed", _validate_seed(self.seed))

    @property
    def protocol(self) -> ProtocolName:
        return ProtocolName.OPENMM_MD

    @property
    def effective_timestep_fs(self) -> float:
        """Integration timestep in femtoseconds (2 fs for gbn2, 4 fs HMR for tip3pfb)."""
        if self.timestep_fs is not None:
            return self.timestep_fs
        return 2.0 if self.solvent == "gbn2" else 4.0

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable configuration dictionary."""
        return {
            "protocol": self.protocol.value,
            "solvent": self.solvent,
            "num_frames": self.num_frames,
            "temperature_kelvin": self.temperature_kelvin,
            "friction_per_ps": self.friction_per_ps,
            "timestep_fs": self.timestep_fs,
            "equilibration_steps": self.equilibration_steps,
            "production_steps": self.production_steps,
            "active_region_radius_angstrom": self.active_region_radius_angstrom,
            "restraint_k_kcal_mol_a2": self.restraint_k_kcal_mol_a2,
            "restraint_flat_bottom_angstrom": self.restraint_flat_bottom_angstrom,
            "chain_break_restraint_k_kcal_mol_a2": self.chain_break_restraint_k_kcal_mol_a2,
            "box_padding_angstrom": self.box_padding_angstrom,
            "ionic_strength_molar": self.ionic_strength_molar,
            "hmr_mass_amu": self.hmr_mass_amu,
            "settle_max_iter": self.settle_max_iter,
            "seed": self.seed,
        }

    def cache_config_dict(self) -> dict[str, Any]:
        """Return the canonical Phase-1 cache key configuration dictionary."""
        return self.to_dict()


@dataclass(frozen=True)
class TmolBackrubConfig:
    """Protocol B configuration: batched PyTorch/tmol Backrub MC and MALA ablation."""

    num_frames: int = 35
    sampler: Literal["mc", "mala"] = "mc"
    num_steps: int | None = None
    steps_per_active_residue: int = 1500
    kbt: float = 1.2
    backrub_prob: float = 0.75
    min_segment_sep: int = 2
    max_segment_sep: int = 12
    chi_kick_sigma_rad: float = 0.25
    mala_step_size: float = 1e-4
    active_region_radius_angstrom: float = 12.0
    settle_max_iter: int = 200
    seed: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "num_frames", _validate_int(self.num_frames, "num_frames", min_val=1))
        if self.sampler not in ("mc", "mala"):
            raise ValueError(f"sampler must be 'mc' or 'mala', got {self.sampler!r}.")
        if self.num_steps is not None:
            object.__setattr__(
                self, "num_steps", _validate_int(self.num_steps, "num_steps", min_val=0)
            )
        object.__setattr__(
            self,
            "steps_per_active_residue",
            _validate_int(self.steps_per_active_residue, "steps_per_active_residue", min_val=1),
        )
        object.__setattr__(self, "kbt", _validate_float(self.kbt, "kbt", strictly_positive=True))
        backrub_p = _validate_float(self.backrub_prob, "backrub_prob", non_negative=True)
        if backrub_p > 1.0:
            raise ValueError(f"backrub_prob must be in [0.0, 1.0], got {backrub_p!r}.")
        object.__setattr__(self, "backrub_prob", backrub_p)
        min_sep = _validate_int(self.min_segment_sep, "min_segment_sep", min_val=2)
        max_sep = _validate_int(self.max_segment_sep, "max_segment_sep", min_val=min_sep)
        object.__setattr__(self, "min_segment_sep", min_sep)
        object.__setattr__(self, "max_segment_sep", max_sep)
        object.__setattr__(
            self,
            "chi_kick_sigma_rad",
            _validate_float(self.chi_kick_sigma_rad, "chi_kick_sigma_rad", non_negative=True),
        )
        object.__setattr__(
            self,
            "mala_step_size",
            _validate_float(self.mala_step_size, "mala_step_size", strictly_positive=True),
        )
        object.__setattr__(
            self,
            "active_region_radius_angstrom",
            _validate_float(
                self.active_region_radius_angstrom,
                "active_region_radius_angstrom",
                strictly_positive=True,
            ),
        )
        object.__setattr__(
            self, "settle_max_iter", _validate_int(self.settle_max_iter, "settle_max_iter", min_val=0)
        )
        object.__setattr__(self, "seed", _validate_seed(self.seed))

    @property
    def protocol(self) -> ProtocolName:
        return ProtocolName.TMOL_BACKRUB

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable configuration dictionary."""
        return {
            "protocol": self.protocol.value,
            "num_frames": self.num_frames,
            "sampler": self.sampler,
            "num_steps": self.num_steps,
            "steps_per_active_residue": self.steps_per_active_residue,
            "kbt": self.kbt,
            "backrub_prob": self.backrub_prob,
            "min_segment_sep": self.min_segment_sep,
            "max_segment_sep": self.max_segment_sep,
            "chi_kick_sigma_rad": self.chi_kick_sigma_rad,
            "mala_step_size": self.mala_step_size,
            "active_region_radius_angstrom": self.active_region_radius_angstrom,
            "settle_max_iter": self.settle_max_iter,
            "seed": self.seed,
        }

    def cache_config_dict(self) -> dict[str, Any]:
        """Return the canonical Phase-1 cache key configuration dictionary."""
        return self.to_dict()


@dataclass(frozen=True)
class TmolFastRelaxConfig:
    """Protocol C configuration: perturbed repulsive-ramped tmol FastRelax (C-pre / C-post)."""

    mode: Literal["pre", "post"] = "pre"
    num_frames: int = 35
    fa_rep_ramp: tuple[float, ...] = (0.02, 0.25, 0.55, 1.0)
    perturbation_sigma_angstrom: float = 0.25
    max_min_iter: int = 200
    settle_max_iter: int = 200
    active_region_radius_angstrom: float = 12.0
    seed: int = 0

    def __post_init__(self) -> None:
        if self.mode not in ("pre", "post"):
            raise ValueError(f"mode must be 'pre' or 'post', got {self.mode!r}.")
        object.__setattr__(self, "num_frames", _validate_int(self.num_frames, "num_frames", min_val=1))
        object.__setattr__(self, "fa_rep_ramp", _validate_fa_rep_ramp(self.fa_rep_ramp))
        object.__setattr__(
            self,
            "perturbation_sigma_angstrom",
            _validate_float(
                self.perturbation_sigma_angstrom, "perturbation_sigma_angstrom", non_negative=True
            ),
        )
        object.__setattr__(
            self, "max_min_iter", _validate_int(self.max_min_iter, "max_min_iter", min_val=0)
        )
        object.__setattr__(
            self, "settle_max_iter", _validate_int(self.settle_max_iter, "settle_max_iter", min_val=0)
        )
        object.__setattr__(
            self,
            "active_region_radius_angstrom",
            _validate_float(
                self.active_region_radius_angstrom,
                "active_region_radius_angstrom",
                strictly_positive=True,
            ),
        )
        object.__setattr__(self, "seed", _validate_seed(self.seed))

    @property
    def protocol(self) -> ProtocolName:
        return ProtocolName.TMOL_FASTRELAX

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable configuration dictionary."""
        return {
            "protocol": self.protocol.value,
            "mode": self.mode,
            "num_frames": self.num_frames,
            "fa_rep_ramp": list(self.fa_rep_ramp),
            "perturbation_sigma_angstrom": self.perturbation_sigma_angstrom,
            "max_min_iter": self.max_min_iter,
            "settle_max_iter": self.settle_max_iter,
            "active_region_radius_angstrom": self.active_region_radius_angstrom,
            "seed": self.seed,
        }

    def cache_config_dict(self) -> dict[str, Any]:
        """Return the canonical Phase-1 cache key configuration dictionary."""
        return self.to_dict()


@dataclass(frozen=True)
class OpenMMMdFastRelaxConfig:
    """Protocol D configuration: OpenMM MD WT ensemble + ramped local Phase-2 FastRelax."""

    md_config: OpenMMMdConfig = field(default_factory=OpenMMMdConfig)
    fa_rep_ramp: tuple[float, ...] = (0.02, 0.25, 0.55, 1.0)
    max_min_iter: int = 200

    def __post_init__(self) -> None:
        if not isinstance(self.md_config, OpenMMMdConfig):
            raise TypeError(
                f"md_config must be an OpenMMMdConfig, got {type(self.md_config).__name__}."
            )
        object.__setattr__(self, "fa_rep_ramp", _validate_fa_rep_ramp(self.fa_rep_ramp))
        object.__setattr__(
            self, "max_min_iter", _validate_int(self.max_min_iter, "max_min_iter", min_val=0)
        )

    @property
    def protocol(self) -> ProtocolName:
        return ProtocolName.OPENMM_MD_FASTRELAX

    @property
    def num_frames(self) -> int:
        return self.md_config.num_frames

    @property
    def seed(self) -> int:
        return self.md_config.seed

    @property
    def active_region_radius_angstrom(self) -> float:
        return self.md_config.active_region_radius_angstrom

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable configuration dictionary."""
        return {
            "protocol": self.protocol.value,
            "md_config": self.md_config.to_dict(),
            "fa_rep_ramp": list(self.fa_rep_ramp),
            "max_min_iter": self.max_min_iter,
        }

    def cache_config_dict(self) -> dict[str, Any]:
        """Share Phase-1 cache key with OpenMMMdConfig so Protocols A and D reuse MD runs."""
        return self.md_config.cache_config_dict()


type ProtocolConfig = (
    SingleFrameConfig
    | OpenMMMdConfig
    | TmolBackrubConfig
    | TmolFastRelaxConfig
    | OpenMMMdFastRelaxConfig
)

_CONFIG_CLASSES = (
    SingleFrameConfig,
    OpenMMMdConfig,
    TmolBackrubConfig,
    TmolFastRelaxConfig,
    OpenMMMdFastRelaxConfig,
)

RuntimeMode = Literal["fast", "default", "accurate"]
VALID_RUNTIME_MODES: tuple[RuntimeMode, ...] = ("fast", "default", "accurate")

_SAFE_PROTOCOL_ID_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_-]*$")

_PRESET_ALIASES: tuple[str, ...] = (
    "single_frame",
    "openmm_md",
    "A-gbn2",
    "A-tip3p",
    "tmol_backrub",
    "B-35k",
    "B-short",
    "B-mala",
    "tmol_fastrelax",
    "C-pre",
    "C-post",
    "openmm_md_fastrelax",
    "D-gbn2",
    "D-tip3p",
)


def _preset_from_alias(alias: str) -> ProtocolConfig:
    key = alias.strip().lower()
    if key == "single_frame":
        return SingleFrameConfig()
    if key in ("openmm_md", "a-gbn2"):
        return OpenMMMdConfig(solvent="gbn2")
    if key == "a-tip3p":
        return OpenMMMdConfig(
            solvent="tip3pfb",
            equilibration_steps=100_000,
            production_steps=500_000,
        )
    if key == "tmol_backrub":
        return TmolBackrubConfig()
    if key == "b-35k":
        return TmolBackrubConfig(sampler="mc", num_steps=35_000)
    if key == "b-short":
        return TmolBackrubConfig(sampler="mc", num_steps=10_000)
    if key == "b-mala":
        return TmolBackrubConfig(sampler="mala", num_steps=1_000)
    if key in ("tmol_fastrelax", "c-pre"):
        return TmolFastRelaxConfig(mode="pre")
    if key == "c-post":
        return TmolFastRelaxConfig(mode="post")
    if key in ("openmm_md_fastrelax", "d-gbn2"):
        return OpenMMMdFastRelaxConfig(md_config=OpenMMMdConfig(solvent="gbn2"))
    if key == "d-tip3p":
        return OpenMMMdFastRelaxConfig(
            md_config=OpenMMMdConfig(
                solvent="tip3pfb",
                equilibration_steps=100_000,
                production_steps=500_000,
            )
        )
    raise ValidationError(
        f"Unknown ensemble protocol '{alias}'.",
        hint=f"Supported protocols and presets: {', '.join(_PRESET_ALIASES)}.",
    )


def parse_protocol_config(
    spec: ProtocolConfig | str,
    *,
    num_frames: int | None = None,
    seed: int | None = None,
) -> ProtocolConfig:
    """Resolve a protocol name/preset or config object and apply optional overrides."""
    if isinstance(spec, str):
        cfg = _preset_from_alias(spec)
    elif isinstance(spec, _CONFIG_CLASSES):
        cfg = spec
    else:
        raise TypeError(
            f"protocol spec must be a ProtocolConfig or str, got {type(spec).__name__}."
        )

    overrides: dict[str, int] = {}
    if num_frames is not None:
        overrides["num_frames"] = num_frames
    if seed is not None:
        overrides["seed"] = seed

    if not overrides:
        return cfg

    if isinstance(cfg, OpenMMMdFastRelaxConfig):
        updated_md = replace(cfg.md_config, **overrides)
        return replace(cfg, md_config=updated_md)
    return replace(cfg, **overrides)


def _canonical_id_from_config(cfg: ProtocolConfig) -> str:
    if isinstance(cfg, SingleFrameConfig):
        return "single_frame"
    if isinstance(cfg, OpenMMMdConfig):
        return "A-gbn2" if cfg.solvent == "gbn2" else "A-tip3p"
    if isinstance(cfg, TmolBackrubConfig):
        if cfg.sampler == "mala":
            return "B-mala"
        if cfg.num_steps == 35_000:
            return "B-35k"
        if cfg.num_steps == 10_000:
            return "B-short"
        return "tmol_backrub"
    if isinstance(cfg, TmolFastRelaxConfig):
        return "C-pre" if cfg.mode == "pre" else "C-post"
    if isinstance(cfg, OpenMMMdFastRelaxConfig):
        return "D-gbn2" if cfg.md_config.solvent == "gbn2" else "D-tip3p"
    raise TypeError(f"Unsupported protocol config type: {type(cfg).__name__}.")


def canonical_protocol_id(protocol: ProtocolConfig | str) -> str:
    """Map a ProtocolConfig or preset/custom protocol name to its canonical identifier."""
    if isinstance(protocol, _CONFIG_CLASSES):
        return _canonical_id_from_config(protocol)
    if not isinstance(protocol, str):
        raise TypeError(
            f"protocol must be a ProtocolConfig or str, got {type(protocol).__name__}."
        )
    cleaned = protocol.strip()
    if not cleaned or ".." in cleaned or "/" in cleaned or "\\" in cleaned:
        raise ValidationError(
            f"Invalid protocol_id {protocol!r}.",
            hint=(
                "Use a known protocol preset (e.g., 'A-gbn2', 'B-35k', 'C-pre', 'D-gbn2') "
                "or a safe alphanumeric/hyphen/underscore identifier."
            ),
        )
    try:
        parsed_cfg = parse_protocol_config(cleaned)
    except ValidationError:
        if _SAFE_PROTOCOL_ID_RE.fullmatch(cleaned) is None:
            raise ValidationError(
                f"Invalid protocol_id {protocol!r}.",
                hint=(
                    "Use a non-empty alphanumeric/hyphen/underscore identifier for protocol_id "
                    "without '/', '\\', or '..'."
                ),
            ) from None
        return cleaned
    return _canonical_id_from_config(parsed_cfg)


def _partner_heavy_coords_and_blocks(
    prepared: PreparedComplex,
    block_indices: frozenset[int],
    spans: np.ndarray,
    heavy_mask: np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor]:
    coords_chunks: list[np.ndarray] = []
    block_chunks: list[np.ndarray] = []
    atom_array = prepared.atom_array

    for b_idx in sorted(block_indices):
        s, e = int(spans[b_idx]), int(spans[b_idx + 1])
        block_heavy = heavy_mask[s:e]
        if np.any(block_heavy):
            coords = np.asarray(atom_array.coord[s:e][block_heavy], dtype=np.float64)
        else:
            coords = np.asarray(atom_array.coord[s:e], dtype=np.float64)
        if coords.shape[0] == 0:
            continue
        coords_chunks.append(coords)
        block_chunks.append(np.full((coords.shape[0],), b_idx, dtype=np.int64))

    if not coords_chunks:
        return (
            torch.empty((0, 3), dtype=torch.float64),
            torch.empty((0,), dtype=torch.long),
        )
    return (
        torch.as_tensor(np.vstack(coords_chunks), dtype=torch.float64),
        torch.as_tensor(np.concatenate(block_chunks), dtype=torch.long),
    )


def resolve_interface_active_region(
    prepared: PreparedComplex,
    radius_angstrom: float = 12.0,
    explicit_residues: Sequence[ResidueId] | None = None,
) -> frozenset[int]:
    """Return block indices in the 12.0 A cross-partner interface or explicit residue mask."""
    if not isinstance(prepared, PreparedComplex):
        raise TypeError(
            f"prepared must be a PreparedComplex, got {type(prepared).__name__}."
        )
    if (
        isinstance(radius_angstrom, bool)
        or not isinstance(radius_angstrom, Real)
        or not math.isfinite(float(radius_angstrom))
        or float(radius_angstrom) <= 0.0
    ):
        raise ValidationError(
            f"radius_angstrom must be a finite positive number, got {radius_angstrom!r}.",
            hint="Use a positive distance cutoff in Angstroms (default 12.0).",
        )
    radius = float(radius_angstrom)

    if explicit_residues is not None:
        if isinstance(explicit_residues, (str, bytes)):
            raise TypeError("explicit_residues must be a sequence of ResidueId objects, not str.")
        indices: list[int] = []
        for rid in explicit_residues:
            if not isinstance(rid, ResidueId):
                raise TypeError(
                    f"explicit_residues entries must be ResidueId, got {type(rid).__name__}."
                )
            indices.append(prepared.numbering_map.to_index(rid))
        return frozenset(indices)

    if not prepared.paratope_block_indices or not prepared.antigen_block_indices:
        return frozenset()

    spans = _residue_spans(prepared.atom_array)
    heavy_mask = _heavy_atom_mask(prepared.atom_array)
    para_coords, para_blocks = _partner_heavy_coords_and_blocks(
        prepared, prepared.paratope_block_indices, spans, heavy_mask
    )
    anti_coords, anti_blocks = _partner_heavy_coords_and_blocks(
        prepared, prepared.antigen_block_indices, spans, heavy_mask
    )
    if para_coords.shape[0] == 0 or anti_coords.shape[0] == 0:
        return frozenset()

    para_hit = torch.zeros((para_coords.shape[0],), dtype=torch.bool)
    anti_hit = torch.zeros((anti_coords.shape[0],), dtype=torch.bool)

    chunk_size = 2048
    for offset in range(0, para_coords.shape[0], chunk_size):
        stop = min(offset + chunk_size, para_coords.shape[0])
        # Exact Euclidean distance in float64 prevents matmul cancellation on large PDB coords.
        dists = torch.cdist(
            para_coords[offset:stop],
            anti_coords,
            compute_mode="donot_use_mm_for_euclid_dist",
        )
        in_cutoff = dists <= radius
        para_hit[offset:stop] |= in_cutoff.any(dim=1)
        anti_hit |= in_cutoff.any(dim=0)

    selected_para = torch.unique(para_blocks[para_hit]).tolist()
    selected_anti = torch.unique(anti_blocks[anti_hit]).tolist()
    return expand_glycosidic_components(
        frozenset(selected_para) | frozenset(selected_anti),
        prepared.covalent_links,
    )


def normalize_active_region(
    prepared: PreparedComplex,
    active_region: Iterable[int] | None,
    *,
    default_radius_angstrom: float,
) -> frozenset[int]:
    """Resolve default active region when ``None`` or validate explicit block indices."""
    if not isinstance(prepared, PreparedComplex):
        raise TypeError(
            f"prepared must be a PreparedComplex, got {type(prepared).__name__}."
        )
    if active_region is None:
        return resolve_interface_active_region(
            prepared, radius_angstrom=default_radius_angstrom
        )
    if isinstance(active_region, (str, bytes)) or not isinstance(active_region, Iterable):
        raise TypeError(
            f"active_region must be an iterable of block indices, got {type(active_region).__name__}."
        )

    n_blocks = len(prepared.numbering_map)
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


@dataclass(frozen=True)
class EnsembleResult:
    """Output of a Phase-1 ensemble generator."""

    pose_stack: Any
    frame_energies: tuple[float, ...]
    active_region_indices: frozenset[int]
    cache_key: str | None
    cache_hit: bool
    phase2_override: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class EnsembleGenerator(Protocol):
    """Protocol implemented by all boundry Phase-1 conformational ensemble generators."""

    def generate(
        self,
        prepared: PreparedComplex,
        device: torch.device,
        *,
        active_region: frozenset[int] | None = None,
        cache: EnsembleCache | None = None,
    ) -> EnsembleResult:
        """Generate or load a WT PoseStack ensemble on ``device``."""
        ...
