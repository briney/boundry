"""Per-protocol beta2016 1D natural cubic spline GAM calibration, nested CV, and JSON registry."""

from __future__ import annotations

import itertools
import json
import math
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from importlib.resources import files
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Literal

import numpy as np

from boundry.core.errors import ValidationError
from boundry.core.types import DdGResult
from boundry.ensembles.base import (
    OpenMMMdConfig,
    OpenMMMdFastRelaxConfig,
    ProtocolConfig,
    SingleFrameConfig,
    TmolBackrubConfig,
    TmolFastRelaxConfig,
    parse_protocol_config,
)

GamFeatureSet = Literal["interface_only", "interface_plus_stability"]

GAM_SCHEMA_VERSION = "1.0"
_VALID_FEATURE_SETS: tuple[str, ...] = ("interface_only", "interface_plus_stability")
_VALID_SOURCES: tuple[str, ...] = ("interface", "stability")
_SAFE_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_-]*$")
_MONOTONE_GRID_POINTS_PER_INTERVAL = 32
_UNCONSTRAINED_VIOL_TOL = 1e-9
_FISTA_MAX_ITER = 10_000

_PROTOCOL_CONFIG_TYPES = (
    SingleFrameConfig,
    OpenMMMdConfig,
    TmolBackrubConfig,
    TmolFastRelaxConfig,
    OpenMMMdFastRelaxConfig,
)


def _validate_safe_identifier(value: str, *, field_name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a str, got {type(value).__name__}.")
    cleaned = value.strip()
    if (
        not cleaned
        or ".." in cleaned
        or "/" in cleaned
        or "\\" in cleaned
        or _SAFE_IDENTIFIER_RE.fullmatch(cleaned) is None
    ):
        raise ValidationError(
            f"Invalid {field_name} {value!r}.",
            hint=(
                f"Use a non-empty alphanumeric/hyphen/underscore identifier for {field_name} "
                "without '/', '\\', or '..'."
            ),
        )
    return cleaned


def _validate_finite_float(value: Any, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
        raise ValidationError(
            f"{name} must be a finite real number, got {value!r}.",
            hint=f"Ensure {name} does not contain NaN, Inf, or non-numeric values.",
        )
    return float(value)


def _validate_non_negative_float(value: Any, *, name: str) -> float:
    fval = _validate_finite_float(value, name=name)
    if fval < 0.0:
        raise ValidationError(
            f"{name} must be non-negative, got {fval!r}.",
            hint=f"Specify {name} >= 0.0.",
        )
    return fval


def _validate_positive_int(value: Any, *, name: str, min_val: int) -> int:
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


def _reject_json_constant(token: str) -> Any:
    raise ValidationError(
        f"Invalid non-finite JSON constant {token!r} in GAM artifact.",
        hint="GAM JSON artifacts must contain only finite floating-point numbers.",
    )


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


def normalize_gam_protocol_id(protocol: ProtocolConfig | str) -> str:
    """Map a ProtocolConfig or preset/custom protocol name to its canonical GAM identifier."""
    if isinstance(protocol, _PROTOCOL_CONFIG_TYPES):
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
        return _validate_safe_identifier(cleaned, field_name="protocol_id")
    return _canonical_id_from_config(parsed_cfg)


def normalize_gam_split(split: str) -> str:
    """Normalize benchmark split aliases (mapping 'ab_ag' -> 'ab_bind') and validate path safety."""
    cleaned = _validate_safe_identifier(split, field_name="split")
    lowered = cleaned.lower()
    if lowered == "ab_ag":
        return "ab_bind"
    if lowered in ("ab_bind", "ab_bind_homology", "zemu", "skempi_all", "custom"):
        return lowered
    return cleaned


@dataclass(frozen=True)
class GamObservation:
    """Single mutation observation used to fit or evaluate a beta2016 GAM."""

    entry_id: str
    cluster_id: str
    ddg_exp: float
    interface_deltas: Mapping[str, float]
    stability_deltas: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class GamFitConfig:
    """Hyperparameters governing spline basis construction, regularization, and nested CV."""

    n_knots: int = 5
    clamp_quantiles: tuple[float, float] = (0.01, 0.99)
    ridge_grid: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 10.0)
    shrink_grid: tuple[float, ...] = (0.1, 1.0, 10.0)
    monotone_increasing_terms: tuple[str, ...] = ()
    feature_set: GamFeatureSet = "interface_only"
    outer_folds: int = 5
    inner_folds: int = 4
    seed: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "n_knots", _validate_positive_int(self.n_knots, name="n_knots", min_val=2)
        )
        if len(self.clamp_quantiles) != 2:
            raise ValidationError(
                f"clamp_quantiles must have length 2, got {len(self.clamp_quantiles)}.",
                hint="Pass a (low, high) quantile pair in [0.0, 1.0], e.g. (0.01, 0.99).",
            )
        q_low = _validate_finite_float(self.clamp_quantiles[0], name="clamp_quantiles[0]")
        q_high = _validate_finite_float(self.clamp_quantiles[1], name="clamp_quantiles[1]")
        if not (0.0 <= q_low < q_high <= 1.0):
            raise ValidationError(
                f"clamp_quantiles must satisfy 0.0 <= low < high <= 1.0, got {(q_low, q_high)!r}.",
                hint="Use quantiles such as (0.01, 0.99).",
            )
        object.__setattr__(self, "clamp_quantiles", (q_low, q_high))

        if len(self.ridge_grid) == 0:
            raise ValidationError("ridge_grid must be non-empty.", hint="Provide >= 1 ridge alpha.")
        ridge_vals = tuple(
            _validate_non_negative_float(val, name=f"ridge_grid[{idx}]")
            for idx, val in enumerate(self.ridge_grid)
        )
        object.__setattr__(self, "ridge_grid", ridge_vals)

        if len(self.shrink_grid) == 0:
            raise ValidationError("shrink_grid must be non-empty.", hint="Provide >= 1 shrink alpha.")
        shrink_vals = tuple(
            _validate_non_negative_float(val, name=f"shrink_grid[{idx}]")
            for idx, val in enumerate(self.shrink_grid)
        )
        object.__setattr__(self, "shrink_grid", shrink_vals)

        if isinstance(self.monotone_increasing_terms, str):
            raise ValidationError(
                "monotone_increasing_terms must be a tuple/sequence of term names, not str.",
                hint="Pass e.g. ('fa_ljrep',) instead of 'fa_ljrep'.",
            )
        object.__setattr__(
            self,
            "monotone_increasing_terms",
            tuple(str(term) for term in self.monotone_increasing_terms),
        )

        if self.feature_set not in _VALID_FEATURE_SETS:
            raise ValidationError(
                f"Unknown feature_set {self.feature_set!r}.",
                hint=f"Valid feature_set values: {', '.join(_VALID_FEATURE_SETS)}.",
            )
        object.__setattr__(
            self,
            "outer_folds",
            _validate_positive_int(self.outer_folds, name="outer_folds", min_val=2),
        )
        object.__setattr__(
            self,
            "inner_folds",
            _validate_positive_int(self.inner_folds, name="inner_folds", min_val=2),
        )
        if isinstance(self.seed, bool) or not isinstance(self.seed, Integral):
            raise ValidationError(
                f"seed must be an integer, got {type(self.seed).__name__}.",
                hint="Specify an integer RNG seed.",
            )
        object.__setattr__(self, "seed", int(self.seed))


@dataclass(frozen=True)
class SplineFeatureModel:
    """Fitted 1D clamped natural cubic spline parameters for a single score term."""

    name: str
    source: Literal["interface", "stability"]
    knots: tuple[float, ...]
    clamp_min: float
    clamp_max: float
    basis_means: tuple[float, ...]
    coef: tuple[float, ...]
    monotone_increasing: bool = False


def _eval_spline_basis_1d(u: np.ndarray, knots: tuple[float, ...]) -> np.ndarray:
    """Evaluate ESL Eq. 5.4 natural cubic spline basis columns (without intercept) on clamped u."""
    n = int(u.shape[0])
    k_count = len(knots)
    if k_count < 2:
        return np.empty((n, 0), dtype=np.float64)
    if k_count == 2:
        return u[:, None]

    k_last = knots[-1]
    d_cols = np.empty((n, k_count - 1), dtype=np.float64)
    for j in range(k_count - 1):
        denom = k_last - knots[j]
        pos_j = np.maximum(0.0, u - knots[j]) ** 3
        pos_last = np.maximum(0.0, u - k_last) ** 3
        d_cols[:, j] = (pos_j - pos_last) / denom

    basis = np.empty((n, k_count - 1), dtype=np.float64)
    basis[:, 0] = u
    d_ref = d_cols[:, k_count - 2]
    for j in range(k_count - 2):
        basis[:, j + 1] = d_cols[:, j] - d_ref
    return basis


def _eval_spline_basis_deriv_1d(grid: np.ndarray, knots: tuple[float, ...]) -> np.ndarray:
    """Evaluate analytic first derivatives N'(u) matching _eval_spline_basis_1d."""
    m = int(grid.shape[0])
    k_count = len(knots)
    if k_count < 2:
        return np.empty((m, 0), dtype=np.float64)
    if k_count == 2:
        return np.ones((m, 1), dtype=np.float64)

    k_last = knots[-1]
    dd_cols = np.empty((m, k_count - 1), dtype=np.float64)
    for j in range(k_count - 1):
        denom = k_last - knots[j]
        dp_j = 3.0 * (np.maximum(0.0, grid - knots[j]) ** 2)
        dp_last = 3.0 * (np.maximum(0.0, grid - k_last) ** 2)
        dd_cols[:, j] = (dp_j - dp_last) / denom

    deriv = np.empty((m, k_count - 1), dtype=np.float64)
    deriv[:, 0] = 1.0
    dd_ref = dd_cols[:, k_count - 2]
    for j in range(k_count - 2):
        deriv[:, j + 1] = dd_cols[:, j] - dd_ref
    return deriv


def _eval_feature_contribution(values: np.ndarray, feat: SplineFeatureModel) -> np.ndarray:
    """Evaluate centered, tail-clamped 1D spline contribution for a batch of feature values."""
    if not feat.coef:
        return np.zeros((values.shape[0],), dtype=np.float64)
    u = np.clip(values, feat.clamp_min, feat.clamp_max)
    basis = _eval_spline_basis_1d(u, feat.knots)
    means = np.asarray(feat.basis_means, dtype=np.float64)
    coef = np.asarray(feat.coef, dtype=np.float64)
    return (basis - means) @ coef


def _extract_feature_value(
    feat: SplineFeatureModel,
    interface_deltas: Mapping[str, float],
    stability_deltas: Mapping[str, float] | None,
) -> float:
    if feat.source == "interface":
        raw = interface_deltas.get(feat.name, 0.0)
    else:
        raw = 0.0 if stability_deltas is None else stability_deltas.get(feat.name, 0.0)
    return _validate_finite_float(raw, name=f"{feat.source}_deltas[{feat.name!r}]")


@dataclass(frozen=True)
class GamModel:
    """Serialized/calibrated per-protocol beta2016 1D-spline GAM."""

    schema_version: str
    protocol_id: str
    split: str
    feature_set: GamFeatureSet
    intercept: float
    features: tuple[SplineFeatureModel, ...]
    training_metadata: dict[str, Any] = field(default_factory=dict)

    def predict_one(
        self,
        interface_deltas: Mapping[str, float],
        stability_deltas: Mapping[str, float] | None = None,
    ) -> float:
        """Predict calibrated ddG for one observation's per-term deltas."""
        total = float(self.intercept)
        for feat in self.features:
            if not feat.coef:
                continue
            val = _extract_feature_value(feat, interface_deltas, stability_deltas)
            arr = np.array([val], dtype=np.float64)
            total += float(_eval_feature_contribution(arr, feat)[0])
        return float(total)

    def predict_batch(self, observations: Sequence[GamObservation]) -> np.ndarray:
        """Predict calibrated ddG across a sequence of GamObservation instances."""
        n = len(observations)
        if n == 0:
            return np.empty((0,), dtype=np.float64)
        preds = np.full((n,), float(self.intercept), dtype=np.float64)
        for feat in self.features:
            if not feat.coef:
                continue
            vals = np.array(
                [
                    _extract_feature_value(feat, obs.interface_deltas, obs.stability_deltas)
                    for obs in observations
                ],
                dtype=np.float64,
            )
            preds += _eval_feature_contribution(vals, feat)
        return preds

    def apply_to_results(self, results: Sequence[DdGResult]) -> list[DdGResult]:
        """Populate ddg_gam on DdGResult objects without mutating ddg_raw or inputs."""
        return [
            replace(
                res,
                ddg_gam=self.predict_one(
                    res.per_term_interface_deltas,
                    res.per_term_stability_deltas,
                ),
            )
            for res in results
        ]

    def to_dict(self) -> dict[str, Any]:
        """Serialize model parameters and metadata to a JSON-compatible dictionary."""
        return {
            "schema_version": self.schema_version,
            "protocol_id": self.protocol_id,
            "split": self.split,
            "feature_set": self.feature_set,
            "intercept": float(self.intercept),
            "features": [
                {
                    "name": feat.name,
                    "source": feat.source,
                    "knots": [float(k) for k in feat.knots],
                    "clamp_min": float(feat.clamp_min),
                    "clamp_max": float(feat.clamp_max),
                    "basis_means": [float(m) for m in feat.basis_means],
                    "coef": [float(c) for c in feat.coef],
                    "monotone_increasing": bool(feat.monotone_increasing),
                }
                for feat in self.features
            ],
            "training_metadata": dict(self.training_metadata),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> GamModel:
        """Validate and deserialize a GamModel from a dictionary payload."""
        if not isinstance(payload, Mapping):
            raise ValidationError(
                f"GAM artifact payload must be a JSON object, got {type(payload).__name__}.",
                hint="Ensure the GAM artifact file contains a JSON dictionary.",
            )

        required_keys = (
            "schema_version",
            "protocol_id",
            "split",
            "feature_set",
            "intercept",
            "features",
        )
        for key in required_keys:
            if key not in payload:
                raise ValidationError(
                    f"Malformed GAM artifact: missing required field {key!r}.",
                    hint="Re-export the GAM artifact with save_gam_artifact().",
                )

        schema_version = payload["schema_version"]
        if schema_version != GAM_SCHEMA_VERSION:
            raise ValidationError(
                f"Unsupported GAM schema_version {schema_version!r}; expected {GAM_SCHEMA_VERSION!r}.",
                hint="Regenerate the GAM artifact using the current boundry version.",
            )

        if not isinstance(payload["protocol_id"], str):
            raise ValidationError(
                "Malformed GAM artifact: 'protocol_id' must be a string.",
                hint="Re-export the GAM artifact with save_gam_artifact().",
            )
        if not isinstance(payload["split"], str):
            raise ValidationError(
                "Malformed GAM artifact: 'split' must be a string.",
                hint="Re-export the GAM artifact with save_gam_artifact().",
            )

        protocol_id = _validate_safe_identifier(payload["protocol_id"], field_name="protocol_id")
        split = normalize_gam_split(payload["split"])

        feature_set = payload["feature_set"]
        if feature_set not in _VALID_FEATURE_SETS:
            raise ValidationError(
                f"Malformed GAM artifact: invalid feature_set {feature_set!r}.",
                hint=f"Expected one of {', '.join(_VALID_FEATURE_SETS)}.",
            )

        intercept = _validate_finite_float(payload["intercept"], name="intercept")

        raw_features = payload["features"]
        if not isinstance(raw_features, Sequence) or isinstance(raw_features, (str, bytes)):
            raise ValidationError(
                "Malformed GAM artifact: 'features' must be a list.",
                hint="Re-export the GAM artifact with save_gam_artifact().",
            )

        features: list[SplineFeatureModel] = []
        for idx, raw_feat in enumerate(raw_features):
            if not isinstance(raw_feat, Mapping):
                raise ValidationError(
                    f"Malformed GAM artifact: features[{idx}] must be an object.",
                    hint="Re-export the GAM artifact with save_gam_artifact().",
                )
            for fkey in ("name", "source", "knots", "clamp_min", "clamp_max", "basis_means", "coef"):
                if fkey not in raw_feat:
                    raise ValidationError(
                        f"Malformed GAM artifact: features[{idx}] missing {fkey!r}.",
                        hint="Re-export the GAM artifact with save_gam_artifact().",
                    )

            fname = raw_feat["name"]
            if not isinstance(fname, str) or not fname.strip():
                raise ValidationError(
                    f"Malformed GAM artifact: features[{idx}].name must be a non-empty string.",
                    hint="Re-export the GAM artifact with save_gam_artifact().",
                )
            fsource = raw_feat["source"]
            if fsource not in _VALID_SOURCES:
                raise ValidationError(
                    f"Malformed GAM artifact: features[{idx}].source {fsource!r} invalid.",
                    hint="Expected 'interface' or 'stability'.",
                )

            clamp_min = _validate_finite_float(
                raw_feat["clamp_min"], name=f"features[{idx}].clamp_min"
            )
            clamp_max = _validate_finite_float(
                raw_feat["clamp_max"], name=f"features[{idx}].clamp_max"
            )
            if clamp_min > clamp_max:
                raise ValidationError(
                    f"Malformed GAM artifact: features[{idx}] clamp_min > clamp_max.",
                    hint="Ensure clamp_min <= clamp_max.",
                )

            raw_knots = raw_feat["knots"]
            raw_means = raw_feat["basis_means"]
            raw_coef = raw_feat["coef"]
            if (
                not isinstance(raw_knots, Sequence)
                or isinstance(raw_knots, (str, bytes))
                or not isinstance(raw_means, Sequence)
                or isinstance(raw_means, (str, bytes))
                or not isinstance(raw_coef, Sequence)
                or isinstance(raw_coef, (str, bytes))
            ):
                raise ValidationError(
                    f"Malformed GAM artifact: features[{idx}] arrays must be JSON lists.",
                    hint="Re-export the GAM artifact with save_gam_artifact().",
                )

            knots = tuple(
                _validate_finite_float(k, name=f"features[{idx}].knots[{k_i}]")
                for k_i, k in enumerate(raw_knots)
            )
            for k_i in range(len(knots) - 1):
                if knots[k_i] >= knots[k_i + 1]:
                    raise ValidationError(
                        f"Malformed GAM artifact: features[{idx}].knots must be strictly increasing.",
                        hint="Ensure spline knots are strictly ordered.",
                    )

            basis_means = tuple(
                _validate_finite_float(m, name=f"features[{idx}].basis_means[{m_i}]")
                for m_i, m in enumerate(raw_means)
            )
            coef = tuple(
                _validate_finite_float(c, name=f"features[{idx}].coef[{c_i}]")
                for c_i, c in enumerate(raw_coef)
            )
            if len(basis_means) != len(coef):
                raise ValidationError(
                    f"Malformed GAM artifact: features[{idx}] basis_means/coef length mismatch.",
                    hint="Ensure len(basis_means) == len(coef).",
                )
            if coef:
                expected_cols = 1 if len(knots) == 2 else len(knots) - 1
                if len(knots) < 2 or len(coef) != expected_cols:
                    raise ValidationError(
                        f"Malformed GAM artifact: features[{idx}] coef count {len(coef)} does not "
                        f"match knots count {len(knots)}.",
                        hint="Ensure spline basis dimension matches len(knots).",
                    )

            raw_monotone = raw_feat.get("monotone_increasing", False)
            if not isinstance(raw_monotone, bool):
                raise ValidationError(
                    f"Malformed GAM artifact: features[{idx}].monotone_increasing must be a bool.",
                    hint="Use true/false for monotone_increasing.",
                )
            monotone = raw_monotone
            features.append(
                SplineFeatureModel(
                    name=fname,
                    source=fsource,
                    knots=knots,
                    clamp_min=clamp_min,
                    clamp_max=clamp_max,
                    basis_means=basis_means,
                    coef=coef,
                    monotone_increasing=monotone,
                )
            )

        raw_meta = payload.get("training_metadata", {})
        if not isinstance(raw_meta, Mapping):
            raise ValidationError(
                "Malformed GAM artifact: 'training_metadata' must be a JSON object.",
                hint="Re-export the GAM artifact with save_gam_artifact().",
            )

        return cls(
            schema_version=schema_version,
            protocol_id=protocol_id,
            split=split,
            feature_set=feature_set,
            intercept=intercept,
            features=tuple(features),
            training_metadata=dict(raw_meta),
        )


@dataclass(frozen=True)
class NestedCvGamResult:
    """Out-of-fold predictions, selected regularization grid choices, and final GAM."""

    oof_predictions: np.ndarray
    outer_fold_ids: np.ndarray
    selected_ridge: tuple[float, ...]
    selected_shrink: tuple[float | None, ...]
    final_model: GamModel


def group_kfold_indices(
    cluster_ids: Sequence[str],
    n_splits: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create balanced train/test fold indices with zero cluster_id overlap across folds."""
    _validate_positive_int(n_splits, name="n_splits", min_val=2)
    if isinstance(cluster_ids, (str, bytes)):
        raise ValidationError(
            "cluster_ids must be a sequence of cluster strings, not a bare string.",
            hint="Pass a list or tuple of cluster_id strings.",
        )
    if len(cluster_ids) == 0:
        raise ValidationError(
            "cluster_ids must be non-empty for group k-fold splitting.",
            hint="Provide at least 2 observations spanning at least 2 distinct clusters.",
        )

    indices_by_cluster: dict[str, list[int]] = {}
    for idx, cid in enumerate(cluster_ids):
        if not isinstance(cid, str) or not cid.strip():
            raise ValidationError(
                f"cluster_ids[{idx}] must be a non-empty string, got {cid!r}.",
                hint="Assign a non-empty cluster_id to every GamObservation.",
            )
        indices_by_cluster.setdefault(cid, []).append(idx)

    n_clusters = len(indices_by_cluster)
    if n_clusters < 2:
        raise ValidationError(
            f"At least 2 unique clusters are required for group k-fold CV, got {n_clusters}.",
            hint="Ensure observations span at least 2 homologous-complex clusters.",
        )

    effective_splits = min(int(n_splits), n_clusters)
    sorted_clusters = sorted(
        indices_by_cluster.items(),
        key=lambda item: (-len(item[1]), item[0]),
    )

    fold_buckets: list[list[int]] = [[] for _ in range(effective_splits)]
    for _cid, idxs in sorted_clusters:
        target_fold = min(range(effective_splits), key=lambda f: (len(fold_buckets[f]), f))
        fold_buckets[target_fold].extend(idxs)

    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for fold_idx in range(effective_splits):
        test_arr = np.array(sorted(fold_buckets[fold_idx]), dtype=np.int64)
        train_arr = np.array(
            sorted(idx for f_i, bucket in enumerate(fold_buckets) if f_i != fold_idx for idx in bucket),
            dtype=np.int64,
        )
        splits.append((train_arr, test_arr))
    return splits


def _validate_observations(
    observations: Sequence[GamObservation],
    *,
    feature_set: GamFeatureSet,
) -> None:
    if len(observations) == 0:
        raise ValidationError(
            "observations must be non-empty when fitting a GAM.",
            hint="Provide at least one GamObservation.",
        )
    check_stability = feature_set == "interface_plus_stability"
    for idx, obs in enumerate(observations):
        if not isinstance(obs, GamObservation):
            raise TypeError(
                f"observations[{idx}] must be a GamObservation, got {type(obs).__name__}."
            )
        if not isinstance(obs.entry_id, str) or not obs.entry_id.strip():
            raise ValidationError(
                f"observations[{idx}].entry_id must be a non-empty string.",
                hint="Assign a unique entry_id to each observation.",
            )
        if not isinstance(obs.cluster_id, str) or not obs.cluster_id.strip():
            raise ValidationError(
                f"observations[{idx}].cluster_id must be a non-empty string.",
                hint="Assign a homologous-complex cluster_id to each observation.",
            )
        _validate_finite_float(obs.ddg_exp, name=f"observations[{idx}].ddg_exp")
        sources: tuple[tuple[str, Mapping[str, float]], ...] = (
            (("interface_deltas", obs.interface_deltas), ("stability_deltas", obs.stability_deltas))
            if check_stability
            else (("interface_deltas", obs.interface_deltas),)
        )
        for mapping_name, delta_map in sources:
            for key, val in delta_map.items():
                if not isinstance(key, str) or not key.strip():
                    raise ValidationError(
                        f"observations[{idx}].{mapping_name} keys must be non-empty strings, got {key!r}.",
                        hint="Use non-empty score-term names as feature keys.",
                    )
                _validate_finite_float(
                    val, name=f"observations[{idx}].{mapping_name}[{key!r}]"
                )


def _is_monotone_feature(
    name: str,
    source: Literal["interface", "stability"],
    monotone_terms: tuple[str, ...],
) -> bool:
    return name in monotone_terms or f"{source}:{name}" in monotone_terms


def _build_feature_knots(
    values: np.ndarray,
    config: GamFitConfig,
) -> tuple[float, float, tuple[float, ...]]:
    q_low, q_high = config.clamp_quantiles
    clamp_min = float(np.quantile(values, q_low))
    clamp_max = float(np.quantile(values, q_high))
    if clamp_max <= clamp_min:
        clamp_min = float(np.min(values))
        clamp_max = float(np.max(values))

    u = np.clip(values, clamp_min, clamp_max)
    tol = 1e-12 * max(1.0, abs(clamp_min), abs(clamp_max))
    if clamp_max - clamp_min <= tol or np.unique(u).size < 2:
        return clamp_min, clamp_max, (clamp_min,)

    raw_knots = np.quantile(u, np.linspace(0.0, 1.0, config.n_knots))
    knots: list[float] = [clamp_min]
    for raw_k in raw_knots[1:-1]:
        kf = float(raw_k)
        if (kf - knots[-1]) > tol and (clamp_max - kf) > tol:
            knots.append(kf)
    knots.append(clamp_max)
    return clamp_min, clamp_max, tuple(knots)


def _monotone_derivative_grid(knots: tuple[float, ...]) -> np.ndarray:
    if len(knots) <= 2:
        return np.array([knots[0]], dtype=np.float64)
    chunks = [
        np.linspace(knots[i], knots[i + 1], _MONOTONE_GRID_POINTS_PER_INTERVAL)
        for i in range(len(knots) - 1)
    ]
    return np.unique(np.concatenate(chunks))


def _feature_penalty_scales(clamp_min: float, clamp_max: float, width: int) -> np.ndarray:
    """Compute deterministic diagonal ridge/shrinkage scales matching ESL Eq. 5.4 basis magnitude."""
    if width <= 0:
        return np.empty((0,), dtype=np.float64)
    span = max(float(clamp_max) - float(clamp_min), 1.0)
    scales = np.empty((width,), dtype=np.float64)
    scales[0] = span * span
    if width > 1:
        scales[1:] = span**4
    return scales


def _nnls_lawson_hanson(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve non-negative least squares min_{x >= 0} ||A x - b||_2 in pure numpy."""
    m, n = a.shape
    max_iter = 10 * max(m, n, 1)
    x = np.zeros((n,), dtype=np.float64)
    passive = np.zeros((n,), dtype=bool)
    tol = 1e-13 * max(1.0, float(np.linalg.norm(a, ord=np.inf)))
    w = a.T @ (b - a @ x)

    outer_it = 0
    while np.any(~passive) and float(np.max(w[~passive])) > tol:
        if outer_it >= max_iter:
            break
        outer_it += 1
        candidates = np.flatnonzero(~passive)
        t_idx = int(candidates[int(np.argmax(w[candidates]))])
        passive[t_idx] = True

        inner_it = 0
        while np.any(passive) and inner_it < max_iter:
            inner_it += 1
            p_idx = np.flatnonzero(passive)
            z = np.zeros((n,), dtype=np.float64)
            z_p, *_ = np.linalg.lstsq(a[:, p_idx], b, rcond=1e-14)
            z[p_idx] = z_p
            if np.all(z[p_idx] > 0.0):
                x = z
                break
            neg_mask = passive & (z <= 0.0)
            denom = x[neg_mask] - z[neg_mask]
            ratios = np.where(denom > 0.0, x[neg_mask] / denom, np.inf)
            alpha = float(np.min(ratios))
            if not math.isfinite(alpha):
                x[neg_mask] = 0.0
                passive[neg_mask] = False
                break
            x = x + alpha * (z - x)
            x[x <= 1e-15] = 0.0
            passive[x == 0.0] = False

        w = a.T @ (b - a @ x)
    return x


def _solve_monotone_ldp_qp(
    *,
    l_chol: np.ndarray,
    h_spd: np.ndarray,
    rhs: np.ndarray,
    w_unc: np.ndarray,
    g_aug: np.ndarray,
    viol: np.ndarray,
) -> np.ndarray:
    """Exact Least-Distance-Program + KKT fallback when dual FISTA is ill-conditioned."""
    g_tilde = np.linalg.solve(l_chol, g_aug.T).T
    h_vec = -viol
    row_scale = np.maximum(1e-12, np.sqrt(np.sum(g_tilde**2, axis=1) + h_vec**2))
    g_s = g_tilde / row_scale[:, None]
    h_s = h_vec / row_scale

    e_mat = np.vstack([g_s.T, h_s[None, :]])
    f_vec = np.zeros((e_mat.shape[0],), dtype=np.float64)
    f_vec[-1] = 1.0
    z = _nnls_lawson_hanson(e_mat, f_vec)
    res = e_mat @ z - f_vec
    denom = float(res[-1])
    if abs(denom) <= 1e-15:
        raise ValidationError(
            "Monotone GAM quadratic program constraints are infeasible.",
            hint="Inspect training observations or increase ridge_alpha.",
        )

    u_opt = -res[:-1] / denom
    w_ldp = w_unc + np.linalg.solve(l_chol.T, u_opt)

    active = np.flatnonzero(z > 0.0)
    if active.size == 0:
        return w_ldp

    # Solve the equality KKT system on active constraints to remove L^{-T} rounding amplification.
    g_act = g_aug[active]
    _u, s_vals, vt_mats = np.linalg.svd(g_act, full_matrices=False)
    if s_vals.size == 0 or s_vals[0] <= 0.0:
        return w_ldp
    rank = int(np.sum(s_vals > 1e-12 * s_vals[0]))
    if rank <= 0:
        return w_ldp
    g_ind = vt_mats[:rank]
    dim = h_spd.shape[0]
    kkt = np.zeros((dim + rank, dim + rank), dtype=np.float64)
    kkt[:dim, :dim] = h_spd
    kkt[:dim, dim:] = -g_ind.T
    kkt[dim:, :dim] = g_ind
    kkt_rhs = np.zeros((dim + rank,), dtype=np.float64)
    kkt_rhs[:dim] = rhs
    try:
        w_kkt = np.linalg.solve(kkt, kkt_rhs)[:dim]
    except np.linalg.LinAlgError:
        return w_ldp
    if np.all(np.isfinite(w_kkt)) and float(np.min(g_aug @ w_kkt)) >= float(np.min(g_aug @ w_ldp)):
        return w_kkt
    return w_ldp


def _solve_joint_spline_qp(
    basis_matrix: np.ndarray,
    y: np.ndarray,
    *,
    ridge_alpha: float,
    shrink_alpha: float | None,
    parent_intercept: float,
    parent_theta: np.ndarray,
    penalty_scales: np.ndarray,
    constraint_g: np.ndarray | None,
) -> tuple[float, np.ndarray]:
    """Solve jointly for [intercept, theta] under ridge, parent shrinkage, and monotonicity."""
    n = int(y.shape[0])
    p = int(basis_matrix.shape[1])
    lam_shrink = 0.0 if shrink_alpha is None else float(shrink_alpha)

    hessian = np.zeros((1 + p, 1 + p), dtype=np.float64)
    hessian[0, 0] = 1.0 + lam_shrink
    rhs = np.zeros((1 + p,), dtype=np.float64)
    rhs[0] = float(np.mean(y)) + lam_shrink * float(parent_intercept)

    if p > 0:
        b_mean = basis_matrix.mean(axis=0)
        hessian[0, 1:] = b_mean
        hessian[1:, 0] = b_mean
        hessian[1:, 1:] = (basis_matrix.T @ basis_matrix) / float(n) + np.diag(
            (float(ridge_alpha) + lam_shrink) * penalty_scales
        )
        rhs[1:] = (basis_matrix.T @ y) / float(n) + lam_shrink * (penalty_scales * parent_theta)

    hessian = 0.5 * (hessian + hessian.T)
    h_spd: np.ndarray | None = None
    l_chol: np.ndarray | None = None
    try:
        l_chol = np.linalg.cholesky(hessian)
        h_spd = hessian
    except np.linalg.LinAlgError:
        scale = max(1.0, float(np.max(np.diag(hessian))))
        eye = np.eye(1 + p, dtype=np.float64)
        for eps in (1e-12, 1e-10, 1e-8, 1e-6):
            cand = hessian + (eps * scale) * eye
            try:
                l_chol = np.linalg.cholesky(cand)
                h_spd = cand
                break
            except np.linalg.LinAlgError:
                continue

    if h_spd is None or l_chol is None:
        raise ValidationError(
            "GAM quadratic program Hessian remained singular after escalating regularization jitter.",
            hint="Increase ridge_alpha or remove collinear/redundant features.",
        )

    w_unc = np.linalg.solve(l_chol.T, np.linalg.solve(l_chol, rhs))
    if constraint_g is None or constraint_g.shape[0] == 0 or p == 0:
        return float(w_unc[0]), w_unc[1:]

    g_aug_orig = np.zeros((constraint_g.shape[0], 1 + p), dtype=np.float64)
    g_aug_orig[:, 1:] = constraint_g
    viol = g_aug_orig @ w_unc
    if float(np.min(viol)) >= -_UNCONSTRAINED_VIOL_TOL:
        return float(w_unc[0]), w_unc[1:]

    # Row-normalize G_aug and apply Jacobi dual scaling (1 / sqrt(Q_ii)) for FISTA conditioning.
    row_norms = np.maximum(1e-12, np.linalg.norm(g_aug_orig, axis=1))
    g_norm = g_aug_orig / row_norms[:, None]
    h_inv_gt = np.linalg.solve(l_chol.T, np.linalg.solve(l_chol, g_norm.T))
    q_mat = g_norm @ h_inv_gt
    q_mat = 0.5 * (q_mat + q_mat.T)

    q_diag = np.diag(q_mat)
    inv_sqrt_q = np.where(q_diag > 1e-15, 1.0 / np.sqrt(np.maximum(q_diag, 1e-15)), 1.0)
    h_inv_gt = h_inv_gt * inv_sqrt_q[None, :]
    q_mat = (q_mat * inv_sqrt_q[:, None]) * inv_sqrt_q[None, :]
    b_vec = (viol / row_norms) * inv_sqrt_q
    total_row_scale = row_norms / inv_sqrt_q

    eig_max = float(np.linalg.eigvalsh(q_mat)[-1])
    if eig_max <= 1e-15:
        w_opt = w_unc
    else:
        step = 0.99 / eig_max
        b_scale = max(1.0, float(np.linalg.norm(b_vec)))
        mu = np.zeros((constraint_g.shape[0],), dtype=np.float64)
        y_mu = mu.copy()
        t = 1.0

        for _ in range(_FISTA_MAX_ITER):
            grad = q_mat @ y_mu + b_vec
            mu_next = np.maximum(0.0, y_mu - step * grad)

            grad_next = q_mat @ mu_next + b_vec
            primal_orig_min = float(np.min(grad_next * total_row_scale))
            comp_slack = float(np.max(np.abs(mu_next * grad_next)))
            step_norm = float(np.linalg.norm(mu_next - mu))
            if (
                primal_orig_min >= -_UNCONSTRAINED_VIOL_TOL
                and comp_slack <= 1e-10 * b_scale
                and step_norm <= 1e-11 * max(1.0, float(np.linalg.norm(mu_next)))
            ):
                mu = mu_next
                break

            if float(np.dot(y_mu - mu_next, mu_next - mu)) > 0.0:
                t_next = 1.0
                y_mu = mu_next.copy()
            else:
                t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
                y_mu = mu_next + ((t - 1.0) / t_next) * (mu_next - mu)
            mu = mu_next
            t = t_next

        w_opt = w_unc + h_inv_gt @ mu

    if not np.all(np.isfinite(w_opt)) or float(np.min(g_aug_orig @ w_opt)) < -1e-6:
        w_opt = _solve_monotone_ldp_qp(
            l_chol=l_chol,
            h_spd=h_spd,
            rhs=rhs,
            w_unc=w_unc,
            g_aug=g_aug_orig,
            viol=viol,
        )

    if not np.all(np.isfinite(w_opt)) or float(np.min(g_aug_orig @ w_opt)) < -1e-5:
        raise ValidationError(
            "Monotone GAM quadratic program failed to achieve primal feasibility.",
            hint="Increase ridge_alpha or verify training observations are well-conditioned.",
        )

    return float(w_opt[0]), w_opt[1:]


def fit_gam(
    observations: Sequence[GamObservation],
    config: GamFitConfig,
    *,
    protocol_id: str = "custom",
    split: str = "custom",
    ridge_alpha: float = 1e-1,
    shrink_alpha: float | None = None,
    parent_model: GamModel | None = None,
) -> GamModel:
    """Fit a regularized 1D natural cubic spline GAM with optional monotonicity and shrinkage."""
    if not isinstance(config, GamFitConfig):
        raise TypeError(f"config must be a GamFitConfig, got {type(config).__name__}.")
    norm_protocol = normalize_gam_protocol_id(protocol_id)
    norm_split = normalize_gam_split(split)
    ridge_val = _validate_non_negative_float(ridge_alpha, name="ridge_alpha")
    shrink_val = (
        None
        if shrink_alpha is None
        else _validate_non_negative_float(shrink_alpha, name="shrink_alpha")
    )

    if parent_model is not None:
        if not isinstance(parent_model, GamModel):
            raise TypeError(
                f"parent_model must be a GamModel or None, got {type(parent_model).__name__}."
            )
        if parent_model.feature_set != config.feature_set:
            raise ValidationError(
                f"parent_model.feature_set ({parent_model.feature_set!r}) does not match "
                f"config.feature_set ({config.feature_set!r}).",
                hint="Use matching feature_set values for parent and child GAM models.",
            )

    _validate_observations(observations, feature_set=config.feature_set)
    n_obs = len(observations)
    y = np.array([float(obs.ddg_exp) for obs in observations], dtype=np.float64)

    feature_specs: list[
        tuple[
            str,
            Literal["interface", "stability"],
            tuple[float, ...],
            float,
            float,
            tuple[float, ...],
            tuple[float, ...],
            bool,
            np.ndarray,
        ]
    ] = []

    if parent_model is not None:
        for p_feat in parent_model.features:
            mono = _is_monotone_feature(
                p_feat.name, p_feat.source, config.monotone_increasing_terms
            )
            vals = np.array(
                [
                    float(obs.interface_deltas.get(p_feat.name, 0.0))
                    if p_feat.source == "interface"
                    else float(obs.stability_deltas.get(p_feat.name, 0.0))
                    for obs in observations
                ],
                dtype=np.float64,
            )
            feature_specs.append(
                (
                    p_feat.name,
                    p_feat.source,
                    p_feat.knots,
                    p_feat.clamp_min,
                    p_feat.clamp_max,
                    p_feat.basis_means,
                    p_feat.coef,
                    mono,
                    vals,
                )
            )
    else:
        sources_to_collect: list[
            tuple[Literal["interface", "stability"], list[Mapping[str, float]]]
        ] = [("interface", [obs.interface_deltas for obs in observations])]
        if config.feature_set == "interface_plus_stability":
            sources_to_collect.append(
                ("stability", [obs.stability_deltas for obs in observations])
            )

        for source_name, mappings in sources_to_collect:
            keys = sorted({k for mapping in mappings for k in mapping})
            for key in keys:
                vals = np.array(
                    [float(mapping.get(key, 0.0)) for mapping in mappings],
                    dtype=np.float64,
                )
                clamp_min, clamp_max, knots = _build_feature_knots(vals, config)
                mono = _is_monotone_feature(
                    key, source_name, config.monotone_increasing_terms
                )
                if len(knots) < 2:
                    feature_specs.append(
                        (key, source_name, knots, clamp_min, clamp_max, (), (), mono, vals)
                    )
                else:
                    u = np.clip(vals, clamp_min, clamp_max)
                    raw_b = _eval_spline_basis_1d(u, knots)
                    means = tuple(float(m) for m in raw_b.mean(axis=0))
                    feature_specs.append(
                        (key, source_name, knots, clamp_min, clamp_max, means, (), mono, vals)
                    )

    b_blocks: list[np.ndarray] = []
    parent_theta_blocks: list[np.ndarray] = []
    scale_blocks: list[np.ndarray] = []
    active_col_slices: list[tuple[int, int, tuple[float, ...], bool] | None] = []
    col_offset = 0

    for (
        _name,
        _source,
        knots,
        clamp_min,
        clamp_max,
        basis_means,
        p_coef,
        mono,
        vals,
    ) in feature_specs:
        is_active = len(knots) >= 2 and (parent_model is None or len(p_coef) > 0)
        if not is_active:
            active_col_slices.append(None)
            continue

        u = np.clip(vals, clamp_min, clamp_max)
        raw_b = _eval_spline_basis_1d(u, knots)
        centered_b = raw_b - np.asarray(basis_means, dtype=np.float64)
        width = int(centered_b.shape[1])

        b_blocks.append(centered_b)
        scale_blocks.append(_feature_penalty_scales(clamp_min, clamp_max, width))
        if parent_model is not None:
            parent_theta_blocks.append(np.asarray(p_coef, dtype=np.float64))
        else:
            parent_theta_blocks.append(np.zeros((width,), dtype=np.float64))

        active_col_slices.append((col_offset, col_offset + width, knots, mono))
        col_offset += width

    total_p = col_offset
    if total_p > 0:
        basis_matrix = np.hstack(b_blocks)
        parent_theta = np.concatenate(parent_theta_blocks)
        penalty_scales = np.concatenate(scale_blocks)
    else:
        basis_matrix = np.empty((n_obs, 0), dtype=np.float64)
        parent_theta = np.empty((0,), dtype=np.float64)
        penalty_scales = np.empty((0,), dtype=np.float64)

    g_rows: list[np.ndarray] = []
    for spec_slice in active_col_slices:
        if spec_slice is None:
            continue
        start_c, stop_c, knots, mono = spec_slice
        if not mono:
            continue
        grid = _monotone_derivative_grid(knots)
        deriv_block = _eval_spline_basis_deriv_1d(grid, knots)
        g_block = np.zeros((deriv_block.shape[0], total_p), dtype=np.float64)
        g_block[:, start_c:stop_c] = deriv_block
        g_rows.append(g_block)

    constraint_g = np.vstack(g_rows) if g_rows else None
    parent_intercept = 0.0 if parent_model is None else float(parent_model.intercept)

    intercept, theta = _solve_joint_spline_qp(
        basis_matrix,
        y,
        ridge_alpha=ridge_val,
        shrink_alpha=shrink_val if parent_model is not None else None,
        parent_intercept=parent_intercept,
        parent_theta=parent_theta,
        penalty_scales=penalty_scales,
        constraint_g=constraint_g,
    )

    fitted_features: list[SplineFeatureModel] = []
    for (
        name,
        source,
        knots,
        clamp_min,
        clamp_max,
        basis_means,
        _p_coef,
        mono,
        _vals,
    ), spec_slice in zip(feature_specs, active_col_slices, strict=True):
        if spec_slice is None:
            fitted_features.append(
                SplineFeatureModel(
                    name=name,
                    source=source,
                    knots=knots,
                    clamp_min=clamp_min,
                    clamp_max=clamp_max,
                    basis_means=(),
                    coef=(),
                    monotone_increasing=mono,
                )
            )
        else:
            start_c, stop_c, _k, _m = spec_slice
            fitted_features.append(
                SplineFeatureModel(
                    name=name,
                    source=source,
                    knots=knots,
                    clamp_min=clamp_min,
                    clamp_max=clamp_max,
                    basis_means=basis_means,
                    coef=tuple(float(v) for v in theta[start_c:stop_c]),
                    monotone_increasing=mono,
                )
            )

    training_metadata: dict[str, Any] = {
        "n_observations": n_obs,
        "n_clusters": len({obs.cluster_id for obs in observations}),
        "n_knots": config.n_knots,
        "clamp_quantiles": list(config.clamp_quantiles),
        "ridge_alpha": ridge_val,
        "shrink_alpha": shrink_val if parent_model is not None else None,
        "parent_protocol_id": None if parent_model is None else parent_model.protocol_id,
        "parent_split": None if parent_model is None else parent_model.split,
        "seed": config.seed,
    }

    return GamModel(
        schema_version=GAM_SCHEMA_VERSION,
        protocol_id=norm_protocol,
        split=norm_split,
        feature_set=config.feature_set,
        intercept=intercept,
        features=tuple(fitted_features),
        training_metadata=training_metadata,
    )


def _select_hyperparams_cv(
    observations: Sequence[GamObservation],
    config: GamFitConfig,
    *,
    protocol_id: str,
    split: str,
    parent_model: GamModel | None,
) -> tuple[float, float | None]:
    shrink_candidates: tuple[float | None, ...] = (
        config.shrink_grid if parent_model is not None else (None,)
    )
    n_clusters = len({obs.cluster_id for obs in observations})
    if n_clusters < 2:
        default_ridge = (
            1e-1 if 1e-1 in config.ridge_grid else config.ridge_grid[len(config.ridge_grid) // 2]
        )
        default_shrink = shrink_candidates[len(shrink_candidates) // 2]
        return float(default_ridge), default_shrink

    inner_splits = group_kfold_indices([obs.cluster_id for obs in observations], config.inner_folds)
    y_all = np.array([float(obs.ddg_exp) for obs in observations], dtype=np.float64)

    best_rmse = math.inf
    best_pair: tuple[float, float | None] = (config.ridge_grid[0], shrink_candidates[0])

    for ridge_alpha, shrink_alpha in itertools.product(config.ridge_grid, shrink_candidates):
        inner_oof = np.empty((len(observations),), dtype=np.float64)
        for in_train_idx, in_val_idx in inner_splits:
            in_train = [observations[int(i)] for i in in_train_idx]
            in_val = [observations[int(i)] for i in in_val_idx]
            model = fit_gam(
                in_train,
                config,
                protocol_id=protocol_id,
                split=split,
                ridge_alpha=ridge_alpha,
                shrink_alpha=shrink_alpha,
                parent_model=parent_model,
            )
            inner_oof[in_val_idx] = model.predict_batch(in_val)

        rmse = float(np.sqrt(np.mean((inner_oof - y_all) ** 2)))
        if rmse < best_rmse - 1e-12:
            best_rmse = rmse
            best_pair = (float(ridge_alpha), shrink_alpha)

    return best_pair


def nested_cv_gam(
    observations: Sequence[GamObservation],
    config: GamFitConfig,
    *,
    protocol_id: str = "custom",
    split: str = "custom",
    parent_model: GamModel | None = None,
) -> NestedCvGamResult:
    """Run complex-clustered nested cross-validation and fit final full-data GAM."""
    if not isinstance(config, GamFitConfig):
        raise TypeError(f"config must be a GamFitConfig, got {type(config).__name__}.")
    norm_protocol = normalize_gam_protocol_id(protocol_id)
    norm_split = normalize_gam_split(split)

    if parent_model is not None:
        if not isinstance(parent_model, GamModel):
            raise TypeError(
                f"parent_model must be a GamModel or None, got {type(parent_model).__name__}."
            )
        if parent_model.feature_set != config.feature_set:
            raise ValidationError(
                f"parent_model.feature_set ({parent_model.feature_set!r}) does not match "
                f"config.feature_set ({config.feature_set!r}).",
                hint="Use matching feature_set values for parent and child GAM models.",
            )

    _validate_observations(observations, feature_set=config.feature_set)
    outer_splits = group_kfold_indices([obs.cluster_id for obs in observations], config.outer_folds)

    n_obs = len(observations)
    oof_predictions = np.empty((n_obs,), dtype=np.float64)
    outer_fold_ids = np.empty((n_obs,), dtype=np.int64)
    selected_ridge: list[float] = []
    selected_shrink: list[float | None] = []

    for fold_id, (train_idx, test_idx) in enumerate(outer_splits):
        train_obs = [observations[int(i)] for i in train_idx]
        test_obs = [observations[int(i)] for i in test_idx]
        outer_fold_ids[test_idx] = fold_id

        best_ridge, best_shrink = _select_hyperparams_cv(
            train_obs,
            config,
            protocol_id=norm_protocol,
            split=norm_split,
            parent_model=parent_model,
        )
        outer_model = fit_gam(
            train_obs,
            config,
            protocol_id=norm_protocol,
            split=norm_split,
            ridge_alpha=best_ridge,
            shrink_alpha=best_shrink,
            parent_model=parent_model,
        )
        oof_predictions[test_idx] = outer_model.predict_batch(test_obs)
        selected_ridge.append(best_ridge)
        selected_shrink.append(best_shrink)

    final_ridge, final_shrink = _select_hyperparams_cv(
        observations,
        config,
        protocol_id=norm_protocol,
        split=norm_split,
        parent_model=parent_model,
    )
    final_model_base = fit_gam(
        observations,
        config,
        protocol_id=norm_protocol,
        split=norm_split,
        ridge_alpha=final_ridge,
        shrink_alpha=final_shrink,
        parent_model=parent_model,
    )

    y_all = np.array([float(obs.ddg_exp) for obs in observations], dtype=np.float64)
    oof_rmse = float(np.sqrt(np.mean((oof_predictions - y_all) ** 2)))
    enriched_meta = dict(final_model_base.training_metadata)
    enriched_meta.update(
        {
            "outer_folds": len(outer_splits),
            "selected_ridge": [float(v) for v in selected_ridge],
            "selected_shrink": [None if v is None else float(v) for v in selected_shrink],
            "oof_rmse": oof_rmse,
        }
    )
    final_model = replace(final_model_base, training_metadata=enriched_meta)

    return NestedCvGamResult(
        oof_predictions=oof_predictions,
        outer_fold_ids=outer_fold_ids,
        selected_ridge=tuple(selected_ridge),
        selected_shrink=tuple(selected_shrink),
        final_model=final_model,
    )


def save_gam_artifact(model: GamModel, path: Path) -> Path:
    """Atomically write a GamModel to UTF-8 JSON with allow_nan=False."""
    if not isinstance(model, GamModel):
        raise TypeError(f"model must be a GamModel, got {type(model).__name__}.")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        serialized = json.dumps(
            model.to_dict(),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ValidationError(
            f"Cannot serialize GamModel to JSON: {exc}",
            hint="Ensure all spline parameters and training_metadata are finite JSON-serializable values.",
        ) from exc

    fd, tmp_name = tempfile.mkstemp(
        dir=target.parent,
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    finally:
        tmp_path.unlink(missing_ok=True)
    return target


def _parse_gam_json_text(raw_text: str, *, source_desc: str) -> GamModel:
    try:
        payload = json.loads(raw_text, parse_constant=_reject_json_constant)
    except json.JSONDecodeError as exc:
        raise ValidationError(
            f"Malformed JSON in GAM artifact {source_desc}: {exc}",
            hint="Verify the GAM JSON artifact is valid UTF-8 JSON.",
        ) from exc
    return GamModel.from_dict(payload)


def load_gam_from_path(path: Path) -> GamModel:
    """Load and validate a GamModel from an explicit JSON file path."""
    source = Path(path)
    if not source.is_file():
        raise ValidationError(
            f"GAM artifact file not found: '{source}'.",
            hint="Pass a valid path to a GAM JSON file or use '--gam auto'.",
        )
    try:
        raw_text = source.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ValidationError(
            f"Failed to read GAM artifact '{source}': {exc}",
            hint="Verify the file is readable UTF-8 text.",
        ) from exc
    return _parse_gam_json_text(raw_text, source_desc=f"'{source}'")


def load_gam_artifact(
    protocol_id: str,
    split: str = "ab_bind",
    *,
    gam_dir: Path | None = None,
) -> GamModel | None:
    """Load a calibrated GamModel from gam_dir or packaged boundry.data.gam, or None if absent."""
    norm_protocol = normalize_gam_protocol_id(protocol_id)
    norm_split = normalize_gam_split(split)

    if gam_dir is not None:
        candidate = Path(gam_dir) / norm_protocol / f"{norm_split}.json"
        if not candidate.is_file():
            return None
        return load_gam_from_path(candidate)

    try:
        root = files("boundry.data")
    except ModuleNotFoundError:
        return None
    resource = root.joinpath("gam", norm_protocol, f"{norm_split}.json")
    if not resource.is_file():
        return None
    try:
        raw_text = resource.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ValidationError(
            f"Failed to read packaged GAM artifact '{norm_protocol}/{norm_split}.json': {exc}",
            hint="Reinstall boundry or inspect the packaged GAM artifact.",
        ) from exc
    return _parse_gam_json_text(
        raw_text,
        source_desc=f"packaged '{norm_protocol}/{norm_split}.json'",
    )
