"""High-level public workflows for preflight validation, ensemble generation, and Phase-2 ddG scoring."""

from __future__ import annotations

import importlib.util
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from tmol.pose._pose_stack_builder import PoseStackBuilder

from boundry.core.cache import EnsembleCache
from boundry.core.errors import RuntimeEnvironmentError, ValidationError
from boundry.core.prep import (
    PreparedComplex,
    _heavy_atom_mask,
    _residue_spans,
    prepare_complex,
    validate_mutation_set,
    warn_transition_metal_contact_mutations,
)
from boundry.core.runtime import (
    RuntimeInfo,
    detect_runtime,
    recommend_max_poses_per_batch,
)
from boundry.core.types import (
    ComplexSpec,
    DdGResult,
    HetatmPolicy,
    MutationSet,
    PreflightReport,
    ResidueId,
    parse_mutation_set,
)
from boundry.ensembles._glycam import validate_openmm_nonpolymers
from boundry.ensembles.base import (
    VALID_RUNTIME_MODES,
    EnsembleResult,
    OpenMMMdConfig,
    OpenMMMdFastRelaxConfig,
    ProtocolConfig,
    RuntimeMode,
    SingleFrameConfig,
    TmolBackrubConfig,
    TmolFastRelaxConfig,
    canonical_protocol_id,
    normalize_active_region,
    parse_protocol_config,
    resolve_interface_active_region,
)
from boundry.ensembles.openmm_md import OpenMMMdFastRelaxGenerator, OpenMMMdGenerator
from boundry.ensembles.tmol_backrub import TmolBackrubGenerator
from boundry.ensembles.tmol_fastrelax import TmolFastRelaxGenerator
from boundry.scoring.phase2 import (
    Phase2Config,
    _build_block_type_metadata,
    _pose_ca_atom_indices,
    evaluate_pose_stack_energies,
    score_phase2_ensemble,
    settle_pose_stack,
    validate_phase2_mutation_targets,
)
from boundry.scoring.shell import group_mutations_by_shell

DEFAULT_FUNNEL_FRACTION: float = 0.25
DEFAULT_MIN_PROMOTED: int = 16
ACCURATE_GLYCAN_SHELL_FA_REP_RAMP: tuple[float, ...] = (0.25, 1.0)


@dataclass(frozen=True)
class ScoringPlan:
    """Resolved runtime mode or explicit single-protocol execution plan."""

    kind: Literal["single", "ensemble", "funnel"]
    mode: RuntimeMode | None
    protocol_id: str
    protocols: tuple[ProtocolConfig, ...]
    stage1_frames: int | None
    total_frames: int
    funnel_fraction: float
    requires_openmm: bool


def _validate_funnel_fraction(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
        raise ValidationError(
            f"funnel_fraction must be a finite float in (0.0, 1.0], got {value!r}.",
            hint="Specify funnel_fraction in (0.0, 1.0], e.g. 0.25, or 1.0 to disable funneling.",
        )
    fval = float(value)
    if not (0.0 < fval <= 1.0):
        raise ValidationError(
            f"funnel_fraction must lie in (0.0, 1.0], got {fval!r}.",
            hint="Specify funnel_fraction in (0.0, 1.0], e.g. 0.25, or 1.0 to disable funneling.",
        )
    return fval


def _validate_optional_seed(seed: int | None) -> int | None:
    if seed is None:
        return None
    if isinstance(seed, bool) or not isinstance(seed, Integral):
        raise ValidationError(
            f"seed must be an integer, got {type(seed).__name__}.",
            hint="Specify an integer RNG seed.",
        )
    return int(seed)


def resolve_scoring_mode(
    *,
    mode: RuntimeMode | str | None = None,
    protocol: ProtocolConfig | str | None = None,
    num_frames: int | None = None,
    funnel_fraction: float = DEFAULT_FUNNEL_FRACTION,
    seed: int | None = None,
) -> ScoringPlan:
    """Resolve user-facing runtime mode or explicit single-protocol override into a ScoringPlan."""
    if mode is not None and protocol is not None:
        raise ValidationError(
            "Cannot specify both 'mode' and 'protocol'.",
            hint=(
                "Use mode='fast'|'default'|'accurate' for empirically calibrated presets, "
                "or pass protocol='<preset>' alone for a single Phase-1 protocol."
            ),
        )

    fval = _validate_funnel_fraction(funnel_fraction)
    eff_seed_opt = _validate_optional_seed(seed)

    if protocol is not None:
        if abs(fval - DEFAULT_FUNNEL_FRACTION) > 1e-12:
            raise ValidationError(
                "funnel_fraction only applies to mode='accurate'.",
                hint="Use mode='accurate' (without --protocol) to configure two-stage funneling.",
            )
        proto_cfg = parse_protocol_config(protocol, num_frames=num_frames, seed=eff_seed_opt)
        requires_openmm = isinstance(proto_cfg, (OpenMMMdConfig, OpenMMMdFastRelaxConfig))
        return ScoringPlan(
            kind="single",
            mode=None,
            protocol_id=canonical_protocol_id(proto_cfg),
            protocols=(proto_cfg,),
            stage1_frames=None,
            total_frames=int(proto_cfg.num_frames),
            funnel_fraction=1.0,
            requires_openmm=requires_openmm,
        )

    if num_frames is not None:
        raise ValidationError(
            "num_frames override requires an explicit --protocol.",
            hint=(
                "Runtime modes ('fast', 'default', 'accurate') use empirically calibrated ensemble "
                "sizes; pass --protocol <name> --num-frames <N> for custom frame counts."
            ),
        )

    if mode is None:
        eff_mode: RuntimeMode = "default"
    else:
        if not isinstance(mode, str):
            raise ValidationError(
                f"mode must be a string ('fast', 'default', or 'accurate'), got {type(mode).__name__}.",
                hint="Choose mode from: fast, default, accurate.",
            )
        lowered = mode.strip().lower()
        if lowered not in VALID_RUNTIME_MODES:
            raise ValidationError(
                f"Unknown runtime mode '{mode}'.",
                hint=f"Choose mode from: {', '.join(VALID_RUNTIME_MODES)}.",
            )
        eff_mode = lowered  # type: ignore[assignment]

    if eff_mode != "accurate" and abs(fval - DEFAULT_FUNNEL_FRACTION) > 1e-12:
        raise ValidationError(
            "funnel_fraction only applies to mode='accurate'.",
            hint="Pass mode='accurate' to configure two-stage funneling.",
        )

    eff_seed = 0 if eff_seed_opt is None else eff_seed_opt

    if eff_mode == "fast":
        b5 = TmolBackrubConfig(sampler="mc", num_steps=10_000, num_frames=5, seed=eff_seed)
        c5 = TmolFastRelaxConfig(mode="pre", num_frames=5, seed=eff_seed)
        return ScoringPlan(
            kind="ensemble",
            mode="fast",
            protocol_id="fast",
            protocols=(b5, c5),
            stage1_frames=None,
            total_frames=10,
            funnel_fraction=1.0,
            requires_openmm=False,
        )

    if eff_mode == "default":
        b15 = TmolBackrubConfig(sampler="mc", num_steps=10_000, num_frames=15, seed=eff_seed)
        c15 = TmolFastRelaxConfig(mode="pre", num_frames=15, seed=eff_seed)
        return ScoringPlan(
            kind="ensemble",
            mode="default",
            protocol_id="default",
            protocols=(b15, c15),
            stage1_frames=None,
            total_frames=30,
            funnel_fraction=1.0,
            requires_openmm=False,
        )

    b15 = TmolBackrubConfig(sampler="mc", num_steps=10_000, num_frames=15, seed=eff_seed)
    c15 = TmolFastRelaxConfig(mode="pre", num_frames=15, seed=eff_seed)
    d15 = OpenMMMdFastRelaxConfig(
        md_config=OpenMMMdConfig(
            solvent="gbn2",
            num_frames=15,
            equilibration_steps=200_000,
            production_steps=1_000_000,
            seed=eff_seed,
        )
    )
    is_no_funnel = abs(fval - 1.0) < 1e-9
    if abs(fval - DEFAULT_FUNNEL_FRACTION) < 1e-9:
        pid = "accurate"
    elif is_no_funnel:
        pid = "accurate_no_funnel"
    else:
        pid = f"accurate_f{fval:.4g}".replace(".", "p")
    return ScoringPlan(
        kind="funnel",
        mode="accurate",
        protocol_id=pid,
        protocols=(b15, c15, d15),
        stage1_frames=(None if is_no_funnel else 5),
        total_frames=45,
        funnel_fraction=(1.0 if is_no_funnel else fval),
        requires_openmm=True,
    )


def _detect_runtime_or_raise(device: str | torch.device | None) -> RuntimeInfo:
    try:
        return detect_runtime(device)
    except RuntimeError as exc:
        raise RuntimeEnvironmentError(
            str(exc),
            hint="Use device='cpu' or verify CUDA availability and device index.",
        ) from exc
    except ValueError as exc:
        raise ValidationError(
            str(exc),
            hint="Specify device as 'cpu', 'cuda', 'cuda:<index>', or None.",
        ) from exc


def _require_tmol_runtime(runtime: RuntimeInfo, *, caller: str) -> None:
    if not runtime.has_tmol:
        raise RuntimeEnvironmentError(
            f"tmol is required for {caller}, but it is not installed.",
            hint="Install tmol in the active Python environment.",
        )
    if runtime.device.type == "cuda" and not runtime.has_tmol_cuda:
        raise RuntimeEnvironmentError(
            f"CUDA device '{runtime.device}' requested, but the installed tmol build lacks CUDA support.",
            hint="Reinstall tmol with CUDA support (e.g., pip install 'tmol[cu12]' or 'tmol[cu13]') or use device='cpu'.",
        )


def _require_openmm_runtime(runtime: RuntimeInfo, *, caller: str) -> None:
    has_pdbfixer = importlib.util.find_spec("pdbfixer") is not None
    if not runtime.has_openmm or not has_pdbfixer:
        raise RuntimeEnvironmentError(
            f"OpenMM and PDBFixer ('boundry[md]') are required for {caller}, but are not installed.",
            hint="Install OpenMM extras via: pip install 'boundry[md]' (or run with '--mode default').",
        )


def _normalize_mutation_sets(mutations: Sequence[MutationSet | str]) -> list[MutationSet]:
    if isinstance(mutations, (str, bytes)):
        raise ValidationError(
            "mutations must be a sequence of mutation strings or MutationSet objects, not a bare string.",
            hint="Pass a sequence such as ['H:A3W'] instead of 'H:A3W'.",
        )
    normalized: list[MutationSet] = []
    for item in mutations:
        if isinstance(item, MutationSet):
            normalized.append(item)
        elif isinstance(item, str):
            normalized.append(parse_mutation_set(item))
        else:
            raise TypeError(
                f"mutations entries must be MutationSet or str, got {type(item).__name__}."
            )
    return normalized


def _extract_heavy_coords_and_blocks(
    prepared: PreparedComplex,
) -> tuple[torch.Tensor, torch.Tensor]:
    atom_array = prepared.atom_array
    starts = _residue_spans(atom_array)
    atom_block_idx = np.empty(atom_array.array_length(), dtype=np.int64)
    for b_idx in range(len(starts) - 1):
        atom_block_idx[int(starts[b_idx]) : int(starts[b_idx + 1])] = b_idx

    heavy_mask = _heavy_atom_mask(atom_array)
    if not np.any(heavy_mask):
        heavy_mask = np.ones(atom_array.array_length(), dtype=bool)
    heavy_coords = torch.as_tensor(atom_array.coord[heavy_mask], dtype=torch.float32)
    heavy_block_idx = torch.as_tensor(atom_block_idx[heavy_mask], dtype=torch.long)
    return heavy_coords, heavy_block_idx


def _settle_initial_pose_stack(
    prepared: PreparedComplex,
    config: Phase2Config,
    device: torch.device,
) -> Any:
    """Build an N=1 PoseStack from prepared coords and run Ca-Ca-restrained minimization."""
    coords = torch.as_tensor(prepared.atom_array.coord, dtype=torch.float32)
    return settle_pose_stack(prepared, coords, config, device)


def _generate_single_frame_ensemble(
    prepared: PreparedComplex,
    proto_cfg: SingleFrameConfig,
    device: torch.device,
    *,
    active_region: frozenset[int] | None = None,
    cache: EnsembleCache | None = None,
) -> EnsembleResult:
    resolved_active = normalize_active_region(
        prepared,
        active_region,
        default_radius_angstrom=12.0,
    )
    cache_key: str | None = None
    if cache is not None:
        cache_key = cache.compute_key(
            prepared, proto_cfg.cache_config_dict(), resolved_active
        )
        cached = cache.get(cache_key, prepared, device)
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

    settled_1 = _settle_initial_pose_stack(
        prepared,
        Phase2Config(max_min_iter=proto_cfg.settle_max_iter, seed=proto_cfg.seed),
        device,
    )
    pose_stack = (
        settled_1
        if proto_cfg.num_frames == 1
        else PoseStackBuilder.from_poses([settled_1] * proto_cfg.num_frames, device=device)
    )

    frame_energies = evaluate_pose_stack_energies(pose_stack, device)

    if cache is not None:
        assert cache_key is not None
        cache.put(
            cache_key,
            prepared,
            pose_stack,
            frame_energies,
            metadata={"protocol": proto_cfg.protocol.value},
        )

    return EnsembleResult(
        pose_stack=pose_stack,
        frame_energies=frame_energies,
        active_region_indices=resolved_active,
        cache_key=cache_key,
        cache_hit=False,
        phase2_override={},
    )


def _generate_from_prepared(
    prepared: PreparedComplex,
    proto_cfg: ProtocolConfig,
    device: torch.device,
    *,
    active_region: frozenset[int] | None = None,
    cache: EnsembleCache | None = None,
) -> EnsembleResult:
    if isinstance(proto_cfg, SingleFrameConfig):
        return _generate_single_frame_ensemble(
            prepared,
            proto_cfg,
            device,
            active_region=active_region,
            cache=cache,
        )
    if isinstance(proto_cfg, OpenMMMdConfig):
        return OpenMMMdGenerator(proto_cfg).generate(
            prepared, device, active_region=active_region, cache=cache
        )
    if isinstance(proto_cfg, TmolBackrubConfig):
        return TmolBackrubGenerator(proto_cfg).generate(
            prepared, device, active_region=active_region, cache=cache
        )
    if isinstance(proto_cfg, TmolFastRelaxConfig):
        return TmolFastRelaxGenerator(proto_cfg).generate(
            prepared, device, active_region=active_region, cache=cache
        )
    if isinstance(proto_cfg, OpenMMMdFastRelaxConfig):
        return OpenMMMdFastRelaxGenerator(proto_cfg).generate(
            prepared, device, active_region=active_region, cache=cache
        )
    raise TypeError(f"Unsupported protocol config type: {type(proto_cfg).__name__}.")


def _merge_phase2_config(
    base_config: Phase2Config,
    phase2_override: Mapping[str, Any],
    protocol_config: ProtocolConfig,
) -> Phase2Config:
    """Merge generator phase2_override onto base_config while preserving caller overrides."""
    default_cfg = Phase2Config()
    valid_fields = {f.name for f in fields(Phase2Config)}
    updates: dict[str, Any] = {}
    for key, val in phase2_override.items():
        if key in valid_fields and getattr(base_config, key) == getattr(default_cfg, key):
            updates[key] = val

    if (
        isinstance(protocol_config, OpenMMMdFastRelaxConfig)
        and "max_min_iter" not in updates
        and protocol_config.max_min_iter != OpenMMMdFastRelaxConfig().max_min_iter
        and base_config.max_min_iter == default_cfg.max_min_iter
    ):
        updates["max_min_iter"] = protocol_config.max_min_iter

    if (
        "seed" not in updates
        and base_config.seed == default_cfg.seed
        and protocol_config.seed != 0
    ):
        updates["seed"] = protocol_config.seed

    return replace(base_config, **updates) if updates else base_config


def subsample_pose_stack(
    pose_stack: Any,
    target_n: int,
    device: torch.device,
) -> Any:
    """Deterministically slice ``target_n`` equispaced frames from a PoseStack."""
    n_avail = int(pose_stack.n_poses)
    if target_n < 1 or target_n > n_avail:
        raise ValueError(f"target_n ({target_n}) must lie in [1, {n_avail}].")
    if target_n == n_avail:
        return pose_stack
    if target_n == 1:
        return pose_stack.split(0)
    indices = [int(x) for x in np.linspace(0, n_avail - 1, target_n, dtype=int)]
    return PoseStackBuilder.from_poses(
        [pose_stack.split(idx) for idx in indices],
        device=device,
    )


def combine_protocol_ddg_results(
    member_results: Sequence[Sequence[DdGResult]],
) -> list[DdGResult]:
    """Combine per-protocol DdGResult lists using unweighted REU averaging."""
    if not member_results:
        raise ValueError("member_results must be non-empty.")
    if len(member_results) == 1:
        return list(member_results[0])

    n_muts = len(member_results[0])
    for proto_idx, res_list in enumerate(member_results[1:], start=1):
        if len(res_list) != n_muts:
            raise ValueError(
                f"Protocol result length mismatch: member[0] has {n_muts}, "
                f"member[{proto_idx}] has {len(res_list)}."
            )

    k_members = float(len(member_results))
    combined: list[DdGResult] = []
    for m_idx in range(n_muts):
        members = [res_list[m_idx] for res_list in member_results]
        mut_set = members[0].mutation_set
        per_frame = [float(val) for res in members for val in res.per_frame_ddg]
        n_total = len(per_frame)

        if n_total > 0:
            weights = [len(res.per_frame_ddg) / float(n_total) for res in members]
            ddg_raw = float(np.mean(per_frame))
        else:
            weights = [1.0 / k_members for _ in members]
            ddg_raw = float(sum(res.ddg_raw for res in members) / k_members)

        ddg_stability_raw = float(
            sum(w * res.ddg_stability_raw for w, res in zip(weights, members, strict=True))
        )
        ddg_median = float(np.median(per_frame)) if n_total > 0 else ddg_raw
        if n_total > 1:
            ddg_std = float(np.std(per_frame, ddof=1))
            ddg_sem = float(ddg_std / math.sqrt(n_total))
        else:
            ddg_std = 0.0
            ddg_sem = 0.0

        iface_keys = list(
            dict.fromkeys(term for res in members for term in res.per_term_interface_deltas)
        )
        stab_keys = list(
            dict.fromkeys(term for res in members for term in res.per_term_stability_deltas)
        )
        per_term_iface = {
            term: float(
                sum(
                    w * res.per_term_interface_deltas.get(term, 0.0)
                    for w, res in zip(weights, members, strict=True)
                )
            )
            for term in iface_keys
        }
        per_term_stab = {
            term: float(
                sum(
                    w * res.per_term_stability_deltas.get(term, 0.0)
                    for w, res in zip(weights, members, strict=True)
                )
            )
            for term in stab_keys
        }
        combined.append(
            DdGResult(
                mutation_set=mut_set,
                ddg_raw=ddg_raw,
                ddg_stability_raw=ddg_stability_raw,
                ddg_std=ddg_std,
                ddg_sem=ddg_sem,
                ddg_median=ddg_median,
                per_frame_ddg=per_frame,
                per_term_interface_deltas=per_term_iface,
                per_term_stability_deltas=per_term_stab,
            )
        )
    return combined


class PreparedScoringPlan:
    """Per-complex lazy Phase-1 ensemble cache and batched single/ensemble/funnel Phase-2 runner."""

    def __init__(
        self,
        *,
        prepared: PreparedComplex,
        plan: ScoringPlan,
        base_phase2: Phase2Config,
        device: torch.device,
        cache: EnsembleCache | None = None,
        allow_interface_breaks: bool = False,
        use_single_frame_settle_fastpath: bool = False,
        generate_fn: Callable[..., EnsembleResult] | None = None,
        score_fn: Callable[..., tuple[list[DdGResult], Any]] | None = None,
    ) -> None:
        if plan.requires_openmm and isinstance(prepared, PreparedComplex):
            validate_openmm_nonpolymers(prepared)
        if (
            plan.mode == "accurate"
            and base_phase2.glycan_shell_fa_rep_ramp is None
            and base_phase2.fa_rep_ramp == Phase2Config().fa_rep_ramp
        ):
            base_phase2 = replace(
                base_phase2,
                glycan_shell_fa_rep_ramp=ACCURATE_GLYCAN_SHELL_FA_REP_RAMP,
            )
        self.prepared = prepared
        self.plan = plan
        self.base_phase2 = base_phase2
        self.device = device
        self.cache = cache
        self.allow_interface_breaks = allow_interface_breaks
        self.use_single_frame_settle_fastpath = use_single_frame_settle_fastpath
        self._generate_fn = generate_fn
        self._score_fn = score_fn
        self._ensembles: dict[int, EnsembleResult] = {}
        self._phase2_configs: dict[int, Phase2Config] = {}
        self._stage1_pose_stacks: dict[int, Any] = {}

    def _call_generate(self, proto_cfg: ProtocolConfig) -> EnsembleResult:
        gen_fn = _generate_from_prepared if self._generate_fn is None else self._generate_fn
        return gen_fn(
            self.prepared,
            proto_cfg,
            self.device,
            active_region=None,
            cache=self.cache,
        )

    def _call_score_phase2(
        self,
        pose_stack: Any,
        mutation_sets: Sequence[MutationSet],
        phase2_config: Phase2Config,
    ) -> list[DdGResult]:
        sc_fn = score_phase2_ensemble if self._score_fn is None else self._score_fn
        results, _stats = sc_fn(
            prepared=self.prepared,
            ensemble_pose_stack=pose_stack,
            mutation_sets=mutation_sets,
            config=phase2_config,
            device=self.device,
            allow_interface_breaks=self.allow_interface_breaks,
        )
        if len(results) != len(mutation_sets):
            raise RuntimeError(
                f"score_phase2_ensemble returned {len(results)} results for "
                f"{len(mutation_sets)} mutations."
            )
        return results

    def _ensure_member(self, member_idx: int) -> tuple[EnsembleResult, Phase2Config]:
        if member_idx in self._ensembles:
            return self._ensembles[member_idx], self._phase2_configs[member_idx]

        proto_cfg = self.plan.protocols[member_idx]
        if (
            self.use_single_frame_settle_fastpath
            and self.plan.kind == "single"
            and isinstance(proto_cfg, SingleFrameConfig)
            and self.cache is None
            and proto_cfg.num_frames == 1
        ):
            settle_cfg = (
                replace(self.base_phase2, max_min_iter=proto_cfg.settle_max_iter)
                if (
                    self.base_phase2.max_min_iter == Phase2Config().max_min_iter
                    and proto_cfg.settle_max_iter != SingleFrameConfig().settle_max_iter
                )
                else self.base_phase2
            )
            pose_stack = _settle_initial_pose_stack(self.prepared, settle_cfg, self.device)
            ens = EnsembleResult(
                pose_stack=pose_stack,
                frame_energies=(),
                active_region_indices=frozenset(),
                cache_key=None,
                cache_hit=False,
                phase2_override={},
            )
            eff_p2 = _merge_phase2_config(self.base_phase2, {}, proto_cfg)
        else:
            ens = self._call_generate(proto_cfg)
            eff_p2 = _merge_phase2_config(self.base_phase2, ens.phase2_override, proto_cfg)

        self._ensembles[member_idx] = ens
        self._phase2_configs[member_idx] = eff_p2
        return ens, eff_p2

    def _stage1_pose_stack(self, member_idx: int, target_n: int) -> tuple[Any, Phase2Config]:
        ens, eff_p2 = self._ensure_member(member_idx)
        if member_idx not in self._stage1_pose_stacks:
            n_avail = int(ens.pose_stack.n_poses)
            effective_n = min(target_n, n_avail)
            self._stage1_pose_stacks[member_idx] = subsample_pose_stack(
                ens.pose_stack, effective_n, self.device
            )
        return self._stage1_pose_stacks[member_idx], eff_p2

    @property
    def effective_base_phase2(self) -> Phase2Config:
        """Return Phase2Config suitable for lead materialization."""
        if self.plan.kind == "single" and 0 in self._phase2_configs:
            return self._phase2_configs[0]
        return self.base_phase2

    def _select_medoid_across_members(
        self,
        ordered: Sequence[EnsembleResult],
        union_active: frozenset[int],
    ) -> EnsembleResult:
        """Select global SE(3)-invariant C-alpha medoid without stacking incompatible chem_dbs."""
        per_member_ca_sets: list[set[int]] = []
        per_member_meta: list[Any] = []
        for ens in ordered:
            ps = ens.pose_stack
            pbt = ps.packed_block_types
            bt_meta = _build_block_type_metadata(pbt, ps.device)
            per_member_meta.append(bt_meta)
            bt_all = ps.block_type_ind64
            is_poly_bt = torch.tensor(
                [bool(bt.properties.polymer.is_polymer) for bt in pbt.active_block_types],
                dtype=torch.bool,
                device=ps.device,
            )
            max_b = int(ps.max_n_blocks)
            cand_t = torch.arange(max_b, dtype=torch.long, device=ps.device)
            bt_cand = bt_all[:, cand_t]
            valid_bt = (bt_cand >= 0).all(dim=0)
            safe_bt = bt_cand.clamp_min(0)
            is_poly = is_poly_bt[safe_bt].all(dim=0)
            has_ca = (bt_meta.ca_local_atom[safe_bt] >= 0).all(dim=0)
            valid_blocks = set(cand_t[valid_bt & is_poly & has_ca].detach().cpu().tolist())
            per_member_ca_sets.append(valid_blocks)

        common_all_ca = set.intersection(*per_member_ca_sets) if per_member_ca_sets else set()
        active_ca = sorted(common_all_ca & union_active)
        selected_ca = active_ca if len(active_ca) >= 2 else sorted(common_all_ca)

        frame_refs: list[tuple[int, int]] = [
            (m_idx, f_idx)
            for m_idx, ens in enumerate(ordered)
            for f_idx in range(int(ens.pose_stack.n_poses))
        ]
        if len(selected_ca) < 2 or len(frame_refs) <= 1:
            best_m, best_f = frame_refs[0]
        else:
            ca_chunks: list[torch.Tensor] = []
            for ens, bt_meta in zip(ordered, per_member_meta, strict=True):
                ps = ens.pose_stack
                ca_blocks_t = torch.tensor(selected_ca, dtype=torch.long, device=ps.device)
                ca_idx_2d = _pose_ca_atom_indices(ps, ca_blocks_t, bt_meta)
                rows = torch.arange(int(ps.n_poses), dtype=torch.long, device=ps.device).unsqueeze(1)
                ca_coords = ps.coords[rows, ca_idx_2d].detach().to(device="cpu", dtype=torch.float64)
                ca_chunks.append(ca_coords)
            all_ca = torch.cat(ca_chunks, dim=0)
            dist_mats = torch.cdist(
                all_ca,
                all_ca,
                compute_mode="donot_use_mm_for_euclid_dist",
            )
            flat_mats = dist_mats.reshape(all_ca.shape[0], -1)
            frob_dists = torch.cdist(
                flat_mats,
                flat_mats,
                compute_mode="donot_use_mm_for_euclid_dist",
            )
            mean_dists = frob_dists.mean(dim=1).tolist()
            best_global = int(min(range(len(frame_refs)), key=lambda idx: mean_dists[idx]))
            best_m, best_f = frame_refs[best_global]

        best_ens = ordered[best_m]
        best_energy = (
            (best_ens.frame_energies[best_f],)
            if best_f < len(best_ens.frame_energies)
            else ()
        )
        return EnsembleResult(
            pose_stack=best_ens.pose_stack.split(best_f),
            frame_energies=best_energy,
            active_region_indices=union_active,
            cache_key=None,
            cache_hit=all(ens.cache_hit for ens in ordered),
            phase2_override={},
        )

    def combined_ensemble_for_medoid(self) -> EnsembleResult | None:
        """Return a combined EnsembleResult across generated members for medoid_frame export."""
        if not self._ensembles:
            return None
        ordered = [self._ensembles[idx] for idx in sorted(self._ensembles)]
        if len(ordered) == 1:
            return ordered[0]
        union_active = frozenset().union(*(ens.active_region_indices for ens in ordered))
        try:
            combined_ps = PoseStackBuilder.from_poses(
                [ens.pose_stack for ens in ordered],
                device=self.device,
            )
        except ValueError:
            return self._select_medoid_across_members(ordered, union_active)
        combined_energies = tuple(e for ens in ordered for e in ens.frame_energies)
        return EnsembleResult(
            pose_stack=combined_ps,
            frame_energies=combined_energies,
            active_region_indices=union_active,
            cache_key=None,
            cache_hit=all(ens.cache_hit for ens in ordered),
            phase2_override={},
        )

    def score_batch(
        self,
        mutation_sets: Sequence[MutationSet],
        *,
        min_promoted: int = DEFAULT_MIN_PROMOTED,
        stability_ceiling: float | None = None,
        ucb_lambda: float = 0.0,
    ) -> tuple[list[DdGResult], frozenset[int]]:
        """Score mutation_sets and return (results_in_input_order, promoted_indices)."""
        m_count = len(mutation_sets)
        if m_count == 0:
            return [], frozenset()

        use_funnel = (
            self.plan.kind == "funnel"
            and self.plan.stage1_frames is not None
            and self.plan.funnel_fraction < 1.0
            and m_count > min_promoted
        )
        if use_funnel:
            k_prom = min(
                m_count,
                max(min_promoted, math.ceil(self.plan.funnel_fraction * m_count)),
            )
            if k_prom >= m_count:
                use_funnel = False

        if not use_funnel:
            member_results: list[list[DdGResult]] = []
            for idx in range(len(self.plan.protocols)):
                ens, eff_p2 = self._ensure_member(idx)
                member_results.append(
                    self._call_score_phase2(ens.pose_stack, mutation_sets, eff_p2)
                )
            return combine_protocol_ddg_results(member_results), frozenset(range(m_count))

        assert self.plan.stage1_frames is not None
        s1_member_results: list[list[DdGResult]] = []
        for idx in (0, 1):
            s1_ps, eff_p2 = self._stage1_pose_stack(idx, self.plan.stage1_frames)
            s1_member_results.append(self._call_score_phase2(s1_ps, mutation_sets, eff_p2))
        stage1_results = combine_protocol_ddg_results(s1_member_results)

        if stability_ceiling is None:
            ranked_indices = sorted(
                range(m_count),
                key=lambda i: (stage1_results[i].ddg_raw, i),
            )
        else:
            ranked_indices = sorted(
                range(m_count),
                key=lambda i: (
                    0 if stage1_results[i].ddg_stability_raw <= stability_ceiling else 1,
                    stage1_results[i].ddg_raw + ucb_lambda * stage1_results[i].ddg_sem,
                    stage1_results[i].ddg_raw,
                    i,
                ),
            )

        promoted_sorted = sorted(ranked_indices[:k_prom])
        promoted_mut_sets = [mutation_sets[i] for i in promoted_sorted]

        s2_member_results: list[list[DdGResult]] = []
        for idx in range(len(self.plan.protocols)):
            ens, eff_p2 = self._ensure_member(idx)
            s2_member_results.append(
                self._call_score_phase2(ens.pose_stack, promoted_mut_sets, eff_p2)
            )
        stage2_results = combine_protocol_ddg_results(s2_member_results)

        final_results = list(stage1_results)
        for pos, orig_idx in enumerate(promoted_sorted):
            final_results[orig_idx] = stage2_results[pos]
        return final_results, frozenset(promoted_sorted)


def generate_ensemble(
    complex_spec: ComplexSpec,
    protocol: ProtocolConfig | str = "single_frame",
    *,
    cache_dir: Path | str | None = None,
    hetatm_policy: HetatmPolicy = HetatmPolicy.STRICT,
    device: str | torch.device | None = None,
    active_residues: Sequence[ResidueId] | None = None,
) -> EnsembleResult:
    """Prepare a complex and generate or load a Phase-1 WT PoseStack ensemble."""
    proto_cfg = parse_protocol_config(protocol)
    runtime = _detect_runtime_or_raise(device)
    _require_tmol_runtime(runtime, caller="generate_ensemble")
    if isinstance(proto_cfg, (OpenMMMdConfig, OpenMMMdFastRelaxConfig)):
        _require_openmm_runtime(runtime, caller="generate_ensemble")

    prepared = prepare_complex(complex_spec, hetatm_policy=hetatm_policy)
    if isinstance(proto_cfg, (OpenMMMdConfig, OpenMMMdFastRelaxConfig)):
        validate_openmm_nonpolymers(prepared)
    active_region = (
        resolve_interface_active_region(prepared, explicit_residues=active_residues)
        if active_residues is not None
        else None
    )
    cache = EnsembleCache(Path(cache_dir)) if cache_dir is not None else None
    return _generate_from_prepared(
        prepared,
        proto_cfg,
        runtime.device,
        active_region=active_region,
        cache=cache,
    )


def check_mutations(
    complex_spec: ComplexSpec,
    mutations: Sequence[MutationSet | str],
    *,
    mode: RuntimeMode | str | None = None,
    protocol: ProtocolConfig | str | None = None,
    funnel_fraction: float = DEFAULT_FUNNEL_FRACTION,
    hetatm_policy: HetatmPolicy = HetatmPolicy.STRICT,
    allow_interface_breaks: bool = False,
    shell_radius: float = 8.0,
    device: str | torch.device | None = None,
    _prepared: PreparedComplex | None = None,
) -> PreflightReport:
    """Validate structure, mode/protocol, mutations, unique neighborhood shells, and batch sizing on CPU."""
    plan = resolve_scoring_mode(
        mode=mode,
        protocol=protocol,
        funnel_fraction=funnel_fraction,
    )
    if (
        isinstance(shell_radius, bool)
        or not isinstance(shell_radius, (int, float))
        or not math.isfinite(shell_radius)
        or shell_radius <= 0.0
    ):
        raise ValueError(
            f"shell_radius must be a finite positive number, got {shell_radius!r}."
        )

    runtime = _detect_runtime_or_raise(device)
    if plan.requires_openmm:
        _require_openmm_runtime(runtime, caller=f"mode='{plan.mode}'" if plan.mode else plan.protocol_id)

    mutation_sets = _normalize_mutation_sets(mutations)

    prepared = (
        prepare_complex(complex_spec, hetatm_policy=hetatm_policy)
        if _prepared is None
        else _prepared
    )
    if plan.requires_openmm:
        validate_openmm_nonpolymers(prepared)
    for mut_set in mutation_sets:
        validate_mutation_set(
            prepared,
            mut_set,
            allow_interface_breaks=allow_interface_breaks,
            break_radius_angstrom=float(shell_radius),
        )
    validate_phase2_mutation_targets(prepared, mutation_sets)
    metal_warnings = warn_transition_metal_contact_mutations(prepared, mutation_sets)

    heavy_coords, heavy_block_idx = _extract_heavy_coords_and_blocks(prepared)
    shell_groups = group_mutations_by_shell(
        mutation_sets=mutation_sets,
        numbering_map=prepared.numbering_map,
        heavy_coords=heavy_coords,
        heavy_block_idx=heavy_block_idx,
        radius_angstrom=float(shell_radius),
        covalent_links=prepared.covalent_links,
    )

    num_atoms = prepared.atom_array.array_length()
    recommended_batch = recommend_max_poses_per_batch(
        n_atoms=num_atoms,
        vram_bytes=runtime.vram_bytes,
    )
    return PreflightReport(
        structure_path=str(complex_spec.structure_path),
        num_blocks=len(prepared.numbering_map),
        num_atoms=num_atoms,
        num_mutations=len(mutation_sets),
        num_unique_shells=len(shell_groups),
        recommended_max_poses_per_batch=recommended_batch,
        warnings=prepared.warnings + metal_warnings,
    )


def score_mutations(
    complex_spec: ComplexSpec,
    mutations: Sequence[MutationSet | str],
    *,
    mode: RuntimeMode | str | None = None,
    protocol: ProtocolConfig | str | None = None,
    funnel_fraction: float = DEFAULT_FUNNEL_FRACTION,
    cache_dir: Path | str | None = None,
    ensemble_pose_stack: Any = None,
    phase2_config: Phase2Config | None = None,
    hetatm_policy: HetatmPolicy = HetatmPolicy.STRICT,
    allow_interface_breaks: bool = False,
    device: str | torch.device | None = None,
    seed: int | None = None,
    _prepared: PreparedComplex | None = None,
) -> list[DdGResult]:
    """Prepare complex, generate or settle Phase-1 ensemble(s), and score via Phase 2 in REU."""
    config = Phase2Config() if phase2_config is None else phase2_config
    if not isinstance(config, Phase2Config):
        raise TypeError(
            f"phase2_config must be a Phase2Config, got {type(config).__name__}."
        )
    eff_seed = (
        seed
        if seed is not None
        else (config.seed if protocol is None and config.seed != 0 else None)
    )
    if seed is not None and config.seed == Phase2Config().seed:
        config = replace(config, seed=_validate_optional_seed(seed) or 0)
    plan: ScoringPlan | None = None
    if ensemble_pose_stack is None or mode is not None or protocol is not None:
        plan = resolve_scoring_mode(
            mode=mode,
            protocol=protocol,
            funnel_fraction=funnel_fraction,
            seed=eff_seed,
        )

    effective_device = (
        device
        if device is not None or ensemble_pose_stack is None
        else getattr(ensemble_pose_stack, "device", None)
    )
    runtime = _detect_runtime_or_raise(effective_device)
    _require_tmol_runtime(runtime, caller="score_mutations")
    if ensemble_pose_stack is None and plan is not None and plan.requires_openmm:
        _require_openmm_runtime(
            runtime,
            caller=f"mode='{plan.mode}'" if plan.mode else plan.protocol_id,
        )

    mutation_sets = _normalize_mutation_sets(mutations)

    prepared = (
        prepare_complex(complex_spec, hetatm_policy=hetatm_policy)
        if _prepared is None
        else _prepared
    )
    if ensemble_pose_stack is None and plan is not None and plan.requires_openmm:
        validate_openmm_nonpolymers(prepared)
    for mut_set in mutation_sets:
        validate_mutation_set(
            prepared,
            mut_set,
            allow_interface_breaks=allow_interface_breaks,
            break_radius_angstrom=config.shell_radius,
        )
    validate_phase2_mutation_targets(prepared, mutation_sets)
    warn_transition_metal_contact_mutations(prepared, mutation_sets)

    if not mutation_sets:
        if ensemble_pose_stack is not None:
            results, _ = score_phase2_ensemble(
                prepared=prepared,
                ensemble_pose_stack=ensemble_pose_stack,
                mutation_sets=mutation_sets,
                config=config,
                device=runtime.device,
                allow_interface_breaks=allow_interface_breaks,
            )
            return results
        return []

    if ensemble_pose_stack is not None:
        results, _ = score_phase2_ensemble(
            prepared=prepared,
            ensemble_pose_stack=ensemble_pose_stack,
            mutation_sets=mutation_sets,
            config=config,
            device=runtime.device,
            allow_interface_breaks=allow_interface_breaks,
        )
        return results

    assert plan is not None
    cache = EnsembleCache(Path(cache_dir)) if cache_dir is not None else None
    runner = PreparedScoringPlan(
        prepared=prepared,
        plan=plan,
        base_phase2=config,
        device=runtime.device,
        cache=cache,
        allow_interface_breaks=allow_interface_breaks,
        use_single_frame_settle_fastpath=True,
    )
    results, _promoted = runner.score_batch(
        mutation_sets,
        min_promoted=DEFAULT_MIN_PROMOTED,
    )
    return results
