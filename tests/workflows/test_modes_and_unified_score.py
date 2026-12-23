from __future__ import annotations

import csv
import importlib.util
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import biotite.structure as struc
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import tmol
import torch
from biotite.structure.io import pdbx
from biotite.structure.io.pdb import PDBFile
from typer.testing import CliRunner

import boundry.workflows.optimize as optimize_module
import boundry.workflows.score as score_module
from boundry.cli import app
from boundry.core.errors import RuntimeEnvironmentError, ValidationError
from boundry.core.prep import prepare_complex
from boundry.core.runtime import RuntimeInfo
from boundry.core.types import (
    ComplexSpec,
    DdGResult,
    HetatmPolicy,
    MutationSet,
    parse_mutation_set,
)
from boundry.ensembles.base import (
    EnsembleResult,
    OpenMMMdConfig,
    OpenMMMdFastRelaxConfig,
    TmolBackrubConfig,
    TmolFastRelaxConfig,
    canonical_protocol_id,
    parse_protocol_config,
)
from boundry.scoring.phase2 import (
    Phase2Config,
    Phase2Stats,
    build_pose_stack_from_prepared,
)
from boundry.workflows.optimize import (
    OptimizeConfig,
    check_optimize,
    optimize_interface,
)
from boundry.workflows.oracle import (
    ORACLE_COLUMN_NAMES,
    build_oracle_arrow_schema,
    detect_score_input_kind,
    load_oracle_manifest,
)
from boundry.workflows.score import (
    PreparedScoringPlan,
    check_mutations,
    combine_protocol_ddg_results,
    generate_ensemble,
    resolve_scoring_mode,
    score_mutations,
)


def _cpu_runtime_info(*, has_openmm: bool = True) -> RuntimeInfo:
    return RuntimeInfo(
        device=torch.device("cpu"),
        device_name="cpu",
        vram_bytes=None,
        sm_arch=None,
        has_cuda=False,
        has_tmol=True,
        has_openmm=has_openmm,
        has_tmol_cuda=False,
    )


def _make_ddg(
    mut_set: MutationSet,
    per_frame_ddg: list[float],
    *,
    ddg_stability_raw: float = 0.1,
    iface_terms: dict[str, float] | None = None,
    stab_terms: dict[str, float] | None = None,
) -> DdGResult:
    arr = np.asarray(per_frame_ddg, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    sem = float(std / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
    med = float(np.median(arr))
    return DdGResult(
        mutation_set=mut_set,
        ddg_raw=mean,
        ddg_stability_raw=ddg_stability_raw,
        ddg_std=std,
        ddg_sem=sem,
        ddg_median=med,
        per_frame_ddg=list(per_frame_ddg),
        per_term_interface_deltas=iface_terms or {"fa_ljatr": mean * 0.7, "fa_ljrep": mean * 0.3},
        per_term_stability_deltas=stab_terms or {"dunbrack_rot": ddg_stability_raw},
    )


def _build_shifted_pose_stack(prepared: Any, n_frames: int, *, z_offset_base: float = 0.0) -> Any:
    base = np.asarray(prepared.atom_array.coord, dtype=np.float32)
    frames = []
    for idx in range(n_frames):
        coords = base.copy()
        coords[:, 2] += float(z_offset_base + 0.01 * idx)
        frames.append(coords)
    stacked = torch.as_tensor(np.stack(frames, axis=0), dtype=torch.float32)
    return build_pose_stack_from_prepared(prepared, stacked, torch.device("cpu"))


def test_resolve_scoring_mode_presets_openmm_defaults_and_validation() -> None:
    # OpenMM MD trajectory defaults: 0.4 ns eq + 2.0 ns prod
    gbn2_default = OpenMMMdConfig()
    assert gbn2_default.equilibration_steps == 200_000
    assert gbn2_default.production_steps == 1_000_000

    a_tip3p = parse_protocol_config("A-tip3p")
    assert isinstance(a_tip3p, OpenMMMdConfig)
    assert a_tip3p.equilibration_steps == 100_000
    assert a_tip3p.production_steps == 500_000

    tip3p_direct = OpenMMMdConfig(solvent="tip3pfb")
    assert tip3p_direct.equilibration_steps == 100_000
    assert tip3p_direct.production_steps == 500_000

    d_tip3p = parse_protocol_config("D-tip3p")
    assert isinstance(d_tip3p, OpenMMMdFastRelaxConfig)
    assert d_tip3p.md_config.equilibration_steps == 100_000
    assert d_tip3p.md_config.production_steps == 500_000

    # fast mode
    fast = resolve_scoring_mode(mode="fast", seed=7)
    assert fast.kind == "ensemble"
    assert fast.mode == "fast"
    assert fast.protocol_id == "fast"
    assert fast.total_frames == 10
    assert fast.stage1_frames is None
    assert fast.requires_openmm is False
    assert len(fast.protocols) == 2
    assert isinstance(fast.protocols[0], TmolBackrubConfig)
    assert fast.protocols[0].num_steps == 10_000
    assert fast.protocols[0].num_frames == 5
    assert fast.protocols[0].seed == 7
    assert isinstance(fast.protocols[1], TmolFastRelaxConfig)
    assert fast.protocols[1].mode == "pre"
    assert fast.protocols[1].num_frames == 5

    # default mode (both explicit and implicit)
    for resolved in (resolve_scoring_mode(), resolve_scoring_mode(mode="default")):
        assert resolved.kind == "ensemble"
        assert resolved.mode == "default"
        assert resolved.protocol_id == "default"
        assert resolved.total_frames == 30
        assert resolved.requires_openmm is False
        assert [p.num_frames for p in resolved.protocols] == [15, 15]

    # accurate mode (two-stage top-25% funnel)
    acc = resolve_scoring_mode(mode="accurate", seed=3)
    assert acc.kind == "funnel"
    assert acc.mode == "accurate"
    assert acc.protocol_id == "accurate"
    assert acc.stage1_frames == 5
    assert acc.total_frames == 45
    assert acc.funnel_fraction == pytest.approx(0.25)
    assert acc.requires_openmm is True
    assert len(acc.protocols) == 3
    assert isinstance(acc.protocols[2], OpenMMMdFastRelaxConfig)
    assert acc.protocols[2].md_config.solvent == "gbn2"
    assert acc.protocols[2].md_config.num_frames == 15
    assert acc.protocols[2].md_config.equilibration_steps == 200_000
    assert acc.protocols[2].md_config.production_steps == 1_000_000
    assert acc.protocols[2].md_config.seed == 3

    # accurate with funnel_fraction=1.0 (--no-funnel) and custom fraction (safe protocol_id)
    acc_nf = resolve_scoring_mode(mode="accurate", funnel_fraction=1.0)
    assert acc_nf.protocol_id == "accurate_no_funnel"
    assert acc_nf.stage1_frames is None
    assert acc_nf.total_frames == 45
    assert acc_nf.funnel_fraction == pytest.approx(1.0)

    acc_half = resolve_scoring_mode(mode="accurate", funnel_fraction=0.5)
    assert acc_half.protocol_id == "accurate_f0p5"
    assert "." not in acc_half.protocol_id
    assert acc_half.stage1_frames == 5

    # single protocol override
    single = resolve_scoring_mode(protocol="C-pre", num_frames=4)
    assert single.kind == "single"
    assert single.mode is None
    assert single.protocol_id == "C-pre"
    assert single.total_frames == 4
    assert single.requires_openmm is False
    assert canonical_protocol_id(single.protocols[0]) == "C-pre"

    # validation guards
    with pytest.raises(ValidationError, match="Cannot specify both"):
        resolve_scoring_mode(mode="fast", protocol="C-pre")
    with pytest.raises(ValidationError, match="num_frames"):
        resolve_scoring_mode(mode="fast", num_frames=5)
    with pytest.raises(ValidationError, match="funnel_fraction"):
        resolve_scoring_mode(mode="default", funnel_fraction=0.5)
    with pytest.raises(ValidationError, match="funnel_fraction"):
        resolve_scoring_mode(protocol="C-pre", funnel_fraction=0.5)
    with pytest.raises(ValidationError, match="Unknown runtime mode"):
        resolve_scoring_mode(mode="turbo")


def test_accurate_mode_fails_fast_when_openmm_or_pdbfixer_missing(
    mini_interface_pdb: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = CliRunner()

    # Case 1: openmm missing (has_openmm=False)
    monkeypatch.setattr(score_module, "detect_runtime", lambda _dev=None: _cpu_runtime_info(has_openmm=False))

    for argv in (
        [
            "score",
            str(mini_interface_pdb),
            "--paratope",
            "H",
            "--antigen",
            "A",
            "--mutations",
            "H:A3W",
            "--mode",
            "accurate",
            "--device",
            "cpu",
            "--check",
            "--json",
        ],
        [
            "score",
            str(mini_interface_pdb),
            "--paratope",
            "H",
            "--antigen",
            "A",
            "--mutations",
            "H:A3W",
            "--mode",
            "accurate",
            "--device",
            "cpu",
            "--json",
        ],
        [
            "optimize",
            str(mini_interface_pdb),
            "--paratope",
            "H",
            "--antigen",
            "A",
            "--positions",
            "H:3",
            "--mode",
            "accurate",
            "--device",
            "cpu",
            "--check",
            "--json",
        ],
    ):
        res = runner.invoke(app, argv)
        assert res.exit_code == 4, f"Expected exit 4 for {argv}, got {res.exit_code}: {res.stderr}"
        assert res.stdout == ""
        payload = json.loads(res.stderr)
        assert payload["error_code"] == "RUNTIME_ENVIRONMENT_ERROR"
        assert "boundry[md]" in payload["hint"]

    # Case 2: openmm present, pdbfixer absent
    monkeypatch.setattr(score_module, "detect_runtime", lambda _dev=None: _cpu_runtime_info(has_openmm=True))
    orig_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, package=None: None if name == "pdbfixer" else orig_find_spec(name, package),
    )

    spec = ComplexSpec(structure_path=mini_interface_pdb, paratope_chains=("H",), antigen_chains=("A",))
    with pytest.raises(RuntimeEnvironmentError) as exc_info:
        score_mutations(spec, ["H:A3W"], mode="accurate", device="cpu")
    assert exc_info.value.exit_code == 4
    assert "boundry[md]" in exc_info.value.hint


def test_combine_protocol_ddg_results_exact_stats_and_term_sum_parity() -> None:
    ms = parse_mutation_set("H:A3W")
    r1 = _make_ddg(
        ms,
        [-1.0, -2.0],
        ddg_stability_raw=0.4,
        iface_terms={"fa_ljatr": -1.0, "fa_ljrep": -0.5},
        stab_terms={"dunbrack_rot": 0.4},
    )
    r2 = _make_ddg(
        ms,
        [-3.0, -4.0, -5.0],
        ddg_stability_raw=0.9,
        iface_terms={"fa_ljatr": -3.0, "fa_ljrep": -1.0},
        stab_terms={"dunbrack_rot": 0.6, "cart_lengths": 0.3},
    )
    combined = combine_protocol_ddg_results([[r1], [r2]])
    assert len(combined) == 1
    out = combined[0]
    expected_frames = [-1.0, -2.0, -3.0, -4.0, -5.0]
    assert out.per_frame_ddg == pytest.approx(expected_frames)
    assert out.ddg_raw == pytest.approx(float(np.mean(expected_frames)))
    assert out.ddg_std == pytest.approx(float(np.std(expected_frames, ddof=1)))
    assert out.ddg_sem == pytest.approx(float(np.std(expected_frames, ddof=1) / math.sqrt(5)))
    assert out.ddg_median == pytest.approx(-3.0)
    # Weighted mean over frames: (2*0.4 + 3*0.9) / 5 = 0.7
    assert out.ddg_stability_raw == pytest.approx(0.7)
    assert sum(out.per_term_interface_deltas.values()) == pytest.approx(out.ddg_raw, abs=1e-12)
    assert sum(out.per_term_stability_deltas.values()) == pytest.approx(
        out.ddg_stability_raw, abs=1e-12
    )


def test_two_stage_funnel_execution_reuse_and_no_funnel(
    mini_interface_pdb: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(score_module, "detect_runtime", lambda _dev=None: _cpu_runtime_info(has_openmm=True))
    orig_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, package=None: object() if name == "pdbfixer" else orig_find_spec(name, package),
    )

    spec = ComplexSpec(structure_path=mini_interface_pdb, paratope_chains=("H",), antigen_chains=("A",))
    prepared = prepare_complex(spec)

    # 20 distinct single mutations (19 non-WT AAs on H:3 + H:D4A)
    target_aas = list("CDEFGHIKLMNPQRSTVWY")
    mut_sets = [parse_mutation_set(f"H:A3{aa}") for aa in target_aas] + [parse_mutation_set("H:D4A")]
    # Assign deterministic Stage-1 scores: indices 0, 1, 2, 19 get positive scores [5, 4, 3, 6],
    # while indices 3..18 (16 mutations) get negative scores [-16..-1].
    # Top 16 = max(16, ceil(0.25 * 20)) must be indices 3..18!
    stage1_score_by_key: dict[tuple[str, str], float] = {}
    for idx, ms in enumerate(mut_sets):
        m0 = ms.mutations[0]
        key = (m0.residue_id.format(), m0.mut_block)
        if idx in (0, 1, 2):
            stage1_score_by_key[key] = float(5 - idx)
        elif idx == 19:
            stage1_score_by_key[key] = 6.0
        else:
            stage1_score_by_key[key] = float(idx - 19)  # -16.0 .. -1.0
    expected_promoted_indices = set(range(3, 19))
    expected_promoted_muts = {mut_sets[i] for i in expected_promoted_indices}

    ps_b = _build_shifted_pose_stack(prepared, 15, z_offset_base=0.0)
    ps_c = _build_shifted_pose_stack(prepared, 15, z_offset_base=1.0)
    ps_d = _build_shifted_pose_stack(prepared, 15, z_offset_base=2.0)

    gen_calls: list[str] = []

    def _spy_generate(prep: Any, proto_cfg: Any, device: Any, *, active_region: Any = None, cache: Any = None) -> EnsembleResult:
        pid = canonical_protocol_id(proto_cfg)
        gen_calls.append(pid)
        if pid == "B-short":
            ps = ps_b
        elif pid == "C-pre":
            ps = ps_c
        elif pid == "D-gbn2":
            ps = ps_d
        else:
            raise AssertionError(f"Unexpected protocol {pid}")
        return EnsembleResult(
            pose_stack=ps,
            frame_energies=tuple(0.0 for _ in range(15)),
            active_region_indices=frozenset(),
            cache_key=None,
            cache_hit=False,
        )

    score_calls: list[tuple[int, int, list[MutationSet], list[float]]] = []

    def _spy_score(
        *,
        prepared: Any,
        ensemble_pose_stack: Any,
        mutation_sets: Sequence[MutationSet],
        config: Phase2Config,
        device: Any,
        allow_interface_breaks: bool = False,
    ) -> tuple[list[DdGResult], Phase2Stats]:
        n_poses = int(ensemble_pose_stack.n_poses)
        # First atom Z shift identifies both protocol and exact subsampled frame indices!
        base_z = float(prepared.atom_array.coord[0, 2])
        frame_z_shifts = [round(float(ensemble_pose_stack.coords[i, 0, 2].item()) - base_z, 3) for i in range(n_poses)]
        score_calls.append((n_poses, len(mutation_sets), list(mutation_sets), frame_z_shifts))
        out: list[DdGResult] = []
        for ms in mutation_sets:
            m0 = ms.mutations[0]
            s_val = stage1_score_by_key[(m0.residue_id.format(), m0.mut_block)]
            # Distinguish Stage-2 D-gbn2 contribution (offset by -10.0) so 45-frame mean differs from 10-frame mean
            if frame_z_shifts[0] >= 1.9:
                per_frame = [s_val - 10.0] * n_poses
            else:
                per_frame = [s_val] * n_poses
            out.append(_make_ddg(ms, per_frame, ddg_stability_raw=0.2))
        return out, Phase2Stats(wt_shell_evaluations=1, max_abs_exterior_drift=0.0)

    monkeypatch.setattr(score_module, "_generate_from_prepared", _spy_generate)
    monkeypatch.setattr(score_module, "score_phase2_ensemble", _spy_score)

    results = score_mutations(spec, mut_sets, mode="accurate", device="cpu")
    assert len(results) == 20
    # Input order preserved exactly
    assert [r.mutation_set for r in results] == mut_sets
    # Phase 1 generated B-short, C-pre, D-gbn2 exactly ONCE each (reused between Stage 1 & Stage 2)
    assert gen_calls == ["B-short", "C-pre", "D-gbn2"]
    # 2 Stage-1 calls (5 frames x 20 muts) + 3 Stage-2 calls (15 frames x 16 promoted muts)
    assert len(score_calls) == 5
    # Verify exact equispaced 5-frame subsample indices [0, 3, 7, 10, 14] from 15 frames
    assert score_calls[0][0] == 5 and score_calls[0][1] == 20
    assert score_calls[0][3] == pytest.approx([0.00, 0.03, 0.07, 0.10, 0.14], abs=1e-3)
    assert score_calls[1][0] == 5 and score_calls[1][1] == 20
    assert score_calls[1][3] == pytest.approx([1.00, 1.03, 1.07, 1.10, 1.14], abs=1e-3)
    # Stage-2 calls (B-short, C-pre, D-gbn2) only score the 16 promoted mutants
    for idx_call in (2, 3, 4):
        assert score_calls[idx_call][0] == 15
        assert score_calls[idx_call][1] == 16
        assert set(score_calls[idx_call][2]) == expected_promoted_muts

    for idx, res in enumerate(results):
        m0 = mut_sets[idx].mutations[0]
        s_val = stage1_score_by_key[(m0.residue_id.format(), m0.mut_block)]
        if idx in expected_promoted_indices:
            assert len(res.per_frame_ddg) == 45
            # Physical 45-frame mean: (30*s + 15*(s - 10)) / 45 = s - 10/3
            assert res.ddg_raw == pytest.approx(s_val - 10.0 / 3.0)
        else:
            assert len(res.per_frame_ddg) == 10
            assert res.ddg_raw == pytest.approx(s_val)

    # Small targeted panel (12 <= DEFAULT_MIN_PROMOTED=16) automatically skips Stage 1
    gen_calls.clear()
    score_calls.clear()
    small_results = score_mutations(spec, mut_sets[:12], mode="accurate", device="cpu")
    assert len(small_results) == 12
    assert gen_calls == ["B-short", "C-pre", "D-gbn2"]
    assert len(score_calls) == 3
    assert all(call[0] == 15 and call[1] == 12 for call in score_calls)
    assert all(len(r.per_frame_ddg) == 45 for r in small_results)

    # --no-funnel (funnel_fraction=1.0) skips Stage 1 and scores all 20 on 45 frames
    gen_calls.clear()
    score_calls.clear()
    nf_results = score_mutations(spec, mut_sets, mode="accurate", funnel_fraction=1.0, device="cpu")
    assert len(nf_results) == 20
    assert gen_calls == ["B-short", "C-pre", "D-gbn2"]
    assert len(score_calls) == 3
    assert all(call[0] == 15 and call[1] == 20 for call in score_calls)
    assert all(len(r.per_frame_ddg) == 45 for r in nf_results)


def test_optimize_accurate_funnel_tier_ranking_and_mixed_his_medoid(
    mini_interface_pdb: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(score_module, "detect_runtime", lambda _dev=None: _cpu_runtime_info(has_openmm=True))
    orig_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, package=None: object() if name == "pdbfixer" else orig_find_spec(name, package),
    )

    spec = ComplexSpec(structure_path=mini_interface_pdb, paratope_chains=("H",), antigen_chains=("A",))
    prepared = prepare_complex(spec)

    ps_b = _build_shifted_pose_stack(prepared, 15, z_offset_base=0.0)
    ps_c = _build_shifted_pose_stack(prepared, 15, z_offset_base=0.5)
    ps_d = _build_shifted_pose_stack(prepared, 15, z_offset_base=1.0)

    def _spy_gen(prep: Any, proto_cfg: Any, device: Any, *, active_region: Any = None, cache: Any = None) -> EnsembleResult:
        pid = canonical_protocol_id(proto_cfg)
        ps = {"B-short": ps_b, "C-pre": ps_c, "D-gbn2": ps_d}[pid]
        return EnsembleResult(
            pose_stack=ps,
            frame_energies=tuple(0.0 for _ in range(15)),
            active_region_indices=frozenset(range(len(prep.numbering_map))),
            cache_key=None,
            cache_hit=False,
        )

    # 18 proposals on H:3: top 16 promoted to Stage 2 get rescored to -0.5 REU,
    # while unpromoted Stage-1 candidates had -1.5 REU (worse than top 16's -2.0..-17.0 in Stage 1,
    # yet numerically lower than Stage-2's rescored -0.5!).
    # Stage-2 finalists (scoring_tier=0) MUST still rank ahead of unpromoted Stage-1 candidates!
    aas = list("DEFGHIKLMNPQRSTVWY")  # 18 non-CYS, non-ALA candidates
    stage1_vals = {
        "ASP": -17.0, "GLU": -16.0, "PHE": -15.0, "GLY": -14.0,
        "HIS": -13.0, "ILE": -12.0, "LYS": -11.0, "LEU": -10.0,
        "PRO": -9.0, "GLN": -8.0, "ARG": -7.0, "SER": -6.0,
        "THR": -5.0, "VAL": -4.0, "TRP": -3.0, "TYR": -2.0,
        "MET": -1.5, "ASN": -1.4,
    }
    expected_unpromoted = {"MET", "ASN"}

    def _spy_score(
        *,
        prepared: Any,
        ensemble_pose_stack: Any,
        mutation_sets: Sequence[MutationSet],
        config: Phase2Config,
        device: Any,
        allow_interface_breaks: bool = False,
    ) -> tuple[list[DdGResult], Phase2Stats]:
        n_poses = int(ensemble_pose_stack.n_poses)
        out: list[DdGResult] = []
        for ms in mutation_sets:
            mut_block = ms.mutations[0].mut_block
            if n_poses == 5:
                val = stage1_vals[mut_block]
            else:
                # Stage 2 rescoring shifts promoted candidates to -0.5 (or -0.6 for ASP)
                val = -0.6 if mut_block == "ASP" else -0.5
            out.append(_make_ddg(ms, [val] * n_poses, ddg_stability_raw=0.1))
        return out, Phase2Stats(wt_shell_evaluations=1, max_abs_exterior_drift=0.0)

    monkeypatch.setattr(optimize_module, "_generate_from_prepared", _spy_gen)
    monkeypatch.setattr(optimize_module, "score_phase2_ensemble", _spy_score)

    out_dir = tmp_path / "opt_acc_medoid"
    res = optimize_interface(
        spec,
        OptimizeConfig(
            designable_positions=("H:3",),
            allowed_amino_acids=tuple(aas),
            rounds=1,
            beam_width=2,
            mode="accurate",
            lead_materialization="medoid_frame",
            output_dir=out_dir,
            phase2_config=Phase2Config(max_min_iter=5),
            device="cpu",
        ),
    )

    # Best lead must be ASP from Stage 2 (unshifted physical ddg_raw == -0.6), NOT MET (-1.5 from Stage 1)!
    assert res.best_lead.cumulative_mutations.mutations[0].mut_block == "ASP"
    assert res.best_lead.ddg_raw == pytest.approx(-0.6)
    for lead in res.final_beam:
        assert lead.cumulative_mutations.mutations[0].mut_block not in expected_unpromoted
        assert lead.structure_path is not None and lead.structure_path.is_file()

    # Also verify combined_ensemble_for_medoid handles distinct PackedBlockTypes (HIS vs HIS_D)!
    his_pdb = tmp_path / "his_complex.pdb"
    his_pdb.write_text(
        """\
ATOM      1  N   HIS H   1       0.000   0.000   0.000  1.00  0.00           N  
ATOM      2  CA  HIS H   1       1.458   0.000   0.000  1.00  0.00           C  
ATOM      3  C   HIS H   1       2.009   1.420   0.000  1.00  0.00           C  
ATOM      4  O   HIS H   1       1.540   2.278  -0.748  1.00  0.00           O  
ATOM      5  CB  HIS H   1       1.980  -0.754  -1.207  1.00  0.00           C  
ATOM      6  CG  HIS H   1       1.400  -2.120  -1.250  1.00  0.00           C  
ATOM      7  ND1 HIS H   1       0.200  -2.450  -1.850  1.00  0.00           N  
ATOM      8  CD2 HIS H   1       1.850  -3.280  -0.700  1.00  0.00           C  
ATOM      9  CE1 HIS H   1      -0.050  -3.750  -1.660  1.00  0.00           C  
ATOM     10  NE2 HIS H   1       0.920  -4.290  -0.960  1.00  0.00           N  
ATOM     11  N   ALA A   1       6.000   0.000   0.000  1.00  0.00           N  
ATOM     12  CA  ALA A   1       7.458   0.000   0.000  1.00  0.00           C  
ATOM     13  C   ALA A   1       8.009   1.420   0.000  1.00  0.00           C  
ATOM     14  O   ALA A   1       7.540   2.278  -0.748  1.00  0.00           O  
ATOM     15  CB  ALA A   1       7.980  -0.754  -1.207  1.00  0.00           C  
END
""",
        encoding="utf-8",
    )
    his_prep = prepare_complex(
        ComplexSpec(structure_path=his_pdb, paratope_chains=("H",), antigen_chains=("A",))
    )
    arr_his = his_prep.atom_array.copy()
    hd1 = struc.Atom(
        [-0.30, -1.70, -2.30],
        chain_id="H",
        res_id=1,
        ins_code="",
        res_name="HIS",
        atom_name="HD1",
        element="H",
    )
    insert_pos = int(np.flatnonzero((arr_his.chain_id == "H") & (arr_his.res_id == 1))[-1]) + 1
    arr_his_d = struc.concatenate([arr_his[:insert_pos], struc.array([hd1]), arr_his[insert_pos:]])
    ps_his = tmol.pose_stack_from_atom_array(arr_his, optimize_hydrogens=False, device=torch.device("cpu"))
    ps_his_d = tmol.pose_stack_from_atom_array(arr_his_d, optimize_hydrogens=False, device=torch.device("cpu"))

    plan_fast = resolve_scoring_mode(mode="fast")
    runner_mixed = PreparedScoringPlan(
        prepared=his_prep,
        plan=plan_fast,
        base_phase2=Phase2Config(max_min_iter=5),
        device=torch.device("cpu"),
    )
    runner_mixed._ensembles[0] = EnsembleResult(
        pose_stack=ps_his,
        frame_energies=(0.0,),
        active_region_indices=frozenset({0, 1}),
        cache_key=None,
        cache_hit=False,
    )
    runner_mixed._ensembles[1] = EnsembleResult(
        pose_stack=ps_his_d,
        frame_energies=(0.0,),
        active_region_indices=frozenset({0, 1}),
        cache_key=None,
        cache_hit=False,
    )
    combined = runner_mixed.combined_ensemble_for_medoid()
    assert combined is not None
    assert combined.pose_stack.n_poses == 2
    pbt = combined.pose_stack.packed_block_types
    assert (
        pbt.active_block_types[int(combined.pose_stack.block_type_ind64[0, 0].item())].name.split(
            ":"
        )[0]
        == "HIS"
    )
    assert (
        pbt.active_block_types[int(combined.pose_stack.block_type_ind64[1, 0].item())].name.split(
            ":"
        )[0]
        == "HIS_D"
    )


def test_detect_score_input_kind_all_formats_and_errors(
    mini_interface_pdb: Path,
    tmp_path: Path,
) -> None:
    # 1. PDB and mmCIF with extensions
    assert detect_score_input_kind(mini_interface_pdb) == "structure"

    arr = PDBFile.read(mini_interface_pdb).get_structure(model=1)
    cif_path = tmp_path / "mini.cif"
    cif_file = pdbx.CIFFile()
    pdbx.set_structure(cif_file, arr)
    cif_file.write(cif_path)
    assert detect_score_input_kind(cif_path) == "structure"

    # 2. Extensionless PDB and extensionless mmCIF (content-sniffed)
    extless_pdb = tmp_path / "pdb_no_ext"
    extless_pdb.write_text(mini_interface_pdb.read_text(encoding="utf-8"), encoding="utf-8")
    assert detect_score_input_kind(extless_pdb) == "structure"

    extless_cif = tmp_path / "cif_no_ext"
    extless_cif.write_text(cif_path.read_text(encoding="utf-8"), encoding="utf-8")
    assert detect_score_input_kind(extless_cif) == "structure"

    # 3. Manifests with extensions (.json, .jsonl, .csv, .tsv, .parquet)
    rec = {
        "complex_id": "c1",
        "structure_path": str(mini_interface_pdb),
        "paratope_chains": ["H"],
        "antigen_chains": ["A"],
        "scan_policy": "explicit",
        "mutations": ["H:A3W"],
    }
    json_path = tmp_path / "m.json"
    json_path.write_text(json.dumps([rec]), encoding="utf-8")
    assert detect_score_input_kind(json_path) == "manifest"

    jsonl_path = tmp_path / "m.jsonl"
    jsonl_path.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    assert detect_score_input_kind(jsonl_path) == "manifest"

    csv_path = tmp_path / "m.csv"
    csv_path.write_text(
        f"complex_id,structure_path,paratope_chains,antigen_chains,scan_policy,mutations\n"
        f"c1,{mini_interface_pdb},H,A,explicit,H:A3W\n",
        encoding="utf-8",
    )
    assert detect_score_input_kind(csv_path) == "manifest"

    tsv_path = tmp_path / "m.tsv"
    tsv_path.write_text(
        f"complex_id\tstructure_path\tparatope_chains\tantigen_chains\tscan_policy\tmutations\n"
        f"c1\t{mini_interface_pdb}\tH\tA\texplicit\tH:A3W\n",
        encoding="utf-8",
    )
    assert detect_score_input_kind(tsv_path) == "manifest"
    assert len(load_oracle_manifest(tsv_path)) == 1

    pq_path = tmp_path / "m.parquet"
    pq.write_table(
        pa.table(
            {
                "complex_id": ["c1"],
                "structure_path": [str(mini_interface_pdb)],
                "paratope_chains": [["H"]],
                "antigen_chains": [["A"]],
                "scan_policy": ["explicit"],
                "mutations": [["H:A3W"]],
            }
        ),
        pq_path,
    )
    assert detect_score_input_kind(pq_path) == "manifest"
    assert len(load_oracle_manifest(pq_path)) == 1

    # 4. Extensionless JSON, single-line extensionless JSONL, and extensionless CSV
    extless_json = tmp_path / "manifest_json_no_ext"
    extless_json.write_text(json.dumps([rec]), encoding="utf-8")
    assert detect_score_input_kind(extless_json) == "manifest"
    assert len(load_oracle_manifest(extless_json)) == 1

    extless_jsonl_single = tmp_path / "manifest_jsonl_single_no_ext"
    extless_jsonl_single.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    assert detect_score_input_kind(extless_jsonl_single) == "manifest"
    assert len(load_oracle_manifest(extless_jsonl_single)) == 1

    extless_csv = tmp_path / "manifest_csv_no_ext"
    extless_csv.write_text(csv_path.read_text(encoding="utf-8"), encoding="utf-8")
    assert detect_score_input_kind(extless_csv) == "manifest"
    assert len(load_oracle_manifest(extless_csv)) == 1

    # 5. Unrecognized, missing, and directory paths -> ValidationError (exit 3)
    bad_file = tmp_path / "mystery.bin"
    bad_file.write_bytes(b"\x00\x01\x02not a pdb or manifest\x03")
    with pytest.raises(ValidationError) as exc_bad:
        detect_score_input_kind(bad_file)
    assert exc_bad.value.exit_code == 3

    with pytest.raises(ValidationError) as exc_missing:
        detect_score_input_kind(tmp_path / "missing_file.pdb")
    assert exc_missing.value.exit_code == 3

    with pytest.raises(ValidationError) as exc_dir:
        detect_score_input_kind(tmp_path)
    assert exc_dir.value.exit_code == 3


def test_unified_score_cli_single_scan_manifest_single_file_and_removed_commands(
    mini_interface_pdb: Path,
    tmp_path: Path,
) -> None:
    runner = CliRunner()

    # 1. Removed commands exit with code 2
    assert runner.invoke(app, ["runtime"]).exit_code == 2
    assert runner.invoke(app, ["oracle-dataset"]).exit_code == 2

    # 2. Single-structure --scan + Parquet output (canonical 16-col Arrow schema)
    single_pq = tmp_path / "single_scan.parquet"
    res_single = runner.invoke(
        app,
        [
            "score",
            str(mini_interface_pdb),
            "--paratope",
            "H",
            "--antigen",
            "A",
            "--scan",
            "paratope_saturation",
            "--positions",
            "H:3",
            "--allowed-aas",
            "A,W",
            "--protocol",
            "single_frame",
            "--max-min-iter",
            "5",
            "--output",
            str(single_pq),
            "--device",
            "cpu",
            "--json",
        ],
    )
    assert res_single.exit_code == 0, res_single.stderr
    single_json = json.loads(res_single.stdout)
    assert len(single_json) == 1
    assert single_pq.is_file()
    single_table = pq.read_table(single_pq)
    assert single_table.num_rows == 1
    assert tuple(single_table.column_names) == ORACLE_COLUMN_NAMES
    assert single_table.schema.equals(build_oracle_arrow_schema(), check_metadata=False)
    assert single_table.to_pylist()[0]["num_frames"] == 1
    assert single_table.to_pylist()[0]["mutations"] == "H:3:ALA->TRP"

    # 3. Manifest .parquet input with single-file .parquet, .csv, and .json outputs
    pq_manifest = tmp_path / "input_manifest.parquet"
    pq.write_table(
        pa.table(
            {
                "complex_id": ["c_pq"],
                "structure_path": [str(mini_interface_pdb)],
                "paratope_chains": [["H"]],
                "antigen_chains": [["A"]],
                "scan_policy": ["explicit"],
                "mutations": [["H:A3W"]],
            }
        ),
        pq_manifest,
    )

    combined_pq = tmp_path / "combined.parquet"
    res_m_pq = runner.invoke(
        app,
        [
            "score",
            str(pq_manifest),
            "--output",
            str(combined_pq),
            "--protocol",
            "single_frame",
            "--max-min-iter",
            "5",
            "--device",
            "cpu",
            "--json",
        ],
    )
    assert res_m_pq.exit_code == 0, res_m_pq.stderr
    summary_pq = json.loads(res_m_pq.stdout)
    assert summary_pq["completed_complexes"] == 1
    assert summary_pq["shard_parquet_path"] == str(combined_pq)
    assert combined_pq.is_file()
    tbl = pq.read_table(combined_pq)
    assert tbl.num_rows == 1
    assert tuple(tbl.column_names) == ORACLE_COLUMN_NAMES
    assert tbl.to_pylist()[0]["complex_id"] == "c_pq"

    combined_csv = tmp_path / "combined.csv"
    res_m_csv = runner.invoke(
        app,
        [
            "score",
            str(pq_manifest),
            "--output",
            str(combined_csv),
            "--protocol",
            "single_frame",
            "--max-min-iter",
            "5",
            "--device",
            "cpu",
            "--json",
        ],
    )
    assert res_m_csv.exit_code == 0, res_m_csv.stderr
    assert combined_csv.is_file()
    with combined_csv.open("r", encoding="utf-8", newline="") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert len(csv_rows) == 1
    assert tuple(csv_rows[0].keys()) == ORACLE_COLUMN_NAMES
    assert csv_rows[0]["complex_id"] == "c_pq"

    combined_json = tmp_path / "combined.json"
    res_m_json = runner.invoke(
        app,
        [
            "score",
            str(pq_manifest),
            "--output",
            str(combined_json),
            "--protocol",
            "single_frame",
            "--max-min-iter",
            "5",
            "--device",
            "cpu",
            "--json",
        ],
    )
    assert res_m_json.exit_code == 0, res_m_json.stderr
    assert combined_json.is_file()
    json_rows = json.loads(combined_json.read_text(encoding="utf-8"))
    assert len(json_rows) == 1
    assert json_rows[0]["complex_id"] == "c_pq"
    assert isinstance(json_rows[0]["per_term_interface_deltas"], dict)

    # 4. Flag conflict guards -> exit 3
    # Single-file output rejected when --num-shards > 1
    res_multi_file = runner.invoke(
        app,
        [
            "score",
            str(pq_manifest),
            "--output",
            str(tmp_path / "bad_multi.parquet"),
            "--num-shards",
            "2",
            "--protocol",
            "single_frame",
            "--check",
            "--json",
        ],
    )
    assert res_multi_file.exit_code == 3
    assert json.loads(res_multi_file.stderr)["error_code"] == "VALIDATION_ERROR"

    # Structure-only flag rejected on manifest
    res_struct_flag = runner.invoke(
        app,
        [
            "score",
            str(pq_manifest),
            "--paratope",
            "H",
            "--check",
            "--json",
        ],
    )
    assert res_struct_flag.exit_code == 3
    assert json.loads(res_struct_flag.stderr)["error_code"] == "VALIDATION_ERROR"

    # --no-funnel rejected on --mode default
    res_bad_funnel = runner.invoke(
        app,
        [
            "score",
            str(mini_interface_pdb),
            "--paratope",
            "H",
            "--antigen",
            "A",
            "--mutations",
            "H:A3W",
            "--mode",
            "default",
            "--no-funnel",
            "--check",
            "--json",
        ],
    )
    assert res_bad_funnel.exit_code == 3
    assert json.loads(res_bad_funnel.stderr)["error_code"] == "VALIDATION_ERROR"


def test_review_regressions_hetatm_medoid_scan_preflight_and_single_file_errors(
    mini_interface_with_hetatm_pdb: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. combined_ensemble_for_medoid stacks shared cached ligand contexts (n_poses==2)
    # and falls back cleanly across distinct prepare_ligands ChemicalDatabase instances (n_poses==1)
    het_spec = ComplexSpec(
        structure_path=mini_interface_with_hetatm_pdb,
        paratope_chains=("H",),
        antigen_chains=("A",),
    )
    het_prep = prepare_complex(het_spec, hetatm_policy=HetatmPolicy.PRESERVE)
    het_prep_other = prepare_complex(het_spec, hetatm_policy=HetatmPolicy.PRESERVE)
    coords0 = torch.as_tensor(het_prep.atom_array.coord, dtype=torch.float32)
    coords1 = coords0.clone()
    coords1[:, 2] += 0.25
    ps_lig_0 = build_pose_stack_from_prepared(het_prep, coords0, torch.device("cpu"))
    ps_lig_same_ctx = build_pose_stack_from_prepared(het_prep, coords1, torch.device("cpu"))
    ps_lig_distinct_ctx = build_pose_stack_from_prepared(
        het_prep_other, coords1, torch.device("cpu")
    )
    runner_het = PreparedScoringPlan(
        prepared=het_prep,
        plan=resolve_scoring_mode(mode="fast"),
        base_phase2=Phase2Config(max_min_iter=5),
        device=torch.device("cpu"),
    )
    runner_het._ensembles[0] = EnsembleResult(
        pose_stack=ps_lig_0,
        frame_energies=(0.0,),
        active_region_indices=frozenset(range(len(het_prep.numbering_map))),
        cache_key=None,
        cache_hit=False,
    )
    runner_het._ensembles[1] = EnsembleResult(
        pose_stack=ps_lig_same_ctx,
        frame_energies=(0.0,),
        active_region_indices=frozenset(range(len(het_prep.numbering_map))),
        cache_key=None,
        cache_hit=False,
    )
    medoid_shared = runner_het.combined_ensemble_for_medoid()
    assert medoid_shared is not None
    assert medoid_shared.pose_stack.n_poses == 2

    runner_het._ensembles[1] = EnsembleResult(
        pose_stack=ps_lig_distinct_ctx,
        frame_energies=(0.0,),
        active_region_indices=frozenset(range(len(het_prep.numbering_map))),
        cache_key=None,
        cache_hit=False,
    )
    medoid_ens = runner_het.combined_ensemble_for_medoid()
    assert medoid_ens is not None
    assert medoid_ens.pose_stack.n_poses == 1

    runner = CliRunner()

    # 2. Single-structure --scan --mode accurate fails fast with exit 4 (OpenMM missing) BEFORE
    # strict HETATM prep (exit 3), and --hetatm-policy warn_and_strip emits prep warnings only once.
    with monkeypatch.context() as mp:
        mp.setattr(
            score_module,
            "detect_runtime",
            lambda _dev=None: _cpu_runtime_info(has_openmm=False),
        )
        res_scan_openmm = runner.invoke(
            app,
            [
                "score",
                str(mini_interface_with_hetatm_pdb),
                "--paratope",
                "H",
                "--antigen",
                "A",
                "--scan",
                "paratope_saturation",
                "--positions",
                "H:3",
                "--mode",
                "accurate",
                "--device",
                "cpu",
                "--check",
                "--json",
            ],
        )
        assert res_scan_openmm.exit_code == 4
        assert res_scan_openmm.stdout == ""
        err_openmm = json.loads(res_scan_openmm.stderr)
        assert err_openmm["error_code"] == "RUNTIME_ENVIRONMENT_ERROR"
        assert "boundry[md]" in err_openmm["hint"]

    res_scan_warn = runner.invoke(
        app,
        [
            "score",
            str(mini_interface_with_hetatm_pdb),
            "--paratope",
            "H",
            "--antigen",
            "A",
            "--scan",
            "paratope_saturation",
            "--positions",
            "H:3",
            "--allowed-aas",
            "A,W",
            "--protocol",
            "single_frame",
            "--hetatm-policy",
            "warn_and_strip",
            "--device",
            "cpu",
            "--check",
            "--json",
        ],
    )
    assert res_scan_warn.exit_code == 0, res_scan_warn.stderr
    assert res_scan_warn.stderr.count("WARNING:") == 1
    assert json.loads(res_scan_warn.stdout)["num_mutations"] == 1

    # 3. Single-file manifest output preserves error log alongside output and warns on stderr
    broken_manifest = tmp_path / "broken_single_file.json"
    broken_manifest.write_text(
        json.dumps(
            [
                {
                    "complex_id": "c_missing",
                    "structure_path": str(tmp_path / "missing_complex.pdb"),
                    "paratope_chains": ["H"],
                    "antigen_chains": ["A"],
                    "scan_policy": "explicit",
                    "mutations": ["H:A3W"],
                }
            ]
        ),
        encoding="utf-8",
    )
    out_pq = tmp_path / "broken_out.parquet"
    res_broken = runner.invoke(
        app,
        [
            "score",
            str(broken_manifest),
            "--output",
            str(out_pq),
            "--protocol",
            "single_frame",
            "--device",
            "cpu",
            "--json",
        ],
    )
    assert res_broken.exit_code == 0, res_broken.stderr
    broken_summary = json.loads(res_broken.stdout)
    assert broken_summary["failed_complexes"] == 1
    assert out_pq.is_file()
    err_log = tmp_path / "broken_out.errors.jsonl"
    assert err_log.is_file()
    assert "c_missing" in err_log.read_text(encoding="utf-8")
    assert "WARNING:" in res_broken.stderr
    assert str(err_log) in res_broken.stderr


def test_accurate_mode_check_and_score_fail_before_stage1_on_unmatched_organic_ligand(
    mini_interface_pdb: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        score_module, "detect_runtime", lambda _dev=None: _cpu_runtime_info(has_openmm=True)
    )
    orig_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, package=None: object() if name == "pdbfixer" else orig_find_spec(name, package),
    )

    # Add an unmatched organic ligand HETATM (BEN benzene ring) on chain A near the interface.
    base_lines = [
        line
        for line in mini_interface_pdb.read_text(encoding="utf-8").splitlines()
        if line.strip() != "END"
    ]
    ben_lines = [
        "HETATM  301  C1  BEN A 401       3.000   5.000   0.000  1.00  0.00           C  ",
        "HETATM  302  C2  BEN A 401       4.390   5.000   0.000  1.00  0.00           C  ",
        "HETATM  303  C3  BEN A 401       5.085   6.204   0.000  1.00  0.00           C  ",
        "HETATM  304  C4  BEN A 401       4.390   7.408   0.000  1.00  0.00           C  ",
        "HETATM  305  C5  BEN A 401       3.000   7.408   0.000  1.00  0.00           C  ",
        "HETATM  306  C6  BEN A 401       2.305   6.204   0.000  1.00  0.00           C  ",
    ]
    lig_pdb = tmp_path / "mini_with_ben.pdb"
    lig_pdb.write_text("\n".join([*base_lines, *ben_lines, "END", ""]), encoding="utf-8")

    spec = ComplexSpec(
        structure_path=lig_pdb,
        paratope_chains=("H",),
        antigen_chains=("A",),
    )

    # 1) check_mutations(..., mode="accurate") fails fast with actionable --mode default hint.
    with pytest.raises(ValidationError) as exc_check:
        check_mutations(
            spec,
            ["H:A3W"],
            mode="accurate",
            hetatm_policy=HetatmPolicy.PRESERVE,
            device="cpu",
        )
    assert "BEN" in exc_check.value.message
    assert "--mode default" in exc_check.value.hint

    # 2) score_mutations(..., mode="accurate") fails BEFORE Stage 1 runs.
    def _forbid_stage1(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Stage 1 / Phase 1 must not execute for unsupported OpenMM HETATMs.")

    monkeypatch.setattr(score_module, "_generate_from_prepared", _forbid_stage1)
    monkeypatch.setattr(optimize_module, "_generate_from_prepared", _forbid_stage1)

    with pytest.raises(ValidationError) as exc_score:
        score_mutations(
            spec,
            ["H:A3W"],
            mode="accurate",
            hetatm_policy=HetatmPolicy.PRESERVE,
            device="cpu",
        )
    assert "BEN" in exc_score.value.message
    assert "--mode default" in exc_score.value.hint

    # 3) generate_ensemble(..., protocol="A-gbn2") fails BEFORE _generate_from_prepared runs.
    with pytest.raises(ValidationError) as exc_ens:
        generate_ensemble(
            spec,
            protocol="A-gbn2",
            hetatm_policy=HetatmPolicy.PRESERVE,
            device="cpu",
        )
    assert "BEN" in exc_ens.value.message
    assert "--mode default" in exc_ens.value.hint

    # 4) check_optimize and optimize_interface(..., mode="accurate") fail BEFORE Round 1 runs.
    opt_cfg = OptimizeConfig(
        designable_positions=("H:3",),
        rounds=1,
        mode="accurate",
        hetatm_policy=HetatmPolicy.PRESERVE,
        device="cpu",
    )
    with pytest.raises(ValidationError) as exc_opt_chk:
        check_optimize(spec, opt_cfg)
    assert "BEN" in exc_opt_chk.value.message
    assert "--mode default" in exc_opt_chk.value.hint

    with pytest.raises(ValidationError) as exc_opt_run:
        optimize_interface(spec, opt_cfg)
    assert "BEN" in exc_opt_run.value.message
    assert "--mode default" in exc_opt_run.value.hint


def test_check_mutations_passes_covalent_links_to_shell_grouping(
    mini_interface_pdb: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import replace as dc_replace

    from boundry.core.types import CovalentLink

    spec = ComplexSpec(
        structure_path=mini_interface_pdb,
        paratope_chains=("H",),
        antigen_chains=("A",),
    )
    prepared = prepare_complex(spec)
    h1_idx = prepared.numbering_map.to_index(parse_mutation_set("H:S1A").mutations[0].residue_id)
    a8_idx = len(prepared.numbering_map) - 1
    linked_prepared = dc_replace(
        prepared,
        covalent_links=(CovalentLink(h1_idx, "OG", a8_idx, "C1", "glycosidic"),),
    )

    seen_links: list[tuple[CovalentLink, ...]] = []
    orig_group = score_module.group_mutations_by_shell

    def _spy_group(*args: Any, **kwargs: Any) -> Any:
        seen_links.append(tuple(kwargs.get("covalent_links", ())))
        return orig_group(*args, **kwargs)

    monkeypatch.setattr(score_module, "group_mutations_by_shell", _spy_group)
    report = check_mutations(
        spec,
        ["H:A3W"],
        mode="fast",
        device="cpu",
        _prepared=linked_prepared,
    )
    assert report.num_unique_shells == 1
    assert seen_links == [linked_prepared.covalent_links]


def test_accurate_mode_enables_glycan_shell_soft_rep_only_on_tmol_legs_and_lead_export(
    mini_interface_with_hetatm_pdb: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import boundry.workflows.design as design_module
    from boundry.workflows.design import materialize_lead_pdb

    monkeypatch.setattr(
        score_module, "detect_runtime", lambda _dev=None: _cpu_runtime_info(has_openmm=True)
    )
    orig_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, package=None: (
            object() if name == "pdbfixer" else orig_find_spec(name, package)
        ),
    )

    spec = ComplexSpec(
        structure_path=mini_interface_with_hetatm_pdb,
        paratope_chains=("H",),
        antigen_chains=("A",),
    )
    prep_gly = prepare_complex(spec, hetatm_policy=HetatmPolicy.PRESERVE_GLYCANS)
    prep_strip = prepare_complex(spec, hetatm_policy=HetatmPolicy.WARN_AND_STRIP)

    ps_b = _build_shifted_pose_stack(prep_gly, 15, z_offset_base=0.0)
    ps_c = _build_shifted_pose_stack(prep_gly, 15, z_offset_base=1.0)
    ps_d = _build_shifted_pose_stack(prep_gly, 15, z_offset_base=2.0)

    def _spy_generate(
        prep: Any,
        proto_cfg: Any,
        device: Any,
        *,
        active_region: Any = None,
        cache: Any = None,
    ) -> EnsembleResult:
        pid = canonical_protocol_id(proto_cfg)
        n_frames = int(proto_cfg.num_frames)
        if pid == "B-short":
            ps = _build_shifted_pose_stack(prep, n_frames, z_offset_base=0.0) if n_frames != 15 else ps_b
            override: dict[str, Any] = {}
        elif pid == "C-pre":
            ps = _build_shifted_pose_stack(prep, n_frames, z_offset_base=1.0) if n_frames != 15 else ps_c
            override = {}
        elif pid == "D-gbn2":
            ps = ps_d
            override = {"fa_rep_ramp": (0.02, 0.25, 0.55, 1.0)}
        else:
            raise AssertionError(f"Unexpected protocol {pid}")
        return EnsembleResult(
            pose_stack=ps,
            frame_energies=tuple(0.0 for _ in range(n_frames)),
            active_region_indices=frozenset(),
            cache_key=None,
            cache_hit=False,
            phase2_override=override,
        )

    observed_calls: list[tuple[int, tuple[float, ...], tuple[float, ...] | None]] = []

    def _spy_score(
        *,
        prepared: Any,
        ensemble_pose_stack: Any,
        mutation_sets: Sequence[MutationSet],
        config: Phase2Config,
        device: Any,
        allow_interface_breaks: bool = False,
    ) -> tuple[list[DdGResult], Phase2Stats]:
        n_poses = int(ensemble_pose_stack.n_poses)
        observed_calls.append(
            (n_poses, config.fa_rep_ramp, config.glycan_shell_fa_rep_ramp)
        )
        return (
            [_make_ddg(ms, [-1.0] * n_poses) for ms in mutation_sets],
            Phase2Stats(wt_shell_evaluations=1, max_abs_exterior_drift=0.0),
        )

    monkeypatch.setattr(score_module, "_generate_from_prepared", _spy_generate)
    monkeypatch.setattr(score_module, "score_phase2_ensemble", _spy_score)

    target_aas = list("CDEFGHIKLMNPQRSTVWY")
    mut_sets = [parse_mutation_set(f"H:A3{aa}") for aa in target_aas] + [
        parse_mutation_set("H:D4A")
    ]

    # 1) mode="accurate": Stage 1 (B-short(5), C-pre(5)) + Stage 2 (B-short(15), C-pre(15))
    # receive glycan_shell_fa_rep_ramp=(0.25, 1.0) with fa_rep_ramp=(1.0,); D-gbn2(15) keeps its
    # full 4-stage ramp (0.02, 0.25, 0.55, 1.0).
    score_mutations(
        spec,
        mut_sets,
        mode="accurate",
        hetatm_policy=HetatmPolicy.PRESERVE_GLYCANS,
        device="cpu",
    )
    assert observed_calls == [
        (5, (1.0,), (0.25, 1.0)),
        (5, (1.0,), (0.25, 1.0)),
        (15, (1.0,), (0.25, 1.0)),
        (15, (1.0,), (0.25, 1.0)),
        (15, (0.02, 0.25, 0.55, 1.0), (0.25, 1.0)),
    ]

    # 2) mode="fast", mode="default", and single protocol="B-short" keep glycan_shell_fa_rep_ramp=None
    for mode_val, proto_val in (("fast", None), ("default", None), (None, "B-short")):
        observed_calls.clear()
        score_mutations(
            spec,
            [parse_mutation_set("H:A3W")],
            mode=mode_val,
            protocol=proto_val,
            hetatm_policy=HetatmPolicy.PRESERVE_GLYCANS,
            device="cpu",
        )
        assert observed_calls
        assert all(ramp == (1.0,) and gly_ramp is None for _, ramp, gly_ramp in observed_calls)

    # 3) Explicit opt-out glycan_shell_fa_rep_ramp=(1.0,) under mode="accurate" is respected
    observed_calls.clear()
    score_mutations(
        spec,
        [parse_mutation_set("H:A3W")],
        mode="accurate",
        phase2_config=Phase2Config(glycan_shell_fa_rep_ramp=(1.0,)),
        hetatm_policy=HetatmPolicy.PRESERVE_GLYCANS,
        device="cpu",
    )
    assert observed_calls == [
        (15, (1.0,), (1.0,)),
        (15, (1.0,), (1.0,)),
        (15, (0.02, 0.25, 0.55, 1.0), (1.0,)),
    ]

    # 4) materialize_lead_pdb using accurate PreparedScoringPlan.effective_base_phase2 runs 2 pack
    # stages on a glycan-containing shell vs 1 stage on a stripped protein-only shell.
    runner_acc = PreparedScoringPlan(
        prepared=prep_gly,
        plan=resolve_scoring_mode(mode="accurate"),
        base_phase2=Phase2Config(max_min_iter=3),
        device=torch.device("cpu"),
    )
    assert runner_acc.effective_base_phase2.glycan_shell_fa_rep_ramp == (0.25, 1.0)

    pack_stage_seeds: list[int] = []
    real_pack = design_module._pack_poses_deterministically

    def _spy_pack(*args: Any, **kwargs: Any) -> Any:
        pack_stage_seeds.append(int(kwargs["base_seed"]))
        return real_pack(*args, **kwargs)

    monkeypatch.setattr(design_module, "_pack_poses_deterministically", _spy_pack)

    materialize_lead_pdb(
        prep_gly,
        parse_mutation_set("H:A3W"),
        tmp_path / "lead_gly.pdb",
        phase2_config=runner_acc.effective_base_phase2,
        device=torch.device("cpu"),
    )
    assert len(pack_stage_seeds) == 2

    pack_stage_seeds.clear()
    materialize_lead_pdb(
        prep_strip,
        parse_mutation_set("H:A3W"),
        tmp_path / "lead_strip.pdb",
        phase2_config=runner_acc.effective_base_phase2,
        device=torch.device("cpu"),
    )
    assert len(pack_stage_seeds) == 1



