from __future__ import annotations

import builtins
import csv
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import biotite.structure as struc
import numpy as np
import pyarrow.parquet as pq
import pytest
import torch
from biotite.structure import info as struc_info
from biotite.structure.io import pdbx
from biotite.structure.io.pdb import PDBFile

from boundry.core.errors import (
    RuntimeEnvironmentError,
    ValidationError,
    WildTypeMismatchError,
)
from boundry.core.prep import _residue_spans, prepare_complex
from boundry.core.types import (
    ComplexSpec,
    DdGResult,
    HetatmPolicy,
    Mutation,
    MutationSet,
    ResidueId,
    parse_mutation_set,
)
from boundry.ensembles.base import EnsembleResult
from boundry.scoring.phase2 import (
    Phase2Config,
    Phase2Stats,
    build_pose_stack_from_prepared,
)
from boundry.workflows.design import (
    LiabilityFilterConfig,
    pose_to_atom_array_preserving_numbering,
)
from boundry.workflows.optimize import (
    BeamLead,
    CandidateRecord,
    OptimizeConfig,
    OptimizePreflightReport,
    OptimizeResult,
    ProposalGenerator,
    RoundHistory,
    RoundSummary,
    check_optimize,
    compose_cumulative_mutations,
    optimize_interface,
)


def _mini_pdb_with_icode(mini_interface_pdb: Path, dst_path: Path) -> Path:
    """Create a mini_interface_pdb variant with insertion code H:100A on H:4 (ASP)."""
    lines = mini_interface_pdb.read_text(encoding="utf-8").splitlines()
    updated: list[str] = []
    for line in lines:
        if line.startswith("ATOM") and line[21] == "H" and line[22:26].strip() == "4":
            line = f"{line[:22]} 100A{line[27:]}"
        updated.append(line)
    dst_path.write_text("\n".join(updated) + "\n", encoding="utf-8")
    return dst_path


def _two_antibody_chain_pdb(mini_interface_pdb: Path, dst_path: Path) -> Path:
    """Extend mini_interface_pdb with a tiny chain L residue L:9 (SER) for cross-chain composition."""
    lines = mini_interface_pdb.read_text(encoding="utf-8").splitlines()
    chain_l_lines = [
        "ATOM    301  N   SER L   9      30.000   0.000   0.000  1.00  0.00           N  ",
        "ATOM    302  CA  SER L   9      31.458   0.000   0.000  1.00  0.00           C  ",
        "ATOM    303  C   SER L   9      32.009   1.420   0.000  1.00  0.00           C  ",
        "ATOM    304  O   SER L   9      31.540   2.278  -0.748  1.00  0.00           O  ",
        "ATOM    305  CB  SER L   9      31.980  -0.754  -1.207  1.00  0.00           C  ",
        "ATOM    306  OG  SER L   9      30.925  -1.243  -1.989  1.00  0.00           O  ",
        "TER",
    ]
    out_lines: list[str] = []
    for line in lines:
        if line.strip() == "END":
            out_lines.extend(chain_l_lines)
        out_lines.append(line)
    dst_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return dst_path


def _make_ddg_result(
    mut_set: MutationSet,
    *,
    ddg_raw: float,
    ddg_stability_raw: float = 0.0,
    ddg_sem: float = 0.0,
    ddg_std: float | None = None,
    ddg_median: float | None = None,
) -> DdGResult:
    std_val = ddg_sem if ddg_std is None else ddg_std
    med_val = ddg_raw if ddg_median is None else ddg_median
    return DdGResult(
        mutation_set=mut_set,
        ddg_raw=ddg_raw,
        ddg_stability_raw=ddg_stability_raw,
        ddg_std=std_val,
        ddg_sem=ddg_sem,
        ddg_median=med_val,
        per_frame_ddg=[ddg_raw],
        per_term_interface_deltas={"fa_ljatr": ddg_raw},
        per_term_stability_deltas={"dunbrack_rot": ddg_stability_raw},
    )


def _mut_key(mut_set: MutationSet) -> tuple[tuple[str, int, str, str, str], ...]:
    return tuple(
        (m.residue_id.chain, m.residue_id.resseq, m.residue_id.icode, m.wt_block, m.mut_block)
        for m in mut_set.mutations
    )


def test_compose_cumulative_mutations_handles_remutation_and_wt_reversion(
    mini_interface_pdb: Path,
    tmp_path: Path,
) -> None:
    pdb_hl = _two_antibody_chain_pdb(mini_interface_pdb, tmp_path / "hl_complex.pdb")
    spec = ComplexSpec(
        structure_path=pdb_hl,
        paratope_chains=("H", "L"),
        antigen_chains=("A",),
    )
    round0_prepared = prepare_complex(spec)

    # Remutation: H:A3Y then H:Y3W -> (H:A3W,)
    step1 = compose_cumulative_mutations(
        round0_prepared,
        MutationSet(mutations=()),
        parse_mutation_set("H:A3Y"),
    )
    assert step1.mutations == (
        Mutation(residue_id=ResidueId("H", 3, ""), wt_block="ALA", mut_block="TYR"),
    )

    remutated = compose_cumulative_mutations(
        round0_prepared,
        step1,
        parse_mutation_set("H:Y3W"),
    )
    assert remutated.mutations == (
        Mutation(residue_id=ResidueId("H", 3, ""), wt_block="ALA", mut_block="TRP"),
    )

    # Reversion to Round-0 WT ALA: H:A3Y then H:Y3A -> empty MutationSet
    reverted = compose_cumulative_mutations(
        round0_prepared,
        step1,
        parse_mutation_set("H:Y3A"),
    )
    assert reverted == MutationSet(mutations=())

    # Multi-chain canonical sorting regardless of application order: (H:A3Y, L:S9D)
    expected_pair = (
        Mutation(residue_id=ResidueId("H", 3, ""), wt_block="ALA", mut_block="TYR"),
        Mutation(residue_id=ResidueId("L", 9, ""), wt_block="SER", mut_block="ASP"),
    )
    composed_hl = compose_cumulative_mutations(
        round0_prepared,
        parse_mutation_set("H:A3Y"),
        parse_mutation_set("L:S9D"),
    )
    composed_lh = compose_cumulative_mutations(
        round0_prepared,
        parse_mutation_set("L:S9D"),
        parse_mutation_set("H:A3Y"),
    )
    assert composed_hl.mutations == expected_pair
    assert composed_lh.mutations == expected_pair

    # Mismatched incremental WT against parent raises WildTypeMismatchError.
    with pytest.raises(WildTypeMismatchError):
        compose_cumulative_mutations(
            round0_prepared,
            step1,
            parse_mutation_set("H:A3W"),
        )


def test_optimize_interface_beam_search_deduplicates_convergent_lineages_guards_stability_and_preserves_icodes(
    mini_interface_pdb: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import boundry.workflows.optimize as optimize_module

    icode_pdb = _mini_pdb_with_icode(mini_interface_pdb, tmp_path / "mini_icode.pdb")
    spec = ComplexSpec(
        structure_path=icode_pdb,
        paratope_chains=("H",),
        antigen_chains=("A",),
    )

    class ConvergentProposer:
        def propose(
            self,
            lead: BeamLead,
            round_history: RoundHistory,
        ) -> Sequence[MutationSet | str]:
            assert isinstance(round_history, RoundHistory)
            if lead.round_idx == 0:
                # 1 unstable high-affinity variant (H:Y2W), 2 stable variants (H:A3Y, H:S1T),
                # and 1 UCB-penalized variant (H:A3F).
                return ["H:Y2W", "H:A3Y", "H:S1T", "H:A3F"]
            if lead.round_idx == 1:
                muts = {(m.residue_id.format(), m.mut_block) for m in lead.cumulative_mutations.mutations}
                if ("H:3", "TYR") in muts:
                    # Convergent path 1 -> (H:S1T, H:A3Y) plus an alternative (H:A3Y, H:D100AE)
                    return ["H:S1T", "H:D100AE"]
                if ("H:1", "THR") in muts:
                    # Convergent path 2 -> (H:S1T, H:A3Y) plus an alternative with high SEM (H:S1T, H:Y2F)
                    return ["H:A3Y", "H:Y2F"]
            return []

    proposer = ConvergentProposer()
    assert isinstance(proposer, ProposalGenerator)

    def _mock_score_phase2_ensemble(
        prepared: Any,
        ensemble_pose_stack: Any,
        mutation_sets: Sequence[MutationSet],
        config: Phase2Config,
        device: Any,
        *,
        allow_interface_breaks: bool = False,
    ) -> tuple[list[DdGResult], Phase2Stats]:
        results: list[DdGResult] = []
        block_h1 = prepared.block_types[prepared.numbering_map.to_index(ResidueId("H", 1))]
        block_h3 = prepared.block_types[prepared.numbering_map.to_index(ResidueId("H", 3))]

        for mut_set in mutation_sets:
            key = _mut_key(mut_set)
            # Round 1 (WT parent: H:1=SER, H:3=ALA)
            if block_h1 == "SER" and block_h3 == "ALA":
                if key == (("H", 2, "", "TYR", "TRP"),):
                    # High affinity but unstable -> must be rejected (> 2.5)
                    results.append(
                        _make_ddg_result(mut_set, ddg_raw=-5.0, ddg_stability_raw=4.0, ddg_sem=0.1)
                    )
                elif key == (("H", 3, "", "ALA", "TYR"),):
                    # cumulative = -1.5, ranking = -1.5 + 0.5*0.2 = -1.40 (rank 1)
                    results.append(
                        _make_ddg_result(mut_set, ddg_raw=-1.5, ddg_stability_raw=0.5, ddg_sem=0.2)
                    )
                elif key == (("H", 1, "", "SER", "THR"),):
                    # cumulative = -1.3, ranking = -1.3 + 0.5*0.2 = -1.20 (rank 2)
                    results.append(
                        _make_ddg_result(mut_set, ddg_raw=-1.3, ddg_stability_raw=0.4, ddg_sem=0.2)
                    )
                elif key == (("H", 3, "", "ALA", "PHE"),):
                    # Better raw ddG (-1.45) than H:S1T (-1.3), but high SEM (0.8) makes
                    # UCB ranking = -1.45 + 0.5*0.8 = -1.05 (worse than -1.20 -> rank 3, dropped!)
                    results.append(
                        _make_ddg_result(mut_set, ddg_raw=-1.45, ddg_stability_raw=0.3, ddg_sem=0.8)
                    )
                else:
                    raise AssertionError(f"Unexpected Round-1 mutation: {key}")
            # Round 2 from Lead1 (H:A3Y -> H:3=TYR, H:1=SER)
            elif block_h3 == "TYR" and block_h1 == "SER":
                if key == (("H", 1, "", "SER", "THR"),):
                    # Convergent double (H:S1T, H:A3Y): cum = -1.5 + (-1.0) = -2.5, rank = -2.5 + 0.5*0.2 = -2.40
                    results.append(
                        _make_ddg_result(mut_set, ddg_raw=-1.0, ddg_stability_raw=0.6, ddg_sem=0.2)
                    )
                elif key == (("H", 100, "A", "ASP", "GLU"),):
                    # Alternative (H:A3Y, H:D100AE): cum = -1.5 + (-0.9) = -2.4, rank = -2.4 + 0.5*0.4 = -2.20
                    results.append(
                        _make_ddg_result(mut_set, ddg_raw=-0.9, ddg_stability_raw=0.7, ddg_sem=0.4)
                    )
                else:
                    raise AssertionError(f"Unexpected Round-2 Lead1 mutation: {key}")
            # Round 2 from Lead2 (H:S1T -> H:1=THR, H:3=ALA)
            elif block_h1 == "THR" and block_h3 == "ALA":
                if key == (("H", 3, "", "ALA", "TYR"),):
                    # Convergent double (H:S1T, H:A3Y): cum = -1.3 + (-0.8) = -2.1, rank = -2.1 + 0.5*0.2 = -2.00
                    # Must deduplicate against Lead1's -2.40 path and occupy only 1 beam slot!
                    results.append(
                        _make_ddg_result(mut_set, ddg_raw=-0.8, ddg_stability_raw=0.5, ddg_sem=0.2)
                    )
                elif key == (("H", 2, "", "TYR", "PHE"),):
                    # Better raw cumulative (-1.3 + -1.2 = -2.5) than D100AE (-2.4),
                    # but high SEM (1.0) makes UCB = -2.5 + 0.5*1.0 = -2.00 > -2.20 (loses to D100AE!)
                    results.append(
                        _make_ddg_result(mut_set, ddg_raw=-1.2, ddg_stability_raw=0.5, ddg_sem=1.0)
                    )
                else:
                    raise AssertionError(f"Unexpected Round-2 Lead2 mutation: {key}")
            else:
                raise AssertionError(f"Unexpected parent blocks: H:1={block_h1}, H:3={block_h3}")

        return results, Phase2Stats(wt_shell_evaluations=1, max_abs_exterior_drift=0.0)

    monkeypatch.setattr(optimize_module, "score_phase2_ensemble", _mock_score_phase2_ensemble)

    out_dir = tmp_path / "opt_out"
    cfg = OptimizeConfig(
        rounds=2,
        beam_width=2,
        max_stability_ddg=2.5,
        ucb_lambda=0.5,
        require_improvement=True,
        protocol="single_frame",
        phase2_config=Phase2Config(max_min_iter=5),
        output_dir=out_dir,
        device="cpu",
    )
    result = optimize_interface(spec, cfg, proposal_generator=proposer)

    assert isinstance(result, OptimizeResult)
    assert result.scoring_metric == "ddg_raw"
    assert result.halted_early is False
    assert result.halt_reason is None
    assert len(result.history.rounds) == 2

    # Round 1 checks: unstable variant rejected; UCB penalty puts H:S1T ahead of H:A3F.
    r1 = result.history.rounds[0]
    assert isinstance(r1, RoundSummary)
    assert r1.round_idx == 1
    assert r1.num_active_leads == 1
    assert r1.num_stability_filtered == 1
    assert len(r1.selected_leads) == 2
    assert r1.selected_leads[0].cumulative_mutations.mutations == (
        Mutation(ResidueId("H", 3), "ALA", "TYR"),
    )
    assert r1.selected_leads[1].cumulative_mutations.mutations == (
        Mutation(ResidueId("H", 1), "SER", "THR"),
    )
    r1_unstable = [
        rec
        for rec in result.history.records
        if rec.round_idx == 1 and "H:2:TYR->TRP" in rec.incremental_mutations
    ]
    assert len(r1_unstable) == 1
    assert r1_unstable[0].passed_stability is False
    assert r1_unstable[0].selected_for_beam is False

    # Round 2 checks: convergent double deduplicated to 1 slot; UCB picks D100AE (-2.20) over Y2F (-2.00).
    r2 = result.history.rounds[1]
    assert r2.round_idx == 2
    assert r2.num_active_leads == 2
    assert r2.num_deduplicated >= 1
    assert len(r2.selected_leads) == 2
    assert len(result.final_beam) == 2
    assert result.best_lead == result.final_beam[0]

    # Rank 1: (H:S1T, H:A3Y) from Lead1 with ranking_score = -2.40
    assert result.final_beam[0].cumulative_mutations.mutations == (
        Mutation(ResidueId("H", 1), "SER", "THR"),
        Mutation(ResidueId("H", 3), "ALA", "TYR"),
    )
    assert result.final_beam[0].ranking_score == pytest.approx(-2.40)
    # Rank 2: (H:A3Y, H:D100AE) with ranking_score = -2.20 (beats H:S1T+H:Y2F at -2.00 under UCB)
    assert result.final_beam[1].cumulative_mutations.mutations == (
        Mutation(ResidueId("H", 3), "ALA", "TYR"),
        Mutation(ResidueId("H", 100, "A"), "ASP", "GLU"),
    )
    assert result.final_beam[1].ranking_score == pytest.approx(-2.20)

    # Only 1 beam slot occupied by the convergent sequence
    final_cum_keys = {lead.cumulative_mutations.mutations for lead in result.final_beam}
    assert len(final_cum_keys) == 2

    # Materialized Round-1 & Round-2 PDBs exist on disk and reload cleanly with intact H:100A.
    for round_summary in result.history.rounds:
        for rank, lead in enumerate(round_summary.selected_leads, start=1):
            expected_pdb = out_dir / f"round_{round_summary.round_idx}" / f"lead_{rank}.pdb"
            assert lead.structure_path == expected_pdb
            assert expected_pdb.is_file()
            reloaded = prepare_complex(
                ComplexSpec(
                    structure_path=expected_pdb,
                    paratope_chains=("H",),
                    antigen_chains=("A",),
                )
            )
            assert ResidueId("H", 100, "A") in reloaded.numbering_map
            for mut in lead.cumulative_mutations.mutations:
                b_idx = reloaded.numbering_map.to_index(mut.residue_id)
                assert reloaded.block_types[b_idx] == mut.mut_block

    # Artifacts written atomically and match result.history.records.
    parquet_path = result.round_history_parquet_path
    csv_path = result.round_history_csv_path
    summary_path = result.summary_json_path
    assert parquet_path == out_dir / "round_history.parquet"
    assert csv_path == out_dir / "round_history.csv"
    assert summary_path == out_dir / "summary.json"
    assert parquet_path is not None and parquet_path.is_file()
    assert csv_path is not None and csv_path.is_file()
    assert summary_path is not None and summary_path.is_file()

    pq_table = pq.read_table(parquet_path)
    assert len(pq_table.column_names) == 14
    pq_rows = pq_table.to_pylist()
    assert len(pq_rows) == len(result.history.records)
    for pq_row, rec in zip(pq_rows, result.history.records, strict=True):
        assert isinstance(rec, CandidateRecord)
        assert pq_row["round_idx"] == rec.round_idx
        assert pq_row["parent_lead_id"] == rec.parent_lead_id
        assert pq_row["incremental_mutations"] == rec.incremental_mutations
        assert pq_row["cumulative_mutations"] == rec.cumulative_mutations
        assert pq_row["ddg_raw"] == pytest.approx(rec.ddg_raw)
        assert pq_row["ranking_score"] == pytest.approx(rec.ranking_score)
        assert pq_row["passed_stability"] is rec.passed_stability
        assert pq_row["selected_for_beam"] is rec.selected_for_beam

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert len(csv_rows) == len(result.history.records)
    assert [int(row["round_idx"]) for row in csv_rows] == [
        rec.round_idx for rec in result.history.records
    ]

    summary_payload = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary_payload["scoring_metric"] == "ddg_raw"
    assert summary_payload["best_lead"]["lead_id"] == result.best_lead.lead_id
    assert len(summary_payload["history"]["records"]) == len(result.history.records)


def test_optimize_interface_standalone_saturation_and_two_stage_epistasis_reuses_phase1_ensemble(
    mini_interface_pdb: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import boundry.workflows.optimize as optimize_module

    spec = ComplexSpec(
        structure_path=mini_interface_pdb,
        paratope_chains=("H",),
        antigen_chains=("A",),
    )
    cfg = OptimizeConfig(
        designable_positions=("H:2", "H:3"),
        allowed_amino_acids=("ALA", "TYR", "PHE"),
        rounds=1,
        beam_width=2,
        mutations_per_round=2,
        top_k_singles=2,
        require_improvement=False,
        protocol="single_frame",
        phase2_config=Phase2Config(max_min_iter=5),
        output_dir=tmp_path / "standalone_out",
        device="cpu",
    )

    # First verify check_optimize reports accurate CPU preflight counts without invoking tmol.
    def _forbid_phase1(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("check_optimize must not run Phase 1 / tmol.")

    def _forbid_phase2(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("check_optimize must not run Phase 2 / tmol.")

    with monkeypatch.context() as mp:
        mp.setattr(optimize_module, "_generate_from_prepared", _forbid_phase1)
        mp.setattr(optimize_module, "score_phase2_ensemble", _forbid_phase2)
        report = check_optimize(spec, cfg)

    assert isinstance(report, OptimizePreflightReport)
    assert report.designable_positions == ("H:2", "H:3")
    # H:2 is TYR -> (ALA, PHE); H:3 is ALA -> (PHE, TYR) => 4 single candidates
    assert report.first_round_single_candidates == 4
    assert report.first_round_liability_filtered == 0
    assert report.unique_shells == 2
    assert report.rounds == 1
    assert report.beam_width == 2
    assert report.mutations_per_round == 2
    assert report.recommended_max_poses_per_batch >= 1
    assert report.to_dict()["unique_shells"] == 2

    # Now run real CPU tmol scoring while spying on _generate_from_prepared.
    phase1_calls: list[Any] = []
    orig_generate = optimize_module._generate_from_prepared

    def _spy_generate(*args: Any, **kwargs: Any) -> EnsembleResult:
        ens = orig_generate(*args, **kwargs)
        phase1_calls.append(ens.pose_stack)
        return ens

    phase2_pose_stacks: list[int] = []
    orig_score = optimize_module.score_phase2_ensemble

    def _spy_score(*args: Any, **kwargs: Any) -> tuple[list[DdGResult], Phase2Stats]:
        pose_stack = kwargs.get("ensemble_pose_stack", args[1] if len(args) > 1 else None)
        phase2_pose_stacks.append(id(pose_stack))
        return orig_score(*args, **kwargs)

    monkeypatch.setattr(optimize_module, "_generate_from_prepared", _spy_generate)
    monkeypatch.setattr(optimize_module, "score_phase2_ensemble", _spy_score)

    result = optimize_interface(spec, cfg)

    # Phase 1 must run exactly ONCE for Round 1; Stage-ii 2-point pair reuses Stage-i's PoseStack.
    assert len(phase1_calls) == 1
    assert len(phase2_pose_stacks) == 2
    assert all(ps_id == id(phase1_calls[0]) for ps_id in phase2_pose_stacks)
    assert result.halted_early is False
    assert len(result.history.rounds) == 1
    assert result.history.rounds[0].num_scored == 5
    double_records = [
        rec for rec in result.history.records if "," in rec.incremental_mutations
    ]
    assert len(double_records) == 1
    best_struct = result.best_lead.structure_path
    assert best_struct is not None and best_struct.is_file()


def test_optimize_interface_reanchor_and_early_stop_on_no_improvement(
    mini_interface_pdb: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import boundry.workflows.optimize as optimize_module

    spec = ComplexSpec(
        structure_path=mini_interface_pdb,
        paratope_chains=("H",),
        antigen_chains=("A",),
    )

    class SingleStepProposer:
        def propose(
            self,
            lead: BeamLead,
            round_history: RoundHistory,
        ) -> Sequence[MutationSet | str]:
            if lead.round_idx == 0:
                return ["H:A3Y"]
            if lead.round_idx == 1:
                return ["H:S1T"]
            return []

    round0_ps_ids: list[int] = []
    reanchor_seen: list[tuple[int, MutationSet]] = []
    orig_generate = optimize_module._generate_from_prepared

    def _spy_generate(*args: Any, **kwargs: Any) -> EnsembleResult:
        ens = orig_generate(*args, **kwargs)
        if not round0_ps_ids:
            round0_ps_ids.append(id(ens.pose_stack))
        return ens

    def _mock_score_reanchor(
        prepared: Any,
        ensemble_pose_stack: Any,
        mutation_sets: Sequence[MutationSet],
        config: Phase2Config,
        device: Any,
        *,
        allow_interface_breaks: bool = False,
    ) -> tuple[list[DdGResult], Phase2Stats]:
        results: list[DdGResult] = []
        for mut_set in mutation_sets:
            if len(mut_set.mutations) == 2:
                # Re-anchored double scored directly against Round-0 WT ensemble!
                reanchor_seen.append((id(ensemble_pose_stack), mut_set))
                results.append(_make_ddg_result(mut_set, ddg_raw=-2.35, ddg_stability_raw=0.4))
            elif _mut_key(mut_set) == (("H", 3, "", "ALA", "TYR"),):
                reanchor_seen.append((id(ensemble_pose_stack), mut_set))
                results.append(_make_ddg_result(mut_set, ddg_raw=-1.25, ddg_stability_raw=0.2))
            else:
                results.append(_make_ddg_result(mut_set, ddg_raw=-1.10, ddg_stability_raw=0.2))
        return results, Phase2Stats(wt_shell_evaluations=1, max_abs_exterior_drift=0.0)

    monkeypatch.setattr(optimize_module, "_generate_from_prepared", _spy_generate)
    monkeypatch.setattr(optimize_module, "score_phase2_ensemble", _mock_score_reanchor)

    cfg_reanchor = OptimizeConfig(
        rounds=2,
        beam_width=1,
        reanchor_every_n_rounds=1,
        require_improvement=True,
        protocol="single_frame",
        phase2_config=Phase2Config(max_min_iter=5),
        output_dir=tmp_path / "reanchor_out",
        device="cpu",
    )
    res_reanchor = optimize_interface(
        spec,
        cfg_reanchor,
        proposal_generator=SingleStepProposer(),
    )

    assert res_reanchor.halted_early is False
    assert res_reanchor.history.rounds[0].selected_leads[0].reanchored_ddg == pytest.approx(-1.25)
    assert res_reanchor.best_lead.round_idx == 2
    assert res_reanchor.best_lead.reanchored_ddg == pytest.approx(-2.35)
    # Re-anchor scoring for Round 2 double must use Round-0's WT PoseStack.
    double_reanchors = [ps_id for ps_id, ms in reanchor_seen if len(ms.mutations) == 2]
    assert double_reanchors == [round0_ps_ids[0]]

    # Early stop test: require_improvement=True with all candidates having incremental_ddg >= 0.0.
    def _mock_score_no_improvement(
        prepared: Any,
        ensemble_pose_stack: Any,
        mutation_sets: Sequence[MutationSet],
        config: Phase2Config,
        device: Any,
        *,
        allow_interface_breaks: bool = False,
    ) -> tuple[list[DdGResult], Phase2Stats]:
        results = [
            _make_ddg_result(mut_set, ddg_raw=0.0 if idx == 0 else 0.75, ddg_stability_raw=0.1)
            for idx, mut_set in enumerate(mutation_sets)
        ]
        return results, Phase2Stats(wt_shell_evaluations=1, max_abs_exterior_drift=0.0)

    monkeypatch.setattr(optimize_module, "score_phase2_ensemble", _mock_score_no_improvement)

    cfg_stop = OptimizeConfig(
        rounds=3,
        beam_width=2,
        require_improvement=True,
        improvement_margin=0.0,
        protocol="single_frame",
        phase2_config=Phase2Config(max_min_iter=5),
        device="cpu",
    )
    res_stop = optimize_interface(spec, cfg_stop, proposal_generator=SingleStepProposer())

    assert res_stop.halted_early is True
    assert res_stop.halt_reason == "no_improving_candidates"
    assert res_stop.best_lead.round_idx == 0
    assert len(res_stop.final_beam) == 1
    assert res_stop.final_beam[0].round_idx == 0
    assert len(res_stop.history.rounds) == 1
    assert res_stop.history.rounds[0].selected_leads == ()


def test_optimize_interface_two_stage_epistasis_scores_pairs_and_filters_liabilities(
    mini_interface_pdb: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import boundry.workflows.optimize as optimize_module

    spec = ComplexSpec(
        structure_path=mini_interface_pdb,
        paratope_chains=("H",),
        antigen_chains=("A",),
    )

    scored_batches: list[list[MutationSet]] = []
    pose_stack_ids: list[int] = []
    phase1_count = 0
    orig_generate = optimize_module._generate_from_prepared

    def _spy_generate(*args: Any, **kwargs: Any) -> EnsembleResult:
        nonlocal phase1_count
        phase1_count += 1
        return orig_generate(*args, **kwargs)

    def _mock_score(
        prepared: Any,
        ensemble_pose_stack: Any,
        mutation_sets: Sequence[MutationSet],
        config: Phase2Config,
        device: Any,
        *,
        allow_interface_breaks: bool = False,
    ) -> tuple[list[DdGResult], Phase2Stats]:
        scored_batches.append(list(mutation_sets))
        pose_stack_ids.append(id(ensemble_pose_stack))
        results: list[DdGResult] = []
        for mut_set in mutation_sets:
            if len(mut_set.mutations) == 1:
                m = mut_set.mutations[0]
                # Make H:Y2N and H:D4T the top 2 singles so combining them creates an emergent
                # N-X-T N-glycan sequon at H:2(ASN)-H:3(ALA)-H:4(THR)!
                # Also make H:A3F rank 3 so (H:Y2N, H:A3F) and (H:A3F, H:D4T) are valid pairs.
                if (m.residue_id.resseq, m.mut_block) == (2, "ASN"):
                    ddg = -2.0
                elif (m.residue_id.resseq, m.mut_block) == (4, "THR"):
                    ddg = -1.9
                elif (m.residue_id.resseq, m.mut_block) == (3, "PHE"):
                    ddg = -1.8
                else:
                    ddg = -0.5
                results.append(_make_ddg_result(mut_set, ddg_raw=ddg, ddg_stability_raw=0.2))
            else:
                results.append(_make_ddg_result(mut_set, ddg_raw=-3.2, ddg_stability_raw=0.3))
        return results, Phase2Stats(wt_shell_evaluations=1, max_abs_exterior_drift=0.0)

    monkeypatch.setattr(optimize_module, "_generate_from_prepared", _spy_generate)
    monkeypatch.setattr(optimize_module, "score_phase2_ensemble", _mock_score)

    cfg = OptimizeConfig(
        designable_positions=("H:2", "H:3", "H:4"),
        allowed_amino_acids=("ASN", "PHE", "THR"),
        rounds=1,
        beam_width=2,
        mutations_per_round=2,
        top_k_singles=3,
        max_combinations_per_lead=10,
        liability_filter=LiabilityFilterConfig(
            exclude_unpaired_cys=True,
            exclude_n_glycan_motif=True,
        ),
        protocol="single_frame",
        device="cpu",
    )
    result = optimize_interface(spec, cfg)

    assert phase1_count == 1
    assert len(scored_batches) == 2
    assert pose_stack_ids[0] == pose_stack_ids[1]

    stage2_keys = {_mut_key(ms) for ms in scored_batches[1]}
    # Emergent N-glycan pair (H:2 ASN + H:4 THR with H:3 ALA) MUST be filtered out before scoring.
    glycan_pair = (
        ("H", 2, "", "TYR", "ASN"),
        ("H", 4, "", "ASP", "THR"),
    )
    assert glycan_pair not in stage2_keys
    assert len(stage2_keys) == 2
    assert result.history.rounds[0].num_liability_filtered >= 1
    assert len(result.best_lead.cumulative_mutations.mutations) == 2


def test_optimize_interface_default_raw_scoring_metric_without_output_dir(
    mini_interface_pdb: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import boundry.workflows.optimize as optimize_module

    spec = ComplexSpec(
        structure_path=mini_interface_pdb,
        paratope_chains=("H",),
        antigen_chains=("A",),
    )

    class TwoRoundProposer:
        def propose(
            self,
            lead: BeamLead,
            round_history: RoundHistory,
        ) -> Sequence[MutationSet | str]:
            return ["H:A3Y"] if lead.round_idx == 0 else ["H:S1T"]

    def _mock_score(
        prepared: Any,
        ensemble_pose_stack: Any,
        mutation_sets: Sequence[MutationSet],
        config: Phase2Config,
        device: Any,
        *,
        allow_interface_breaks: bool = False,
    ) -> tuple[list[DdGResult], Phase2Stats]:
        return (
            [_make_ddg_result(ms, ddg_raw=-1.0, ddg_stability_raw=0.2) for ms in mutation_sets],
            Phase2Stats(wt_shell_evaluations=1, max_abs_exterior_drift=0.0),
        )

    monkeypatch.setattr(optimize_module, "score_phase2_ensemble", _mock_score)

    res = optimize_interface(
        spec,
        OptimizeConfig(
            rounds=2,
            beam_width=1,
            protocol="single_frame",
            phase2_config=Phase2Config(max_min_iter=5),
            device="cpu",
        ),
        proposal_generator=TwoRoundProposer(),
    )

    assert res.scoring_metric == "ddg_raw"
    assert res.best_lead.round_idx == 2
    assert res.best_lead.cumulative_ddg == pytest.approx(-2.0)
    assert res.round_history_parquet_path is None
    assert res.round_history_csv_path is None
    assert res.summary_json_path is None


def test_optimize_interface_lazy_pyarrow_missing_raises_runtime_error(
    mini_interface_pdb: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import boundry.workflows.optimize as optimize_module

    spec = ComplexSpec(
        structure_path=mini_interface_pdb,
        paratope_chains=("H",),
        antigen_chains=("A",),
    )

    class OneProposer:
        def propose(self, lead: BeamLead, round_history: RoundHistory) -> Sequence[str]:
            return ["H:A3Y"]

    monkeypatch.setattr(
        optimize_module,
        "score_phase2_ensemble",
        lambda *args, **kwargs: (
            [_make_ddg_result(ms, ddg_raw=-1.0, ddg_stability_raw=0.1) for ms in kwargs["mutation_sets"]],
            Phase2Stats(wt_shell_evaluations=1, max_abs_exterior_drift=0.0),
        ),
    )

    real_import = builtins.__import__

    def _block_pyarrow(
        name: str,
        globals_: Any = None,
        locals_: Any = None,
        fromlist: Any = (),
        level: int = 0,
    ) -> Any:
        if name == "pyarrow" or name.startswith("pyarrow."):
            raise ImportError("Simulated missing pyarrow under --no-deps")
        return real_import(name, globals_, locals_, fromlist, level)

    monkeypatch.setitem(sys.modules, "pyarrow", None)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", None)
    monkeypatch.setattr(builtins, "__import__", _block_pyarrow)

    with pytest.raises(RuntimeEnvironmentError) as exc_info:
        optimize_interface(
            spec,
            OptimizeConfig(
                rounds=1,
                beam_width=1,
                protocol="single_frame",
                output_dir=tmp_path / "no_pyarrow_out",
                phase2_config=Phase2Config(max_min_iter=5),
                device="cpu",
            ),
            proposal_generator=OneProposer(),
        )
    assert "pip install pyarrow" in exc_info.value.hint


def test_optimize_config_validation_guards() -> None:
    with pytest.raises(ValidationError):
        OptimizeConfig(rounds=0)
    with pytest.raises(ValidationError):
        OptimizeConfig(beam_width=0)
    with pytest.raises(ValidationError):
        OptimizeConfig(mutations_per_round=0)
    with pytest.raises(ValidationError):
        OptimizeConfig(ucb_lambda=-0.1)
    with pytest.raises(ValidationError):
        OptimizeConfig(improvement_margin=-0.5)
    with pytest.raises(ValidationError):
        OptimizeConfig(reanchor_every_n_rounds=0)
    with pytest.raises(ValidationError):
        OptimizeConfig(designable_positions=cast(Any, "H:2"))
    with pytest.raises(ValidationError):
        OptimizeConfig(lead_materialization=cast(Any, "invalid"))


def test_optimize_interface_medoid_frame_materialization(
    mini_interface_pdb: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import boundry.workflows.optimize as optimize_module

    spec = ComplexSpec(
        structure_path=mini_interface_pdb,
        paratope_chains=("H",),
        antigen_chains=("A",),
    )
    wt_prepared = prepare_complex(spec)
    base_coords = np.asarray(wt_prepared.atom_array.coord, dtype=np.float64)
    h_mask = wt_prepared.atom_array.chain_id == "H"

    frame0 = base_coords.copy()
    frame1 = base_coords.copy()
    frame1[h_mask, 2] += 0.30
    frame2 = base_coords.copy()
    frame2[h_mask, 2] += 0.60
    ens_coords = torch.as_tensor(np.stack([frame0, frame1, frame2], axis=0), dtype=torch.float32)
    ens_ps = build_pose_stack_from_prepared(wt_prepared, ens_coords, torch.device("cpu"))

    def _mock_generate_3frames(
        prepared: Any,
        proto_cfg: Any,
        device: Any,
        *,
        active_region: Any = None,
        cache: Any = None,
    ) -> EnsembleResult:
        return EnsembleResult(
            pose_stack=ens_ps,
            frame_energies=(0.0, 0.0, 0.0),
            active_region_indices=frozenset(range(len(prepared.numbering_map))),
            cache_key=None,
            cache_hit=False,
        )

    monkeypatch.setattr(optimize_module, "_generate_from_prepared", _mock_generate_3frames)

    class OneProposer:
        def propose(self, lead: BeamLead, round_history: RoundHistory) -> Sequence[str]:
            return ["H:A3Y"]

    monkeypatch.setattr(
        optimize_module,
        "score_phase2_ensemble",
        lambda *args, **kwargs: (
            [
                _make_ddg_result(ms, ddg_raw=-1.2, ddg_stability_raw=0.2)
                for ms in kwargs["mutation_sets"]
            ],
            Phase2Stats(wt_shell_evaluations=1, max_abs_exterior_drift=0.0),
        ),
    )

    out_dir = tmp_path / "medoid_out"
    result = optimize_interface(
        spec,
        OptimizeConfig(
            rounds=1,
            beam_width=1,
            lead_materialization="medoid_frame",
            protocol="single_frame",
            output_dir=out_dir,
            phase2_config=Phase2Config(max_min_iter=5),
            device="cpu",
        ),
        proposal_generator=OneProposer(),
    )

    lead_pdb = out_dir / "round_1" / "lead_1.pdb"
    assert result.best_lead.structure_path == lead_pdb
    assert lead_pdb.is_file()
    reloaded = prepare_complex(
        ComplexSpec(
            structure_path=lead_pdb,
            paratope_chains=("H",),
            antigen_chains=("A",),
        )
    )
    assert reloaded.block_types[reloaded.numbering_map.to_index(ResidueId("H", 3))] == "TYR"

    # Exterior residue H:8 (>17 A from H:3) must retain frame 1's coordinates (+0.30 A in Z)
    # rather than frame 0 (+0.00 A) or frame 2 (+0.60 A).
    medoid_ref_arr = pose_to_atom_array_preserving_numbering(ens_ps.split(1), wt_prepared)
    ref_spans = _residue_spans(medoid_ref_arr)
    out_spans = _residue_spans(reloaded.atom_array)
    h8_idx = reloaded.numbering_map.to_index(ResidueId("H", 8))

    def _ca_coord(arr: Any, spans: np.ndarray, b_idx: int) -> np.ndarray:
        s, e = int(spans[b_idx]), int(spans[b_idx + 1])
        names = arr.atom_name[s:e]
        local_ca = int(np.flatnonzero(names == "CA")[0])
        return np.asarray(arr.coord[s + local_ca], dtype=np.float64)

    out_h8_ca = _ca_coord(reloaded.atom_array, out_spans, h8_idx)
    f1_h8_ca = _ca_coord(medoid_ref_arr, ref_spans, h8_idx)
    f0_arr = pose_to_atom_array_preserving_numbering(ens_ps.split(0), wt_prepared)
    f2_arr = pose_to_atom_array_preserving_numbering(ens_ps.split(2), wt_prepared)
    f0_h8_ca = _ca_coord(f0_arr, _residue_spans(f0_arr), h8_idx)
    f2_h8_ca = _ca_coord(f2_arr, _residue_spans(f2_arr), h8_idx)

    assert np.linalg.norm(out_h8_ca - f1_h8_ca) < 1e-3
    assert np.linalg.norm(out_h8_ca - f0_h8_ca) > 0.25
    assert np.linalg.norm(out_h8_ca - f2_h8_ca) > 0.25


def test_optimize_interface_rejects_duplicate_target_residue_in_programmatic_proposal_before_scoring(
    mini_interface_pdb: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import boundry.workflows.optimize as optimize_module

    spec = ComplexSpec(
        structure_path=mini_interface_pdb,
        paratope_chains=("H",),
        antigen_chains=("A",),
    )

    class DuplicateResidueProposer:
        def propose(
            self,
            lead: BeamLead,
            round_history: RoundHistory,
        ) -> Sequence[MutationSet]:
            return [
                MutationSet(
                    mutations=(
                        Mutation(ResidueId("H", 3), "ALA", "TYR"),
                        Mutation(ResidueId("H", 3), "ALA", "TRP"),
                    )
                )
            ]

    def _forbid_phase1(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Phase 1 must not execute for duplicate-residue proposals.")

    def _forbid_phase2(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Phase 2 scoring must not execute for duplicate-residue proposals.")

    monkeypatch.setattr(optimize_module, "_generate_from_prepared", _forbid_phase1)
    monkeypatch.setattr(optimize_module, "score_phase2_ensemble", _forbid_phase2)

    with pytest.raises(ValidationError, match="Duplicate target residue H:3"):
        optimize_interface(
            spec,
            OptimizeConfig(
                rounds=1,
                beam_width=1,
                protocol="single_frame",
                device="cpu",
            ),
            proposal_generator=DuplicateResidueProposer(),
        )


def test_optimize_interface_without_output_dir_clears_ephemeral_mutant_structure_paths(
    mini_interface_pdb: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import boundry.workflows.optimize as optimize_module

    spec = ComplexSpec(
        structure_path=mini_interface_pdb,
        paratope_chains=("H",),
        antigen_chains=("A",),
    )

    class MultiRoundProposer:
        def propose(
            self,
            lead: BeamLead,
            round_history: RoundHistory,
        ) -> Sequence[str]:
            if lead.round_idx == 0:
                return ["H:A3Y"]
            if lead.round_idx == 1:
                return ["H:S1T"]
            return ["H:Y2F"]

    # Subcase A: normal 2-round completion with output_dir=None.
    monkeypatch.setattr(
        optimize_module,
        "score_phase2_ensemble",
        lambda *args, **kwargs: (
            [
                _make_ddg_result(ms, ddg_raw=-1.0, ddg_stability_raw=0.2)
                for ms in kwargs["mutation_sets"]
            ],
            Phase2Stats(wt_shell_evaluations=1, max_abs_exterior_drift=0.0),
        ),
    )
    res_complete = optimize_interface(
        spec,
        OptimizeConfig(
            rounds=2,
            beam_width=1,
            output_dir=None,
            protocol="single_frame",
            phase2_config=Phase2Config(max_min_iter=5),
            device="cpu",
        ),
        proposal_generator=MultiRoundProposer(),
    )

    assert res_complete.halted_early is False
    assert res_complete.best_lead.round_idx == 2
    assert res_complete.best_lead.structure_path is None
    assert res_complete.best_lead.complex_spec.structure_path == spec.structure_path
    assert res_complete.best_lead.complex_spec.structure_path.exists()
    assert res_complete.to_dict()["best_lead"]["structure_path"] is None
    assert res_complete.to_dict()["best_lead"]["complex_spec"]["structure_path"] == str(
        spec.structure_path
    )
    for lead in res_complete.final_beam:
        assert lead.structure_path is None
        assert lead.structure_path != spec.structure_path
        assert lead.complex_spec.structure_path == spec.structure_path
        assert lead.complex_spec.structure_path.exists()
    for summary in res_complete.history.rounds:
        for lead in summary.selected_leads:
            assert lead.structure_path is None
            assert lead.complex_spec.structure_path == spec.structure_path
            assert lead.complex_spec.structure_path.exists()
            assert lead.to_dict()["structure_path"] is None
            assert lead.to_dict()["complex_spec"]["structure_path"] == str(spec.structure_path)

    # Subcase B: early halt on round 2 (round >= 2) with output_dir=None must not leak
    # a deleted TemporaryDirectory path on Round-1 leads retained as final_beam / best_lead.
    def _mock_score_halt_round2(
        prepared: Any,
        ensemble_pose_stack: Any,
        mutation_sets: Sequence[MutationSet],
        config: Phase2Config,
        device: Any,
        *,
        allow_interface_breaks: bool = False,
    ) -> tuple[list[DdGResult], Phase2Stats]:
        block_h3 = prepared.block_types[prepared.numbering_map.to_index(ResidueId("H", 3))]
        ddg = -1.2 if block_h3 == "ALA" else 0.5
        return (
            [_make_ddg_result(ms, ddg_raw=ddg, ddg_stability_raw=0.2) for ms in mutation_sets],
            Phase2Stats(wt_shell_evaluations=1, max_abs_exterior_drift=0.0),
        )

    monkeypatch.setattr(optimize_module, "score_phase2_ensemble", _mock_score_halt_round2)

    res_halt_r2 = optimize_interface(
        spec,
        OptimizeConfig(
            rounds=3,
            beam_width=1,
            require_improvement=True,
            output_dir=None,
            protocol="single_frame",
            phase2_config=Phase2Config(max_min_iter=5),
            device="cpu",
        ),
        proposal_generator=MultiRoundProposer(),
    )

    assert res_halt_r2.halted_early is True
    assert res_halt_r2.halt_reason == "no_improving_candidates"
    assert res_halt_r2.best_lead.round_idx == 1
    assert res_halt_r2.best_lead.structure_path is None
    assert res_halt_r2.best_lead.complex_spec.structure_path == spec.structure_path
    assert res_halt_r2.best_lead.complex_spec.structure_path.exists()
    assert res_halt_r2.to_dict()["best_lead"]["structure_path"] is None
    assert res_halt_r2.to_dict()["best_lead"]["complex_spec"]["structure_path"] == str(
        spec.structure_path
    )
    for lead in res_halt_r2.final_beam:
        assert lead.structure_path is None
        assert lead.complex_spec.structure_path == spec.structure_path
        assert lead.complex_spec.structure_path.exists()
    for summary in res_halt_r2.history.rounds:
        for lead in summary.selected_leads:
            assert lead.structure_path is None
            assert lead.complex_spec.structure_path == spec.structure_path
            assert lead.complex_spec.structure_path.exists()

    # Subcase C: early halt on round 1 with output_dir=None preserves WT structure_path.
    monkeypatch.setattr(
        optimize_module,
        "score_phase2_ensemble",
        lambda *args, **kwargs: (
            [
                _make_ddg_result(ms, ddg_raw=0.5, ddg_stability_raw=0.2)
                for ms in kwargs["mutation_sets"]
            ],
            Phase2Stats(wt_shell_evaluations=1, max_abs_exterior_drift=0.0),
        ),
    )
    res_halt_r1 = optimize_interface(
        spec,
        OptimizeConfig(
            rounds=2,
            beam_width=1,
            require_improvement=True,
            output_dir=None,
            protocol="single_frame",
            phase2_config=Phase2Config(max_min_iter=5),
            device="cpu",
        ),
        proposal_generator=MultiRoundProposer(),
    )
    assert res_halt_r1.halted_early is True
    assert res_halt_r1.best_lead.round_idx == 0
    assert res_halt_r1.best_lead.structure_path == spec.structure_path
    assert res_halt_r1.best_lead.complex_spec.structure_path == spec.structure_path
    assert res_halt_r1.best_lead.complex_spec.structure_path.exists()
    for lead in res_halt_r1.final_beam:
        assert lead.complex_spec.structure_path == spec.structure_path
        assert lead.complex_spec.structure_path.exists()
    for summary in res_halt_r1.history.rounds:
        for lead in summary.selected_leads:
            assert lead.complex_spec.structure_path == spec.structure_path
            assert lead.complex_spec.structure_path.exists()


def test_optimize_interface_preserves_round0_artificial_cut_indices_across_rounds(
    mini_interface_pdb: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import boundry.workflows.optimize as optimize_module

    # Domain crop mini_interface_pdb so antigen C-terminal residues are trimmed and
    # round0_prepared.artificial_cut_block_indices is non-empty.
    spec = ComplexSpec(
        structure_path=mini_interface_pdb,
        paratope_chains=("H",),
        antigen_chains=("A",),
        crop_mode="domains",
        crop_radius_angstrom=6.0,
    )
    round0_prep = prepare_complex(spec)
    assert len(round0_prep.artificial_cut_block_indices) >= 1
    expected_cut_rids = frozenset(
        round0_prep.numbering_map.to_residue_id(b)
        for b in round0_prep.artificial_cut_block_indices
    )

    seen_cut_rids_by_call: list[frozenset[ResidueId]] = []
    orig_gen = optimize_module._generate_from_prepared

    def _spy_gen(prepared, proto_cfg, device, *, active_region=None, cache=None):
        seen_cut_rids_by_call.append(
            frozenset(
                prepared.numbering_map.to_residue_id(b)
                for b in prepared.artificial_cut_block_indices
            )
        )
        return orig_gen(prepared, proto_cfg, device, active_region=active_region, cache=cache)

    class _TwoRoundProposer:
        def propose(
            self,
            lead: BeamLead,
            round_history: RoundHistory,
        ) -> Sequence[MutationSet | str]:
            return ["H:A3Y"] if lead.round_idx == 0 else ["H:S1T"]

    monkeypatch.setattr(optimize_module, "_generate_from_prepared", _spy_gen)
    monkeypatch.setattr(
        optimize_module,
        "score_phase2_ensemble",
        lambda *args, **kwargs: (
            [
                _make_ddg_result(ms, ddg_raw=-1.0, ddg_stability_raw=0.1)
                for ms in kwargs["mutation_sets"]
            ],
            Phase2Stats(wt_shell_evaluations=1, max_abs_exterior_drift=0.0),
        ),
    )

    res = optimize_interface(
        spec,
        OptimizeConfig(
            rounds=2,
            beam_width=1,
            output_dir=tmp_path / "opt_crop_cuts",
            protocol="single_frame",
            phase2_config=Phase2Config(max_min_iter=5),
            device="cpu",
        ),
        proposal_generator=_TwoRoundProposer(),
    )
    assert len(res.history.rounds) == 2
    # Both Round 1 (WT) and Round 2 (materialized cropped lead) must preserve artificial cuts.
    assert len(seen_cut_rids_by_call) == 2
    assert seen_cut_rids_by_call[0] == expected_cut_rids
    assert seen_cut_rids_by_call[1] == expected_cut_rids


def _rotation_aligning_vectors(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    a = np.asarray(src, dtype=np.float64)
    b = np.asarray(dst, dtype=np.float64)
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    s = float(np.linalg.norm(v))
    if s < 1e-10:
        if c > 0.0:
            return np.eye(3, dtype=np.float64)
        axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(a[0])) > 0.9:
            axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        u = np.cross(a, axis)
        u = u / np.linalg.norm(u)
        return 2.0 * np.outer(u, u) - np.eye(3, dtype=np.float64)
    vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + vx + (vx @ vx) * ((1.0 - c) / (s * s))


def _make_peptide_chain_with_asns(
    chain: str,
    asn_positions: set[int],
    n_residues: int,
    *,
    offset: tuple[float, float, float],
) -> struc.AtomArray:
    unit_pair = (
        (
            ("N", (0.000, 0.000, 0.000), "N"),
            ("CA", (1.458, 0.000, 0.000), "C"),
            ("C", (2.009, 1.420, 0.000), "C"),
            ("O", (1.540, 2.278, -0.748), "O"),
            ("CB", (1.980, -0.754, -1.207), "C"),
        ),
        (
            ("N", (3.007, 1.662, 0.843), "N"),
            ("CA", (3.624, 2.980, 0.942), "C"),
            ("C", (5.143, 2.875, 0.976), "C"),
            ("O", (5.702, 2.041, 1.688), "O"),
            ("CB", (3.115, 3.717, 2.182), "C"),
        ),
    )
    dv = np.array([5.807, 3.727, 0.202], dtype=np.float64)
    off = np.asarray(offset, dtype=np.float64)
    atoms: list[struc.Atom] = []
    for idx in range(n_residues):
        resseq = idx + 1
        is_asn = resseq in asn_positions
        rname = "ASN" if is_asn else "ALA"
        base_coords: dict[str, np.ndarray] = {}
        for aname, xyz, elem in unit_pair[idx % 2]:
            pt = off + np.asarray(xyz, dtype=np.float64) + (idx // 2) * dv
            base_coords[aname] = pt
            atoms.append(
                struc.Atom(
                    pt,
                    chain_id=chain,
                    res_id=resseq,
                    ins_code="",
                    res_name=rname,
                    atom_name=aname,
                    element=elem,
                    hetero=False,
                )
            )
        if is_asn:
            ca = base_coords["CA"]
            cb = base_coords["CB"]
            sc_dir = cb - ca
            sc_dir = sc_dir / np.linalg.norm(sc_dir)
            perp = np.cross(sc_dir, np.array([0.0, 0.0, 1.0], dtype=np.float64))
            if np.linalg.norm(perp) < 1e-6:
                perp = np.cross(sc_dir, np.array([0.0, 1.0, 0.0], dtype=np.float64))
            perp /= np.linalg.norm(perp)
            cg = cb + sc_dir * 1.52
            od1 = cg + sc_dir * 0.60 - perp * 1.08
            nd2 = cg + sc_dir * 0.65 + perp * 1.15
            for aname, pt, elem in (("CG", cg, "C"), ("OD1", od1, "O"), ("ND2", nd2, "N")):
                atoms.append(
                    struc.Atom(
                        pt,
                        chain_id=chain,
                        res_id=resseq,
                        ins_code="",
                        res_name="ASN",
                        atom_name=aname,
                        element=elem,
                        hetero=False,
                    )
                )
    return struc.array(atoms)


def _place_linked_nag(
    chain: str,
    resseq: int,
    anchor_xyz: np.ndarray,
    direction: np.ndarray,
) -> struc.AtomArray:
    sugar = struc_info.residue("NAG").copy()
    sugar = sugar[~np.isin(sugar.element, ("H", "D"))]
    coords = np.asarray(sugar.coord, dtype=np.float64)
    c_idx = int(np.flatnonzero(sugar.atom_name == "C1")[0])
    o_idx = int(np.flatnonzero(sugar.atom_name == "O1")[0])
    rot = _rotation_aligning_vectors(coords[c_idx] - coords[o_idx], direction)
    dir_unit = np.asarray(direction, dtype=np.float64)
    dir_unit = dir_unit / np.linalg.norm(dir_unit)
    rotated = (coords - coords[c_idx]) @ rot.T + (np.asarray(anchor_xyz, dtype=np.float64) + dir_unit * 1.44)
    sugar.coord = rotated.astype(np.float32)
    sugar = sugar[sugar.atom_name != "O1"]
    sugar.chain_id[:] = chain
    sugar.res_id[:] = resseq
    sugar.ins_code[:] = ""
    sugar.res_name[:] = "NAG"
    sugar.hetero[:] = True
    return sugar


def test_optimize_auto_switches_to_cif_for_multichar_chains_and_4char_ligands(
    mini_interface_pdb: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import boundry.workflows.optimize as optimize_module

    # Part A: mmCIF complex with paratope=("HL",), antigen=("A",), covalent glycan NAG on
    # chain "AA" bonded to glycosylated paratope ASN HL:2, plus a CA metal ion on A adjacent
    # to designable position HL:3.
    chain_hl = _make_peptide_chain_with_asns("HL", {2}, 3, offset=(0.0, 0.0, 5.2))
    chain_a = _make_peptide_chain_with_asns("A", set(), 3, offset=(0.0, 0.0, 0.0))
    nd2_hl2 = np.asarray(
        chain_hl.coord[(chain_hl.res_id == 2) & (chain_hl.atom_name == "ND2")][0],
        dtype=np.float64,
    )
    cg_hl2 = np.asarray(
        chain_hl.coord[(chain_hl.res_id == 2) & (chain_hl.atom_name == "CG")][0],
        dtype=np.float64,
    )
    nag_aa = _place_linked_nag("AA", 101, anchor_xyz=nd2_hl2, direction=nd2_hl2 - cg_hl2)
    hl3_cb = np.asarray(
        chain_hl.coord[(chain_hl.res_id == 3) & (chain_hl.atom_name == "CB")][0],
        dtype=np.float64,
    )
    ca_ion = struc.array(
        [
            struc.Atom(
                (hl3_cb + np.array([0.0, 0.0, -2.8], dtype=np.float64)).astype(np.float32),
                chain_id="A",
                res_id=401,
                ins_code="",
                res_name="CA",
                atom_name="CA",
                element="CA",
                hetero=True,
            )
        ]
    )

    cif_path = tmp_path / "hl_aa_glycan_ca.cif"
    cif_file = pdbx.CIFFile()
    pdbx.set_structure(cif_file, struc.concatenate([chain_hl, chain_a, ca_ion, nag_aa]))
    cif_file.write(cif_path)

    spec = ComplexSpec(
        structure_path=cif_path,
        paratope_chains=("HL",),
        antigen_chains=("A",),
        crop_mode="chains",
    )
    opt_dir = tmp_path / "opt_multichar_out"
    cfg = OptimizeConfig(
        allowed_amino_acids=("ALA", "VAL", "TYR"),
        rounds=2,
        beam_width=1,
        require_improvement=False,
        mode="fast",
        hetatm_policy=HetatmPolicy.PRESERVE,
        output_dir=opt_dir,
        phase2_config=Phase2Config(max_min_iter=5, seed=0),
        device="cpu",
    )

    # Spy on group_mutations_by_shell during check_optimize to confirm covalent_links wiring.
    seen_covalent_links: list[tuple[Any, ...]] = []
    orig_group = optimize_module.group_mutations_by_shell

    def _spy_group(*args: Any, **kwargs: Any) -> Any:
        seen_covalent_links.append(tuple(kwargs.get("covalent_links", ())))
        return orig_group(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(optimize_module, "group_mutations_by_shell", _spy_group)
        report = check_optimize(spec, cfg)

    assert "HL:2" not in report.designable_positions
    assert "HL:3" in report.designable_positions
    assert len(seen_covalent_links) == 1
    assert any(link.link_type == "glycosidic" for link in seen_covalent_links[0])

    result = optimize_interface(spec, cfg)
    assert result.halted_early is False
    assert len(result.history.rounds) == 2

    r1_cif = opt_dir / "round_1" / "lead_1.cif"
    r1_pdb = opt_dir / "round_1" / "lead_1.pdb"
    r2_cif = opt_dir / "round_2" / "lead_1.cif"
    r2_pdb = opt_dir / "round_2" / "lead_1.pdb"
    assert r1_cif.is_file() and not r1_pdb.exists()
    assert r2_cif.is_file() and not r2_pdb.exists()
    assert result.history.rounds[0].selected_leads[0].structure_path == r1_cif
    assert result.best_lead.structure_path == r2_cif

    reloaded_best = prepare_complex(
        ComplexSpec(
            structure_path=r2_cif,
            paratope_chains=("HL",),
            antigen_chains=("A",),
        ),
        hetatm_policy=HetatmPolicy.PRESERVE,
    )
    assert ResidueId("AA", 101) in reloaded_best.numbering_map
    assert reloaded_best.block_types[reloaded_best.numbering_map.to_index(ResidueId("AA", 101))] == "NAG"
    assert reloaded_best.block_types[reloaded_best.numbering_map.to_index(ResidueId("A", 401))] == "CA"
    assert any(link.link_type == "glycosidic" for link in reloaded_best.covalent_links)
    for mut in result.best_lead.cumulative_mutations.mutations:
        assert (
            reloaded_best.block_types[reloaded_best.numbering_map.to_index(mut.residue_id)]
            == mut.mut_block
        )

    # Part B: 1-character chains ("H", "A") with a 4-char ligand ("CYC6") must also auto-switch
    # lead export to .cif (not .pdb).
    base_arr = PDBFile.read(mini_interface_pdb).get_structure(model=1)
    angles = np.linspace(0.0, 2.0 * math.pi, 6, endpoint=False)
    center = np.array([-3.0, 5.0, 0.0], dtype=np.float64)
    cyc_atoms = [
        struc.Atom(
            center
            + np.array(
                [1.54 * math.cos(float(ang)), 1.54 * math.sin(float(ang)), 0.2 * (1 if i % 2 else -1)],
                dtype=np.float64,
            ),
            chain_id="A",
            res_id=402,
            ins_code="",
            res_name="CYC6",
            atom_name=f"C{i + 1}",
            element="C",
            hetero=True,
        )
        for i, ang in enumerate(angles)
    ]
    lig4_cif = tmp_path / "single_char_4char_lig.cif"
    lig4_file = pdbx.CIFFile()
    pdbx.set_structure(lig4_file, struc.concatenate([base_arr, struc.array(cyc_atoms)]))
    lig4_file.write(lig4_cif)

    lig4_out = tmp_path / "opt_4char_out"
    res_4char = optimize_interface(
        ComplexSpec(structure_path=lig4_cif, paratope_chains=("H",), antigen_chains=("A",)),
        OptimizeConfig(
            designable_positions=("H:3",),
            allowed_amino_acids=("ALA", "TRP"),
            rounds=1,
            beam_width=1,
            require_improvement=False,
            protocol="single_frame",
            hetatm_policy=HetatmPolicy.PRESERVE,
            output_dir=lig4_out,
            phase2_config=Phase2Config(max_min_iter=3, seed=0),
            device="cpu",
        ),
    )
    expected_4char_cif = lig4_out / "round_1" / "lead_1.cif"
    assert res_4char.best_lead.structure_path == expected_4char_cif
    assert expected_4char_cif.is_file()
    assert not (lig4_out / "round_1" / "lead_1.pdb").exists()
    reloaded_4char = prepare_complex(
        ComplexSpec(structure_path=expected_4char_cif, paratope_chains=("H",), antigen_chains=("A",)),
        hetatm_policy=HetatmPolicy.PRESERVE,
    )
    assert reloaded_4char.block_types[reloaded_4char.numbering_map.to_index(ResidueId("A", 402))] == "CYC6"
    assert reloaded_4char.block_types[reloaded_4char.numbering_map.to_index(ResidueId("H", 3))] == "TRP"



