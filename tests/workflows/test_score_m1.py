from __future__ import annotations

from pathlib import Path

import pytest
import torch

import boundry
import boundry.workflows.score as score_module
from boundry.core.errors import (
    InterfaceHetatmError,
    RuntimeEnvironmentError,
    ValidationError,
    WildTypeMismatchError,
)
from boundry.core.prep import prepare_complex
from boundry.core.types import (
    ComplexSpec,
    DdGResult,
    HetatmPolicy,
    Mutation,
    MutationSet,
    PreflightReport,
    ResidueId,
    parse_mutation_set,
)
from boundry.scoring.phase2 import Phase2Config, build_pose_stack_from_prepared


def test_public_reexports():
    expected_symbols = (
        "score_mutations",
        "check_mutations",
        "ComplexSpec",
        "Mutation",
        "MutationSet",
        "ResidueId",
        "HetatmPolicy",
        "Phase2Config",
        "DdGResult",
        "PreflightReport",
    )
    for name in expected_symbols:
        assert hasattr(boundry, name), f"Missing boundry.{name}"

    assert boundry.ComplexSpec is ComplexSpec
    assert boundry.Mutation is Mutation
    assert boundry.MutationSet is MutationSet
    assert boundry.ResidueId is ResidueId
    assert boundry.HetatmPolicy is HetatmPolicy
    assert boundry.Phase2Config is Phase2Config
    assert boundry.DdGResult is DdGResult
    assert boundry.PreflightReport is PreflightReport


def test_check_mutations_preflight_fast_cpu_validation(mini_interface_pdb: Path):
    spec = ComplexSpec(
        structure_path=mini_interface_pdb,
        paratope_chains=("H",),
        antigen_chains=("A",),
    )
    report = boundry.check_mutations(spec, ["H:A3C", "H:A3W", "H:A3Y"], device="cpu")
    assert isinstance(report, PreflightReport)
    assert report.structure_path == str(mini_interface_pdb)
    assert report.num_blocks == 16
    assert report.num_atoms > 0
    assert report.num_mutations == 3
    assert report.num_unique_shells == 1
    assert report.recommended_max_poses_per_batch >= 1
    assert report.warnings == ()


def test_check_mutations_does_not_invoke_tmol_and_counts_distinct_shells(
    mini_interface_pdb: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    import tmol

    def _forbid_tmol(*_args, **_kwargs):
        raise AssertionError("check_mutations must not instantiate tmol scoring or pose kernels.")

    monkeypatch.setattr(tmol, "beta2016_score_function", _forbid_tmol)
    monkeypatch.setattr(tmol, "pose_stack_from_atom_array", _forbid_tmol)

    spec = ComplexSpec(
        structure_path=mini_interface_pdb,
        paratope_chains=("H",),
        antigen_chains=("A",),
    )
    mut_sets = [
        "H:A3W",
        parse_mutation_set("A:A8Y"),
        MutationSet(
            mutations=(
                Mutation(residue_id=ResidueId("H", 3), wt_block="ALA", mut_block="TYR"),
            )
        ),
    ]
    report = boundry.check_mutations(spec, mut_sets, device="cpu")
    assert report.num_mutations == 3
    assert report.num_unique_shells == 2

    empty_report = boundry.check_mutations(spec, [], device="cpu")
    assert empty_report.num_mutations == 0
    assert empty_report.num_unique_shells == 0


def test_check_mutations_validation_and_hetatm_policies(
    mini_interface_pdb: Path,
    mini_interface_with_hetatm_pdb: Path,
):
    spec = ComplexSpec(
        structure_path=mini_interface_pdb,
        paratope_chains=("H",),
        antigen_chains=("A",),
    )
    with pytest.raises(WildTypeMismatchError):
        boundry.check_mutations(spec, ["H:W3A"], device="cpu")

    with pytest.raises(ValidationError):
        boundry.check_mutations(spec, ["invalid-syntax"], device="cpu")

    het_spec = ComplexSpec(
        structure_path=mini_interface_with_hetatm_pdb,
        paratope_chains=("H",),
        antigen_chains=("A",),
    )
    with pytest.raises(InterfaceHetatmError):
        boundry.check_mutations(het_spec, ["H:A3W"], hetatm_policy=HetatmPolicy.STRICT, device="cpu")

    preserved_report = boundry.check_mutations(
        het_spec,
        ["H:A3W"],
        hetatm_policy=HetatmPolicy.PRESERVE,
        device="cpu",
    )
    assert preserved_report.num_blocks == 17
    assert preserved_report.num_mutations == 1


def test_cuda_unavailable_raises_runtime_environment_error(
    mini_interface_pdb: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    spec = ComplexSpec(
        structure_path=mini_interface_pdb,
        paratope_chains=("H",),
        antigen_chains=("A",),
    )

    with pytest.raises(RuntimeEnvironmentError) as exc_preflight:
        boundry.check_mutations(spec, ["H:A3W"], device="cuda")
    assert exc_preflight.value.exit_code == 4

    with pytest.raises(RuntimeEnvironmentError) as exc_score:
        boundry.score_mutations(spec, ["H:A3W"], device="cuda")
    assert exc_score.value.exit_code == 4


def test_score_mutations_raises_runtime_error_when_cuda_requested_without_tmol_cuda(
    mini_interface_pdb: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    from boundry.core.runtime import RuntimeInfo

    monkeypatch.setattr(
        score_module,
        "detect_runtime",
        lambda _dev=None: RuntimeInfo(
            device=torch.device("cuda:0"),
            device_name="Mock NVIDIA GPU",
            vram_bytes=24 * 1024**3,
            sm_arch="sm_89",
            has_cuda=True,
            has_tmol=True,
            has_openmm=False,
            has_tmol_cuda=False,
        ),
    )
    spec = ComplexSpec(
        structure_path=mini_interface_pdb,
        paratope_chains=("H",),
        antigen_chains=("A",),
    )
    with pytest.raises(RuntimeEnvironmentError) as exc_info:
        boundry.score_mutations(spec, ["H:A3W"], device="cuda:0")
    assert exc_info.value.exit_code == 4
    assert "tmol[cu" in exc_info.value.hint


def test_score_mutations_end_to_end_single_frame_cpu(mini_interface_pdb: Path):
    spec = ComplexSpec(
        structure_path=mini_interface_pdb,
        paratope_chains=("H",),
        antigen_chains=("A",),
    )
    results = boundry.score_mutations(
        spec,
        ["H:A3A", "H:A3W"],
        protocol="single_frame",
        device="cpu",
    )
    assert len(results) == 2
    assert all(isinstance(r, DdGResult) for r in results)
    assert abs(results[0].ddg_raw) < 1e-4
    assert isinstance(results[1].ddg_stability_raw, float)
    assert len(results[0].per_frame_ddg) == 1
    assert len(results[1].per_frame_ddg) == 1


def test_score_mutations_with_explicit_two_frame_ensemble(mini_interface_pdb: Path):
    spec = ComplexSpec(
        structure_path=mini_interface_pdb,
        paratope_chains=("H",),
        antigen_chains=("A",),
    )
    prepared = prepare_complex(spec)
    base = torch.as_tensor(prepared.atom_array.coord, dtype=torch.float32)
    gen = torch.Generator(device="cpu").manual_seed(42)
    coords = torch.stack([base, base + 0.02 * torch.randn(base.shape, generator=gen)], dim=0)
    pose_stack = build_pose_stack_from_prepared(prepared, coords, torch.device("cpu"))

    results = boundry.score_mutations(
        spec,
        ["H:A3A", parse_mutation_set("H:A3Y")],
        ensemble_pose_stack=pose_stack,
        phase2_config=Phase2Config(max_min_iter=20),
        device="cpu",
    )
    assert len(results) == 2
    assert len(results[0].per_frame_ddg) == 2
    assert len(results[1].per_frame_ddg) == 2
    assert abs(results[0].ddg_raw) < 1e-4
    assert isinstance(results[1].ddg_stability_raw, float)


def test_score_mutations_hetatm_preserve_and_empty_mutations(
    mini_interface_pdb: Path,
    mini_interface_with_hetatm_pdb: Path,
):
    het_spec = ComplexSpec(
        structure_path=mini_interface_with_hetatm_pdb,
        paratope_chains=("H",),
        antigen_chains=("A",),
    )
    with pytest.raises(InterfaceHetatmError):
        boundry.score_mutations(het_spec, ["H:A3W"], hetatm_policy=HetatmPolicy.STRICT, device="cpu")

    results = boundry.score_mutations(
        het_spec,
        ["H:A3W"],
        protocol="single_frame",
        phase2_config=Phase2Config(max_min_iter=15),
        hetatm_policy=HetatmPolicy.PRESERVE,
        device="cpu",
    )
    assert len(results) == 1
    assert isinstance(results[0], DdGResult)
    assert "gen_torsions" in results[0].per_term_stability_deltas

    spec = ComplexSpec(
        structure_path=mini_interface_pdb,
        paratope_chains=("H",),
        antigen_chains=("A",),
    )
    assert boundry.score_mutations(spec, [], device="cpu") == []


def test_workflow_auto_device_and_error_handling(mini_interface_pdb: Path):
    spec = ComplexSpec(
        structure_path=mini_interface_pdb,
        paratope_chains=("H",),
        antigen_chains=("A",),
    )
    report = boundry.check_mutations(spec, ["H:A3W"])
    assert report.num_mutations == 1
    assert report.recommended_max_poses_per_batch >= 1

    with pytest.raises(ValidationError):
        boundry.check_mutations(spec, "H:A3W")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        boundry.check_mutations(spec, ["H:A3W"], device="mps")

    with pytest.raises(ValueError):
        boundry.check_mutations(spec, ["H:A3W"], shell_radius=0.0, device="cpu")

    with pytest.raises(TypeError):
        boundry.score_mutations(spec, ["H:A3W"], phase2_config="bad", device="cpu")  # type: ignore[arg-type]


def test_score_mutations_fast_fails_before_settle_on_invalid_or_disulfide_targets(
    mini_interface_pdb: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    def _forbid_settle(*_args, **_kwargs):
        raise AssertionError("_settle_initial_pose_stack must not run for invalid targets")

    monkeypatch.setattr(score_module, "_settle_initial_pose_stack", _forbid_settle)

    spec = ComplexSpec(
        structure_path=mini_interface_pdb,
        paratope_chains=("H",),
        antigen_chains=("A",),
    )
    for bad_mut in ("H:A3XYZ", "H:A3HOH", "H:A3AIB"):
        with pytest.raises(ValidationError) as exc_info:
            boundry.score_mutations(spec, [bad_mut], protocol="single_frame", device="cpu")
        assert exc_info.value.exit_code == 3

    dslf_pdb = tmp_path / "disulfide.pdb"
    dslf_pdb.write_text(
        """\
ATOM      1  N   CYS H   1       0.000   0.000   0.000  1.00  0.00           N  
ATOM      2  CA  CYS H   1       1.458   0.000   0.000  1.00  0.00           C  
ATOM      3  C   CYS H   1       2.009   1.420   0.000  1.00  0.00           C  
ATOM      4  O   CYS H   1       1.540   2.278  -0.748  1.00  0.00           O  
ATOM      5  CB  CYS H   1       1.980  -0.754  -1.207  1.00  0.00           C  
ATOM      6  SG  CYS H   1       1.800   0.000  -2.800  1.00  0.00           S  
ATOM      7  N   CYS A   1       1.800   3.000  -5.000  1.00  0.00           N  
ATOM      8  CA  CYS A   1       1.800   1.542  -5.000  1.00  0.00           C  
ATOM      9  C   CYS A   1       3.220   1.000  -5.000  1.00  0.00           C  
ATOM     10  O   CYS A   1       4.078   1.469  -4.252  1.00  0.00           O  
ATOM     11  CB  CYS A   1       1.800   0.754  -3.793  1.00  0.00           C  
ATOM     12  SG  CYS A   1       1.800   1.900  -2.200  1.00  0.00           S  
END
"""
    )
    dslf_spec = ComplexSpec(
        structure_path=dslf_pdb,
        paratope_chains=("H",),
        antigen_chains=("A",),
    )
    with pytest.raises(ValidationError) as dslf_exc:
        boundry.score_mutations(dslf_spec, ["H:C1W"], protocol="single_frame", device="cpu")
    assert dslf_exc.value.exit_code == 3
    assert "disulfide" in dslf_exc.value.message.lower()
