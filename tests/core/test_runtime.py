import json
from types import SimpleNamespace

import pytest
import torch

from boundry.core.runtime import (
    RuntimeInfo,
    detect_runtime,
    recommend_max_poses_per_batch,
)


def test_detect_runtime_cpu_explicit():
    info = detect_runtime("cpu")
    assert isinstance(info, RuntimeInfo)
    assert info.device == torch.device("cpu")
    assert info.has_cuda is False
    assert info.vram_bytes is None
    assert info.sm_arch is None
    assert isinstance(info.has_tmol, bool)
    assert isinstance(info.has_openmm, bool)


def test_recommend_max_poses_scales_monotonically_across_gpu_tiers():
    n_atoms = 7_500  # ~480-residue Fv + antigen complex
    cpu_batch = recommend_max_poses_per_batch(n_atoms, vram_bytes=None)
    gpu_24g = recommend_max_poses_per_batch(n_atoms, vram_bytes=24 * 1024**3)
    gpu_48g = recommend_max_poses_per_batch(n_atoms, vram_bytes=48 * 1024**3)
    gpu_80g = recommend_max_poses_per_batch(n_atoms, vram_bytes=80 * 1024**3)
    gpu_192g = recommend_max_poses_per_batch(n_atoms, vram_bytes=192 * 1024**3)
    assert 1 <= cpu_batch <= 32
    assert 64 <= gpu_24g < gpu_48g < gpu_80g < gpu_192g
    assert gpu_192g >= 1024


def test_runtime_info_to_dict_serializes_device_as_str():
    info = detect_runtime(torch.device("cpu"))
    payload = info.to_dict()
    assert payload["device"] == "cpu"
    assert isinstance(payload["device"], str)
    assert payload["vram_bytes"] is None
    assert payload["sm_arch"] is None
    assert payload["has_cuda"] is False
    # Must round-trip cleanly through json.dumps without TypeError
    roundtripped = json.loads(json.dumps(payload))
    assert roundtripped == payload


def test_detect_runtime_auto_cpu_when_cuda_unavailable(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    info = detect_runtime()
    assert info.device == torch.device("cpu")
    assert info.has_cuda is False
    assert info.vram_bytes is None
    assert info.sm_arch is None
    assert len(info.device_name) > 0


def test_detect_runtime_cuda_requested_when_unavailable_raises(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        detect_runtime("cuda:0")


@pytest.mark.parametrize(
    ("major", "minor", "expected_arch"),
    [
        (8, 0, "sm_80"),
        (8, 9, "sm_89"),
        (10, 0, "sm_100"),
    ],
)
def test_detect_runtime_cuda_mocked(monkeypatch, major, minor, expected_arch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda dev: SimpleNamespace(
            name="Mock NVIDIA GPU",
            total_memory=80 * 1024**3,
            major=major,
            minor=minor,
        ),
    )

    info = detect_runtime("cuda")
    assert info.device == torch.device("cuda:0")
    assert info.device_name == "Mock NVIDIA GPU"
    assert info.vram_bytes == 80 * 1024**3
    assert info.sm_arch == expected_arch
    assert info.has_cuda is True
    assert info.to_dict()["device"] == "cuda:0"


def test_detect_runtime_reports_has_tmol_cuda_and_rejects_out_of_range_cuda_index(
    monkeypatch,
):
    import tmol

    cpu_info = detect_runtime("cpu")
    cpu_dict = cpu_info.to_dict()
    assert "has_tmol_cuda" in cpu_dict
    assert isinstance(cpu_dict["has_tmol_cuda"], bool)
    assert cpu_info.has_tmol_cuda == bool(tmol.has_cuda())

    monkeypatch.setattr(tmol, "has_cuda", lambda: False)
    assert detect_runtime("cpu").has_tmol_cuda is False

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda dev: SimpleNamespace(
            name="Mock NVIDIA GPU",
            total_memory=24 * 1024**3,
            major=8,
            minor=9,
        ),
    )
    monkeypatch.setattr(tmol, "has_cuda", lambda: True)
    cuda_info = detect_runtime("cuda:0")
    assert cuda_info.has_tmol_cuda is True
    assert cuda_info.to_dict()["has_tmol_cuda"] is True

    with pytest.raises(RuntimeError, match="out of range"):
        detect_runtime("cuda:3")


def test_detect_runtime_handles_tmol_extension_load_exception(monkeypatch):
    import tmol
    from tmol._cpp_lib import TmolExtensionIncompatibleError

    def _raise_incompatible():
        raise TmolExtensionIncompatibleError("tmol_ops_cu12 incompatible with CUDA 13")

    monkeypatch.setattr(tmol, "has_cuda", _raise_incompatible)

    cpu_info = detect_runtime("cpu")
    assert cpu_info.has_tmol is True
    assert cpu_info.has_tmol_cuda is False

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda dev: SimpleNamespace(
            name="Mock NVIDIA GPU",
            total_memory=24 * 1024**3,
            major=8,
            minor=9,
        ),
    )
    cuda_info = detect_runtime("cuda:0")
    assert cuda_info.has_tmol is True
    assert cuda_info.has_tmol_cuda is False


def test_recommend_max_poses_clamps_and_validates():
    assert recommend_max_poses_per_batch(1_000_000, vram_bytes=8 * 1024**3) == 1
    assert recommend_max_poses_per_batch(100, vram_bytes=192 * 1024**3) == 4096

    with pytest.raises(ValueError, match="n_atoms"):
        recommend_max_poses_per_batch(0, vram_bytes=24 * 1024**3)
    with pytest.raises(ValueError, match="safety_fraction"):
        recommend_max_poses_per_batch(
            7_500, vram_bytes=24 * 1024**3, safety_fraction=0.0
        )
    with pytest.raises(ValueError, match="safety_fraction"):
        recommend_max_poses_per_batch(
            7_500, vram_bytes=24 * 1024**3, safety_fraction=1.5
        )
    with pytest.raises(ValueError, match="vram_bytes"):
        recommend_max_poses_per_batch(7_500, vram_bytes=0)


def test_recommend_max_poses_giant_trimer_superlinear_scaling():
    n_atoms_trimer = 30_000  # ~1,850-residue all-atom viral homotrimer PoseStack
    gpu_24g = recommend_max_poses_per_batch(n_atoms_trimer, vram_bytes=24 * 1024**3)
    gpu_48g = recommend_max_poses_per_batch(n_atoms_trimer, vram_bytes=48 * 1024**3)
    gpu_80g = recommend_max_poses_per_batch(n_atoms_trimer, vram_bytes=80 * 1024**3)
    gpu_192g = recommend_max_poses_per_batch(n_atoms_trimer, vram_bytes=192 * 1024**3)
    assert 1 <= gpu_24g <= 10
    assert 1 <= gpu_48g <= 10
    assert gpu_24g < gpu_48g < gpu_80g < gpu_192g <= 40
