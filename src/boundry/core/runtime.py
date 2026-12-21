"""Runtime environment detection and VRAM-bounded PoseStack batch sizing."""

from __future__ import annotations

import importlib.util
import platform
from dataclasses import dataclass
from typing import Any

import torch

# Empirical GPU memory budget covering PoseStack coordinates, packer rotamer
# tables, and L-BFGS workspace tensors across Phase-2 execution. The cubic term
# captures super-linear neighbor/rotamer pair table growth on giant (>1,000 aa)
# multi-chain trimers while keeping ~480-residue complexes in the 128-1152 range.
_BYTES_PER_ATOM_BUDGET = 8_192
_BYTES_PER_ATOM_CUBIC_BUDGET = 1.3e-4
_CPU_ATOM_BUDGET = 120_000
_MIN_GPU_BATCH = 1
_MAX_GPU_BATCH = 4096
_MAX_CPU_BATCH = 32


@dataclass(frozen=True)
class RuntimeInfo:
    """Detected compute device and optional dependency capabilities."""

    device: torch.device
    device_name: str
    vram_bytes: int | None
    sm_arch: str | None
    has_cuda: bool
    has_tmol: bool
    has_openmm: bool
    has_tmol_cuda: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "device": str(self.device),
            "device_name": self.device_name,
            "vram_bytes": self.vram_bytes,
            "sm_arch": self.sm_arch,
            "has_cuda": self.has_cuda,
            "has_tmol": self.has_tmol,
            "has_openmm": self.has_openmm,
            "has_tmol_cuda": self.has_tmol_cuda,
        }


def _probe_tmol_cuda(has_tmol: bool) -> bool:
    if not has_tmol:
        return False
    try:
        import tmol

        return bool(tmol.has_cuda())
    except Exception:  # noqa: BLE001
        return False


def detect_runtime(device: str | torch.device | None = None) -> RuntimeInfo:
    """Inspect compute device capabilities and available molecular backends."""
    cuda_available = torch.cuda.is_available()
    has_tmol = importlib.util.find_spec("tmol") is not None
    has_tmol_cuda = _probe_tmol_cuda(has_tmol)
    has_openmm = importlib.util.find_spec("openmm") is not None

    if device is None:
        dev = torch.device("cuda:0") if cuda_available else torch.device("cpu")
    else:
        dev = torch.device(device) if isinstance(device, str) else device

    if dev.type == "cuda":
        if not cuda_available:
            raise RuntimeError(
                f"CUDA device '{dev}' requested, but CUDA is not available in this environment."
            )
        device_count = int(torch.cuda.device_count())
        index = dev.index if dev.index is not None else int(torch.cuda.current_device())
        if index < 0 or index >= device_count:
            raise RuntimeError(
                f"CUDA device index {index} is out of range for {device_count} available CUDA device(s)."
            )
        dev = torch.device("cuda", index)
        props = torch.cuda.get_device_properties(dev)
        return RuntimeInfo(
            device=dev,
            device_name=str(props.name),
            vram_bytes=int(props.total_memory),
            sm_arch=f"sm_{props.major}{props.minor}",
            has_cuda=True,
            has_tmol=has_tmol,
            has_openmm=has_openmm,
            has_tmol_cuda=has_tmol_cuda,
        )

    if dev.type == "cpu":
        cpu_name = platform.processor() or platform.machine() or "cpu"
        return RuntimeInfo(
            device=torch.device("cpu"),
            device_name=cpu_name,
            vram_bytes=None,
            sm_arch=None,
            has_cuda=False,
            has_tmol=has_tmol,
            has_openmm=has_openmm,
            has_tmol_cuda=has_tmol_cuda,
        )

    raise ValueError(f"Unsupported device type '{dev.type}'; expected 'cpu' or 'cuda'.")


def recommend_max_poses_per_batch(
    n_atoms: int,
    vram_bytes: int | None,
    safety_fraction: float = 0.65,
) -> int:
    """Recommend max PoseStack poses per batch from atom count and GPU VRAM."""
    if n_atoms <= 0:
        raise ValueError(f"n_atoms must be positive, got {n_atoms}.")
    if not (0.0 < safety_fraction <= 1.0):
        raise ValueError(
            f"safety_fraction must be in (0.0, 1.0], got {safety_fraction}."
        )

    if vram_bytes is None:
        return max(1, min(_MAX_CPU_BATCH, _CPU_ATOM_BUDGET // n_atoms))

    if vram_bytes <= 0:
        raise ValueError(
            f"vram_bytes must be positive when provided, got {vram_bytes}."
        )

    bytes_per_pose = (
        n_atoms * _BYTES_PER_ATOM_BUDGET
        + (n_atoms**3) * _BYTES_PER_ATOM_CUBIC_BUDGET
    )
    raw_poses = int((vram_bytes * safety_fraction) / bytes_per_pose)
    return max(_MIN_GPU_BATCH, min(_MAX_GPU_BATCH, raw_poses))
