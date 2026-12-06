"""Which ONNX Runtime execution providers a model session asks for.

One list for every model the product runs (ball, field outline, phase/person), so
a GPU provider the installed runtime offers is used everywhere or nowhere.

- **Windows** ships onnxruntime-directml: DirectML runs on any DirectX 12 GPU
  (NVIDIA, AMD, Intel, Qualcomm).
- **Linux / Docker** ships onnxruntime-gpu: CUDA on an NVIDIA GPU, else the CPU.

CUDA is listed first so that a runtime offering both (an onnxruntime-gpu dev
environment, or a future CUDA add-on for NVIDIA PCs) prefers it. Only providers the
installed runtime reports as available are requested; the CPU always comes last.
Whether a requested GPU provider actually ran is a separate question, answered by
``ball_detector.execution_status``.
"""

from __future__ import annotations

from collections.abc import Iterable

CPU_PROVIDER = "CPUExecutionProvider"
GPU_PROVIDERS = ("CUDAExecutionProvider", "DmlExecutionProvider")


def gpu_providers(available: Iterable[str]) -> list[str]:
    """The GPU providers from ``available``, preferred first."""
    offered = set(available)
    return [p for p in GPU_PROVIDERS if p in offered]


def session_providers(available: Iterable[str], use_gpu: bool = True) -> list[str]:
    """The provider list for ``InferenceSession``: available GPU providers, then CPU."""
    return [*(gpu_providers(available) if use_gpu else []), CPU_PROVIDER]
