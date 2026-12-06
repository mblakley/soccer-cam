"""Which ONNX Runtime execution providers a model session asks for.

One list for every model the product runs (ball, field outline, phase/person), so
a GPU provider the installed runtime offers is used everywhere or nowhere.

- **Windows** ships onnxruntime-directml: DirectML runs on any DirectX 12 GPU
  (NVIDIA, AMD, Intel, Qualcomm).
- **Linux / Docker** ships onnxruntime-gpu: CUDA on an NVIDIA GPU, else the CPU.

A session asks for ONE GPU provider, then the CPU: ONNX Runtime refuses a session
that combines DirectML with another GPU provider ("DML EP can only be used with CPU
EPs"), and its Python API then retries on the CPU alone. Where a runtime offers both
(a future CUDA add-on for NVIDIA PCs), CUDA is preferred. Only providers the
installed runtime reports as available are requested. Whether the requested GPU
provider actually ran is a separate question, answered by
``ball_detector.execution_status``.
"""

from __future__ import annotations

from collections.abc import Iterable

CPU_PROVIDER = "CPUExecutionProvider"
GPU_PROVIDERS = ("CUDAExecutionProvider", "DmlExecutionProvider")


def gpu_providers(available: Iterable[str]) -> list[str]:
    """The GPU provider a session asks for, as a list: the preferred one available,
    or empty when the runtime offers none."""
    offered = set(available)
    return [p for p in GPU_PROVIDERS if p in offered][:1]


def session_providers(available: Iterable[str], use_gpu: bool = True) -> list[str]:
    """The provider list for ``InferenceSession``: one GPU provider, then the CPU."""
    return [*(gpu_providers(available) if use_gpu else []), CPU_PROVIDER]
