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

import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

CPU_PROVIDER = "CPUExecutionProvider"
DML_PROVIDER = "DmlExecutionProvider"
GPU_PROVIDERS = ("CUDAExecutionProvider", DML_PROVIDER)
# DirectML otherwise takes the first adapter Windows lists, which on a laptop with
# both an integrated and a discrete GPU is usually the integrated one. These ask
# for the highest-performance hardware GPU instead (never a software adapter).
DML_OPTIONS = {"performance_preference": "high_performance", "device_filter": "gpu"}

# An entry of ``InferenceSession(providers=...)``: a name, or (name, options).
ProviderEntry = str | tuple[str, dict[str, str]]


def gpu_providers(available: Iterable[str]) -> list[str]:
    """The GPU provider a session asks for, as a list: the preferred one available,
    or empty when the runtime offers none."""
    offered = set(available)
    return [p for p in GPU_PROVIDERS if p in offered][:1]


def session_providers(
    available: Iterable[str], use_gpu: bool = True
) -> list[ProviderEntry]:
    """The provider list for ``InferenceSession``: one GPU provider (DirectML with
    :data:`DML_OPTIONS`), then the CPU."""
    gpu: list[ProviderEntry] = [
        (p, dict(DML_OPTIONS)) if p == DML_PROVIDER else p
        for p in (gpu_providers(available) if use_gpu else [])
    ]
    return [*gpu, CPU_PROVIDER]


def provider_name(entry: ProviderEntry) -> str:
    """The provider name of a :func:`session_providers` entry."""
    return entry if isinstance(entry, str) else entry[0]


def runtime_report() -> dict:
    """What the installed ONNX Runtime offers, for the bundle check in CI (run
    inside the frozen service, ``SoccerCamService.exe --onnx-runtime-report``):
    its version, its providers, and on Windows whether ``DirectML.dll`` beside it
    loads."""
    import ctypes  # noqa: PLC0415
    import os  # noqa: PLC0415
    import sys  # noqa: PLC0415

    import onnxruntime as ort  # noqa: PLC0415

    capi = os.path.join(os.path.dirname(ort.__file__), "capi")
    report: dict = {
        "version": ort.__version__,
        "providers": list(ort.get_available_providers()),
        "capi": capi,
    }
    if sys.platform == "win32":
        dll = os.path.join(capi, "DirectML.dll")
        try:
            ctypes.WinDLL(dll)
            report["directml_dll"] = "loaded"
        except OSError as e:
            report["directml_dll"] = f"failed: {e}"
    return report


def session_status(
    model: str,
    session: Any,
    available: Sequence[str],
    use_gpu: bool = True,
    reset_during_run: bool = False,
) -> dict:
    """Where ``session`` runs, as recorded for the dashboard and the step output:
    ``{"model", "providers", "requested_gpu", "gpu_fallback"}``, plus ``"warning"``
    when a GPU was wanted and the session is on the CPU.

    ``reset_during_run``: the session started on the GPU and ONNX Runtime moved it
    to the CPU after a failed run (its Python ``run`` does that without raising).
    """
    requested = gpu_providers(available) if use_gpu else []
    active = list(session.get_providers())
    note = fallback_note(model, session, available, use_gpu)
    if note and reset_during_run:
        note = (
            f"{model}: {', '.join(requested)} failed during inference and ONNX Runtime "
            f"moved the session to {', '.join(active)}"
        )
    status: dict = {
        "model": model,
        "providers": active,
        "requested_gpu": requested,
        "gpu_fallback": note is not None,
    }
    if note:
        status["warning"] = note
    return status


def nvidia_gpu_visible() -> bool:
    """Whether an NVIDIA GPU is exposed to this machine or container: the driver's
    device node, or its GPU list (what ``docker run --gpus all`` mounts in)."""
    gpus = Path("/proc/driver/nvidia/gpus")
    return Path("/dev/nvidia0").exists() or (gpus.is_dir() and any(gpus.iterdir()))


CPU_IMAGE_ON_NVIDIA = (
    "An NVIDIA GPU is available, but this is the CPU-only build of soccer-cam (the "
    "default Docker image). Switch to the CUDA image (soccer-cam:latest-cuda) and "
    "recreate the container."
)


def fallback_note(
    model: str, session: Any, available: Sequence[str], use_gpu: bool = True
) -> str | None:
    """Why ``session`` runs on the CPU although a GPU was wanted, or ``None``.

    For the models without ball detection's full report (field outline, phase).
    A runtime with no GPU provider is a fallback on Windows (the Windows build
    always has DirectML). On Linux it is the CPU image, a choice, unless an NVIDIA
    GPU is exposed to it (the same rule as ``ball_detector.execution_status``).
    """
    if not use_gpu:
        return None
    active = list(session.get_providers())
    wanted = gpu_providers(available)
    if not wanted and sys.platform == "linux":
        if not nvidia_gpu_visible():
            return None
        return f"{model}: {CPU_IMAGE_ON_NVIDIA}"
    if not wanted:
        return (
            f"{model}: wanted a GPU, but the installed ONNX Runtime build has no GPU "
            f"provider; running on {', '.join(active)}"
        )
    if not any(p in active for p in wanted):
        return (
            f"{model}: asked for {', '.join(wanted)} but is running on "
            f"{', '.join(active)}; the GPU provider could not start"
        )
    return None
