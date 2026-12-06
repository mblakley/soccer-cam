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

from collections.abc import Iterable, Sequence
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


# The ONNX Runtime builds on PyPI. They all install into one ``onnxruntime``
# folder, so with two installed the files of one overwrite the other's.
ONNXRUNTIME_BUILDS = (
    "onnxruntime",
    "onnxruntime-directml",
    "onnxruntime-gpu",
    "onnxruntime-openvino",
)


def installed_onnxruntime_builds() -> list[str]:
    """The ONNX Runtime builds installed in this environment (package metadata; a
    frozen bundle without it gives an empty list)."""
    import importlib.metadata  # noqa: PLC0415

    names = set()
    for dist in importlib.metadata.distributions():
        name = (dist.metadata["Name"] or "").lower().replace("_", "-")
        if name in ONNXRUNTIME_BUILDS:
            names.add(name)
    return sorted(names)


def check_one_onnxruntime_build(builds: Sequence[str] | None = None) -> None:
    """Refuse an environment holding two ONNX Runtime builds (for example
    ``pip install ".[cuda,directml]"``): the shared folder is a mix of both, so
    which providers load is undefined."""
    found = installed_onnxruntime_builds() if builds is None else list(builds)
    if len(found) > 1:
        raise RuntimeError(
            f"two ONNX Runtime builds are installed ({', '.join(found)}); they share "
            "one folder and break each other. Keep one: uninstall all of them, then "
            "install the one you need (uv sync does this; see docs/DEVELOPMENT.md)"
        )


_checked_builds = False


def session_providers(
    available: Iterable[str], use_gpu: bool = True
) -> list[ProviderEntry]:
    """The provider list for ``InferenceSession``: one GPU provider (DirectML with
    :data:`DML_OPTIONS`), then the CPU. Refuses an environment with two ONNX
    Runtime builds (checked once per process)."""
    global _checked_builds
    if not _checked_builds:
        check_one_onnxruntime_build()
        _checked_builds = True
    gpu: list[ProviderEntry] = [
        (p, dict(DML_OPTIONS)) if p == DML_PROVIDER else p
        for p in (gpu_providers(available) if use_gpu else [])
    ]
    return [*gpu, CPU_PROVIDER]


ONNX_RUNTIME_MISSING = (
    "ONNX Runtime is not installed, so the detection models cannot run. On Windows "
    "it is not a base dependency (its DirectML and CUDA builds cannot be installed "
    "together): install soccer-cam[directml] (any DirectX 12 GPU) or "
    "soccer-cam[cuda] (NVIDIA, for the training tools). With uv, `uv sync` installs "
    "the DirectML build."
)


class OnnxRuntimeMissing(RuntimeError):
    """No ONNX Runtime build is installed."""


class _MissingOnnxRuntime:
    """Stands in for ``onnxruntime`` when no build is installed: the app still
    starts, and the first use (making a session, listing providers) raises
    :class:`OnnxRuntimeMissing` naming the fix, never a silent CPU fallback."""

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        raise OnnxRuntimeMissing(ONNX_RUNTIME_MISSING)


def import_onnxruntime() -> Any:
    """``onnxruntime``, or a stand-in that raises :class:`OnnxRuntimeMissing` on
    first use when no build is installed."""
    try:
        import onnxruntime  # noqa: PLC0415
    except ImportError:
        return _MissingOnnxRuntime()
    return onnxruntime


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


# A GPU run with more than this share of its compute nodes on the CPU is reported
# as a fallback, for every model. A node-count heuristic, not a measure of time
# or work: on the CPU only compute operators count (shape and copy nodes are left
# out), and every node on a GPU provider counts, as one, since providers fuse
# whole partitions into one node. So a model whose few CPU nodes do most of the
# work beside a GPU node can pass, and a few small CPU nodes beside one large
# fused GPU partition can be flagged. It catches the case it is for: a GPU
# provider that is registered but runs nothing, or almost nothing.
MAX_CPU_COMPUTE_SHARE = 0.5


def active_providers(session: Any) -> list[str]:
    """``session.get_providers()``, never raising. After a GPU failure ONNX
    Runtime clears the session's providers before it rebuilds it on the CPU; if
    that rebuild fails too, ``get_providers()`` returns ``None``. That reads as
    no provider (a fallback), so the caller's own error is not hidden."""
    try:
        return list(session.get_providers() or ())
    except Exception:  # noqa: BLE001 - a broken session has no providers
        return []


def nodes_on_cpu(placement: dict | None, requested: Sequence[str]) -> bool:
    """Whether a GPU provider stayed registered while the nodes ran on the CPU:
    no node on a requested GPU provider, or most compute nodes on the CPU.
    ``placement`` is ``ball_detector.node_placement``'s reading of the first
    inference (``None``: not checked)."""
    return (
        placement is not None
        and bool(requested)
        and (
            not any(placement["nodes"].get(p) for p in requested)
            or placement["cpu_compute_share"] > MAX_CPU_COMPUTE_SHARE
        )
    )


def session_status(
    model: str,
    session: Any,
    available: Sequence[str],
    use_gpu: bool = True,
    reset_during_run: bool = False,
    placement: dict | None = None,
) -> dict:
    """Where ``session`` runs, as recorded for the dashboard and the step output:
    ``{"model", "providers", "requested_gpu", "gpu_fallback"}``, plus ``"warning"``
    and ``"cause"`` when a GPU was wanted and the session is on the CPU, and
    ``"placement"`` when given.

    ``reset_during_run``: the session started on the GPU and ONNX Runtime moved it
    to the CPU after a failed run (its Python ``run`` does that without raising).
    ``placement``: which provider ran each node of the first inference; a GPU
    provider that is registered but ran little of the compute is a fallback too.

    ``cause`` says which: ``no_gpu_runtime`` (the build has no GPU provider),
    ``not_started`` (the GPU provider did not start), ``reset_during_run``, or
    ``nodes_on_cpu``.
    """
    requested = gpu_providers(available) if use_gpu else []
    active = active_providers(session)
    note = fallback_note(model, session, available, use_gpu)
    cause = None
    if note:
        cause = "no_gpu_runtime" if not requested else "not_started"
    if note and reset_during_run:
        cause = "reset_during_run"
        note = (
            f"{model}: {', '.join(requested)} failed during inference and ONNX Runtime "
            f"moved the session to {', '.join(active)}"
        )
    if note is None and nodes_on_cpu(placement, requested):
        assert placement is not None
        cause = "nodes_on_cpu"
        note = (
            f"{model}: {', '.join(requested)} is registered, but "
            f"{placement['cpu_compute_share']:.0%} of the compute ran on the CPU "
            f"(nodes by provider: {placement['nodes']})"
        )
    status: dict = {
        "model": model,
        "providers": active,
        "requested_gpu": requested,
        "gpu_fallback": note is not None,
    }
    if note:
        status["warning"] = note
        status["cause"] = cause
    if placement is not None:
        status["placement"] = placement
    return status


def fallback_note(
    model: str, session: Any, available: Sequence[str], use_gpu: bool = True
) -> str | None:
    """Why ``session`` runs on the CPU although a GPU was wanted, or ``None``.

    For the models without ball detection's full report (field outline, phase):
    the caller logs it as a warning.
    """
    if not use_gpu:
        return None
    active = active_providers(session)
    wanted = gpu_providers(available)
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
