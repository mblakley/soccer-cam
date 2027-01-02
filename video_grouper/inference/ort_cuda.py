"""Open ONNX Runtime sessions: CUDA library discovery first, DirectML sessions run
one at a time, and Intel and AMD GPU providers only where their device exists."""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from collections.abc import Callable, Sequence
from functools import cache
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_CUDA_PROVIDER = "CUDAExecutionProvider"
_DML_PROVIDER = "DmlExecutionProvider"
_MIGRAPHX_PROVIDER = "MIGraphXExecutionProvider"
_OPENVINO_PROVIDER = "OpenVINOExecutionProvider"
# Every GPU provider a session may ask for, in order of preference. A build of
# ONNX Runtime offers one of them at most.
GPU_PROVIDERS = (_CUDA_PROVIDER, _DML_PROVIDER, _MIGRAPHX_PROVIDER, _OPENVINO_PROVIDER)
# OpenVINO runs on the CPU unless told otherwise, and at half precision on a GPU.
_OPENVINO_OPTIONS = {"device_type": "GPU", "precision": "ACCURACY"}
_INTEL_VENDOR = "0x8086"
_AMD_COMPUTE_DEVICE = Path("/dev/kfd")
_DRM_DEVICES = Path("/dev/dri")
_DRM_CLASS = Path("/sys/class/drm")
# DirectML failed with "DmlFusedNode ... 80004005" when two sessions ran at once
# on two threads (EXP-DEV-11). Every DirectML run in the process takes this lock,
# whichever session, step or job it belongs to.
_dml_lock = threading.Lock()
_preload_lock = threading.Lock()
_RUNTIME_HINT = (
    "Check that this Python environment supplies the CUDA and cuDNN versions "
    "required by its onnxruntime-gpu build, for example through a compatible "
    "CUDA-enabled PyTorch wheel, and that those libraries support the GPU."
)


@cache
def _preload_once(preload: Callable[[], None]) -> None:
    try:
        # The default search includes compatible DLLs bundled in the current
        # environment, such as torch/lib, and leaves PATH untouched.
        preload()
    except (ImportError, OSError, RuntimeError) as exc:
        logger.warning(
            "Could not preload Windows CUDA libraries: %s. %s", exc, _RUNTIME_HINT
        )


def gpu_providers(ort: Any) -> list[str]:
    """The GPU providers the installed ONNX Runtime offers, preferred first."""
    available = set(ort.get_available_providers())
    return [p for p in GPU_PROVIDERS if p in available]


def _intel_gpu_present() -> bool:
    """Whether an Intel graphics device is passed into this Linux system."""
    for node in _DRM_DEVICES.glob("renderD*"):
        try:
            vendor = (_DRM_CLASS / node.name / "device" / "vendor").read_text()
        except OSError:
            continue
        if vendor.strip() == _INTEL_VENDOR:
            return True
    return False


def _missing_device(provider: str) -> str | None:
    """What ``provider`` needs and cannot see here, or None when it may be tried."""
    if not sys.platform.startswith("linux"):
        return None
    if provider == _MIGRAPHX_PROVIDER and not _AMD_COMPUTE_DEVICE.exists():
        return f"no AMD compute device ({_AMD_COMPUTE_DEVICE.as_posix()})"
    if provider == _OPENVINO_PROVIDER and not _intel_gpu_present():
        return f"no Intel graphics device ({_DRM_DEVICES.as_posix()})"
    return None


def _usable(providers: Sequence[Any]) -> list[Any]:
    """``providers`` without those whose device is not there."""
    kept = []
    for provider in providers:
        name = provider if isinstance(provider, str) else provider[0]
        missing = _missing_device(name)
        if missing:
            logger.warning("Not using %s: %s", name, missing)
            continue
        kept.append(provider)
    return kept


def open_openvino_on_cpu(ort: Any, model: str) -> Any:
    """A session on OpenVINO's CPU device, for the image check: it shows that
    OpenVINO runs where there is no Intel GPU."""
    options = {**_OPENVINO_OPTIONS, "device_type": "CPU"}
    providers = [(_OPENVINO_PROVIDER, options), "CPUExecutionProvider"]
    return ort.InferenceSession(model, providers=providers)


def create_ort_session(
    ort: Any,
    model: str | bytes,
    *,
    providers: Sequence[str | tuple[str, dict[str, str]]],
    **kwargs: Any,
) -> Any:
    """Open a session with the caller's provider order and fallback behavior."""
    windows_cuda = (
        sys.platform == "win32"
        and any(
            (provider if isinstance(provider, str) else provider[0]) == _CUDA_PROVIDER
            for provider in providers
        )
        and _CUDA_PROVIDER in ort.get_available_providers()
    )
    started = time.monotonic()
    if windows_cuda:
        preload = getattr(ort, "preload_dlls", None)
        if preload is not None:
            # Concurrent first sessions must all wait for library discovery.
            with _preload_lock:
                _preload_once(preload)

    providers = [_with_directml_device(p) for p in _usable(providers)]
    libraries_ready = time.monotonic()
    session = ort.InferenceSession(model, providers=providers, **kwargs)
    logger.info(
        "Opened model %s in %.1fs (graphics libraries %.1fs), running on %s",
        # A licensed model is opened from memory; its step logs the name.
        f"from memory ({len(model) / 1e6:.1f} MB)"
        if isinstance(model, bytes)
        else os.path.basename(model),
        time.monotonic() - started,
        libraries_ready - started,
        ", ".join(_providers(session)) or "unknown",
    )
    if windows_cuda and _CUDA_PROVIDER not in session.get_providers():
        logger.warning(
            "ONNX Runtime could not activate Windows CUDA. %s", _RUNTIME_HINT
        )
    if _DML_PROVIDER in _providers(session):
        return OneAtATime(session)
    return session


def _with_directml_device(provider: Any) -> Any:
    """DirectML on the stronger graphics chip (see ``runtime_select``), and
    OpenVINO on the GPU."""
    if provider == _OPENVINO_PROVIDER:
        return (_OPENVINO_PROVIDER, dict(_OPENVINO_OPTIONS))
    if provider != _DML_PROVIDER:
        return provider
    from video_grouper.inference.runtime_select import directml_device

    device = directml_device()
    if device == 0:  # DirectML's own default
        return provider
    return (_DML_PROVIDER, {"device_id": str(device)})


def _providers(session: Any) -> list[str]:
    try:
        return list(session.get_providers())
    except (AttributeError, TypeError):  # a stand-in without a provider list
        return []


class OneAtATime:
    """A session whose runs never overlap with another DirectML run.

    Everything other than running is passed through to the wrapped session."""

    def __init__(self, session: Any):
        self._session = session

    def run(self, *args: Any, **kwargs: Any) -> Any:
        with _dml_lock:
            return self._session.run(*args, **kwargs)

    def run_with_iobinding(self, *args: Any, **kwargs: Any) -> Any:
        with _dml_lock:
            return self._session.run_with_iobinding(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") or name == "_session":
            raise AttributeError(name)
        return getattr(self._session, name)
