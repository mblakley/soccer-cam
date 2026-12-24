"""Open ONNX Runtime sessions: CUDA library discovery first, and DirectML
sessions run one at a time."""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from collections.abc import Callable, Sequence
from functools import cache
from typing import Any

logger = logging.getLogger(__name__)

_CUDA_PROVIDER = "CUDAExecutionProvider"
_DML_PROVIDER = "DmlExecutionProvider"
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

    providers = [_with_directml_device(p) for p in providers]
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
    """DirectML on the stronger graphics chip (see ``runtime_select``)."""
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
