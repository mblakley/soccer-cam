"""Use ONNX Runtime's Windows CUDA library discovery before opening a session."""

from __future__ import annotations

import logging
import sys
import threading
from collections.abc import Callable, Sequence
from functools import cache
from typing import Any

logger = logging.getLogger(__name__)

_CUDA_PROVIDER = "CUDAExecutionProvider"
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
    if windows_cuda:
        preload = getattr(ort, "preload_dlls", None)
        if preload is not None:
            # Concurrent first sessions must all wait for library discovery.
            with _preload_lock:
                _preload_once(preload)

    session = ort.InferenceSession(model, providers=providers, **kwargs)
    if windows_cuda and _CUDA_PROVIDER not in session.get_providers():
        logger.warning(
            "ONNX Runtime could not activate Windows CUDA. %s", _RUNTIME_HINT
        )
    return session
