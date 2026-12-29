"""Open ONNX Runtime sessions: CUDA library discovery first, DirectML sessions run
one at a time, and Core ML sessions are checked against the CPU."""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import platform
import shutil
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
_COREML_PROVIDER = "CoreMLExecutionProvider"
# Core ML's older model format, ONNX Runtime's default, gave wrong player boxes on an
# M5 without any error, and is slower. This one gives the CPU's answers. The GPU,
# because the Neural Engine is several times slower with these models.
_COREML_OPTIONS = {
    "ModelFormat": "MLProgram",
    "MLComputeUnits": "CPUAndGPU",
    "RequireStaticInputShapes": "1",
}
# A result row agrees when it is within 2% of the CPU's. Right settings gave 86% of
# rows or more on noise, wrong ones 57% or less: the order of near-equal rows differs.
_COREML_ROW_TOLERANCE = 0.02
_COREML_MIN_AGREEING = 0.75
_COPY_KEPT_SECONDS = 30 * 86400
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

    providers = [_with_device_options(p) for p in providers]
    libraries_ready = time.monotonic()
    if _COREML_PROVIDER in [p[0] for p in providers]:
        session = _open_core_ml(ort, model, providers, kwargs)
        with contextlib.suppress(AttributeError):  # a test double
            session.core_ml_asked = True
    else:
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


def _open_core_ml(ort: Any, model: str | bytes, providers: list, kwargs: dict) -> Any:
    """A session on Core ML, or on the CPU when Core ML can't compile the model or
    gives other results."""

    def compiled_in(folder: Path) -> list:
        kept = {**_COREML_OPTIONS, "ModelCacheDirectory": str(folder)}
        return [(p[0], kept) if p[0] == _COREML_PROVIDER else p for p in providers]

    if isinstance(model, bytes):
        from video_grouper.inference.memory_model_mac import private_folder

        with private_folder() as private:
            folder = private / "model"
            folder.mkdir()
            choices = [compiled_in(folder)]
            return _checked_session(ort, model, providers, choices, folder, kwargs)
    folder = _compiled_copy_folder(ort, model)
    choices = [compiled_in(folder), providers]
    return _checked_session(ort, model, providers, choices, folder, kwargs)


def _checked_session(
    ort: Any,
    model: str | bytes,
    providers: list,
    choices: list,
    folder: Path,
    kwargs: dict,
) -> Any:
    """The first of *choices* that opens, if its results are the CPU's, else the CPU."""
    for choice in choices:
        try:
            session = ort.InferenceSession(model, providers=choice, **kwargs)
        except Exception as exc:  # noqa: BLE001 -- ONNX Runtime has its own errors
            logger.warning("Core ML could not open the model: %s", exc)
            if choice is not providers:  # the copy may be half written
                shutil.rmtree(folder, ignore_errors=True)
            continue
        if _COREML_PROVIDER not in _providers(session) or _agrees_with_cpu(
            ort, model, session
        ):
            return session
        session.end_profiling()
        logger.warning("Core ML gives other results than the processor on this Mac")
        if choice is not providers:  # the copy may be damaged
            shutil.rmtree(folder, ignore_errors=True)
        break
    logger.warning("Running this model on the processor")
    return ort.InferenceSession(model, providers=["CPUExecutionProvider"], **kwargs)


def open_core_ml_unchecked(ort: Any, model: str, units: str, sizes: dict) -> Any:
    """A session on Core ML with the model's named *sizes* fixed. The caller compares its
    results with the processor's before it uses them (``hare_mac``)."""
    options = ort.SessionOptions()
    for name, size in sizes.items():
        options.add_free_dimension_override_by_name(name, size)
    settings = {
        **_COREML_OPTIONS,
        "MLComputeUnits": units,
        "ModelCacheDirectory": str(_compiled_copy_folder(ort, model)),
    }
    providers = [(_COREML_PROVIDER, settings), "CPUExecutionProvider"]
    return ort.InferenceSession(model, options, providers=providers)


def _compiled_copy_folder(ort: Any, model: str) -> Path:
    """Where macOS keeps this model as it compiled it.

    Compiling the ball model takes half a minute, and without this a copy is left in
    the temporary folder each time the program is ended."""
    with open(model, "rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()[:16]
    copies = Path.home() / "Library" / "Caches" / "Soccer-Cam" / "models"
    folder = copies / f"{digest}-{ort.__version__}-macos{platform.mac_ver()[0]}"
    with contextlib.suppress(OSError):  # opening it without a copy is tried next
        folder.mkdir(parents=True, exist_ok=True)
        os.utime(folder)
        for other in copies.iterdir():
            if time.time() - other.stat().st_mtime > _COPY_KEPT_SECONDS:
                shutil.rmtree(other, ignore_errors=True)
    return folder


def _agrees_with_cpu(ort: Any, model: str | bytes, session: Any) -> bool:
    """Whether Core ML's results on noise are the CPU's. It can be wrong without an
    error, depending on the chip and the macOS version."""
    import numpy as np

    noise = np.random.default_rng(0)
    feed = {}
    for value in session.get_inputs():
        if not all(isinstance(n, int) for n in value.shape):
            return True  # not given to Core ML (RequireStaticInputShapes)
        if value.type not in ("tensor(float)", "tensor(float16)"):
            return False  # noise says nothing about it
        kind = np.float16 if value.type == "tensor(float16)" else np.float32
        feed[value.name] = noise.random(value.shape, np.float32).astype(kind)
    cpu = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    expected = cpu.run(None, feed)
    try:
        results = session.run(None, feed)
    except Exception as exc:  # noqa: BLE001 -- ONNX Runtime has its own errors
        logger.warning("Core ML could not run the model: %s", exc)
        return False
    for ours, theirs in zip(results, expected, strict=True):
        ours, theirs = np.atleast_1d(ours), np.atleast_1d(theirs)
        width = theirs.shape[-1]
        size = np.abs(theirs).reshape(-1, width).max(1) + 1e-3
        apart = np.abs(ours - theirs).reshape(-1, width).max(1)
        agreeing = float((apart <= _COREML_ROW_TOLERANCE * size).mean())
        if not agreeing >= _COREML_MIN_AGREEING:
            logger.warning("Core ML: %.0f%% of a result agrees", agreeing * 100)
            return False
    return True


def _with_device_options(provider: Any) -> Any:
    """Core ML with the settings above, and DirectML on the stronger graphics chip
    (see ``runtime_select``)."""
    if provider == _COREML_PROVIDER:
        return (_COREML_PROVIDER, dict(_COREML_OPTIONS))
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
