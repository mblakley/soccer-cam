"""Ball detector families shared by built-ins and plugin package imports."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from threading import RLock
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

    from onnxruntime import InferenceSession

    from video_grouper.inference.ball_detector import BallDetector, DetectorConfig

type DetectorFactory = Callable[[InferenceSession, DetectorConfig], BallDetector]
type SignatureMatch = Callable[[InferenceSession], bool]
type PluginOwner = tuple[str, Path]

BUILTIN_FAMILIES = ("heatmap", "yolo")


@dataclass(frozen=True)
class DetectorRegistration:
    factory: DetectorFactory
    signature_match: SignatureMatch | None
    owner: PluginOwner | None


@dataclass
class _PluginImport:
    owner: PluginOwner
    registrations: dict[str, DetectorRegistration] = field(default_factory=dict)


_registry: dict[str, DetectorRegistration] = {}
_lock = RLock()
_plugin_import: ContextVar[_PluginImport | None] = ContextVar(
    "detector_plugin_import", default=None
)


def register_detector(
    family: str,
    factory: DetectorFactory,
    signature_match: SignatureMatch | None = None,
) -> None:
    """Register a factory by family name from a detector plugin's package import.

    A factory receives an ONNX Runtime session and a per-recording config.
    An optional signature check rejects incompatible sessions before construction.
    The built-in families alone are considered for automatic model selection.
    """
    if family == "auto" or not re.fullmatch(r"[a-z][a-z0-9_-]*", family):
        raise ValueError(f"Invalid detector family: {family!r}")
    if not callable(factory) or (
        signature_match is not None and not callable(signature_match)
    ):
        raise TypeError("Detector factory and signature check must be callable")

    pending = _plugin_import.get()
    if pending is not None:
        if family in BUILTIN_FAMILIES or family in pending.registrations:
            raise ValueError(f"Detector family {family!r} is already registered")
        pending.registrations[family] = DetectorRegistration(
            factory, signature_match, pending.owner
        )
        return

    with _lock:
        if family in _registry:
            raise ValueError(f"Detector family {family!r} is already registered")
        _registry[family] = DetectorRegistration(factory, signature_match, None)


def register_builtin_detector(
    family: str, factory: DetectorFactory, signature_match: SignatureMatch
) -> None:
    """Keep built-ins ownerless even if first imported by a plugin."""
    token = _plugin_import.set(None)
    try:
        register_detector(family, factory, signature_match)
    finally:
        _plugin_import.reset(token)


def detector_families() -> dict[str, DetectorRegistration]:
    """Take a snapshot for selection while a plugin can be removed or reloaded."""
    with _lock:
        return dict(_registry)


def remove_plugin_detectors(owner: PluginOwner) -> None:
    with _lock:
        for family, entry in list(_registry.items()):
            if entry.owner == owner:
                del _registry[family]


@contextmanager
def registering_plugin_detectors(owner: PluginOwner) -> Iterator[None]:
    """Publish registrations together after a loader successfully imports code."""
    pending = _PluginImport(owner)
    token = _plugin_import.set(pending)
    try:
        yield
        with _lock:
            for family in pending.registrations:
                if family in _registry and _registry[family].owner != owner:
                    raise ValueError(
                        f"Detector family {family!r} is already registered"
                    )
            remove_plugin_detectors(owner)
            _registry.update(pending.registrations)
    except BaseException:
        remove_plugin_detectors(owner)
        raise
    finally:
        _plugin_import.reset(token)
