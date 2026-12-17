"""The one interface pipeline steps use to run a model.

A *runtime* says whether it can run here and opens a model. The *session* it
returns gives the model's inputs, outputs and metadata and runs it; those four
calls follow ONNX Runtime's names, so detectors written against ONNX Runtime
work with any runtime that provides them. A runtime also reports where it ran
(build, version, device, and any fallback) for the game's detection report.

Pipeline steps call :func:`open_model`, :func:`execution`,
:func:`placement_options`, :func:`discard_placement`, :func:`measure_placement`
and :func:`device_identity` and never name a runtime, so another platform can
register its own runtime without changing them.
"""

import contextlib
import threading
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class ModelSession(Protocol):
    def get_inputs(self) -> Sequence[Any]: ...

    def get_outputs(self) -> Sequence[Any]: ...

    def get_modelmeta(self) -> Any: ...

    def run(
        self, output_names: Sequence[str] | None, input_feed: dict, *args: Any
    ) -> list[Any]: ...


class ModelRuntime(Protocol):
    name: str

    def available(self) -> bool: ...

    def open(
        self,
        model: Path | bytes,
        *,
        use_gpu: bool = True,
        options: Any = None,
        **hints: Any,
    ) -> ModelSession:
        """``hints`` are optional speed-ups a runtime may ignore."""
        ...

    def placement_options(self) -> Any: ...

    def discard_placement(self, options: Any) -> None: ...

    def measure_placement(self, session: ModelSession) -> dict | None: ...

    def execution(
        self, session: ModelSession, use_gpu: bool, placement: dict | None = None
    ) -> dict: ...

    def device_identity(
        self, session: ModelSession, placement: dict | None
    ) -> dict | None: ...


class OnnxRuntime:
    """ONNX Runtime, through whichever build :mod:`runtime_select` chose."""

    name = "onnxruntime"

    def available(self) -> bool:
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            return False
        return True

    def open(
        self,
        model: Path | bytes,
        *,
        use_gpu: bool = True,
        options: Any = None,
        **hints: Any,
    ) -> ModelSession:
        from video_grouper.inference.ball_detector import create_session

        return create_session(
            model,
            use_gpu,
            sess_options=options,
            cuda_graph=bool(hints.get("graph_replay")),
        )

    def placement_options(self) -> Any:
        from video_grouper.inference.ball_detector import placement_session_options

        return placement_session_options()

    def discard_placement(self, options: Any) -> None:
        from video_grouper.inference.ball_detector import discard_placement_trace

        discard_placement_trace(options)

    def measure_placement(self, session: ModelSession) -> dict | None:
        from video_grouper.inference.ball_detector import node_placement

        return node_placement(session)

    def execution(
        self, session: ModelSession, use_gpu: bool, placement: dict | None = None
    ) -> dict:
        from video_grouper.inference.ball_detector import execution_status

        return execution_status(session, use_gpu, placement)

    def device_identity(
        self, session: ModelSession, placement: dict | None
    ) -> dict | None:
        from video_grouper.inference.ball_detector import cuda_device_identity

        return cuda_device_identity(session, placement)


_RUNTIMES: list[ModelRuntime] = [OnnxRuntime()]


def register_runtime(runtime: ModelRuntime, *, first: bool = True) -> None:
    """Add a runtime; ``first`` puts it ahead of the existing ones."""
    if first:
        _RUNTIMES.insert(0, runtime)
    else:
        _RUNTIMES.append(runtime)


def runtime() -> ModelRuntime:
    """The first registered runtime that can run here."""
    for candidate in _RUNTIMES:
        if candidate.available():
            return candidate
    raise RuntimeError("no model runtime is available on this computer")


def open_model(
    model: Path | bytes, use_gpu: bool = True, *, options: Any = None, **hints: Any
) -> ModelSession:
    return runtime().open(model, use_gpu=use_gpu, options=options, **hints)


# Placement and device identity are ONNX Runtime features; sessions from other
# runtimes report none.
def placement_options() -> Any:
    return OnnxRuntime().placement_options()


def discard_placement(options: Any) -> None:
    OnnxRuntime().discard_placement(options)


def _own_report(session: ModelSession) -> bool:
    """Sessions from other runtimes carry their own ``execution`` report."""
    return callable(getattr(session, "execution", None))


def measure_placement(session: ModelSession) -> dict | None:
    if _own_report(session):
        return None
    return OnnxRuntime().measure_placement(session)


def execution(
    session: ModelSession, use_gpu: bool, placement: dict | None = None
) -> dict:
    """The report for the runtime that actually opened ``session``."""
    if _own_report(session):
        return session.execution(use_gpu)  # type: ignore[attr-defined]
    return OnnxRuntime().execution(session, use_gpu, placement)


def device_identity(session: ModelSession, placement: dict | None) -> dict | None:
    if _own_report(session):
        return None
    return OnnxRuntime().device_identity(session, placement)


_games = 0
_games_lock = threading.Lock()


@contextlib.contextmanager
def game_in_progress() -> Iterator[None]:
    """Marks a game being processed: runtimes are not installed, tested or
    switched while any game is."""
    global _games
    with _games_lock:
        _games += 1
    try:
        yield
    finally:
        with _games_lock:
            _games -= 1


def busy() -> bool:
    return _games > 0
