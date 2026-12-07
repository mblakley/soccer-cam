"""Base contract every pipeline step must implement.

A *step* is the only unit of the processing pipeline. The pipeline is an
ordered list of step instances, resolved from config and run by
:class:`~video_grouper.pipeline.runner.PipelineRunner`. Steps hand state to
one another through the filesystem, recording the paths they produce in the
:class:`~video_grouper.pipeline.manifest.PipelineManifest`.

This module deliberately imports nothing from the rest of ``video_grouper``
beyond pydantic so it stays cheap to import in every bundle (the tray bundle
must be able to read step metadata without dragging in the ONNX/cv2 stack).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Generic, TypeVar

from pydantic import BaseModel

ConfigT = TypeVar("ConfigT", bound=BaseModel)

if TYPE_CHECKING:
    from video_grouper.pipeline.manifest import PipelineManifest


@dataclass
class StepContext:
    """Runtime context passed to :meth:`PipelineStep.run`.

    Attributes:
        group_dir: Absolute path to the game's video-group directory. The
            manifest and all per-step artifacts live here.
        team_name: Team identifier (e.g. ``"flash"``) or ``None`` if unknown.
        storage_path: Absolute path to soccer-cam's shared-data root.
        ttt_config: Dict-form ``TTTConfig`` without credentials (or ``None``
            when TTT is disabled). Read only by the phase-hint lookup until it
            moves onto its port.
        entitlements: The ``IEntitlements`` port (``None`` = nothing granted).
            Steps that run a licensed model get it from here.
        signing_public_keys: soccer-cam's trust anchors for licences and
            plugin bundles.
        recordings: The ``IRecordingSink`` port (``None`` = report nowhere).
        model_payloads: In-memory companion payloads read from a detector
            model by one step for a later step of the same run (e.g. the
            selector shipped inside the detector model), keyed
            by licensed model key and version or local selector SHA-256. Never written to disk.
        notify: ``async (title, message) -> bool`` that tells the camera manager
            about a problem through the install's notification channel (NTFY),
            or ``None`` when there is none.
    """

    group_dir: Path
    team_name: str | None
    storage_path: Path
    ttt_config: dict | None = None
    entitlements: Any = None
    signing_public_keys: list[str] = field(default_factory=list)
    recordings: Any = None
    model_payloads: dict[str, bytes] = field(default_factory=dict)
    notify: Callable[[str, str], Awaitable[bool]] | None = None


@dataclass(frozen=True)
class StepSpec:
    """A configured step in a pipeline.

    ``step_id`` is the free-form instance id (the ``[PIPELINE.<step_id>]``
    section name); ``type`` is the registered step name; ``config`` is the raw,
    un-validated config dict (validated via the step's ``config_model`` at
    :func:`video_grouper.pipeline.create_step` time). Kept a plain dataclass so
    the runner doesn't depend on the config layer.
    """

    step_id: str
    type: str
    config: dict


class PipelineStep(ABC, Generic[ConfigT]):  # noqa: UP046 - explicit Generic[ConfigT] keeps the module-level TypeVar shared with subclasses
    """One step in the processing pipeline.

    Concrete steps register themselves at import time via
    :func:`video_grouper.pipeline.register_step` and set the class-level
    declarations below. A step is constructed once per pipeline invocation
    with an already-validated instance of its own :attr:`config_model`.

    Class-level declarations:
        name: Registry key — the string that appears as ``type =`` in a
            ``[PIPELINE.<id>]`` config section (e.g. ``"ball_detect"``).
        config_model: The step's own Pydantic config schema. The step owns and
            validates only its own fields; the runner hands it a validated
            instance.
        consumes / produces: Artifact keys this step reads from / writes to the
            manifest (e.g. ``("input_path",)`` -> ``("detections_path",)``). The
            runner validates ``consumes`` before running and ``produces`` after.
        runtime: Where the step may run — ``"service"`` (Session-0 safe),
            ``"tray"`` (needs the interactive desktop), or ``"any"``.
        requires: Importable module names the step needs (e.g.
            ``("onnxruntime", "cv2")``). Used to decide bundle availability so a
            tray bundle lacking the inference stack greys the step out rather
            than crashing.
        resources: Named contention tags the scheduler serializes on (e.g.
            ``("gpu",)``, ``("autocam_ui",)``). Empty means freely parallel.
    """

    name: ClassVar[str]
    config_model: ClassVar[type[BaseModel]]
    consumes: ClassVar[tuple[str, ...]] = ()
    produces: ClassVar[tuple[str, ...]] = ()
    runtime: ClassVar[str] = "any"
    requires: ClassVar[tuple[str, ...]] = ()
    resources: ClassVar[tuple[str, ...]] = ()

    # Shown when the step's runtime (the tray, for a tray step) isn't there to
    # run it: the service hands the step off and nothing picks it up.
    no_runtime_message: ClassVar[str] = ""

    def __init__(self, config: ConfigT) -> None:
        self.config: ConfigT = config

    def unavailable_reason(self) -> str | None:
        """Why this step can't run on this install, in words for the coach; None if it can.

        Checked before the step is handed to another runtime, so a step that
        could never run there fails at once with the reason rather than waiting.
        """
        return None

    @abstractmethod
    async def run(self, manifest: PipelineManifest, ctx: StepContext) -> bool:
        """Process this step.

        Read inputs from the manifest's artifact map (the keys named in
        :attr:`consumes`), write output files under ``ctx.group_dir``, and
        record produced paths via ``manifest.put(key, path)`` for the keys named
        in :attr:`produces`.

        Returns:
            ``True`` on success, ``False`` on an expected failure (log + return,
            don't raise). The runner treats both a ``False`` return and a raised
            exception as a failed step.
        """
