"""Per-recording reprocess override — runtime patch applied to a pipeline
spec list before the runner loop.

A coach or camera-manager occasionally wants to re-run a recording with
different stabilization (e.g. "redo this windy game at extreme
strength"). Re-running the whole pipeline is wasteful: the
detection pass is the expensive part, and stabilization is just
per-frame 2×3 math — the detections from the previous run can be
forwarded through the new ``motion.json`` instead.

This module provides:

* :class:`ReprocessRequest` — the schema of
  ``<group_dir>/reprocess_request.json``, the persistent per-recording
  override file written by the tray UI and the (eventual) TTT API
  poller.
* :func:`read_reprocess_request` — load it if present.
* :func:`apply_overrides` — patch a list of :class:`StepSpec` against a
  request, and return (modified_specs, step_ids_to_preseed). The
  preseed list names step records whose ``produced`` artifacts must be
  replayed into the working artifact map BEFORE the runner loop, so
  the replacement steps see the previous run's outputs as inputs.
* :func:`apply_restart` — reset a recording so processing re-runs from a
  chosen step (download / combine / trim / a pipeline step / upload),
  optionally under another provider preset. Used by both the local
  dashboard and the work-source request processor.

The override file persists across runs by design — so a coach's
"reprocess at extreme" stays active for that recording until they
explicitly change it or remove the file. A fresh recording with no
override falls through to the global pipeline config unchanged.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC
from pathlib import Path

from pydantic import BaseModel

from video_grouper.pipeline.base import StepSpec

logger = logging.getLogger(__name__)


REPROCESS_REQUEST_FILENAME = "reprocess_request.json"
CANCEL_REQUEST_FILENAME = "cancel_request.json"


def pipeline_state_path(group_dir: Path) -> Path:
    """The runner persists its per-step status here (mirrors
    ``manifest.MANIFEST_FILENAME``; duplicated to avoid a cross-module
    import for callers that only need to peek at running-ness)."""
    return Path(group_dir) / "pipeline_state.json"


def is_pipeline_running(group_dir: Path) -> bool:
    """True iff the runner has a step in ``status="running"`` for this
    group — i.e. the pipeline is actively executing. The web layer uses
    this to gate "only one run at a time" + to decide whether to surface
    a Cancel button instead of the Reprocess form."""
    path = pipeline_state_path(group_dir)
    if not path.exists():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return False
    for step in data.get("steps", []):
        if step.get("status") == "running":
            return True
    return False


def pipeline_has_failed_step(group_dir: Path) -> bool:
    """True iff the runner's state file records a failed step for this
    group: its last run did not finish, so the file at the processed
    video's path is not a finished render."""
    path = pipeline_state_path(group_dir)
    if not path.exists():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return False
    return any(step.get("status") == "failed" for step in data.get("steps", []))


def write_cancel_request(group_dir: Path) -> Path:
    """Drop the marker the runner checks between steps. Idempotent —
    re-writing during an existing cancel is a no-op."""
    path = Path(group_dir) / CANCEL_REQUEST_FILENAME
    path.write_text(json.dumps({"requested_at": _now_iso()}), encoding="utf-8")
    return path


def cancel_requested(group_dir: Path) -> bool:
    """True iff ``cancel_request.json`` exists in *group_dir*. The runner
    polls this between steps; the file is removed on observation so a
    stale cancel from a previous run can't poison the next."""
    return (Path(group_dir) / CANCEL_REQUEST_FILENAME).exists()


def consume_cancel_request(group_dir: Path) -> None:
    """Remove the cancel marker after the runner has honored it.
    Tolerant of the file being missing (the user could have removed it
    by hand)."""
    path = Path(group_dir) / CANCEL_REQUEST_FILENAME
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        logger.warning("could not remove %s: %s", path, exc)


def _now_iso() -> str:
    from datetime import datetime

    return datetime.now(UTC).isoformat()


class ReprocessRequest(BaseModel):
    """Per-recording override knobs.

    The file is hand-editable (it's a small JSON), but the tray / TTT
    integrations are the typical writers. Only fields that are set
    (non-None / non-default) take effect — every other step keeps the
    pipeline's global config.
    """

    # Sets ``stabilization_strength`` on the stabilize step's config.
    # When None, no change. ``StabilizeStepConfig._apply_strength_preset``
    # validates the value, so a typo here surfaces as a step-construction
    # error rather than a silent miss.
    stabilization_strength: str | None = None

    # Cheap-reprocess: swap the detect step for transform_detections so
    # the previous run's detections get forwarded through the new
    # motion.json instead of re-running ONNX. Saves ~minutes per game.
    skip_detect: bool = False

    # Config swap (e.g. autocam -> homegrown): when set, this run's processing
    # pipeline is REBUILT from the named preset instead of the pipeline's global
    # config. Lets a camera manager reprocess a video under a different provider
    # from the status page. None = keep the global config.
    config_preset: str | None = None

    # Provenance: ISO 8601 timestamp + who asked. Surfaced in logs only.
    requested_at: str | None = None
    requested_by: str | None = None  # e.g. "tray" or "ttt:user-uuid"


def read_reprocess_request(group_dir: Path) -> ReprocessRequest | None:
    """Return the parsed request, or None if no override file is present."""
    path = Path(group_dir) / REPROCESS_REQUEST_FILENAME
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        logger.warning(
            "reprocess: %s exists but could not be parsed (%s: %s); ignoring",
            path,
            type(e).__name__,
            e,
        )
        return None
    try:
        return ReprocessRequest.model_validate(data)
    except Exception as e:
        logger.warning(
            "reprocess: %s failed schema validation (%s); ignoring",
            path,
            e,
        )
        return None


def apply_overrides(
    specs: list[StepSpec],
    request: ReprocessRequest,
) -> tuple[list[StepSpec], list[str]]:
    """Return ``(new_specs, preseed_step_ids)``.

    ``new_specs`` is the pipeline with the request's overrides applied:
    the stabilize step's config patched, and (if ``skip_detect`` is set)
    the detect step dropped from the list. The pipeline's existing
    ``transform_detections`` step (in the ``broadcast_stabilized`` preset)
    already handles lifting raw-coord detections into the new stabilized
    space using the patched motion sidecar — so reprocess + skip_detect
    just needs the previous run's raw detections preseeded as input to
    ``transform_detections`` for the ONNX pass to be elided correctly.

    ``preseed_step_ids`` is the step ids whose recorded produced
    artifacts must be replayed into the working manifest BEFORE the
    runner loop, so the replacement step sees them as inputs. For
    ``skip_detect`` this is the dropped detect step's id (so
    ``transform_detections`` sees the previous detection JSON).
    """
    # A config-preset swap replaces the whole processing pipeline for this run
    # (autocam <-> homegrown): the preset defines the new ordered step list and
    # nothing is preseeded (a fresh run under the new provider). The manifest was
    # already invalidated by the restart handler, so the new steps run clean.
    if request.config_preset:
        from video_grouper.pipeline.presets import get_preset

        try:
            rows = get_preset(request.config_preset)
        except Exception as e:  # noqa: BLE001 — unknown preset -> keep global config
            logger.warning(
                "reprocess: unknown config_preset %r (%s); keeping global config",
                request.config_preset,
                e,
            )
        else:
            swapped = [
                StepSpec(step_id=sid, type=stype, config=dict(cfg))
                for sid, stype, cfg in rows
            ]
            return swapped, []

    new_specs: list[StepSpec] = []
    preseed: list[str] = []
    for spec in specs:
        if spec.type == "stabilize" and request.stabilization_strength is not None:
            patched = dict(spec.config)
            patched["stabilization_strength"] = request.stabilization_strength
            new_specs.append(
                StepSpec(step_id=spec.step_id, type=spec.type, config=patched)
            )
        elif spec.type == "ball_detect" and request.skip_detect:
            # Drop the detect step; the dropped step's produced
            # ``detections_path`` gets preseeded into the manifest so
            # the downstream ``transform_detections`` step sees the
            # previous run's raw detections as input.
            preseed.append(spec.step_id)
            continue
        else:
            new_specs.append(spec)
    return new_specs, preseed


# ---------------------------------------------------------------------------
# Restart from a step
# ---------------------------------------------------------------------------
#
# Shared by every path that can ask for a recording to be processed again from
# a chosen step: the local dashboard and the work-source request processor.
# Plain functions over a group dir, so neither caller owns the rules.

#: Group statuses that mean "nothing is running or queued for this group".
#: A reprocess or restart rolls these back to ``pipeline_queued_reprocess`` so
#: PipelineDiscoveryProcessor queues the group again. ``pipeline_failed`` and
#: ``pipeline_cancelled`` are here on purpose: a run that failed or was
#: cancelled has to be re-queueable, or retrying it does nothing.
REQUEUE_TERMINAL_STATUSES: frozenset[str] = frozenset(
    {
        "pipeline_complete",
        "pipeline_failed",
        "pipeline_cancelled",
        "complete",
        "ball_tracking_complete",
        # Older releases wrote a bare "failed" group status; a recording an
        # upgraded install still holds in it must stay re-queueable.
        "failed",
    }
)

#: Status the discovery loop re-queues a finished group from.
QUEUED_REPROCESS_STATUS = "pipeline_queued_reprocess"

#: Restart points outside the processing pipeline. Any other ``from_step`` is
#: a pipeline step id.
DOWNLOAD_STEP = "download"
COMBINE_STEP = "combine"
TRIM_STEP = "trim"
UPLOAD_STEP = "upload"
LIFECYCLE_RESTART_STEPS: tuple[str, ...] = (
    DOWNLOAD_STEP,
    COMBINE_STEP,
    TRIM_STEP,
    UPLOAD_STEP,
)


def validate_preset(config_preset: str) -> None:
    """Raise ``ValueError`` unless *config_preset* names a built-in preset."""
    from video_grouper.pipeline import presets

    try:
        presets.get_preset(config_preset)
    except KeyError as exc:
        raise ValueError(str(exc)) from exc


def _read_status(group_dir: Path) -> str | None:
    try:
        return json.loads((Path(group_dir) / "state.json").read_text("utf-8")).get(
            "status"
        )
    except (OSError, json.JSONDecodeError, AttributeError):
        return None


def write_group_status(group_dir: Path, status: str) -> None:
    """Write *status* to ``state.json``, clearing any ``error_message``.

    Unlike :func:`nudge_to_reprocess` this always writes, whatever the current
    status, so a restart can move the group back to an earlier lifecycle stage
    (``combined`` for a re-trim, ``downloaded`` for a re-combine).
    """
    from video_grouper.utils.locking import FileLock

    state_path = Path(group_dir) / "state.json"
    try:
        # Under the state.json lock: an upload may be saving a receipt now.
        with FileLock(str(state_path)):
            try:
                state = (
                    json.loads(state_path.read_text(encoding="utf-8"))
                    if state_path.exists()
                    else {}
                )
            except (OSError, json.JSONDecodeError):
                state = {}
            state["status"] = status
            state.pop("error_message", None)
            state_path.write_text(json.dumps(state), encoding="utf-8")
    except OSError as exc:
        logger.warning(
            "restart: could not write state.json at %s (%s)", state_path, exc
        )


def nudge_to_reprocess(group_dir: Path) -> bool:
    """Roll a finished group back to ``pipeline_queued_reprocess``.

    Only statuses in :data:`REQUEUE_TERMINAL_STATUSES` are rolled back; a group
    still moving through the lifecycle is left alone. Returns True when the
    status was changed.
    """
    from video_grouper.utils.locking import FileLock

    state_path = Path(group_dir) / "state.json"
    if not state_path.exists():
        return False
    try:
        # Under the state.json lock: an upload may be saving a receipt now.
        with FileLock(str(state_path)):
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if state.get("status") in REQUEUE_TERMINAL_STATUSES:
                state["status"] = QUEUED_REPROCESS_STATUS
                state.pop("error_message", None)
                state_path.write_text(json.dumps(state), encoding="utf-8")
                return True
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning(
            "reprocess: could not nudge state.json at %s (%s)", state_path, exc
        )
    return False


def invalidate_pipeline_from(
    group_dir: Path,
    step_id: str,
    config_preset: str | None,
    *,
    requested_by: str,
) -> None:
    """Reset the pipeline manifest from *step_id* on and queue a re-run.

    Validates *config_preset* first (``ValueError`` if unknown) so a bad preset
    changes nothing. Then marks *step_id* and every later step ``pending``,
    writes ``reprocess_request.json`` (carrying the preset, which the runner
    applies via :func:`apply_overrides`), and nudges the group's status.
    """
    group_dir = Path(group_dir)
    if config_preset:
        validate_preset(config_preset)

    from video_grouper.pipeline.manifest import MANIFEST_FILENAME, PipelineManifest

    if (group_dir / MANIFEST_FILENAME).exists():
        # The paths only matter when the file is missing or unreadable; an
        # existing v1 manifest is returned as it is.
        manifest = PipelineManifest.load_or_init(
            group_dir,
            input_path=str(group_dir / "combined.mp4"),
            output_path=str(group_dir / "processed.mp4"),
        )
        manifest.invalidate_from(step_id)
        logger.debug(
            "restart: invalidated manifest from step %r in %s",
            step_id,
            group_dir.name,
        )
    else:
        logger.debug(
            "restart: no manifest in %s; runner will start fresh from %r",
            group_dir.name,
            step_id,
        )

    if config_preset:
        logger.info(
            "restart: config_preset=%r -> pipeline will re-run under that preset",
            config_preset,
        )

    local_request: dict = {"requested_at": None, "requested_by": requested_by}
    if config_preset:
        local_request["config_preset"] = config_preset
    (group_dir / REPROCESS_REQUEST_FILENAME).write_text(
        json.dumps(local_request), encoding="utf-8"
    )
    nudge_to_reprocess(group_dir)


def apply_restart(
    group_dir: Path,
    from_step: str,
    config_preset: str | None,
    *,
    storage_path: str | Path,
    requested_by: str,
) -> None:
    """Reset *group_dir* so processing re-runs from *from_step*.

    ``from_step`` is ``download``, ``combine``, ``trim``, ``upload``, or a
    pipeline step id. ``config_preset`` applies to a pipeline step only.
    Raises ``ValueError`` when the restart cannot be applied (unknown preset,
    or a re-trim before the game's team and start time are recorded).
    """
    group_dir = Path(group_dir)
    if from_step == TRIM_STEP:
        # TrimTask needs populated match info; "combined" re-queues it.
        from video_grouper.models import MatchInfo

        mi, _ = MatchInfo.get_or_create(str(group_dir), storage_path=str(storage_path))
        if mi is None or not mi.is_populated():
            raise ValueError(
                "The game's team details and start time are not recorded yet "
                "(match info); set them before trimming again."
            )
        write_group_status(group_dir, "combined")

    elif from_step == COMBINE_STEP:
        # Remove combined.mp4 and go back to "downloaded" so CombineTask runs
        # again. If the source files were already cleaned up, the combine fails
        # and the group needs a manual fix.
        combined = group_dir / "combined.mp4"
        if combined.exists():
            try:
                combined.unlink()
            except OSError as exc:
                logger.warning("restart: could not remove combined.mp4 (%s)", exc)
        write_group_status(group_dir, "downloaded")

    elif from_step == UPLOAD_STEP:
        # "pipeline_complete" is what PipelineDiscoveryProcessor._recover_upload
        # picks up to queue the upload again. A run that failed stays
        # "pipeline_failed": its full-field video uploads, never the failed
        # run's partial render.
        write_group_status(
            group_dir,
            "pipeline_failed"
            if pipeline_has_failed_step(group_dir)
            or _read_status(group_dir) in ("pipeline_failed", "pipeline_cancelled")
            else "pipeline_complete",
        )

    elif from_step == DOWNLOAD_STEP:
        # TODO: implement a clean re-download once the download processor has
        # an explicit "fetch from the camera again" trigger. Until then this
        # falls back to "downloaded" so combine and later stages re-run from
        # the files already on disk. Raw camera files are NOT deleted here.
        logger.warning(
            "restart: from_step='download' full re-download is not yet "
            "implemented. Falling back to 'downloaded' state so combine "
            "re-runs. Raw .dav files are preserved; to re-download, "
            "manually clear the group directory and reset to 'pending'."
        )
        write_group_status(group_dir, "downloaded")

    else:
        invalidate_pipeline_from(
            group_dir, from_step, config_preset, requested_by=requested_by
        )


def pipeline_step_statuses(group_dir: Path) -> list[dict]:
    """The per-step records from ``pipeline_state.json``, in run order.

    Each entry is ``{"step_id", "status", "error"}``. Returns ``[]`` when the
    pipeline has not run for this group or the file cannot be read.
    """
    path = pipeline_state_path(group_dir)
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []
    if not isinstance(data, dict):
        return []
    out: list[dict] = []
    for rec in data.get("steps") or []:
        if not isinstance(rec, dict) or not rec.get("step_id"):
            continue
        out.append(
            {
                "step_id": str(rec["step_id"]),
                "status": str(rec.get("status") or "pending"),
                "error": rec.get("error"),
            }
        )
    return out


def preset_step_ids() -> list[str]:
    """Every step id a built-in preset defines, in first-seen order."""
    from video_grouper.pipeline.presets import PRESETS

    seen: list[str] = []
    for rows in PRESETS.values():
        for step_id, _type, _cfg in rows:
            if step_id not in seen:
                seen.append(step_id)
    return seen
