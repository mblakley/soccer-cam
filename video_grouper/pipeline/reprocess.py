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
* The restart receipt (``restart_request.json``) and :func:`restart_progress`
  — what a remote restart request has done locally, and how far the re-run it
  started has got, in the request's own lifecycle terms (``running`` /
  ``completed`` / ``failed`` / ``cancelled``).

The override file persists across runs by design — so a coach's
"reprocess at extreme" stays active for that recording until they
explicitly change it or remove the file. A fresh recording with no
override falls through to the global pipeline config unchanged.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import UTC
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel

from video_grouper.pipeline.base import StepSpec

logger = logging.getLogger(__name__)


REPROCESS_REQUEST_FILENAME = "reprocess_request.json"
CANCEL_REQUEST_FILENAME = "cancel_request.json"
RESTART_RECEIPT_FILENAME = "restart_request.json"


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

    # Activates the Homegrown motion analysis or configures a legacy stabilize step.
    stabilization_strength: str | None = None

    # Reuse candidates when the detector can prove their source and geometry.
    skip_detect: bool = False

    # The same on the Homegrown pipeline only, where the detector checks that they were
    # found with the same video, model and field outline.
    reuse_detections: bool = False

    # Provider switch (e.g. autocam -> homegrown) uses the named preset. A
    # Homegrown re-selection on the same configured layout keeps local settings.
    # None keeps the global config.
    config_preset: str | None = None

    # Provenance: ISO 8601 timestamp + who asked. Surfaced in logs only.
    requested_at: str | None = None
    requested_by: str | None = None  # e.g. "tray" or "ttt:user-uuid"
    request_id: str | None = None

    # The video made by this request replaces the one already uploaded.
    replace_upload: bool = False


REFUSED_REQUEST_FILENAME = "reprocess_request.refused.json"


def set_aside_refused_request(group_dir: Path, refused: ReprocessRequest) -> None:
    """Move a request this install refused out of the way (kept beside it for
    reference), so later runs of the recording run without it. A request that
    replaced it meanwhile is left in place."""
    path = Path(group_dir) / REPROCESS_REQUEST_FILENAME
    if read_reprocess_request(group_dir) != refused:
        return
    try:
        os.replace(path, path.with_name(REFUSED_REQUEST_FILENAME))
    except FileNotFoundError:
        pass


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
    step_defaults: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[StepSpec], list[str]]:
    """Return the request's step list and any legacy artifacts to preseed."""
    # A provider change rebuilds the step list and starts with fresh inputs.
    # Reselecting the configured Homegrown profile retains its local models.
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
            if request.config_preset == "homegrown" and _matches_homegrown_layout(
                specs, [(sid, stype) for sid, stype, _ in rows]
            ):
                swapped = specs
            else:
                # Supply install-level settings such as AutoCam's path and licence.
                defaults = step_defaults or {}
                swapped = []
                for sid, stype, cfg in rows:
                    merged = dict(cfg)
                    for key, value in (defaults.get(stype) or {}).items():
                        if value and not merged.get(key):
                            merged[key] = value
                    swapped.append(StepSpec(step_id=sid, type=stype, config=merged))
            if request.stabilization_strength is None:
                return swapped, []
            specs = swapped
            request = request.model_copy(update={"skip_detect": False})

    if request.stabilization_strength is not None:
        if not any(spec.type == "stabilize" for spec in specs):
            return _with_homegrown_motion(specs, request), []
        if any("motion_analysis" in (spec.step_id, spec.type) for spec in specs):
            raise ValueError("Homegrown motion cannot share a pipeline with stabilize")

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


def _matches_homegrown_layout(
    specs: list[StepSpec], preset: list[tuple[str, str]]
) -> bool:
    configured = [(spec.step_id, spec.type) for spec in specs]
    after_detector = preset.index(("ball_detect", "ball_detect")) + 1
    optimized = [
        *preset[:after_detector],
        ("motion_analysis", "motion_analysis"),
        *preset[after_detector:],
    ]
    return configured in (preset, optimized)


def _with_homegrown_motion(
    specs: list[StepSpec], request: ReprocessRequest
) -> list[StepSpec]:
    required = ["field_detect", "ball_detect", "ball_select", "plan_camera", "render"]
    if [step.type for step in specs if step.type in required] != required or any(
        step.type in {"autocam", "fanout"} for step in specs
    ):
        raise ValueError("Stabilization is available on the Homegrown camera pipeline")

    detector_index = next(
        i for i, step in enumerate(specs) if step.type == "ball_detect"
    )
    motion_index = detector_index + 1
    motion_slots = [
        i
        for i, step in enumerate(specs)
        if "motion_analysis" in (step.step_id, step.type)
    ]
    motion_config = {}
    remaining = motion_index
    if motion_slots:
        existing = specs[motion_slots[0]]
        if motion_slots != [motion_index] or (existing.step_id, existing.type) != (
            "motion_analysis",
            "motion_analysis",
        ):
            raise ValueError(
                "Homegrown motion analysis must follow ball detection once"
            )
        motion_config = existing.config
        remaining += 1

    request_key = request.request_id or request.requested_at
    detector = specs[detector_index]
    detector_config = detector.config | {
        "reuse_raw_detections": request.skip_detect or request.reuse_detections,
        "reprocess_key": request_key,
    }
    if request.stabilization_strength == "standard":
        detector_config["shared_motion_strength"] = "standard"
    else:
        detector_config.pop("shared_motion_strength", None)
    return [
        *specs[:detector_index],
        StepSpec(detector.step_id, detector.type, detector_config),
        StepSpec(
            "motion_analysis",
            "motion_analysis",
            motion_config
            | {
                "stabilization_strength": request.stabilization_strength,
                "request_key": request_key,
            },
        ),
        *specs[remaining:],
    ]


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
        # Uploaded, but YouTube will not play the (requested) tracked video.
        "upload_blocked",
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
    from video_grouper.utils.atomic_json import update_json

    state_path = Path(group_dir) / "state.json"

    def assign(state: dict) -> None:
        state["status"] = status
        state.pop("error_message", None)

    try:
        # Under the state.json lock: an upload may be saving a receipt now. A
        # file that can't be opened right now is left alone, not started over.
        update_json(str(state_path), assign)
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
    from video_grouper.utils.atomic_json import _write_atomic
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
                _write_atomic(str(state_path), state)
                return True
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning(
            "reprocess: could not nudge state.json at %s (%s)", state_path, exc
        )
    return False


def _video_uploaded(group_dir: Path) -> bool:
    from video_grouper.pipeline.stabilization_publication import KEY
    from video_grouper.utils.atomic_json import read_json

    state = read_json(str(Path(group_dir) / "state.json"), {})
    return bool((state.get("uploaded_videos") or {}).get("processed") or state.get(KEY))


def replacement_owed(group_dir: Path) -> dict[str, Any]:
    """The fields of the recording's request that make its next video replace the
    uploaded one, until that has happened. A run that failed or was cancelled, or a
    restart, doesn't change that the uploaded video is out of date."""
    from video_grouper.pipeline.stabilization_publication import read_publication

    request = read_reprocess_request(group_dir)
    if request is None or not request.replace_upload:
        return {}
    publication = read_publication(Path(group_dir)) or {}
    if (
        publication.get("request_id") == request.request_id
        and publication.get("status") == "published"
    ):
        return {}
    return {"request_id": request.request_id, "replace_upload": True}


def _write_request(group_dir: Path, request: ReprocessRequest) -> None:
    (Path(group_dir) / REPROCESS_REQUEST_FILENAME).write_text(
        request.model_dump_json(exclude_none=True), encoding="utf-8"
    )


def make_video_again(
    group_dir: Path, *, requested_by: str, reuse_detections: bool = False
) -> bool:
    """Process a finished recording again and upload the new video in place of the
    old one. Returns False for a recording that is not finished: it picks up what
    changed by itself, and its video still replaces one that was uploaded before. What
    was asked for earlier, such as steadier video, stays. *reuse_detections*: the ball is where
    it was found before."""
    finished = _read_status(group_dir) in REQUEUE_TERMINAL_STATUSES
    earlier = read_reprocess_request(group_dir) or ReprocessRequest()
    if earlier.skip_detect and not reuse_detections:
        # The ball was searched for somewhere else in the picture.
        earlier = earlier.model_copy(update={"skip_detect": False})
        _write_request(group_dir, earlier)
    if not (finished or earlier.replace_upload or _video_uploaded(group_dir)):
        return False
    request = earlier.model_copy(
        update={
            "request_id": f"local-{uuid4().hex}",
            "replace_upload": True,
            "reuse_detections": reuse_detections,
            "requested_at": _now_iso(),
            "requested_by": requested_by,
        }
    )
    _write_request(group_dir, request)
    # Looked at again: it may have finished since.
    return nudge_to_reprocess(group_dir)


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

    local_request: dict = {
        "requested_at": None,
        "requested_by": requested_by,
        **replacement_owed(group_dir),
    }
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
    request_id: str | None = None,
) -> dict:
    """Reset *group_dir* so processing re-runs from *from_step*.

    ``from_step`` is ``download``, ``combine``, ``trim``, ``upload``, or a
    pipeline step id. ``config_preset`` applies to a pipeline step only.
    Raises ``ValueError`` when the restart cannot be applied (unknown preset,
    or a re-trim before the game's team and start time are recorded).
    ``request_id`` identifies a remote restart request, when there is one.

    Returns what was done: for ``download``, ``{"missing": [...], "files":
    N}``: the camera files that were not on disk and are fetched again, and
    how many files the recording has. For ``upload`` of a requested
    stabilized render, ``{"publication_attempt": id}``: the upload attempt
    whose result settles this restart. ``{}`` otherwise.
    """
    group_dir = Path(group_dir)
    if from_step in (COMBINE_STEP, DOWNLOAD_STEP) and _is_part(group_dir):
        return _restart_part(group_dir)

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
        failed = pipeline_has_failed_step(group_dir) or _read_status(group_dir) in (
            "pipeline_failed",
            "pipeline_cancelled",
        )
        if not failed:
            attempt = _restart_requested_upload(group_dir, request_id)
            if attempt is not None:
                return {"publication_attempt": attempt}
        write_group_status(
            group_dir,
            "pipeline_failed" if failed else "pipeline_complete",
        )
        # Videos already uploaded and waiting on YouTube (e.g. blocked): ask
        # again now, not at the scheduled re-check, and report the answer
        # even if it has not changed. Someone asked for this restart.
        from video_grouper.models import DirectoryState

        DirectoryState(str(group_dir)).recheck_youtube_now()

    elif from_step == DOWNLOAD_STEP:
        return _restart_download(group_dir)

    else:
        invalidate_pipeline_from(
            group_dir, from_step, config_preset, requested_by=requested_by
        )
    return {}


def _restart_requested_upload(group_dir: Path, request_id: str | None) -> str | None:
    """Upload the requested stabilized render again, in one locked write.

    Returns the publication attempt the restart waits on, or None when the
    recording has no open request-bound publication (the ordinary restart
    applies). See :func:`stabilization_publication.restart_upload`.
    """
    from video_grouper.pipeline.stabilization_publication import (
        KEY,
        RENDERED,
        restart_upload,
    )
    from video_grouper.utils.atomic_json import update_json

    active = read_reprocess_request(group_dir)
    active_id = active.request_id if active is not None else None
    if not active_id or not (Path(group_dir) / "state.json").exists():
        return None
    attempt: str | None = None

    def mutate(state: dict) -> None:
        nonlocal attempt
        attempt = restart_upload(state, active_id, request_id)
        # A replayed restart whose attempt already finished keeps its status.
        if attempt is not None and state[KEY].get("status") == RENDERED:
            state["status"] = "pipeline_complete"
            state.pop("error_message", None)

    update_json(str(Path(group_dir) / "state.json"), mutate, strict=True)
    if attempt is not None:
        logger.info(
            "restart: %s uploads the requested render as attempt %s",
            Path(group_dir).name,
            attempt,
        )
    return attempt


# Settled file statuses a Download restart leaves alone.
_KEEP_FILE_STATUSES = frozenset({"skipped"})
# Statuses whose local file (if any) is not a finished download.
_NOT_ON_DISK_STATUSES = frozenset(
    {"pending", "downloading", "download_failed", "abandoned"}
)


def _is_part(group_dir: Path) -> bool:
    from video_grouper.models import DirectoryState

    return bool(DirectoryState(str(group_dir)).part_of)


def _restart_part(group_dir: Path) -> dict:
    """A game split off from a recording has no camera files of its own to fetch or
    join: take the recording's joined video again if its own is gone, and cut it."""
    from video_grouper.task_processors.services.split_recording import (
        link_video,
        part_of,
    )

    original, combined = part_of(group_dir), group_dir / "combined.mp4"
    if not combined.exists() and original is not None:
        source = original / combined.name
        if not source.exists():
            raise ValueError(
                f"This game is part of the recording {original.name}, and that "
                "recording's video is no longer on the computer."
            )
        link_video(source, combined)
    write_group_status(group_dir, "combined")
    return {}


def _restart_download(group_dir: Path) -> dict:
    """Fetch again the camera files that are not on disk, then combine again.

    A file whose local copy is gone (deleted after combining, never finished,
    or given up on) goes back to ``pending`` with its failure count cleared,
    and the group goes back to ``pending``: the state auditor then queues the
    downloads. The download processor already waits, without counting a
    strike, while the camera is unreachable (it is usually at the field or
    off), and marks a file ``abandoned`` only when the camera answers and no
    longer lists it. The old ``combined.mp4`` is removed so the combine takes
    every file. With nothing missing this re-combines what is on disk.
    Files a person skipped stay skipped.
    """
    from video_grouper.models import DirectoryState

    state = DirectoryState(str(group_dir))
    missing: list[str] = []
    total = 0
    for path, file_obj in state.files.items():
        if file_obj.skip or file_obj.status in _KEEP_FILE_STATUSES:
            continue
        total += 1
        local = Path(file_obj.file_path or path)
        if not local.is_absolute():
            local = group_dir / local.name
        if local.exists() and file_obj.status not in _NOT_ON_DISK_STATUSES:
            continue
        missing.append(local.name)
        file_obj.status = "pending"
        file_obj.failed_attempts = 0

    combined = group_dir / "combined.mp4"
    if combined.exists():
        try:
            combined.unlink()
        except OSError as exc:
            logger.warning("restart: could not remove combined.mp4 (%s)", exc)

    if missing:
        state.status = "pending"
        state.error_message = None
        state._save_state_nolock()
        logger.info(
            "restart: %s: fetching %d of %d camera file(s) again",
            group_dir.name,
            len(missing),
            total,
        )
    else:
        write_group_status(group_dir, "downloaded")
    return {"missing": missing, "files": total}


# ---------------------------------------------------------------------------
# Remote restart requests: the local receipt and the request's progress
# ---------------------------------------------------------------------------


def read_restart_receipt(group_dir: Path) -> dict:
    """Every remote restart request this folder has seen, by request id."""
    path = Path(group_dir) / RESTART_RECEIPT_FILENAME
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def restart_receipt(group_dir: Path, request_id: str) -> dict | None:
    entry = read_restart_receipt(group_dir).get(str(request_id))
    return entry if isinstance(entry, dict) else None


def write_restart_receipt(group_dir: Path, request_id: str, **fields) -> dict:
    """Merge *fields* into the request's receipt and save it atomically.

    Written before a restart is applied (``applied: False``) and again after
    (``applied: True``), so a restart is applied at most once per request,
    whatever happens to the service or the network in between; and with each
    status TTT acknowledged (``reported``).
    """
    group_dir = Path(group_dir)
    receipts = read_restart_receipt(group_dir)
    entry = dict(receipts.get(str(request_id)) or {})
    entry.update(fields)
    receipts[str(request_id)] = entry
    path = group_dir / RESTART_RECEIPT_FILENAME
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(receipts, indent=2), encoding="utf-8")
    tmp.replace(path)
    return entry


# Group statuses that end a restart's re-run.
_UPLOADED_STATUSES = frozenset({"complete", "archived"})
_FAILED_STATUSES = {
    "pipeline_failed": None,
    "combine_failed": "Combining the camera files failed",
    "trim_failed": "Trimming the game failed",
    "not_a_game": "The recording is marked as not a game",
}
# Where a re-run is, by group status, before the pipeline runner reports a step.
_STEP_BY_STATUS = {
    "downloaded": "combine",
    "combined": "trim",
    "trimmed": "processing",
    "pipeline_queued_reprocess": "processing",
    "ball_tracking_complete": "upload",
    "pipeline_complete": "upload",
}


def restart_progress(group_dir: Path, receipt: dict) -> dict:
    """Where the re-run a restart request started has got to, in the request's
    terms: ``{"status", "step", "error", "outcome"}``.

    ``status`` is ``running`` until the re-run settles: ``completed`` once a new
    upload is recorded (``outcome`` ``uploaded``, or ``upload_blocked`` when
    YouTube rejected it or is still processing it: its playability is the
    recording's Upload step), ``failed`` with ``error``, or ``cancelled``.

    A Download restart waits, ``running`` with step ``waiting for camera``,
    while the camera is out of reach; it fails only when the camera answered
    and no longer has files ("Camera no longer has N of M files"), or a file's
    download failed after the camera answered. Only meaningful once the
    restart was applied (``receipt["applied"]``): before that the folder still
    shows the previous run. ``unknown``: ``state.json`` could not be read this
    time (it is being written); ask again later.

    Known limit: an upload already running when an Upload restart is applied
    can finish afterwards and settle the request with its own result. The
    restart re-queues the same video, so that result describes it.
    """
    group_dir = Path(group_dir)
    state_path = group_dir / "state.json"

    def out(st, step=None, error=None, outcome=None):
        return {"status": st, "step": step, "error": error, "outcome": outcome}

    if not state_path.exists():
        return out("failed", error="The recording's folder lost its state (state.json)")
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return out("unknown")  # being written right now; read it again later
    status = str(state.get("status") or "")

    if status in _UPLOADED_STATUSES:
        return out("completed", outcome="uploaded")
    if status == "upload_blocked":
        return out("completed", outcome="upload_blocked")
    if status == "pipeline_cancelled":
        return out("cancelled")
    if status in _FAILED_STATUSES:
        error = _FAILED_STATUSES[status] or _failed_step_error(group_dir)
        return out("failed", error=error or state.get("error_message") or status)

    missing = receipt.get("missing") or []
    if missing and receipt.get("from_step") == DOWNLOAD_STEP:
        files = state.get("files") or {}
        by_name = {
            Path(str((f or {}).get("file_path") or p)).name: (f or {})
            for p, f in files.items()
        }
        wanted = [by_name.get(name, {}) for name in missing]
        gone = [f for f in wanted if f.get("status") == "abandoned"]
        if gone:
            total = receipt.get("files") or len(files)
            return out(
                "failed",
                error=f"Camera no longer has {len(gone)} of {total} files",
            )
        broken = [
            f
            for f in wanted
            if f.get("status") == "download_failed"
            and int(f.get("failed_attempts") or 0) > 0
        ]
        if broken:
            name = Path(str(broken[0].get("file_path") or "")).name
            return out(
                "failed",
                error=f"Downloading {name or 'a camera file'} from the camera failed",
            )
        if any(f.get("status") == "downloading" for f in wanted):
            return out("running", step="download")
        if any(f.get("status") in ("pending", "download_failed") for f in wanted):
            return out("running", step="waiting for camera")

    running = next(
        (
            s["step_id"]
            for s in pipeline_step_statuses(group_dir)
            if s["status"] == "running"
        ),
        None,
    )
    if running:
        return out("running", step=running)
    return out("running", step=_STEP_BY_STATUS.get(status, receipt.get("from_step")))


def _failed_step_error(group_dir: Path) -> str | None:
    for rec in pipeline_step_statuses(group_dir):
        if rec["status"] == "failed":
            return (
                f"{rec['step_id']}: {rec['error']}" if rec["error"] else rec["step_id"]
            )
    return None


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
