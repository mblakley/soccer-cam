"""Keep a stabilization request bound to its own rendered video and upload.

Each upload of the requested render is one *attempt*, and ends ``published``
(the new upload plays) or ``blocked`` (YouTube will not play it). Results are
applied only to the attempt that started them, so a late answer from an
earlier attempt can never settle a newer one, and an upload receipt is trusted
only when this attempt recorded it. Until a new upload plays, the recording
keeps its previously published video; a blocked attempt restores it.
"""

from hashlib import file_digest
from pathlib import Path
from uuid import uuid4

from video_grouper.utils.atomic_json import read_json, update_json

KEY = "stabilization_publication"

#: The only status in which an attempt is still under way.
RENDERED = "rendered"


def render_stat(path: Path) -> list[int]:
    """Size and modification time: a render unchanged since it was hashed."""
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


def render_identity(path: Path) -> dict[str, str]:
    """Identify the completed output before it becomes eligible for upload."""
    with path.open("rb") as media:
        return {
            "output_path": str(path.resolve()),
            "output_sha256": file_digest(media, "sha256").hexdigest(),
        }


def prepare_publication(
    state: dict, request_id: str, rendered: dict[str, str], *, upload: bool
) -> None:
    """Use a fresh tracked upload while retaining the previously published ID.

    The same request and render again (a re-run that produced identical bytes)
    leaves the publication as it is.
    """
    identity = {"request_id": request_id, **rendered}
    previous = state.get(KEY) or {}
    if all(previous.get(key) == value for key, value in identity.items()):
        return
    uploaded = dict(state.get("uploaded_videos") or {})
    tracked_id = uploaded.get("processed")
    if previous and previous.get("status") in {RENDERED, "blocked"}:
        tracked_id = previous.get("previous_video_id")
    if not upload:
        state[KEY] = {**identity, "previous_video_id": tracked_id, "status": "local"}
        return
    state[KEY] = {
        **identity,
        "attempt": request_id,
        "previous_video_id": tracked_id,
        "status": RENDERED,
    }
    uploaded.pop("processed", None)
    state["uploaded_videos"] = uploaded
    state["youtube_availability"] = None


def group_status_for(publication: dict) -> str:
    """The group status that matches the publication's state."""
    status = publication.get("status")
    if status == "published":
        return "complete"
    if status == "blocked":
        return "upload_blocked"
    return "pipeline_complete"


def restart_upload(
    state: dict, active_request_id: str | None, restart_id: str | None
) -> str | None:
    """Apply a restart from the Upload step to the requested render's publication.

    Returns the attempt the restart now waits on, or None when no request-bound
    publication is open (the ordinary restart applies). A blocked attempt is
    replaced by a new one, keyed by *restart_id*, that uploads the same render
    again; one still under way is followed rather than restarted. The previously
    published video stays recorded as the one to restore if this upload is
    blocked too.
    """
    current = state.get(KEY)
    if (
        not isinstance(current, dict)
        or not active_request_id
        or current.get("request_id") != active_request_id
    ):
        return None
    status = current.get("status")
    if status == RENDERED:
        return current.get("attempt") or current["request_id"]
    if status not in STARTABLE_STATUSES:
        return None
    return start_attempt(state, restart_id or f"local-{uuid4().hex}")


#: A publication a new upload attempt can start from: a blocked upload, or a
#: render made while YouTube uploads were turned off.
STARTABLE_STATUSES = frozenset({"blocked", "local"})


def start_attempt(state: dict, attempt: str) -> str:
    """Start uploading the requested render as *attempt*.

    The tracked receipt (the previous video, which a blocked attempt restored)
    is set aside; ``previous_video_id`` keeps it to restore if this attempt is
    blocked too.
    """
    current = state[KEY]
    current.update(
        attempt=attempt, status=RENDERED, video_id=None, uploaded_id=None, error=None
    )
    uploaded = dict(state.get("uploaded_videos") or {})
    uploaded.pop("processed", None)
    state["uploaded_videos"] = uploaded
    state["youtube_availability"] = None
    return attempt


def start_local_upload(group_dir: Path, publication: dict) -> dict | None:
    """Uploads are on now: start the first attempt of a render made while they
    were off. Returns the publication as started, or None if it changed."""
    started = None

    def mutate(state: dict) -> None:
        nonlocal started
        current = state.get(KEY) or {}
        if current.get("status") != "local" or any(
            current.get(k) != publication.get(k)
            for k in ("request_id", "output_sha256")
        ):
            return
        start_attempt(state, current["request_id"])
        started = dict(current)

    update_json(str(group_dir / "state.json"), mutate, strict=True)
    return started


def read_publication(group_dir: Path) -> dict | None:
    state = read_json(str(group_dir / "state.json"))
    publication = state.get(KEY) if isinstance(state, dict) else None
    return (
        publication
        if isinstance(publication, dict) and publication.get("request_id")
        else None
    )


def _owns(current: dict, publication: dict) -> bool:
    return all(
        current.get(k) == publication.get(k)
        for k in ("request_id", "output_sha256", "attempt")
    )


def bind_upload(state: dict, publication: dict | None, video_id: str) -> None:
    """In the same write that saves an upload's receipt: mark it as this
    attempt's own, so a stop before the upload returns does not upload the
    render again. Nothing is bound for an attempt that was replaced."""
    current = state.get(KEY) or {}
    if (
        publication
        and _owns(current, publication)
        and current.get("status") == RENDERED
    ):
        current["uploaded_id"] = video_id


def record_upload(group_dir: Path, publication: dict, video_id: str) -> bool:
    """Record that this attempt uploaded *video_id*.

    An upload finishing after its attempt was replaced leaves its receipt in
    ``uploaded_videos``; that receipt is removed here so the attempt that now
    owns the recording uploads its own render instead of adopting it.
    """
    accepted = False

    def mutate(state: dict) -> None:
        nonlocal accepted
        current = state.get(KEY) or {}
        if _owns(current, publication) and current.get("status") == RENDERED:
            current["uploaded_id"] = video_id
            accepted = True
            return
        uploaded = state.get("uploaded_videos") or {}
        if uploaded.get("processed") == video_id:
            uploaded.pop("processed")
            state["youtube_availability"] = None

    update_json(str(group_dir / "state.json"), mutate, strict=True)
    return accepted


def drop_untrusted_upload(group_dir: Path, publication: dict) -> bool:
    """True when the tracked upload receipt is this attempt's own upload.

    A receipt this attempt did not record (an earlier attempt's or request's
    upload that finished after this attempt began) is removed, so the requested
    render is uploaded instead of an older video being adopted as it.
    """
    trusted = False

    def mutate(state: dict) -> None:
        nonlocal trusted
        current = state.get(KEY) or {}
        uploaded = state.get("uploaded_videos") or {}
        processed = uploaded.get("processed")
        if not processed or not _owns(current, publication):
            return
        if processed == current.get("uploaded_id"):
            trusted = True
            return
        uploaded.pop("processed")
        state["youtube_availability"] = None

    update_json(str(group_dir / "state.json"), mutate, strict=True)
    return trusted


#: record_outcome: the result was applied and the group settled with it.
SETTLED = "settled"
#: record_outcome: the result was applied, but a retry or another run was
#: queued meanwhile, so the group's status is left to that run.
RECORDED = "recorded"


def record_outcome(
    group_dir: Path,
    publication: dict,
    *,
    status: str,
    video_id: str | None = None,
    error: str | None = None,
) -> str | None:
    """Apply an upload result only if the same attempt still owns the publication.

    ``published`` needs the attempt's own new upload (never the previous
    video); it completes the group. ``blocked`` restores the previous video as
    the recording's tracked video. Returns None when the result was not
    applied, else :data:`SETTLED` or :data:`RECORDED` (the group's status was
    left alone because a retry or another run was queued during the upload).
    """
    from video_grouper.task_processors.tasks.upload.youtube_upload_task import (
        tracked_view_pending,
    )

    if status not in {"published", "blocked"}:
        raise ValueError(f"unknown publication outcome {status!r}")
    accepted: str | None = None

    def mutate(state: dict) -> None:
        nonlocal accepted
        current = state.get(KEY) or {}
        if not _owns(current, publication) or current.get("status") != RENDERED:
            return
        uploaded = state.get("uploaded_videos") or {}
        if status == "published" and (
            not video_id
            or video_id == current.get("previous_video_id")
            or video_id != current.get("uploaded_id")
            or uploaded.get("processed") != video_id
        ):
            return
        current.update(status=status, video_id=video_id, error=error)
        if status == "blocked":
            restored = dict(uploaded)
            if current.get("previous_video_id"):
                restored["processed"] = current["previous_video_id"]
            else:
                restored.pop("processed", None)
            state["uploaded_videos"] = restored
        if tracked_view_pending(state.get("status"), str(group_dir)):
            accepted = RECORDED
            return
        state["status"] = group_status_for(current)
        accepted = SETTLED

    update_json(str(group_dir / "state.json"), mutate, strict=True)
    return accepted
