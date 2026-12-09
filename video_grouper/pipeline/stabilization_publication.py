"""Keep a stabilization request bound to its own rendered video and upload.

Each upload of the requested render is one *attempt*, and ends ``published``
(the new upload plays) or ``blocked`` (YouTube will not play it). Results are
applied only to the attempt that started them, so a late answer from an
earlier attempt can never settle a newer one, and an upload receipt is trusted
only when this attempt recorded it. Until a new upload plays, the recording
keeps its previously published video; a blocked attempt restores it.
"""

import logging
import os
import time
from hashlib import file_digest
from pathlib import Path
from uuid import uuid4

from video_grouper.utils.atomic_json import read_json, update_json

logger = logging.getLogger(__name__)

KEY = "stabilization_publication"

#: The only status in which an attempt is still under way.
RENDERED = "rendered"

#: How long a new video that went live is waited on: for the game's
#: publication of it to be sent (and delivered) and TTT's recording to show it.
PUBLICATION_DEADLINE_SECONDS = 24 * 60 * 60
#: How often the game's publication of a new video is tried again when its
#: destination did not take it (e.g. not signed in).
PAGE_RETRY_SECONDS = 15 * 60


def render_stat(path: Path) -> list[int]:
    """Size and modification time: a render unchanged since it was hashed."""
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


def render_identity(path: Path) -> dict[str, str]:
    """Identify the completed output before it becomes eligible for upload."""
    return render_identity_and_stat(path)[0]


def render_identity_and_stat(path: Path) -> tuple[dict[str, str], list[int]]:
    """The render's identity and its size and time, from one open file.

    Raises OSError if the file changed while it was hashed, so a render being
    rewritten is never recorded under the hash of other bytes.
    """
    with path.open("rb") as media:
        before = os.fstat(media.fileno())
        digest = file_digest(media, "sha256").hexdigest()
        after = os.fstat(media.fileno())
    stat = [before.st_size, before.st_mtime_ns]
    if stat != [after.st_size, after.st_mtime_ns]:
        raise OSError(f"{path} changed while it was hashed")
    return {"output_path": str(path.resolve()), "output_sha256": digest}, stat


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
    again; one still under way is followed rather than restarted. A blocked
    attempt that is only being asked about again (:func:`reopen_for_recheck`)
    is not under way: the restart replaces it with a new upload too. The
    previously published video stays recorded as the one to restore if this
    upload is blocked too.
    """
    current = state.get(KEY)
    if (
        not isinstance(current, dict)
        or not active_request_id
        or current.get("request_id") != active_request_id
    ):
        return None
    status = current.get("status")
    rechecking = status == RENDERED and bool(current.get("rechecks"))
    if status == RENDERED and not (rechecking and restart_id != current.get("attempt")):
        return current.get("attempt") or current["request_id"]
    if restart_id and current.get("attempt") == restart_id:
        # This restart was applied before and its attempt has finished (a stop
        # before the restart's receipt was saved): don't upload again.
        return restart_id
    if status not in STARTABLE_STATUSES and not rechecking:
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
        attempt=attempt,
        status=RENDERED,
        video_id=None,
        uploaded_id=None,
        error=None,
        published_at=None,
        page_published=None,
        ack_resends=None,
        recheck_at=None,
        rechecks=None,
        page_tried_at=None,
        result_reported=None,
        result_tried_at=None,
        result_first_tried_at=None,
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


def still_uploads(group_dir: Path, publication: dict | None) -> bool:
    """Just before uploading: True when *publication* (the attempt this upload
    is for, as it was when the pass started) still owns the publication and
    has not been uploaded. False when a restart or a newer request replaced it
    meanwhile: its upload would be refused by bind_upload and left on YouTube,
    and the attempt that replaced it uploads the render itself."""
    if publication is None:
        return True  # an ordinary upload
    current = read_publication(group_dir) or {}
    return _owns(current, publication) and current.get("status") == RENDERED


def bind_upload(state: dict, publication: dict | None, video_id: str) -> bool:
    """In the same write that saves an upload's receipt: mark it as the
    attempt's own, so a stop before the upload returns does not upload the
    render again.

    *publication* is the attempt the upload was made for, as it was when the
    upload started. False when that attempt no longer owns the publication (a
    newer attempt or request replaced it): the receipt must not be recorded as
    the recording's tracked video, or the newer attempt would adopt it.
    """
    if publication is None:
        return True  # an ordinary upload
    current = state.get(KEY) or {}
    if _owns(current, publication) and current.get("status") == RENDERED:
        current["uploaded_id"] = video_id
        return True
    logger.warning(
        "YouTube video %s was uploaded for attempt %s, which was replaced; "
        "not using it (remove it from YouTube if unwanted)",
        video_id,
        publication.get("attempt"),
    )
    return False


def record_upload(group_dir: Path, publication: dict, video_id: str) -> bool:
    """True when *video_id* is this attempt's own upload: its receipt was bound
    to this attempt in the write that saved it.

    Anything else (an upload finishing after its attempt was replaced, a
    receipt this attempt did not record) has its receipt removed, so the
    attempt that owns the recording uploads its own render instead.
    """
    accepted = False

    def mutate(state: dict) -> None:
        nonlocal accepted
        current = state.get(KEY) or {}
        if (
            _owns(current, publication)
            and current.get("status") == RENDERED
            and current.get("uploaded_id") == video_id
        ):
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


def record_outcome(
    group_dir: Path,
    publication: dict,
    *,
    status: str,
    video_id: str | None = None,
    error: str | None = None,
    now: float | None = None,
) -> bool:
    """Apply an upload result only if the same attempt still owns the publication.

    ``published`` needs the attempt's own new upload (never the previous
    video). It leaves the group's status alone: the upload completes the group
    only once the game's publication has been sent or saved for delivery, so a
    failure in between leaves it for recovery. ``blocked`` restores the
    previous video as the recording's tracked video and settles the group
    ``upload_blocked`` (unless a retry or another run was queued during the
    upload); YouTube is asked about the blocked upload again every few hours.
    False when the result was not applied.
    """
    from video_grouper.task_processors.tasks.upload.youtube_upload_task import (
        YOUTUBE_BLOCKED_RECHECK_SECONDS,
        tracked_view_pending,
    )

    if status not in {"published", "blocked"}:
        raise ValueError(f"unknown publication outcome {status!r}")
    now = time.time() if now is None else now
    accepted = False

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
        accepted = True
        if status == "published":
            # When the new video went live: TTT's acknowledgment of it is
            # waited for for a bounded time from here.
            current["published_at"] = now
            return
        current["recheck_at"] = (
            now + YOUTUBE_BLOCKED_RECHECK_SECONDS
            if current.get("uploaded_id")
            else None
        )
        restored = dict(uploaded)
        if current.get("previous_video_id"):
            restored["processed"] = current["previous_video_id"]
        else:
            restored.pop("processed", None)
        state["uploaded_videos"] = restored
        if not tracked_view_pending(state.get("status"), str(group_dir)):
            state["status"] = group_status_for(current)

    update_json(str(group_dir / "state.json"), mutate, strict=True)
    return accepted


def note_page_published(group_dir: Path, video_id: str) -> bool:
    """The game's publication of *video_id* was sent to the recording's
    destination or saved for delivery. Recorded on the publication that went
    live with that video; True if there was one. An ordinary group (no such
    publication) is not written."""
    current = read_publication(group_dir)
    if not current or current.get("video_id") != video_id:
        return False
    noted = False

    def mutate(state: dict) -> None:
        nonlocal noted
        current = state.get(KEY)
        if (
            isinstance(current, dict)
            and current.get("status") == "published"
            and current.get("video_id") == video_id
        ):
            current["page_published"] = True
            noted = True

    update_json(str(group_dir / "state.json"), mutate, strict=True)
    return noted


def hold_unsent_page(group_dir: Path, video_id: str, now: float) -> bool:
    """The game's publication of the new video *video_id* was not sent (its
    destination did not take it). True: keep the group open so it is tried
    again after :data:`PAGE_RETRY_SECONDS` (the attempt time is recorded).
    False: not a requested render's new video, or
    :data:`PUBLICATION_DEADLINE_SECONDS` have passed since it went live (the
    group completes, and the request fails with the reason)."""
    current = read_publication(group_dir)
    if (
        not current
        or current.get("status") != "published"
        or current.get("video_id") != video_id
        or current.get("page_published")
    ):
        return False
    held = False

    def mutate(state: dict) -> None:
        nonlocal held
        current = state.get(KEY)
        if (
            not isinstance(current, dict)
            or current.get("status") != "published"
            or current.get("video_id") != video_id
            or current.get("page_published")
        ):
            return
        published_at = current.get("published_at")
        if (
            isinstance(published_at, int | float)
            and now - published_at >= PUBLICATION_DEADLINE_SECONDS
        ):
            return
        current["page_tried_at"] = now
        held = True

    update_json(str(group_dir / "state.json"), mutate, strict=True)
    return held


def note_result_reported(
    group_dir: Path, publication: dict, delivered: bool, now: float | None = None
) -> None:
    """Record whether the upload step's report of a blocked attempt (the
    recording keeps its previous video) reached the recording's destination,
    and when it was sent (see :func:`kept_video_resend_due`). Its re-checks
    report that again until one has; then they stay quiet while the attempt
    stays blocked. Only the same, still blocked attempt is written."""
    now = time.time() if now is None else now

    def mutate(state: dict) -> None:
        current = state.get(KEY)
        if (
            isinstance(current, dict)
            and _owns(current, publication)
            and current.get("status") == "blocked"
        ):
            current["result_reported"] = delivered
            current["result_tried_at"] = now
            if not isinstance(current.get("result_first_tried_at"), int | float):
                current["result_first_tried_at"] = now

    update_json(str(group_dir / "state.json"), mutate, strict=True)


def kept_video_resend_due(publication: dict, now: float) -> bool | None:
    """For a blocked attempt with nothing uploaded (a render that changed on
    disk, so no re-check repeats its report): whether the report that the
    recording keeps its previous video, which the destination did not take,
    is due to be sent again. At most every :data:`PAGE_RETRY_SECONDS`, and
    not after :data:`PUBLICATION_DEADLINE_SECONDS` from the first try, like
    the game's publication of a new video. None when there is nothing to send
    again (taken, never tried, or an upload whose re-check reports it); False
    when not yet, or no longer, due."""
    if publication.get("result_reported") is not False or publication.get(
        "uploaded_id"
    ):
        return None
    tried = publication.get("result_tried_at")
    first = publication.get("result_first_tried_at")
    if not isinstance(tried, int | float):
        return True  # saved before tries were timed
    if isinstance(first, int | float) and now - first >= PUBLICATION_DEADLINE_SECONDS:
        return False
    return now - tried >= PAGE_RETRY_SECONDS


def page_retry_wait(publication: dict, now: float) -> float | None:
    """Seconds until the game's publication of a published new video that
    was not sent may be tried again; 0 when due, None when there is nothing to
    try again (sent, or never tried)."""
    tried = publication.get("page_tried_at")
    if (
        publication.get("status") != "published"
        or publication.get("page_published")
        or not isinstance(tried, int | float)
    ):
        return None
    return max(0.0, tried + PAGE_RETRY_SECONDS - now)


def reopen_for_recheck(group_dir: Path, publication: dict, now: float) -> dict | None:
    """A blocked attempt whose re-check is due: ask YouTube about its upload
    again, as the ordinary upload does for a blocked game every few hours (a
    released claim then publishes it without a restart). The upload becomes
    the tracked receipt again, unchecked, for the same attempt; the previous
    video is restored once more if it is still blocked. Returns the reopened
    publication, or None if there is nothing to re-check or it changed."""
    reopened = None

    def mutate(state: dict) -> None:
        nonlocal reopened
        current = state.get(KEY) or {}
        uploaded_id = current.get("uploaded_id")
        recheck_at = current.get("recheck_at")
        if (
            not _owns(current, publication)
            or current.get("status") != "blocked"
            or not uploaded_id
            or not isinstance(recheck_at, int | float)
            or recheck_at > now
        ):
            return
        current.update(
            status=RENDERED,
            error=None,
            recheck_at=None,
            rechecks=int(current.get("rechecks") or 0) + 1,
        )
        state["uploaded_videos"] = {
            **(state.get("uploaded_videos") or {}),
            "processed": uploaded_id,
        }
        state["youtube_availability"] = None
        reopened = dict(current)

    update_json(str(group_dir / "state.json"), mutate, strict=True)
    return reopened


def note_ack_resend(group_dir: Path, publication: dict) -> int | None:
    """Count one more re-send of the new video to TTT for this attempt; the
    new count, or None if the attempt no longer owns the publication."""
    count = None

    def mutate(state: dict) -> None:
        nonlocal count
        current = state.get(KEY) or {}
        if not _owns(current, publication) or current.get("status") != "published":
            return
        count = int(current.get("ack_resends") or 0) + 1
        current["ack_resends"] = count

    update_json(str(group_dir / "state.json"), mutate, strict=True)
    return count
