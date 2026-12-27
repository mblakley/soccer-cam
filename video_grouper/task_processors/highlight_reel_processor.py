"""Highlight reel processor — renders pending reels locally and uploads the
combined video to YouTube.

Phase 2 of the highlight-reel pipeline. Phase 1 (in-app preview that chains
existing YouTube clips by timestamp) is shipped on the TTT side; this
processor handles the external-share path that produces a single shareable
YouTube URL.

Reels arrive from the work source (``IWorkSource``, kind ``highlight_reel``)
via the work poller. Per-reel flow, every report through the same port:

1. ``details`` -> the reel's ordered clips. Each clip carries the
   ``recording_group_dir`` of its source recording.
2. Resolve every clip's source video locally (see ``reel_source_for``): the
   broadcast (ball-following) ``<slug>.mp4`` once it has finished rendering
   from the current trim, else the trimmed full-field ``<slug>-raw.mp4`` (also
   for clips a coach cut from the full-field upload). If any source is missing
   on this install, report ``blocked`` (once) and skip the reel WITHOUT
   claiming — another camera-manager may have it.
3. ``claim`` (None = another camera-manager has it: skip), then ``details`` again: the
   clips may have changed since step 1 (a tag moved to another player). From the claim on,
   TTT ends it when a clip leaves the reel, or asks for another render.
4. Trim each clip from that video using the clip's offsets (``progress`` per
   stage).
5. Concatenate via the existing ``HighlightCompilationTask`` (FFmpeg concat
   demuxer).
6. Upload to YouTube under the user's OAuth (privacy=unlisted) — unless
   ``latest`` shows a previous run already uploaded it.
7. ``complete`` with file_path + youtube_video_id, or ``fail`` on any
   exception after the claim.

A render that stops part-way (a crash, a restart, sleep) resumes: the listing includes this install's own unfinished reels, TTT gives
a reel back to the install holding its claim, and a render receipt in
``<storage>/highlights/receipts/<reel id>.json`` (the same clips) skips what
already happened: an upload whose id is in it is reported, not repeated; a
rendered cut still on disk is uploaded, not cut again. The receipt goes once
TTT has the result. Meanwhile TTT keeps the claim alive from the progress
reports and, if they stop, hands the reel back to pending (failed after two).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import shutil
import tempfile
import threading
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from ..integrations.device_link import WORK, RemoteChanges, Version
from ..integrations.work import HIGHLIGHT_REEL, IWorkSource, WorkItem
from ..integrations.work.sources.null import NullWorkSource
from ..utils.config import Config
from ..utils.ffmpeg_utils import trim_video
from ..utils.youtube_upload import (
    SMALL_UPLOAD_CHUNK,
    UploadAbortedError,
    UploadSessionUnknownError,
    YouTubeQuotaError,
    YouTubeUploadRejectedError,
    seconds_to_quota_reset,
)
from .base_queue_processor import QueueProcessor
from .queue_type import QueueType
from .recording_locator import (
    ready_broadcast_for,
    resolve_recording_dir,
    trimmed_raw_for,
)
from .tasks.clips.highlight_compilation_task import HighlightCompilationTask
from .tasks.ttt.highlight_reel_task import HighlightReelTask

logger = logging.getLogger(__name__)


class ClaimLostError(Exception):
    """This install can't show it still holds the reel's claim: nothing more is uploaded or
    reported for this run. ``conflict``: TTT said so (409); otherwise the check itself
    failed and the claim may still be ours."""

    def __init__(self, message: str, *, conflict: bool):
        super().__init__(message)
        self.conflict = conflict


class ChannelChangedError(Exception):
    """The install is signed in to another YouTube channel than the one this reel's earlier
    upload went to: that upload can't be looked for, so nothing is uploaded."""


def _parse_time(value) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _is_conflict(exc: BaseException) -> bool:
    return getattr(exc, "status_code", None) == 409


def reel_source_for(recording_dir: str, clip: dict) -> str | None:
    """The local video a reel clip is cut from.

    Decided 2026-11-26 (training/docs/DECISIONS.md): moment clips and reels come
    from the broadcast (ball-following) view. Both clip kinds carry offsets on
    the trimmed, game-clock timeline: moment clips are placed from each tag's
    trimmed offset (ClipDiscoveryProcessor), and game clips are cut by a coach
    on the uploaded game video. So:

    - a game clip cut from the full-field upload (``video_type`` ``full`` or
      ``raw``) comes from the trimmed full-field ``<slug>-raw.mp4``;
    - everything else comes from the broadcast ``<slug>.mp4`` once it has
      finished rendering from this trim, else ``<slug>-raw.mp4`` (same
      timeline). The raw path is the exact one the game's match info names.

    Never ``combined.mp4``: it is untrimmed, so these offsets would land early
    by the length of the trimmed-off pre-game footage. Reels were cut from it
    until 2026-11-27.
    """
    raw = trimmed_raw_for(recording_dir)
    if raw is None:
        return None
    if clip.get("video_type") in _FULL_FIELD_TYPES:
        return raw
    return ready_broadcast_for(raw, recording_dir)


# Changes whenever the same clips would cut to a different video (trim, join, encode or overlay
# settings). It is part of the render's identity: an upload of an older cut is never taken for
# this one.
RENDER_VERSION = "stream-copy-1"


# Bytes read at each of the start, middle and end of a source for its fingerprint.
_FINGERPRINT_SAMPLE = 1024 * 1024


def source_fingerprint(path: str) -> str:
    """The source's content, as far as a render is concerned: its size and a hash of 1 MiB at
    its start, middle and end. Not its name or modification time: a file renamed or touched is
    the same source, and one rendered again in place (another encode) is another."""
    with open(path, "rb") as f:
        size = f.seek(0, os.SEEK_END)  # of the file read, not a separate lookup
        digest = hashlib.sha256(str(size).encode("ascii"))
        for offset in (0, max(size // 2 - _FINGERPRINT_SAMPLE // 2, 0), size):
            f.seek(max(min(offset, size - _FINGERPRINT_SAMPLE), 0))
            digest.update(f.read(_FINGERPRINT_SAMPLE))
    return digest.hexdigest()[:16]


def render_identity(
    resolved_sources: list[tuple[dict, str]],
    extract_offsets,
    replacing: str | None = None,
) -> str:
    """What this render makes: each clip (its id names its recording), where it's cut, the
    content it is cut from (``source_fingerprint``), the renderer, and the video it replaces
    (``replacing``: the reel's accepted video a re-render supersedes, None for a first render).

    An upload of the same render is found again by it even after a source was renamed or
    touched; a source corrected in place makes another render. Each render request replaces
    the video the one before produced, so a third render of identical clips never takes the
    first render's video for its own (it replaces the second's). Reads the sources: call it off
    the event loop."""
    prints: dict[str, str] = {}
    parts = []
    for clip, source in resolved_sources:
        if source not in prints:
            prints[source] = source_fingerprint(source)
        parts.append(
            [
                str(clip.get("id")),
                *(round(float(x), 3) for x in extract_offsets(clip)),
                prints[source],
            ]
        )
    identity: list = [RENDER_VERSION, parts]
    if replacing:
        identity.append(["replacing", replacing])
    digest = hashlib.sha256(json.dumps(identity).encode("utf-8"))
    return digest.hexdigest()[:16]


def cut_list(
    resolved_sources: list[tuple[dict, str]],
    extract_offsets,
    replacing: str | None = None,
) -> str:
    """What the render cuts, without the source bytes: the clips, where each is cut, and the
    video it replaces. Two renders with the same cut list in one request are the same reel cut
    from different copies of a source, and either one's upload is the request's video."""
    parts = [
        [str(clip.get("id")), *(round(float(x), 3) for x in extract_offsets(clip))]
        for clip, _ in resolved_sources
    ]
    identity: list = [RENDER_VERSION, parts, replacing]
    return hashlib.sha256(json.dumps(identity).encode("utf-8")).hexdigest()[:16]


def upload_marker(reel_id: str, render_id: str) -> str:
    """The tag every upload of this render carries, so it can be found on the channel."""
    return f"soccercam-reel-{reel_id}-{render_id}"


def _clips_signature(resolved_sources: list[tuple[dict, str]], extract_offsets) -> list:
    """The sources as they are now, to tell whether a cut on disk can be uploaded again (a
    source rendered again at the same path is another cut). Says nothing about uploads."""
    signature = []
    for clip, source in resolved_sources:
        try:
            stat = os.stat(source)
            version = [stat.st_size, stat.st_mtime_ns]
        except OSError:
            version = [None, None]
        signature.append(
            [str(clip.get("id")), *extract_offsets(clip), str(source), *version]
        )
    return signature


def _receipt_path(storage_path: str, reel_id: str) -> Path:
    return Path(storage_path) / "highlights" / "receipts" / f"{reel_id}.json"


def _shared(op, attempts: int = 20):
    """Run a receipt read or replace, retrying a Windows sharing violation (another thread is
    replacing or reading the same file this instant) for up to about a second."""
    for attempt in range(attempts):
        try:
            return op()
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.05)


def load_render_receipt(storage_path: str, reel_id: str) -> dict:
    """The reel's receipt as saved ({} if there is none).

    A receipt that is there but can't be read raises (it may record an upload). One that
    reads but isn't a receipt (corrupt) is moved aside, kept, and reported as
    ``{"unreadable": True}``: what it recorded is unknown, so the next upload first looks for
    an earlier one on the channel."""
    path = _receipt_path(storage_path, reel_id)
    try:
        text = _shared(lambda: path.read_text("utf-8"))
    except FileNotFoundError:
        return {}
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except ValueError:
        pass
    aside = path.with_name(f"{reel_id}.unreadable-{time.time_ns()}")
    _shared(lambda: os.replace(path, aside))
    # Keep the newest few for diagnosis, so a receipt that keeps going bad can't fill the disk;
    # never one whose text names an upload or session (it may be the only record of one).
    for old in sorted(path.parent.glob(f"{reel_id}.unreadable-*"))[:-KEEP_UNREADABLE]:
        try:
            raw = old.read_bytes()
        except OSError:
            continue
        if b"upload_session" in raw or b"youtube_video_id" in raw:
            continue
        old.unlink(missing_ok=True)
    logger.warning(
        "HIGHLIGHT_REEL: reel %s's receipt was corrupt; kept as %s, and the channel is"
        " checked for an earlier upload before uploading",
        reel_id,
        aside.name,
    )
    return {"unreadable": True}


# Bounds on what a receipt keeps across renders. Only entries whose upload TTT has taken are
# ever dropped; one with an id or a session TTT never took may be the only record of an
# upload, and is kept. Rejected ids, which keep YouTube's rejections out of every later render,
# aren't bounded at all.
KEEP_UNREADABLE = 3
KEEP_SUPERSEDED = 20


def _same_request_entries(receipt: dict) -> list[dict]:
    """Earlier attempts of this render request that cut the same clips (``cut_list``)."""
    if not receipt.get("request") or not receipt.get("cut_list"):
        return []
    return [
        e
        for e in receipt.get("superseded") or []
        if isinstance(e, dict)
        and e.get("request") == receipt["request"]
        and e.get("cut_list") == receipt["cut_list"]
    ]


def _bounded(receipt: dict) -> dict:
    entries = receipt.get("superseded")
    if isinstance(entries, list) and len(entries) > KEEP_SUPERSEDED:
        # Only an entry TTT has taken is settled; any other may name the only record of an
        # upload, and is kept.
        settled = [
            e for e in entries if isinstance(e, dict) and e.get("acknowledged_at")
        ]
        drop = set(map(id, settled[: max(len(entries) - KEEP_SUPERSEDED, 0)]))
        if drop:
            logger.info(
                "HIGHLIGHT_REEL: receipt for render %s: dropping the %d oldest settled"
                " superseded entries",
                receipt.get("render"),
                len(drop),
            )
            receipt["superseded"] = [e for e in entries if id(e) not in drop]
    return receipt


def receipt_for_render(saved: dict, render_id: str, cuts: str | None = None) -> dict:
    """The receipt this render works from.

    The saved one if it is for this render and TTT hasn't taken its result. Otherwise a new
    one that keeps what must outlive a render: the ids YouTube rejected, and any upload or
    session an earlier render left unrecorded (``superseded``; dropped only once TTT has taken
    that upload). ``request`` names the render request: it carries over until TTT takes a
    result, as TTT's own record of the request's attempts does. ``cuts``: this render's
    ``cut_list``."""
    if saved.get("render") == render_id and not saved.get("acknowledged_at"):
        kept = dict(saved)
        kept.setdefault("request", uuid.uuid4().hex)
        if cuts:
            kept.setdefault("cut_list", cuts)
        return kept
    request = (
        saved.get("request") or uuid.uuid4().hex
        if not saved.get("acknowledged_at")
        else uuid.uuid4().hex
    )
    fresh: dict = {
        "render": render_id,
        "request": request,
        "rejected": list(saved.get("rejected") or []),
        "superseded": list(saved.get("superseded") or []),
    }
    if cuts:
        fresh["cut_list"] = cuts
    if saved.get("unreadable"):
        fresh["unreadable"] = True
    if not saved.get("acknowledged_at") and _holds_unrecorded_work(saved):
        entry = {
            k: saved[k]
            for k in (
                "render",
                "youtube_video_id",
                "upload_session",
                "session_cut",
                "channel",
                "cut_list",
            )
            if saved.get(k)
        }
        entry["request"] = request
        entry["acknowledged_at"] = None
        fresh["superseded"].append(entry)
    if saved.get("channel") and not fresh.get("channel"):
        fresh["channel"] = saved["channel"]
    if saved.get("pinned_sources") and not saved.get("acknowledged_at"):
        fresh["pinned_sources"] = dict(saved["pinned_sources"])
    return _bounded(fresh)


def write_render_receipt(storage_path: str, reel_id: str, data: dict) -> None:
    """Atomically and durably replace the receipt (flushed to disk before the rename)."""
    path = _receipt_path(storage_path, reel_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps(data))
        f.flush()
        os.fsync(f.fileno())
    _shared(lambda: os.replace(tmp, path))


def note_render_receipt(storage_path: str, reel_id: str, data: dict) -> bool:
    """Write the receipt, logging instead of raising: the render or upload it records has
    already happened, and failing it now would only make the next run do it again."""
    try:
        write_render_receipt(storage_path, reel_id, data)
        return True
    except Exception as exc:
        logger.warning(
            "HIGHLIGHT_REEL: could not write the receipt for %s: %s", reel_id, exc
        )
        return False


def reject_in_receipt(receipt: dict, video_id: str) -> None:
    """Record that YouTube rejected (or discarded) ``video_id``: it is never reported, reused
    or adopted again, and the upload record goes with it."""
    if video_id not in receipt.setdefault("rejected", []):
        receipt["rejected"].append(video_id)
    # The cut may be why: the next run cuts again.
    for key in (
        "youtube_video_id",
        "upload_session",
        "session_cut",
        "upload_chunk",
        "settled",
        "rendered",
        "size",
        "sources",
    ):
        receipt.pop(key, None)


def acknowledge_render_receipt(storage_path: str, reel_id: str) -> None:
    """TTT has the result: mark the receipt, so the cut is kept a while and then pruned."""
    path = _receipt_path(storage_path, reel_id)
    try:
        data = json.loads(path.read_text("utf-8"))
        if not isinstance(data, dict):
            data = {}
    except (OSError, ValueError):
        data = {}
    now = datetime.now(UTC).isoformat()
    taken = data.get("youtube_video_id")
    for entry in data.get("superseded") or []:
        # An earlier attempt's upload is settled once TTT has taken it (a resume reported it).
        if isinstance(entry, dict) and taken and entry.get("youtube_video_id") == taken:
            entry["acknowledged_at"] = now
    note_render_receipt(storage_path, reel_id, {**data, "acknowledged_at": now})


def _reel_id(name: str) -> str | None:
    """``name`` if it is a reel id (a UUID in canonical form), else None. The prune acts only
    on these: anything else in highlights/ is not ours to delete."""
    try:
        return name if str(uuid.UUID(name)) == name.lower() else None
    except ValueError:
        return None


def _holds_unrecorded_work(data: dict) -> bool:
    """An upload TTT hasn't recorded, or one that may be in flight: deleting the receipt
    would let the next render upload the reel again."""
    return bool(data.get("youtube_video_id") or data.get("upload_session"))


def _is_link(path: Path) -> bool:
    """A symlink or (Windows) a junction: the prune never follows one."""
    return path.is_symlink() or path.is_junction()


def prune_highlight_cuts(
    storage_path: str,
    retention_days: int,
    live_reel_ids: set[str],
    now: float | None = None,
) -> list[str]:
    """Delete reel cut folders (and their receipts) TTT acknowledged more than
    ``retention_days`` ago, and orphans: a receipt not acknowledged, or a cut folder with no
    receipt, older than that and for no reel this install has queued.

    Only names that are reel ids are touched, and only folders directly inside highlights/;
    nothing is pruned through a symlink or junction. Always kept, with its cut: a receipt that
    can't be read (reported), one holding an upload TTT hasn't recorded or one in flight, and
    one recording an earlier render's upload or session (``superseded``). Returns the reel ids
    deleted; logs each."""
    top = Path(storage_path) / "highlights"
    if _is_link(top) or _is_link(top / "receipts"):
        logger.warning(
            "HIGHLIGHT_REEL: not pruning reel cuts: %s or its receipts is a link", top
        )
        return []
    root = top.resolve()
    receipts = root / "receipts"
    cutoff = (time.time() if now is None else now) - retention_days * 86400
    deleted: list[str] = []

    def _delete(reel_id: str, why: str) -> None:
        link = root / reel_id
        folder = link.resolve()
        if _is_link(link) or folder.parent != root or folder.name != reel_id:
            logger.warning("HIGHLIGHT_REEL: not pruning %s: outside %s", link, root)
            return
        if folder.is_dir():
            shutil.rmtree(folder)
        (receipts / f"{reel_id}.json").unlink(missing_ok=True)
        logger.info(
            "HIGHLIGHT_REEL: deleted the local cut of reel %s (%s)", reel_id, why
        )
        deleted.append(reel_id)

    seen: set[str] = set()
    if receipts.is_dir():
        # A receipt moved aside as unreadable may have recorded an upload: its reel's cut is
        # kept, never treated as an orphan.
        for path in receipts.glob("*.unreadable-*"):
            reel_id = _reel_id(path.name.split(".", 1)[0])
            if reel_id is not None and reel_id not in seen:
                seen.add(reel_id)
                logger.info(
                    "HIGHLIGHT_REEL: keeping reel %s's cut: an unreadable receipt of it is"
                    " kept (%s)",
                    reel_id,
                    path.name,
                )
        for path in receipts.glob("*.json"):
            reel_id = _reel_id(path.stem)
            if reel_id is None:
                continue
            if reel_id in seen:
                continue  # an unreadable receipt of it is kept: so is its cut
            seen.add(reel_id)
            if reel_id in live_reel_ids:
                continue
            try:
                data = json.loads(path.read_text("utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("not an object")
                acked = data.get("acknowledged_at")
                stamp = (
                    datetime.fromisoformat(acked).timestamp()
                    if acked
                    else path.stat().st_mtime
                )
            except (OSError, ValueError, TypeError) as exc:
                logger.warning(
                    "HIGHLIGHT_REEL: keeping reel %s's cut: its receipt can't be read (%s)",
                    reel_id,
                    exc,
                )
                continue
            if not acked and _holds_unrecorded_work(data):
                logger.info(
                    "HIGHLIGHT_REEL: keeping reel %s's cut: its upload isn't recorded yet",
                    reel_id,
                )
                continue
            if data.get("superseded"):
                # It records an earlier render's upload or session TTT never took; its cut may
                # be the file that session was sending. Both stay.
                logger.info(
                    "HIGHLIGHT_REEL: keeping reel %s's cut and receipt: it records an earlier"
                    " render's upload",
                    reel_id,
                )
                continue
            if stamp < cutoff:
                _delete(
                    reel_id,
                    f"result recorded over {retention_days} days ago"
                    if acked
                    else f"no live reel, unfinished for over {retention_days} days",
                )
    if root.is_dir():
        for folder in root.iterdir():
            reel_id = _reel_id(folder.name)
            if (
                reel_id is not None
                and folder.is_dir()
                and not _is_link(folder)
                and reel_id not in seen
                and reel_id not in live_reel_ids
                and folder.stat().st_mtime < cutoff
            ):
                _delete(
                    reel_id, f"no receipt or live reel for over {retention_days} days"
                )
    return deleted


def _rendered_cut(receipt: dict) -> str | None:
    """The receipt's rendered cut, if it is still the file that was rendered."""
    path, size = receipt.get("rendered"), receipt.get("size")
    try:
        if path and size is not None and os.path.getsize(path) == size:
            return path
    except OSError:
        pass
    return None


def _revision(reel: dict) -> tuple:
    """The listed fields that change when a reel is retried or re-rendered."""
    return (reel.get("retry_count"), reel.get("rerender_requested"))


# TTT game_videos.video_type values that mean the full-field (panorama) upload.
_FULL_FIELD_TYPES = ("full", "raw")


class HighlightReelProcessor(QueueProcessor):
    """Drains the highlight-reel queue. ``process_item`` runs the
    full trim → concat → upload flow under the shared ``ram_heavy``
    gate so FFmpeg work can't overlap the main pipeline's render
    step.

    The "source not local" skip-and-don't-claim path used to live in
    the polling loop; it now happens in ``process_item`` (the
    processor sees an item the poller already enqueued and returns).

    The reel stays pending upstream (another install may hold its footage),
    so every work listing returns it again. Its clips are remembered and
    re-checked against local files without asking TTT; they are fetched again
    when their footage turns up here, when the reel is retried or re-rendered,
    or when the work counter moved since they were fetched (an edit to the
    reel's clips moves it; the listing itself does not show one).
    """

    # Stop an upload that has gone this long without TTT confirming the claim: the reel's
    # lease is 20 minutes, so another install could hold it after that.
    LEASE_GUARD_SECONDS = 600
    # When an earlier attempt's outcome is unknown and the channel shows nothing yet, look
    # again after these waits before uploading (a new upload can take a moment to appear).
    SCAN_WAITS: tuple[float, ...] = (40.0, 40.0, 40.0)
    # How long to wait before trying a reel again when YouTube couldn't tell whether an
    # earlier upload finished (and didn't say how long to wait).
    RETRY_UNKNOWN_SECONDS = 60
    # While a reel is cut or uploaded, its lease is renewed this often, whatever a chunk is
    # doing (a slow line can take minutes over one).
    HEARTBEAT_SECONDS = 60
    # Chunks are sized to take about this long at the measured rate: well under half the
    # 20-minute lease, so the claim is checked again long before it could lapse.
    CHUNK_SECONDS = 120.0
    # Each chunk is sent only after TTT took a progress report for it; one that fails is tried
    # this many times, this far apart, before the upload stops (to resume later).
    CHUNK_REPORT_TRIES = 3
    CHUNK_REPORT_RETRY_SECONDS = 10.0
    # Stopped (cancelled) mid-upload, the run waits up to this long for the upload thread to
    # stop at its next check, so no chunk is sent after the run is gone.
    CANCEL_WAIT_SECONDS = 300.0
    # A reel whose outcome stays unknown is tried again after RETRY_UNKNOWN_SECONDS, doubling
    # each time up to this (each try may read the channel's uploads: quota).
    RETRY_UNKNOWN_MAX_SECONDS = 3600.0

    def __init__(
        self,
        storage_path: str,
        config: Config,
        work: IWorkSource | None = None,
        youtube_uploader=None,
        resource_manager=None,
        changes: RemoteChanges | None = None,
    ):
        super().__init__(storage_path, config)
        self.changes = changes if changes is not None else RemoteChanges()
        self.work: IWorkSource = work or NullWorkSource()
        self.youtube_uploader = youtube_uploader
        self.resource_manager = resource_manager
        # Suppress repeat "skipped — source not local" logs across
        # retries. Used by `_process_reel_from_clips`.
        self._already_skipped: set[str] = set()
        # reel id -> (clips, the reel's revision, the work counter when
        # fetched) for reels this install could not render.
        self._unrenderable: dict[str, tuple[list[dict], tuple, Version]] = {}
        # Reels whose progress report TTT refused (409): the claim ended, so the render must
        # not upload.
        self._claim_lost: set[str] = set()
        # Reels this install claimed whose result (complete or fail) TTT hasn't taken yet. The
        # poller lists work again while any are left (``unsettled_reels``), so a run whose
        # reports both failed is picked up again instead of waiting for its lease to run out
        # unseen.
        self._unsettled: set[str] = set()
        # reel id -> monotonic time before which it isn't tried again (an upload outcome
        # YouTube couldn't tell yet).
        self._not_before: dict[str, float] = {}
        # reel id -> unknown outcomes in a row (for the back-off).
        self._unknown_streak: dict[str, int] = {}
        # Reels whose upload thread is still running (a cancelled run waits CANCEL_WAIT_SECONDS
        # for it; past that it stops at its next check, after the chunk in flight). A run of
        # such a reel uploads nothing until the thread is gone: two threads never send on one
        # session.
        self._uploading: set[str] = set()

    def unsettled_reels(self) -> set[str]:
        return set(self._unsettled)

    def forget_unlisted(self, listed: set[str]) -> None:
        """A complete listing no longer holds these reels (settled or deleted elsewhere)."""
        for reel_id in self._unsettled - listed:
            logger.info(
                "HIGHLIGHT_REEL: reel %s is no longer listed; stopped tracking it",
                reel_id,
            )
            self._unsettled.discard(reel_id)

    async def start(self) -> None:
        await super().start()
        # A quiet point: the saved queue is loaded, nothing has started rendering yet.
        live = set(self._queued_items)
        retention = self.config.storage.highlight_cut_retention_days
        try:
            await asyncio.to_thread(
                prune_highlight_cuts, self.storage_path, retention, live
            )
        except Exception as exc:
            logger.warning("HIGHLIGHT_REEL: pruning old reel cuts failed: %s", exc)

    def _still_unrenderable(self, reel: dict) -> bool:
        """The reel was found unrenderable and nothing says that has changed.
        Local files only: no request."""
        known = self._unrenderable.get(reel["id"])
        if known is None:
            return False
        clips, revision, version = known
        if (
            _revision(reel) != revision
            or version != self.changes.version(WORK)
            or (clips and all(self._clip_source(clip) for clip in clips))
        ):
            del self._unrenderable[reel["id"]]
            return False
        return True

    def _clip_source(self, clip: dict) -> str | None:
        recording_dir = resolve_recording_dir(
            self.storage_path, clip.get("recording_group_dir")
        )
        return reel_source_for(recording_dir, clip) if recording_dir else None

    def _remember_unrenderable(
        self, reel: dict, clips: list[dict], version: Version
    ) -> None:
        """Remember ``clips`` as fetched at work counter ``version``, taken
        before the request: a change that lands while it is in flight then
        leaves the entry stale (fetched again), instead of filing an old answer
        under the new counter."""
        current = self.changes.version(WORK)
        # A reel that stops being listed (rendered elsewhere, deleted) is never
        # asked about again: drop what an older counter made stale.
        for reel_id, (_, _, seen) in list(self._unrenderable.items()):
            if seen != current:
                del self._unrenderable[reel_id]
        self._unrenderable[reel["id"]] = (clips, _revision(reel), version)

    @property
    def queue_type(self) -> QueueType:
        return QueueType.TTT_HIGHLIGHT_REEL

    def get_item_key(self, item: HighlightReelTask) -> str:
        return item.ttt_id

    async def process_item(self, item: HighlightReelTask) -> None:
        if self.youtube_uploader is None:
            raise RuntimeError("HighlightReelProcessor needs a youtube_uploader")
        if self.resource_manager is not None:
            async with self.resource_manager.acquire(("ram_heavy",)):
                await self._process_reel(item.payload)
        else:
            await self._process_reel(item.payload)

    async def _report_progress(self, reel: WorkItem, stage: str, percent: int) -> None:
        """Fire-and-forget progress report. Failures are logged, not raised; a refusal (409:
        the claim ended) is remembered, and the render stops before uploading."""
        try:
            await self.work.progress(reel, stage, percent)
        except Exception as exc:
            if _is_conflict(exc):
                self._claim_lost.add(reel.id)
            logger.warning(
                "HIGHLIGHT_REEL: failed to report %s %s=%d%% : %s",
                reel.id,
                stage,
                percent,
                exc,
            )

    async def _hold_claim(self, reel: WorkItem, stage: str, percent: int = 0) -> None:
        """Right before each trim, the join and the upload: TTT must take a progress report
        from this claim now (it checks the install and the claim, and renews the lease).
        Anything else stops the run: working without the claim would race the install that
        holds it."""
        self._stop_if_claim_lost(reel)
        try:
            await self.work.progress(reel, stage, percent)
        except Exception as exc:
            raise ClaimLostError(
                f"reel {reel.id}: couldn't confirm this install still holds the claim: {exc}",
                conflict=_is_conflict(exc),
            ) from exc

    async def _heartbeat(self, reel: WorkItem, state: dict) -> None:
        """Renew the lease every HEARTBEAT_SECONDS while a step runs (``state["stage"]``,
        ``state["percent"]``), so a slow chunk can't outlast it. A refusal (409) marks the
        claim lost; going LEASE_GUARD_SECONDS without TTT confirming it sets
        ``state["stale"]``. Either stops the work at its next check."""
        while True:
            await asyncio.sleep(self.HEARTBEAT_SECONDS)
            try:
                await self.work.progress(
                    reel, state["stage"], state["percent"], state.get("detail")
                )
                state["held_at"] = time.monotonic()
            except Exception as exc:
                if _is_conflict(exc):
                    self._claim_lost.add(reel.id)
                    if state.get("stop") is not None:
                        state["stop"].set()
                    return
                logger.warning(
                    "HIGHLIGHT_REEL: couldn't renew reel %s's claim: %s", reel.id, exc
                )
                if time.monotonic() - state["held_at"] > self.LEASE_GUARD_SECONDS:
                    state["stale"] = True
                    if state.get("stop") is not None:
                        state["stop"].set()

    def _stop_if_claim_lost(self, reel: WorkItem) -> None:
        if reel.id in self._claim_lost:
            raise ClaimLostError(
                f"reel {reel.id}: TTT refused this render's progress (its claim ended)",
                conflict=True,
            )

    async def _report_complete(self, reel: WorkItem, result: dict) -> None:
        await self.work.complete(reel, result)
        self._unsettled.discard(reel.id)

    async def _process_reel(self, reel: dict) -> None:
        """Dispatch + run the correct render path based on the reel's source.

        The work source's ``details`` returns the clips for the reel's source:

        - ``source='manual'`` (default) — user-curated game clips. Each clip
          carries int ``start_time``/``end_time`` seconds + ``recording_group_dir``.
        - ``source='moment_tagger'`` — auto-created from tagged moments. Each
          clip carries float ``clip_start_offset``/``clip_end_offset`` seconds +
          ``recording_group_dir`` (joined from the parent game_session).

        Everything from claim → trim → concat → upload → complete is
        identical between the two paths and lives in
        ``_process_reel_from_clips``; only the fetch + per-clip offset
        extraction differ.

        Failures inside ``_process_reel_from_clips`` propagate so the
        QueueProcessor base requeues / nacks per its normal retry
        rules.
        """
        reel_id = reel["id"]
        if self._still_unrenderable(reel):
            return
        source = reel.get("source", "manual")
        if source == "moment_tagger":
            fetch_label = "MOMENT_REEL"

            def extract_offsets(clip: dict) -> tuple[float, float]:
                start = clip.get("clip_start_offset")
                end = clip.get("clip_end_offset")
                if start is None or end is None:
                    raise ValueError(
                        f"moment_clip {clip.get('id')} missing clip_start_offset"
                        f" / clip_end_offset (got start={start!r}, end={end!r})"
                    )
                return float(start), float(end)
        else:
            fetch_label = "HIGHLIGHT_REEL"

            def extract_offsets(clip: dict) -> tuple[float, float]:
                return float(clip["start_time"]), float(clip["end_time"])

        work_item = WorkItem(HIGHLIGHT_REEL, reel_id, reel)
        # The counter these clips answer for: taken before asking.
        version = self.changes.version(WORK)
        try:
            clips = (await self.work.details(work_item)).get("clips") or []
        except Exception as e:
            logger.error(
                "%s: failed to fetch clips for %s: %s", fetch_label, reel_id, e
            )
            return

        if not clips:
            logger.warning("%s: reel %s has no clips, skipping", fetch_label, reel_id)
            self._remember_unrenderable(reel, [], version)
            return

        await self._process_reel_from_clips(work_item, clips, extract_offsets, version)

    def _resolve_sources(
        self, clips: list[dict]
    ) -> tuple[list[tuple[dict, str]], str | None]:
        """Each clip with the local video it is cut from, and why the reel can't be cut
        here (None when every clip has its video)."""
        # Defensive dedup: TTT should return each clip once, but if the
        # backend ever leaks duplicates we don't want to render them.
        unique: dict = {}
        for clip in clips:
            if clip.get("id"):
                unique.setdefault(clip["id"], clip)
        resolved: list[tuple[dict, str]] = []
        for idx, clip in enumerate(unique.values()):
            group_dir = clip.get("recording_group_dir")
            if group_dir is None:
                return [], f"Clip {idx} source unavailable: recording_group_dir is None"
            recording_dir = resolve_recording_dir(self.storage_path, group_dir)
            if not recording_dir:
                return [], (
                    f"Clip {idx} source dir not found on this camera-manager: {group_dir}"
                )
            source = reel_source_for(recording_dir, clip)
            if not source:
                return [], (
                    f"Clip {idx}: no trimmed game video in {recording_dir}. "
                    "The game must be trimmed (match info + trim) before a "
                    "reel can be cut; recordings from before trimming "
                    "existed only have combined.mp4 and can't be used."
                )
            resolved.append((clip, source))
        return resolved, None

    async def _sources_after_claim(self, work_item: WorkItem) -> list[tuple[dict, str]]:
        """The reel's clips as they are now that it is claimed, with their local videos: the
        ones fetched before may include a clip that has left the reel since. If they can't be
        fetched, nothing is cut from the old ones: the run stops and is tried again later."""
        try:
            clips = (await self.work.details(work_item)).get("clips") or []
        except Exception as exc:
            raise ClaimLostError(
                f"reel {work_item.id}: couldn't fetch its clips after the claim: {exc}",
                conflict=False,
            ) from exc
        resolved, missing = self._resolve_sources(clips)
        if missing:
            raise RuntimeError(missing)
        if not resolved:
            raise RuntimeError("The reel has no clips any more")
        return resolved

    async def _cut(
        self,
        work_item: WorkItem,
        resolved_sources: list[tuple[dict, str]],
        extract_offsets,
        title: str,
        receipt: dict,
        sources: list,
    ) -> str:
        """Trim each clip and join them into the reel's cut; note it in ``receipt`` (merged:
        an upload or session it records is kept). Returns the cut's path; raises on any
        failure, and ClaimLostError as soon as TTT refuses this render's progress."""
        reel = work_item.payload
        reel_id = work_item.id
        total_clips = len(resolved_sources)
        # Trim each clip into a tmpdir. Use float for start/end to preserve
        # sub-second precision: moment-tag offsets may legitimately carry
        # fractional seconds that int() would otherwise truncate.
        tmpdir = tempfile.mkdtemp(prefix=f"reel-{reel_id}-")
        try:
            trimmed_paths: list[str] = []
            for idx, (clip, source) in enumerate(resolved_sources):
                start, end = extract_offsets(clip)
                duration = end - start
                if duration <= 0:
                    raise ValueError(
                        f"Clip {idx} has non-positive duration: start={start} end={end}"
                    )
                out_path = os.path.join(tmpdir, f"clip-{idx:03d}.mp4")
                await self._hold_claim(
                    work_item, "trimming", int(idx * 100 / total_clips)
                )
                ok = await trim_video(
                    source, out_path, f"{start:.3f}", f"{duration:.3f}"
                )
                if not ok:
                    raise RuntimeError(
                        f"trim_video failed for clip {idx} ({source} {start}-{end})"
                    )
                trimmed_paths.append(out_path)

            # Concatenate via the existing HighlightCompilationTask.
            await self._hold_claim(work_item, "concatenating", 0)
            # One folder per reel: the file is named by title, and two reels may share one.
            output_dir = Path(self.storage_path) / "highlights" / reel_id
            output_dir.mkdir(parents=True, exist_ok=True)
            task = HighlightCompilationTask(
                highlight_id=reel_id,
                title=title,
                player_name=reel.get("player_name") or "",
                clip_local_paths=tuple(trimmed_paths),
                output_dir=str(output_dir),
            )
            ok = await task.execute()
            if not ok:
                raise RuntimeError("combine_videos failed during reel concatenation")
            await self._report_progress(work_item, "concatenating", 100)
            self._stop_if_claim_lost(work_item)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)
        receipt.update(
            sources=sources,
            rendered=task.output_path,
            size=os.path.getsize(task.output_path),
            # The files this request is cut from, kept until TTT takes its result: a broadcast
            # video finishing meanwhile mustn't make a resumed run another render.
            pinned_sources={str(clip.get("id")): src for clip, src in resolved_sources},
        )
        note_render_receipt(self.storage_path, reel_id, receipt)
        return task.output_path

    async def _process_reel_from_clips(
        self,
        work_item: WorkItem,
        clips: list[dict],
        extract_offsets,
        version: Version,
    ) -> None:
        """Shared render pipeline: resolve sources → claim → trim → concat →
        upload → complete (or report blocked / fail).

        ``version``: the work counter taken before ``clips`` were fetched.

        ``extract_offsets(clip) -> (start_seconds, end_seconds)`` adapts the
        per-clip shape (game_clips use int start_time/end_time; moment_clips
        use float clip_start_offset/clip_end_offset). Everything else is
        identical between the two reel sources.

        Caller (``_process_reel``) owns the ``_processing.discard(reel_id)``
        cleanup so we don't double-discard.
        """
        reel = work_item.payload
        reel_id = work_item.id
        final_output_path: str | None = None
        claimed = False
        not_before = self._not_before.get(reel_id)
        if not_before is not None and time.monotonic() < not_before:
            return
        self._not_before.pop(reel_id, None)

        try:
            # Resolve every clip's source BEFORE claiming. If any are missing on
            # this install, another camera-manager may have them — bare return,
            # no claim, no fail.
            resolved_sources, missing = self._resolve_sources(clips)
            if missing:
                self._remember_unrenderable(reel, clips, version)
                if reel_id not in self._already_skipped:
                    logger.info("HIGHLIGHT_REEL: reel %s skipped: %s", reel_id, missing)
                    self._already_skipped.add(reel_id)
                    await self.work.blocked(work_item, missing)
                return

            # We resolved this reel — clear any prior skip suppression so a
            # future state change re-logs.
            self._already_skipped.discard(reel_id)

            # Claim the reel atomically. Returns None when another camera-manager
            # already claimed it — skip without rendering in that case.
            claim_result = await self.work.claim(work_item)
            if claim_result is None:
                logger.info(
                    "HIGHLIGHT_REEL: reel %s already claimed by another camera-manager"
                    " — skipping",
                    reel_id,
                )
                return
            claimed = True
            self._claim_lost.discard(reel_id)
            self._unsettled.add(reel_id)
            resolved_sources = await self._sources_after_claim(work_item)
            # A re-render of a reel that already has a video: the server keeps that video
            # until a new one is reported, and says so with ``upload_new_video``. Its id must
            # not be reported back as if it were the new cut. Without the flag (older
            # servers) nothing changes.
            superseded_yt_id = (
                claim_result.get("youtube_video_id")
                if isinstance(claim_result, dict)
                and claim_result.get("upload_new_video")
                else None
            )
            logger.info(
                "HIGHLIGHT_REEL: claimed reel %s (%d clips)",
                reel_id,
                len(resolved_sources),
            )

            title = reel.get("title") or f"Highlight reel {reel_id}"
            storage_path = self.storage_path
            uploader = self.youtube_uploader
            saved = load_render_receipt(storage_path, reel_id)
            pins = (
                {}
                if saved.get("acknowledged_at")
                else saved.get("pinned_sources") or {}
            )
            if pins:
                resolved_sources = [
                    (
                        clip,
                        pins[str(clip.get("id"))]
                        if os.path.isfile(pins.get(str(clip.get("id")), ""))
                        else source,
                    )
                    for clip, source in resolved_sources
                ]
            render_id = await asyncio.to_thread(
                render_identity, resolved_sources, extract_offsets, superseded_yt_id
            )
            marker = upload_marker(reel_id, render_id)
            sources = _clips_signature(resolved_sources, extract_offsets)
            receipt = receipt_for_render(
                saved,
                render_id,
                cut_list(resolved_sources, extract_offsets, superseded_yt_id),
            )
            # Earlier claims of this request that reached the upload (TTT records each):
            # whatever they sent may not be on the uploads playlist yet.
            earlier_attempts = (
                claim_result.get("upload_attempts") or []
                if isinstance(claim_result, dict)
                else []
            )
            rejected = set(receipt.get("rejected") or [])

            def save(**changes) -> None:
                # Strict: what it records must be on disk before the next step.
                receipt.update(changes)
                write_render_receipt(storage_path, reel_id, receipt)

            def reject(video_id: str) -> None:
                reject_in_receipt(receipt, video_id)
                rejected.add(video_id)
                write_render_receipt(storage_path, reel_id, receipt)

            uploaded = receipt.get("youtube_video_id")
            if uploaded in rejected or uploaded == superseded_yt_id:
                uploaded = None
            if uploaded and receipt.get("sources") not in (None, sources):
                # A source changed since that upload (its time at least): not reported
                # straight away. The run cuts again, and an upload that is still this render's
                # is found on the channel by its tag.
                uploaded = None
            if uploaded and not receipt.get("settled"):
                # The run that uploaded it stopped before YouTube's processing check
                # answered: YouTube may have rejected it since. Check before reporting.
                try:
                    state = await asyncio.to_thread(uploader.confirm_upload, uploaded)
                except YouTubeUploadRejectedError:
                    state = "rejected"
                if state in ("rejected", "discarded"):
                    logger.warning(
                        "HIGHLIGHT_REEL: reel %s's earlier upload %s was %s by YouTube;"
                        " uploading again",
                        reel_id,
                        uploaded,
                        state,
                    )
                    reject(uploaded)
                    uploaded = None
                else:
                    save(settled=True)
            if uploaded:
                # An earlier run uploaded this render and stopped before TTT heard.
                logger.info(
                    "HIGHLIGHT_REEL: reel %s resumed: already uploaded as %s",
                    reel_id,
                    uploaded,
                )
                await self._report_complete(
                    work_item,
                    {
                        "file_path": receipt.get("rendered"),
                        "youtube_video_id": uploaded,
                    },
                )
                acknowledge_render_receipt(storage_path, reel_id)
                return

            final_output_path = (
                _rendered_cut(receipt) if receipt.get("sources") == sources else None
            )
            if final_output_path:
                logger.info(
                    "HIGHLIGHT_REEL: reel %s resumed: uploading the cut already made",
                    reel_id,
                )
                await self._report_progress(work_item, "concatenating", 100)
            else:
                final_output_path = await self._cut(
                    work_item,
                    resolved_sources,
                    extract_offsets,
                    title,
                    receipt,
                    sources,
                )

            # Idempotent-upload guard: if a prior run uploaded to YouTube but
            # failed to report complete (transient outage), the reel already
            # carries a youtube_video_id. Reuse it instead of creating an orphan.
            # A lookup that fails stops the run: uploading without it could make a second copy.
            latest_reel = await self.work.latest(work_item)
            existing_yt_id = (latest_reel or {}).get("youtube_video_id")

            # The reel's video from before this re-render is not this run's upload.
            if existing_yt_id and existing_yt_id == superseded_yt_id:
                logger.info(
                    "HIGHLIGHT_REEL: reel %s is a re-render; uploading a new cut instead of"
                    " reusing %s",
                    reel_id,
                    existing_yt_id,
                )
                existing_yt_id = None
            if existing_yt_id in rejected:
                existing_yt_id = None

            if existing_yt_id:
                logger.warning(
                    "HIGHLIGHT_REEL: reel %s already has youtube_video_id=%s"
                    " — skipping re-upload, marking ready",
                    reel_id,
                    existing_yt_id,
                )
                await self._report_complete(
                    work_item,
                    {
                        "file_path": final_output_path,
                        "youtube_video_id": existing_yt_id,
                    },
                )
                acknowledge_render_receipt(storage_path, reel_id)
                logger.info(
                    "HIGHLIGHT_REEL: reel %s ready (youtube_video_id=%s, idempotent)",
                    reel_id,
                    existing_yt_id,
                )
                return

            # Upload to YouTube, only while this install provably holds the claim.
            await self._hold_claim(work_item, "uploading")
            # The channel an earlier attempt uploaded to is the only one searched for its
            # upload: signed in to another, this install can't tell, so it doesn't upload.
            channel = str(await asyncio.to_thread(uploader.channel_id))
            if receipt.get("channel") and receipt["channel"] != channel:
                raise ChannelChangedError(
                    "This reel was uploaded to a different YouTube channel than the one this"
                    " computer is signed in to now. Sign in to that channel again, then retry."
                )
            cut = final_output_path
            cut_stat = os.stat(cut)
            this_cut = [cut, cut_stat.st_size, cut_stat.st_mtime_ns]
            # An attempt with no outcome (or a receipt that couldn't be read) may have left
            # an upload YouTube took: the channel is searched for it again for a while
            # before uploading. The attempt is recorded before anything is sent.
            attempted = receipt.get("attempted_at")
            uncertain = bool(
                receipt.get("unreadable")
                or (attempted and not receipt.get("youtube_video_id"))
                or earlier_attempts
            )
            if not attempted:
                save(attempted_at=datetime.now(UTC).isoformat(), channel=channel)
            elif not receipt.get("channel"):
                save(channel=channel)
            # Search the channel back to the reel's creation: no upload of it, by this install
            # or another that held it before, can be older. Without it, the whole channel.
            since = _parse_time(reel.get("created_at"))
            exclude = set(rejected)
            if superseded_yt_id:
                exclude.add(superseded_yt_id)

            resumable = receipt.get("session_cut") == this_cut
            # Earlier attempts of this request that cut the same clips from other source bytes
            # (a source went away in between): their sessions are asked how they ended and
            # their tags are searched too, before a new upload.
            siblings = _same_request_entries(receipt)
            other_sessions = tuple(
                (e["upload_session"], int(e["session_cut"][1]))
                for e in siblings
                if e.get("upload_session")
                and not e.get("youtube_video_id")
                and isinstance(e.get("session_cut"), list)
                and len(e["session_cut"]) == 3
            )
            other_markers = tuple(
                upload_marker(reel_id, e["render"])
                for e in siblings
                if e.get("render") and e["render"] != render_id
            )
            if siblings and (other_sessions or other_markers):
                uncertain = True

            loop = asyncio.get_running_loop()
            stop = threading.Event()
            beat = {
                "stage": "uploading",
                "percent": 0,
                "held_at": time.monotonic(),
                "stale": False,
                "stop": stop,
                # TTT records the channel each claim uploads to (a takeover on another
                # channel is made visible to the reel's owner).
                "detail": {"upload_channel_id": channel},
            }

            def _on_upload_progress(pct: int) -> None:
                beat["percent"] = pct

            def _fence(pct: int) -> None:
                # Runs on the upload thread right before every request that sends video bytes
                # (the first one included): TTT must take a report from this claim now
                # (renewing the lease), tried a few times. A refusal, a stop (the run was
                # cancelled, or the heartbeat lost the claim) or no answer stops the upload
                # before anything more is sent; it resumes from its session later.
                if loop.is_closed():
                    raise UploadAbortedError(f"reel {reel_id}: stopped", conflict=False)
                beat["percent"] = pct
                if reel_id in self._claim_lost:
                    raise UploadAbortedError(
                        f"reel {reel_id}: the claim ended", conflict=True
                    )
                if stop.is_set():
                    raise UploadAbortedError(
                        f"reel {reel_id}: the run was stopped", conflict=False
                    )
                if beat["stale"]:
                    raise UploadAbortedError(
                        f"reel {reel_id}: TTT hasn't confirmed the claim for"
                        f" {self.LEASE_GUARD_SECONDS}s",
                        conflict=False,
                    )
                for attempt in range(self.CHUNK_REPORT_TRIES):
                    future = asyncio.run_coroutine_threadsafe(
                        self.work.progress(work_item, "uploading", pct, beat["detail"]),
                        loop,
                    )
                    try:
                        future.result(timeout=60)
                    except Exception as exc:
                        if _is_conflict(exc):
                            self._claim_lost.add(reel_id)
                            raise UploadAbortedError(
                                f"reel {reel_id}: TTT refused this render's progress",
                                conflict=True,
                            ) from exc
                        logger.warning(
                            "HIGHLIGHT_REEL: failed to report reel %s uploading=%d%%: %s",
                            reel_id,
                            pct,
                            exc,
                        )
                        if attempt + 1 == self.CHUNK_REPORT_TRIES:
                            raise UploadAbortedError(
                                f"reel {reel_id}: TTT didn't confirm the claim before the"
                                " next chunk",
                                conflict=False,
                            ) from exc
                        time.sleep(self.CHUNK_REPORT_RETRY_SECONDS)
                        continue
                    beat["held_at"] = time.monotonic()
                    # The report may have taken a while: a stop or a lost claim seen
                    # meanwhile still stops the upload before this request goes out.
                    if reel_id in self._claim_lost:
                        raise UploadAbortedError(
                            f"reel {reel_id}: the claim ended", conflict=True
                        )
                    if stop.is_set() or loop.is_closed():
                        raise UploadAbortedError(
                            f"reel {reel_id}: the run was stopped", conflict=False
                        )
                    return

            player_name = reel.get("player_name")
            description = (
                f"Highlight reel for {player_name}"
                if player_name
                else f"Highlight reel: {reel.get('title') or reel_id}"
            )
            noted: list[str] = []

            def _note(video_id: str) -> None:
                # Called by the uploader as soon as YouTube assigns the id (or an earlier
                # upload of this render is found), before its processing check (minutes)
                # and the playlist step. Runs on the upload's own thread.
                receipt.update(rendered=cut, youtube_video_id=video_id, settled=False)
                if note_render_receipt(storage_path, reel_id, receipt):
                    noted.append(video_id)

            chunk_of_session: list[int] = []

            def _note_session(session_uri: str) -> None:
                # Called once YouTube opened the upload session, before any byte is sent.
                # Strict (a failure raises and nothing is uploaded). The session's chunk size
                # is kept with it: a resume sends the same size.
                save(
                    rendered=cut,
                    upload_session=session_uri,
                    session_cut=this_cut,
                    upload_chunk=chunk_of_session[-1] if chunk_of_session else None,
                )

            def _upload_and_note() -> str | None:
                try:
                    return _upload_and_note_once()
                finally:
                    self._uploading.discard(reel_id)

            def _upload_and_note_once() -> str | None:
                try:
                    video_id = uploader.upload_video(
                        cut,
                        title,
                        description,
                        None,  # tags
                        "unlisted",  # privacy_status
                        None,  # playlist_id
                        _on_upload_progress,
                        on_video_id=_note,
                        session_uri=receipt.get("upload_session"),
                        on_session=_note_session,
                        session_resumable=resumable,
                        marker=marker,
                        exclude_ids=exclude,
                        scan_since=since,
                        scan_waits=self.SCAN_WAITS if uncertain else (),
                        chunk_size=SMALL_UPLOAD_CHUNK,
                        chunk_seconds=self.CHUNK_SECONDS,
                        strict=True,
                        before_chunk=_fence,
                        session_chunk=receipt.get("upload_chunk")
                        if resumable
                        else None,
                        on_chunk_size=chunk_of_session.append,
                        other_sessions=other_sessions,
                        other_markers=other_markers,
                    )
                except YouTubeUploadRejectedError as exc:
                    # Rejected: its id is never reported, reused or adopted. If that can't be
                    # recorded, the next run checks the id with YouTube again.
                    if exc.video_id:
                        reject(exc.video_id)
                    raise
                if video_id and video_id not in noted:
                    _note(video_id)  # an uploader that doesn't call on_video_id
                elif video_id is None and noted:
                    # YouTube took the upload and then discarded it: the next run cuts and
                    # uploads afresh.
                    reject(noted[-1])
                if video_id:
                    receipt["settled"] = True
                    note_render_receipt(storage_path, reel_id, receipt)
                return video_id

            if reel_id in self._uploading:
                raise UploadSessionUnknownError(
                    f"reel {reel_id}: an earlier run's upload is still stopping",
                    retry_after=self.CHUNK_SECONDS,
                )
            self._uploading.add(reel_id)
            heartbeat = asyncio.create_task(self._heartbeat(work_item, beat))
            upload = asyncio.ensure_future(asyncio.to_thread(_upload_and_note))
            try:
                youtube_video_id = await asyncio.shield(upload)
            except asyncio.CancelledError:
                # The run is going away, but the thread would keep sending: stop it at its next
                # check and wait for it, so nothing is uploaded once the run is gone. Past
                # CANCEL_WAIT_SECONDS (a chunk in flight on a very slow line) the thread still
                # stops at its next check, sending nothing more; until then no other run of the
                # reel uploads (``_uploading``).
                stop.set()
                await asyncio.wait({upload}, timeout=self.CANCEL_WAIT_SECONDS)
                if upload.done() and not upload.cancelled():
                    upload.exception()  # retrieved: it is logged by the next run's checks
                raise
            finally:
                heartbeat.cancel()

            # `upload_video` returns None on internal exceptions (HttpError /
            # auth refresh failures) instead of raising. Treat that as a
            # failure so the reel routes through fail rather than
            # being marked ready with no video.
            if youtube_video_id is None:
                raise RuntimeError(
                    "YouTube upload returned no video id (see soccer-cam logs)"
                )

            # Report back.
            self._unknown_streak.pop(reel_id, None)
            await self._report_complete(
                work_item,
                {"file_path": final_output_path, "youtube_video_id": youtube_video_id},
            )
            acknowledge_render_receipt(storage_path, reel_id)
            logger.info(
                "HIGHLIGHT_REEL: reel %s ready (youtube_video_id=%s)",
                reel_id,
                youtube_video_id,
            )

        except Exception as e:
            logger.error(
                "HIGHLIGHT_REEL: reel %s failed: %s", reel_id, e, exc_info=True
            )
            if isinstance(e, UploadAbortedError) and e.conflict:
                e = ClaimLostError(str(e), conflict=True)
            if isinstance(e, ClaimLostError) and e.conflict:
                # The claim ended: this run's result isn't TTT's to take, and a failure
                # report would be refused too. The receipt stays for a later claim.
                self._unsettled.discard(reel_id)
            elif isinstance(e, YouTubeQuotaError):
                # Out of YouTube quota: nothing can be checked or sent until it resets.
                self._not_before[reel_id] = time.monotonic() + seconds_to_quota_reset()
            elif isinstance(
                e, UploadSessionUnknownError | UploadAbortedError | ClaimLostError
            ):
                # Whether an earlier upload finished is unknown right now, or TTT couldn't
                # confirm the claim (it may still be ours): not a failure. The reel stays tracked, so it is listed
                # and tried again, no sooner than YouTube asked.
                streak = self._unknown_streak.get(reel_id, 0)
                self._unknown_streak[reel_id] = streak + 1
                wait = getattr(e, "retry_after", None) or min(
                    self.RETRY_UNKNOWN_SECONDS * 2**streak,
                    self.RETRY_UNKNOWN_MAX_SECONDS,
                )
                self._not_before[reel_id] = time.monotonic() + wait
            elif claimed:
                try:
                    await self.work.fail(work_item, str(e))
                    self._unsettled.discard(reel_id)
                except Exception as report_exc:
                    logger.error(
                        "HIGHLIGHT_REEL: also failed to report reel %s failure: %s",
                        reel_id,
                        report_exc,
                    )
