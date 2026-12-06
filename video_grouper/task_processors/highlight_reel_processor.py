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
3. ``claim`` (None = another camera-manager has it: skip).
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
import json
import logging
import os
import shutil
import tempfile
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from ..integrations.device_link import WORK, RemoteChanges, Version
from ..integrations.work import HIGHLIGHT_REEL, IWorkSource, WorkItem
from ..integrations.work.sources.null import NullWorkSource
from ..utils.config import Config
from ..utils.ffmpeg_utils import trim_video
from ..utils.youtube_upload import YouTubeUploadRejectedError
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


def _clips_signature(resolved_sources: list[tuple[dict, str]], extract_offsets) -> list:
    """What a render receipt answers for: each clip, its cut, and its source file as it is now
    (a source rendered again at the same path is another cut)."""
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


def read_render_receipt(storage_path: str, reel_id: str, signature: list) -> dict:
    """The receipt of an earlier run of this render ({} if none, corrupt, or for other
    clips). A receipt that is there but can't be read raises: it may record an upload, and
    treating it as absent could upload the reel again."""
    path = _receipt_path(storage_path, reel_id)
    try:
        data = json.loads(_shared(lambda: path.read_text("utf-8")))
    except FileNotFoundError:
        return {}
    except ValueError:
        return {}
    if (
        not isinstance(data, dict)
        or data.get("clips") != signature
        or data.get("acknowledged_at")
    ):
        # An acknowledged receipt is kept only so its cut ages out (prune_highlight_cuts);
        # TTT has that result, so a later render must not report or reuse it.
        return {}
    return data


def write_render_receipt(storage_path: str, reel_id: str, data: dict) -> None:
    """Atomically replace the receipt."""
    path = _receipt_path(storage_path, reel_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data), "utf-8")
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


def acknowledge_render_receipt(storage_path: str, reel_id: str) -> None:
    """TTT has the result: mark the receipt, so the cut is kept a while and then pruned."""
    path = _receipt_path(storage_path, reel_id)
    try:
        data = json.loads(path.read_text("utf-8"))
        if not isinstance(data, dict):
            data = {}
    except (OSError, ValueError):
        data = {}
    note_render_receipt(
        storage_path,
        reel_id,
        {**data, "acknowledged_at": datetime.now(UTC).isoformat()},
    )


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


def prune_highlight_cuts(
    storage_path: str,
    retention_days: int,
    live_reel_ids: set[str],
    now: float | None = None,
) -> list[str]:
    """Delete reel cut folders (and their receipts) TTT acknowledged more than
    ``retention_days`` ago, and orphans: a receipt not acknowledged, or a cut folder with no
    receipt, older than that and for no reel this install has queued.

    Only names that are reel ids are touched, and only folders directly inside highlights/.
    Always kept: a receipt that can't be read (reported), and one holding an upload TTT
    hasn't recorded or one in flight. Returns the reel ids deleted; logs each."""
    root = (Path(storage_path) / "highlights").resolve()
    receipts = root / "receipts"
    cutoff = (time.time() if now is None else now) - retention_days * 86400
    deleted: list[str] = []

    def _delete(reel_id: str, why: str) -> None:
        folder = (root / reel_id).resolve()
        if folder.parent != root or folder.name != reel_id:
            logger.warning("HIGHLIGHT_REEL: not pruning %s: outside %s", folder, root)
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
        for path in receipts.glob("*.json"):
            reel_id = _reel_id(path.stem)
            if reel_id is None:
                continue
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
                and not folder.is_symlink()
                and reel_id not in seen
                and reel_id not in live_reel_ids
                and folder.stat().st_mtime < cutoff
            ):
                _delete(
                    reel_id, f"no receipt or live reel for over {retention_days} days"
                )
    return deleted


def drop_render_receipt(storage_path: str, reel_id: str) -> None:
    try:
        _receipt_path(storage_path, reel_id).unlink()
    except FileNotFoundError:
        pass
    except OSError as exc:
        logger.warning(
            "HIGHLIGHT_REEL: could not remove receipt for %s: %s", reel_id, exc
        )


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

    async def _hold_claim(self, reel: WorkItem, stage: str) -> None:
        """Right before uploading: TTT must take a progress report from this claim now (it
        checks the install and the claim, and renews the lease). Anything else stops the run:
        uploading without the claim would race the install that holds it."""
        if reel.id in self._claim_lost:
            raise ClaimLostError(
                f"reel {reel.id}: TTT refused this render's progress (its claim ended)",
                conflict=True,
            )
        try:
            await self.work.progress(reel, stage, 0)
        except Exception as exc:
            raise ClaimLostError(
                f"reel {reel.id}: couldn't confirm this install still holds the claim: {exc}",
                conflict=_is_conflict(exc),
            ) from exc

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

    async def _cut(
        self,
        work_item: WorkItem,
        resolved_sources: list[tuple[dict, str]],
        extract_offsets,
        title: str,
        signature: list,
    ) -> str:
        """Trim each clip and join them into the reel's cut; note it in the
        render receipt. Returns the cut's path; raises on any failure."""
        reel = work_item.payload
        reel_id = work_item.id
        total_clips = len(resolved_sources)
        await self._report_progress(work_item, "trimming", 0)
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
                ok = await trim_video(
                    source, out_path, f"{start:.3f}", f"{duration:.3f}"
                )
                if not ok:
                    raise RuntimeError(
                        f"trim_video failed for clip {idx} ({source} {start}-{end})"
                    )
                trimmed_paths.append(out_path)
                await self._report_progress(
                    work_item,
                    "trimming",
                    int((idx + 1) * 100 / total_clips),
                )

            # Concatenate via the existing HighlightCompilationTask.
            await self._report_progress(work_item, "concatenating", 0)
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
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)
        note_render_receipt(
            self.storage_path,
            reel_id,
            {
                "clips": signature,
                "rendered": task.output_path,
                "size": os.path.getsize(task.output_path),
            },
        )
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

        try:
            # Defensive dedup: TTT should return each clip once, but if the
            # backend ever leaks duplicates we don't want to render them.
            seen: set = set()
            deduped: list[dict] = []
            for clip in clips:
                cid = clip.get("id")
                if cid and cid not in seen:
                    seen.add(cid)
                    deduped.append(clip)
            clips = deduped

            # Resolve every clip's source BEFORE claiming. If any are missing on
            # this install, another camera-manager may have them — bare return,
            # no claim, no fail.
            resolved_sources = []
            for idx, clip in enumerate(clips):
                recording_group_dir = clip.get("recording_group_dir")
                resolved_dir = resolve_recording_dir(
                    self.storage_path, recording_group_dir
                )
                if not resolved_dir:
                    self._remember_unrenderable(reel, clips, version)
                    if reel_id not in self._already_skipped:
                        reason = (
                            f"Clip {idx} source unavailable: "
                            f"recording_group_dir is None"
                            if recording_group_dir is None
                            else f"Clip {idx} source dir not found on this camera-manager: "
                            f"{recording_group_dir}"
                        )
                        logger.info(
                            "HIGHLIGHT_REEL: reel %s skipped — clip %d source not local "
                            "(recording_group_dir=%r)",
                            reel_id,
                            idx,
                            recording_group_dir,
                        )
                        self._already_skipped.add(reel_id)
                        await self.work.blocked(work_item, reason)
                    return
                source = reel_source_for(resolved_dir, clip)
                if not source:
                    self._remember_unrenderable(reel, clips, version)
                    if reel_id not in self._already_skipped:
                        reason = (
                            f"Clip {idx}: no trimmed game video in {resolved_dir}. "
                            "The game must be trimmed (match info + trim) before a "
                            "reel can be cut; recordings from before trimming "
                            "existed only have combined.mp4 and can't be used."
                        )
                        logger.info(
                            "HIGHLIGHT_REEL: reel %s skipped — clip %d has no trimmed game video in %s",
                            reel_id,
                            idx,
                            resolved_dir,
                        )
                        self._already_skipped.add(reel_id)
                        await self.work.blocked(work_item, reason)
                    return
                resolved_sources.append((clip, source))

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
            signature = _clips_signature(resolved_sources, extract_offsets)
            receipt = read_render_receipt(self.storage_path, reel_id, signature)
            uploaded = receipt.get("youtube_video_id")
            if uploaded and uploaded != superseded_yt_id:
                # An earlier run uploaded this cut and stopped before TTT heard.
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
                acknowledge_render_receipt(self.storage_path, reel_id)
                return
            final_output_path = _rendered_cut(receipt)
            if final_output_path:
                logger.info(
                    "HIGHLIGHT_REEL: reel %s resumed: uploading the cut already made",
                    reel_id,
                )
                await self._report_progress(work_item, "concatenating", 100)
            else:
                final_output_path = await self._cut(
                    work_item, resolved_sources, extract_offsets, title, signature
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
                acknowledge_render_receipt(self.storage_path, reel_id)
                logger.info(
                    "HIGHLIGHT_REEL: reel %s ready (youtube_video_id=%s, idempotent)",
                    reel_id,
                    existing_yt_id,
                )
                return

            # Upload to YouTube, only while this install provably holds the claim.
            # on_progress is called on the uploader's thread so it cannot await — schedule
            # the report back on this loop instead.
            await self._hold_claim(work_item, "uploading")
            loop = asyncio.get_running_loop()
            last_reported = [-1]

            def _on_upload_progress(pct: int) -> None:
                # Throttle so we don't report on every chunk — only on 5% steps
                # AND a final 100% report from the uploader. Guard against the
                # loop being closed (e.g. shutdown mid-upload) so this never
                # raises RuntimeError into the uploader thread.
                if loop.is_closed():
                    return
                if pct == 100 or pct - last_reported[0] >= 5:
                    last_reported[0] = pct
                    asyncio.run_coroutine_threadsafe(
                        self._report_progress(work_item, "uploading", pct),
                        loop,
                    )

            player_name = reel.get("player_name")
            description = (
                f"Highlight reel for {player_name}"
                if player_name
                else f"Highlight reel: {reel.get('title') or reel_id}"
            )
            storage_path = self.storage_path
            uploader = self.youtube_uploader
            cut = final_output_path

            noted: list[str] = []

            def _note(video_id: str) -> None:
                # Called by the uploader as soon as YouTube assigns the id, before its
                # processing check (minutes) and the playlist step: a stop in that window
                # must not upload the reel again. Runs on the upload's own thread.
                if note_render_receipt(
                    storage_path,
                    reel_id,
                    {
                        **read_render_receipt(storage_path, reel_id, signature),
                        "clips": signature,
                        "rendered": cut,
                        "youtube_video_id": video_id,
                    },
                ):
                    noted.append(video_id)

            def _note_session(session_uri: str) -> None:
                # Called once YouTube opened the upload session, before any byte is sent.
                # Saved strictly (a failure raises and nothing is uploaded): with it, a stop
                # after YouTube took the video resumes or finds this upload, never a new one.
                write_render_receipt(
                    storage_path,
                    reel_id,
                    {
                        **read_render_receipt(storage_path, reel_id, signature),
                        "clips": signature,
                        "rendered": cut,
                        "size": os.path.getsize(cut),
                        "upload_session": session_uri,
                    },
                )

            saved_session = read_render_receipt(storage_path, reel_id, signature).get(
                "upload_session"
            )

            def _upload_and_note() -> str | None:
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
                        session_uri=saved_session,
                        on_session=_note_session,
                    )
                except YouTubeUploadRejectedError:
                    # YouTube rejected that video: its id (and session) are dead. A Retry
                    # cuts and uploads afresh instead of reporting the rejected id.
                    drop_render_receipt(storage_path, reel_id)
                    raise
                if video_id and video_id not in noted:
                    _note(video_id)  # an uploader that doesn't call on_video_id
                elif video_id is None and noted:
                    # YouTube took the upload and then discarded it: that id is gone, and the
                    # cut may be why. The next run cuts and uploads afresh.
                    drop_render_receipt(storage_path, reel_id)
                return video_id

            youtube_video_id = await asyncio.to_thread(_upload_and_note)

            # `upload_video` returns None on internal exceptions (HttpError /
            # auth refresh failures) instead of raising. Treat that as a
            # failure so the reel routes through fail rather than
            # being marked ready with no video.
            if youtube_video_id is None:
                raise RuntimeError(
                    "YouTube upload returned no video id (see soccer-cam logs)"
                )

            # Report back.
            await self._report_complete(
                work_item,
                {"file_path": final_output_path, "youtube_video_id": youtube_video_id},
            )
            acknowledge_render_receipt(self.storage_path, reel_id)
            logger.info(
                "HIGHLIGHT_REEL: reel %s ready (youtube_video_id=%s)",
                reel_id,
                youtube_video_id,
            )

        except Exception as e:
            logger.error(
                "HIGHLIGHT_REEL: reel %s failed: %s", reel_id, e, exc_info=True
            )
            if isinstance(e, ClaimLostError) and e.conflict:
                # The claim ended: this run's result isn't TTT's to take, and a failure
                # report would be refused too. The receipt stays for a later claim.
                self._unsettled.discard(reel_id)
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
