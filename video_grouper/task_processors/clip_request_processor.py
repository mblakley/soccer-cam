"""Clip request processor — extracts the requested clips and delivers them.

Requests arrive from the work source (``IWorkSource``, kind ``clip``) via the
work poller; claim / complete go back through the same port."""

import asyncio
import hashlib
import json
import logging
import os
import tempfile

from ..api_integrations.ttt_api import resolve_api_base_url
from ..integrations.work import CLIP, IWorkSource, WorkItem
from ..integrations.work.sources.null import NullWorkSource
from ..utils.config import Config
from .base_queue_processor import QueueProcessor
from .clip_processor import UploadLedger
from .queue_type import QueueType
from .recording_locator import (
    ready_broadcast_for,
    resolve_recording_dir,
    resolve_registered_source,
    trimmed_raw_for,
)
from .tasks.clip.clip_request_task import ClipRequestTask

logger = logging.getLogger(__name__)


class ClipRequestProcessor(QueueProcessor):
    """Drains the clip-request queue. ``process_item`` runs the
    full extract → upload → fulfill flow inside the shared
    ``ram_heavy`` gate so FFmpeg work can't overlap the main
    pipeline's render step.

    Flow per request:
    1. Claim it (mark in_progress) through the work source
    2. Locate the game video in recording_group_dir (see ``_find_source_video``):
       the finished broadcast, else the trimmed full-field video. A game with
       no trimmed video yet is left pending, unclaimed, and picked up again
       once it has one.
    3. Extract clips via FFmpeg
    4. Dispatch on delivery_method:
       - 'youtube': compile multi-segment, upload to YouTube
       - 'external_storage': honor is_compilation → 1 upload or N, Drive
    5. Complete it with the delivered URL
    """

    # Failures in a row to cut (or prepare) a delivery before an exact-recording
    # request is taken to be uncuttable and handed back.
    CUT_ATTEMPTS = 3

    def __init__(
        self,
        storage_path: str,
        config: Config,
        work: IWorkSource | None = None,
        drive_uploader=None,
        ntfy_service=None,
        youtube_uploader=None,
        resource_manager=None,
    ):
        super().__init__(storage_path, config)
        self.work: IWorkSource = work or NullWorkSource()
        self.drive_uploader = drive_uploader
        self.youtube_uploader = youtube_uploader
        self.ntfy_service = ntfy_service
        self.resource_manager = resource_manager
        # Deliveries uploaded but not yet recorded by TTT (see _delivery_key).
        self.delivery_ledger = UploadLedger(storage_path)
        # Failures in a row to cut or prepare one delivery, by _delivery_key.
        self._cut_failures: dict[str, int] = {}
        # Requests already reported as waiting for their game video. A pending
        # request comes back on every poll; say it once, not once per poll.
        self._waiting_for_video: set[str] = set()

    @property
    def queue_type(self) -> QueueType:
        return QueueType.CLIP_REQUEST

    def get_item_key(self, item: ClipRequestTask) -> str:
        return item.ttt_id

    async def process_item(self, item: ClipRequestTask) -> None:
        """Process one clip request. Wrapped in ``ram_heavy`` because
        the FFmpeg extract phase saturates a CPU core for minutes per
        clip and we don't want to overlap the render step."""
        if self.resource_manager is not None:
            async with self.resource_manager.acquire(("ram_heavy",)):
                await self._process_request(item.payload)
        else:
            await self._process_request(item.payload)

    async def _process_request(self, req: dict) -> None:
        """Process a single clip request end-to-end."""
        req_id = req["id"]
        work_item = WorkItem(CLIP, req_id, req)
        clip_paths: list[str] = []
        upload_paths: list[str] = []
        try:
            source = req.get("recording_source")
            # Already uploaded, only TTT's record of it failed: the footage isn't
            # needed again (it may since have been archived away).
            delivered = self.delivery_ledger.get(self._delivery_key(req))
            source_path: str | None = None
            if delivered is not None:
                if source is not None and not isinstance(source, dict):
                    return
            elif source is not None:
                if not isinstance(source, dict):
                    return
                source_path = await self._verified_source(source)
                if not source_path:
                    if req.get("status") == "in_progress":
                        # TTT lists an in-progress exact-recording request only to
                        # the machine that claimed it: ours, from an earlier attempt
                        # (or before a restart). The footage is gone since, so hand
                        # it back rather than hold it with nothing to cut.
                        await self._release(work_item, "footage no longer verifiable")
                        return
                    self._notify_missing_footage(
                        req, str(source.get("recording_group_dir") or "")
                    )
                    return
            else:
                recording_dir = self._resolve_recording_dir(req)
                if not recording_dir:
                    return
                source_path = self._find_source_video(recording_dir)
                if not source_path:
                    self._notify_missing_footage(req, recording_dir)
                    return
            self._waiting_for_video.discard(req_id)

            # Mark as in_progress (a request already in_progress -- ours, being
            # retried -- claims fine and processing continues).
            try:
                claimed = await self.work.claim(work_item)
            except Exception as e:
                logger.error(f"Failed to start clip request {req_id}: {e}")
                return
            if claimed is None:
                logger.info(f"Clip request {req_id} is no longer available")
                return
            if source is not None:
                if claimed.get("recording_source") != source:
                    logger.warning("TTT changed the source for clip request %s", req_id)
                    await self._release(work_item, "TTT returned another source")
                    return
                req = claimed

            # Extract clips
            segments = req.get("segments", [])
            if not segments:
                logger.warning(f"Clip request {req_id} has no segments, skipping")
                return

            delivery_key = self._delivery_key(req)
            delivered = self.delivery_ledger.get(delivery_key)
            if delivered is None and source is not None:
                source_path = await self._verified_source(source)
                if not source_path:
                    # The footage went away while the claim was in flight (an archive
                    # reclaim, say): give the claim back rather than hold it.
                    await self._release(work_item, "footage no longer verifiable")
                    return
            elif delivered is None and source_path is None:
                # A saved delivery that no longer matches: cut anew, if we can.
                recording_dir = self._resolve_recording_dir(req)
                source_path = (
                    self._find_source_video(recording_dir) if recording_dir else None
                )
                if not source_path:
                    return
            if delivered is not None:
                # Already uploaded; only TTT's record of it failed. Don't cut and
                # upload a second copy.
                logger.info(f"Clip request {req_id} already uploaded: {delivered}")
                await self._complete(work_item, delivered, len(segments), delivery_key)
                return

            clip_paths = await self._extract_segments(source_path, segments, req_id)
            if len(clip_paths) != len(segments):
                logger.error(
                    f"Request {req_id} is missing clips: extracted {len(clip_paths)} of {len(segments)}"
                )
                if source is not None:
                    # A segment past the end of the video fails the same way on every
                    # poll; a timeout or a busy disk may not. Hand it back only after
                    # CUT_ATTEMPTS failures in a row of this same delivery.
                    if self._count_cut_failure(delivery_key) >= self.CUT_ATTEMPTS:
                        await self._release(work_item, "segments could not be cut")
                return

            # Dispatch on delivery method
            delivery_method = req.get("delivery_method", "external_storage")
            if delivery_method in ("youtube", "external_storage"):
                try:
                    if delivery_method == "youtube":
                        result = await self._upload_via_youtube(
                            req, clip_paths, delivery_key
                        )
                    else:
                        result = await self._upload_via_drive(
                            req, clip_paths, delivery_key
                        )
                except Exception as e:
                    # Joining the clips (FFmpeg) failed. It may pass next time (a
                    # timeout, a full disk); CUT_ATTEMPTS failures in a row of this
                    # delivery hand an exact-recording request back.
                    failures = self._count_cut_failure(delivery_key)
                    logger.error(
                        f"Could not prepare clip request {req_id} for delivery "
                        f"(failure {failures} of {self.CUT_ATTEMPTS}): {e}",
                        exc_info=True,
                    )
                    if source is not None and failures >= self.CUT_ATTEMPTS:
                        await self._release(
                            work_item, "clips could not be prepared for delivery"
                        )
                    return
                else:
                    # Cut and prepared: the run of cut/prepare failures is over,
                    # whatever the upload's outcome.
                    self._cut_failures.pop(delivery_key, None)
            else:
                logger.error(
                    f"Unknown delivery_method {delivery_method!r} for request {req_id}"
                )
                return

            if result is None:
                # Upload failure already logged; leave request in_progress for retry
                return
            fulfilled_url, upload_paths = result
            self.delivery_ledger.record(delivery_key, fulfilled_url)
            if not await self._complete(
                work_item, fulfilled_url, len(segments), delivery_key
            ):
                return

            # Notify success
            if self.ntfy_service:
                try:
                    await self.ntfy_service.send_notification(
                        "Clip request fulfilled",
                        f"Request {req_id[:8]}... completed with {len(segments)} clip(s)",
                    )
                except Exception:
                    pass  # Non-critical

        except Exception as e:
            logger.error(f"Error processing clip request {req_id}: {e}", exc_info=True)
        finally:
            self._cleanup_temp_files(clip_paths, upload_paths)

    def _count_cut_failure(self, delivery_key: str) -> int:
        """Count one more failure in a row to cut or prepare this delivery; at
        CUT_ATTEMPTS the count starts over (the caller gives up on it)."""
        failures = self._cut_failures.get(delivery_key, 0) + 1
        if failures >= self.CUT_ATTEMPTS:
            self._cut_failures.pop(delivery_key, None)
        else:
            self._cut_failures[delivery_key] = failures
        return failures

    @staticmethod
    def _delivery_key(req: dict) -> str:
        """Ledger key of one delivery: the request with exactly this footage, these
        segments and this method. An edited request is a new delivery."""
        what = json.dumps(
            [
                req.get("recording_source"),
                # The directory _resolve_recording_dir cuts a game-session request from.
                (req.get("game_session") or {}).get("recording_group_dir"),
                req.get("segments"),
                req.get("delivery_method"),
                bool(req.get("is_compilation", False)),  # one video or one per clip
            ],
            sort_keys=True,
            default=str,
        )
        return f"request:{req['id']}:{hashlib.sha256(what.encode()).hexdigest()[:16]}"

    async def _complete(
        self, work_item: WorkItem, url: str, clip_count: int, delivery_key: str
    ) -> bool:
        """Tell TTT the request is delivered; forget the saved upload once it has."""
        notes = f"{clip_count} clip(s) extracted and uploaded"
        try:
            await self.work.complete(work_item, {"url": url, "notes": notes})
        except Exception as e:
            logger.error(
                f"Failed to fulfill clip request {work_item.id} (the upload is kept "
                f"and reused on the next try): {e}"
            )
            return False
        logger.info(f"Fulfilled clip request {work_item.id}: {url}")
        self.delivery_ledger.forget(delivery_key)
        self.delivery_ledger.forget_prefix(f"{delivery_key}:part:")
        return True

    async def _release(self, work_item: WorkItem, reason: str) -> None:
        """Give a claimed exact-recording request back for manual fulfilment."""
        try:
            await self.work.blocked(work_item, reason)
        except Exception as e:
            logger.error(f"Failed to release clip request {work_item.id}: {e}")

    async def _upload_via_drive(
        self, req: dict, clip_paths: list[str], delivery_key: str | None = None
    ) -> tuple[str, list[str]] | None:
        """Upload clips to Google Drive. Returns (fulfilled_url, upload_paths) or None on failure.

        Path A (preferred, flag on): TTT minted a per-requester resumable upload
        URL — PUT bytes directly to the requester's Drive. Always produces one
        video (compiles if multi-segment) since the URL is single-shot.

        Path B (legacy, flag off): use the camera manager's global
        google_drive_folder_id via the drive_uploader SDK client.
        """
        req_id = req["id"]
        upload_block = req.get("upload")
        credential_error = req.get("credential_error")

        if upload_block and upload_block.get("resumable_url"):
            return await self._upload_via_resumable_url(req, clip_paths, upload_block)

        # When TTT signals a credential error, the requester needs to take action
        # (re-link Drive, pick a different folder). Silently falling through to
        # the camera-manager Drive would put their footage in the wrong account,
        # so log and bail — leaves the request in_progress for retry once the
        # requester re-links.
        if credential_error:
            logger.error(
                f"TTT could not mint a per-requester upload block for {req_id}: "
                f"{credential_error}"
            )
            return None

        # Legacy path: camera manager's Drive folder via Google SDK
        is_compilation = req.get("is_compilation", False)

        if is_compilation and len(clip_paths) > 1:
            output_path = os.path.join(
                tempfile.gettempdir(), f"ttt_compilation_{req_id}.mp4"
            )
            from ..utils.ffmpeg_utils import compile_clips

            await compile_clips(clip_paths, output_path)
            upload_paths = [output_path]
        else:
            upload_paths = list(clip_paths)

        folder_id = self.config.ttt.google_drive_folder_id
        if not folder_id:
            logger.error("Google Drive folder ID not configured for TTT")
            return None

        share_urls = []
        for index, path in enumerate(upload_paths):
            filename = os.path.basename(path)
            # Each file's link is saved as it is shared, so a stop part way
            # through doesn't upload the ones already in Drive again.
            part_key = f"{delivery_key}:part:{index}" if delivery_key else None
            saved = self.delivery_ledger.get(part_key) if part_key else None
            if saved:
                share_urls.append(saved)
                continue
            try:
                url = await asyncio.to_thread(
                    self.drive_uploader.upload_and_share, path, folder_id, filename
                )
                share_urls.append(url)
                if part_key and url:
                    self.delivery_ledger.record(part_key, url)
            except Exception as e:
                logger.error(f"Failed to upload {filename} to Drive: {e}")
                return None

        fulfilled_url = share_urls[0] if len(share_urls) == 1 else ", ".join(share_urls)
        return fulfilled_url, upload_paths

    async def _upload_via_resumable_url(
        self, req: dict, clip_paths: list[str], upload_block: dict
    ) -> tuple[str, list[str]] | None:
        """PUT the final clip to a TTT-minted resumable upload URL.

        The URL is single-shot so multi-segment requests always compile first.
        """
        req_id = req["id"]
        from ..utils.resumable_upload import (
            ResumableUploadError,
            upload_to_resumable_url,
        )

        if len(clip_paths) > 1:
            output_path = os.path.join(tempfile.gettempdir(), f"ttt_drive_{req_id}.mp4")
            from ..utils.ffmpeg_utils import compile_clips

            await compile_clips(clip_paths, output_path)
            upload_paths = [output_path]
        else:
            upload_paths = list(clip_paths)

        try:
            fulfilled_url = await upload_to_resumable_url(
                upload_paths[0],
                upload_block["resumable_url"],
                upload_block.get("mime_type", "video/mp4"),
            )
        except ResumableUploadError as e:
            logger.error(f"Resumable upload failed for request {req_id}: {e}")
            return None
        except Exception as e:
            logger.error(
                f"Unexpected error during resumable upload for {req_id}: {e}",
                exc_info=True,
            )
            return None

        if not fulfilled_url:
            logger.error(f"Resumable upload for {req_id} returned empty final URL")
            return None

        return fulfilled_url, upload_paths

    async def _upload_via_youtube(
        self, req: dict, clip_paths: list[str], delivery_key: str | None = None
    ) -> tuple[str, list[str]] | None:
        """Upload a single video to YouTube. Always produces one video (compiles if multi-segment).

        Returns (fulfilled_url, upload_paths) or None on failure.
        """
        req_id = req["id"]
        if not self.youtube_uploader:
            logger.error(
                f"YouTube delivery requested for {req_id} but no YouTube uploader configured"
            )
            return None

        # YouTube path always produces one video per request.
        if len(clip_paths) > 1:
            output_path = os.path.join(tempfile.gettempdir(), f"ttt_yt_{req_id}.mp4")
            from ..utils.ffmpeg_utils import compile_clips

            await compile_clips(clip_paths, output_path)
            upload_paths = [output_path]
        else:
            upload_paths = list(clip_paths)

        title, description = self._youtube_metadata(req)

        try:
            video_id = await asyncio.to_thread(
                self.youtube_uploader.upload_video,
                upload_paths[0],
                title,
                description,
                None,  # tags
                "unlisted",  # privacy_status
                # Saved the moment YouTube returns the id, before its processing
                # check: a stop in between reuses the upload instead of sending
                # it again (the saved delivery is checked before any upload).
                on_video_id=(
                    (
                        lambda vid: self.delivery_ledger.record(
                            delivery_key, f"https://youtu.be/{vid}"
                        )
                    )
                    if delivery_key
                    else None
                ),
            )
        except Exception as e:
            if delivery_key:
                self.delivery_ledger.forget(delivery_key)
            logger.error(f"YouTube upload failed for request {req_id}: {e}")
            return None

        if not video_id:
            # YouTube discarded it after returning an id (or the upload failed):
            # drop the id saved as it came back, so the next try uploads again.
            if delivery_key:
                self.delivery_ledger.forget(delivery_key)
            logger.error(f"YouTube upload returned no video id for request {req_id}")
            return None

        return f"https://youtu.be/{video_id}", upload_paths

    def _youtube_metadata(self, req: dict) -> tuple[str, str]:
        """Build YouTube title + description from request context."""
        game = req.get("game_session") or {}
        opponent = game.get("opponent_name") or "Opponent"
        game_date = game.get("game_date") or game.get("start_time") or ""
        date_part = game_date.split("T", 1)[0]
        seg_count = len(req.get("segments", []))
        if seg_count > 1:
            title = f"vs {opponent} — highlights ({date_part})".strip(" ()—")
        else:
            label = (req.get("segments") or [{}])[0].get("label") or "clip"
            title = f"vs {opponent} — {label} ({date_part})".strip(" ()—")
        return title, f"{seg_count} clip(s) from the game."

    def _cleanup_temp_files(
        self, clip_paths: list[str], upload_paths: list[str]
    ) -> None:
        """Remove any temp clip/compilation files we created."""
        temp_root = tempfile.gettempdir()
        for path in clip_paths:
            if path.startswith(temp_root):
                try:
                    os.remove(path)
                except OSError:
                    pass
        for path in upload_paths:
            if path.startswith(temp_root) and path not in clip_paths:
                try:
                    os.remove(path)
                except OSError:
                    pass

    async def _verified_source(self, source: dict) -> str | None:
        return await asyncio.to_thread(
            resolve_registered_source,
            self.storage_path,
            [
                self.config.archive.path,
                *(team.archive_path for team in self.config.teams.values()),
            ],
            resolve_api_base_url(self.config.ttt.api_base_url),
            source,
        )

    def _resolve_recording_dir(self, req: dict) -> str | None:
        """Resolve the recording group directory to an absolute path."""
        game_session = req.get("game_session") or {}
        recording_dir = game_session.get("recording_group_dir")
        if not recording_dir:
            logger.warning(f"Clip request {req['id']} has no recording_group_dir")
            return None

        resolved = resolve_recording_dir(self.storage_path, recording_dir)
        if resolved is None:
            logger.warning(f"Recording dir not found: {recording_dir}")
        return resolved

    def _find_source_video(self, recording_dir: str) -> str | None:
        """The video a request's segments are cut from, or None when the game
        has no trimmed video yet.

        Segment offsets are on the trimmed, game-clock timeline (the game video
        the requester watches), so the source is always a trimmed file:

        - the broadcast (ball-following) ``<slug>.mp4`` once its render has
          finished from the current trim (``ready_broadcast_for``): a file the
          render is still writing, or one left over from before a re-trim, is
          never used;
        - otherwise the trimmed full-field ``<slug>-raw.mp4``, at the exact
          path the game's match info names. Same timeline, and the only game
          video an install without a broadcast render ever has.

        Never ``combined.mp4``: it is untrimmed, so every clip would start
        early by the length of the trimmed-off pre-game footage. Requests fell
        back to it until 2026-11-28. Same rule as reels
        (``highlight_reel_processor.reel_source_for``).
        """
        raw = trimmed_raw_for(recording_dir)
        if raw is None:
            return None
        return ready_broadcast_for(raw, recording_dir)

    def _notify_missing_footage(self, req: dict, recording_dir: str) -> None:
        """Say, once per request, that its game has no trimmed video yet."""
        req_id = req["id"]
        if req_id in self._waiting_for_video:
            return
        self._waiting_for_video.add(req_id)
        logger.warning(
            f"Clip request {req_id} is waiting: no trimmed game video in "
            f"{recording_dir}. Clips are cut once the game has been trimmed "
            "(match info + trim); the untrimmed combined.mp4 is never used. "
            "The request stays pending."
        )
        if self.ntfy_service:
            try:
                game = req.get("game_session", {})
                opponent = game.get("opponent_name", "unknown")
                asyncio.create_task(
                    self.ntfy_service.send_notification(
                        "Clip request waiting for the game video",
                        f"Request for game vs {opponent}: no trimmed game video "
                        f"in {recording_dir} yet. It will be cut once the game "
                        "has been trimmed.",
                    )
                )
            except Exception:
                pass

    async def _extract_segments(
        self, source_path: str, segments: list, req_id: str
    ) -> list[str]:
        """Extract clips for each segment."""
        from ..utils.ffmpeg_utils import extract_clip

        clip_paths = []
        sorted_segments = sorted(segments, key=lambda s: s.get("sort_order", 0))

        for i, seg in enumerate(sorted_segments):
            start = seg.get("start_time", 0)
            end = seg.get("end_time", 0)
            if end <= start:
                logger.warning(
                    f"Invalid segment times for request {req_id}: {start}-{end}"
                )
                continue

            label = seg.get("label") or "clip"
            safe_label = "".join(
                c if c.isalnum() or c in "-_" else "_" for c in str(label)
            )
            output_path = os.path.join(
                tempfile.gettempdir(),
                f"ttt_{req_id[:8]}_{i + 1}_{safe_label}.mp4",
            )

            try:
                await extract_clip(source_path, start, end, output_path)
                clip_paths.append(output_path)
            except Exception as e:
                logger.error(f"Failed to extract segment {i} for request {req_id}: {e}")

        return clip_paths
