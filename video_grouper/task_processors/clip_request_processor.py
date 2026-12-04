"""Clip request processor — extracts the requested clips and delivers them.

Requests arrive from the work source (``IWorkSource``, kind ``clip``) via the
work poller; claim / complete go back through the same port."""

import asyncio
import hashlib
import json
import logging
import os
import tempfile
import time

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

    # After a delivery-problem report fails, wait this long before sending it again.
    REPORT_RETRY_SECONDS = 300.0
    # Failures in a row to cut or prepare one delivery (cutting the clips, joining
    # them) before it is taken to be the clips themselves: an exact-recording request
    # is then handed back.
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
        # The last delivery problem told to TTT, by request: a request that fails
        # the same way on every poll is reported once, not once per poll.
        self._reported_problem: dict[str, str] = {}
        # Why the last upload helper returned None (shown to the requester), and
        # whether retrying can fix it (False: setup the camera manager must change).
        self._upload_error = ""
        self._upload_error_retryable = True
        # time.monotonic() before which a report that failed isn't sent again, by
        # request: TTT busy or down must not get the same PATCH on every poll.
        self._report_retry_at: dict[str, float] = {}
        # Exact-recording requests whose release TTT didn't take: the work item
        # (the recording it was decided for) and the reason.
        self._release_pending: dict[str, tuple[WorkItem, str]] = {}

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
            pending = self._release_pending.get(req_id)
            if pending is not None and self._delivery_key(
                pending[0].payload
            ) != self._delivery_key(req):
                # TTT now asks for something else (another recording, corrected
                # segments): that decision was about the old delivery. Start over.
                del self._release_pending[req_id]
                self._report_retry_at.pop(req_id, None)
                pending = None
            if pending is not None:
                # Already decided to hand it back; only the release failed. Retry
                # that alone (after the wait), against the recording it was about,
                # without claiming or cutting again.
                if time.monotonic() >= self._report_retry_at.get(req_id, 0.0):
                    await self._release(*pending)
                return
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
                    await self._report_problem(
                        work_item,
                        "Waiting for the game's recording: the camera manager's "
                        "Soccer-Cam computer doesn't have it.",
                    )
                    return
                source_path = self._find_source_video(recording_dir)
                if not source_path:
                    self._notify_missing_footage(req, recording_dir)
                    await self._report_problem(
                        work_item,
                        "Waiting for the game video: the camera manager's "
                        "Soccer-Cam cuts clips once the game has been trimmed.",
                    )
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
                # Decisions from here on (a release, too) are about what was claimed.
                work_item = WorkItem(CLIP, req_id, req)

            # Extract clips
            segments = req.get("segments", [])
            if not segments:
                logger.warning(f"Clip request {req_id} has no segments, skipping")
                await self._report_problem(
                    work_item, "The request has no clips in it.", retryable=False
                )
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
                        await self._release(
                            work_item,
                            "Soccer-Cam could not cut every clip from the recording; "
                            "the camera manager can deliver it by hand.",
                        )
                    else:
                        # Kept and tried again: tell the requester why it's late.
                        await self._report_problem(
                            work_item,
                            f"Soccer-Cam could cut only {len(clip_paths)} of "
                            f"{len(segments)} clips from the recording; it will "
                            "try again.",
                        )
                else:
                    await self._report_problem(
                        work_item,
                        f"Soccer-Cam could cut only {len(clip_paths)} of "
                        f"{len(segments)} clips from the game video.",
                    )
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
                    # full disk); after CUT_ATTEMPTS failures in a row it is taken
                    # to be the clips themselves, and an exact-recording request is
                    # handed back.
                    failures = self._count_cut_failure(delivery_key)
                    logger.error(
                        f"Could not prepare clip request {req_id} for delivery "
                        f"(failure {failures} of {self.CUT_ATTEMPTS}): {e}",
                        exc_info=True,
                    )
                    self._upload_error = (
                        "Soccer-Cam could not prepare the clips for delivery."
                    )
                    self._upload_error_retryable = failures < self.CUT_ATTEMPTS
                    result = None
                else:
                    # Cut and prepared: the run of cut/prepare failures is over,
                    # whatever the upload's outcome.
                    self._cut_failures.pop(delivery_key, None)
            else:
                logger.error(
                    f"Unknown delivery_method {delivery_method!r} for request {req_id}"
                )
                await self._report_problem(
                    work_item,
                    f"This Soccer-Cam version can't deliver by {delivery_method!r}.",
                    retryable=False,
                )
                return

            if result is None:
                # Upload failure already logged; the request stays in progress and is
                # tried again on the next poll. Tell the requester why it's late.
                await self._report_problem(
                    work_item,
                    self._upload_error or "The upload failed.",
                    retryable=self._upload_error_retryable,
                )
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
        self._reported_problem.pop(work_item.id, None)
        self.delivery_ledger.forget(delivery_key)
        self.delivery_ledger.forget_prefix(f"{delivery_key}:part:")
        return True

    async def _report_problem(
        self, work_item: WorkItem, reason: str, *, retryable: bool = True
    ) -> None:
        """Tell the requester why this attempt didn't deliver a request.

        The request keeps its status (an exact-recording request keeps its
        claim) and is tried again on the next poll; the reason is reported once
        per reason. An exact-recording request is handed back instead when
        retrying can't fix it (``retryable=False``, e.g. YouTube isn't
        connected), with the reason."""
        recorded = work_item.payload.get("recording_source") is not None
        if recorded and not retryable:
            await self._release(work_item, reason)
            return
        if self._reported_problem.get(work_item.id) == reason:
            return
        if time.monotonic() < self._report_retry_at.get(work_item.id, 0.0):
            return
        try:
            await self.work.blocked(
                work_item, reason, {"retryable": True} if recorded else None
            )
        except Exception as e:
            self._report_retry_at[work_item.id] = (
                time.monotonic() + self.REPORT_RETRY_SECONDS
            )
            logger.warning(
                f"Could not report the problem with clip request {work_item.id} "
                f"(next try in {int(self.REPORT_RETRY_SECONDS)}s): {e}"
            )
            return
        self._report_retry_at.pop(work_item.id, None)
        self._reported_problem[work_item.id] = reason

    async def _release(self, work_item: WorkItem, reason: str) -> None:
        """Give a claimed exact-recording request back for manual fulfilment. If
        TTT doesn't take it, the release alone is retried after
        ``REPORT_RETRY_SECONDS``."""
        try:
            await self.work.blocked(work_item, reason)
        except Exception as e:
            self._release_pending[work_item.id] = (work_item, reason)
            self._report_retry_at[work_item.id] = (
                time.monotonic() + self.REPORT_RETRY_SECONDS
            )
            logger.error(
                f"Failed to release clip request {work_item.id} (next try in "
                f"{int(self.REPORT_RETRY_SECONDS)}s): {e}"
            )
            return
        self._release_pending.pop(work_item.id, None)
        self._report_retry_at.pop(work_item.id, None)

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
        self._upload_error = ""
        self._upload_error_retryable = True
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
            self._upload_error = (
                f"Google Drive delivery isn't possible yet: {credential_error}"
            )
            # The requester can fix this (relink Drive, pick another folder), and
            # the next claim mints a new upload block: keep it, don't hand it back.
            self._upload_error_retryable = True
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
            self._upload_error = (
                "The camera manager's Soccer-Cam has no Google Drive folder set up."
            )
            self._upload_error_retryable = False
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
                self._upload_error = (
                    "The Google Drive upload failed; it will be retried."
                )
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
        self._upload_error = "The Google Drive upload failed; it will be retried."
        self._upload_error_retryable = True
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
        self._upload_error = "The YouTube upload failed; it will be retried."
        self._upload_error_retryable = True
        if not self.youtube_uploader:
            logger.error(
                f"YouTube delivery requested for {req_id} but no YouTube uploader configured"
            )
            self._upload_error = (
                "The camera manager's Soccer-Cam isn't connected to YouTube."
            )
            self._upload_error_retryable = False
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
