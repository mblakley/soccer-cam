"""A restart between a YouTube upload and the server recording its id must not
upload the clip again.

The window is real: after YouTube accepts an upload, the uploader waits up to
UPLOAD_SETTLE_TIMEOUT_SECONDS to confirm the video survived, then the server
is updated. A restart or a failed server update anywhere in there used to
replay the task from the start and upload a second copy.
"""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from video_grouper.api_integrations.moment_api_client import MomentApiClient
from video_grouper.task_processors.clip_processor import (
    UPLOAD_LEDGER_FILE,
    ClipProcessor,
    ClipUploadFailedError,
    UploadLedger,
)
from video_grouper.task_processors.tasks.clips.clip_extraction_task import (
    ClipExtractionTask,
)
from video_grouper.task_processors.tasks.clips.highlight_compilation_task import (
    HighlightCompilationTask,
)
from video_grouper.utils.youtube_upload import YouTubeUploader


class Crash(BaseException):
    """Stands in for the process dying: nothing after it runs."""


def _config():
    config = MagicMock()
    config.youtube.privacy_status = "unlisted"
    return config


def _clip_task(tmp_path) -> ClipExtractionTask:
    clip = tmp_path / "clips" / "clip.mp4"
    clip.parent.mkdir(exist_ok=True)
    clip.write_bytes(b"clip")
    task = ClipExtractionTask(
        tag_id="aaa-111",
        clip_id="ccc-333",
        game_session_id="bbb-222",
        group_dir=str(tmp_path),
        trimmed_video_path=str(tmp_path / "trimmed.mp4"),
        clip_start=1.0,
        clip_end=5.0,
        clip_output_path=str(clip),
    )
    task.execute = AsyncMock(return_value=True)
    return task


def _processor(tmp_path, uploader, api=None) -> ClipProcessor:
    if api is None:
        api = MagicMock()
        api.get_clip = AsyncMock(return_value={"status": "generating"})
        api.update_clip = AsyncMock(return_value={})
    return ClipProcessor(str(tmp_path), _config(), api, youtube_uploader=uploader)


def _uploader_that_accepts(video_id="yt-1", then=None):
    """An uploader that reports *video_id* as accepted, then does *then*."""
    uploader = MagicMock()

    def upload(path, **kwargs):
        kwargs["on_video_id"](video_id)
        if then is not None:
            raise then
        return video_id

    uploader.upload_video.side_effect = upload
    uploader.confirm_upload_settled.return_value = "processed"
    return uploader


def _ready_ids(api) -> list:
    return [
        c.kwargs.get("youtube_video_id")
        for c in api.update_clip.call_args_list
        if c.kwargs.get("status") == "ready"
    ]


class TestRestartAfterUpload:
    @pytest.mark.asyncio
    async def test_a_crash_after_upload_before_the_id_is_saved_does_not_upload_again(
        self, tmp_path
    ):
        # First run: YouTube accepts the upload, then the process dies while
        # the uploader is still confirming the video.
        uploader = _uploader_that_accepts("yt-1", then=Crash())
        first = _processor(tmp_path, uploader)
        task = _clip_task(tmp_path)
        with pytest.raises(Crash):
            await first.process_item(task)
        assert _ready_ids(first.api_client) == []
        assert UploadLedger(str(tmp_path)).get("clip:ccc-333") == "yt-1"

        # Restart: the restored task runs again on a new processor.
        uploader.upload_video.reset_mock()
        second = _processor(tmp_path, uploader)
        replay = _clip_task(tmp_path)
        await second.process_item(replay)

        uploader.upload_video.assert_not_called()
        replay.execute.assert_not_called()
        uploader.confirm_upload_settled.assert_called_once_with("yt-1")
        assert _ready_ids(second.api_client) == ["yt-1"]
        assert UploadLedger(str(tmp_path)).get("clip:ccc-333") is None

    @pytest.mark.asyncio
    async def test_a_failed_server_update_keeps_the_id_and_the_retry_reuses_it(
        self, tmp_path
    ):
        """Through the real API client: TTT fails the "ready" update with a
        503. The processor waits and retries with the same YouTube id; the
        clip is never uploaded twice and the saved id is dropped only once
        TTT has it."""
        # get clip, generating, ready (fails), ready
        statuses = iter([200, 200, 503, 200])
        seen: list[tuple[str, dict]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            status = next(statuses)
            if request.method == "PATCH":
                seen.append((str(status), json.loads(request.content)))
            if request.method == "GET":
                return httpx.Response(
                    status, json={"id": "ccc-333", "status": "pending"}
                )
            return httpx.Response(status, json={"id": "ccc-333"})

        api = MomentApiClient("https://api.example.test", "token")
        # conftest replaces httpx.AsyncClient for every test; use the real
        # class so the request goes through the real client code.
        api._client = httpx._client.AsyncClient(
            base_url="https://api.example.test", transport=httpx.MockTransport(handler)
        )
        uploader = _uploader_that_accepts("yt-1")
        processor = _processor(tmp_path, uploader, api)
        processor.ttt_retry_seconds = 0

        await processor.process_item(_clip_task(tmp_path))

        assert uploader.upload_video.call_count == 1
        ready = [body for _, body in seen if body.get("status") == "ready"]
        assert [body["youtube_video_id"] for body in ready] == ["yt-1", "yt-1"]
        assert seen[-1][0] == "200"
        assert UploadLedger(str(tmp_path)).get("clip:ccc-333") is None
        await api.close()

    @pytest.mark.asyncio
    async def test_a_saved_video_youtube_no_longer_has_is_uploaded_again(
        self, tmp_path
    ):
        UploadLedger(str(tmp_path)).record("clip:ccc-333", "gone")
        uploader = _uploader_that_accepts("yt-2")
        uploader.confirm_upload_settled.side_effect = ["discarded", "processed"]
        processor = _processor(tmp_path, uploader)
        await processor.process_item(_clip_task(tmp_path))

        uploader.upload_video.assert_called_once()
        assert _ready_ids(processor.api_client) == ["yt-2"]
        assert UploadLedger(str(tmp_path)).get("clip:ccc-333") is None

    @pytest.mark.asyncio
    async def test_a_video_still_processing_is_reused(self, tmp_path):
        # "present" is also what the check answers when it could not reach
        # YouTube at all: keep the id rather than risk a duplicate.
        UploadLedger(str(tmp_path)).record("clip:ccc-333", "yt-1")
        uploader = _uploader_that_accepts("yt-2")
        uploader.confirm_upload_settled.return_value = "present"
        processor = _processor(tmp_path, uploader)
        await processor.process_item(_clip_task(tmp_path))

        uploader.upload_video.assert_not_called()
        assert _ready_ids(processor.api_client) == ["yt-1"]

    @pytest.mark.asyncio
    async def test_an_upload_youtube_discards_is_not_remembered(self, tmp_path):
        uploader = MagicMock()

        def accepted_then_discarded(path, **kwargs):
            kwargs["on_video_id"]("discarded-id")
            return None

        uploader.upload_video.side_effect = accepted_then_discarded
        uploader.confirm_upload_settled.return_value = "discarded"
        processor = _processor(tmp_path, uploader)
        # Holistic review F7: a cut clip YouTube gave no video for is retried by
        # the queue first (often a passing failure), not failed at once ...
        with pytest.raises(ClipUploadFailedError):
            await processor.process_item(_clip_task(tmp_path))
        assert uploader.upload_video.call_count == 1
        # ... and failed only once the queue's retries are used up.
        processor._retry_counts["ccc-333"] = processor._max_retries
        await processor.process_item(_clip_task(tmp_path))

        # No video, so not ready: TTT is told the clip failed, never "ready" with no id.
        assert _ready_ids(processor.api_client) == []
        statuses = [
            c.kwargs.get("status")
            for c in processor.api_client.update_clip.call_args_list
        ]
        assert statuses[-1] == "failed"
        assert UploadLedger(str(tmp_path)).get("clip:ccc-333") is None

    @pytest.mark.asyncio
    async def test_an_error_after_acceptance_keeps_the_accepted_video(self, tmp_path):
        # YouTube accepted the upload, then something in the uploader failed
        # (here the processing check). The id must not be thrown away.
        uploader = _uploader_that_accepts(
            "yt-1", then=RuntimeError("status check broke")
        )
        processor = _processor(tmp_path, uploader)
        await processor.process_item(_clip_task(tmp_path))

        uploader.upload_video.assert_called_once()
        assert _ready_ids(processor.api_client) == ["yt-1"]

    @pytest.mark.asyncio
    async def test_a_rejected_saved_video_is_forgotten(self, tmp_path):
        from video_grouper.utils.youtube_upload import YouTubeUploadRejectedError

        UploadLedger(str(tmp_path)).record("clip:ccc-333", "rejected")
        uploader = _uploader_that_accepts("yt-2")
        uploader.confirm_upload_settled.side_effect = [
            YouTubeUploadRejectedError("rejected"),
            "processed",
        ]
        processor = _processor(tmp_path, uploader)
        await processor.process_item(_clip_task(tmp_path))
        assert _ready_ids(processor.api_client) == ["yt-2"]

    @pytest.mark.asyncio
    async def test_smoke_mode_never_checks_youtube(self, tmp_path):
        UploadLedger(str(tmp_path)).record("clip:ccc-333", "yt-real")
        uploader = MagicMock()
        uploader.skip_upload = True
        uploader.upload_video.return_value = "smoke-1"
        processor = _processor(tmp_path, uploader)
        await processor.process_item(_clip_task(tmp_path))

        uploader.confirm_upload_settled.assert_not_called()
        assert _ready_ids(processor.api_client) == ["smoke-1"]


class TestUploaderReportsTheIdFirst:
    def test_the_id_is_reported_before_the_processing_check(self, tmp_path):
        video = tmp_path / "clip.mp4"
        video.write_bytes(b"x" * 32)
        up = YouTubeUploader.__new__(YouTubeUploader)
        up.youtube = MagicMock()
        up.skip_upload = False
        up._long_uploads_status = "allowed"
        up.youtube.videos.return_value.insert.return_value.next_chunk.return_value = (
            None,
            {"id": "yt-1"},
        )
        order = []

        def settle(video_id):
            order.append(("settle", video_id))
            raise Crash()

        with (
            patch(
                "video_grouper.utils.youtube_upload._video_duration_seconds",
                return_value=10,
            ),
            patch("video_grouper.utils.youtube_upload.MediaFileUpload"),
            patch.object(up, "_confirm_upload_settled", side_effect=settle),
        ):
            with pytest.raises(Crash):
                up.upload_video(
                    str(video),
                    "t",
                    "d",
                    on_video_id=lambda vid: order.append(("saved", vid)),
                )
        assert order == [("saved", "yt-1"), ("settle", "yt-1")]


class TestRestoredFromTheSavedQueue:
    @pytest.mark.asyncio
    async def test_the_in_progress_task_restored_after_a_crash_reuses_the_id(
        self, tmp_path
    ):
        """Drive the real queue persistence: the task is saved as in progress,
        the process dies after YouTube accepted the upload, and the restarted
        processor restores the task from disk and finishes it."""
        from video_grouper.task_processors.register_tasks import register_service_tasks

        register_service_tasks()  # what the service does at startup
        uploader = _uploader_that_accepts("yt-1", then=Crash())
        first = _processor(tmp_path, uploader)
        task = _clip_task(tmp_path)
        first._in_progress_item = task
        await first.save_state()
        with pytest.raises(Crash):
            await first.process_item(task)

        uploader.upload_video.reset_mock()
        second = _processor(tmp_path, uploader)
        second._queue = asyncio.PriorityQueue()
        await second.load_state()
        _, _, restored = second._queue.get_nowait()
        assert isinstance(restored, ClipExtractionTask)
        assert restored.clip_id == "ccc-333"
        with patch.object(ClipExtractionTask, "execute", AsyncMock(return_value=True)):
            await second.process_item(restored)

        uploader.upload_video.assert_not_called()
        assert _ready_ids(second.api_client) == ["yt-1"]


class TestLedgerFile:
    def test_an_unreadable_ledger_is_set_aside_not_overwritten(self, tmp_path):
        (tmp_path / UPLOAD_LEDGER_FILE).write_text('{"clip:a": "yt-a", trunc')
        ledger = UploadLedger(str(tmp_path))
        ledger.record("clip:b", "yt-b")

        aside = list(tmp_path.glob(f"{UPLOAD_LEDGER_FILE}.unreadable-*"))
        assert len(aside) == 1
        assert "yt-a" in aside[0].read_text()
        assert json.loads((tmp_path / UPLOAD_LEDGER_FILE).read_text()) == {
            "clip:b": "yt-b"
        }


class TestStaleReceipts:
    """Codex review 2026-12-04: a saved upload must never outlive its clip."""

    @pytest.mark.asyncio
    async def test_a_clip_the_server_already_settled_drops_its_receipt(self, tmp_path):
        # TTT recorded "ready", then the process died before forgetting the id.
        UploadLedger(str(tmp_path)).record("clip:ccc-333", "yt-1")
        processor = _processor(tmp_path, _uploader_that_accepts())
        processor.api_client.get_clip = AsyncMock(return_value={"status": "ready"})
        await processor.process_item(_clip_task(tmp_path))
        processor.api_client.update_clip.assert_not_called()
        assert UploadLedger(str(tmp_path)).get("clip:ccc-333") is None

    @pytest.mark.asyncio
    async def test_an_upload_of_replaced_footage_is_not_reused(self, tmp_path):
        # YouTube took the old cut, the process died, the trim changed: the lease is
        # handed back and the old upload is dropped, so the new cut uploads afresh.
        UploadLedger(str(tmp_path)).record("clip:ccc-333", "old-cut")
        task = _clip_task(tmp_path)
        task.render_plan = {"attempt_id": "a-1"}
        api = MagicMock()
        api.finish_clip = AsyncMock(return_value={})
        api.claim_clip = AsyncMock()
        processor = _processor(tmp_path, _uploader_that_accepts(), api=api)
        with patch.object(type(task), "source_is_current", return_value=False):
            await processor.process_item(task)
        api.finish_clip.assert_awaited_once_with("ccc-333", "a-1", "pending", None)
        api.claim_clip.assert_not_called()
        assert UploadLedger(str(tmp_path)).get("clip:ccc-333") is None


class TestFailedIsReported:
    """A checkpoint from an older version can't publish "ready"
    with no video."""

    @pytest.mark.asyncio
    async def test_an_old_ready_checkpoint_without_a_video_reports_failed(
        self, tmp_path
    ):
        task = _clip_task(tmp_path)
        task.status_to_report = "ready"  # saved by an older version
        task.youtube_video_id = None
        processor = _processor(tmp_path, _uploader_that_accepts())
        await processor.process_item(task)
        assert _ready_ids(processor.api_client) == []
        assert processor.api_client.update_clip.call_args.kwargs["status"] == "failed"


class TestLeasedReceiptsAreKeyedByAttempt:
    """Codex review round 2 (2026-12-04): an upload is reusable only by the render it
    was made for."""

    def _leased(self, tmp_path, attempt):
        task = _clip_task(tmp_path)
        task.render_plan = {"attempt_id": attempt}
        return task

    @pytest.mark.asyncio
    async def test_a_new_attempt_never_reuses_an_older_attempts_upload(self, tmp_path):
        ledger = UploadLedger(str(tmp_path))
        ledger.record("clip:ccc-333:a-old", "old-cut")
        ledger.record("clip:ccc-333", "pre-upgrade")
        api = MagicMock()
        api.claim_clip = AsyncMock(
            return_value={"clip_start_offset": 1, "clip_end_offset": 5}
        )
        api.finish_clip = AsyncMock(return_value={})
        uploader = _uploader_that_accepts("new-cut")
        processor = _processor(tmp_path, uploader, api=api)
        task = self._leased(tmp_path, "a-new")
        with patch.object(type(task), "source_is_current", return_value=True):
            await processor.process_item(task)
        uploader.upload_video.assert_called_once()
        api.finish_clip.assert_awaited_once_with("ccc-333", "a-new", "ready", "new-cut")
        assert ledger._read() == {}

    @pytest.mark.asyncio
    async def test_the_same_attempt_resumed_reuses_its_upload(self, tmp_path):
        UploadLedger(str(tmp_path)).record("clip:ccc-333:a-1", "yt-1")
        api = MagicMock()
        api.claim_clip = AsyncMock(
            return_value={"clip_start_offset": 1, "clip_end_offset": 5}
        )
        api.finish_clip = AsyncMock(return_value={})
        uploader = _uploader_that_accepts("should-not-upload")
        processor = _processor(tmp_path, uploader, api=api)
        task = self._leased(tmp_path, "a-1")
        with patch.object(type(task), "source_is_current", return_value=True):
            await processor.process_item(task)
        uploader.upload_video.assert_not_called()
        task.execute.assert_not_awaited()  # not cut again, so a failed cut can't lose it
        api.finish_clip.assert_awaited_once_with("ccc-333", "a-1", "ready", "yt-1")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("archived", [True, False])
    async def test_an_upload_survives_the_archive_removing_its_source(
        self, tmp_path, archived, mock_file_system
    ):
        """Holistic review F6: the clip uploaded, then the archive step reclaimed
        the game before TTT was told. The upload is of the right footage and is
        attached; only a source replaced by a new render drops it."""
        import json as _json
        import os as _os

        # The autouse fixture says every path exists; this source really is gone.
        mock_file_system["exists"].side_effect = _os.path.lexists
        UploadLedger(str(tmp_path)).record("clip:ccc-333:a-1", "yt-1")
        (tmp_path / "state.json").write_text(
            _json.dumps({"status": "archived" if archived else "pipeline_complete"})
        )
        api = MagicMock()
        api.claim_clip = AsyncMock(
            return_value={"clip_start_offset": 1, "clip_end_offset": 5}
        )
        api.finish_clip = AsyncMock(return_value={})
        uploader = _uploader_that_accepts("should-not-upload")
        processor = _processor(tmp_path, uploader, api=api)
        task = self._leased(tmp_path, "a-1")  # trimmed.mp4 does not exist
        with patch.object(type(task), "source_is_current", return_value=False):
            await processor.process_item(task)
        uploader.upload_video.assert_not_called()
        if archived:
            api.finish_clip.assert_awaited_once_with("ccc-333", "a-1", "ready", "yt-1")
        else:
            api.finish_clip.assert_awaited_once_with("ccc-333", "a-1", "pending", None)

    @pytest.mark.asyncio
    async def test_a_lost_attempt_drops_its_upload(self, tmp_path):
        ledger = UploadLedger(str(tmp_path))
        ledger.record("clip:ccc-333:a-1", "yt-1")
        api = MagicMock()
        api.claim_clip = AsyncMock(return_value=None)  # 409: no longer ours
        processor = _processor(tmp_path, _uploader_that_accepts(), api=api)
        task = self._leased(tmp_path, "a-1")
        with patch.object(type(task), "source_is_current", return_value=True):
            await processor.process_item(task)
        assert ledger.get("clip:ccc-333:a-1") is None


def test_confirming_a_saved_upload_signs_in_first():
    """A fresh uploader after a restart has no client: it signs in before polling.
    If it can't, there's no answer, and the id is kept (as when every check fails)
    rather than raising, which dropped the task and stranded the reel."""
    up = YouTubeUploader.__new__(YouTubeUploader)
    up.youtube = None
    up.skip_upload = False

    def signs_in():
        up.youtube = MagicMock()
        return True

    with (
        patch.object(YouTubeUploader, "_authenticate_headless", side_effect=signs_in),
        patch.object(
            YouTubeUploader, "_confirm_upload_settled", return_value="processed"
        ) as poll,
    ):
        assert up.confirm_upload_settled("vid") == "processed"
    poll.assert_called_once_with("vid")

    up.youtube = None
    with (
        patch.object(YouTubeUploader, "_authenticate_headless", return_value=False),
        patch.object(YouTubeUploader, "_confirm_upload_settled") as poll,
    ):
        assert up.confirm_upload_settled("vid") == "present"
    poll.assert_not_called()


class TestNoReelCompilationHere:
    """Reels are rendered by HighlightReelProcessor. The compile path here served a
    moment-tagging service signed in with a service key, which TTT's reel API never
    accepted; it is gone, and nothing calls TTT's reel API from here."""

    @pytest.mark.asyncio
    async def test_a_compilation_left_in_a_saved_queue_is_dropped(self, tmp_path):
        task = HighlightCompilationTask(
            highlight_id="hhh-old",
            title="Reel",
            player_name="",
            clip_local_paths=(),
            output_dir=str(tmp_path),
        )
        object.__setattr__(task, "execute", AsyncMock(return_value=True))
        api = MagicMock()
        processor = _processor(tmp_path, MagicMock(), api)
        await processor.process_item(task)
        task.execute.assert_not_awaited()
        processor.youtube_uploader.upload_video.assert_not_called()
        assert [c for c in api.mock_calls if "highlight" in str(c)] == []

    def test_the_client_has_no_reel_calls(self):
        for name in (
            "get_pending_highlights",
            "get_highlight",
            "get_highlight_clips",
            "update_highlight",
        ):
            assert not hasattr(MomentApiClient, name), name


class TestRestartDuringACut:
    @staticmethod
    async def _start(tmp_path, api, execute):
        """Start the program on the saved queue and run what it restores."""
        processor = _processor(tmp_path, _uploader_that_accepts("yt-1"), api)
        ended = []
        processor.on_clip_unfinished = ended.append
        processor._queue = asyncio.PriorityQueue()
        await processor.load_state()
        _, _, task = processor._queue.get_nowait()
        processor._in_progress_item = task
        processor._items_by_key.clear()
        with (
            patch.object(ClipExtractionTask, "execute", execute),
            patch.object(ClipExtractionTask, "source_is_current", return_value=True),
        ):
            await processor.process_item(task)
        return ended

    @pytest.fixture
    def api(self):
        api = MagicMock()
        api.claim_clip = AsyncMock(
            return_value={"clip_start_offset": 1, "clip_end_offset": 5}
        )
        api.finish_clip = AsyncMock(return_value={})
        return api

    async def _save_queue(self, tmp_path):
        from video_grouper.task_processors.register_tasks import register_service_tasks

        register_service_tasks()
        task = _clip_task(tmp_path)
        task.render_plan = {"attempt_id": "a-1"}
        first = _processor(tmp_path, None)
        first._in_progress_item = task
        await first.save_state()

    @pytest.mark.asyncio
    async def test_the_cut_runs_again_and_finishes(self, tmp_path, api):
        await self._save_queue(tmp_path)
        with pytest.raises(Crash):
            await self._start(tmp_path, api, AsyncMock(side_effect=Crash()))
        api.finish_clip.assert_not_awaited()

        ended = await self._start(tmp_path, api, AsyncMock(return_value=True))
        api.finish_clip.assert_awaited_once_with("ccc-333", "a-1", "ready", "yt-1")
        assert ended == []

    @pytest.mark.asyncio
    async def test_a_cut_that_keeps_ending_the_program_is_reported_failed(
        self, tmp_path, api
    ):
        await self._save_queue(tmp_path)
        crash = AsyncMock(side_effect=Crash())
        for _ in range(ClipProcessor.max_interrupted_cuts):
            with pytest.raises(Crash):
                await self._start(tmp_path, api, crash)

        ended = await self._start(tmp_path, api, crash)
        assert crash.await_count == ClipProcessor.max_interrupted_cuts
        api.finish_clip.assert_awaited_once_with("ccc-333", "a-1", "failed", None)
        assert [task.clip_id for task in ended] == ["ccc-333"]

    @pytest.mark.asyncio
    async def test_ordinary_shutdowns_during_a_cut_never_fail_it(self, tmp_path, api):
        await self._save_queue(tmp_path)
        shutdown = AsyncMock(side_effect=asyncio.CancelledError())
        for _ in range(ClipProcessor.max_interrupted_cuts + 2):
            with pytest.raises(asyncio.CancelledError):
                await self._start(tmp_path, api, shutdown)
        assert shutdown.await_count == ClipProcessor.max_interrupted_cuts + 2
        api.finish_clip.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_lapsed_attempt_is_looked_for_again(self, tmp_path, api):
        """The program was off so long that the server took the clip back."""
        await self._save_queue(tmp_path)
        api.claim_clip = AsyncMock(return_value=None)
        ended = await self._start(tmp_path, api, AsyncMock())
        assert [task.clip_id for task in ended] == ["ccc-333"]

    @pytest.mark.asyncio
    async def test_ordinary_failures_do_not_count_as_interruptions(self, tmp_path, api):
        task = _clip_task(tmp_path)
        task.render_plan = {"attempt_id": "a-1"}
        uploader = _uploader_that_accepts()
        uploader.upload_video.side_effect = OSError("network")
        processor = _processor(tmp_path, uploader, api)
        with patch.object(ClipExtractionTask, "source_is_current", return_value=True):
            for _ in range(5):
                with pytest.raises(ClipUploadFailedError):
                    await processor.process_item(task)
        assert task.execute.await_count == 5
