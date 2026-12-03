"""A restart between a YouTube upload and the server recording its id must not
upload the clip again.

The window is real: after YouTube accepts an upload, the uploader waits up to
UPLOAD_SETTLE_TIMEOUT_SECONDS to confirm the video survived, then the server
is updated. A restart or a failed server update anywhere in there used to
replay the task from the start and upload a second copy.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from video_grouper.task_processors.clip_processor import (
    ClipProcessor,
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
        api.update_clip = AsyncMock(return_value={})
        api.update_highlight = AsyncMock(return_value={})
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
    uploader.video_exists.return_value = True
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
        uploader.video_exists.assert_called_once_with("yt-1")
        assert _ready_ids(second.api_client) == ["yt-1"]
        assert UploadLedger(str(tmp_path)).get("clip:ccc-333") is None

    @pytest.mark.asyncio
    async def test_a_failed_server_update_is_retried_with_the_same_video(
        self, tmp_path
    ):
        uploader = _uploader_that_accepts("yt-1")
        api = MagicMock()
        api.update_clip = AsyncMock(
            side_effect=[{}, RuntimeError("server unreachable"), {}]
        )
        processor = _processor(tmp_path, uploader, api)
        with pytest.raises(RuntimeError):
            await processor.process_item(_clip_task(tmp_path))
        await processor.process_item(_clip_task(tmp_path))

        assert uploader.upload_video.call_count == 1
        assert _ready_ids(api) == ["yt-1", "yt-1"]
        assert UploadLedger(str(tmp_path)).get("clip:ccc-333") is None

    @pytest.mark.asyncio
    async def test_a_saved_video_youtube_no_longer_has_is_uploaded_again(
        self, tmp_path
    ):
        UploadLedger(str(tmp_path)).record("clip:ccc-333", "gone")
        uploader = _uploader_that_accepts("yt-2")
        uploader.video_exists.return_value = False
        processor = _processor(tmp_path, uploader)
        await processor.process_item(_clip_task(tmp_path))

        uploader.upload_video.assert_called_once()
        assert _ready_ids(processor.api_client) == ["yt-2"]
        assert UploadLedger(str(tmp_path)).get("clip:ccc-333") is None

    @pytest.mark.asyncio
    async def test_an_unanswered_check_keeps_the_saved_video(self, tmp_path):
        UploadLedger(str(tmp_path)).record("clip:ccc-333", "yt-1")
        uploader = _uploader_that_accepts("yt-2")
        uploader.video_exists.return_value = None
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
        processor = _processor(tmp_path, uploader)
        await processor.process_item(_clip_task(tmp_path))

        assert _ready_ids(processor.api_client) == [None]
        assert UploadLedger(str(tmp_path)).get("clip:ccc-333") is None

    @pytest.mark.asyncio
    async def test_a_highlight_is_not_uploaded_twice_either(self, tmp_path):
        (tmp_path / "Reel.mp4").write_bytes(b"reel")

        def highlight():
            task = HighlightCompilationTask(
                highlight_id="hhh-444",
                title="Reel",
                player_name="",
                clip_local_paths=(),
                output_dir=str(tmp_path),
            )
            object.__setattr__(task, "execute", AsyncMock(return_value=True))
            return task

        uploader = _uploader_that_accepts("yt-h", then=Crash())
        first = _processor(tmp_path, uploader)
        with pytest.raises(Crash):
            await first.process_item(highlight())
        uploader.upload_video.reset_mock()
        second = _processor(tmp_path, uploader)
        await second.process_item(highlight())

        uploader.upload_video.assert_not_called()
        ready = second.api_client.update_highlight.call_args
        assert ready.kwargs["youtube_video_id"] == "yt-h"
        assert UploadLedger(str(tmp_path)).get("highlight:hhh-444") is None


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

    @pytest.mark.parametrize(
        ("response", "expected"),
        [({"items": [{"id": "yt-1"}]}, True), ({"items": []}, False), ("junk", None)],
    )
    def test_video_exists(self, response, expected):
        up = YouTubeUploader.__new__(YouTubeUploader)
        up.youtube = MagicMock()
        up.youtube.videos.return_value.list.return_value.execute.return_value = response
        assert up.video_exists("yt-1") is expected

    def test_video_exists_is_unknown_when_the_check_fails(self):
        up = YouTubeUploader.__new__(YouTubeUploader)
        up.youtube = MagicMock()
        up.youtube.videos.return_value.list.return_value.execute.side_effect = OSError()
        assert up.video_exists("yt-1") is None
