"""Tests for clip extraction and highlight compilation tasks."""

import asyncio
import json
from contextlib import suppress
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import av
import httpx
import numpy as np
import pytest

from video_grouper.task_processors.clip_processor import ClipProcessor
from video_grouper.task_processors.queue_type import QueueType
from video_grouper.task_processors.tasks.clips.clip_extraction_task import (
    ClipExtractionTask,
    source_version,
)
from video_grouper.task_processors.tasks.clips.highlight_compilation_task import (
    HighlightCompilationTask,
)

# ---------------------------------------------------------------------------
# ClipExtractionTask
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def mock_ffmpeg():
    """Use real PyAV for the frame-accurate extraction test."""
    yield


class TestClipExtractionTask:
    def _make_task(self, **overrides):
        defaults = {
            "tag_id": "aaa-111",
            "clip_id": "bbb-222",
            "game_session_id": "ccc-333",
            "group_dir": "/storage/2026-01-15",
            "trimmed_video_path": "/storage/2026-01-15/trimmed.mp4",
            "clip_start": 85.0,
            "clip_end": 115.0,
            "clip_output_path": "/storage/2026-01-15/clips/clip_aaa-111_85s.mp4",
        }
        defaults.update(overrides)
        return ClipExtractionTask(**defaults)

    def test_queue_type(self):
        assert ClipExtractionTask.queue_type() == QueueType.CLIPS

    def test_task_type(self):
        task = self._make_task()
        assert task.task_type == "clip_extraction"

    def test_serialize_deserialize(self):
        task = self._make_task()
        data = task.serialize()
        restored = ClipExtractionTask.deserialize(data)
        assert restored.tag_id == task.tag_id
        assert restored.clip_start == task.clip_start
        assert restored.clip_output_path == task.clip_output_path

    def test_serialize_keeps_the_requested_upload_privacy(self):
        task = self._make_task(privacy_status="unlisted")
        restored = ClipExtractionTask.deserialize(task.serialize())
        assert restored.privacy_status == "unlisted"

    def test_a_task_saved_before_upload_privacy_existed_loads(self):
        data = self._make_task().serialize()
        del data["privacy_status"]
        assert ClipExtractionTask.deserialize(data).privacy_status is None

    def test_get_item_path(self):
        task = self._make_task()
        assert task.get_item_path() == task.clip_output_path

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "replace_at", ["before_claim", "during_cut", "during_upload", "never"]
    )
    async def test_leased_clip_never_attaches_replaced_footage(
        self, tmp_path, replace_at
    ):
        recording = tmp_path / "match-raw.mp4"
        recording.write_bytes(b"original")
        task = self._make_task(
            group_dir=str(tmp_path),
            trimmed_video_path=str(recording),
            source_stamp=source_version(str(recording)),
            render_plan={"attempt_id": "fixture-attempt"},
        )
        api = MagicMock()
        api.claim_clip = AsyncMock(
            return_value={"clip_start_offset": 4, "clip_end_offset": 14}
        )
        api.finish_clip = AsyncMock(return_value={})
        queue = ClipProcessor(str(tmp_path), MagicMock(), api)

        async def cut(_task):
            assert (_task.clip_start, _task.clip_end) == (4, 14)
            if replace_at == "during_cut":
                recording.write_bytes(b"new recording")
            return True

        async def upload_clip(_task):
            if replace_at == "during_upload":
                recording.write_bytes(b"retrimmed during upload")
            return "fixture-id"

        if replace_at == "before_claim":
            recording.write_bytes(b"new recording")
        with (
            patch(
                "video_grouper.task_processors.recording_locator.trimmed_raw_for",
                return_value=str(recording),
            ),
            patch.object(ClipExtractionTask, "execute", autospec=True, side_effect=cut),
            patch.object(queue, "_upload_clip", side_effect=upload_clip) as upload,
        ):
            await queue.process_item(task)
        if replace_at == "never":
            upload.assert_awaited_once()
            api.finish_clip.assert_awaited_once_with(
                task.clip_id, "fixture-attempt", "ready", "fixture-id"
            )
        else:
            if replace_at == "during_upload":
                upload.assert_awaited_once()
            else:
                upload.assert_not_called()
            api.finish_clip.assert_awaited_once_with(
                task.clip_id, "fixture-attempt", "pending", None
            )
        if replace_at == "before_claim":
            api.claim_clip.assert_not_called()

    @pytest.mark.asyncio
    async def test_a_leased_clip_with_no_video_is_failed_not_ready(self, tmp_path):
        """A clip is watched on YouTube: an upload that returns no video id (YouTube
        not connected, or the upload discarded) finishes the lease as failed, never as
        ready with no video (integration audit 2026-12-04)."""
        recording = tmp_path / "match-raw.mp4"
        recording.write_bytes(b"original")
        task = self._make_task(
            group_dir=str(tmp_path),
            trimmed_video_path=str(recording),
            source_stamp=source_version(str(recording)),
            render_plan={"attempt_id": "fixture-attempt"},
        )
        api = MagicMock()
        api.claim_clip = AsyncMock(
            return_value={"clip_start_offset": 4, "clip_end_offset": 14}
        )
        api.finish_clip = AsyncMock(return_value={})
        queue = ClipProcessor(str(tmp_path), MagicMock(), api)
        with (
            patch(
                "video_grouper.task_processors.recording_locator.trimmed_raw_for",
                return_value=str(recording),
            ),
            patch.object(
                ClipExtractionTask, "execute", autospec=True, return_value=True
            ),
            patch.object(queue, "_upload_clip", AsyncMock(return_value=None)),
        ):
            await queue.process_item(task)
        api.finish_clip.assert_awaited_once_with(
            task.clip_id, "fixture-attempt", "failed", None
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("remote_status", ["generating", "ready"])
    async def test_lost_ready_update_resumes_without_extracting_or_uploading_again(
        self, tmp_path, remote_status
    ):
        api = MagicMock()
        api.get_clip = AsyncMock(return_value={"status": "pending"})
        ready_sent = asyncio.Event()

        async def lose_ready(_clip_id, *, status, **_kwargs):
            if status == "ready":
                ready_sent.set()
                raise httpx.ReadError("connection dropped")
            return {"status": status}

        api.update_clip = AsyncMock(side_effect=lose_ready)
        task = self._make_task()
        queue = ClipProcessor(str(tmp_path), MagicMock(), api)
        queue._in_progress_item = task
        with (
            patch.object(ClipExtractionTask, "execute", return_value=True) as extract,
            patch.object(
                queue, "_upload_to_youtube", return_value="fixture-id"
            ) as upload,
        ):
            processing = asyncio.create_task(queue.process_item(task))
            try:
                await asyncio.wait_for(ready_sent.wait(), 3)
            finally:
                processing.cancel()
                with suppress(asyncio.CancelledError):
                    await processing
            extract.assert_awaited_once()
            upload.assert_awaited_once()

        queue_file = tmp_path / queue.get_state_file_name()
        saved_task = json.loads(queue_file.read_text(encoding="utf-8"))["in_progress"]
        restored = ClipExtractionTask.deserialize(saved_task)
        assert restored.status_to_report == "ready"
        assert restored.youtube_video_id == "fixture-id"

        api.get_clip.return_value = {"status": remote_status}
        api.update_clip = AsyncMock(return_value={"status": "ready"})
        restarted = ClipProcessor(str(tmp_path), MagicMock(), api)
        restarted._in_progress_item = restored
        with (
            patch.object(ClipExtractionTask, "execute") as extract,
            patch.object(restarted, "_upload_to_youtube") as upload,
        ):
            await restarted.process_item(restored)
            extract.assert_not_called()
            upload.assert_not_called()
        if remote_status == "ready":
            api.update_clip.assert_not_called()
        else:
            api.update_clip.assert_awaited_once_with(
                task.clip_id,
                status="ready",
                file_path=task.clip_output_path,
                youtube_video_id="fixture-id",
                strict=True,
            )

    @pytest.mark.asyncio
    async def test_execute_uses_exact_bounds_and_replaces_the_output(self, tmp_path):
        output = tmp_path / "clip.mp4"
        output.write_bytes(b"old")
        task = self._make_task(clip_output_path=str(output))

        async def extract(input_path, start, end, staged_path):
            assert input_path == task.trimmed_video_path
            assert (start, end) == (task.clip_start, task.clip_end)
            assert Path(staged_path) != output
            assert output.read_bytes() == b"old"
            Path(staged_path).write_bytes(b"exact")

        with patch(
            "video_grouper.task_processors.tasks.clips.clip_extraction_task.extract_clip",
            side_effect=extract,
        ):
            assert await task.execute()
        assert output.read_bytes() == b"exact"
        assert list(tmp_path.iterdir()) == [output]

    @pytest.mark.asyncio
    async def test_execute_keeps_existing_clip_when_replacement_fails(self, tmp_path):
        output = tmp_path / "clip.mp4"
        output.write_bytes(b"old")
        task = self._make_task(clip_output_path=str(output))

        async def fail(_input_path, _start, _end, staged_path):
            Path(staged_path).write_bytes(b"incomplete")
            raise RuntimeError("decode failed")

        with patch(
            "video_grouper.task_processors.tasks.clips.clip_extraction_task.extract_clip",
            side_effect=fail,
        ):
            assert not await task.execute()
        assert output.read_bytes() == b"old"
        assert list(tmp_path.iterdir()) == [output]

    @pytest.mark.asyncio
    async def test_between_keyframes_the_cut_begins_on_the_selected_play(
        self, tmp_path
    ):
        recording = tmp_path / "recording.mp4"
        output = tmp_path / "clip.mp4"
        with av.open(str(recording), mode="w") as container:
            stream = container.add_stream("libx264", rate=30)
            stream.width = stream.height = 64
            stream.pix_fmt = "yuv420p"
            stream.codec_context.gop_size = 90
            stream.codec_context.max_b_frames = 0
            stream.options = {"sc_threshold": "0"}
            for index in range(60):
                pixels = np.zeros((64, 64, 3), dtype=np.uint8)
                pixels[:, :, 0 if index < 30 else 2] = 255
                frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
                frame.pts = index
                container.mux(stream.encode(frame))
            container.mux(stream.encode(None))

        task = self._make_task(
            trimmed_video_path=str(recording),
            clip_start=1.25,
            clip_end=1.75,
            clip_output_path=str(output),
        )
        assert await task.execute()
        with av.open(str(output)) as container:
            frames = list(container.decode(video=0))
        assert len(frames) == 15
        first = frames[0].to_ndarray(format="rgb24")[0, 0]
        assert first[2] > 230 and first[0] < 25


# ---------------------------------------------------------------------------
# HighlightCompilationTask
# ---------------------------------------------------------------------------


class TestHighlightCompilationTask:
    def _make_task(self, **overrides):
        defaults = {
            "highlight_id": "hl-1",
            "title": "Game Highlights",
            "player_name": "Alice",
            "clip_local_paths": ("/clips/c1.mp4", "/clips/c2.mp4"),
            "output_dir": "/storage/highlights",
        }
        defaults.update(overrides)
        return HighlightCompilationTask(**defaults)

    def test_queue_type(self):
        assert HighlightCompilationTask.queue_type() == QueueType.CLIPS

    def test_task_type(self):
        task = self._make_task()
        assert task.task_type == "highlight_compilation"

    def test_serialize_deserialize(self):
        task = self._make_task()
        data = task.serialize()
        restored = HighlightCompilationTask.deserialize(data)
        assert restored.highlight_id == task.highlight_id
        assert restored.clip_local_paths == task.clip_local_paths

    def test_output_path(self):
        task = self._make_task(title="Season Best")
        assert task.output_path.endswith("Season Best.mp4")

    @pytest.mark.asyncio
    async def test_execute_calls_combine_videos(self):
        task = self._make_task()
        with (
            patch(
                "video_grouper.task_processors.tasks.clips.highlight_compilation_task.combine_videos",
                new_callable=AsyncMock,
                return_value=True,
            ) as mock_combine,
            patch("builtins.open", MagicMock()),
            patch("os.remove", MagicMock()),
        ):
            result = await task.execute()
        assert result is True
        mock_combine.assert_called_once()


# ---------------------------------------------------------------------------
# ClipProcessor upload privacy
# ---------------------------------------------------------------------------


class TestClipUploadPrivacy:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("requested", "uploaded"), [("unlisted", "unlisted"), (None, "public")]
    )
    async def test_clip_upload_uses_the_requested_privacy_or_the_config(
        self, tmp_path, requested, uploaded
    ):
        from video_grouper.task_processors.clip_processor import ClipProcessor

        clip_file = tmp_path / "clip.mp4"
        clip_file.write_bytes(b"clip")
        config = MagicMock()
        # A non-default config value, so a hard-coded "private" fallback would fail.
        config.youtube.privacy_status = "public"
        uploader = MagicMock()
        uploader.upload_video.return_value = "yt-id"
        api = MagicMock()
        api.get_clip = AsyncMock(return_value={"status": "pending"})
        api.update_clip = AsyncMock(return_value={})
        processor = ClipProcessor(str(tmp_path), config, api, youtube_uploader=uploader)
        task = ClipExtractionTask(
            tag_id="aaa-111",
            clip_id="bbb-222",
            game_session_id="ccc-333",
            group_dir=str(tmp_path),
            trimmed_video_path=str(tmp_path / "trimmed.mp4"),
            clip_start=1.0,
            clip_end=2.0,
            clip_output_path=str(clip_file),
            privacy_status=requested,
        )

        with patch.object(ClipExtractionTask, "execute", AsyncMock(return_value=True)):
            await processor._process_clip(task)

        assert uploader.upload_video.call_args.kwargs["privacy_status"] == uploaded
        api.update_clip.assert_awaited_with(
            "bbb-222",
            status="ready",
            file_path=str(clip_file),
            youtube_video_id="yt-id",
            strict=True,
        )
