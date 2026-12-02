"""Tests for clip extraction and highlight compilation tasks."""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import av
import numpy as np
import pytest

from video_grouper.task_processors.queue_type import QueueType
from video_grouper.task_processors.tasks.clips.clip_extraction_task import (
    ClipExtractionTask,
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

    def test_get_item_path(self):
        task = self._make_task()
        assert task.get_item_path() == task.clip_output_path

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
