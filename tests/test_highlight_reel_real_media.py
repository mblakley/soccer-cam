"""A highlight reel rendered with the real cut and concatenation (PyAV) on tiny real videos.

The rest of the reel tests stub both, so nothing else proves that the render receipt's guards
(the source files' size and mtime, the cut's size) accept what the real cut writes: a guard
that rejected it would make every resumed reel cut and upload again. YouTube is simulated
here; the footage is generated, not camera footage.

The module-level fixtures OVERRIDE conftest's autouse ``mock_ffmpeg`` / ``mock_file_system`` /
``mock_httpx`` so real PyAV and the real filesystem run (as in tests/test_audio_padding.py).
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from video_grouper.integrations.work.fake import FakeWorkSource
from video_grouper.task_processors import highlight_reel_processor as hrp
from video_grouper.task_processors.highlight_reel_processor import (
    HighlightReelProcessor,
)
from video_grouper.task_processors.tasks.ttt.highlight_reel_task import (
    HighlightReelTask,
)


@pytest.fixture(autouse=True)
def mock_ffmpeg():
    yield


@pytest.fixture(autouse=True)
def mock_file_system():
    yield


@pytest.fixture(autouse=True)
def mock_httpx():
    yield


def _write_video(path: Path, seconds: int, fps: int = 10) -> None:
    """A tiny real mp4 (64x64 mpeg4, a keyframe every second)."""
    import av
    import numpy as np

    with av.open(str(path), "w", format="mp4") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.width = stream.height = 64
        stream.pix_fmt = "yuv420p"
        stream.gop_size = fps
        for i in range(seconds * fps):
            img = np.full((64, 64, 3), (i * 3) % 255, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(img, format="rgb24").reformat(
                format="yuv420p", threads=1
            )
            frame.pts = i
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode(None):
            container.mux(pkt)


def _duration(path: str) -> float:
    import av

    with av.open(path) as container:
        stream = container.streams.video[0]
        return float(stream.duration * stream.time_base)


def _stage_recording(storage: Path, group: str) -> None:
    """A finished recording folder: match info, the trimmed full-field video, the broadcast
    video beside it, and a finished status."""
    from video_grouper.models import MatchInfo
    from video_grouper.utils.paths import get_trimmed_video_path

    target = storage / group
    target.mkdir(parents=True)
    (target / "match_info.ini").write_text(
        "[MATCH]\nmy_team_name = Real Media\nopponent_team_name = Rivals\n"
        "location = home\nstart_time_offset = 00:05:00\n"
    )
    info = MatchInfo.from_file(str(target / "match_info.ini"))
    raw = Path(get_trimmed_video_path(str(target), info, str(storage)))
    raw.parent.mkdir(parents=True, exist_ok=True)
    _write_video(raw, 40)
    shutil.copyfile(raw, raw.with_name(raw.name[: -len("-raw.mp4")] + ".mp4"))
    (target / "state.json").write_text(
        json.dumps({"status": "pipeline_complete", "files": {}})
    )


def _processor(storage: Path, work, uploader) -> HighlightReelProcessor:
    config = MagicMock()
    config.ttt.camera_id = "cam-real"
    return HighlightReelProcessor(
        storage_path=str(storage), config=config, work=work, youtube_uploader=uploader
    )


def _clip(idx: int, start: int, end: int) -> dict:
    return {
        "id": f"clip-{idx}",
        "game_video_id": "game-video-1",
        "start_time": start,
        "end_time": end,
        "title": f"Clip {idx}",
        "recording_group_dir": "game-real",
        "camera_id": "cam-real",
    }


@pytest.mark.asyncio
async def test_a_real_cut_is_kept_and_uploaded_on_the_next_run_not_cut_again(tmp_path):
    _stage_recording(tmp_path, "game-real")
    clips = {"reel-real": [_clip(0, 5, 10), _clip(1, 20, 25)]}
    reel = {"id": "reel-real", "title": "Real media", "status": "generating"}

    # The first run cuts for real; the upload fails.
    failing = MagicMock()
    failing.channel_id.return_value = "UC-this-install"  # one channel, both runs
    failing.upload_video = MagicMock(side_effect=RuntimeError("network down"))
    first = FakeWorkSource(details={k: {"clips": v} for k, v in clips.items()})
    await _processor(tmp_path, first, failing).process_item(
        HighlightReelTask(ttt_id=reel["id"], payload=reel)
    )
    receipt = json.loads(
        (tmp_path / "highlights" / "receipts" / "reel-real.json").read_text()
    )
    cut = receipt["rendered"]
    assert os.path.getsize(cut) == receipt["size"] > 0
    assert 8 <= _duration(cut) <= 12  # two five-second clips

    # The next run finds that exact cut by its receipt and uploads it; nothing is cut again.
    uploader = MagicMock()
    uploader.channel_id.return_value = "UC-this-install"  # one channel, both runs
    uploader.upload_video = MagicMock(return_value="YTREAL00001")
    second = FakeWorkSource(details={k: {"clips": v} for k, v in clips.items()})
    with patch.object(hrp, "trim_video", wraps=hrp.trim_video) as trim:
        await _processor(tmp_path, second, uploader).process_item(
            HighlightReelTask(ttt_id=reel["id"], payload=reel)
        )
    trim.assert_not_called()
    assert uploader.upload_video.call_args.args[0] == cut
    (call,) = second.called("complete")
    (result,) = call.args
    assert result["youtube_video_id"] == "YTREAL00001"
