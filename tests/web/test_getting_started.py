"""The first-recording guide shown after setup."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from video_grouper.models import DirectoryState
from video_grouper.task_processors import state_auditor
from video_grouper.task_processors.state_auditor import StateAuditor
from video_grouper.task_processors.tasks.video.trim_task import TrimTask
from video_grouper.utils.config import CameraConfig, Config, StorageConfig
from video_grouper.utils.youtube_quota_project import write_quota_project
from video_grouper.web.setup.getting_started import render_getting_started


def _config(tmp_path, *, camera=True, youtube=False) -> Config:
    config = Config(storage=StorageConfig(path=str(tmp_path)))
    if camera:
        config.cameras.append(
            CameraConfig(
                name="Field cam",
                type="reolink",
                device_ip="192.168.1.50",
                username="admin",
                password="",
            )
        )
    config.youtube.enabled = youtube
    return config


def _connect_youtube(tmp_path) -> None:
    youtube = tmp_path / "youtube"
    youtube.mkdir(exist_ok=True)
    (youtube / "token.json").write_text("{}")


@pytest.mark.parametrize("camera", [True, False])
def test_asks_for_a_camera_only_without_one(tmp_path, camera):
    page = render_getting_started(_config(tmp_path, camera=camera))
    assert ("connect a camera in Setup" in page) is not camera


def test_recording_time_clears_the_configured_minimum(tmp_path):
    config = _config(tmp_path)
    config.recording.min_duration = 600
    assert "about 11 minutes" in render_getting_started(config)


def test_uploads_off_points_at_connecting_and_settings(tmp_path):
    page = render_getting_started(_config(tmp_path))
    assert "connect YouTube</a> and turn on YouTube uploads" in page
    _connect_youtube(tmp_path)
    page = render_getting_started(_config(tmp_path))
    assert "turn on YouTube uploads" in page
    assert "connect YouTube" not in page


def test_uploads_on_without_a_connection_asks_to_connect(tmp_path):
    page = render_getting_started(_config(tmp_path, youtube=True))
    assert "connect YouTube" in page
    assert "YouTube Studio" not in page


def test_uploads_paused_until_the_quota_is_set_up(tmp_path):
    _connect_youtube(tmp_path)
    page = render_getting_started(_config(tmp_path, youtube=True))
    assert "uploads are paused" in page
    assert 'href="/auth/youtube/quota"' in page

    write_quota_project(tmp_path / "youtube", "soccer-cam-abc12345", "a@x.com")
    page = render_getting_started(_config(tmp_path, youtube=True))
    assert "uploads are paused" not in page
    assert "YouTube Studio" in page


@pytest.mark.asyncio
async def test_process_as_a_test_queues_the_trim(tmp_path, monkeypatch):
    """The details the guide's "Process as a test" button writes are enough
    for the state audit to trim the recording."""
    from video_grouper.models.match_info import fill_test_match_info

    config = _config(tmp_path)
    assert "Process as a test" in render_getting_started(config)

    group = tmp_path / "2026.01.01-10.00.00"
    group.mkdir()
    await DirectoryState(str(group)).update_group_status("combined")
    (group / "combined.mp4").write_bytes(b"video")
    fill_test_match_info(str(group), str(tmp_path))
    monkeypatch.setattr(
        state_auditor, "get_video_duration", AsyncMock(return_value=180.0)
    )
    video = MagicMock()
    video.add_work = AsyncMock()

    auditor = StateAuditor(str(tmp_path), config, video_processor=video)
    await auditor._audit_directory(str(group))

    queued = [call.args[0] for call in video.add_work.await_args_list]
    assert any(isinstance(task, TrimTask) for task in queued)
