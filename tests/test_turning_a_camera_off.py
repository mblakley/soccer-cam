"""Turning a camera off (or saving any setting) while a queue of files is
downloading: the file in progress finishes, nothing else starts, the service
restarts, and the rest wait for the camera to be turned on again."""

import asyncio
import json
import os
from datetime import datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from video_grouper.models import RecordingFile
from video_grouper.task_processors.download_processor import DownloadProcessor
from video_grouper.task_processors.register_tasks import register_service_tasks
from video_grouper.task_processors.state_auditor import StateAuditor
from video_grouper.utils.config import CameraConfig, Config, StorageConfig
from video_grouper.video_grouper_app import SoccerCamApp

GROUP = "2026.12.20-10.00.00"


@pytest.fixture(autouse=True)
def mock_file_system():
    """These tests use real files; conftest fakes the file system."""
    yield None


def _config(tmp_path, **enabled: bool) -> Config:
    return Config(
        storage=StorageConfig(path=str(tmp_path)),
        cameras=[
            CameraConfig(
                name=name,
                type="reolink",
                device_ip="192.0.2.1",
                username="admin",
                password="pw",
                enabled=on,
            )
            for name, on in enabled.items()
        ],
    )


def _file(tmp_path, n: int, camera: str = "field") -> RecordingFile:
    start = datetime(2026, 12, 20, 10, 5 * n)
    return RecordingFile(
        start_time=start,
        end_time=start.replace(minute=5 * n + 5),
        file_path=str(tmp_path / GROUP / f"{n}.mp4"),
        metadata={"path": f"/{n}.mp4", "camera_name": camera},
        status="pending",
    )


def _downloader(tmp_path, config, name="field") -> DownloadProcessor:
    camera = MagicMock()
    camera.name = name
    downloader = DownloadProcessor(str(tmp_path), config, camera, MagicMock())
    downloader._queue_poll_timeout = 0.01
    return downloader


def _app(tmp_path, **processors) -> SoccerCamApp:
    app = SoccerCamApp.__new__(SoccerCamApp)
    app.config_path = tmp_path / "config.ini"
    app.config_path.write_text("before")
    app.download_processors = processors
    app.upload_processor = MagicMock(_in_progress_item=None)
    app._shutdown_event = asyncio.Event()
    app._schedule_restart = MagicMock()
    app._CONFIG_POLL_INTERVAL = 0.01
    app._CONFIG_COALESCE_QUIET = 0.01
    app._CONFIG_DEFER_TICK = 0.01
    app._CONFIG_DEFER_MAX = 0.05
    return app


def _save_a_setting(app) -> None:
    app.config_path.write_text("after")
    later = app._config_mtime + 5
    os.utime(app.config_path, (later, later))


@pytest.mark.asyncio
async def test_the_file_in_progress_finishes_and_the_rest_stay_queued(tmp_path):
    register_service_tasks()
    config = _config(tmp_path, field=True)
    downloader = _downloader(tmp_path, config)
    app = _app(tmp_path, field=downloader)
    downloader.hold_new_items = app._config_changed
    partial = tmp_path / GROUP / "0.mp4.partial"
    partial.parent.mkdir()
    downloaded, started, finish = [], asyncio.Event(), asyncio.Event()

    async def download(item):
        started.set()
        while not finish.is_set():  # keeps receiving
            with partial.open("ab") as f:
                f.write(b"x" * 100)
            await asyncio.sleep(0.002)
        downloaded.append(Path(item.file_path).name)

    downloader.process_item = download
    watch = asyncio.create_task(app._watch_config_for_restart())
    await downloader.start()
    for n in range(3):
        await downloader.add_work(_file(tmp_path, n))
    await asyncio.wait_for(started.wait(), 5)
    _save_a_setting(app)

    # Well past the cap on waiting: a file still coming in is not cut off.
    await asyncio.sleep(app._CONFIG_DEFER_MAX * 6)
    assert not app._shutdown_event.is_set()
    finish.set()
    await asyncio.wait_for(app._shutdown_event.wait(), 5)
    await watch
    await downloader.stop()
    assert downloaded == ["0.mp4"]
    app._schedule_restart.assert_called_once()

    # Turned on again: the others are still queued, in order.
    again = _downloader(tmp_path, config)
    again._queue = asyncio.PriorityQueue()
    await again.load_state()
    waiting = [Path(again._queue.get_nowait()[2].file_path).name for _ in range(2)]
    assert waiting == ["1.mp4", "2.mp4"]
    assert again._queue.empty()


@pytest.mark.asyncio
async def test_a_stalled_download_does_not_hold_a_setting_for_ever(tmp_path):
    downloader = MagicMock(_in_progress_item=_file(tmp_path, 0))
    app = _app(tmp_path, field=downloader)
    watch = asyncio.create_task(app._watch_config_for_restart())
    await asyncio.sleep(0)
    _save_a_setting(app)
    await asyncio.wait_for(watch, 5)
    assert app._shutdown_event.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize("field_on", [True, False])
async def test_a_file_is_only_asked_of_the_camera_that_made_it(tmp_path, field_on):
    """With the camera off, its files wait: another camera does not have them,
    and would report them gone."""
    config = _config(tmp_path, garage=True, field=field_on)
    processors = {
        name: MagicMock(add_work=AsyncMock())
        for name in (["garage", "field"] if field_on else ["garage"])
    }
    group = tmp_path / GROUP
    group.mkdir()
    file = _file(tmp_path, 0)
    (group / "state.json").write_text(
        json.dumps({"status": "pending", "files": {file.file_path: file.to_dict()}})
    )
    auditor = StateAuditor(str(tmp_path), config, download_processors=processors)
    await auditor.discover_work()
    processors["garage"].add_work.assert_not_awaited()
    if field_on:
        processors["field"].add_work.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_saved_queue_leaves_out_another_cameras_files(tmp_path):
    register_service_tasks()
    config = _config(tmp_path, garage=True, field=False)
    field = _downloader(tmp_path, config)
    await field.add_work(_file(tmp_path, 0))
    await field.add_work(_file(tmp_path, 1, camera="garage"))

    garage = _downloader(tmp_path, config, name="garage")
    garage._queue = asyncio.PriorityQueue()
    await garage.load_state()
    assert garage._queue.qsize() == 1
    assert garage._queue.get_nowait()[2].file_path.endswith("1.mp4")
