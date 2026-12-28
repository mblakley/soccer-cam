"""The tray's Pause / Resume Recording shows what the camera does."""

import asyncio
import sys
import time

import httpx
import pytest

pytest.importorskip("PyQt6")
if sys.platform != "win32":
    pytest.skip("the tray is Windows'", allow_module_level=True)

from PyQt6.QtWidgets import QApplication

from tests.test_reolink_setup import FakeReolink
from video_grouper.tray import recording
from video_grouper.tray.main import SystemTrayIcon
from video_grouper.utils.config import CameraConfig, create_default_config, save_config


@pytest.fixture(autouse=True)
def mock_file_system():
    """The real file system."""
    yield None


@pytest.fixture(autouse=True)
def mock_httpx():
    """The fake camera is an httpx transport."""
    yield None


@pytest.fixture
def camera(monkeypatch):
    fake = FakeReolink()
    client = httpx.AsyncClient
    monkeypatch.setattr(
        recording.httpx,
        "AsyncClient",
        lambda **kwargs: client(transport=httpx.MockTransport(fake.handle), **kwargs),
    )
    return fake


@pytest.fixture
def start_tray(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication(sys.argv)
    monkeypatch.setattr(SystemTrayIcon, "start_update_checker", lambda self: None)
    monkeypatch.setattr(SystemTrayIcon, "_log_to_storage", lambda self: None)
    path = tmp_path / "config.ini"
    config = create_default_config(path, str(tmp_path))
    config.cameras = [
        CameraConfig(
            name="field",
            type="reolink",
            device_ip="192.0.2.1",
            username="u",
            password="p",
        )
    ]
    save_config(config, path)
    trays = []

    async def start():
        tray = SystemTrayIcon(path)
        trays.append(tray)
        tray.said = []
        tray.showMessage = lambda *args: tray.said.append(args)
        await tray.initialize()
        await answered(tray)
        return tray

    yield start
    for tray in trays:
        tray.hide()
        tray.deleteLater()
    app.processEvents()


async def answered(tray):
    """As in main(): Qt's events are handled inside the running event loop."""
    deadline = time.monotonic() + 10
    while tray._recording_job is not None:
        assert time.monotonic() < deadline
        await asyncio.sleep(0.01)
        QApplication.processEvents()


async def open_menu(tray):
    tray.contextMenu().aboutToShow.emit()
    await answered(tray)


def shown(tray):
    return tray.recording_action.text(), tray.recording_action.isEnabled()


PAUSE = ("Pause Recording", True)
RESUME = ("Resume Recording", True)
NO_ANSWER = (recording.LABELS["unknown"], False)


@pytest.mark.asyncio
async def test_a_pause_is_still_shown_after_a_restart(start_tray, camera):
    tray = await start_tray()
    assert shown(tray) == PAUSE
    assert tray.said == []

    tray.recording_action.trigger()
    await answered(tray)
    assert camera.rec["enable"] == 0
    assert shown(tray) == RESUME
    ((title, text, _),) = tray.said
    assert "Click Resume Recording before your next game" in text

    again = await start_tray()
    assert shown(again) == RESUME
    ((title, text, _),) = again.said
    assert title == "Recording is paused"
    assert "Resume Recording" in text
    assert again.toolTip() == "Soccer-Cam: recording is paused"

    again.recording_action.trigger()
    await answered(again)
    assert camera.rec["enable"] == 1
    assert shown(again) == PAUSE
    assert again.toolTip().startswith("Soccer-Cam v")
    assert camera.logins == camera.logouts


@pytest.mark.asyncio
async def test_a_pause_marks_the_icon(start_tray, camera):
    def picture(tray):
        return tray.icon().pixmap(32, 32).toImage()

    tray = await start_tray()
    plain = picture(tray)
    camera.rec["enable"] = 0
    await open_menu(tray)
    assert picture(tray) != plain
    camera.rec["enable"] = 1
    await open_menu(tray)
    assert picture(tray) == plain


@pytest.mark.asyncio
async def test_opening_the_menu_shows_a_pause_made_in_the_cameras_app(
    start_tray, camera
):
    tray = await start_tray()
    camera.rec["enable"] = 0
    await open_menu(tray)
    assert shown(tray) == RESUME
    await open_menu(tray)
    assert len(tray.said) == 1  # said once


@pytest.mark.asyncio
async def test_a_camera_that_does_not_answer_is_not_called_recording(
    start_tray, camera
):
    camera.down = True
    tray = await start_tray()
    assert shown(tray) == NO_ANSWER
    assert tray.said == []

    camera.down = False
    await open_menu(tray)
    assert shown(tray) == PAUSE


@pytest.mark.asyncio
async def test_a_paused_camera_that_is_unplugged_stays_marked(start_tray, camera):
    camera.rec["enable"] = 0
    tray = await start_tray()
    camera.down = True
    await open_menu(tray)
    assert shown(tray) == NO_ANSWER
    assert tray.toolTip() == "Soccer-Cam: recording is paused"

    camera.down = False
    await open_menu(tray)
    assert shown(tray) == RESUME
    assert len(tray.said) == 1


@pytest.mark.asyncio
async def test_a_refused_pause_changes_nothing(start_tray, camera):
    tray = await start_tray()
    camera.refuse["SetRecV20"] = {"code": 1, "error": {"rspCode": -13}}
    tray.recording_action.trigger()
    await answered(tray)
    assert shown(tray) == PAUSE
    assert tray.said[-1][1] == "Failed to pause recording"


@pytest.mark.asyncio
async def test_a_click_wins_over_a_reading_that_is_still_going_on(start_tray, camera):
    tray = await start_tray()
    tray.look_at_recording()
    reading = tray._recording_job
    tray.recording_action.trigger()
    tray.on_recording(reading, "on", "")
    await answered(tray)
    assert shown(tray) == RESUME


@pytest.mark.asyncio
async def test_no_folder_to_save_in_comes_before_a_pause(start_tray, camera):
    camera.rec["enable"] = 0
    tray = await start_tray()
    tray.on_video_folder_problem("No room for games")
    assert tray.toolTip() == "No room for games"
    tray.on_video_folder_problem("")
    assert tray.toolTip() == "Soccer-Cam: recording is paused"
