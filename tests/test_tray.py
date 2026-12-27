import asyncio
import logging
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Add the project root to the Python path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# The tray is Windows-only and optional -- Linux/Docker installs run the
# orchestrator without it (see CLAUDE.md). Skip rather than fail collection
# when PyQt6 is absent; `uv sync --extra tray` installs it, and CI's
# Windows service workflow always does.
pytest.importorskip("PyQt6")

from PyQt6.QtWidgets import QApplication, QSystemTrayIcon

from video_grouper.pipeline.config import PipelineConfig
from video_grouper.pipeline.tracking_choice import AUTOCAM, HOMEGROWN, set_choice
from video_grouper.tray.main import SystemTrayIcon
from video_grouper.tray.service_control import ServiceControlError
from video_grouper.utils.config import (
    AppConfig,
    CameraConfig,
    Config,
    StorageConfig,
    create_default_config,
    save_config,
)


# We need a QApplication instance to test PyQt components
@pytest.fixture(scope="function")
def qapp():
    """Function-scoped QApplication instance with proper cleanup."""
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)

    yield app

    # Clean up the application
    try:
        app.quit()
        app.deleteLater()
    except Exception:
        pass


@pytest.fixture
def mock_config(tmp_path):
    """Create a mock pydantic Config object."""
    config = MagicMock(spec=Config)
    config.app = MagicMock(spec=AppConfig)
    config.app.github_repo = "test-owner/test-repo"
    config.storage = MagicMock(spec=StorageConfig)
    config.storage.path = str(tmp_path)
    # Config-driven pipeline OFF — the tray constructs no processors and just
    # exercises the icon/menu wiring.
    config.pipeline = MagicMock(spec=PipelineConfig)
    config.pipeline.is_active.return_value = False
    config.paths = MagicMock()
    config.paths.shared_data_path = str(tmp_path / "shared")
    return config


@patch("video_grouper.tray.main.get_version", return_value="1.0.0")
@patch("video_grouper.tray.main.get_full_version", return_value="1.0.0-test")
@patch("video_grouper.tray.main.get_shared_data_path")
@patch("video_grouper.tray.main.load_config")
@patch("video_grouper.tray.main.QSystemTrayIcon.__init__")
@patch("video_grouper.tray.main.SystemTrayIcon.init_ui")
@patch("video_grouper.tray.main.SystemTrayIcon.start_update_checker")
def test_system_tray_icon_initialization(
    mock_start_update_checker,
    mock_init_ui,
    mock_super_init,
    mock_load_config,
    mock_get_shared_data_path,
    mock_get_full_version,
    mock_get_version,
    mock_config,
    tmp_path,
    qapp,
):
    """Test the initialization of the SystemTrayIcon."""
    mock_data_path = tmp_path / "shared"
    mock_data_path.mkdir()
    config_file = mock_data_path / "config.ini"
    config_file.touch()

    mock_get_shared_data_path.return_value = mock_data_path
    mock_load_config.return_value = mock_config

    # Instantiate the class
    tray_icon = SystemTrayIcon()

    # Assertions
    mock_super_init.assert_called_once()
    assert tray_icon.version == "1.0.0"
    assert tray_icon.full_version == "1.0.0-test"
    assert tray_icon.config_path == config_file
    mock_load_config.assert_called_once_with(config_file)
    assert tray_icon.config == mock_config
    # github_repo is no longer a tray attribute: the GitHub poll lives
    # in the service now. The tray polls /api/update/status instead.
    # Probe __dict__ directly rather than hasattr -- hasattr triggers
    # Qt's __getattr__ which raises here because the super-class init
    # is mocked out.
    assert "github_repo" not in tray_icon.__dict__
    mock_init_ui.assert_called_once()
    mock_start_update_checker.assert_called_once()


@pytest.fixture
def tray(qapp, tmp_path, monkeypatch):
    """A real tray icon and menu, with what it would tell the user in ``said``."""
    monkeypatch.setattr(SystemTrayIcon, "start_update_checker", lambda self: None)
    tray = SystemTrayIcon(tmp_path / "config.ini")
    tray.said = []
    real = tray.showMessage

    def show(*args):
        real(*args)  # Qt refuses a message whose icon has the wrong type
        tray.said.append(args)

    tray.showMessage = show
    yield tray
    tray.hide()
    tray.deleteLater()


def _until(qapp, condition):
    deadline = time.monotonic() + 10
    while not condition():
        assert time.monotonic() < deadline
        qapp.processEvents()
        time.sleep(0.01)


def test_restart_service_reports_success(tray, qapp, monkeypatch):
    monkeypatch.setattr("video_grouper.tray.main.restart_service", lambda: None)
    tray.restart_service()
    assert not tray.restart_action.isEnabled()
    _until(qapp, lambda: len(tray.said) == 2)
    assert tray.said[-1] == ("Service", "Service restarted successfully")
    assert tray.restart_action.isEnabled()


def test_restart_service_shows_why_it_failed(tray, qapp, monkeypatch):
    def refuse():
        raise ServiceControlError("Windows did not allow it.")

    monkeypatch.setattr("video_grouper.tray.main.restart_service", refuse)
    tray.restart_service()
    _until(qapp, lambda: len(tray.said) == 2)
    assert "Windows did not allow it." in tray.said[-1][1]
    assert tray.said[-1][2] == QSystemTrayIcon.MessageIcon.Critical
    assert tray.restart_action.isEnabled()


def test_a_failed_pause_shows_its_error(tray, qapp):
    tray.config_path.write_text("not a config file", encoding="utf-8")
    tray.toggle_recording()
    _until(qapp, lambda: tray.said)
    assert tray.said[-1][2] == QSystemTrayIcon.MessageIcon.Critical


def test_the_tray_starts_for_a_user_who_may_not_read_the_config(
    qapp, tmp_path, monkeypatch
):
    monkeypatch.setattr(SystemTrayIcon, "start_update_checker", lambda self: None)
    (tmp_path / "config.ini").write_text("[APP]\n", encoding="utf-8")
    monkeypatch.setattr("video_grouper.tray.main.can_read_config", lambda path: False)
    tray = SystemTrayIcon(tmp_path / "config.ini")
    assert tray.config is None
    assert tray._web_url() == "http://localhost:8765/"
    tray.deleteLater()


def test_pause_recording_follows_the_configured_cameras(tray, monkeypatch):
    """Setup adds the camera after the tray has started."""
    monkeypatch.setattr(tray, "_ask_camera", lambda enable: None)

    def camera(kind):
        return CameraConfig(
            name=kind, type=kind, device_ip="192.0.2.1", username="u", password="p"
        )

    def shown_with(*cameras):
        config = create_default_config(tray.config_path, str(tray.config_path.parent))
        config.cameras = list(cameras)
        save_config(config, tray.config_path)
        tray.contextMenu().aboutToShow.emit()
        return tray.recording_action.isVisible()

    assert not shown_with()
    assert not shown_with(camera("dahua"))
    assert shown_with(camera("dahua"), camera("reolink"))
    assert tray.recording_action in tray.contextMenu().actions()

    # A config caught while it is being written changes nothing.
    tray.config_path.write_text("not a config file", encoding="utf-8")
    tray.contextMenu().aboutToShow.emit()
    assert tray.recording_action.isVisible()

    assert not shown_with()


def test_apply_pending_update_sends_same_origin_header():
    """Regression (2026-08-03): the service's rebinding/CSRF middleware
    rejects any state-changing request without Origin/Referer, and
    ``urllib.request`` sends neither -- so every Install Update click
    came back 403 "Missing Origin/Referer on state-changing request"
    and the manual upgrade path never worked. The tray must supply its
    own base URL as the Origin.
    """
    import json

    captured = {}

    class _Resp:
        def __enter__(self_inner):
            return self_inner

        def __exit__(self_inner, *exc):
            return False

        def read(self_inner):
            return json.dumps({"status": "spawned"}).encode("utf-8")

    def _fake_urlopen(req, timeout=None):
        captured["url"] = req.full_url
        captured["headers"] = dict(req.header_items())
        captured["method"] = req.get_method()
        return _Resp()

    with patch("video_grouper.tray.main.SystemTrayIcon.__init__", lambda x: None):
        tray_icon = SystemTrayIcon()
        tray_icon.config = None  # falls back to the default 8765
        tray_icon.showMessage = MagicMock()
        with patch("urllib.request.urlopen", _fake_urlopen):
            tray_icon.apply_pending_update()

    assert captured["method"] == "POST"
    assert captured["url"] == "http://localhost:8765/api/update/apply"
    # urllib title-cases header keys.
    origin = {k.lower(): v for k, v in captured["headers"].items()}["origin"]
    assert origin == "http://localhost:8765"
    tray_icon.showMessage.assert_called_once()
    assert "spawned" in tray_icon.showMessage.call_args[0][1]


class TestNewSettings:
    """Setup finishes while the tray is running."""

    @pytest.fixture
    def running(self, qapp, tmp_path, monkeypatch):
        """The tray as it is before setup, and a function that saves settings."""
        monkeypatch.setattr(SystemTrayIcon, "start_update_checker", lambda self: None)
        handlers = logging.getLogger().handlers[:]
        path = tmp_path / "config.ini"
        config = create_default_config(path, str(tmp_path))
        save_config(config, path)
        tray = SystemTrayIcon(path)
        tray.update_poller = MagicMock()

        def finish_setup(storage="games", autocam=""):
            config.storage.path = str(tmp_path / storage)
            config.ttt.auth_server_port = 9000
            set_choice(config, AUTOCAM if autocam else HOMEGROWN, autocam_path=autocam)
            save_config(config, path)

        yield tray, finish_setup
        root = logging.getLogger()
        for handler in root.handlers[:]:
            root.removeHandler(handler)
            if handler not in handlers:
                handler.close()
        for handler in handlers:
            root.addHandler(handler)
        tray.hide()
        tray.deleteLater()

    @pytest.mark.asyncio
    async def test_the_log_and_the_port_follow(self, running, tmp_path):
        tray, finish_setup = running
        assert tray._web_url() == "http://localhost:8765/"
        finish_setup()
        await tray.follow_settings()
        assert (tmp_path / "games" / "logs" / "video_grouper_tray.log").exists()
        assert tray._web_url() == "http://localhost:9000/"
        assert (
            tray.update_poller.status_url == "http://localhost:9000/api/update/status"
        )

    @pytest.mark.asyncio
    async def test_autocam_chosen_in_setup_runs_without_signing_in_again(self, running):
        tray, finish_setup = running
        assert tray.pipeline_processor is None
        finish_setup(autocam="C:/AutoCam/AutoCam.exe")
        await tray.follow_settings()
        assert tray.pipeline_processor is not None
        assert tray.pipeline_discovery_processor is not None
        await tray.shutdown()

    @pytest.mark.asyncio
    async def test_a_running_job_is_finished_first(self, running, tmp_path):
        tray, finish_setup = running
        finish_setup(autocam="C:/AutoCam/AutoCam.exe")
        await tray.follow_settings()
        first = tray.pipeline_processor
        first._in_progress_item = MagicMock()

        finish_setup(storage="other", autocam="C:/AutoCam/AutoCam.exe")
        await tray.follow_settings()
        assert tray.pipeline_processor is first
        assert not first._shutdown_event.is_set()
        assert first.hold_new_items()  # nothing new starts meanwhile

        first._in_progress_item = None
        await tray.follow_settings()
        assert tray.pipeline_processor is not first
        assert tray.pipeline_processor.storage_path == str(tmp_path / "other")
        await tray.shutdown()

    @pytest.mark.asyncio
    async def test_a_half_written_file_is_read_again(self, running, tmp_path):
        tray, finish_setup = running
        tray.config_path.write_text("not a config file", encoding="utf-8")
        await tray.follow_settings()
        finish_setup()
        await tray.follow_settings()
        assert tray.config.storage.path == str(tmp_path / "games")


@pytest.mark.asyncio
async def test_exit_ends_the_program(tray):
    """It only asked Qt to quit, which the tray's own loop never noticed."""
    exit_action = tray.contextMenu().actions()[-1]
    assert exit_action.text() == "Exit"
    exit_action.trigger()
    async with asyncio.timeout(5):
        while not tray.exited:
            await asyncio.sleep(0.01)
    assert not tray.isVisible()


def test_every_menu_item_leads_somewhere(tray):
    """Retry Uploads could only raise; the service retries uploads by itself."""
    assert "Retry Uploads" not in [a.text() for a in tray.contextMenu().actions()]
