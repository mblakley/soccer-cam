import sys
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

if sys.platform != "win32":
    pytest.skip(
        "pywin32 is Windows-only; this module tests the Windows service wrapper",
        allow_module_level=True,
    )

# Add the project root to the Python path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Mock windows specific modules before import
mock_win32serviceutil = MagicMock()
mock_win32serviceutil.ServiceFramework = type(
    "ServiceFramework", (object,), {"__init__": MagicMock(return_value=None)}
)
mock_win32event = MagicMock()
mock_servicemanager = MagicMock()
mock_win32service = MagicMock()

_mocks = {
    "win32serviceutil": mock_win32serviceutil,
    "win32event": mock_win32event,
    "servicemanager": mock_servicemanager,
    "win32service": mock_win32service,
}
_real = {name: sys.modules.get(name) for name in _mocks}
sys.modules.update(_mocks)

from video_grouper.service import main as service_main
from video_grouper.service.main import SoccerCamService, _resolve_storage_cwd

# The service module keeps the mocks; the other tests get the real modules.
for _name, _module in _real.items():
    if _module is None:
        del sys.modules[_name]
    else:
        sys.modules[_name] = _module


CONFIG = Path("config.ini")


class TestSoccerCamService:
    def test_initialization(self):
        """Test basic initialization of the service."""
        service = SoccerCamService(args=())
        mock_win32event.CreateEvent.assert_called()
        assert service.running is False
        assert service.loop is None

    def test_svc_stop(self):
        """Test the SvcStop method."""
        service = SoccerCamService(args=())
        service.ReportServiceStatus = MagicMock()
        service.SvcStop()
        service.ReportServiceStatus.assert_called_once_with(
            mock_win32service.SERVICE_STOP_PENDING
        )
        mock_win32event.SetEvent.assert_called_once_with(service.hWaitStop)
        assert service.running is False

    def test_svc_do_run(self):
        """Test the SvcDoRun method calls main()."""
        service = SoccerCamService(args=())
        service.ReportServiceStatus = MagicMock()
        service.main = MagicMock()
        service.SvcDoRun()
        mock_servicemanager.LogMsg.assert_called()
        assert service.running is True
        service.main.assert_called_once()

    def test_svc_do_run_survives_event_log_refusal(self):
        """A refused event-log write must not stop the service before it works."""
        service = SoccerCamService(args=())
        service.ReportServiceStatus = MagicMock()
        service.main = MagicMock()
        mock_servicemanager.LogMsg.side_effect = OSError(
            5, "RegisterEventSource/ReportEvent", "Access is denied."
        )
        try:
            service.SvcDoRun()
        finally:
            mock_servicemanager.LogMsg.side_effect = None
        assert service.running is True
        service.main.assert_called_once()


class TestResolveStorageCwd:
    """Service CWD must follow [STORAGE] path, not config-file location.

    Regression: when these diverged (config under %ProgramData%, storage on
    a separate drive), DirectoryState's bare-basename fallback and any
    relative ``.lock`` write landed under %ProgramData% and every lock
    acquire raised FileNotFoundError on a path that didn't exist.
    """

    def test_returns_configured_storage_path(self):
        config = MagicMock()
        config.storage.path = r"D:\soccer-cam-storage"
        result = _resolve_storage_cwd(config)
        assert result == Path(r"D:\soccer-cam-storage")

    def test_is_independent_of_config_file_location(self, tmp_path):
        """Helper takes only config -- there's no way to accidentally
        derive CWD from the config file's parent directory."""
        config = MagicMock()
        config.storage.path = str(tmp_path / "storage_root")
        result = _resolve_storage_cwd(config)
        assert result == Path(tmp_path / "storage_root")
        # The helper itself must not require the path to exist; that's
        # the caller's job via mkdir(parents=True, exist_ok=True).
        assert not result.exists()


class TestMissingStorageDrive:
    """The storage folder is on a drive that is not plugged in."""

    def test_the_service_does_not_crash(self, tmp_path, monkeypatch):
        import string

        from video_grouper.utils.config import (
            create_default_config,
            load_config,
            save_config,
        )

        free = next(
            f"{c}:\\"
            for c in reversed(string.ascii_uppercase)
            if not Path(f"{c}:\\").exists()
        )
        config_path = tmp_path / "config.ini"
        create_default_config(config_path, str(tmp_path))
        config = load_config(config_path)
        config.storage.path = free + "Soccer-Cam"
        save_config(config, config_path)
        monkeypatch.setenv("VIDEOGROUPER_CONFIG", str(config_path))
        monkeypatch.chdir(tmp_path)

        service = SoccerCamService(args=())
        # Stopped while it waits for the drive.
        mock_win32event.WaitForSingleObject.return_value = mock_win32event.WAIT_OBJECT_0
        service.main()

    def test_it_goes_on_once_the_drive_is_back(self, monkeypatch):
        from video_grouper.utils import service_access

        answers = ["can't save", "can't save", ""]
        monkeypatch.setattr(
            service_access, "cannot_save_in", lambda folder: answers.pop(0)
        )
        mock_win32event.WaitForSingleObject.return_value = mock_win32event.WAIT_TIMEOUT
        logger = MagicMock()
        service = SoccerCamService(args=())
        assert service._wait_for_storage(Path("S:/Soccer-Cam"), logger, CONFIG) == Path(
            "S:/Soccer-Cam"
        )
        assert not answers
        logger.error.assert_called_once()  # not once per look

    def test_a_folder_chosen_meanwhile_is_used(self, monkeypatch):
        """The waiting page saves it in the settings meanwhile."""
        from video_grouper.utils import service_access

        monkeypatch.setattr(
            service_access,
            "cannot_save_in",
            lambda folder: "can't save" if folder == Path("S:/x") else "",
        )
        mock_win32event.WaitForSingleObject.return_value = mock_win32event.WAIT_TIMEOUT
        answers = [None, Path("D:/Games")]  # None: the settings are being written
        service = SoccerCamService(args=())
        used = service._wait_for_storage(
            Path("S:/x"), MagicMock(), CONFIG, None, lambda: answers.pop(0)
        )
        assert used == Path("D:/Games")

    def test_a_page_says_so_until_the_drive_is_back(self, monkeypatch):
        """Then the page makes room for the real one, on the same port."""
        import socket
        import urllib.error
        import urllib.request

        from video_grouper.utils import service_access
        from video_grouper.utils.config import TTTConfig
        from video_grouper.web import waiting_page

        monkeypatch.setattr(waiting_page, "_is_there", lambda anchor: False)
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            port = free.getsockname()[1]
        seen = []

        def look(folder):
            return "" if seen else "can't save"

        def wait(event, milliseconds):
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline:
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5)
                except urllib.error.HTTPError as answer:
                    seen.append((answer.code, answer.read().decode()))
                    break
                except OSError:
                    time.sleep(0.1)
            return mock_win32event.WAIT_TIMEOUT

        monkeypatch.setattr(service_access, "cannot_save_in", look)
        monkeypatch.setattr(mock_win32event.WaitForSingleObject, "side_effect", wait)
        service = SoccerCamService(args=())
        web = TTTConfig(auth_server_port=port)
        assert service._wait_for_storage(
            Path("S:/Soccer-Cam"), MagicMock(), CONFIG, web
        )
        ((code, page),) = seen
        assert code == 503 and "S:" in page
        with socket.socket() as again:
            assert again.connect_ex(("127.0.0.1", port)) != 0

    def test_a_page_that_cannot_open_does_not_stop_the_wait(self, monkeypatch):
        from video_grouper.utils import service_access
        from video_grouper.utils.config import TTTConfig
        from video_grouper.web import waiting_page

        monkeypatch.setattr(
            waiting_page, "create_app", MagicMock(side_effect=RuntimeError("no"))
        )
        answers = ["can't save", ""]
        monkeypatch.setattr(
            service_access, "cannot_save_in", lambda folder: answers.pop(0)
        )
        mock_win32event.WaitForSingleObject.return_value = mock_win32event.WAIT_TIMEOUT
        service = SoccerCamService(args=())
        assert service._wait_for_storage(Path("S:/x"), MagicMock(), CONFIG, TTTConfig())


class TestUpdaterService:
    @pytest.mark.parametrize(
        ("arguments", "hosted"),
        [(["--updater"], "SoccerCamUpdater"), ([], "SoccerCamService")],
    )
    def test_windows_starts_the_right_service(self, monkeypatch, arguments, hosted):
        monkeypatch.setattr(sys, "argv", ["SoccerCamService.exe", *arguments])
        mock_servicemanager.PrepareToHostSingle.reset_mock()
        service_main.main()
        (service,) = mock_servicemanager.PrepareToHostSingle.call_args.args
        assert service.__name__ == service._svc_name_ == hosted

    def test_what_it_is_started_with_is_ignored(self, monkeypatch):
        """The service that may start it could pass anything along."""
        from video_grouper.update import updater
        from video_grouper.version import get_version

        ran = []
        monkeypatch.setattr(updater, "set_up_logging", lambda: None)
        monkeypatch.setattr(updater, "run", lambda *given: ran.append(given))
        service = service_main.SoccerCamUpdater(["SoccerCamUpdater", "--from", "evil"])
        service.ReportServiceStatus = MagicMock()
        service.SvcDoRun()
        assert ran == [(get_version(),)]
        assert not hasattr(service, "SvcStop")
