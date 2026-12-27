"""The tray's word about the video folder, and where it leads."""

import sys

import pytest

pytest.importorskip("PyQt6")
if sys.platform != "win32":
    pytest.skip("the tray is Windows'", allow_module_level=True)

from PyQt6.QtWidgets import QApplication

from video_grouper.tray.main import SystemTrayIcon
from video_grouper.tray.video_folder import VideoFolderPoller
from video_grouper.utils.config import create_default_config, load_config, save_config

FOLDERS = "http://localhost:8765/config#sec-video-folders"


@pytest.fixture(autouse=True)
def mock_file_system():
    """The real file system."""
    yield None


@pytest.fixture
def config_path(tmp_path):
    path = tmp_path / "data" / "config.ini"
    path.parent.mkdir()
    config = create_default_config(path, str(tmp_path / "old"))
    config.setup.onboarding_completed = True
    save_config(config, path)
    return path


class TestPoller:
    BAD = {"folder": "D:\\Games", "problem": "no", "missing_drive": ""}
    GOOD = {"folder": "D:\\Games", "problem": "", "missing_drive": ""}

    def _said(self, *answers):
        said: list[str] = []
        poller = VideoFolderPoller(lambda: "", said.append)
        for answer in answers:
            poller.look(answer)
        return said

    def test_it_is_said_once(self):
        (text,) = self._said(self.BAD, self.BAD, self.BAD)
        assert "D:\\Games" in text and "Click here" in text

    def test_a_drive_that_wakes_up_is_no_news(self):
        assert self._said(self.BAD, self.GOOD, self.GOOD) == []

    def test_the_end_of_it_is_told_too(self):
        assert self._said(self.BAD, self.BAD, self.GOOD, self.GOOD)[1:] == [""]

    def test_a_missing_drive_is_named(self):
        gone = {**self.BAD, "missing_drive": "D:"}
        assert "drive D: is not connected" in self._said(gone, gone)[0]


class TestTray:
    @pytest.fixture
    def tray(self, config_path, monkeypatch):
        app = QApplication.instance() or QApplication(sys.argv)
        monkeypatch.setattr(SystemTrayIcon, "start_update_checker", lambda self: None)
        monkeypatch.setattr(SystemTrayIcon, "_log_to_storage", lambda self: None)
        opened = []
        monkeypatch.setattr("webbrowser.open", opened.append)
        tray = SystemTrayIcon(config_path)
        tray.opened = opened
        yield tray
        tray.hide()
        tray.deleteLater()
        app.processEvents()

    def _choose_the_menu_item(self, tray):
        (action,) = [
            a
            for a in tray.contextMenu().actions()
            if a.text() == "Change video folder..."
        ]
        action.trigger()

    def test_the_menu_opens_the_folders_in_settings(self, tray):
        self._choose_the_menu_item(tray)
        assert tray.opened == [FOLDERS]

    def test_during_setup_it_opens_the_step_about_them(self, tray, config_path):
        config = load_config(config_path)
        config.setup.onboarding_completed = False
        save_config(config, config_path)
        self._choose_the_menu_item(tray)
        assert tray.opened == ["http://localhost:8765/setup/storage"]

    def _open_the_games(self, tray, monkeypatch):
        shown = []
        monkeypatch.setattr("os.startfile", shown.append)
        (action,) = [
            a for a in tray.contextMenu().actions() if a.text() == "Open video folder"
        ]
        action.trigger()
        return shown

    def test_the_menu_shows_the_games_in_explorer(self, tray, tmp_path, monkeypatch):
        (tmp_path / "old").mkdir()
        assert self._open_the_games(tray, monkeypatch) == [str(tmp_path / "old")]
        assert tray.opened == []

    def test_a_folder_that_is_gone_leads_to_settings(self, tray, monkeypatch):
        assert self._open_the_games(tray, monkeypatch) == []
        tray.messageClicked.emit()
        assert tray.opened == [FOLDERS]

    def test_the_notification_opens_them_too(self, tray):
        tray.on_video_folder_problem("Soccer-Cam can't save games in D:\\Games.")
        assert "can't save games" in tray.toolTip()
        tray.messageClicked.emit()
        assert tray.opened == [FOLDERS]

    def test_another_notification_does_not(self, tray):
        tray.on_video_folder_problem("Soccer-Cam can't save games in D:\\Games.")
        tray.showMessage("Service", "Service restarted successfully")
        tray.messageClicked.emit()
        assert tray.opened == []

    def test_a_waiting_game_opens_its_form(self, tray):
        tray.on_waiting_games(["2026.10.03-09.41.00"])
        tray.messageClicked.emit()
        assert tray.opened == [
            "http://localhost:8765/recordings/2026.10.03-09.41.00/details"
        ]
