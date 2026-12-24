"""The tray's "Video folder..." window. Nothing here asks Windows for rights."""

import ctypes
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("PyQt6")
if sys.platform != "win32":
    pytest.skip("the tray is Windows'", allow_module_level=True)

from PyQt6.QtWidgets import QApplication

from video_grouper.tray import video_folder as window
from video_grouper.tray.main import SystemTrayIcon
from video_grouper.utils import service_access, video_folder
from video_grouper.utils.config import create_default_config, load_config, save_config


@pytest.fixture(autouse=True)
def mock_file_system():
    """The real file system."""
    yield None


run_as_administrator = window._run_as_administrator


@pytest.fixture(autouse=True)
def asked(monkeypatch):
    """The commands Windows would have been asked about; each one answers 0."""
    commands: list[list[str]] = []

    def run(command, window):
        commands.append(command)
        return asked_answer[0]

    asked_answer = [0]
    commands_and_answer = (commands, asked_answer)
    monkeypatch.setattr(window, "_run_as_administrator", run)
    monkeypatch.setattr(video_folder, "_not_for_videos", lambda path: False)
    return commands_and_answer


@pytest.fixture
def usable(monkeypatch):
    answer = [True]
    monkeypatch.setattr(service_access, "account_may_save_in", lambda path: answer[0])
    return answer


@pytest.fixture
def config_path(tmp_path):
    path = tmp_path / "data" / "config.ini"
    path.parent.mkdir()
    create_default_config(path, str(tmp_path / "old"))
    return path


@pytest.fixture
def app():
    return QApplication.instance() or QApplication(sys.argv)


def _until(app, condition):
    deadline = time.monotonic() + 10
    while not condition():
        assert time.monotonic() < deadline
        app.processEvents()
        time.sleep(0.01)


def test_a_folder_that_works_is_used_without_a_question(tmp_path, asked, usable):
    new = tmp_path / "new"
    assert window.open_to_service("videos", new) == ""
    assert new.is_dir() and asked[0] == []


def test_else_windows_is_asked_once_for_exactly_that_folder(tmp_path, asked, usable):
    usable[0] = False
    assert window.open_to_service("videos", tmp_path / "new") == ""
    ((program, *arguments),) = asked[0]
    assert program.endswith("SoccerCamService.exe")
    assert arguments == ["--allow-folder", "videos", str(tmp_path / "new")]


@pytest.mark.parametrize(
    ("answer", "words"),
    [
        (None, "nothing changed"),
        (video_folder.REFUSED, "Choose another folder"),
        (video_folder.NOT_THERE, "isn't connected"),
        (video_folder.FAILED, "did not let Soccer-Cam use"),
    ],
)
def test_a_no_is_explained_and_leaves_nothing(tmp_path, asked, usable, answer, words):
    usable[0], asked[1][0] = False, answer
    assert words in window.open_to_service("videos", tmp_path / "a" / "b")
    assert not (tmp_path / "a").exists()


def test_a_locked_usb_drive_is_named_without_a_question(tmp_path, asked, monkeypatch):
    monkeypatch.setattr(service_access, "keeps_access_lists", lambda path: False)
    monkeypatch.setattr(service_access, "cannot_save_in", lambda path: "Locked.")
    assert window.open_to_service("videos", tmp_path) == "Locked."
    assert asked[0] == []


def test_a_network_folder_is_not_offered():
    chosen = window.choice(r"\\nas\videos", "")
    assert chosen.problem == video_folder.NETWORK


def test_the_window_changes_the_folder(app, tmp_path, config_path, usable):
    dialog = window.VideoFolderWindow(config_path)
    changes = []
    dialog.changed.connect(lambda: changes.append(1))
    assert dialog.videos.text() == str(tmp_path / "old")
    assert dialog.use.isHidden()

    dialog.picked("videos", str(tmp_path).replace("\\", "/"))  # as Qt gives it
    assert str(tmp_path / "Soccer-Cam") in dialog.outcome.text()  # it holds things
    dialog.use.click()
    _until(app, lambda: changes)
    assert load_config(config_path).storage.path == str(tmp_path / "Soccer-Cam")
    assert dialog.videos.text() == str(tmp_path / "Soccer-Cam")
    assert "Done." in dialog.outcome.text()


def test_the_window_says_old_videos_stay(app, config_path):
    from PyQt6.QtWidgets import QLabel

    texts = [
        x.text() for x in window.VideoFolderWindow(config_path).findChildren(QLabel)
    ]
    assert any("stay where they are" in text for text in texts)


def test_the_archive_folder_gets_the_same_step(app, tmp_path, config_path, usable):
    dialog = window.VideoFolderWindow(config_path)
    dialog.picked("archive", str(tmp_path / "kept"))
    dialog.use.click()
    _until(app, lambda: load_config(config_path).archive.path)
    config = load_config(config_path)
    assert config.archive.path == str(tmp_path / "kept")
    assert config.storage.path == str(tmp_path / "old")


def test_a_no_leaves_the_settings(app, tmp_path, config_path, usable, asked):
    usable[0], asked[1][0] = False, None
    dialog = window.VideoFolderWindow(config_path)
    dialog.picked("videos", str(tmp_path / "new"))
    dialog.use.click()
    assert "click Yes" in dialog.outcome.text() and "shield" in dialog.outcome.text()
    _until(app, lambda: "nothing changed" in dialog.outcome.text())
    assert load_config(config_path).storage.path == str(tmp_path / "old")

    # The same button asks again, for the same folder.
    assert f'click "{dialog.use.text()},"' in dialog.outcome.text()
    asked[1][0] = 0
    dialog.use.click()
    _until(app, lambda: "Done." in dialog.outcome.text())
    assert asked[0][0] == asked[0][1]


def test_windows_asks_in_front_of_the_window(
    app, tmp_path, config_path, usable, monkeypatch
):
    """Else the question may only flash in the taskbar, and closes by itself."""
    usable[0] = False
    handles = []

    class Shell:
        @staticmethod
        def ShellExecuteExW(info):
            handles.append(info._obj.hwnd)
            return False

    monkeypatch.setattr(window, "_run_as_administrator", run_as_administrator)
    monkeypatch.setattr(ctypes, "WinDLL", lambda *a, **k: Shell)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 1223)  # ERROR_CANCELLED
    dialog = window.VideoFolderWindow(config_path)
    dialog.picked("videos", str(tmp_path / "new"))
    dialog.use.click()
    _until(app, lambda: "nothing changed" in dialog.outcome.text())
    assert handles == [int(dialog.winId())]


def test_the_same_folder_again_does_not_touch_the_settings(tmp_path, config_path):
    before = config_path.stat().st_mtime_ns
    window.save(config_path, "videos", tmp_path / "old")
    assert config_path.stat().st_mtime_ns == before


def test_unfinished_games_are_counted(tmp_path, config_path):
    config = load_config(config_path)
    for number, status in enumerate(
        ("complete", "downloading", "pipeline_complete", "skipped")
    ):
        game = tmp_path / "old" / str(number)
        game.mkdir(parents=True)
        (game / "state.json").write_text(f'{{"status": "{status}"}}', encoding="utf-8")
    config.youtube.enabled = False
    assert window.unfinished_games(config) == 1
    config.youtube.enabled = True
    assert window.unfinished_games(config) == 2
    assert window.unfinished_note(2).startswith(
        "2 games aren't finished yet. Wait until they're"
    )
    assert window.unfinished_note(0) == ""


class TestPoller:
    BAD = {"folder": "D:\\Games", "problem": "no", "missing_drive": ""}
    GOOD = {"folder": "D:\\Games", "problem": "", "missing_drive": ""}

    def _said(self, *answers):
        said: list[str] = []
        poller = window.VideoFolderPoller(lambda: "", said.append)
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
    def tray(self, app, config_path, monkeypatch):
        monkeypatch.setattr(SystemTrayIcon, "start_update_checker", lambda self: None)
        monkeypatch.setattr(SystemTrayIcon, "_log_to_storage", lambda self: None)
        opened = []
        monkeypatch.setattr("webbrowser.open", opened.append)
        tray = SystemTrayIcon(config_path)
        tray.opened = opened
        yield tray
        tray.hide()
        if tray.folder_window:
            tray.folder_window.close()
        tray.deleteLater()

    def test_the_menu_opens_the_window(self, tray):
        (action,) = [
            a for a in tray.contextMenu().actions() if a.text() == "Video folder..."
        ]
        action.trigger()
        assert tray.folder_window.isVisible()

    def test_the_notification_opens_the_window(self, tray):
        tray.on_video_folder_problem("Soccer-Cam can't save games in D:\\Games.")
        assert "can't save games" in tray.toolTip()
        tray.messageClicked.emit()
        assert tray.folder_window.isVisible()

    def test_another_notification_does_not(self, tray):
        tray.on_video_folder_problem("Soccer-Cam can't save games in D:\\Games.")
        tray.showMessage("Service", "Service restarted successfully")
        tray.messageClicked.emit()
        assert tray.folder_window is None

    def test_a_waiting_game_opens_its_form(self, tray):
        tray.on_waiting_games(["2026.10.03-09.41.00"])
        tray.messageClicked.emit()
        assert tray.opened == [
            "http://localhost:8765/recordings/2026.10.03-09.41.00/details"
        ]
        assert tray.folder_window is None

    def test_setup_goes_on_with_the_new_folder(self, tray, config_path):
        tray._video_folder_changed()
        assert tray.opened == ["http://localhost:8765/setup/storage"]
        config = load_config(config_path)
        config.setup.onboarding_completed = True
        save_config(config, config_path)
        tray._video_folder_changed()
        assert len(tray.opened) == 1

    def test_someone_else_is_told_who_can(self, tray, monkeypatch):
        monkeypatch.setattr(
            "video_grouper.tray.main.can_read_config", lambda path: False
        )
        tray.open_video_folder()
        assert tray.folder_window is None


def test_the_service_program_is_beside_the_tray(monkeypatch):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(
        sys, "executable", r"C:\Program Files\SoccerCam\SoccerCamTray.exe"
    )
    assert window._service_program() == Path(
        r"C:\Program Files\SoccerCam\SoccerCamService.exe"
    )
