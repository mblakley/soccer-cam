""" "Video folder..." in the tray menu: where the games are saved.

The person picks a folder in Windows' own window. Only when the service can't use
it yet, Windows asks for permission once and ``SoccerCamService.exe
--allow-folder`` gives it access (``utils/video_folder.py``). The folder for that
comes from this window alone: never from a web page, config.ini or the service.
"""

import contextlib
import ctypes
import json
import logging
import os
import subprocess
import sys
import threading
import urllib.request
from collections.abc import Callable
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path

from PyQt6.QtCore import pyqtSignal as Signal
from PyQt6.QtWidgets import (
    QDialog,
    QFileDialog,
    QGroupBox,
    QLabel,
    QPushButton,
    QVBoxLayout,
)

from video_grouper.utils import service_access, video_folder
from video_grouper.utils.config import Config, load_config, save_config
from video_grouper.utils.locking import FileLock

logger = logging.getLogger(__name__)

STAYS = (
    "Videos you already have stay where they are. Only new games are saved in the "
    "new folder."
)
ASKING = (
    "Waiting for Windows. If it asks for permission, click Yes. Don't see a pop-up? "
    "Click the flashing shield icon on the taskbar."
)
NOT_ALLOWED = (
    "Windows permission wasn't granted, so nothing changed. To try again, click "
    '"Use this folder," then click Yes when Windows asks.'
)
_FAILED = {
    video_folder.REFUSED: (
        "Soccer-Cam can't save games in {folder}. Choose another folder, like one "
        "on a drive you use for videos."
    ),
    video_folder.NOT_THERE: "Drive {drive} isn't connected. Plug it in and try again.",
}
_FAILED_OTHERWISE = (
    "Windows did not let Soccer-Cam use {folder}. Choose another folder."
)

# A game in one of these needs nothing more from Soccer-Cam.
_FINISHED = {"complete", "archived", "not_a_game", "skipped", "upload_blocked"}


# ---- Choosing and changing, without the window ----------------------------------


@dataclass
class Choice:
    folder: Path
    problem: str = ""  # why it can't be used
    note: str = ""  # little space


def choice(picked: str, in_use: str) -> Choice:
    """What picking the folder *picked* means."""
    path = Path(os.path.normpath(picked))
    if video_folder.is_network(path):
        return Choice(path, video_folder.NETWORK)
    folder = video_folder.own_folder(path, in_use)
    if video_folder.refusal(str(folder)):
        text = _FAILED[video_folder.REFUSED].format(folder=folder)
        return Choice(folder, text)
    return Choice(folder, note=video_folder.space_note(folder))


def open_to_service(kind: str, folder: Path, window: int = 0) -> str:
    """Let the service save in *folder*, asking Windows only when it can't yet.
    Returns the problem, or "". Blocks while Windows asks, in front of *window*."""
    made = _make(folder)
    if folder.is_dir() and service_access.account_may_save_in(folder):
        if service_access.keeps_access_lists(folder):
            return ""
        # A USB drive without access lists: one that is locked refuses everybody.
        return service_access.cannot_save_in(folder)
    code = _run_as_administrator(
        [str(_service_program()), video_folder.COMMAND, kind, str(folder)], window
    )
    if code == video_folder.DONE:
        return ""
    for path in made:
        with contextlib.suppress(OSError):
            path.rmdir()  # only when empty
    if code is None:
        return NOT_ALLOWED
    logger.error("Giving the service access to %s ended with %s", folder, code)
    return _FAILED.get(code, _FAILED_OTHERWISE).format(
        folder=folder, drive=folder.drive
    )


def _make(folder: Path) -> list[Path]:
    """Make the folder, as far as this user may. Returns what was made, deepest
    first."""
    made: list[Path] = []
    try:
        for path in reversed([folder, *folder.parents]):
            if not path.exists():
                path.mkdir()
                made.insert(0, path)
    except OSError as exc:
        logger.info("Could not make %s as this user: %s", folder, exc)
    return made


def _service_program() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent / "SoccerCamService.exe"
    programs = os.environ.get("ProgramFiles", r"C:\Program Files")
    return Path(programs) / "SoccerCam" / "SoccerCamService.exe"


class _Execute(ctypes.Structure):  # SHELLEXECUTEINFOW
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("fMask", wintypes.ULONG),
        ("hwnd", wintypes.HWND),
        ("lpVerb", wintypes.LPCWSTR),
        ("lpFile", wintypes.LPCWSTR),
        ("lpParameters", wintypes.LPCWSTR),
        ("lpDirectory", wintypes.LPCWSTR),
        ("nShow", ctypes.c_int),
        ("hInstApp", wintypes.HINSTANCE),
        ("lpIDList", ctypes.c_void_p),
        ("lpClass", wintypes.LPCWSTR),
        ("hkeyClass", wintypes.HKEY),
        ("dwHotKey", wintypes.DWORD),
        ("hIcon", wintypes.HANDLE),
        ("hProcess", wintypes.HANDLE),
    ]


def _run_as_administrator(command: list[str], window: int) -> int | None:
    """Run it after Windows asked, and wait. Its exit code; None when the person
    said no or didn't answer. Without the handle of the *window* that asks, Windows
    may show the question only as an icon in the taskbar."""
    import win32con
    import win32event
    import win32process
    import winerror

    see_mask_nocloseprocess = 0x40
    info = _Execute()
    info.cbSize = ctypes.sizeof(info)
    info.fMask = see_mask_nocloseprocess
    info.hwnd = window
    info.lpVerb = "runas"
    info.lpFile = command[0]
    info.lpParameters = subprocess.list2cmdline(command[1:])
    info.nShow = win32con.SW_HIDE
    shell32 = ctypes.WinDLL("shell32", use_last_error=True)
    if not shell32.ShellExecuteExW(ctypes.byref(info)):
        error = ctypes.get_last_error()
        if error == winerror.ERROR_CANCELLED:
            return None
        logger.error("Windows could not start %s: error %s", command[0], error)
        return video_folder.FAILED
    try:
        win32event.WaitForSingleObject(info.hProcess, win32event.INFINITE)
        return win32process.GetExitCodeProcess(info.hProcess)
    finally:
        ctypes.WinDLL("kernel32").CloseHandle(wintypes.HANDLE(info.hProcess))


def save(config_path: Path, kind: str, folder: Path) -> Config:
    """Write the folder into the settings, which the service then takes over."""
    with FileLock(config_path):
        config = load_config(config_path)
        section = config.archive if kind == video_folder.ARCHIVE else config.storage
        if section.path != str(folder):
            section.path = str(folder)
            save_config(config, config_path)
    return config


def unfinished_games(config: Config) -> int:
    """How many games in the video folder Soccer-Cam still has work to do on."""
    finished = set(_FINISHED)
    if not config.youtube.enabled:
        finished.add("pipeline_complete")
    count = 0
    for state in Path(config.storage.path).glob("*/state.json"):
        try:
            status = json.loads(state.read_text(encoding="utf-8")).get("status")
        except (OSError, ValueError, AttributeError):
            continue
        count += status not in finished
    return count


def unfinished_note(count: int) -> str:
    if not count:
        return ""
    games, they = (
        ("1 game isn't", "it's") if count == 1 else (f"{count} games aren't", "they're")
    )
    return (
        f"{games} finished yet. Wait until {they} done to change folders. Soccer-Cam "
        "can only finish a game in the folder where it was saved."
    )


# ---- The window -----------------------------------------------------------------


class VideoFolderWindow(QDialog):
    changed = Signal()  # the settings name another folder now
    _finished = Signal(str, str)

    def __init__(self, config_path: Path) -> None:
        super().__init__()
        self._config_path = config_path
        self._choice: Choice | None = None
        self._kind = video_folder.VIDEOS
        self._dialog: QFileDialog | None = None
        self.setWindowTitle("Soccer-Cam: Video folder")
        self.setMinimumWidth(460)
        layout = QVBoxLayout(self)

        self.videos = self._row(layout, video_folder.VIDEOS, "Games are saved in")
        layout.addWidget(self._text(STAYS))
        self.unfinished = self._text()
        layout.addWidget(self.unfinished)
        self.archive = self._row(
            layout, video_folder.ARCHIVE, "Finished games are kept in (archive)"
        )

        self.outcome = self._text()
        layout.addWidget(self.outcome)
        self.use = QPushButton("Use this folder")
        self.use.clicked.connect(self._use)
        layout.addWidget(self.use)
        self._finished.connect(self._on_finished)
        self.refresh()

    @staticmethod
    def _text(text: str = "") -> QLabel:
        label = QLabel(text)
        label.setWordWrap(True)
        return label

    def _row(self, layout: QVBoxLayout, kind: str, title: str) -> QLabel:
        box = QGroupBox(title)
        inside = QVBoxLayout(box)
        folder = self._text()
        button = QPushButton("Choose folder...")
        button.clicked.connect(lambda: self._pick(kind))
        inside.addWidget(folder)
        inside.addWidget(button)
        layout.addWidget(box)
        return folder

    def _in_use(self, kind: str) -> str:
        config = load_config(self._config_path)
        return (
            config.archive.path if kind == video_folder.ARCHIVE else config.storage.path
        )

    def refresh(self) -> None:
        """Show what the settings say now."""
        config = load_config(self._config_path)
        self.videos.setText(config.storage.path)
        self.archive.setText(config.archive.path or "Not set")
        self.unfinished.setText(unfinished_note(unfinished_games(config)))
        self.unfinished.setVisible(bool(self.unfinished.text()))
        self._choice = None
        self.use.hide()
        self.outcome.setText("")

    def _pick(self, kind: str) -> None:
        # Not getExistingDirectory: that would stop the tray's own work meanwhile.
        dialog = QFileDialog(self, "Choose a folder for your games", self._in_use(kind))
        dialog.setFileMode(QFileDialog.FileMode.Directory)
        dialog.setOption(QFileDialog.Option.ShowDirsOnly)
        dialog.fileSelected.connect(lambda picked: self.picked(kind, picked))
        self._dialog = dialog
        dialog.open()

    def picked(self, kind: str, folder: str) -> None:
        self._kind = kind
        chosen = choice(folder, self._in_use(kind))
        self._choice = None if chosen.problem else chosen
        self.use.setVisible(not chosen.problem)
        self.use.setEnabled(True)
        if chosen.problem:
            self.outcome.setText(chosen.problem)
            return
        lines = [f"New folder: {chosen.folder}", chosen.note]
        self.outcome.setText("\n".join(line for line in lines if line))

    def _use(self) -> None:
        chosen, kind = self._choice, self._kind
        if chosen is None:
            return
        self.use.setEnabled(False)
        self.outcome.setText(ASKING)
        handle = int(self.winId())  # here: Qt's windows belong to this thread

        def work() -> None:
            try:
                problem = open_to_service(kind, chosen.folder, handle)
                if not problem:
                    save(self._config_path, kind, chosen.folder)
            except Exception as exc:  # shown to the person, whatever it is
                logger.error("Could not change the folder: %s", exc, exc_info=True)
                problem = f"The folder could not be changed: {exc}"
            self._finished.emit(problem, str(chosen.folder))

        threading.Thread(target=work, name="video-folder", daemon=True).start()

    def _on_finished(self, problem: str, folder: str) -> None:
        if problem:
            self.use.setEnabled(True)
            self.outcome.setText(problem)
            return
        self.refresh()
        what = (
            "Finished games are kept in"
            if self._kind == video_folder.ARCHIVE
            else "New games are saved in"
        )
        self.outcome.setText(f"Done. {what} {folder}.")
        self.changed.emit()


# ---- Telling the person ---------------------------------------------------------


class VideoFolderPoller(threading.Thread):
    """Asks the service whether it can save, and reports each change."""

    SECONDS = 10

    def __init__(self, url: Callable[[], str], on_change: Callable[[str], None]):
        super().__init__(name="video-folder-status", daemon=True)
        self._url = url
        self._on_change = on_change
        self._reported = ""
        self._last = ""
        self._stop_event = threading.Event()

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        while not self._stop_event.is_set():
            try:
                with urllib.request.urlopen(self._url(), timeout=10) as answer:
                    self.look(json.loads(answer.read()))
            except Exception as exc:  # starting, or an older service
                logger.debug("Could not ask about the video folder: %s", exc)
            self._stop_event.wait(self.SECONDS)

    def look(self, answer: dict[str, str]) -> None:
        text = message(answer)
        # Twice in a row: a USB drive may still be waking up.
        if text == self._last and text != self._reported:
            self._reported = text
            self._on_change(text)
        self._last = text


def message(answer: dict[str, str]) -> str:
    """What to tell the person; "" when all is well."""
    if not answer.get("problem"):
        return ""
    if answer.get("missing_drive"):
        return (
            f"Soccer-Cam can't save games: drive {answer['missing_drive']} is not "
            "connected. Plug it in, or click here to choose another folder."
        )
    return (
        f"Soccer-Cam can't save games in {answer.get('folder')}. Click here to choose "
        "the folder again."
    )
