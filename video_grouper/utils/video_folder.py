"""The folders the person chose for videos, and letting the service use them.

``SoccerCamService.exe --allow-folder videos "D:\\Soccer-Cam"`` makes the folder,
gives the service's account access and records it. It needs administrator rights:
the installer has them, and the tray's "Video folder..." asks Windows for them.

The record is in ``HKLM\\Software\\SoccerCam``, which only administrators can
write, so an update can give access again to the folders in it. It must never do
that for a folder it knows from config.ini, which the service can write
(``service_access``).
"""

import os
import re
import shutil
import sys
from pathlib import Path

from video_grouper.utils import service_access

COMMAND = "--allow-folder"
# As above, but in a folder of its own when the one chosen holds other things. For
# the installer, which cannot look; the tray has already named the exact folder.
COMMAND_INSIDE = "--allow-folder-inside"

VIDEOS = "videos"
ARCHIVE = "archive"
_VALUES = {VIDEOS: "VideoFolder", ARCHIVE: "ArchiveFolder"}
KEY = r"Software\SoccerCam"

OWN_NAME = "Soccer-Cam"

# How the command ended.
DONE = 0
FAILED = 1
REFUSED = 3  # not a folder to open to the service
NOT_THERE = 4  # the drive is not there

NETWORK = (
    "Soccer-Cam can't save in this network folder. Choose a drive in or plugged "
    "into this computer."
)
HOW_TO_CHOOSE = (
    'Click the Soccer-Cam icon by the clock and choose "Video folder...". There '
    "you can choose this folder again, or another one. If Windows asks whether "
    "Soccer-Cam may make changes, choose Yes."
)

# docs/HARDWARE_SETUP.md: the raw footage of a 90-minute game, and the finished
# video beside it.
GAME_GB = 30
LOW_SPACE_GB = 100


def is_network(folder: Path) -> bool:
    if folder.drive.startswith("\\\\"):
        return True
    if sys.platform != "win32" or not folder.drive:
        return False
    import win32file

    return win32file.GetDriveType(folder.drive + "\\") == win32file.DRIVE_REMOTE


def advice(folder: str | Path, problem: str) -> str:
    """What to tell the person when the service can't save in *folder*."""
    if is_network(Path(folder)):
        return NETWORK
    return f"{problem or f"Soccer-Cam can't save files in {folder}."} {HOW_TO_CHOOSE}"


def own_folder(chosen: Path, in_use: str = "") -> Path:
    """The folder to use when *chosen* was picked: itself, or a new one inside it
    when it is a whole drive or holds other things."""
    if chosen == Path(chosen.anchor):
        return chosen / OWN_NAME
    if in_use and _same(chosen, Path(in_use)):
        return chosen
    if chosen.name.lower() == OWN_NAME.lower() or _used_before(chosen):
        return chosen
    try:
        holds_things = any(chosen.iterdir())
    except FileNotFoundError:
        holds_things = False
    except OSError:
        holds_things = True
    return chosen / OWN_NAME if holds_things else chosen


def _used_before(folder: Path) -> bool:
    return any(
        os.path.exists(folder / name)
        for name in ("camera_state.json", "logs/video_grouper.log")
    )


def _same(one: Path, other: Path) -> bool:
    return os.path.normcase(os.path.normpath(one)) == os.path.normcase(
        os.path.normpath(other)
    )


def space_note(folder: Path) -> str:
    """One line when there is little room on the folder's drive, else ""."""
    for there in (folder, *folder.parents):
        try:
            free = shutil.disk_usage(there).free // 10**9
        except OSError:
            continue
        if free >= LOW_SPACE_GB:
            return ""
        drive = folder.drive or str(there)
        return f"A game takes roughly {GAME_GB} GB; {drive} has {free} GB free."
    return ""


def refusal(text: str) -> str:
    """Why the folder *text* must not be opened to the service; "" when it may."""
    # One full path on a drive letter: no share, device or stream, no "..".
    if not re.fullmatch(r'[A-Za-z]:(\\[^\\/:*?"<>|\x00-\x1f]+)+', text) or any(
        part != part.rstrip(" .") for part in text.split("\\")
    ):
        return f"{text} is not the full path of a folder on this computer."
    path = Path(text)
    if is_network(path):
        return NETWORK
    if any(os.path.islink(p) or os.path.isjunction(p) for p in (path, *path.parents)):
        return f"{text} is a link to another folder."
    # With the long names: C:\PROGRA~1 is Program Files.
    real = Path(os.path.normcase(os.path.realpath(path)))
    if real.drive.startswith("\\\\"):
        return NETWORK
    if _not_for_videos(real):
        return f"{text} belongs to Windows or to other programs."
    return ""


def _not_for_videos(folder: Path) -> bool:
    if service_access.belongs_to_windows(folder):
        return True
    first = folder.parts[1]
    if first.startswith("$") or first in ("system volume information", "recovery"):
        return True

    def known(variable: str, default: str) -> Path:
        value = os.path.realpath(os.environ.get(variable) or default)
        return Path(os.path.normcase(value))

    shared = known("ProgramData", r"C:\ProgramData")
    if folder.is_relative_to(shared):
        return not folder.is_relative_to(shared / "soccercam")
    users = known("PUBLIC", r"C:\Users\Public").parent
    return folder.is_relative_to(users) and folder.relative_to(users).parts[1:2] == (
        "appdata",
    )


# ---- What was chosen ------------------------------------------------------------


def recorded(kind: str) -> str:
    """The folder an administrator let the service use, or ""."""
    if sys.platform != "win32":
        return ""
    import winreg

    try:
        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, KEY, 0, winreg.KEY_READ | winreg.KEY_WOW64_64KEY
        ) as key:
            return str(winreg.QueryValueEx(key, _VALUES[kind])[0])
    except OSError:
        return ""


def _record(kind: str, folder: Path) -> None:
    import winreg

    with winreg.CreateKeyEx(
        winreg.HKEY_LOCAL_MACHINE,
        KEY,
        0,
        winreg.KEY_SET_VALUE | winreg.KEY_WOW64_64KEY,
    ) as key:
        winreg.SetValueEx(key, _VALUES[kind], 0, winreg.REG_SZ, str(folder))


def allow_recorded() -> None:
    """Give the service access again to the folders it was given (an update). A
    drive that is not plugged in keeps what it has."""
    for kind in _VALUES:
        text = recorded(kind)
        if not text:
            continue
        problems = [refusal(text)]
        if not problems[0] and os.path.exists(text):
            # Not resolved first: the service may have put a link in its place.
            problems = service_access.allow(Path(text))
        for problem in filter(None, problems):
            print(problem)


# ---- The command ----------------------------------------------------------------


def command(arguments: list[str]) -> int:
    """``--allow-folder <videos|archive> <folder>``, as an administrator."""
    if len(arguments) != 3 or arguments[1] not in _VALUES:
        print(f"Usage: {COMMAND} videos|archive <folder>")
        return FAILED
    flag, kind, text = arguments
    if flag == COMMAND_INSIDE:
        text = str(own_folder(Path(text)))
    problem = refusal(text)
    if problem:
        print(problem)
        return REFUSED
    folder = Path(os.path.realpath(text))
    if not Path(folder.anchor).exists():
        print(f"{folder.drive} is not there.")
        return NOT_THERE
    try:
        folder.mkdir(parents=True, exist_ok=True)
        problems = service_access.allow(folder)
        if not problems:
            _record(kind, folder)
    except Exception as exc:  # pywin32 raises its own error type
        problems = [str(exc)]
    for problem in problems:
        print(problem)
    return FAILED if problems else DONE
