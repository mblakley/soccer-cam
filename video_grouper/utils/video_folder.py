"""The folders the person chose for videos, and letting the service use them.

``SoccerCamService.exe --allow-folder videos "D:\\Soccer-Cam"`` makes the folder,
gives the service's account access and records it. It needs administrator rights,
so only the installer runs it. Afterwards folders are chosen in Settings, where the
service can use what its account may: a folder it makes on another drive, or in the
person's Videos, where the installer lets it make folders and nothing else
(``--allow-new-folders``).

The record is in ``HKLM\\Software\\SoccerCam``, which only administrators can
write, so an update can give access again to the folders in it. It must never do
that for a folder it knows from config.ini, which the service can write
(``service_access``).
"""

import os
import re
import sys
from pathlib import Path

from video_grouper.utils import service_access

COMMAND = "--allow-folder"
# As above, but in a folder of its own when the one chosen holds other things. For
# the installer, which cannot look.
COMMAND_INSIDE = "--allow-folder-inside"
COMMAND_VIDEOS = "--allow-new-folders"

VIDEOS = "videos"
ARCHIVE = "archive"
_VALUES = {VIDEOS: "VideoFolder", ARCHIVE: "ArchiveFolder"}
USER_VIDEOS = "user-videos"  # the Videos folder of whoever installed Soccer-Cam
_ALL_VALUES = {**_VALUES, USER_VIDEOS: "UserVideosFolder"}
KEY = r"Software\SoccerCam"

OWN_NAME = "Soccer-Cam"

# How the command ended.
DONE = 0
FAILED = 1
REFUSED = 3  # not a folder to open to the service
NOT_THERE = 4  # the drive is not there

NETWORK = (
    "Soccer-Cam can't save to a network folder. Choose a drive inside or "
    "plugged into this computer."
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


def advice(folder: str | Path) -> str:
    """What to tell the person when the service can't save in *folder*."""
    path = Path(folder)
    if is_network(path):
        return NETWORK
    if path.drive and not os.path.exists(path.drive + "\\"):
        return (
            f"Can't find drive {path.drive}. Make sure it's plugged in, or choose "
            "another folder."
        )
    return f"Soccer-Cam can't save in {folder}. Choose another folder or drive."


def prepare(chosen: str, in_use: str = "") -> tuple[str, str]:
    """The folder to save in when *chosen* was picked in a web page, made if it is
    new, and what to tell the person ("" when it can be used)."""
    if (os.name != "nt" and sys.platform != "darwin") or not chosen:
        return chosen, ""
    path = Path(os.path.normpath(chosen))
    if is_network(path):
        return chosen, NETWORK
    if not path.is_absolute():
        example = "D:\\Soccer-Cam" if os.name == "nt" else "/Volumes/Games/Soccer-Cam"
        return chosen, f"Choose a folder on a drive, like {example}."
    folder = own_folder(path, in_use)
    try:
        if service_access.cannot_save_in(folder):
            return chosen, advice(path)
        service_access.make_folder(folder)
    except OSError:
        return chosen, advice(path)
    return str(folder), ""


def own_folder(chosen: Path, in_use: str = "") -> Path:
    """The folder to use when *chosen* was picked: itself, or a new one inside it
    when it is a whole drive or holds other things."""
    videos = recorded(USER_VIDEOS)
    if chosen == Path(chosen.anchor) or (videos and _same(chosen, Path(videos))):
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
            return str(winreg.QueryValueEx(key, _ALL_VALUES[kind])[0])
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
        winreg.SetValueEx(key, _ALL_VALUES[kind], 0, winreg.REG_SZ, str(folder))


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


def take_over_recorded(config_path: Path) -> None:
    """The first start after installing: finished games go where the installer's page
    says. (Setup asks about the folder for new games, and starts with that one.)"""
    finished = recorded(ARCHIVE)
    if not finished:
        return
    from video_grouper.utils.config import load_config, save_config

    config = load_config(config_path)
    config.archive.path = finished
    config.archive.after_upload = "move"
    save_config(config, config_path)


# ---- New folders in the person's Videos ------------------------------------------


def open_videos(text: str) -> int:
    """``--allow-new-folders <Videos>``, as an administrator: let the service make
    folders in the person's Videos. It can't open, change or delete what is there."""
    # The installer ends the path with "\\.", as a "\\" before a quote would escape it.
    text = str(Path(text))
    problem = refusal(text)
    if not problem:
        try:
            folder = Path(os.path.realpath(text))
            service_access.allow_new_folders(folder)
            _record(USER_VIDEOS, folder)
        except Exception as exc:  # pywin32 raises its own error type
            problem = str(exc)
    if problem:
        print(problem)
    return REFUSED if problem else DONE


def close_videos() -> None:
    """Take that right back (the uninstaller)."""
    videos = recorded(USER_VIDEOS)
    if not videos:
        return
    try:
        service_access.allow_new_folders(Path(videos), allowed=False)
    except Exception as exc:
        print(f"{videos}: {exc}")


# ---- The command ----------------------------------------------------------------


def command(arguments: list[str]) -> int:
    """``--allow-folder <videos|archive> <folder>``, as an administrator."""
    if arguments[:1] == [COMMAND_VIDEOS] and len(arguments) == 2:
        return open_videos(arguments[1])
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
