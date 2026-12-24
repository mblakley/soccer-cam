"""Choosing a folder for videos, and letting the service use it.

The Windows tests change access lists in a temporary folder only, and need no
administrator rights.
"""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from video_grouper.utils import service_access, video_folder

windows = pytest.mark.skipif(sys.platform != "win32", reason="Windows folders")

ROOT = Path(__file__).parents[1]


@pytest.fixture(autouse=True)
def mock_file_system():
    """The real file system."""
    yield None


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """A temporary folder that counts as one for videos (it is in AppData)."""
    monkeypatch.setattr(video_folder, "_not_for_videos", lambda path: False)
    return Path(os.path.realpath(tmp_path))


@pytest.fixture
def records(monkeypatch):
    values: dict[str, str] = {}
    monkeypatch.setattr(
        video_folder, "_record", lambda kind, path: values.update({kind: str(path)})
    )
    monkeypatch.setattr(video_folder, "recorded", lambda kind: values.get(kind, ""))
    return values


def _junction(link, target):
    subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(link), str(target)],
        check=True,
        capture_output=True,
    )


# ---- Which folder ---------------------------------------------------------------


def test_an_empty_or_new_folder_is_used_itself(tmp_path):
    assert video_folder.own_folder(tmp_path) == tmp_path
    assert video_folder.own_folder(tmp_path / "new") == tmp_path / "new"


def test_a_folder_with_other_things_gets_one_of_its_own(tmp_path):
    (tmp_path / "holiday.jpg").touch()
    own = tmp_path / "Soccer-Cam"
    assert video_folder.own_folder(tmp_path) == own
    own.mkdir()
    (own / "game").mkdir()
    assert video_folder.own_folder(own) == own


def test_the_folder_in_use_is_used_again(tmp_path):
    (tmp_path / "2026.12.01-10.00.00").mkdir()
    assert video_folder.own_folder(tmp_path, str(tmp_path)) == tmp_path
    (tmp_path / "camera_state.json").touch()
    assert video_folder.own_folder(tmp_path) == tmp_path


@windows
def test_a_whole_drive_gets_a_folder():
    assert video_folder.own_folder(Path("E:\\")) == Path(r"E:\Soccer-Cam")
    # As the installer passes it.
    assert video_folder.own_folder(Path("E:\\\\.")) == Path(r"E:\Soccer-Cam")


@windows
@pytest.mark.parametrize(
    "text",
    [
        "",
        "games",
        "C:games",
        "C:\\",
        r"C:\a\..\Windows",
        r"C:\games. ",
        r"C:\games\\x",
        r"C:\games:stream",
        r"\\server\share\games",
        r"\\?\C:\games",
        r"\\.\C:\games",
        "C:\\games\n",
        'C:\\games" --updater "',
        r"C:\Windows\Temp\games",
        r"C:\Program Files\SoccerCam\videos",
        r"C:\Program Files (x86)\x",
        r"C:\ProgramData",
        r"C:\ProgramData\Microsoft\x",
        r"C:\Users",
        r"C:\Users\someone",
        r"C:\Users\someone\AppData\Local\games",
        r"C:\$Recycle.Bin\games",
        r"C:\System Volume Information\games",
    ],
)
def test_folders_that_are_never_opened(text):
    assert video_folder.refusal(text)


@windows
@pytest.mark.parametrize(
    "text",
    [
        r"C:\Games",
        r"C:\ProgramData\SoccerCam\storage",
        r"C:\Users\someone\Videos\Soccer-Cam",
        r"C:\Users\Public\Videos",
        r"C:\Fußball & Söhne\Heim",
    ],
)
def test_folders_for_videos(text):
    assert video_folder.refusal(text) == ""


@windows
def test_a_short_name_does_not_hide_a_program_folder():
    import win32api

    short = win32api.GetShortPathName(r"C:\Program Files")
    if "~" not in short:
        pytest.skip("this drive makes no short names")
    assert video_folder.refusal(short + r"\SoccerCam")


def test_little_room_is_said_in_one_line(tmp_path, monkeypatch):
    usage = type("Usage", (), {"free": 42 * 10**9})
    monkeypatch.setattr(video_folder.shutil, "disk_usage", lambda path: usage)
    note = video_folder.space_note(tmp_path / "new")
    assert "roughly 30 GB" in note and "42 GB free" in note and "\n" not in note
    usage.free = 500 * 10**9
    assert video_folder.space_note(tmp_path) == ""


# ---- The command ----------------------------------------------------------------


@windows
def test_it_makes_the_folder_opens_it_and_records_it(folder, records):
    new = folder / "a" / "games"
    assert video_folder.command(["--allow-folder", "videos", str(new)]) == 0
    assert service_access.account_may_save_in(new)
    assert records == {"videos": str(new)}


@windows
def test_from_the_installer_it_uses_a_folder_inside(folder, records):
    (folder / "holiday.jpg").touch()
    chosen = f"{folder}\\."
    assert video_folder.command(["--allow-folder-inside", "videos", chosen]) == 0
    assert records == {"videos": str(folder / "Soccer-Cam")}
    assert not service_access.account_may_save_in(folder)


@windows
def test_a_link_is_refused_and_leads_nowhere(folder, records):
    outside = folder / "outside"
    outside.mkdir()
    _junction(folder / "link", outside)
    for target in (folder / "link", folder / "link" / "games"):
        assert (
            video_folder.command(["--allow-folder", "videos", str(target)])
            == video_folder.REFUSED
        )
    assert list(outside.iterdir()) == []
    assert not service_access.account_may_save_in(outside)
    assert records == {}


@windows
def test_a_folder_of_windows_is_refused_and_not_made(records):
    target = r"C:\Windows\soccer-cam-test"
    assert video_folder.command(["--allow-folder", "videos", target]) == 3
    assert not Path(target).exists() and records == {}


@pytest.mark.parametrize(
    "arguments", [["--allow-folder"], ["--allow-folder", "other", "C:\\x"]]
)
def test_other_arguments_do_nothing(arguments, records):
    assert video_folder.command(arguments) == video_folder.FAILED
    assert records == {}


# ---- An update ------------------------------------------------------------------


@windows
def test_an_update_opens_the_recorded_folder_again(folder, records):
    records["videos"] = str(folder)
    video_folder.allow_recorded()
    assert service_access.account_may_save_in(folder)


@windows
def test_an_update_does_not_follow_a_link_put_in_its_place(folder, records):
    """The service can write the folder's parent, and so swap it."""
    outside = folder / "outside"
    outside.mkdir()
    _junction(folder / "games", outside)
    records["videos"] = str(folder / "games")
    video_folder.allow_recorded()
    assert not service_access.account_may_save_in(outside)


@windows
def test_an_update_without_the_drive_goes_on(records, folder):
    records["archive"] = str(folder / "not there")
    video_folder.allow_recorded()
    assert not (folder / "not there").exists()


# ---- What people read -----------------------------------------------------------


def test_no_page_shows_a_command():
    """The firmware guide, for people who build things, still does."""
    texts = [
        *(ROOT / "video_grouper").rglob("*.py"),
        *(ROOT / "video_grouper" / "installer").glob("*.ns*"),
        ROOT / "docs" / "TROUBLESHOOTING.md",
        ROOT / "docs" / "GETTING_STARTED.md",
        ROOT / "README.md",
    ]
    found = [p.name for p in texts if re.search("icacls", p.read_text("utf-8"), re.I)]
    assert found == []


def test_the_advice_never_starts_empty():
    text = video_folder.advice(Path("games"), "")
    assert text.startswith("Soccer-Cam can't save files in games.")
    assert "Video folder..." in text
