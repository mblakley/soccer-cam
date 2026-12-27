"""The person's right to change and delete their own games.

These change access lists in a temporary folder only, and need no administrator
rights. The installer job in build-windows-service.yml renames and deletes files of a
real service.
"""

import asyncio
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from video_grouper.utils import game_files, private_files, service_access

windows = pytest.mark.skipif(sys.platform != "win32", reason="Windows access lists")

PERSON = "S-1-5-21-1000000001-1000000002-1000000003-1001"
CHANGE = f"0x1301bf;;;{PERSON})"
GAME = "2026.12.26-10.00.00"


@pytest.fixture(autouse=True)
def mock_file_system():
    """The real file system."""
    yield None


@pytest.fixture(autouse=True)
def person(monkeypatch):
    monkeypatch.setattr(private_files, "_recorded_user", lambda: PERSON)


def _set(path, sddl):
    import win32security

    kind = win32security.DACL_SECURITY_INFORMATION
    win32security.SetNamedSecurityInfo(
        str(path),
        win32security.SE_FILE_OBJECT,
        kind | win32security.PROTECTED_DACL_SECURITY_INFORMATION,
        None,
        None,
        win32security.ConvertStringSecurityDescriptorToSecurityDescriptor(
            sddl, win32security.SDDL_REVISION_1
        ).GetSecurityDescriptorDacl(),
        None,
    )


def _sddl(path):
    import win32security

    kind = win32security.DACL_SECURITY_INFORMATION
    return win32security.ConvertSecurityDescriptorToStringSecurityDescriptor(
        win32security.GetNamedSecurityInfo(
            str(path), win32security.SE_FILE_OBJECT, kind
        ),
        win32security.SDDL_REVISION_1,
        kind,
    )


@pytest.fixture
def storage(tmp_path):
    """A video folder in ProgramData: users read, and make new files and folders."""
    path = Path(os.path.realpath(tmp_path)) / "storage"
    path.mkdir()
    if sys.platform == "win32":
        _set(
            path,
            "D:P(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;OW)"
            "(A;OICI;0x1200a9;;;BU)(A;CI;0x116;;;BU)",
        )
    return path


def _files(folder, *names):
    for name in names:
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text("x")
    return [folder / name for name in names]


@windows
def test_the_person_gets_the_games_and_what_is_added_later(storage):
    finished = "2026.12.19 - vs Fairport (home)"
    files = _files(
        storage,
        f"{GAME}/combined.mp4",
        f"{GAME}/2026.12.26 - Flash vs Heat (away)/raw.mp4",
        f"{GAME}/clips/goal.mp4",
        f"{finished}/raw.mp4",
        "highlights/one/reel.mp4",
    )

    assert game_files.let_person_in([storage])

    assert f"(A;OICI;{CHANGE}" in _sddl(storage / GAME)
    for file in files:
        assert CHANGE in _sddl(file), file
        assert "0x1200a9;;;BU)" in _sddl(file)  # others: as before
    later = _files(storage, f"{GAME}/clips/later.mp4")
    assert CHANGE in _sddl(later[0])


@windows
def test_everything_else_in_the_folder_stays_as_it_was(storage):
    others = _files(
        storage,
        "config.ini",
        "camera_state.json",
        "youtube/token.json",
        "google_drive/token.json",
        "ttt/tokens.json",
        "workers/registry.json",
        "logs/video_grouper.log",
        "holiday/film.mp4",
    )
    private_files.write_private(storage / "youtube" / "token.json", "secret")
    paths = [storage, *others, *{file.parent for file in others}]
    before = [_sddl(path) for path in paths]
    _files(storage, f"{GAME}/combined.mp4")

    assert game_files.let_person_in([storage], everything=True)

    assert [_sddl(path) for path in paths] == before


@windows
def test_a_game_that_is_theirs_is_only_looked_into_when_asked(storage):
    (video,) = _files(storage, f"{GAME}/clip.mp4")
    game_files.let_person_in([storage])
    closed = "D:P(A;;FA;;;SY)(A;;FA;;;OW)"  # a clip an earlier version cut
    _set(video, closed)

    game_files.let_person_in([storage])
    assert PERSON not in _sddl(video)
    game_files.let_person_in([storage], everything=True)
    assert CHANGE in _sddl(video)
    once = _sddl(video)
    game_files.let_person_in([storage], everything=True)
    assert _sddl(video) == once


@windows
def test_a_folder_only_the_service_reads_shows_the_games(storage):
    """Otherwise the games can't be found, nor get another name."""
    _set(storage, "D:P(A;OICI;FA;;;SY)(A;OICI;FA;;;OW)")
    (token,) = _files(storage, "youtube/token.json")
    game_files.let_person_in([storage])
    assert f"(A;;{service_access.NEW_FOLDERS:#x};;;{PERSON})" in _sddl(storage)
    assert PERSON not in _sddl(token) + _sddl(token.parent)


@windows
def test_where_every_signed_in_user_may_change_files_nothing_is_added(storage):
    """The top folder of a second drive, and the person's own Videos."""
    _set(storage, "D:P(A;OICI;FA;;;SY)(A;OICI;0x1301bf;;;AU)")
    (video,) = _files(storage, f"{GAME}/combined.mp4")
    game_files.let_person_in([storage], everything=True)
    assert PERSON not in _sddl(storage) + _sddl(storage / GAME) + _sddl(video)


@windows
def test_links_are_not_followed(storage, tmp_path):
    """The installer runs this too, with administrator rights."""
    outside = tmp_path / "outside"
    secret, hard = _files(outside, "secret.txt", "hard.txt")
    paths = [outside, secret, hard]
    before = [_sddl(path) for path in paths]
    _files(storage, f"{GAME}/combined.mp4")
    for link in (storage / "2026.12.27-10.00.00", storage / GAME / "link"):
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(outside)],
            check=True,
            capture_output=True,
        )
    os.link(hard, storage / GAME / "hard.txt")

    game_files.let_person_in([storage], everything=True)

    assert [_sddl(path) for path in paths] == before


@windows
def test_it_waits_until_the_person_is_known(storage, monkeypatch):
    _files(storage, f"{GAME}/combined.mp4")
    before = _sddl(storage / GAME)
    monkeypatch.setattr(private_files, "_recorded_user", lambda: None)
    assert not game_files.let_person_in([storage], everything=True)
    assert _sddl(storage / GAME) == before


def test_a_drive_that_is_gone_does_not_stop_the_others(storage, tmp_path):
    _files(storage, f"{GAME}/combined.mp4")
    assert game_files.let_person_in([tmp_path / "gone", storage])
    if sys.platform == "win32":
        assert PERSON in _sddl(storage / GAME)


@windows
def test_the_installer_gives_the_games_in_the_suggested_folder(storage):
    data = storage.parent
    _files(storage, f"{GAME}/combined.mp4")
    assert service_access.allow(data) == []
    assert CHANGE in _sddl(storage / GAME / "combined.mp4")


@windows
def test_a_file_from_the_scratch_folder_is_as_open_as_the_rest(storage):
    """Python's temporary folders would keep the person from opening the clip."""
    game = storage / GAME
    game.mkdir()
    game_files.let_person_in([storage])
    with game_files.scratch_folder(game, ".moment-") as scratch:
        (scratch / "clip.mp4").write_text("x")
        (scratch / "clip.mp4").replace(game / "clip.mp4")
    assert CHANGE in _sddl(game / "clip.mp4")
    assert "0x1200a9;;;BU)" in _sddl(game / "clip.mp4")
    assert [p.name for p in game.iterdir()] == ["clip.mp4"]


@pytest.mark.asyncio
async def test_the_service_looks_at_everything_once_the_person_is_known(
    storage, monkeypatch
):
    from video_grouper import video_grouper_app

    known = iter([False, True, True])
    calls = []

    def look(folders, *, everything):
        calls.append((folders, everything))
        return next(known)

    monkeypatch.setattr(video_grouper_app, "let_person_in", look)
    team = SimpleNamespace(archive_path=str(storage / "team"))
    app = SimpleNamespace(
        config=SimpleNamespace(
            storage=SimpleNamespace(path=str(storage)),
            archive=SimpleNamespace(path=""),
            teams={"a": team},
        ),
        _PROTECT_INTERVAL=0,
    )
    task = asyncio.create_task(
        video_grouper_app.SoccerCamApp._let_person_in_to_games(app)
    )
    while len(calls) < 3:
        await asyncio.sleep(0)
    task.cancel()
    assert [everything for _, everything in calls[:3]] == [True, True, False]
    assert calls[0][0] == [storage, storage / "team"]
