"""The service's own Windows account, and the folders it may use.

The Windows tests change access lists in a temporary folder only, and need no
administrator rights.
"""

import hashlib
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from video_grouper.pipeline import tracking_choice
from video_grouper.utils import service_access, service_state
from video_grouper.utils.service_access import ACCOUNT_SID

windows = pytest.mark.skipif(sys.platform != "win32", reason="Windows access lists")

NSI = Path(__file__).parents[1] / "video_grouper" / "installer" / "installer.nsi"


@pytest.fixture(autouse=True)
def mock_file_system():
    """The real file system."""
    yield None


@pytest.fixture(autouse=True)
def nobody_is_recorded(monkeypatch):
    """Whoever installed Soccer-Cam on this computer."""
    monkeypatch.setattr(
        "video_grouper.utils.private_files._recorded_user", lambda: None
    )


@pytest.fixture
def notes(monkeypatch):
    values: dict[str, str] = {}
    monkeypatch.setattr(service_state, "read", values.get)
    monkeypatch.setattr(service_state, "write", values.__setitem__)
    monkeypatch.setattr(service_state, "clear", lambda name: values.pop(name, None))
    return values


@pytest.fixture
def folder(tmp_path):
    """A folder with the access list of one in ProgramData: users only read."""
    path = Path(os.path.realpath(tmp_path)) / "SoccerCam"
    path.mkdir()
    _set(
        path,
        "D:P(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;OW)(A;OICI;0x1200a9;;;BU)",
    )
    return path


def _set(path, sddl):
    import win32security

    win32security.SetNamedSecurityInfo(
        str(path),
        win32security.SE_FILE_OBJECT,
        win32security.DACL_SECURITY_INFORMATION
        | win32security.PROTECTED_DACL_SECURITY_INFORMATION,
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


def _junction(link, target):
    subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(link), str(target)],
        check=True,
        capture_output=True,
    )


def test_the_sid_is_the_one_windows_gives_the_service():
    digest = hashlib.sha1(
        service_access.SERVICE_NAME.upper().encode("utf-16-le")
    ).digest()
    sid = "S-1-5-80-" + "-".join(map(str, struct.unpack("<5I", digest)))
    assert sid == ACCOUNT_SID
    source = NSI.read_text(encoding="utf-8")
    assert re.findall(r'!define SERVICE_SID "([^"]+)"', source) == [sid]
    assert f'!define SERVICE_ACCOUNT "{service_access.ACCOUNT}"' in source


def test_a_folder_that_can_be_used_is_left_as_it_was(tmp_path):
    assert service_access.cannot_save_in(tmp_path) == ""
    assert service_access.cannot_save_in(tmp_path / "a" / "b") == ""
    assert list(tmp_path.iterdir()) == []


def test_a_folder_that_cannot_be_used_is_named(tmp_path):
    (tmp_path / "file").touch()
    problem = service_access.cannot_save_in(tmp_path / "file" / "games")
    assert str(tmp_path / "file" / "games") in problem


@windows
def test_a_folder_windows_refuses_is_named(folder):
    _set(folder, "D:P(A;OICI;0x1200a9;;;WD)(A;OICI;WDRC;;;OW)")
    try:
        problem = service_access.cannot_save_in(folder)
    finally:
        _set(folder, "D:P(A;OICI;FA;;;WD)")
    assert str(folder) in problem


@windows
def test_the_account_gets_the_folder_and_what_is_in_it(folder):
    (folder / "game" / "part").mkdir(parents=True)
    private = folder / "config.ini"
    private.touch()
    _set(private, "D:P(A;;FA;;;SY)(A;;FA;;;OW)")
    (folder / "game" / "part" / "video.mp4").touch()

    assert service_access.allow(folder) == []

    assert f"(A;OICI;0x1301bf;;;{ACCOUNT_SID})" in _sddl(folder)
    for path in (private, folder / "game" / "part", folder / "game/part/video.mp4"):
        assert ACCOUNT_SID in _sddl(path), path
    assert _sddl(private).startswith("D:P")  # still inherits nothing
    assert "BU" not in _sddl(private)
    # New files get it too.
    (folder / "new.txt").touch()
    assert ACCOUNT_SID in _sddl(folder / "new.txt")


@windows
def test_doing_it_twice_changes_nothing(folder):
    (folder / "video.mp4").touch()
    service_access.allow(folder)
    before = _sddl(folder), _sddl(folder / "video.mp4")
    assert service_access.allow(folder) == []
    assert (_sddl(folder), _sddl(folder / "video.mp4")) == before


@windows
def test_a_folder_every_signed_in_user_may_change_is_left_alone(folder):
    _set(folder, "D:P(A;OICI;FA;;;BA)(A;OICI;0x1301bf;;;AU)")
    (folder / "video.mp4").touch()
    assert service_access.allow(folder) == []
    assert ACCOUNT_SID not in _sddl(folder)
    assert ACCOUNT_SID not in _sddl(folder / "video.mp4")


@windows
def test_links_in_the_folder_are_not_followed(folder, tmp_path):
    """The service can put them there, to have the installer open another folder."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").touch()
    (outside / "hard.txt").touch()
    before = [_sddl(p) for p in (outside, *sorted(outside.iterdir()))]
    _junction(folder / "link", outside)
    os.link(outside / "hard.txt", folder / "hard.txt")

    assert service_access.allow(folder) == []

    assert [_sddl(p) for p in (outside, *sorted(outside.iterdir()))] == before


@windows
def test_a_link_in_place_of_the_folder_is_refused(folder):
    link = folder.parent / "link"
    _junction(link, folder)
    before = _sddl(folder)
    assert "is a link" in service_access.allow(link)[0]
    (folder / "inner").mkdir()
    assert "is really" in service_access.allow(link / "inner")[0]
    assert _sddl(folder) == before


@windows
def test_a_link_does_not_lead_the_password_step_elsewhere(folder, tmp_path):
    from video_grouper.utils import private_files

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "token.json").touch()
    before = _sddl(outside / "token.json")
    _junction(folder / "youtube", outside)
    private_files.restrict(folder / "youtube" / "token.json", installing=True)
    assert _sddl(outside / "token.json") == before


@windows
@pytest.mark.parametrize(
    "path",
    [
        r"C:\\",
        r"C:\Windows\System32\config",
        r"C:\Program Files\SoccerCam",
        r"C:\ProgramData",
        r"C:\Users",
        r"C:\Users\someone",
    ],
)
def test_shared_and_program_folders_are_never_opened(path):
    assert service_access.belongs_to_windows(Path(path))


@windows
@pytest.mark.parametrize(
    "path", [r"C:\ProgramData\SoccerCam", r"D:\Games", r"C:\Users\someone\Videos"]
)
def test_a_folder_for_videos_may_be_opened(path):
    assert not service_access.belongs_to_windows(Path(path))


@windows
class TestCommand:
    @pytest.fixture(autouse=True)
    def _elsewhere(self, folder, monkeypatch, notes):
        monkeypatch.setattr(
            "video_grouper.utils.paths.get_shared_data_path", lambda: folder
        )
        monkeypatch.setattr(service_access, "_open_state_key", lambda: None)
        self.opened: list[Path] = []
        monkeypatch.setattr(service_access, "allow", self._allow)
        monkeypatch.setattr(
            service_access, "_configured_folders", lambda path: [r"C:\videos"]
        )
        self.recorded: list[Path] = []
        monkeypatch.setattr(
            "video_grouper.utils.private_files.record_person", self.recorded.append
        )
        self.folder, self.notes, self.problems = folder, notes, []

    def _allow(self, path):
        self.opened.append(path)
        return self.problems

    def _run(self, monkeypatch, account):
        monkeypatch.setattr(service_access, "_account_now", lambda: account)
        return service_access.command()

    def test_a_new_install_opens_only_the_data_folder(self, monkeypatch):
        assert self._run(monkeypatch, None) == 0
        assert self.opened == [self.folder]

    @pytest.mark.parametrize("before", ["LocalSystem", r".\someone"])
    def test_an_upgrade_also_opens_the_configured_folders(self, monkeypatch, before):
        assert self._run(monkeypatch, before) == 0
        assert self.opened == [self.folder, Path(r"C:\videos")]
        assert self.recorded == [Path(r"C:\videos")]  # where the tray's log is

    def test_nothing_is_opened_once_the_service_is_limited(self, monkeypatch):
        """From then on it could write what config.ini names, and make links."""
        assert self._run(monkeypatch, service_access.ACCOUNT) == 0
        assert self.opened == []

    def test_an_update_gives_the_person_the_games_in_the_data_folder(self, monkeypatch):
        """Those of a version that ran as SYSTEM, which the service can't give."""
        given = []
        monkeypatch.setattr(service_access, "_give_games", given.append)
        assert self._run(monkeypatch, service_access.ACCOUNT) == 0
        assert given == [self.folder]

    def test_a_folder_it_cannot_open_is_noted(self, monkeypatch):
        self.problems = [r"C:\videos is not there."]
        assert self._run(monkeypatch, "LocalSystem") == 1
        assert r"C:\videos is not there." in self.notes[service_state.ACCOUNT_NOTE]

    def test_a_config_that_cannot_be_read_keeps_the_account(self, monkeypatch):
        def broken(_path):
            raise ValueError("bad config")

        monkeypatch.setattr(service_access, "_configured_folders", broken)
        assert self._run(monkeypatch, "LocalSystem") == 1
        assert "bad config" in self.notes[service_state.ACCOUNT_NOTE]


def test_autocam_is_found_in_a_folder_the_service_may_not_open(monkeypatch):
    """Windows refuses to say more about a file that is there."""
    program = str(Path("x") / "Autocam" / "GUI.exe")

    def refuse(path):
        if path == program:
            raise PermissionError(13, "Access is denied", path)
        raise FileNotFoundError(2, "No such file", path)

    monkeypatch.setattr(tracking_choice.os, "stat", refuse)
    assert tracking_choice._is_there(program)
    assert not tracking_choice._is_there(program + "x")
