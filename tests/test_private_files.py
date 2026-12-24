"""Files with passwords and sign-ins are not left readable by everybody."""

import os
import stat
import sys
from pathlib import Path

import pytest

from video_grouper.utils import private_files
from video_grouper.utils.config import (
    config_needs_onboarding,
    create_default_config,
    load_config,
    save_config,
)
from video_grouper.utils.config_migrations import migrate_config_file

windows = pytest.mark.skipif(sys.platform != "win32", reason="Windows access lists")
posix = pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes")

PERSON = "S-1-5-21-1111111111-2222222222-3333333333-1001"
OTHER = "S-1-5-21-1111111111-2222222222-3333333333-1002"
USERS = "S-1-5-32-545"


@pytest.fixture(autouse=True)
def pretend_registry(monkeypatch):
    """The recorded person, without touching the real registry."""
    recorded = {"sid": PERSON}

    def record(sid):
        recorded["sid"] = sid

    if sys.platform == "win32":
        monkeypatch.setattr(private_files, "_recorded_user", lambda: recorded["sid"])
        monkeypatch.setattr(private_files, "_record_user", record)
        monkeypatch.setattr(private_files, "_service_account", lambda: None)
    private_files._said.clear()
    return recorded


def _open_to_all(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    if sys.platform == "win32":
        _grant(path, private_files.SYSTEM, private_files._process_user(), USERS)
    else:
        path.chmod(0o644)
    return path


def _grant(path, *sids):
    import win32security

    win32security.SetNamedSecurityInfo(
        str(path),
        win32security.SE_FILE_OBJECT,
        win32security.DACL_SECURITY_INFORMATION
        | win32security.PROTECTED_DACL_SECURITY_INFORMATION,
        None,
        None,
        private_files._descriptor(list(sids)).GetSecurityDescriptorDacl(),
        None,
    )


def _readers(path):
    return private_files._readers(private_files._current(path))


def _is_private(path: Path) -> bool:
    if sys.platform == "win32":
        return _readers(path) == {
            private_files.SYSTEM,
            private_files.ADMINISTRATORS,
            private_files._process_user(),
            PERSON,
        }
    return stat.S_IMODE(path.stat().st_mode) == 0o600


def test_a_new_file_and_a_replaced_one_are_private(tmp_path):
    new = tmp_path / "token.json"
    private_files.write_private(new, "one")
    assert new.read_text() == "one" and _is_private(new)

    old = _open_to_all(tmp_path / "old.json")
    assert not _is_private(old)
    private_files.write_private(old, b"two")
    assert old.read_bytes() == b"two" and _is_private(old)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["old.json", "token.json"]


def test_the_config_and_its_backup_are_private(tmp_path):
    path = tmp_path / "config.ini"
    config = create_default_config(path, str(tmp_path))
    assert _is_private(path)
    save_config(config, path)
    assert _is_private(path)
    assert load_config(path).storage.path == str(tmp_path)

    _open_to_all(path).write_text(f"[STORAGE]\npath = {tmp_path}\n")
    assert migrate_config_file(path)
    assert _is_private(path) and _is_private(tmp_path / "config.ini.bak")


def test_what_an_earlier_version_left_is_limited(tmp_path):
    config = _open_to_all(tmp_path / "shared" / "config.ini")
    storage = tmp_path / "storage"
    files = [
        config,
        config.with_name("config.ini.bak"),
        storage / "ttt" / "tokens.json",
        storage / "ttt" / "tokens-ab12.json",
        storage / "youtube" / "token.json",
        storage / "youtube" / "client_secret.json",
        storage / "google_drive" / "token.json",
        storage / "worker_state.json",
        storage / "workers" / "registry.json",
    ]
    for file in files:
        _open_to_all(file)
    lock = _open_to_all(config.with_name("config.ini.lock"))
    assert private_files.protect_saved_files(config, storage)
    assert [f.name for f in files if not _is_private(f)] == []
    assert not _is_private(lock)  # every program must be able to take the lock


def test_missing_files_are_fine(tmp_path):
    assert private_files.protect_saved_files(tmp_path / "config.ini", tmp_path)


def test_a_file_that_cannot_be_replaced_is_written_in_place(tmp_path, monkeypatch):
    """A config.ini mounted into a container on its own cannot be replaced."""
    path = _open_to_all(tmp_path / "config.ini")

    def busy(*_):
        raise OSError(16, "Device or resource busy")

    monkeypatch.setattr(private_files.os, "replace", busy)
    private_files.write_private(path, "new")
    assert path.read_text() == "new" and _is_private(path)
    assert [p.name for p in tmp_path.iterdir()] == ["config.ini"]


def test_the_wizard_is_not_offered_for_a_config_of_another_user(tmp_path, monkeypatch):
    path = tmp_path / "config.ini"
    create_default_config(path, str(tmp_path))
    assert config_needs_onboarding(path)

    def refuse(*_args, **_kwargs):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(Path, "open", refuse)
    assert not config_needs_onboarding(path)


# ---- Windows ----


@windows
def test_access_given_on_purpose_is_kept(tmp_path):
    me = private_files._process_user()
    path = tmp_path / "config.ini"
    path.touch()
    _grant(path, private_files.SYSTEM, me, OTHER)
    assert private_files.protect_saved_files(path, tmp_path)
    private_files.write_private(path, "new")
    assert _readers(path) == {private_files.SYSTEM, me, OTHER}


@windows
def test_installing_gives_the_person_installing_access(tmp_path, pretend_registry):
    path = tmp_path / "config.ini"
    private_files.write_private(path, "x")
    pretend_registry["sid"] = OTHER
    private_files.protect_saved_files(path, tmp_path, installing=True)
    assert OTHER in _readers(path) and PERSON not in _readers(path)


@windows
def test_the_installer_command_records_the_desktop_user(
    tmp_path, monkeypatch, pretend_registry
):
    path = _open_to_all(tmp_path / "config.ini")
    monkeypatch.setattr(
        "video_grouper.utils.paths.get_shared_data_path", lambda: tmp_path
    )
    monkeypatch.setattr(private_files, "_desktop_user", lambda: OTHER)
    assert private_files.command() == 0
    assert pretend_registry["sid"] == OTHER
    assert OTHER in _readers(path) and USERS not in _readers(path)

    # An update started by the service has no desktop: the person stays.
    monkeypatch.setattr(private_files, "_desktop_user", lambda: None)
    private_files.command()
    assert pretend_registry["sid"] == OTHER


@windows
def test_nothing_is_locked_until_the_person_is_known(
    tmp_path, monkeypatch, pretend_registry
):
    """The service must not lock the tray out after an update nobody saw."""
    pretend_registry["sid"] = None
    monkeypatch.setattr(private_files, "_process_user", lambda: private_files.SYSTEM)
    monkeypatch.setattr(private_files, "_signed_in_user", lambda: None)
    path = tmp_path / "config.ini"
    path.touch()
    _grant(path, private_files.SYSTEM, USERS)
    assert not private_files.protect_saved_files(path, tmp_path)
    assert USERS in _readers(path)

    monkeypatch.setattr(private_files, "_signed_in_user", lambda: PERSON)
    assert private_files.protect_saved_files(path, tmp_path)
    assert pretend_registry["sid"] == PERSON
    assert _readers(path) == {
        private_files.SYSTEM,
        private_files.ADMINISTRATORS,
        PERSON,
    }


@windows
def test_the_service_account_can_read(tmp_path, monkeypatch):
    monkeypatch.setattr(private_files, "_service_account", lambda: "S-1-5-20")
    path = tmp_path / "config.ini"
    private_files.write_private(path, "x")
    assert "S-1-5-20" in _readers(path)


@windows
def test_a_network_drive_is_left_alone(tmp_path, monkeypatch):
    monkeypatch.setattr(private_files, "_on_this_computer", lambda path: False)
    path = _open_to_all(tmp_path / "token.json")
    private_files.write_private(path, "x")
    assert path.read_text() == "x"
    assert PERSON not in _readers(path)


@windows
def test_the_signed_in_person_is_found():
    """Reads this computer's own sessions; a build machine may have none."""
    for user in (private_files._desktop_user(), private_files._signed_in_user()):
        assert user is None or private_files._is_person(user)


# ---- Linux and Docker ----


@posix
def test_a_mode_that_keeps_others_out_is_kept(tmp_path):
    path = tmp_path / "config.ini"
    path.touch()
    path.chmod(0o640)
    private_files.protect_saved_files(path, tmp_path)
    private_files.write_private(path, "x")
    assert stat.S_IMODE(path.stat().st_mode) == 0o640


@posix
@pytest.mark.skipif(not private_files._is_root(), reason="needs root, as in Docker")
def test_root_leaves_the_files_to_their_owner(tmp_path):
    theirs = _open_to_all(tmp_path / "theirs.json")
    os.chown(theirs, 4321, 4321)
    private_files.write_private(theirs, "x")
    os.chown(tmp_path, 1234, 1234)
    private_files.write_private(tmp_path / "new.json", "x")
    config = _open_to_all(tmp_path / "config.ini")
    private_files.protect_saved_files(config, tmp_path)
    roots = _open_to_all(tmp_path / "token.json")
    private_files.write_private(roots, "x")
    for path, owner in (
        (theirs, 4321),
        (tmp_path / "new.json", 1234),
        (config, 1234),
        (roots, 1234),
    ):
        assert path.stat().st_uid == owner
        assert _is_private(path)


@posix
@pytest.mark.skipif(private_files._is_root(), reason="root may do anything")
def test_another_owners_file_is_written_in_place(tmp_path, monkeypatch):
    """Replacing it would take it from its owner."""
    path = tmp_path / "config.ini"
    path.write_text("old")
    inode = path.stat().st_ino
    monkeypatch.setattr(private_files, "_create_private", lambda t, p: t.touch())
    private_files.write_private(path, "new")
    assert path.read_text() == "new" and path.stat().st_ino == inode
