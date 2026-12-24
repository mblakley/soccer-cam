"""The updater: the one part with administrator rights (update/updater.py)."""

import ast
import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

from video_grouper.update import updater
from video_grouper.update.update_manager import UpdateError, UpdateManager

GOOD = b"MZ the released installer"
DIGEST = "sha256:" + hashlib.sha256(GOOD).hexdigest()


@pytest.fixture(autouse=True)
def mock_file_system():
    """The real file system: these tests check files."""
    yield None


class Release:
    """What the releases page answers, and what was run."""

    def __init__(self):
        self.version = "0.3.7"
        self.digest: str | None = DIGEST
        self.served = GOOD
        self.offline = False
        self.downloads = 0
        self.ran: list[tuple[str, bytes]] = []


@pytest.fixture
def release(monkeypatch, tmp_path):
    release = Release()
    where = tmp_path / "update"
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(updater, "folder", lambda: where)

    async def check(self):
        if release.offline:
            raise UpdateError("offline")
        if release.version == self.current_version:
            return False, None
        asset = {"name": "SoccerCamSetup.exe", "digest": release.digest}
        return True, {"version": release.version, "assets": [asset]}

    async def download(self, _info):
        release.downloads += 1
        Path(self.installer_path()).write_bytes(release.served)
        return True

    def spawn(self, path=None):
        release.ran.append((path, Path(path).read_bytes()))
        return 1

    monkeypatch.setattr(UpdateManager, "check_for_updates", check)
    monkeypatch.setattr(UpdateManager, "download_update", download)
    monkeypatch.setattr(UpdateManager, "spawn_installer", spawn)
    return release


def test_the_first_run_downloads_and_the_second_installs(release):
    first = updater.run("0.3.6")
    assert (first["outcome"], first["staged"]) == (updater.STAGED, "0.3.7")
    assert release.ran == [] and updater.is_staged("0.3.7")

    second = updater.run("0.3.6")
    assert second["outcome"] == updater.INSTALLING
    assert release.downloads == 1
    assert release.ran == [(str(updater.folder() / "SoccerCamSetup.exe"), GOOD)]
    assert not updater.is_staged("0.3.7")


def test_an_installer_that_does_not_match_is_never_kept(release):
    release.served = b"MZ something else"
    result = updater.run("0.3.6")
    assert (result["outcome"], result["error"]) == (updater.FAILED, "digest_mismatch")
    assert not (updater.folder() / "SoccerCamSetup.exe").exists()
    assert release.ran == []


def test_a_release_without_a_checksum_is_refused(release):
    release.digest = None
    assert updater.run("0.3.6")["outcome"] == updater.FAILED
    assert release.downloads == 0 and release.ran == []


def test_the_installer_is_checked_again_before_it_runs(release):
    updater.run("0.3.6")
    (updater.folder() / "SoccerCamSetup.exe").write_bytes(b"MZ swapped")
    assert updater.run("0.3.6")["outcome"] == updater.STAGED  # downloaded again
    assert release.ran == [] and release.downloads == 2


def test_a_newer_release_replaces_the_one_downloaded(release):
    updater.run("0.3.6")
    release.version = "0.3.8"
    release.served = b"MZ newer"
    release.digest = "sha256:" + hashlib.sha256(release.served).hexdigest()
    assert updater.run("0.3.6")["staged"] == "0.3.8"
    assert release.ran == []


def test_offline_keeps_what_was_downloaded(release):
    updater.run("0.3.6")
    release.offline = True
    result = updater.run("0.3.6")
    assert (result["outcome"], result["error"]) == (updater.FAILED, "offline")
    assert updater.is_staged("0.3.7")


def test_what_was_installed_is_cleared_away(release):
    updater.run("0.3.6")
    assert updater.run("0.3.7")["outcome"] == updater.CURRENT
    assert not (updater.folder() / "SoccerCamSetup.exe").exists()


def test_a_failed_start_leaves_the_update_ready(release, monkeypatch):
    updater.run("0.3.6")

    def refuse(self, path=None):
        raise UpdateError("spawn_failed")

    monkeypatch.setattr(UpdateManager, "spawn_installer", refuse)
    assert updater.run("0.3.6")["outcome"] == updater.FAILED
    assert updater.is_staged("0.3.7")


def test_only_the_installed_app_can_do_this(monkeypatch):
    monkeypatch.delattr(sys, "frozen", raising=False)
    with pytest.raises(UpdateError):
        updater.run("0.3.6")


def test_the_updater_reads_nothing_the_service_can_write():
    """config.ini, the storage folder and ServiceState are the service's to write."""
    tree = ast.parse(Path(updater.__file__).read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            imported.add(node.module)
        elif isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
    assert {m for m in imported if m.startswith("video_grouper")} == {
        "video_grouper.update.update_manager"
    }


def test_the_installer_runs_from_the_updaters_folder(tmp_path, monkeypatch):
    """With C:\\Windows\\Temp, where any user can put files, it could load theirs."""
    called = {}

    class Popen:
        pid = 1

        def __init__(self, command, **options):
            called.update(options, command=command)

    monkeypatch.setattr("video_grouper.update.update_manager.subprocess.Popen", Popen)
    installer = tmp_path / "SoccerCamSetup.exe"
    installer.write_bytes(GOOD)
    UpdateManager("0.3.6", "x/y", folder=str(tmp_path)).spawn_installer(str(installer))
    assert called["command"] == [str(installer), "/S"]
    assert called["cwd"] == str(tmp_path)
    assert called["env"]["TEMP"] == called["env"]["TMP"] == str(tmp_path)
    assert {k: v for k, v in called["env"].items() if k not in ("TEMP", "TMP")} == {
        k: v for k, v in os.environ.items() if k not in ("TEMP", "TMP")
    }


# ---- The service's side ----


@pytest.mark.asyncio
async def test_the_result_must_be_of_this_run(tmp_path, monkeypatch):
    monkeypatch.setattr(updater, "folder", lambda: tmp_path)
    monkeypatch.setattr(updater, "_start", lambda: None)
    running = iter([True, False, False])
    monkeypatch.setattr(updater, "_is_running", lambda: next(running))
    (tmp_path / updater.RESULT_FILE).write_text(json.dumps({"finished_at": 1}))
    with pytest.raises(UpdateError, match="left no result"):
        await updater.request(poll_seconds=0)

    monkeypatch.setattr(
        updater,
        "_start",
        lambda: updater._write(tmp_path, {"outcome": updater.CURRENT}),
    )
    assert (await updater.request(poll_seconds=0))["outcome"] == updater.CURRENT


@pytest.mark.skipif(sys.platform != "win32", reason="Windows services")
@pytest.mark.asyncio
async def test_a_missing_updater_says_what_to_do(monkeypatch):
    monkeypatch.setattr(updater, "SERVICE_NAME", "SoccerCamNoSuchService")
    with pytest.raises(UpdateError, match="Run the Soccer-Cam installer again"):
        await updater.request()
