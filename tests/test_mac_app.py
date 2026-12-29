"""The Mac app: the service it keeps running, opening at login, and its folders."""

import asyncio
import os
import plistlib
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

from video_grouper.mac import main as mac
from video_grouper.mac import service

if sys.platform == "win32":
    pytest.skip("the Mac app's service is a POSIX child", allow_module_level=True)

# Ends when its input is closed, like the real service, and notes each start.
_CHILD = """
import sys
open(sys.argv[1], "a").write("started\\n")
{first}
sys.stdin.read()
"""


def _service(tmp_path: Path, first: str = "") -> service.Service:
    command = [sys.executable, "-c", _CHILD.format(first=first), str(tmp_path / "n")]
    return service.Service(command, tmp_path / "out.log")


def _starts(tmp_path: Path, wanted: int) -> int:
    """How often the child was started, once that is *wanted* or 20 s have gone."""
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        notes = tmp_path / "n"
        starts = len(notes.read_text().splitlines()) if notes.exists() else 0
        if starts >= wanted:
            break
        time.sleep(0.05)
    return starts


def test_the_service_is_started_again_when_it_ends(tmp_path, monkeypatch):
    monkeypatch.setattr(service, "WAIT_SECONDS", 0.01)
    once = "import os\nif len(open(sys.argv[1]).readlines()) == 1: os._exit(0)"
    running = _service(tmp_path, once)
    running.start()
    assert _starts(tmp_path, 2) == 2
    running.stop()
    assert running._process.returncode == 0
    assert (tmp_path / "out.previous.log").exists()


def test_the_service_is_tried_again_when_it_could_not_start(tmp_path, monkeypatch):
    monkeypatch.setattr(service, "WAIT_SECONDS", 0.05)
    real, tries = subprocess.Popen, []

    def popen(*args, **kwargs):
        tries.append(args)
        if len(tries) < 3:
            raise OSError("No space left on device")
        return real(*args, **kwargs)

    monkeypatch.setattr(service.subprocess, "Popen", popen)
    running = _service(tmp_path)
    running.start()
    assert _starts(tmp_path, 1) == 1
    running.stop()


def test_restart_and_stop_let_the_service_end_by_itself(tmp_path):
    running = _service(tmp_path)
    running.start()
    assert _starts(tmp_path, 1) == 1
    first = running._process
    running.restart()
    assert first.returncode == 0  # not killed
    assert _starts(tmp_path, 2) == 2
    running.stop()
    assert running._process.returncode == 0
    assert not running._thread.is_alive()


def test_a_service_that_does_not_end_is_killed(tmp_path, monkeypatch):
    monkeypatch.setattr(service, "END_SECONDS", 0.2)
    running = _service(tmp_path, "import time; time.sleep(600)")
    running.start()
    assert _starts(tmp_path, 1) == 1
    running._end()
    assert running._process.returncode is not None
    running._stopping.set()
    running._start_now.set()


def test_starting_the_service_leaves_the_import_path_alone():
    """With the app's own folder first in it, OpenCV's loader found itself instead of
    its compiled module, and the service had no ball-tracking steps."""
    script = (
        "import sys; before = list(sys.path); import video_grouper.__main__; "
        "sys.exit(sys.path != before)"
    )
    assert subprocess.run([sys.executable, "-c", script]).returncode == 0


@pytest.mark.parametrize("by_itself", [True, False])
def test_the_service_ends_cleanly_by_itself_and_with_the_app(by_itself):
    """Waiting for the app in ``sys.stdin`` made Python abort at every restart."""
    script = (
        "import sys, threading, time; from video_grouper.mac import service; "
        "gone = threading.Event(); "
        "threading.Thread(target=service._when_app_ends, args=(gone.set,), "
        "daemon=True).start(); time.sleep(0.2); print('up', flush=True); "
        + ("" if by_itself else "gone.wait(20) or sys.exit(3)")
    )
    child = subprocess.Popen(
        [sys.executable, "-c", script], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    )
    with child:
        assert child.stdout.readline() == b"up\n"
        if by_itself:
            child.stdout.read()
            child.wait(20)
        else:
            child.stdin.close()
            child.wait(20)
        assert child.returncode == 0


@pytest.mark.asyncio
async def test_the_mac_stays_awake_only_while_there_is_work(monkeypatch):
    started = []

    class Awake:
        def __init__(self, command):
            started.append(command)
            self.ended = False

        def terminate(self):
            self.ended = True

        def wait(self):
            pass

    class App:
        work = iter([False, True, True, False, True])
        seen = 0

        async def has_work(self):
            self.seen += 1
            try:
                return next(self.work)
            except StopIteration:
                raise asyncio.CancelledError from None

    monkeypatch.setattr(service.subprocess, "Popen", Awake)
    monkeypatch.setattr(service, "AWAKE_CHECK_SECONDS", 0)
    with pytest.raises(asyncio.CancelledError):
        await service._keep_awake(App())
    assert len(started) == 2
    assert started[0][-1] == str(os.getpid())


def test_open_at_login_is_on_until_the_person_turns_it_off(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(
        "video_grouper.utils.paths.get_shared_data_path", lambda: tmp_path
    )
    app = Path("/Applications/Soccer-Cam.app")
    monkeypatch.setattr(mac, "app_path", lambda: app)

    mac._login_as_wanted()
    agent = plistlib.loads(mac._login_file().read_bytes())
    assert agent["RunAtLoad"] is True
    assert str(app) in agent["ProgramArguments"]
    assert agent["ProgramArguments"][-1] == mac.AT_LOGIN_ARG

    mac.open_at_login(False)
    mac._login_as_wanted()
    assert not mac.opens_at_login()


def test_the_app_starts_when_it_cannot_be_set_to_open_at_login(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(
        "video_grouper.utils.paths.get_shared_data_path", lambda: tmp_path
    )
    monkeypatch.setattr(mac, "app_path", lambda: Path("/Applications/Soccer-Cam.app"))
    (tmp_path / "Library").write_text("not a folder")
    mac._login_as_wanted()
    assert not mac.opens_at_login()


@pytest.mark.parametrize(
    ("app", "lasting"),
    [
        ("/Applications/Soccer-Cam.app", True),
        ("/Users/coach/Applications/Soccer-Cam.app", True),
        ("/Volumes/Soccer-Cam/Soccer-Cam.app", False),
        ("/private/var/folders/x/AppTranslocation/1/d/Soccer-Cam.app", False),
    ],
)
def test_the_app_does_not_run_from_the_disk_image(app, lasting):
    assert mac.in_a_lasting_place(Path(app)) is lasting


def test_only_the_menu_bar_programs_import_the_mac_s():
    """PyInstaller would add its PyQt6 to the Windows service, where PyQt6's
    libraries keep ONNX Runtime from loading."""
    root = Path(__file__).resolve().parents[1] / "video_grouper"
    users = [
        str(path.relative_to(root))
        for path in root.rglob("*.py")
        if path.parent.name not in ("mac", "tray")
        and re.search(r"mac\.main|mac import main", path.read_text(encoding="utf-8"))
    ]
    assert not users
