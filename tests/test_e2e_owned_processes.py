"""The e2e run stops only the processes it started, never look-alikes.

Real processes: a recorded parent that starts a child, and an unrelated process
with the very same command line, standing in for other work on the machine.
"""

import json
import subprocess
import sys
import time

import psutil
import pytest

from tests.e2e.owned_processes import OwnedProcesses


# Real processes and files: override conftest's autouse mocks.
@pytest.fixture(autouse=True)
def mock_ffmpeg():
    yield


@pytest.fixture(autouse=True)
def mock_file_system():
    yield


@pytest.fixture(autouse=True)
def mock_httpx():
    yield


SLEEP = "import time; time.sleep(60)"
# Starts a sleeping child, then sleeps (or exits) itself.
PARENT = (
    "import subprocess, sys, time;"
    f"subprocess.Popen([sys.executable, '-c', {SLEEP!r}]);"
    "time.sleep(float(sys.argv[1]))"
)


@pytest.fixture
def started():
    procs: list[subprocess.Popen] = []

    def start(*args: str) -> subprocess.Popen:
        proc = subprocess.Popen([sys.executable, "-c", *args])
        procs.append(proc)
        return proc

    yield start
    for proc in procs:
        try:
            for child in psutil.Process(proc.pid).children(recursive=True):
                child.kill()
        except psutil.Error:
            pass
        proc.kill()
        proc.wait()


def _sleeping_child_of(pid: int) -> psutil.Process:
    """The child PARENT starts. (On Windows a venv's python.exe is a launcher that
    runs the interpreter as its own child, so there are more processes between.)"""
    deadline = time.time() + 15
    while time.time() < deadline:
        for proc in psutil.Process(pid).children(recursive=True):
            try:
                if proc.cmdline()[-1:] == [SLEEP]:
                    return proc
            except psutil.Error:
                continue
        time.sleep(0.1)
    raise AssertionError("the child never started")


def _tree(pid: int) -> list[psutil.Process]:
    root = psutil.Process(pid)
    return [root, *root.children(recursive=True)]


def _gone(procs: list[psutil.Process]) -> bool:
    _, alive = psutil.wait_procs(procs, timeout=10)
    return not alive


def test_only_the_recorded_process_and_its_child_are_stopped(tmp_path, started):
    lookalike = started(SLEEP)
    parent = started(PARENT, "60")
    _sleeping_child_of(parent.pid)
    lookalike_tree = _tree(lookalike.pid)
    tree = _tree(parent.pid)
    owned = OwnedProcesses(tmp_path / "pids.json")
    owned.add(parent.pid)

    assert owned.stop_all() == len(tree)

    assert _gone(tree)
    assert all(p.is_running() for p in lookalike_tree), (
        "a process the run didn't start was stopped"
    )
    assert not (tmp_path / "pids.json").exists()


def test_a_child_whose_parent_has_exited_is_still_stopped(tmp_path, started):
    parent = started(PARENT, "3")
    owned = OwnedProcesses(tmp_path / "pids.json")
    owned.add(parent.pid)
    child = _sleeping_child_of(parent.pid)
    owned.add_descendants()  # what the runner does each time it checks progress
    parent.wait(timeout=15)
    assert child.is_running()  # orphaned: no longer in any recorded tree

    assert owned.stop_all() >= 1

    assert _gone([child])


def test_a_reused_pid_is_left_alone(tmp_path, started):
    """A record from an earlier run names a PID now held by something else."""
    other = started(SLEEP)
    other_tree = _tree(other.pid)
    created = psutil.Process(other.pid).create_time()
    record = tmp_path / "pids.json"
    record.write_text(json.dumps({str(other.pid): created - 100}))

    assert OwnedProcesses(record).stop_all() == 0
    assert all(p.is_running() for p in other_tree)


def test_a_record_without_creation_times_is_not_trusted(tmp_path, started):
    """Runs before this change wrote {name: pid}."""
    other = started(SLEEP)
    record = tmp_path / "pids.json"
    record.write_text(json.dumps({"video_grouper": other.pid}))

    assert OwnedProcesses(record).stop_all() == 0
    assert other.poll() is None
