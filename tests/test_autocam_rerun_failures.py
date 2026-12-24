"""An AutoCam run that can't happen fails at once, with words the coach can act on.

Team Tech Tools can ask any install to re-run a game with AutoCam. Before, an
install with AutoCam not set up handed the step to the tray anyway, where it
failed with only a log line, and an install with no tray running waited forever.
A preset swap also dropped the install's own AutoCam path, so even a licensed
install's re-run had no executable.
"""

import json
import os
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

import video_grouper.pipeline.register_steps  # noqa: F401
from video_grouper.pipeline.base import StepContext, StepSpec
from video_grouper.pipeline.config import PipelineConfig
from video_grouper.pipeline.manifest import PipelineManifest
from video_grouper.pipeline.reprocess import ReprocessRequest, apply_overrides
from video_grouper.pipeline.runner import (
    RUNTIME_MISSING_TIMEOUT_SECONDS,
    PipelineRunner,
)
from video_grouper.pipeline.steps.autocam import (
    AUTOCAM_NO_TRAY,
    AUTOCAM_NOT_FOUND,
    AUTOCAM_NOT_SET_UP,
)
from video_grouper.utils.config import Config, StorageConfig
from video_grouper.utils.tray_presence import tray_is_running, tray_runs_pipeline


class _Reports:
    """Collects what the runner reports to Team Tech Tools."""

    def __init__(self):
        self.steps = []

    async def progress(self, group_dir, report):
        self.steps.append((report.step_id, report.status, report.error))


def _autocam(executable: str | None = None) -> list[StepSpec]:
    config = {"executable": executable} if executable else {}
    return [StepSpec(step_id="autocam", type="autocam", config=config)]


async def _run(tmp_path, specs, reports=None, tray=None):
    runner = PipelineRunner(
        specs,
        runtime="service",
        recordings=reports,
        runtime_running=(lambda runtime: tray) if tray is not None else None,
    )
    return await runner.run(
        str(tmp_path / "game.mp4"),
        str(tmp_path / "out.mp4"),
        StepContext(group_dir=tmp_path, team_name=None, storage_path=tmp_path),
    )


@pytest.mark.asyncio
async def test_autocam_not_set_up_fails_at_once_with_the_reason(tmp_path):
    reports = _Reports()

    result = await _run(tmp_path, _autocam(), reports)

    assert result.status == "failed" and result.error == AUTOCAM_NOT_SET_UP
    assert reports.steps == [("autocam", "failed", AUTOCAM_NOT_SET_UP)]
    manifest = PipelineManifest.load_or_init(tmp_path, "", "")
    assert manifest.status_of("autocam") == "failed"


@pytest.mark.asyncio
async def test_autocam_missing_from_its_configured_path_fails_at_once(tmp_path):
    missing = str(tmp_path / "Autocam" / "GUI.exe")

    result = await _run(tmp_path, _autocam(missing))

    assert result.status == "failed"
    assert result.error == AUTOCAM_NOT_FOUND.format(path=missing)


@pytest.fixture
def autocam_exe(tmp_path):
    exe = tmp_path / "GUI.exe"
    exe.write_bytes(b"")
    return str(exe)


def _missing_since(tmp_path, seconds_ago: float):
    """Backdate when the tray was first found missing."""
    path = tmp_path / "pipeline_state.json"
    data = json.loads(path.read_text())
    for rec in data["steps"]:
        if rec["step_id"] == "autocam":
            rec["runtime_missing_since"] = (
                datetime.now(UTC) - timedelta(seconds=seconds_ago)
            ).isoformat()
    path.write_text(json.dumps(data))


@pytest.mark.asyncio
async def test_with_no_tray_running_the_handoff_fails_after_the_timeout(
    tmp_path, autocam_exe
):
    reports = _Reports()

    first = await _run(tmp_path, _autocam(autocam_exe), reports, tray=False)
    assert first.status == "awaiting"

    _missing_since(tmp_path, RUNTIME_MISSING_TIMEOUT_SECONDS + 1)
    later = await _run(tmp_path, _autocam(autocam_exe), reports, tray=False)

    assert later.status == "failed" and later.error == AUTOCAM_NO_TRAY
    assert reports.steps[-1] == ("autocam", "failed", AUTOCAM_NO_TRAY)


@pytest.mark.asyncio
async def test_a_running_tray_is_waited_for_however_long_its_queue(
    tmp_path, autocam_exe
):
    await _run(tmp_path, _autocam(autocam_exe), tray=False)
    _missing_since(tmp_path, RUNTIME_MISSING_TIMEOUT_SECONDS + 1)

    # The tray is back: the clock resets, and a later absence starts it again.
    assert (await _run(tmp_path, _autocam(autocam_exe), tray=True)).status == (
        "awaiting"
    )
    assert (await _run(tmp_path, _autocam(autocam_exe), tray=False)).status == (
        "awaiting"
    )


@pytest.mark.asyncio
async def test_when_the_tray_cannot_be_checked_the_handoff_waits(tmp_path, autocam_exe):
    await _run(tmp_path, _autocam(autocam_exe))
    _missing_since(tmp_path, RUNTIME_MISSING_TIMEOUT_SECONDS * 10)

    assert (await _run(tmp_path, _autocam(autocam_exe))).status == "awaiting"


def test_an_autocam_preset_swap_takes_the_install_s_autocam_settings():
    specs, _ = apply_overrides(
        [StepSpec(step_id="render", type="render", config={})],
        ReprocessRequest(config_preset="autocam"),
        step_defaults={"autocam": {"executable": r"C:\Autocam\GUI.exe"}},
    )

    assert [(s.type, s.config.get("executable")) for s in specs] == [
        ("autocam", r"C:\Autocam\GUI.exe")
    ]


def test_tray_presence_follows_the_lock_file(tmp_path):
    lock = tmp_path / "tray_agent.lock"
    assert tray_is_running(lock) is False  # no tray has run, or it exited cleanly

    lock.write_text(f"{os.getpid()}\n")
    assert tray_is_running(lock) is True

    # The PID now belongs to a process that started after the file was written:
    # a reused PID, not the tray.
    old = time.time() - 3600
    os.utime(lock, (old, old))
    assert tray_is_running(lock) is False

    lock.write_text("not a pid\n")
    assert tray_is_running(lock) is False


@pytest.mark.skipif(os.name != "nt", reason="Windows locks keep others from reading")
@pytest.mark.parametrize("before", ["", "123\n"], ids=["new", "left-behind"])
def test_the_lock_a_tray_holds_reads_as_running(tmp_path, before):
    """Held by another process, as the tray does it, then killed."""
    import subprocess
    import sys

    lock = tmp_path / "tray_agent.lock"
    lock.write_text(before)
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import msvcrt, os, sys, time\n"
            "f = open(sys.argv[1], 'a+')\n"
            "msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)\n"
            "f.seek(0); f.truncate(); f.write(f'{os.getpid()}\\n'); f.flush()\n"
            "print('held', flush=True); time.sleep(60)",
            str(lock),
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout.readline().strip() == "held"
        assert tray_is_running(lock) is True
    finally:
        holder.kill()
        holder.wait()
        holder.stdout.close()
    # A venv's python.exe starts the real one, which ends just after it.
    deadline = time.monotonic() + 10
    while tray_is_running(lock) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert tray_is_running(lock) is False


def test_a_dead_tray_s_lock_file_reads_as_not_running(tmp_path):
    import subprocess
    import sys

    done = subprocess.run(
        [sys.executable, "-c", "import os; print(os.getpid())"],
        capture_output=True,
        text=True,
        check=True,
    )
    lock = Path(tmp_path / "tray_agent.lock")
    lock.write_text(done.stdout)

    assert tray_is_running(lock) is False


def _tray_runs_pipeline(steps: list[str], autocam_executable: str | None) -> bool:
    config = Config(
        storage=StorageConfig(path="."),
        pipeline=PipelineConfig(
            enabled=True,
            steps=steps,
            step_specs={s: {"step_id": s, "type": s, "config": {}} for s in steps},
        ),
    )
    config.autocam.executable = autocam_executable
    return tray_runs_pipeline(config)


def test_with_autocam_set_up_the_tray_takes_handoffs_under_a_built_in_pipeline():
    """Otherwise the tray started no pipeline processor, and a TTT AutoCam
    re-run on a licensed install waited forever."""
    assert _tray_runs_pipeline(["render"], r"C:\Autocam\GUI.exe") is True
    assert _tray_runs_pipeline(["render"], None) is False
    assert _tray_runs_pipeline(["autocam"], None) is True
