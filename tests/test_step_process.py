"""Video processing runs in a child process, so it cannot freeze the service.

The steps here come from a plugin folder, because the child is a real process
that knows only what it loads itself.
"""

import asyncio
import json
import logging
import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest
import uvicorn

from video_grouper.inference import detection_progress
from video_grouper.integrations.entitlements import EntitlementUnavailable
from video_grouper.pipeline import step_process
from video_grouper.pipeline.base import StepContext, StepSpec
from video_grouper.pipeline.manifest import PipelineManifest
from video_grouper.pipeline.runner import PipelineRunner
from video_grouper.pipeline.step_process import (
    StepProcess,
    StepProcessDied,
    StepProcessError,
)
from video_grouper.plugins.community_loader import CommunityPluginLoader
from video_grouper.utils.config import Config, StorageConfig, TTTConfig

PLUGIN = '''
import ctypes, logging, os, sys, time
from pydantic import BaseModel
from video_grouper.pipeline import register_step
from video_grouper.pipeline.base import PipelineStep


class Cfg(BaseModel):
    do: str
    seconds: float = 0


def hold_interpreter(seconds):
    """Block without releasing Python's lock, as opening a model does."""
    # PyDLL, unlike CDLL, keeps the lock for the length of the call.
    if sys.platform == "win32":
        ctypes.PyDLL("kernel32").Sleep(int(seconds * 1000))
    else:
        ctypes.PyDLL(None).usleep(int(seconds * 1e6))


class Step(PipelineStep):
    name = "child_test"
    config_model = Cfg

    async def run(self, manifest, ctx):
        (ctx.group_dir / "child.pid").write_text(str(os.getpid()))
        return await getattr(self, self.config.do)(manifest, ctx)

    async def hold(self, manifest, ctx):
        (ctx.group_dir / "holding").touch()
        hold_interpreter(self.config.seconds)
        with open(manifest.get("output_path"), "w") as f:
            f.write("video")
        return True

    async def keep(self, manifest, ctx):
        ctx.model_payloads["selector"] = b"kept in memory"
        manifest.put("made", "by the child")
        logging.getLogger("child.step").warning("hello %s", "from the child")
        return True

    async def ask(self, manifest, ctx):
        assert ctx.model_payloads["selector"] == b"kept in memory"
        assert ctx.entitlements.available and ctx.entitlements.licensee() == "me"
        from video_grouper.integrations.entitlements import EntitlementUnavailable
        try:
            ctx.entitlements.license_model("m", channel="beta")
        except EntitlementUnavailable as exc:
            assert str(exc) == "not today"
        assert await ctx.recordings.phases(str(ctx.group_dir), {"ok": True}) is True
        assert await ctx.notify("title", "text") is True
        return True

    async def track(self, manifest, ctx):
        import asyncio
        from video_grouper.inference.detection_progress import DetectionProgress
        with DetectionProgress("game") as run:
            run.update(50, 200)
            await ctx.notify("tracking", "")
        return True

    async def corrupt(self, manifest, ctx):
        import av
        raise av.error.InvalidDataError(1, "bad picture")

    async def film(self, manifest, ctx):
        """Pictures one after the other, then a graphics driver that never returns."""
        from video_grouper.pipeline import standstill
        from video_grouper.utils import intel_video
        with open(ctx.group_dir / "runs", "a") as f:
            f.write(f"{intel_video.chip_allowed} ")
        with standstill.watched():
            for _ in range(20):
                time.sleep(0.3)
                standstill.moved()
            if intel_video.chip_allowed or self.config.seconds:
                hold_interpreter(600)
        time.sleep(6)  # not watched: may take as long as it likes
        with open(manifest.get("output_path"), "w") as f:
            f.write("video")
        return True

    async def crash(self, manifest, ctx):
        os._exit(7)


register_step("child_test", Step, Cfg)
'''


@pytest.fixture
def storage(tmp_path):
    plugin = tmp_path / "plugins" / "community" / "child_test"
    plugin.mkdir(parents=True)
    (plugin / "__init__.py").write_text(PLUGIN, encoding="utf-8")
    CommunityPluginLoader(plugin.parent).load_plugins()
    yield tmp_path
    from video_grouper.pipeline import _STEP_REGISTRY

    _STEP_REGISTRY.pop("child_test", None)
    sys.modules.pop("vg_community_child_test", None)


@pytest.fixture
def group(storage):
    group = storage / "2026.07.11-10.56.44"
    group.mkdir()
    (group / "game-raw.mp4").write_bytes(b"source")
    (group / "state.json").write_text(json.dumps({"status": "trimmed"}))
    return group


def _process(storage):
    return StepProcess({"community": str(storage / "plugins" / "community")})


def _manifest(group):
    return PipelineManifest.load_or_init(
        group, str(group / "game-raw.mp4"), str(group / "game.mp4")
    )


def _spec(do, seconds=0.0):
    return StepSpec("s", "child_test", {"do": do, "seconds": seconds})


def _gone(pid):
    try:
        return psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    except (psutil.NoSuchProcess, FileNotFoundError):  # /proc/<pid> just went
        return True


async def _until(condition, seconds=30):
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        await asyncio.sleep(0.05)


class _Poller(threading.Thread):
    """Ask for the status page over and over; keep the longest wait."""

    def __init__(self, url):
        super().__init__(daemon=True)
        self.url, self.waits, self.stop = url, [], threading.Event()

    def run(self):
        while not self.stop.is_set():
            started = time.monotonic()
            with urllib.request.urlopen(self.url, timeout=60) as answer:
                answer.read()
            self.waits.append(time.monotonic() - started)
            self.stop.wait(0.1)


@pytest.mark.asyncio
async def test_the_status_page_answers_while_a_step_holds_the_interpreter(
    storage, group
):
    """The whole path: the queue's processor, a step that lets no other Python
    thread run for five seconds, and the real page served from this loop."""
    from video_grouper.task_processors.pipeline_processor import PipelineProcessor
    from video_grouper.task_processors.tasks.pipeline import PipelineTask
    from video_grouper.web.auth_server import create_app

    config = Config(
        storage=StorageConfig(path=str(storage)), ttt=TTTConfig(enabled=False)
    )
    config.pipeline.community_plugins_enabled = True
    config.pipeline.enabled = True
    config.pipeline.steps = ["s"]
    config.pipeline.step_specs = {"s": _spec("hold", 5)}
    config.youtube.enabled = False
    processor = PipelineProcessor(
        str(storage), config, runtime="service", separate_process=True
    )
    server = uvicorn.Server(
        uvicorn.Config(
            create_app(config.ttt, str(storage)), port=0, log_config=None, lifespan="on"
        )
    )
    serving = asyncio.create_task(server.serve())
    await _until(lambda: server.started)
    port = server.servers[0].sockets[0].getsockname()[1]
    poller = _Poller(f"http://127.0.0.1:{port}/")
    poller.start()
    try:
        await processor.process_item(
            PipelineTask(
                group_dir=group,
                input_path=str(group / "game-raw.mp4"),
                output_path=str(group / "game.mp4"),
            )
        )
    finally:
        poller.stop.set()
        await asyncio.to_thread(poller.join)
        server.should_exit = True
        await serving

    assert json.loads((group / "state.json").read_text())["status"] == (
        "pipeline_complete"
    )
    assert len(poller.waits) > 20
    assert max(poller.waits) < 2
    pid = int((group / "child.pid").read_text())
    assert pid != os.getpid()
    await _until(lambda: _gone(pid))


@pytest.mark.asyncio
async def test_everything_a_step_uses_still_works(storage, group, caplog):
    said, phases, shown = [], [], []

    class Account:
        available = True

        def licensee(self):
            return "me"

        def license_model(self, model_key, channel=None):
            raise EntitlementUnavailable("not today")

    async def report(group_dir, payload):
        phases.append(payload)
        return True

    async def notify(title, message):
        said.append(title)
        shown.append(detection_progress.read("game"))
        return True

    ctx = StepContext(
        group_dir=group,
        team_name=None,
        storage_path=storage,
        entitlements=Account(),
        recordings=SimpleNamespace(phases=report),
        notify=notify,
    )
    manifest = _manifest(group)
    async with _process(storage) as process:
        with caplog.at_level(logging.INFO):
            assert await process.run_step(_spec("keep"), manifest, ctx)
        assert manifest.get("made") == "by the child"
        assert ("child.step", logging.WARNING, "hello from the child") in (
            caplog.record_tuples
        )
        assert await process.run_step(_spec("ask"), manifest, ctx)
        assert (said, phases) == (["title"], [{"ok": True}])

        # Percent done is read here, where the page is served, and only while
        # the step runs.
        assert await process.run_step(_spec("track"), manifest, ctx)
        assert shown[-1].percent == 25
        assert detection_progress.read("game") is None

        with pytest.raises(StepProcessError, match="bad picture") as caught:
            await process.run_step(_spec("corrupt"), manifest, ctx)
        assert caught.value.error_kind == "decode_corruption"

        with pytest.raises(StepProcessDied, match="exit code 7"):
            await process.run_step(_spec("crash"), manifest, ctx)
        # A crash costs that step, not the rest: the next one gets a new child.
        assert await process.run_step(_spec("keep"), manifest, ctx)


@pytest.mark.asyncio
async def test_a_damaged_recording_is_still_recognised_for_repair(storage, group):
    async with _process(storage) as process:
        result = await PipelineRunner([_spec("corrupt")], step_process=process).run(
            str(group / "game-raw.mp4"),
            str(group / "game.mp4"),
            StepContext(group_dir=group, team_name=None, storage_path=storage),
        )
    assert (result.status, result.error_kind) == ("failed", "decode_corruption")
    assert "bad picture" in result.error


@pytest.fixture
def short_limit(monkeypatch):
    monkeypatch.setattr(step_process, "STANDSTILL_SECONDS", 4.0)
    monkeypatch.setattr(step_process, "STANDSTILL_CHECK_SECONDS", 1.0)


def _film_game(storage, folder, seconds=0.0):
    """The queue's processor, and a game whose film stands still on the chip."""
    from video_grouper.task_processors.pipeline_processor import PipelineProcessor
    from video_grouper.task_processors.tasks.pipeline import PipelineTask

    config = Config(
        storage=StorageConfig(path=str(storage)), ttt=TTTConfig(enabled=False)
    )
    config.pipeline.community_plugins_enabled = True
    config.pipeline.enabled = True
    config.pipeline.steps = ["s"]
    config.pipeline.step_specs = {"s": _spec("film", seconds)}
    config.youtube.enabled = False
    return PipelineProcessor(
        str(storage), config, runtime="service", separate_process=True
    ), PipelineTask(
        group_dir=folder,
        input_path=str(folder / "game-raw.mp4"),
        output_path=str(folder / "game.mp4"),
    )


def _status(folder):
    return json.loads((folder / "state.json").read_text())["status"]


@pytest.mark.asyncio
async def test_a_film_that_stands_still_is_made_again_without_the_graphics_chip(
    storage, group, short_limit, caplog
):
    processor, game = _film_game(storage, group)
    await asyncio.wait_for(processor.process_item(game), 240)
    assert _status(group) == "pipeline_complete"
    assert (group / "runs").read_text() == "True False "
    assert "no progress for 4 seconds" in caplog.text


@pytest.mark.asyncio
async def test_a_film_that_never_moves_fails_and_lets_the_next_game_through(
    storage, group, short_limit
):
    processor, game = _film_game(storage, group, seconds=1)
    await asyncio.wait_for(processor.process_item(game), 240)
    assert _status(group) == "pipeline_failed"
    assert (group / "runs").read_text() == "True False "

    second = storage / "2026.07.12-10.00.00"
    second.mkdir()
    (second / "game-raw.mp4").write_bytes(b"source")
    (second / "state.json").write_text(json.dumps({"status": "trimmed"}))
    processor, game = _film_game(storage, second)
    await asyncio.wait_for(processor.process_item(game), 240)
    assert _status(second) == "pipeline_complete"


@pytest.mark.asyncio
async def test_stopping_ends_a_step_that_holds_the_interpreter(storage, group):
    ctx = StepContext(group_dir=group, team_name=None, storage_path=storage)

    async def work():
        async with _process(storage) as process:
            await process.run_step(_spec("hold", 60), _manifest(group), ctx)

    task = asyncio.create_task(work())
    await _until((group / "holding").exists)
    pid = int((group / "child.pid").read_text())
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await _until(lambda: _gone(pid), 5)


def test_the_child_ends_when_the_service_is_killed(storage, group):
    """Also while the child cannot notice it: it is holding the interpreter. A Mac
    cannot do that for us: there it ends as soon as the child can notice."""
    held = 3 if sys.platform == "darwin" else 60
    code = f"""
import asyncio, sys
sys.path.insert(0, {str(Path(__file__).parents[1])!r})
from pathlib import Path
from tests.test_step_process import _manifest, _process, _spec
from video_grouper.pipeline.base import StepContext
storage, group = Path({str(storage)!r}), Path({str(group)!r})
ctx = StepContext(group_dir=group, team_name=None, storage_path=storage)
async def main():
    async with _process(storage) as process:
        await process.run_step(_spec("hold", {held}), _manifest(group), ctx)
asyncio.run(main())
"""
    python = getattr(sys, "_base_executable", sys.executable)
    env = {**os.environ, "__PYVENV_LAUNCHER__": sys.executable}
    if sys.platform != "win32":
        python = sys.executable
    service = subprocess.Popen([python, "-c", code], env=env)
    deadline = time.monotonic() + 60
    while not (group / "holding").exists():
        assert service.poll() is None and time.monotonic() < deadline
        time.sleep(0.05)
    pid = int((group / "child.pid").read_text())
    assert not _gone(pid)
    service.kill()
    service.wait()
    while not _gone(pid):
        assert time.monotonic() < deadline, "the child outlived the service"
        time.sleep(0.05)


@pytest.mark.asyncio
async def test_the_game_start_detector_runs_in_a_child_too(tmp_path):
    """No model and no video: the detector's own error comes back."""
    from video_grouper.task_processors import phase_game_start

    group = tmp_path / "group"
    group.mkdir()
    (group / "field_polygon.json").write_text(
        json.dumps({"polygon": [[0, 0], [9, 0], [9, 9]]})
    )
    with pytest.raises(StepProcessError):
        await phase_game_start._run_detector(str(group), str(group / "none.mp4"))


def test_the_service_starts_the_child_before_anything_else(monkeypatch):
    if sys.platform != "win32":
        pytest.skip("the Windows service")
    from video_grouper.pipeline import step_process
    from video_grouper.service import main as service

    seen = []
    monkeypatch.setattr(step_process, "command", lambda argv: seen.append(argv) or 0)
    argv = [step_process.WORKER_ARG, "12"]
    monkeypatch.setattr(sys, "argv", ["SoccerCamService.exe", *argv])
    with pytest.raises(SystemExit):
        service.main()
    assert seen == [argv]
    # The installed program is started again by its own name.
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert step_process._command(12)[0] == [sys.executable, *argv]


def test_the_child_uses_the_runtime_the_service_chose(monkeypatch, tmp_path):
    from video_grouper.inference import runtime_select

    used = []
    monkeypatch.setattr(runtime_select, "_selection", None)
    monkeypatch.setattr(runtime_select, "_use_directml", used.append)
    choice = runtime_select.Selection("directml", "no NVIDIA card", str(tmp_path))
    runtime_select.adopt(choice)
    assert runtime_select.select_onnx_runtime() is choice
    assert used == [tmp_path]
