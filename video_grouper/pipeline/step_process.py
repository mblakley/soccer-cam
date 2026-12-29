"""Run video processing in a process of its own.

Opening a model can keep Python's interpreter lock for minutes (over nine have
been measured), and running it on a thread does not help: every other thread of
that process waits, so the service's web page, camera polling and stop request
all stop answering. So the service runs its pipeline steps, the detector that finds
the start of a game, and the cutting of clips in a child process of lower priority,
and stays free itself.

The service keeps everything that decides or records: the order of steps, the
manifest, cancelling, recovery, step reports. The child runs one step at a time
and keeps what one step hands the next in memory (``StepContext.model_payloads``).
Over one pipe the child sends back its log records (only the service writes the
log file), how far ball detection is, and its questions to the account, the
recording reports and the notification channel, which all stay in the service so
one sign-in is used.

The child never outlives the service: the service ends it when it stops, and if
the service dies, Windows ends it with the service's job object, Linux with the
parent-death signal, and otherwise the closed pipe does.

The child is this program started again: the installed service executable with
:data:`WORKER_ARG` (handled first in ``service/main.py``), or
``python -m video_grouper.pipeline.step_process`` from source.
"""

import asyncio
import gc
import inspect
import itertools
import logging
import os
import pickle
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from multiprocessing import connection
from pathlib import Path
from typing import Any, Self

from video_grouper.inference import detection_progress, runtime_select
from video_grouper.pipeline import standstill
from video_grouper.pipeline.base import StepContext, StepSpec
from video_grouper.pipeline.manifest import PipelineManifest
from video_grouper.utils import intel_video

logger = logging.getLogger(__name__)

WORKER_ARG = "--processing-worker"
STRAY_TASK_SECONDS = 30
# Watched work (pipeline/standstill.py) says something about every second. The slowest
# computer makes a picture of the film in well under a second.
STANDSTILL_SECONDS = 300.0
STANDSTILL_CHECK_SECONDS = 5.0

# Ball detection's "running on the CPU" alerts already sent, so a child started
# for the next game does not send them again (ball_detect._alerted).
_alerted: set[tuple] = set()


class StepProcessError(RuntimeError):
    """A step failed in the child. ``str()`` is the step's own message."""

    def __init__(self, message: str, error_kind: str | None = None):
        super().__init__(message)
        self.error_kind = error_kind


class StepProcessDied(RuntimeError):
    """The child ended in the middle of a call."""


class StepStoodStill(RuntimeError):
    """The child stopped getting further with watched work and was ended."""


# ---------------------------------------------------------------------------
# Service side
# ---------------------------------------------------------------------------


def _command(handle: int) -> tuple[list[str], dict[str, str]]:
    """The child's command line and environment."""
    env = dict(os.environ)
    if getattr(sys, "frozen", False):
        return [sys.executable, WORKER_ARG, str(handle)], env
    python = sys.executable
    base = getattr(sys, "_base_executable", None)
    if sys.platform == "win32" and base and base != python:
        # A virtual environment's python.exe only starts the real one. Start the
        # real one directly, as multiprocessing does, so ending it ends the work.
        env["__PYVENV_LAUNCHER__"] = python
        python = base
    root = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [root, env.get("PYTHONPATH")]))
    # -P: the working directory is the storage folder, not a place for modules.
    module = "video_grouper.pipeline.step_process"
    return [python, "-P", "-m", module, WORKER_ARG, str(handle)], env


_job: Any = None


def _end_with_service(process: subprocess.Popen) -> None:
    """Windows: end ``process`` when this process ends, however it ends."""
    global _job
    if sys.platform != "win32":
        return
    try:
        import win32job

        if _job is None:
            job = win32job.CreateJobObject(None, "")
            limits = win32job.QueryInformationJobObject(
                job, win32job.JobObjectExtendedLimitInformation
            )
            limits["BasicLimitInformation"]["LimitFlags"] |= (
                win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            )
            win32job.SetInformationJobObject(
                job, win32job.JobObjectExtendedLimitInformation, limits
            )
            _job = job  # kept open for the life of this process
        win32job.AssignProcessToJobObject(_job, int(process._handle))  # type: ignore[attr-defined]
    except Exception as exc:  # noqa: BLE001 -- pywin32 is optional from source
        logger.warning("processing: the child is not tied to this process: %s", exc)


def _start_child() -> tuple[subprocess.Popen, Any]:
    ours, theirs = connection.Pipe(duplex=True)
    try:
        handle = theirs.fileno()
        command, env = _command(handle)
        options: dict[str, Any] = {}
        if sys.platform == "win32":
            os.set_handle_inheritable(handle, True)
            options["startupinfo"] = subprocess.STARTUPINFO(
                lpAttributeList={"handle_list": [handle]}
            )
            # Below normal, so a step using every core leaves room for the page.
            options["creationflags"] = (
                subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS
            )
        else:
            options["pass_fds"] = [handle]
        if getattr(sys, "frozen", False):  # a windowed program: no console
            options["stdout"] = options["stderr"] = subprocess.DEVNULL
        process = subprocess.Popen(
            command, stdin=subprocess.DEVNULL, env=env, **options
        )
    except BaseException:
        ours.close()
        raise
    finally:
        theirs.close()
    _end_with_service(process)
    return process, ours


def plugin_settings(config: Any, storage_path: str | Path) -> dict[str, Any]:
    """Which plugins the child must load to know the same steps as the service."""
    settings: dict[str, Any] = {}
    if config.pipeline.community_plugins_enabled:
        settings["community"] = str(Path(storage_path) / "plugins" / "community")
    if config.ttt.enabled:
        settings["account"] = {
            "storage_path": str(storage_path),
            "public_keys": list(config.ttt.trusted_signing_keys()),
        }
    return settings


class StepProcess:
    """The child process, started by the first call. Use as a context manager;
    leaving it ends the child, whatever it is doing."""

    def __init__(self, plugins: dict[str, Any] | None = None):
        self._plugins = plugins or {}
        self._process: subprocess.Popen | None = None
        self._conn: Any = None
        self._send_lock = threading.Lock()
        self._calls: dict[int, asyncio.Future] = {}
        self._ids = itertools.count(1)
        self._ports: dict[str, Any] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self._answering: set[asyncio.Task] = set()
        # What the child last said about its watched work, and how often it did.
        self._watched = 0
        self._signs = 0
        self._chip_allowed = True

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        self.close()

    @property
    def pid(self) -> int | None:
        return self._process.pid if self._process is not None else None

    def close(self) -> None:
        """End the child now. Its reader thread cleans up after it."""
        process, self._process = self._process, None
        if process is not None:
            process.kill()
        self._fail_calls("the video-processing process was ended")

    # -- calls --------------------------------------------------------------

    async def run_step(
        self, spec: StepSpec, manifest: PipelineManifest, ctx: StepContext
    ) -> bool:
        """Run one step in the child, as ``step.run(manifest, ctx)`` would here. One
        that stands still runs once more, in a new child that leaves the graphics
        chip's video codecs alone, as do this game's later steps."""
        try:
            return await self._run_step(spec, manifest, ctx)
        except StepStoodStill as exc:
            if not self._chip_allowed:
                raise
            self._chip_allowed = False
            logger.warning(
                "processing: step %s: %s. Starting it again without the graphics "
                "chip's video decoder and encoder",
                spec.step_id,
                exc,
            )
            return await self._run_step(spec, manifest, ctx)

    async def _run_step(
        self, spec: StepSpec, manifest: PipelineManifest, ctx: StepContext
    ) -> bool:
        self._ports = {
            "entitlements": ctx.entitlements,
            "recordings": ctx.recordings,
            "notify": ctx.notify,
        }
        result = await self._call(
            "run_step",
            {
                "spec": spec,
                "manifest": (manifest.path, manifest.data),
                "group_dir": ctx.group_dir,
                "team_name": ctx.team_name,
                "storage_path": ctx.storage_path,
                "ttt_config": ctx.ttt_config,
                "signing_public_keys": ctx.signing_public_keys,
                "ports": [k for k, v in self._ports.items() if v is not None],
                "alerted": _alerted,
            },
        )
        manifest.data = result["manifest"]
        _alerted.update(result["alerted"])
        return result["ok"]

    async def detect_phases(self, *args: Any, **kwargs: Any) -> dict | None:
        """``phase_detector.detect_phases`` in the child."""
        return await self._call("detect_phases", {"args": args, "kwargs": kwargs})

    async def run_function(self, function: Callable[..., Any], *args: Any) -> Any:
        """``function(*args)`` in the child: a function of a module, not a method."""
        return await self._call("run_function", {"function": function, "args": args})

    async def _call(self, kind: str, payload: dict[str, Any]) -> Any:
        if self._process is None:
            self._start()
        call_id = next(self._ids)
        assert self._loop is not None
        done: asyncio.Future = self._loop.create_future()
        self._calls[call_id] = done
        try:
            await asyncio.to_thread(self._send, ("call", call_id, kind, payload))
            return await self._result(done)
        finally:
            self._calls.pop(call_id, None)

    async def _result(self, done: asyncio.Future) -> Any:
        """The call's answer, or StepStoodStill once its watched work stopped."""
        still, signs = 0.0, self._signs
        while not (await asyncio.wait({done}, timeout=STANDSTILL_CHECK_SECONDS))[0]:
            # Counted in checks, not by the clock: a computer that slept is not stuck.
            still += STANDSTILL_CHECK_SECONDS
            if signs != self._signs or not self._watched:
                still, signs = 0.0, self._signs
            if still >= STANDSTILL_SECONDS:
                done.cancel()
                process = self._process
                self.close()
                if process is not None:  # until then it holds its files open
                    await asyncio.to_thread(process.wait, 30)
                raise StepStoodStill(f"no progress for {still:.0f} seconds")
        return done.result()

    def _start(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._watched = 0
        process, conn = _start_child()
        self._process, self._conn = process, conn
        threading.Thread(
            target=self._read,
            args=(process, conn, time.monotonic()),
            daemon=True,
            name="processing-reader",
        ).start()

    def _send(self, message: tuple) -> None:
        try:
            with self._send_lock:
                if self._conn is not None:
                    self._conn.send(message)
        except OSError as exc:
            # The reader sees the same broken pipe and fails the calls.
            logger.debug("processing: could not send to the child: %s", exc)

    # -- what the child sends -------------------------------------------------

    def _read(self, process: subprocess.Popen, conn: Any, started: float) -> None:
        """Reader thread: until the child is gone."""
        assert self._loop is not None
        progress: dict[str, detection_progress.DetectionProgress] = {}
        choice = runtime_select.selection()
        setup = {
            "selection": choice,
            "level": logging.getLogger().getEffectiveLevel(),
            "plugins": self._plugins,
            "account": bool(self._ports.get("entitlements")),
            "chip_allowed": self._chip_allowed,
        }
        self._send(("setup", setup))
        try:
            while True:
                message = conn.recv()
                kind = message[0]
                if kind == "log":
                    record = logging.makeLogRecord(message[1])
                    logging.getLogger(record.name).handle(record)
                elif kind == "ready":
                    logger.info(
                        "processing: child process %d ready after %.1fs",
                        process.pid,
                        time.monotonic() - started,
                    )
                elif kind == "watched":
                    if self._process is process:
                        self._watched = message[1]
                        self._signs += 1
                elif kind == "progress":
                    _mirror_progress(progress, *message[1:])
                else:
                    self._loop.call_soon_threadsafe(self._handle, message)
        except (EOFError, OSError):
            pass
        except RuntimeError:  # the event loop closed: the service is stopping
            process.kill()
        except Exception:
            logger.exception("processing: unreadable message from the child")
            process.kill()
        code = process.wait()
        for run in progress.values():
            run.__exit__()
        with self._send_lock:
            conn.close()
        try:
            self._loop.call_soon_threadsafe(self._ended, process, code)
        except RuntimeError:
            pass

    def _handle(self, message: tuple) -> None:
        kind = message[0]
        if kind == "ask":
            task = asyncio.ensure_future(self._answer(*message[1:]))
            self._answering.add(task)
            task.add_done_callback(self._answering.discard)
            return
        _, call_id, ok, value = message
        done = self._calls.get(call_id)
        if done is None or done.done():
            return
        if ok:
            done.set_result(value)
        else:
            done.set_exception(value)

    def _ended(self, process: subprocess.Popen, code: int) -> None:
        if self._process is not process:
            return  # ended by close()
        self._process = None  # the next call starts another
        # A crash's code is a Windows status, known by its hexadecimal form.
        shown = hex(code) if code > 0xFFFF else str(code)
        self._fail_calls(f"the video-processing process stopped (exit code {shown})")

    def _fail_calls(self, reason: str) -> None:
        for done in self._calls.values():
            if not done.done():
                done.set_exception(StepProcessDied(reason))

    async def _answer(
        self, ask_id: int, port: str, name: str, args: tuple, kwargs: dict
    ) -> None:
        """Do what the child asked of one of the service's own objects."""

        def look_up() -> Any:
            target = self._ports[port]
            member = target if name == "__call__" else getattr(target, name)
            if not callable(member) or inspect.iscoroutinefunction(member):
                return member
            return member(*args, **kwargs)

        try:
            value = await asyncio.to_thread(look_up)
            if inspect.iscoroutinefunction(value):
                value = value(*args, **kwargs)
            if inspect.isawaitable(value):
                value = await value
            answer = ("answer", ask_id, True, value)
            pickle.dumps(answer)
        except Exception as exc:  # noqa: BLE001 -- raised again in the child
            answer = ("answer", ask_id, False, _portable(exc))
        await asyncio.to_thread(self._send, answer)


def _mirror_progress(
    running: dict[str, detection_progress.DetectionProgress],
    event: str,
    recording: str,
    values: tuple,
) -> None:
    """Repeat the child's detection progress here, where the status page reads it."""
    if event == "start":
        running[recording] = detection_progress.DetectionProgress(recording)
        running[recording].__enter__()
    elif recording in running:
        if event == "update":
            running[recording].update(*values)
        else:
            running.pop(recording).__exit__()


def _portable(exc: BaseException) -> BaseException:
    """``exc`` if it survives the pipe, else a RuntimeError with its message."""
    try:
        copy = pickle.loads(pickle.dumps(exc))
        if type(copy) is type(exc) and str(copy) == str(exc):
            return exc
    except Exception:  # noqa: BLE001 -- some exceptions cannot be pickled
        pass
    return RuntimeError(f"{type(exc).__name__}: {exc}")


# ---------------------------------------------------------------------------
# Child side
# ---------------------------------------------------------------------------


class _PipeLog(logging.Handler):
    """Hand log records to the service, which writes the one log file."""

    def __init__(self, send: Callable[[tuple], None]):
        super().__init__()
        self._send = send

    def emit(self, record: logging.LogRecord) -> None:
        try:
            values = dict(record.__dict__)
            values["msg"], values["args"] = record.getMessage(), None
            if record.exc_info:
                values["exc_text"] = logging.Formatter().formatException(
                    record.exc_info
                )
                values["exc_info"] = None
            try:
                pickle.dumps(values)
            except Exception:  # noqa: BLE001 -- an odd ``extra=`` value
                values = {
                    k: v if isinstance(v, str | int | float | None) else repr(v)
                    for k, v in values.items()
                }
            self._send(("log", values))
        except Exception:  # noqa: BLE001 -- logging must not fail the step
            pass


class _Child:
    def __init__(self, conn: Any):
        self._conn = conn
        self._send_lock = threading.Lock()
        self._asks: dict[int, Future] = {}
        self._ids = itertools.count(1)
        self._loop = asyncio.new_event_loop()
        self._payloads: dict[str, bytes] = {}
        self._tasks: set[asyncio.Task] = set()

    def send(self, message: tuple) -> None:
        with self._send_lock:
            self._conn.send(message)

    def run(self) -> None:
        """Serve calls until the service ends this process or goes away."""
        kind, setup = self._conn.recv()
        assert kind == "setup"
        root = logging.getLogger()
        root.handlers[:] = [_PipeLog(self.send)]
        root.setLevel(setup["level"])
        for noisy in ("httpx", "urllib3", "requests"):  # as utils/logger.py
            logging.getLogger(noisy).setLevel(logging.WARNING)
        # Started before the slow imports, so a service that goes away meanwhile
        # is noticed. The calls it queues run once the loop does.
        threading.Thread(target=self._read, daemon=True, name="service-pipe").start()
        self._prepare(setup)
        self.send(("ready",))
        self._loop.run_forever()

    def _read(self) -> None:
        try:
            while True:
                message = self._conn.recv()
                if message[0] == "answer":
                    _, ask_id, ok, value = message
                    waiting = self._asks.pop(ask_id)
                    if ok:
                        waiting.set_result(value)
                    else:
                        waiting.set_exception(value)
                else:
                    self._loop.call_soon_threadsafe(self._begin, *message[1:])
        except (EOFError, OSError):  # the service is gone
            os._exit(3)
        except BaseException:  # noqa: BLE001
            logger.exception("processing: unreadable message from the service")
            os._exit(3)

    def _prepare(self, setup: dict) -> None:
        # As the service does at startup, before anything imports onnxruntime.
        # Its choice is used as it is: testing the graphics card again would
        # delay every game.
        from video_grouper.inference.ort_privacy import disable_ort_telemetry

        if setup["selection"] is not None:
            runtime_select.adopt(setup["selection"])
        else:
            runtime_select.select_onnx_runtime()
        disable_ort_telemetry()
        intel_video.chip_allowed = setup["chip_allowed"]
        standstill.report_to(lambda running: self.send(("watched", running)))
        detection_progress.forward_to(
            lambda event, recording, values: self.send(
                ("progress", event, recording, values)
            )
        )
        import video_grouper.pipeline.register_steps  # noqa: F401

        # Plugins after the built-in steps, in the service's order.
        plugins = setup["plugins"]
        if "community" in plugins:
            from video_grouper.plugins.community_loader import CommunityPluginLoader

            CommunityPluginLoader(Path(plugins["community"])).load_plugins()
        if "account" in plugins and setup["account"]:
            from video_grouper.plugins.plugin_manager import PluginManager

            try:
                PluginManager(
                    entitlements=self._port("entitlements"),
                    storage_path=Path(plugins["account"]["storage_path"]),
                    public_keys=plugins["account"]["public_keys"],
                ).load_plugins()
            except Exception:
                logger.warning("processing: could not load plugins", exc_info=True)

    # -- asking the service ---------------------------------------------------

    def _ask(self, port: str, name: str, *args: Any, **kwargs: Any) -> Future:
        ask_id = next(self._ids)
        waiting: Future = Future()
        self._asks[ask_id] = waiting
        self.send(("ask", ask_id, port, name, args, kwargs))
        return waiting

    async def _notify(self, title: str, message: str) -> bool:
        return await asyncio.wrap_future(
            self._ask("notify", "__call__", title, message)
        )

    def _port(self, port: str) -> Any:
        """A stand-in for one of the service's ports, with the port's own methods."""
        from video_grouper.integrations.entitlements import IEntitlements
        from video_grouper.integrations.recordings import IRecordingSink

        interface: Any = {
            "entitlements": IEntitlements,
            "recordings": IRecordingSink,
        }[port]
        ask = self._ask

        def member(name: str, original: Any) -> Any:
            if isinstance(original, property):
                return property(lambda _: ask(port, name).result())
            if inspect.iscoroutinefunction(original):

                async def remote(_: Any, *args: Any, **kwargs: Any) -> Any:
                    return await asyncio.wrap_future(ask(port, name, *args, **kwargs))

                return remote
            return lambda _, *args, **kwargs: ask(port, name, *args, **kwargs).result()

        members = {
            name: member(name, original)
            for name, original in inspect.getmembers_static(interface)
            if not name.startswith("_")
            and (isinstance(original, property) or inspect.isfunction(original))
        }
        return type(f"Service{interface.__name__}", (interface,), members)()

    # -- running calls --------------------------------------------------------

    def _begin(self, call_id: int, kind: str, payload: dict) -> None:
        task = self._loop.create_task(self._serve(call_id, kind, payload))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _serve(self, call_id: int, kind: str, payload: dict) -> None:
        try:
            value = await getattr(self, f"_{kind}")(payload)
            answer = ("done", call_id, True, value)
            pickle.dumps(answer)
        except Exception as exc:  # noqa: BLE001 -- raised again in the service
            from video_grouper.utils.ffmpeg_utils import is_decode_corruption_error

            logger.exception("processing: %s failed", kind)
            corrupt = is_decode_corruption_error(exc)
            error = StepProcessError(str(exc), "decode_corruption" if corrupt else None)
            answer = ("done", call_id, False, error)
        # What a failed step still held (an open video) would block repairing it.
        gc.collect()
        self.send(answer)

    async def _run_step(self, call: dict) -> dict:
        from video_grouper.pipeline import create_step

        spec: StepSpec = call["spec"]
        ports = call["ports"]
        ctx = StepContext(
            group_dir=call["group_dir"],
            team_name=call["team_name"],
            storage_path=call["storage_path"],
            ttt_config=call["ttt_config"],
            entitlements=self._port("entitlements")
            if "entitlements" in ports
            else None,
            signing_public_keys=call["signing_public_keys"],
            recordings=self._port("recordings") if "recordings" in ports else None,
            model_payloads=self._payloads,
            notify=self._notify if "notify" in ports else None,
        )
        manifest = PipelineManifest(*call["manifest"])
        step = create_step(spec.type, spec.config)
        # Absent when this build cannot run the detector; then nothing alerts.
        detect: Any = sys.modules.get("video_grouper.pipeline.steps.ball_detect")
        if detect is not None:
            detect._alerted.update(call["alerted"])
        try:
            ok = await step.run(manifest, ctx)
        finally:
            # What a step started without waiting for, such as an alert, is sent
            # before this process can be ended.
            others = asyncio.all_tasks() - self._tasks
            if others:
                await asyncio.wait(others, timeout=STRAY_TASK_SECONDS)
        return {
            "ok": bool(ok),
            "manifest": manifest.data,
            "alerted": set(detect._alerted) if detect is not None else set(),
        }

    async def _detect_phases(self, call: dict) -> dict | None:
        from video_grouper.inference.phase_detector import detect_phases

        return await asyncio.to_thread(detect_phases, *call["args"], **call["kwargs"])

    async def _run_function(self, call: dict) -> Any:
        return await asyncio.to_thread(call["function"], *call["args"])


def _posix_setup() -> None:
    """End with the service, and leave it processor time (as on Windows, see
    ``_start_child``). A Mac has no way to ask for the first: there the child ends
    when it reads that the pipe was closed."""
    if sys.platform == "darwin":
        os.nice(5)
    if sys.platform == "linux":
        import ctypes

        os.nice(5)

        PR_SET_PDEATHSIG = 1
        ctypes.CDLL(None).prctl(PR_SET_PDEATHSIG, signal.SIGKILL)


def command(argv: list[str]) -> int:
    """Entry for ``--processing-worker <pipe handle>``."""
    try:
        _posix_setup()
        # Ctrl+C in a console reaches the child too; the service ends it.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        handle = int(argv[1])
        conn: Any
        if sys.platform == "win32":
            conn = connection.PipeConnection(handle)
        else:
            conn = connection.Connection(handle)
        _Child(conn).run()
    except BaseException:  # noqa: BLE001
        # The installed service is windowed: an uncaught error would open a
        # dialog and leave this process waiting for a click, and the service
        # waiting for it.
        logger.exception("processing: the child process could not run")
        os._exit(2)
    return 0


if __name__ == "__main__" and sys.argv[1:2] == [WORKER_ARG]:
    # Run the package's copy of this module, whose classes the pipe carries.
    from video_grouper.pipeline import step_process as _package

    sys.exit(_package.command(sys.argv[1:]))
