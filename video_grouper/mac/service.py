"""The part of the Mac app that downloads, processes and serves the web page.

On Windows this is a Windows service. On a Mac the menu-bar app starts it as a child
process and keeps it running: it ends by itself to take over new settings, as it does
on Windows, and is started again. It ends when the menu-bar app does, however that
ends: the app holds the other end of its standard input.
"""

import asyncio
import contextlib
import logging
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from video_grouper.video_grouper_app import SoccerCamApp

logger = logging.getLogger(__name__)

SERVICE_ARG = "--service"
# How long the service may take to end by itself: it stops its downloads first.
END_SECONDS = 30
# A service that ends sooner than this after its start is not started again at once.
SOON_SECONDS = 30
WAIT_SECONDS = 10
# How often a video folder that cannot be used is looked at again.
STORAGE_CHECK_SECONDS = 15
# How often it is looked at whether there is work, which keeps the Mac awake.
AWAKE_CHECK_SECONDS = 20


def log_folder() -> Path:
    """Where macOS keeps the logs of a person's programs."""
    return Path.home() / "Library" / "Logs" / "Soccer-Cam"


def _command() -> list[str]:
    if getattr(sys, "frozen", False):
        return [sys.executable, SERVICE_ARG]
    return [sys.executable, "-m", "video_grouper.mac.main", SERVICE_ARG]


class Service:
    """The menu-bar app's side: starts the service and keeps it running."""

    def __init__(self, command: list[str] | None = None, output: Path | None = None):
        self._command = command or _command()
        self._output = output or log_folder() / "service-output.log"
        self._process: subprocess.Popen | None = None
        self._stopping = threading.Event()
        self._start_now = threading.Event()
        self._thread = threading.Thread(
            target=self._keep_running, name="service", daemon=True
        )

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        """End the service, for good. Blocks."""
        self._stopping.set()
        self._start_now.set()
        self._end()
        self._thread.join(END_SECONDS)

    def restart(self) -> None:
        """End the service and wait until it was started again. Blocks."""
        before = self._process
        self._start_now.set()
        self._end()
        deadline = time.monotonic() + END_SECONDS
        while self._process is before:
            if time.monotonic() > deadline:
                raise RuntimeError("It did not start again.")
            time.sleep(0.1)

    def _end(self) -> None:
        process = self._process
        if process is None or process.poll() is not None:
            return
        assert process.stdin is not None
        with contextlib.suppress(OSError):
            process.stdin.close()
        try:
            process.wait(END_SECONDS)
        except subprocess.TimeoutExpired:
            logger.warning("The service did not end in %d s; ending it", END_SECONDS)
            process.kill()
            process.wait()

    def _start_process(self) -> subprocess.Popen:
        # Its own log is in the video folder. This has what comes before that, and why
        # it crashed, if it did.
        self._output.parent.mkdir(parents=True, exist_ok=True)
        if self._output.exists():
            self._output.replace(self._output.with_suffix(".previous.log"))
        with open(self._output, "wb") as output:
            return subprocess.Popen(
                self._command,
                stdin=subprocess.PIPE,
                stdout=output,
                stderr=subprocess.STDOUT,
            )

    def _keep_running(self) -> None:
        while not self._stopping.is_set():
            self._start_now.clear()
            started = time.monotonic()
            try:
                process = self._process = self._start_process()
            except OSError as exc:  # a full disk, or the app is being replaced
                logger.error("Could not start the service: %s", exc)
                self._start_now.wait(WAIT_SECONDS)
                continue
            logger.info("The service started (process %d)", process.pid)
            if self._stopping.is_set():  # stop() did not see this one
                self._end()
                return
            code = process.wait()
            logger.info("The service ended (%s)", code)
            if time.monotonic() - started < SOON_SECONDS:
                self._start_now.wait(WAIT_SECONDS)


# The one the menu-bar app runs.
_service: Service | None = None


def start() -> Service:
    global _service
    _service = Service()
    _service.start()
    return _service


def restart_service() -> None:
    if _service is None:
        raise RuntimeError("Soccer-Cam's menu-bar app did not start the service.")
    _service.restart()


# ---- In the service itself ----------------------------------------------------


def _when_app_ends(end: Callable[[], None]) -> None:
    """Call *end* when the menu-bar app closes our standard input or is gone."""
    # Not sys.stdin: Python aborts when it ends while a thread waits in that.
    with contextlib.suppress(OSError):
        while os.read(0, 1024):
            pass
    end()
    time.sleep(END_SECONDS)
    os._exit(1)


def _usable_storage(config_path: Path, stopping: threading.Event) -> bool:
    """Wait until files can be saved in the video folder: it may be on a drive that
    is not plugged in. A page says so meanwhile. False when it is time to end."""
    from video_grouper.utils import service_access
    from video_grouper.utils.config import load_config
    from video_grouper.web import waiting_page

    config = load_config(config_path)
    folder = Path(config.storage.path)
    problem = service_access.cannot_save_in(folder)
    if problem:
        logger.error("%s Waiting until it can.", problem)
        page = waiting_page.shown(
            lambda: folder,
            lambda: problem,
            config_path,
            config.ttt.auth_server_bind,
            config.ttt.auth_server_port,
        )
        with page:
            while problem and not stopping.wait(STORAGE_CHECK_SECONDS):
                with contextlib.suppress(Exception):  # being written
                    folder = Path(load_config(config_path).storage.path)
                problem = service_access.cannot_save_in(folder)
    if problem:
        return False
    service_access.make_folder(folder)
    os.chdir(folder)
    return True


async def _keep_awake(app: "SoccerCamApp") -> None:
    """A Mac left alone goes to sleep, also in the middle of a game: not while there
    is work. With its lid closed it sleeps all the same."""
    awake: subprocess.Popen | None = None
    try:
        while True:
            working = await app.has_work()
            if working and awake is None:
                # -w: it ends with this process, however that ends.
                awake = subprocess.Popen(
                    ["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())]
                )
            elif not working and awake is not None:
                awake.terminate()
                awake.wait()
                awake = None
            await asyncio.sleep(AWAKE_CHECK_SECONDS)
    finally:
        if awake is not None:
            awake.terminate()


def run() -> int:
    """The service. Returns when it is to end, or to be started again."""
    from video_grouper.__main__ import load_application_config
    from video_grouper.inference.memory_model_mac import remove_leftovers
    from video_grouper.utils.paths import get_shared_data_path

    stopping = threading.Event()
    end: Callable[[], object] = stopping.set

    def app_ended() -> None:
        stopping.set()
        end()

    threading.Thread(
        target=_when_app_ends, args=(app_ended,), name="app-ended", daemon=True
    ).start()

    remove_leftovers()
    config_path = get_shared_data_path() / "config.ini"
    if load_application_config(config_path) is None:
        return 1
    if not _usable_storage(config_path, stopping):
        return 0
    config = load_application_config(config_path)  # the folder may be another one now
    if config is None:
        return 1

    async def work() -> None:
        nonlocal end
        from video_grouper.video_grouper_app import SoccerCamApp

        app = SoccerCamApp(config, config_path=config_path)
        loop = asyncio.get_running_loop()
        end = lambda: loop.call_soon_threadsafe(app.request_shutdown)  # noqa: E731
        if stopping.is_set():
            return
        awake = asyncio.create_task(_keep_awake(app))
        try:
            await app.run()
        finally:
            awake.cancel()

    asyncio.run(work())
    return 0
