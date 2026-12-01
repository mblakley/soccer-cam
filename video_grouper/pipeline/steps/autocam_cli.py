"""Render a followed-ball video with the service account's AutoCam CLI."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import BinaryIO, Literal, cast

from pydantic import BaseModel, Field, field_validator

from video_grouper.pipeline import register_step
from video_grouper.pipeline.base import PipelineStep, StepCancelled, StepContext
from video_grouper.pipeline.manifest import PipelineManifest
from video_grouper.pipeline.reprocess import cancel_requested
from video_grouper.utils.autocam import (
    _autocam_cli_path,
    _mp4_has_moov_atom,
    ensure_autocam_licence,
)

logger = logging.getLogger(__name__)
_TIMEOUT = 24 * 60 * 60
_POLL = 1.0
_GROWTH_INTERVAL = 30
_WINDOWS_SPAWN_LOCK = threading.Lock()
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_MIN_BYTES = 64 * 1024
_PROGRESS = re.compile(r"\bprocessed=(\d+)\s+dropped=\d+\s+total=(\d+)\b")
# These switches are owned by the step and must have exactly one value.
_RESERVED = {
    "--mode",
    "--input",
    "--output",
    "--sport",
    "--output-resolution",
    "--execution-provider",
    "--field-polygon",
}


class AutocamCliConfig(BaseModel):
    executable: str | None = None
    cli_path: str = ""
    license_key: str = Field(default="", repr=False)
    output_resolution: str = Field(
        default="1080p", pattern=r"^(720p|1080p|1440p|2160p|4k|[1-9]\d*x[1-9]\d*)$"
    )
    execution_provider: str = Field(
        default="auto",
        pattern=r"^(auto|cpu|cuda|dml|trt-rtx|migraphx|coreml|openvino(:[\w.-]+)?)$",
    )
    field_polygon_source: Literal["manifest", "auto"] = "manifest"
    # JSON text round-trips losslessly through INI, including Windows paths.
    extra_flags: str = "[]"

    @field_validator("extra_flags")
    @classmethod
    def validate_flags(cls, raw: str) -> str:
        args = json.loads(raw)
        if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
            raise ValueError("extra_flags must be a JSON array of argument strings")
        if any(arg.lower() in {"update", "activate", "help"} for arg in args):
            raise ValueError("extra_flags accepts processing options only")
        if any(arg.split("=", 1)[0].lower() in _RESERVED for arg in args):
            raise ValueError("extra_flags cannot override the step's render arguments")
        return raw

    def resolve_cli(self) -> str:
        if self.cli_path:
            return self.cli_path
        sibling = _autocam_cli_path(self.executable)
        local = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData/Local")
        return sibling or str(local / "Programs/Autocam/AutocamCLI.exe")


def _field_polygon(path: str) -> str | None:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("source") == "full_frame":
            return None
        points = payload.get("polygon")
        if not isinstance(points, list) or len(points) < 3:
            return None
        for point in points:
            if (
                not isinstance(point, list)
                or len(point) != 2
                or not all(
                    type(n) in (int, float) and math.isfinite(n) and n >= 0
                    for n in point
                )
            ):
                return None
        return ";".join(f"{x:g},{y:g}" for x, y in points)
    except (OSError, ValueError, OverflowError):
        return None


def _arguments(
    cfg: AutocamCliConfig, manifest: PipelineManifest, output: Path
) -> list[str]:
    # input_path is one argv element, including the vendor's ;; separator.
    args = [
        cfg.resolve_cli(),
        "--mode",
        "basic",
        "--input",
        str(manifest.get("input_path")),
        "--output",
        str(output),
        "--sport",
        "soccer",
        "--output-resolution",
        cfg.output_resolution,
        "--execution-provider",
        cfg.execution_provider,
    ]
    path = manifest.get("field_polygon_path")
    if (
        path
        and cfg.field_polygon_source == "manifest"
        and (polygon := _field_polygon(path))
    ):
        args.extend(["--field-polygon", polygon])
    return args + json.loads(cfg.extra_flags)


@contextmanager
def _cli_process(
    args: list[str], writer: BinaryIO
) -> Iterator[Callable[[], int | None]]:
    """Own the process tree, even if the CLI exits before its helpers."""
    if sys.platform == "win32":
        import msvcrt

        import win32api
        import win32con
        import win32event
        import win32job
        import win32process

        # Assign while suspended so even the first helper belongs to our job.
        with ExitStack() as stack:
            job = win32job.CreateJobObject(None, f"soccer-cam-{uuid.uuid4()}")
            stack.callback(job.Close)
            limits = win32job.QueryInformationJobObject(
                job, win32job.JobObjectExtendedLimitInformation
            )
            limits["BasicLimitInformation"]["LimitFlags"] |= (
                win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            )
            win32job.SetInformationJobObject(
                job, win32job.JobObjectExtendedLimitInformation, limits
            )
            with _WINDOWS_SPAWN_LOCK, open(os.devnull, "rb") as devnull:
                startup = win32process.STARTUPINFO()
                startup.dwFlags = win32con.STARTF_USESTDHANDLES
                startup.hStdOutput = startup.hStdError = msvcrt.get_osfhandle(
                    writer.fileno()
                )
                startup.hStdInput = msvcrt.get_osfhandle(devnull.fileno())
                os.set_inheritable(writer.fileno(), True)
                os.set_inheritable(devnull.fileno(), True)
                process, thread, _, _ = win32process.CreateProcess(
                    args[0],
                    subprocess.list2cmdline(args),
                    None,
                    None,
                    True,
                    win32con.CREATE_SUSPENDED | _NO_WINDOW,
                    None,
                    None,
                    startup,
                )
                os.set_inheritable(writer.fileno(), False)
            stack.callback(process.Close)
            try:
                win32job.AssignProcessToJobObject(job, process)
                win32process.ResumeThread(thread)
            except BaseException:
                win32api.TerminateProcess(process, 1)
                raise
            finally:
                thread.Close()

            def poll() -> int | None:
                if (
                    win32event.WaitForSingleObject(process, 0)
                    == win32event.WAIT_TIMEOUT
                ):
                    return None
                return win32process.GetExitCodeProcess(process)

            try:
                yield poll
            finally:
                win32job.TerminateJobObject(job, 1)
                win32event.WaitForSingleObject(process, win32event.INFINITE)
    else:
        with subprocess.Popen(
            args,
            stdout=writer,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            start_new_session=True,
        ) as proc:
            try:
                yield proc.poll
            finally:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()


def _run_cli(
    args: list[str],
    output: Path | None,
    group_dir: Path,
    stop: threading.Event,
    key: str,
    timeout: float,
) -> tuple[int, str]:
    tail: deque[str] = deque(maxlen=12)
    progress = threading.Event()
    read_fd, write_fd = os.pipe()
    with ExitStack() as stack:
        stream = stack.enter_context(
            os.fdopen(read_fd, encoding="utf-8", errors="replace")
        )
        writer = stack.enter_context(os.fdopen(write_fd, "wb"))

        def read_output() -> None:
            for raw in stream:
                line = raw.rstrip()
                if key:
                    line = line.replace(key, "***")
                match = _PROGRESS.search(line)
                if match and int(match[2]):
                    progress.set()
                    line += f" ({100 * int(match[1]) / int(match[2]):.1f}%)"
                logger.info("AutoCam CLI: %s", line)
                tail.append(line)

        reader = threading.Thread(target=read_output, daemon=True)
        reader.start()
        stack.callback(reader.join)
        try:
            poll = stack.enter_context(_cli_process(args, writer))
        finally:
            writer.close()
        deadline = time.monotonic() + timeout
        next_growth = time.monotonic() + _GROWTH_INTERVAL
        last_size = 0
        timed_out = False
        while (code := poll()) is None:
            if stop.is_set() or cancel_requested(group_dir):
                raise StepCancelled("AutoCam render cancelled")
            now = time.monotonic()
            if now >= deadline:
                timed_out = True
                break
            if now >= next_growth:
                if output is not None and not progress.is_set() and output.exists():
                    size = output.stat().st_size
                    if size > last_size:
                        logger.info("AutoCam CLI output grew to %.1f MiB", size / 2**20)
                        last_size = size
                next_growth = now + _GROWTH_INTERVAL
            stop.wait(_POLL)
    last_output = "\n".join(tail)
    if timed_out:
        raise RuntimeError(
            f"AutoCam CLI timed out after {timeout} seconds. Last output: {last_output}"
        )
    assert code is not None
    return code, last_output


def _render(
    args: list[str], output: Path, group_dir: Path, stop: threading.Event, key: str
) -> None:
    code, last_output = _run_cli(args, output, group_dir, stop, key, _TIMEOUT)
    reason = ""
    if code:
        reason = f"exited with code {code}"
    elif (
        not output.is_file()
        or output.stat().st_size < _MIN_BYTES
        or not _mp4_has_moov_atom(str(output))
    ):
        reason = "output missing, too small, or missing MP4 movie metadata"
    if reason:
        raise RuntimeError(f"AutoCam CLI {reason}. Last output: {last_output}")


class AutocamCliStep(PipelineStep[AutocamCliConfig]):
    name = "autocam_cli"
    config_model = AutocamCliConfig
    consumes = ("input_path",)
    produces = ("output_path",)
    runtime = "service"
    resources = ("gpu",)

    def _process(
        self, manifest: PipelineManifest, ctx: StepContext, stop: threading.Event
    ) -> None:
        cfg = self.config
        output = Path(cast(str, manifest.get("output_path")))

        def activate(
            args: list[str], timeout: float
        ) -> subprocess.CompletedProcess[str]:
            code, tail = _run_cli(
                args, None, ctx.group_dir, stop, cfg.license_key, timeout
            )
            return subprocess.CompletedProcess([], code, stdout=tail, stderr="")

        with tempfile.TemporaryDirectory(
            dir=output.parent, prefix=".autocam-"
        ) as staging:
            staged = Path(staging) / output.name
            args = _arguments(cfg, manifest, staged)
            if not Path(args[0]).is_file():
                raise FileNotFoundError(
                    f"AutoCam CLI not found at {args[0]}. Set [AUTOCAM] cli_path to the installed executable."
                )
            if cfg.license_key and not ensure_autocam_licence(
                cfg.executable, cfg.license_key, cli_path=args[0], activate=activate
            ):
                raise RuntimeError(
                    "AutoCam licence activation failed for the service account"
                )
            if stop.is_set() or cancel_requested(ctx.group_dir):
                raise StepCancelled("AutoCam render cancelled")
            _render(args, staged, ctx.group_dir, stop, cfg.license_key)
            if stop.is_set() or cancel_requested(ctx.group_dir):
                raise StepCancelled("AutoCam render cancelled")
            staged.replace(output)

    async def run(self, manifest: PipelineManifest, ctx: StepContext) -> bool:
        stop = threading.Event()
        worker = asyncio.create_task(
            asyncio.to_thread(self._process, manifest, ctx, stop)
        )
        try:
            await asyncio.shield(worker)
        except asyncio.CancelledError:
            stop.set()
            try:
                await worker
            except StepCancelled:
                pass
            raise
        return True


register_step(AutocamCliStep.name, AutocamCliStep, AutocamCliConfig)
