"""How far a running ball detection is, for the status page.

Held in the memory of the process that serves the web app, so a page reload finds
it, and a restarted service starts with none instead of showing where an
interrupted run had been. Detection runs in a child process
(``pipeline/step_process.py``), which forwards its progress there.
"""

import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

#: Time left is shown once this much of the run has been measured.
MIN_SECONDS = 60.0
MIN_UPDATES = 20
#: The speed is that of the last this many seconds (and MIN_UPDATES), so a
#: computer that was busy for a while does not skew the rest of a long game.
WINDOW_SECONDS = 300.0
#: Without an update for this long, nothing is shown: the run may be stuck.
STALE_SECONDS = 600.0

_lock = threading.Lock()
_running: dict[str, "DetectionProgress"] = {}
_forward: Callable[[str, str, tuple], None] | None = None


def forward_to(send: Callable[[str, str, tuple], None]) -> None:
    """Also hand every run's start, updates and end to ``send(event, recording,
    values)``: the child process's way to the process that serves the web app."""
    global _forward
    _forward = send


@dataclass(frozen=True)
class Progress:
    percent: int
    seconds_left: float | None  # None until the speed has been measured


class DetectionProgress:
    """One run. ``update`` is called from the detection thread, after each
    sampled frame; use it as a context manager so an ended run disappears."""

    def __init__(self, recording: str, clock=time.monotonic) -> None:
        self._recording = recording
        self._clock = clock
        # (time, frames done) after each sample the speed is measured from.
        self._points: deque[tuple[float, int]] = deque()
        self._replayed = 0
        self._last: tuple[float, int, int] | None = None

    def __enter__(self) -> "DetectionProgress":
        with _lock:
            _running[self._recording] = self
        if _forward is not None:
            _forward("start", self._recording, ())
        return self

    def __exit__(self, *exc: object) -> None:
        with _lock:
            if _running.get(self._recording) is self:
                del _running[self._recording]
        if _forward is not None:
            _forward("end", self._recording, ())

    def update(self, done: int, total: int, replayed: int = 0) -> None:
        """``done`` of ``total`` video frames; ``replayed`` samples so far came
        from an earlier run's checkpoint, which says nothing about the speed."""
        if _forward is not None:
            _forward("update", self._recording, (done, total, replayed))
        now = self._clock()
        with _lock:
            if replayed > self._replayed:
                self._points.clear()
                self._replayed = replayed
            # The first point is after the first frame, which carries the
            # model's warm-up.
            points = self._points
            points.append((now, done))
            while (
                len(points) > MIN_UPDATES + 1 and now - points[1][0] >= WINDOW_SECONDS
            ):
                points.popleft()
            self._last = (now, done, total)

    def snapshot(self) -> Progress | None:
        now = self._clock()
        with _lock:
            if self._last is None:
                return None
            at, done, total = self._last
            started, first = self._points[0]
            updates = len(self._points) - 1
        if total <= 0 or now - at > STALE_SECONDS:
            return None
        percent = min(99, int(100 * done / total))
        if (
            at - started < MIN_SECONDS
            or updates < MIN_UPDATES
            or done <= first
            or done > total  # the file's own frame count was too low
        ):
            return Progress(percent, None)
        left = (total - done) * (at - started) / (done - first) - (now - at)
        return Progress(percent, max(0.0, left))


def read(recording: str) -> Progress | None:
    """Progress of the detection running for ``recording``, if one is."""
    with _lock:
        run = _running.get(recording)
    return run.snapshot() if run is not None else None
