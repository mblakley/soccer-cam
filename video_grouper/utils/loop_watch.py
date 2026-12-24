"""Log when the service's event loop stops running, and what it was doing.

Everything in the service shares one event loop: the web page, camera polling,
downloads. When one part holds it up, all of them stop, and the log shows only a
gap. This thread asks the loop for a sign of life every second and logs any wait
over :data:`FREEZE_SECONDS`, with the code the loop was in.
"""

import asyncio
import logging
import sys
import threading
import time
import traceback

logger = logging.getLogger(__name__)

FREEZE_SECONDS = 5.0
CHECK_SECONDS = 1.0


class LoopWatch:
    """Use as a context manager in the event loop's own thread."""

    def __init__(
        self, freeze_seconds: float = FREEZE_SECONDS, interval: float = CHECK_SECONDS
    ):
        self._freeze = freeze_seconds
        self._interval = interval
        self._stop = threading.Event()

    def __enter__(self) -> "LoopWatch":
        self._loop = asyncio.get_running_loop()
        self._loop_thread = threading.get_ident()
        threading.Thread(target=self._watch, daemon=True, name="loop-watch").start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()

    def _watch(self) -> None:
        while not self._stop.wait(self._interval):
            alive = threading.Event()
            asked = time.monotonic()
            try:
                self._loop.call_soon_threadsafe(alive.set)
            except RuntimeError:  # closed
                return
            if not alive.wait(self._freeze):
                frame = sys._current_frames().get(self._loop_thread)
                logger.warning(
                    "The event loop has not run for %.0fs; it is in:\n%s",
                    time.monotonic() - asked,
                    "".join(traceback.format_stack(frame)) if frame else "(unknown)",
                )
                while not alive.wait(1.0):
                    if self._stop.is_set() or self._loop.is_closed():
                        return
            waited = time.monotonic() - asked
            # Also when code holding the interpreter lock kept this thread from
            # looking until it was over.
            if waited > self._freeze:
                logger.warning("The event loop was held up for %.1fs", waited)
