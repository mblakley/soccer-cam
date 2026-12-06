"""The per-game decode lock: one person-model decode of a game's video at a time,
and nothing written from a decode beside it.

Every decode of a game's video for phase detection takes it first: the
pipeline's phase step, the automatic game-start run (before its event-tap
fetch, so nothing starts in that gap), the NTFY "already started" / "ended
early" re-runs and TTT's truncation requests. It has two holders, and is let
go only when both are done:

- the code that took it (its *owner*: the caller, or a task the caller handed
  it to), which keeps it until it has saved and pushed the decode's phases, so
  no other decode of the game runs, or saves, in between;
- the decode thread, while it runs: asyncio cannot interrupt that thread, so a
  timed-out or cancelled owner leaves it running, and nothing may start a
  second decode beside it. The thread writes where the run ran (the dashboard
  record, and for game-start detection the recording's ``phase_execution``)
  before it lets go.

The lock is per process: the pipeline runs in one process (the service).
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
from collections.abc import Callable

logger = logging.getLogger(__name__)


# Each held lock, by game. A thread lock guards it, since the decode thread
# releases it.
_HELD: dict[str, DecodeHold] = {}
_HELD_LOCK = threading.Lock()

# How often a waiter looks again (seconds).
WAIT_POLL_SECONDS = 5.0
# How long a waiter waits before it gives up and says so: twice game-start
# detection's default time limit. Only a decode thread that never ends holds
# the lock that long.
WAIT_LIMIT_SECONDS = 2 * 3600.0


class DecodeBusy(Exception):
    """Another decode of this game holds the lock; nothing was started."""


def _key(group_dir: str) -> str:
    return os.path.normcase(os.path.abspath(group_dir))


class DecodeHold:
    """A held per-game decode lock.

    ``stage`` names its owner: ``"caller"`` (whoever took it), or ``"task"`` (a
    task the caller handed it to), or ``None`` once the owner let go. Each
    releases it only at its own stage, so a step that ends early, or a task
    cancelled before it starts, lets go of a lock nothing downstream took over,
    and never of one that something did. ``thread`` is true while a decode
    thread runs under it (``run_holding``). The lock is free once neither holds
    it.
    """

    def __init__(self, key: str) -> None:
        self.key = key
        self.stage: str | None = "caller"
        self.thread = False
        self._held = True
        # The event loop of the owner.
        try:
            self.loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            self.loop = None

    def _abandoned(self) -> bool:
        """Owned by code on an event loop that has closed, with no decode thread
        running: its callbacks and ``finally`` blocks will never run, so nothing
        would let go of it."""
        return (
            not self.thread
            and self.stage is not None
            and self.loop is not None
            and self.loop.is_closed()
        )

    @property
    def held(self) -> bool:
        with _HELD_LOCK:
            return self._held

    def pass_to(self, stage: str) -> None:
        with _HELD_LOCK:
            self.stage = stage

    def release(self) -> None:
        """Let go at once, whoever holds it (tests, a closed-loop takeover)."""
        with _HELD_LOCK:
            self._let_go()

    def _let_go(self) -> None:  # with _HELD_LOCK held
        if self._held:
            self._held = False
            if _HELD.get(self.key) is self:
                del _HELD[self.key]

    def release_at(self, stage: str) -> None:
        """The owner at ``stage`` is done: free the lock, or leave it to the
        decode thread still running under it."""
        with _HELD_LOCK:
            if self.stage == stage:
                self.stage = None
                if not self.thread:
                    self._let_go()

    def _thread_started(self) -> None:
        with _HELD_LOCK:
            self.thread = True

    def _thread_ended(self) -> None:
        with _HELD_LOCK:
            self.thread = False
            if self.stage is None:
                self._let_go()


def try_hold(group_dir: str) -> DecodeHold | None:
    """Take ``group_dir``'s decode lock, or None while another decode holds it."""
    key = _key(group_dir)
    hold = DecodeHold(key)
    with _HELD_LOCK:
        holder = _HELD.get(key)
        if holder is not None:
            if not holder._abandoned():
                return None
            logger.warning(
                "decode lock of %s was held by code on a closed event loop; "
                "taking it over",
                group_dir,
            )
            holder._let_go()
        _HELD[key] = hold
    return hold


async def wait_hold(group_dir: str, what: str) -> DecodeHold:
    """Take ``group_dir``'s decode lock, waiting while another decode holds it.
    Raises DecodeBusy after ``WAIT_LIMIT_SECONDS``."""
    hold = try_hold(group_dir)
    if hold is not None:
        return hold
    logger.info(
        "%s: another decode of %s is running; waiting for it to end", what, group_dir
    )
    loop = asyncio.get_running_loop()
    deadline = loop.time() + WAIT_LIMIT_SECONDS
    while hold is None:
        if loop.time() >= deadline:
            raise DecodeBusy(
                f"{what}: another decode of {group_dir} has run for over "
                f"{WAIT_LIMIT_SECONDS / 60:.0f} minutes"
            )
        await asyncio.sleep(WAIT_POLL_SECONDS)
        hold = try_hold(group_dir)
    return hold


def decode_busy(group_dir: str) -> bool:
    """Whether a decode of ``group_dir`` holds its lock."""
    with _HELD_LOCK:
        holder = _HELD.get(_key(group_dir))
        return holder is not None and not holder._abandoned()


async def run_holding[T](hold: DecodeHold, decode: Callable[[], T]) -> T:
    """Run ``decode`` in a worker thread that holds ``hold`` while it runs.

    The owner keeps it too, until it releases it at its stage (after saving the
    phases). An owner that stops waiting (cancelled, timed out) and lets go
    leaves the lock to the thread, which frees it when ``decode`` has returned
    or raised (after ``decode``'s own ``finally``)."""

    def body() -> T:
        try:
            return decode()
        finally:
            hold._thread_ended()

    hold._thread_started()
    loop = asyncio.get_running_loop()
    try:
        decoding = loop.run_in_executor(None, body)
    except BaseException:
        hold._thread_ended()  # never submitted
        raise

    def _retrieve(f: asyncio.Future) -> None:
        if f.cancelled():
            hold._thread_ended()  # dropped before it started (executor shutdown)
        else:
            f.exception()  # an owner that stopped waiting never reads it

    decoding.add_done_callback(_retrieve)
    return await asyncio.shield(decoding)
