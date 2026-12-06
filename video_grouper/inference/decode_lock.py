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
from collections.abc import Awaitable, Callable

logger = logging.getLogger(__name__)


# Each held lock, by game. A thread lock guards it, since the decode thread
# releases it.
_HELD: dict[str, DecodeHold] = {}
_HELD_LOCK = threading.Lock()

# Waiters for a game's lock, woken when it is let go: (their loop, an event).
_WAITERS: dict[str, list[tuple[asyncio.AbstractEventLoop, asyncio.Event]]] = {}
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
    and never of one that something did.

    Work started under it holds it too, until that work ends, even when the
    owner stopped waiting for it: ``threads`` worker threads running
    (``run_holding``), ``queued`` jobs submitted to a worker thread that have
    not started, and ``tasks`` asyncio tasks (``finish_holding``: a save or a
    push the owner must not let a later decode overtake). The lock is free once
    the owner let go and no work holds it.
    """

    def __init__(self, key: str) -> None:
        self.key = key
        self.stage: str | None = "caller"
        self.threads = 0
        self.queued = 0
        self.tasks = 0
        self._held = True
        # The event loop of the owner.
        try:
            self.loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            self.loop = None

    @property
    def thread(self) -> bool:
        """Whether a decode thread runs under it."""
        return self.threads > 0

    def _abandoned(self) -> bool:
        """Held by code on an event loop that has closed, with no worker thread
        running: its callbacks, ``finally`` blocks and tasks will never run, and
        a job still queued for a worker thread will not start under it (it
        checks first), so nothing else would let go of it."""
        return (
            self.threads == 0
            and (self.stage is not None or self.queued > 0 or self.tasks > 0)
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
            for loop, event in _WAITERS.pop(self.key, []):
                if not loop.is_closed():
                    loop.call_soon_threadsafe(event.set)

    def _free_if_done(self) -> None:  # with _HELD_LOCK held
        if self.stage is None and not (self.threads or self.queued or self.tasks):
            self._let_go()

    def release_at(self, stage: str) -> None:
        """The owner at ``stage`` is done: free the lock, or leave it to the
        work still running under it."""
        with _HELD_LOCK:
            if self.stage == stage:
                self.stage = None
                self._free_if_done()

    def _queue_job(self) -> None:
        with _HELD_LOCK:
            self.queued += 1

    def _start_job(self) -> bool:
        """A queued job is starting in its worker thread: it runs only if the
        lock is still this hold's (not taken over after its loop closed)."""
        with _HELD_LOCK:
            self.queued = max(0, self.queued - 1)
            if not self._held:
                return False
            self.threads += 1
            return True

    def _drop_job(self) -> None:
        """A queued job that will never start (not submitted, or cancelled)."""
        with _HELD_LOCK:
            self.queued = max(0, self.queued - 1)
            self._free_if_done()

    def _thread_ended(self) -> None:
        with _HELD_LOCK:
            self.threads = max(0, self.threads - 1)
            self._free_if_done()

    def _task_started(self) -> None:
        with _HELD_LOCK:
            self.tasks += 1

    def _task_ended(self) -> None:
        with _HELD_LOCK:
            self.tasks = max(0, self.tasks - 1)
            self._free_if_done()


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
    """Take ``group_dir``'s decode lock, waiting while another decode holds it
    (woken when it is let go, no polling). Raises DecodeBusy after
    ``WAIT_LIMIT_SECONDS``."""
    hold = try_hold(group_dir)
    if hold is not None:
        return hold
    logger.info(
        "%s: another decode of %s is running; waiting for it to end", what, group_dir
    )
    loop = asyncio.get_running_loop()
    deadline = loop.time() + WAIT_LIMIT_SECONDS
    key = _key(group_dir)
    while True:
        event = asyncio.Event()
        with _HELD_LOCK:
            # Registered under the same lock as the release, so no let-go is
            # missed between this look and the wait.
            holder = _HELD.get(key)
            if holder is None or holder._abandoned():
                event.set()
            else:
                _WAITERS.setdefault(key, []).append((loop, event))
        if not event.is_set():
            remaining = deadline - loop.time()
            try:
                await asyncio.wait_for(event.wait(), max(0.0, remaining))
            except TimeoutError:
                with _HELD_LOCK:
                    waiting = _WAITERS.get(key, [])
                    if (loop, event) in waiting:
                        waiting.remove((loop, event))
                raise DecodeBusy(
                    f"{what}: another decode of {group_dir} has run for over "
                    f"{WAIT_LIMIT_SECONDS / 60:.0f} minutes"
                ) from None
        hold = try_hold(group_dir)
        if hold is not None:
            return hold


def decode_busy(group_dir: str) -> bool:
    """Whether a decode of ``group_dir`` holds its lock."""
    with _HELD_LOCK:
        holder = _HELD.get(_key(group_dir))
        return holder is not None and not holder._abandoned()


class LockTakenOver(RuntimeError):
    """A job queued under a hold started after the hold was taken over (its
    event loop had closed): it did not run."""


async def run_holding[T](hold: DecodeHold, work: Callable[[], T]) -> T:
    """Run ``work`` (a decode, or a save) in a worker thread that holds ``hold``
    while it runs.

    The owner keeps it too, until it releases it at its stage (after saving the
    phases). An owner that stops waiting (cancelled, timed out) and lets go
    leaves the lock to the thread, which frees it when ``work`` has returned or
    raised (after ``work``'s own ``finally``). A job that never starts (the
    executor dropped it at shutdown) lets go when its future is cancelled, or,
    once its event loop has closed, is taken over by the next caller; a job that
    starts after such a takeover does not run."""

    def body() -> T:
        if not hold._start_job():
            raise LockTakenOver(f"decode lock of {hold.key} was taken over")
        try:
            return work()
        finally:
            hold._thread_ended()

    hold._queue_job()
    loop = asyncio.get_running_loop()
    try:
        working = loop.run_in_executor(None, body)
    except BaseException:
        hold._drop_job()  # never submitted
        raise

    def _retrieve(f: asyncio.Future) -> None:
        if f.cancelled():
            hold._drop_job()  # dropped before it started (executor shutdown)
        else:
            f.exception()  # an owner that stopped waiting never reads it

    working.add_done_callback(_retrieve)
    return await asyncio.shield(working)


async def finish_holding[T](hold: DecodeHold, work: Awaitable[T]) -> T:
    """Await ``work`` (a push) as a task that holds ``hold`` until it ends: an
    owner cancelled meanwhile stops waiting, but the lock stays held until the
    push has finished, so no later decode's phases are overtaken by it."""
    hold._task_started()
    task = asyncio.ensure_future(work)

    def _ended(t: asyncio.Future) -> None:
        if not t.cancelled():
            t.exception()  # an owner that stopped waiting never reads it
        hold._task_ended()

    task.add_done_callback(_ended)
    return await asyncio.shield(task)
