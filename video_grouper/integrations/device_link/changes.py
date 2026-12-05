"""What changed on the other end of the device link, shared in-process.

The device link's check-in carries two change counters: ``work`` moves when
remote work changed (clip requests, processing jobs, reprocess requests,
highlight reels, moment tags, commands, camera config) and ``schedule`` when
the schedule did. :class:`DeviceLinkProcessor` records each reply here
(:meth:`RemoteChanges.note`); every processor that fetches from the other end
holds a :class:`VersionWatch` and fetches only when its counter moved since its
last successful fetch, plus once at start-up. With no device link (TTT off) the
counters never arrive, so a watch is due once and then only on its
``max_age``.

It also carries the "check in now" request: a local action that the other end
should hear about at once (a sign-in, a saved setting) calls
:meth:`RemoteChanges.request_check_in`, from any thread.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Callable

WORK = "work"
SCHEDULE = "schedule"

_NEVER = object()


class RemoteChanges:
    def __init__(self) -> None:
        self._versions: dict[str, int | None] = {WORK: None, SCHEDULE: None}
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._wake: asyncio.Event | None = None
        # A request made before anyone waits is kept for the next wait.
        self._requested = False

    def version(self, kind: str) -> int | None:
        with self._lock:
            return self._versions.get(kind)

    def note(self, work: int | None, schedule: int | None) -> bool:
        """Record a reply's counters (None: no news, kept as it was). True when
        either moved, including the first value heard since start-up."""
        changed = False
        with self._lock:
            for kind, value in ((WORK, work), (SCHEDULE, schedule)):
                if value is not None and value != self._versions[kind]:
                    self._versions[kind] = value
                    changed = True
        return changed

    def watch(
        self,
        kind: str,
        *,
        max_age: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> VersionWatch:
        return VersionWatch(self, kind, max_age=max_age, clock=clock)

    # ------------------------------------------------------------------
    # "Check in now"
    # ------------------------------------------------------------------

    def request_check_in(self) -> None:
        """Ask the device link to check in at once. Safe from any thread."""
        with self._lock:
            self._requested = True
            loop, wake = self._loop, self._wake
        if loop is None or wake is None or loop.is_closed():
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            wake.set()
        else:
            loop.call_soon_threadsafe(wake.set)

    async def wait_for_check_in_request(self, timeout: float) -> bool:
        """Wait up to ``timeout`` seconds; True when a check-in was requested
        (also one made before this wait began)."""
        with self._lock:
            if self._wake is None or self._loop is not asyncio.get_running_loop():
                self._loop = asyncio.get_running_loop()
                self._wake = asyncio.Event()
            wake = self._wake
            if self._requested:
                self._requested = False
                wake.clear()
                return True
        try:
            await asyncio.wait_for(wake.wait(), timeout=max(0.0, timeout))
        except TimeoutError:
            return False
        with self._lock:
            self._requested = False
            wake.clear()
        return True


class VersionWatch:
    """One consumer's view of a change counter.

    ``due()`` says whether to fetch now: never fetched yet, the counter moved
    since the last successful fetch, or ``max_age`` passed since it. After the
    fetch, ``done()`` (it worked: what was due is now seen) or ``failed()``
    (try again after a wait doubling from ``RETRY_SECONDS`` up to
    ``RETRY_MAX_SECONDS``, so an unreachable server isn't asked every tick).
    ``reset()`` makes it due again (e.g. another account signed in).
    """

    RETRY_SECONDS = 60.0
    RETRY_MAX_SECONDS = 600.0

    def __init__(
        self,
        changes: RemoteChanges,
        kind: str,
        *,
        max_age: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._changes = changes
        self._kind = kind
        self.max_age = max_age
        self._clock = clock
        self._seen: object = _NEVER
        self._pending: int | None = None
        self._done_at = 0.0
        self._failures = 0
        self._retry_at = 0.0

    @property
    def version(self) -> int | None:
        return self._changes.version(self._kind)

    def due(self) -> bool:
        now = self._clock()
        if now < self._retry_at:
            return False
        self._pending = self._changes.version(self._kind)
        if self._seen is _NEVER or self._pending != self._seen:
            return True
        return self.max_age is not None and now - self._done_at >= self.max_age

    def done(self) -> None:
        """The fetch ``due()`` asked for worked."""
        self._seen = self._pending
        self._done_at = self._clock()
        self._failures = 0
        self._retry_at = 0.0

    def failed(self) -> None:
        self._failures += 1
        wait = min(
            self.RETRY_SECONDS * 2 ** (self._failures - 1), self.RETRY_MAX_SECONDS
        )
        self._retry_at = self._clock() + wait

    def reset(self) -> None:
        self._seen = _NEVER
        self._failures = 0
        self._retry_at = 0.0
