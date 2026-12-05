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

The counters are per account (sums over that account's teams), so each reply
also says which account it was sent as. Another account -- or signing out --
starts a new generation: the counters are forgotten and :meth:`version`
returns ``(generation, counter)``, an opaque value consumers only store and
compare. An equal sum under another account then still reads as a change, for
every consumer at once.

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
# note()'s default: the reply says nothing about the account.
KEEP_ACCOUNT: object = object()
_NO_ACCOUNT_YET = object()

# A counter as consumers see it: (generation, value), or None (nothing heard
# in this generation). Opaque: store it and compare with == / != only.
type Version = tuple[int, int] | None


def backoff_seconds(base: float, failures: int, cap: float) -> float:
    """``base`` doubled for each failure in a row after the first, at most
    ``cap``. The exponent is capped too: ``2 ** n`` past ~1,024 failures (a
    week offline) no longer fits a float, and ``min()`` would come too late."""
    return min(base * 2 ** min(max(failures - 1, 0), 32), cap)


class RemoteChanges:
    def __init__(self) -> None:
        self._versions: dict[str, int | None] = {WORK: None, SCHEDULE: None}
        # Bumped whenever the account changes; part of every Version.
        self._generation = 0
        self._account: object = _NO_ACCOUNT_YET
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._wake: asyncio.Event | None = None
        # A request made before anyone waits is kept for the next wait.
        self._requested = False

    def version(self, kind: str) -> Version:
        with self._lock:
            value = self._versions.get(kind)
            return None if value is None else (self._generation, value)

    @property
    def generation(self) -> int:
        """Moves when another account signed in, or the account signed out."""
        with self._lock:
            return self._generation

    def note(
        self,
        work: int | None,
        schedule: int | None,
        account: object = KEEP_ACCOUNT,
    ) -> bool:
        """Record a reply's counters (None: no news, kept as it was) and the
        account it was sent as (``KEEP_ACCOUNT``: the reply can't say, e.g. it
        never reached the other end; None: signed out). An account other than
        the last one noted starts a new generation before the counters are
        recorded. True when anything moved, including the first value heard
        since start-up."""
        changed = False
        with self._lock:
            if account is not KEEP_ACCOUNT:
                if self._account is not _NO_ACCOUNT_YET and account != self._account:
                    self._generation += 1
                    self._versions = {WORK: None, SCHEDULE: None}
                    changed = True
                self._account = account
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
        self._pending: Version = None
        self._done_at = 0.0
        self._failures = 0
        self._retry_at = 0.0

    @property
    def version(self) -> Version:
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
        self._retry_at = self._clock() + backoff_seconds(
            self.RETRY_SECONDS, self._failures, self.RETRY_MAX_SECONDS
        )

    def reset(self) -> None:
        self._seen = _NEVER
        self._failures = 0
        self._retry_at = 0.0
