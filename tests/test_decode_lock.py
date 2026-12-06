"""The per-game decode lock (video_grouper.inference.decode_lock).

No wall-clock waits: a decode thread is a ``threading.Event`` the test sets, and
its end is awaited by shutting its private executor down (which returns once the
thread's ``finally`` has run)."""

from __future__ import annotations

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from video_grouper.inference import decode_lock


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(decode_lock, "_HELD", {})


@pytest.fixture
def executor():
    """A private executor; a test makes it its loop's default (``_use``), so it
    can wait for its decode thread to end."""
    ex = ThreadPoolExecutor(max_workers=1)
    yield ex
    ex.shutdown(wait=True)


def _use(executor: ThreadPoolExecutor) -> None:
    asyncio.get_running_loop().set_default_executor(executor)


async def _yield(times: int = 3) -> None:
    for _ in range(times):
        await asyncio.sleep(0)


def test_one_holder_per_game():
    a = decode_lock.try_hold("g1")
    assert a and decode_lock.try_hold("g1") is None
    assert decode_lock.try_hold("g2")  # another game
    a.release()
    assert decode_lock.try_hold("g1")


def test_a_stage_releases_only_its_own_hold():
    hold = decode_lock.try_hold("g1")
    hold.pass_to("task")
    hold.release_at("caller")
    assert decode_lock.decode_busy("g1")
    hold.release_at("task")
    assert not decode_lock.decode_busy("g1")


def test_a_hold_left_on_a_closed_loop_is_taken_over():
    """Code holding the lock on an event loop that then closed never lets go
    (its finally blocks and callbacks never run); the next caller takes it."""

    async def take():
        return decode_lock.try_hold("g1")

    loop = asyncio.new_event_loop()
    left = loop.run_until_complete(take())
    loop.close()
    assert left and not decode_lock.decode_busy("g1")
    assert decode_lock.try_hold("g1")


def test_a_running_decode_thread_is_never_taken_over():
    """Its thread still runs, whatever happened to the loop that started it."""

    async def take():
        hold = decode_lock.try_hold("g1")
        hold._queue_job()
        assert hold._start_job()  # a worker thread is running it

    loop = asyncio.new_event_loop()
    loop.run_until_complete(take())
    loop.close()
    assert decode_lock.decode_busy("g1")
    assert decode_lock.try_hold("g1") is None


@pytest.mark.asyncio
async def test_the_owner_keeps_it_after_the_decode_until_it_saved(executor):
    """The decode returning does not free the lock: its owner saves the phases
    first, so no other decode of the game runs or saves in between."""
    _use(executor)
    hold = decode_lock.try_hold("g1")
    assert await decode_lock.run_holding(hold, lambda: "phases") == "phases"
    assert decode_lock.decode_busy("g1")  # saving
    assert decode_lock.try_hold("g1") is None
    hold.release_at("caller")
    assert not decode_lock.decode_busy("g1")


@pytest.mark.asyncio
async def test_an_owner_that_left_leaves_the_lock_to_the_decode_thread(executor):
    """A timed-out or cancelled owner lets go; the thread it left running keeps
    the lock until it ends, then frees it."""
    _use(executor)
    go = threading.Event()
    started = threading.Event()

    def decode():
        started.set()
        go.wait(30)

    hold = decode_lock.try_hold("g1")

    async def owner():
        try:
            await decode_lock.run_holding(hold, decode)
        finally:
            hold.release_at("caller")

    waiting = asyncio.ensure_future(owner())
    while not started.is_set():
        await asyncio.sleep(0)
    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting
    assert decode_lock.decode_busy("g1")  # the thread still decodes
    assert decode_lock.try_hold("g1") is None
    go.set()
    executor.shutdown(wait=True)  # the decode thread has ended
    assert not decode_lock.decode_busy("g1")
    assert decode_lock.try_hold("g1")


@pytest.mark.asyncio
async def test_a_decode_that_raises_still_lets_the_owner_release(executor):
    _use(executor)
    hold = decode_lock.try_hold("g1")

    def decode():
        raise RuntimeError("no video")

    with pytest.raises(RuntimeError):
        await decode_lock.run_holding(hold, decode)
    assert decode_lock.decode_busy("g1")
    hold.release_at("caller")
    assert not decode_lock.decode_busy("g1")


@pytest.mark.asyncio
async def test_wait_hold_waits_then_takes_it():
    """Woken by the release itself (no polling)."""
    first = decode_lock.try_hold("g1")
    waiter = asyncio.ensure_future(decode_lock.wait_hold("g1", "test"))
    await _yield()
    assert not waiter.done()
    first.release()
    await _yield()
    assert waiter.done() and waiter.result().held


@pytest.mark.asyncio
async def test_wait_hold_gives_up_after_its_limit(monkeypatch):
    monkeypatch.setattr(decode_lock, "WAIT_LIMIT_SECONDS", 0)
    assert decode_lock.try_hold("g1")
    with pytest.raises(decode_lock.DecodeBusy, match="over"):
        await decode_lock.wait_hold("g1", "test")


def test_a_job_queued_on_a_closed_loop_does_not_keep_the_game_locked():
    """The executor never started the job (it dropped it at shutdown) and the
    loop that would have cleaned up is closed: the next caller takes the lock,
    and the job, should it still start, does not run under it."""

    async def take():
        hold = decode_lock.try_hold("g1")
        hold._queue_job()  # submitted, never started
        hold.release_at("caller")
        return hold

    loop = asyncio.new_event_loop()
    left = loop.run_until_complete(take())
    loop.close()
    assert not decode_lock.decode_busy("g1")
    assert decode_lock.try_hold("g1") is not None
    assert left._start_job() is False


@pytest.mark.asyncio
async def test_a_cancelled_owner_keeps_the_lock_until_its_push_ends():
    """A save or push started under the hold holds it until it ends, even when
    its owner is cancelled meanwhile: a later decode's phases are never
    overtaken by it."""
    hold = decode_lock.try_hold("g1")
    pushing = asyncio.Event()
    done = asyncio.Event()

    async def push():
        pushing.set()
        await done.wait()

    async def owner():
        try:
            await decode_lock.finish_holding(hold, push())
        finally:
            hold.release_at("caller")

    task = asyncio.create_task(owner())
    await pushing.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert decode_lock.decode_busy("g1")  # the push is still going
    done.set()
    await _yield()
    assert not decode_lock.decode_busy("g1")
