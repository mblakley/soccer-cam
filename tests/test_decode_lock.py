"""The per-game decode lock (video_grouper.inference.decode_lock)."""

from __future__ import annotations

import asyncio

import pytest

from video_grouper.inference import decode_lock


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(decode_lock, "_HELD", {})


def test_one_holder_per_game():
    a = decode_lock.try_hold("g1")
    assert a and decode_lock.try_hold("g1") is None
    assert decode_lock.try_hold("g2")  # another game
    a.release()
    assert decode_lock.try_hold("g1")


def test_a_stage_releases_only_its_own_hold():
    hold = decode_lock.try_hold("g1")
    hold.pass_to("thread")
    hold.release_at("caller")
    assert decode_lock.decode_busy("g1")
    hold.release_at("thread")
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


def test_a_decode_threads_hold_is_never_taken_over():
    """Its thread still runs, whatever happened to the loop that started it."""

    async def take():
        hold = decode_lock.try_hold("g1")
        hold.pass_to("thread")

    loop = asyncio.new_event_loop()
    loop.run_until_complete(take())
    loop.close()
    assert decode_lock.decode_busy("g1")
    assert decode_lock.try_hold("g1") is None


@pytest.mark.asyncio
async def test_run_holding_releases_after_the_decode_even_if_the_caller_left():
    import threading

    go = threading.Event()
    hold = decode_lock.try_hold("g1")
    waiting = asyncio.ensure_future(decode_lock.run_holding(hold, lambda: go.wait(5)))
    await asyncio.sleep(0.05)
    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting
    assert decode_lock.decode_busy("g1")  # the thread still decodes
    go.set()
    for _ in range(100):
        if not decode_lock.decode_busy("g1"):
            break
        await asyncio.sleep(0.01)
    assert not decode_lock.decode_busy("g1")


@pytest.mark.asyncio
async def test_wait_hold_waits_then_takes_it(monkeypatch):
    monkeypatch.setattr(decode_lock, "WAIT_POLL_SECONDS", 0.01)
    first = decode_lock.try_hold("g1")
    waiter = asyncio.ensure_future(decode_lock.wait_hold("g1", "test"))
    await asyncio.sleep(0.05)
    assert not waiter.done()
    first.release()
    assert await asyncio.wait_for(waiter, 5)
