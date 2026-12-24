"""A held-up event loop is logged with what it was doing."""

import asyncio
import time

import pytest

from video_grouper.utils.loop_watch import LoopWatch


def _hold_up():
    time.sleep(0.5)


@pytest.mark.asyncio
async def test_a_freeze_is_logged_with_the_code_that_caused_it(caplog):
    with LoopWatch(freeze_seconds=0.2, interval=0.01):
        await asyncio.sleep(0.1)
        assert not caplog.records
        _hold_up()
        await asyncio.sleep(0.2)
    text = caplog.text
    assert "_hold_up" in text
    assert "was held up for" in text
