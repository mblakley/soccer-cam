"""Work that must keep moving, so a standstill can be noticed from outside.

A graphics driver can stop inside one call and never return, holding Python's
interpreter lock: then no thread of the process can notice or end it. So the child
process says when such work starts, goes on and ends, and the service ends a child
that stands still in between (``pipeline/step_process.py``). Elsewhere these calls do
nothing."""

import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager

_SAY_EVERY_SECONDS = 1.0

_lock = threading.Lock()
_send: Callable[[int], None] | None = None
_running = 0
_said = 0.0


def report_to(send: Callable[[int], None]) -> None:
    """Hand ``send`` how much watched work is running, at each start and end and
    about once a second while it goes on."""
    global _send
    _send = send


@contextmanager
def watched() -> Iterator[None]:
    """Work that calls :func:`moved` as it goes on, or takes seconds in all."""
    _change(1)
    try:
        yield
    finally:
        _change(-1)


def moved() -> None:
    """The watched work got further."""
    global _said
    if _send is None:
        return
    now = time.monotonic()
    with _lock:
        if now - _said < _SAY_EVERY_SECONDS:
            return
        _said = now
        _send(_running)


def _change(by: int) -> None:
    global _running
    with _lock:
        _running += by
        if _send is not None:
            _send(_running)
