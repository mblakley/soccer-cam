"""Run background work at below-normal process priority, then restore it.

The service shares the camera manager's own PC. With ``[PIPELINE]
step_priority = below_normal`` (off by default; DECISIONS 2026-12-06, proposed)
the whole process drops to below-normal priority while a step runs, so the PC's
own apps come first and the step loses time to them under contention. On Windows the
priority class belongs to the process, so it reaches every thread, including
the decoder's and the inference library's own.

Steps can overlap (``[PIPELINE].gpu_concurrency``), so a reference count keeps
the lower priority until the last of them ends. Elsewhere this is a no-op:
on Linux a niceness can't be raised back without privileges.
"""

from __future__ import annotations

import contextlib
import logging
import sys
import threading
from collections.abc import Iterator

logger = logging.getLogger(__name__)

BELOW_NORMAL_PRIORITY_CLASS = 0x4000

_lock = threading.Lock()
_holders = 0
_restore_to: int | None = None


if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    _kernel32.GetPriorityClass.argtypes = [wintypes.HANDLE]
    _kernel32.GetPriorityClass.restype = wintypes.DWORD
    _kernel32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    _kernel32.SetPriorityClass.restype = wintypes.BOOL

    def _get() -> int:
        value = _kernel32.GetPriorityClass(_kernel32.GetCurrentProcess())
        if not value:
            raise ctypes.WinError(ctypes.get_last_error())
        return int(value)

    def _set(value: int) -> None:
        if not _kernel32.SetPriorityClass(_kernel32.GetCurrentProcess(), value):
            raise ctypes.WinError(ctypes.get_last_error())

    SUPPORTED = True
else:
    SUPPORTED = False

    def _get() -> int:
        raise NotImplementedError

    def _set(value: int) -> None:
        raise NotImplementedError


@contextlib.contextmanager
def below_normal_priority(reason: str) -> Iterator[None]:
    """Hold the process at below-normal priority for the block.

    The previous priority comes back when the last holder leaves, on success,
    an exception or a cancellation alike.
    """
    global _holders, _restore_to
    if not SUPPORTED:
        yield
        return
    with _lock:
        if _holders == 0:
            previous = _get()
            if previous != BELOW_NORMAL_PRIORITY_CLASS:
                _set(BELOW_NORMAL_PRIORITY_CLASS)
                _restore_to = previous
                logger.info(
                    "%s: running at below-normal priority so the PC's own apps come first",
                    reason,
                )
        _holders += 1
    try:
        yield
    finally:
        with _lock:
            _holders -= 1
            if _holders == 0 and _restore_to is not None:
                _set(_restore_to)
                _restore_to = None
                logger.info("%s: priority restored", reason)
