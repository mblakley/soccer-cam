"""Report where field outline and phase detection ran (``providers.session_status``).

Ball detection has its own report (``ball_detect``). For the other models a CPU
fallback does not stop the step (the recording is still processed, only slower),
but it is not left to a log line either: the status goes into the step's output,
into the dashboard record (``execution_report``, which shows the banner), and into
one alert per cause per process.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING

from video_grouper.inference import execution_report

if TYPE_CHECKING:
    from video_grouper.pipeline.base import StepContext

logger = logging.getLogger(__name__)

_alerted: set[tuple] = set()
_alerted_lock = threading.Lock()


async def report(
    ctx: StepContext,
    model: str,
    status: dict | None,
    recording: str,
    *,
    record: bool = True,
) -> None:
    """Record ``status`` for ``model`` (``"field"`` or ``"phase"``) and, when it is a
    fallback, alert once per cause, whether or not the record could be written.
    ``record=False`` when the caller already recorded it (the phase step records
    from its decode thread, under the game's decode lock). Best-effort: never
    raises."""
    if status is None:
        return
    if record:
        execution_report.record(ctx.storage_path, status, recording, model)
    await alert(ctx.notify, model, status, recording)


# An alert to the camera manager: (title, message) -> whether it was sent.
Notify = Callable[[str, str], Awaitable[bool]]


async def alert(
    notify: Notify | None, model: str, status: dict | None, recording: str
) -> None:
    """When ``status`` is a fallback, alert once per cause per process (sent
    again later if this send failed). Best-effort: never raises. Also used by
    game-start detection, which runs outside the pipeline steps."""
    if status is None or not status.get("gpu_fallback") or notify is None:
        return
    key = (
        model,
        status.get("cause"),
        tuple(status.get("requested_gpu") or ()),
        tuple(status.get("providers") or ()),
    )
    with _alerted_lock:
        if key in _alerted:
            return
        _alerted.add(key)
    label = execution_report.MODELS[model]
    sent = False
    try:
        sent = bool(
            await notify(
                f"{label[:1].upper()}{label[1:]} is running on the CPU",
                f"{recording}: {status.get('warning', '')} The dashboard shows the details.",
            )
        )
    except Exception as e:  # noqa: BLE001 - an alert must not fail the caller
        logger.warning("%s: could not send the CPU fallback alert: %s", label, e)
    if not sent:
        with _alerted_lock:
            _alerted.discard(key)
