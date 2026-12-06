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

from video_grouper.inference import execution_report
from video_grouper.pipeline.base import StepContext

logger = logging.getLogger(__name__)

_alerted: set[tuple] = set()
_alerted_lock = threading.Lock()


async def report(
    ctx: StepContext,
    model: str,
    status: dict | None,
    recording: str,
    run: int | None = None,
) -> None:
    """Record ``status`` for ``model`` (``"field"`` or ``"phase"``) and, when it is a
    fallback, alert once per cause. ``run`` is the run's number (see
    ``execution_report.record``). Best-effort: never raises."""
    if status is None:
        return
    outcome = execution_report.record(ctx.storage_path, status, recording, model, run)
    if outcome == execution_report.STALE:
        return  # a newer run of this recording already reported
    if not status.get("gpu_fallback") or ctx.notify is None:
        return
    key = (
        model,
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
            await ctx.notify(
                f"{label[:1].upper()}{label[1:]} is running on the CPU",
                f"{recording}: {status.get('warning', '')} The dashboard shows the details.",
            )
        )
    except Exception as e:  # noqa: BLE001 - an alert must not fail the step
        logger.warning("%s: could not send the CPU fallback alert: %s", label, e)
    if not sent:
        with _alerted_lock:
            _alerted.discard(key)
