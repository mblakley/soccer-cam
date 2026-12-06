"""Where the last ball detection, field outline and phase detection ran, kept for
the dashboard.

``ball_detect`` writes the execution status of each run (see
``ball_detector.execution_status``) to ``<storage>/ball_detect_execution.json`` as
soon as the first frame has been inferred, and again at the end of the run. The
dashboard shows a banner while the latest record says the GPU was dropped. A later
run on the GPU replaces the record, which clears the banner.

Each write carries its run's number (``start_run``, in start order within the
process). A write from a run that started before the last recorded run of the
same recording is refused: a decode its caller abandoned keeps running, and its
late result must not replace a newer run's record. Field outline and
phase detection keep their own records (``field_detect_execution.json``,
``phase_detect_execution.json``) with ``providers.session_status``, the same way.

No onnxruntime import: the web app reads this file.
"""

from __future__ import annotations

import itertools
import json
import logging
import os
import tempfile
import threading
from datetime import UTC, datetime
from pathlib import Path

logger = logging.getLogger(__name__)

FILENAME = "ball_detect_execution.json"
# The models with a record, in banner order, and the step that runs each.
MODELS = {
    "ball": "ball detection",
    "field": "field outline",
    "phase": "phase detection",
}


_lock = threading.Lock()
# Run numbers, in the order runs start in this process (a counter, not a clock:
# a clock correction must not reorder runs). Only this process's runs need
# ordering: a decode its caller abandoned is a thread of this process, and ends
# with it. Kept for the life of the process, one int per recording and model.
_runs = itertools.count(1)
_latest: dict[tuple[str, str, str], int] = {}

# What ``record`` did.
WRITTEN, STALE, FAILED = "written", "stale", "failed"


def start_run() -> int:
    """A number for a run that starts now; later runs get larger numbers."""
    with _lock:
        return next(_runs)


def _path(storage_path: str | Path, model: str) -> Path:
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}")
    return Path(storage_path) / (
        FILENAME if model == "ball" else f"{model}_detect_execution.json"
    )


def record(
    storage_path: str | Path,
    status: dict,
    recording: str,
    model: str = "ball",
    run: int | None = None,
) -> str:
    """Replace ``model``'s record with ``status`` for ``recording`` (best-effort).

    ``run`` is the run's number from ``start_run()`` at its start (a new number
    when omitted: the newest run). Returns ``STALE``, writing nothing, when a
    run of ``recording`` that started later in this process is already
    recorded; ``FAILED`` when the file could not be written; else ``WRITTEN``.
    Only a stale write is not news: a failed one may hide a real fallback."""
    path = _path(storage_path, model)
    key = (os.path.abspath(str(storage_path)), model, recording)
    with _lock:
        if run is None:
            run = next(_runs)
        latest = _latest.get(key)
        if latest is not None and latest > run:
            logger.info(
                "detect: not recording an earlier %s run of %s: a run that "
                "started after it is already recorded",
                model,
                recording,
            )
            return STALE
        _latest[key] = run
        payload = {
            **status,
            "recording": recording,
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        # Written whole and renamed into place: a reader, or another process
        # writing the same record, sees one complete record or the other.
        return WRITTEN if _write(path, payload) else FAILED


def _write(path: Path, payload: dict) -> bool:
    tmp: str | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp, path)
        tmp = None
        return True
    except OSError as e:
        logger.warning("detect: could not record where detection ran: %s", e)
        return False
    finally:
        if tmp is not None:
            try:
                Path(tmp).unlink(missing_ok=True)
            except OSError:
                pass


def read(storage_path: str | Path, model: str = "ball") -> dict | None:
    """``model``'s latest record, or ``None`` when there is none or it is unreadable."""
    path = _path(storage_path, model)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as e:
        logger.warning("detect: unreadable %s: %s", path, e)
        return None
    return data if isinstance(data, dict) else None
