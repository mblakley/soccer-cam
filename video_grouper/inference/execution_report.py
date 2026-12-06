"""Where the last ball detection, field outline and phase detection ran, kept for
the dashboard.

``ball_detect`` writes the execution status of each run (see
``ball_detector.execution_status``) to ``<storage>/ball_detect_execution.json`` as
soon as the first frame has been inferred, and again at the end of the run. The
dashboard shows a banner while the latest record says the GPU was dropped. A later
run on the GPU replaces the record, which clears the banner.

Each write carries the time its run started. A write from a run that started
before the last recorded run of the same recording is refused: a decode its
caller abandoned keeps running, and its late result must not replace a newer
run's record. Field outline and
phase detection keep their own records (``field_detect_execution.json``,
``phase_detect_execution.json``) with ``providers.session_status``, the same way.

No onnxruntime import: the web app reads this file.
"""

from __future__ import annotations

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


# Recordings whose latest run start is kept in a record, at most.
_RUNS_KEPT = 50
_lock = threading.Lock()


def now() -> str:
    """A run's start time, in the form ``record`` compares."""
    return datetime.now(UTC).isoformat(timespec="microseconds")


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
    started: str | None = None,
) -> bool:
    """Replace ``model``'s record with ``status`` for ``recording`` (best-effort).

    ``started`` is when the run began (``now()`` at its start; the write time
    when omitted). Returns False, writing nothing, when a run of ``recording``
    that started later has already been recorded, or when the write failed."""
    path = _path(storage_path, model)
    started = started or now()
    with _lock:
        prev = read(storage_path, model) or {}
        kept = prev.get("runs")
        runs: dict = kept if isinstance(kept, dict) else {}
        latest = runs.get(recording)
        if isinstance(latest, str) and latest > started:
            logger.info(
                "detect: not recording a %s run of %s that started at %s: a run "
                "started at %s is already recorded",
                model,
                recording,
                started,
                latest,
            )
            return False
        runs = {k: v for k, v in runs.items() if k != recording}
        runs[recording] = started
        runs = dict(sorted(runs.items(), key=lambda kv: str(kv[1]))[-_RUNS_KEPT:])
        payload = {
            **status,
            "recording": recording,
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
            "started": started,
            "runs": runs,
        }
        return _write(path, payload)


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
