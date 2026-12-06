"""Where the last ball detection, field outline and phase detection ran, kept for
the dashboard.

``ball_detect`` writes the execution status of each run (see
``ball_detector.execution_status``) to ``<storage>/ball_detect_execution.json`` as
soon as the first frame has been inferred, and again at the end of the run. The
dashboard shows a banner while the latest record says the GPU was dropped. A later
run on the GPU replaces the record, which clears the banner.

Game-start detection writes its record from the decode thread while it holds
the game's decode lock (``phase_game_start``), so a decode its caller abandoned
never writes after a newer one of the same game. Field outline and phase
detection keep their own records (``field_detect_execution.json``,
``phase_detect_execution.json``) with ``providers.session_status``, but write
them once per run, when it ends (a run that raised included), not during it:
while a long phase run is going, the banner still shows the previous run's
record.

No onnxruntime import: the web app reads this file.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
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


def _path(storage_path: str | Path, model: str) -> Path:
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}")
    return Path(storage_path) / (
        FILENAME if model == "ball" else f"{model}_detect_execution.json"
    )


def record(
    storage_path: str | Path, status: dict, recording: str, model: str = "ball"
) -> bool:
    """Replace ``model``'s record with ``status`` for ``recording`` (best-effort).

    Returns whether it was written. Written whole and renamed into place: a
    reader, or another process writing the same record, sees one complete
    record or the other."""
    payload = {
        **status,
        "recording": recording,
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    return _write(_path(storage_path, model), payload)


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
