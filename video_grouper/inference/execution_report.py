"""Where the last ball detection ran, kept for the dashboard.

``ball_detect`` writes the execution status of each run (see
``ball_detector.execution_status``) to ``<storage>/ball_detect_execution.json`` as
soon as the first frame has been inferred, and again at the end of the run. The
dashboard shows a banner while the latest record says the GPU was dropped. A later
run on the GPU replaces the record, which clears the banner.

No onnxruntime import: the web app reads this file.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import UTC, datetime
from pathlib import Path

logger = logging.getLogger(__name__)

FILENAME = "ball_detect_execution.json"


def record(storage_path: str | Path, status: dict, recording: str) -> None:
    """Replace the record with ``status`` for ``recording`` (best-effort)."""
    path = Path(storage_path) / FILENAME
    payload = {
        **status,
        "recording": recording,
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    tmp = path.with_suffix(".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    except OSError as e:
        logger.warning("detect: could not record where detection ran: %s", e)


def read(storage_path: str | Path) -> dict | None:
    """The latest record, or ``None`` when there is none or it is unreadable."""
    path = Path(storage_path) / FILENAME
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as e:
        logger.warning("detect: unreadable %s: %s", path, e)
        return None
    return data if isinstance(data, dict) else None
