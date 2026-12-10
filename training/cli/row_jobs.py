"""Shared pieces of the detection-row jobs (``b_person_rows``, ``near_band_detect``): the frames a
run is asked for, and the record of where and from which code it ran.

The jobs run from a ``git archive`` export that carries the commit in a ``REVISION`` file (an
export is clean by construction), or from a checkout, where git gives the commit and whether
the tree differs from it.
"""

import datetime
import hashlib
import json
import platform
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def wanted_frames(frames_path, start, end, stride):
    """The global frames a run reads: the json list at ``frames_path`` (sorted, distinct), or
    ``range(start, end, stride)`` with ``start`` on the stride grid. Exactly one form is given."""
    if frames_path is not None:
        if start is not None or end is not None:
            raise SystemExit("give --frames or --start/--end, not both")
        frames = sorted({int(f) for f in json.loads(Path(frames_path).read_bytes())})
        if not frames or frames[0] < 0:
            raise SystemExit("--frames must list global frames, at least one")
        return frames
    if start is None or end is None:
        raise SystemExit("give --frames or --start and --end")
    if start % stride or end <= start:
        raise SystemExit("start must be on the stride grid and before end")
    return list(range(start, end, stride))


def code_state(root=ROOT):
    """``{"commit", "dirty", "source"}`` of the code this process runs."""
    revision = root / "REVISION"
    if revision.exists():
        return {
            "commit": revision.read_text().strip(),
            "dirty": False,
            "source": "export",
        }
    try:
        commit = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            check=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain"],
            capture_output=True,
            check=True,
            text=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None, "source": "unknown"}
    return {"commit": commit, "dirty": bool(status.strip()), "source": "git"}


def run_record(frames_path=None):
    """Where, when and from which code a run ran, and the hash of its frames file if any."""
    record = {
        "code": code_state(),
        "machine": platform.node(),
        "utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
    }
    if frames_path is not None:
        record["frames_file_sha256"] = hashlib.sha256(
            Path(frames_path).read_bytes()
        ).hexdigest()
    return record
