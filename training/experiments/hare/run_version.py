"""Record the effective run configuration and pin benchmarks to a clean checkout.

A recorded run also prints a line every minute: how long it has run, how much processor time it used and
the last thing it said through ``progress``. A stuck run shows by a processor time that stands still.
"""

import platform
import threading
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from training.cli import provenance

ROOT = Path(__file__).resolve().parents[3]
BEAT_S = 60.0
_now = {"at": "started", "beating": False}


def progress(text: str) -> None:
    """Say what the run is at; it is printed with the next line, so call it as often as you like."""
    _now["at"] = text


def _beat(begun: float) -> None:
    while True:
        time.sleep(BEAT_S)
        minutes = (time.monotonic() - begun) / 60
        used = time.process_time() / 60
        clock = time.strftime("%H:%M:%S")
        print(
            f"{clock} {minutes:.1f} min, {used:.1f} min of processor: {_now['at']}",
            flush=True,
        )


def _software():
    result = {"python": platform.python_version(), "platform": platform.platform()}
    for package in (
        "av",
        "numpy",
        "onnx",
        "onnxruntime",
        "onnxruntime-gpu",
        "opencv-python",
        "opencv-python-headless",
        "scipy",
        "torch",
    ):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            continue
    return result


def capture(args):
    """Measure the running checkout before creating any output files."""
    required = args.require_clean
    if required and not _now["beating"]:
        _now["beating"] = True
        threading.Thread(target=_beat, args=(time.monotonic(),), daemon=True).start()
    configs = {
        "arguments": {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        },
        "software": _software(),
    }
    if not (ROOT / ".git").exists():
        if required:
            raise RuntimeError("A recorded run needs a Git checkout")
        return {"code": None, "configs": configs, "unknown": ["checkout"]}
    result = provenance.build(repo=ROOT, configs=configs)
    if required and result["code"]["dirty"]:
        raise RuntimeError(
            "Commit or set aside outstanding changes before a recorded run"
        )
    return result


def check_unchanged(start):
    """Reject a benchmark whose revision changed before publishing its receipt."""
    if provenance.git_state(ROOT) != start["code"]:
        raise RuntimeError("The recorded checkout changed during processing")
