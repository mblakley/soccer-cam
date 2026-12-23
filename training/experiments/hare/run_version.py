"""Record the effective run configuration and pin benchmarks to a clean checkout."""

import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from training.cli import provenance

ROOT = Path(__file__).resolve().parents[3]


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
