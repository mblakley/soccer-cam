"""The tray starts without the libraries its bundle leaves out."""

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("PyQt6")

ROOT = Path(__file__).resolve().parents[1]

START = """
import importlib.abc, sys

class LeftOut(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] in {left_out!r}:
            raise ModuleNotFoundError(f"No module named {{name!r}}", name=name)

sys.meta_path.insert(0, LeftOut())
import video_grouper.tray.main
"""


def _left_out() -> list[str]:
    """The names in SoccerCam.spec's exclude lists, read without running it."""
    spec = ast.parse(
        (ROOT / "video_grouper" / "installer" / "SoccerCam.spec").read_text("utf-8")
    )
    return [
        name.value
        for node in spec.body
        if isinstance(node, ast.Assign)
        and node.targets[0].id in ("TRAINING_EXCLUDES", "TRAY_EXCLUDES")
        for name in ast.walk(node.value)
        if isinstance(name, ast.Constant)
    ]


def test_the_tray_starts_without_what_its_bundle_leaves_out(tmp_path):
    left_out = _left_out()
    assert {"av", "cv2", "onnxruntime", "scipy", "torch"} <= set(left_out)
    done = subprocess.run(
        [sys.executable, "-c", START.format(left_out=left_out)],
        cwd=ROOT,
        env={**os.environ, "LOCALAPPDATA": str(tmp_path)},
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr[-2000:]
