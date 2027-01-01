"""The phone app's straightening (mobile/live-sender) is the repo's own camera model.

``dewarp_points.txt`` holds points computed here with ``cylindrical_view``; the app's ``Checks.java``
(mobile/live-sender/test.sh) must give the same ones. This test keeps the file true to the Python side.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from video_grouper.inference import cylindrical_view as cv

POINTS = (
    Path(__file__).parents[1] / "mobile" / "live-sender" / "test" / "dewarp_points.txt"
)


def repo_source(across, yaw, down, tilt, x, y):
    """Where cylindrical_view samples a 7680x2160 panorama for view point (x, y) in -1..1."""
    half = math.tan(math.radians(across) / 2)
    ray = np.array([x * half, y * half * 9 / 16, 1.0])
    ray /= np.linalg.norm(ray)
    # The repo aims by a point of the picture: find the one that lies at this yaw and pitch.
    level = cv._vec(math.radians(yaw), math.radians(down))
    ax, ay, az = cv._rx(math.radians(tilt), *level)
    source_yaw = math.degrees(math.atan2(ax, az))
    p = cv.CylindricalViewParams(
        src_w=7680,
        src_h=2160,
        src_hfov_deg=180.0,
        out_w=1920,
        out_h=1080,
        view_hfov_deg=across,
        view_pitch_deg=math.degrees(math.atan2(ay, math.hypot(ax, az))),
        mount_tilt_deg=tilt,
        # The repo's pitch has the opposite sense (see render._solve_framing): turn it round.
        view_pitch_offset_deg=2 * down,
    )
    mx, my = cv._project(p, source_yaw, *(np.array([v]) for v in ray))
    return float(mx[0]) / 7680, float(my[0]) / 2160


def rows():
    text = POINTS.read_text(encoding="utf-8")
    return [line.split() for line in text.splitlines() if not line.startswith("#")]


@pytest.mark.parametrize("row", rows())
def test_points_are_the_repo_models(row):
    across, yaw, down, tilt, x, y, u, v = map(float, row)
    assert repo_source(across, yaw, down, tilt, x, y) == pytest.approx((u, v), abs=2e-6)
