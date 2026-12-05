"""The detection mask's polygon variants (EXP-MASK-1)."""

import cv2
import numpy as np

from video_grouper.inference.iso_warp import detection_mask_polygon, far_margin_polygon
from video_grouper.inference.world_geometry import build_field_geometry

# A perspective field outline in an 8K frame: 0-4 near touchline, 5-9 far touchline.
NEAR = [[300, 1900], [2000, 2000], [3840, 2040], [5680, 2000], [7380, 1900]]
FAR = [[6200, 700], [5000, 680], [3840, 675], [2680, 680], [1480, 700]]
POLY = np.asarray(NEAR + FAR, float)


def _inside(poly, pt):
    return cv2.pointPolygonTest(poly.astype(np.float32), pt, False) > 0


def test_defaults_are_the_far_margin_polygon():
    assert np.allclose(
        detection_mask_polygon(POLY, 400.0), far_margin_polygon(POLY, 400.0)
    )


def test_line_margin_recovers_a_ball_on_the_near_touchline():
    diam = build_field_geometry(POLY).expected_ball_diameter_px(POLY[2:3])[0]
    ball = (3840.0, 2040.0 + 0.6 * diam)
    assert not _inside(detection_mask_polygon(POLY, 400.0), ball)
    assert _inside(detection_mask_polygon(POLY, 400.0, 1.0), ball)
    # two diameters out stays masked at a one-diameter margin
    assert not _inside(
        detection_mask_polygon(POLY, 400.0, 1.0), (3840.0, 2040.0 + 2 * diam)
    )


def test_line_margin_leaves_the_far_touchline_alone():
    base = far_margin_polygon(POLY, 400.0)
    m1 = detection_mask_polygon(POLY, 400.0, 1.0)
    assert np.allclose(m1[6:9], base[6:9])


def test_clip_far_wedge_keeps_far_corners_on_the_end_lines():
    m = detection_mask_polygon(POLY, 400.0, clip_far_wedge=True)
    for far, near in ((5, 4), (9, 0)):
        a, b = POLY[near], POLY[far]
        cross = (b[0] - a[0]) * (m[far, 1] - a[1]) - (b[1] - a[1]) * (m[far, 0] - a[0])
        assert abs(cross) < 1e-6 * np.linalg.norm(b - a) ** 2
        assert m[far, 1] == far_margin_polygon(POLY, 400.0)[far, 1]
    # the control's wedge behind the right end line, near the far corner, is gone
    wedge = (6150.0, 600.0)
    assert _inside(far_margin_polygon(POLY, 400.0), wedge)
    assert not _inside(m, wedge)
