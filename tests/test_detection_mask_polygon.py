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


def test_clip_far_wedge_removes_the_ground_wedge_and_keeps_the_lift():
    base = far_margin_polygon(POLY, 400.0)
    m = detection_mask_polygon(POLY, 400.0, clip_far_wedge=True)
    assert len(m) == 12
    # behind the right goal line, between the drawn end line and the rotated one
    wedge = (6600.0, 1000.0)
    assert _inside(base, wedge)
    assert not _inside(m, wedge)
    # the lift above the far corners stays (airborne / very far balls)
    for dome in ((6150.0, 450.0), (1530.0, 450.0), (3840.0, 400.0)):
        assert _inside(base, dome)
        assert _inside(m, dome)
    # inside the field nothing changes
    assert _inside(m, (3840.0, 1300.0))


def test_m1w_widens_lines_on_the_clipped_outline():
    diam = build_field_geometry(POLY).expected_ball_diameter_px(POLY[2:3])[0]
    m1w = detection_mask_polygon(POLY, 400.0, 1.0, True)
    assert _inside(m1w, (3840.0, 2040.0 + 0.6 * diam))
    assert not _inside(m1w, (6600.0, 1000.0))
