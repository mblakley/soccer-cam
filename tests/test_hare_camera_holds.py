"""The camera must not swing back to an expired observation during a long gap."""

import numpy as np
import pytest

from video_grouper.inference.continuity_recovery import expire_camera_hints


def test_hold_expiry_obeys_clock_and_preserves_rejected_destination():
    frames = np.arange(40, 68, 4)
    times = np.array([7.0, 9.0, 18.99, 19.0, 19.2, 19.4, 19.6])
    xy = np.tile([25.0, 12.0], (len(frames), 1))
    conf = np.array([1.0, 0.35, 0.35, 0.35, 1.0, 0.35, 0.35])
    xy[5, 0] = 125
    recovery = {
        "held_transfers": [
            {
                "departure_frame": 40,
                "guarded_until_exclusive": 64,
                "held_source_xy": [25.0, 12.0],
            }
        ],
        "chained_transfers": [],
    }
    pts, scores, expired = expire_camera_hints(frames, times, xy, conf, recovery, 12)
    assert expired == [52]
    assert np.isnan(pts[3]).all() and scores[3] == 0
    assert conf[3] == 0.35 and np.isfinite(xy).all()
    assert np.array_equal(xy[scores != 0], pts[scores != 0])
    assert np.array_equal(conf[scores != 0], scores[scores != 0])


def test_chained_hold_uses_original_departure_and_ignores_crowd_fallback():
    frames = np.arange(100, 124, 4)
    times = np.array([0.0, 4.0, 10.0, 16.1, 16.2, 17.0])
    xy = np.tile([100.0, 50.0], (len(frames), 1))
    conf = np.full(len(frames), 0.35)
    recovery = {
        "held_transfers": [],
        "chained_transfers": [
            {
                "start": 104,
                "held_until": 116,
                "anchor_xy": [100.0, 50.0],
                "crowd_fallback_through": 120,
            }
        ],
    }
    pts, _, expired = expire_camera_hints(frames, times, xy, conf, recovery, 12)
    assert expired == [112, 116]
    assert np.isnan(pts[3:5]).all() and np.isfinite(pts[5]).all()
    with pytest.raises(ValueError):
        expire_camera_hints(frames, times, xy, conf, recovery, float("inf"))
