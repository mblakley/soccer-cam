"""Optional publication veto for a stationary object well outside the field."""

from math import dist, isfinite

import cv2
import numpy as np


def eligible(claim, withheld_xy) -> bool:
    """Apply a forward veto only to its original coordinates at that frame.

    Callers still apply their usual evidence checks. A later repair at another
    location remains eligible, even when it replaces a withheld forward row.
    """
    return claim is not None and (
        withheld_xy is None or tuple(claim[:2]) != tuple(withheld_xy[:2])
    )


class ExteriorHold:
    """Observe forward claims in native order without modifying the tracker.

    diameter(xy) returns a local ball diameter in source pixels.
    stabilize(t, xy) maps source pixels to a registered two-dimensional point.
    Save a withheld claim's original xy externally if repairs can revisit it.
    """

    def __init__(self, polygon, diameter, stabilize):
        self._field = np.ascontiguousarray(polygon, dtype=np.float32).reshape(-1, 2)
        if len(self._field) < 3 or not np.isfinite(self._field).all():
            raise ValueError("Expected a calibrated field polygon")
        self._diameter = diameter
        self._stabilize = stabilize
        self._last_frame = -1
        self._last_time = float("-inf")
        self._anchor = None

    def observe(self, t, seconds, claim) -> bool:
        """True withholds only the current claim. Missing rows consume clock time."""
        seconds = float(seconds)
        if t <= self._last_frame or not isfinite(seconds) or seconds <= self._last_time:
            raise ValueError("Expected increasing native frames and presentation times")
        self._last_frame, self._last_time = t, seconds
        if claim is None:
            return False

        xy = tuple(map(float, claim[:2]))
        scale = float(self._diameter(xy))
        if (
            not isfinite(scale)
            or scale <= 0
            or cv2.pointPolygonTest(self._field, xy, True) > -8 * scale
        ):
            self._anchor = None
            return False

        try:
            point = self._stabilize(t, xy)
            x, y = map(float, point)
        except (TypeError, ValueError, ArithmeticError, np.linalg.LinAlgError):
            self._anchor = None
            return False
        if not isfinite(x) or not isfinite(y):
            self._anchor = None
            return False

        # Compare every point to the oldest one. Adjacent steps alone could
        # label a slowly moving object stationary indefinitely.
        if (
            self._anchor is None
            or seconds - self._previous > 0.16
            or dist((x, y), self._anchor) > scale
        ):
            self._anchor = (x, y)
            self._start = seconds
            self._count = 0
        self._previous = seconds
        self._count += 1
        return seconds - self._start >= 0.50 and self._count >= 4
