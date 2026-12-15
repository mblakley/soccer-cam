"""Route native B and Near candidates using the calibrated Near canvas."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from video_grouper.inference.near_detector import NearCanvas
    from video_grouper.inference.world_geometry import FieldGeometry


def route_hybrid_rows(
    b_rows: list,
    near_rows: list,
    geometry: FieldGeometry,
    canvas: NearCanvas,
) -> list[list]:
    """Return selector rows (x, y, score, size_px, source_id) for one frame.

    Nearby strong Near detections replace B in the region where Near is
    calibrated for the expected ball size. Strong uncorroborated B rows remain
    as attenuated alternatives. The original inputs retain their raw evidence.
    """
    if not geometry.valid or not near_rows:
        return [[*row[:4], 0] for row in b_rows]

    threshold = canvas.routing_diameter
    top, bottom = canvas.band_rows
    near = np.asarray(near_rows, dtype=float).reshape(-1, 3)
    near = near[(near[:, 2] >= 0.05) & (near[:, 1] >= top) & (near[:, 1] < bottom)]
    near_sizes = geometry.expected_ball_diameter_px(near[:, :2])
    near = near[np.isfinite(near_sizes) & (near_sizes >= threshold)]
    strong_near = near[near[:, 2] >= 0.30, :2]

    suppress = np.zeros(len(b_rows), dtype=bool)
    scores = np.asarray([row[2] for row in b_rows], dtype=float)
    if len(strong_near) and b_rows:
        xy = np.asarray([row[:2] for row in b_rows], dtype=float)
        sizes = geometry.expected_ball_diameter_px(xy)
        suppress = (
            np.isfinite(sizes)
            & (sizes >= threshold)
            & (xy[:, 1] >= top)
            & (xy[:, 1] < bottom)
        )
        backup = np.flatnonzero(suppress & (scores >= 0.30))
        distance = np.linalg.norm(xy[backup, None, :] - strong_near[None, :, :], axis=2)
        unmatched = backup[np.all(distance > 2 * threshold, axis=1)]
        scores[unmatched] *= 0.70
        suppress[unmatched] = False

    routed = [
        [row[0], row[1], float(scores[i]), row[3], 0]
        for i, row in enumerate(b_rows)
        if not suppress[i]
    ]
    routed.extend([*row, None, 1] for row in near.tolist())
    return routed
