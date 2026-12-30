"""Spectators, coaches and corner flags that were tracked as if they were players.

They stand outside the field. Distance errors are large on the far side, so there they can
appear a few metres inside the line. Nearer the camera, someone standing on a line is
usually a player: waiting for a throw-in, or defending a corner on the goal line. A track can also hold a player first and a
spectator later, so the answer is given for every sample and not only for the track.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BystanderRules:
    outside_m: float = 1.0  # typically further outside the field than this: not playing
    far_m: float = 4.5  # people beyond the far touchline can appear this far inside it
    corner_m: tuple[float, float] = (10.0, 1.5)  # the same from far line and goal line
    still_m: float = 4.0  # area covered in a stretch by someone who is only standing
    stretch_s: float = 10.0  # players also stand still for a shorter time
    most: float = 0.5  # with more of the track than this standing, all of it is dropped


def inside(places, length_m, width_m):
    """Distance to the nearest line, negative outside the field."""
    x, y = np.asarray(places, float).T
    return np.min(np.c_[x, length_m - x, y, width_m - y], axis=1)


def _standing(places, length_m, width_m, rules):
    low, high = np.percentile(places, [10, 90], axis=0)
    if np.hypot(*(high - low)) >= rules.still_m:
        return False
    far = width_m - np.median(places[:, 1])
    outside = -np.median(inside(places, length_m, width_m))
    in_corner = far < rules.corner_m[0] and outside > -rules.corner_m[1]
    return far < rules.far_m or in_corner or outside > rules.outside_m


def bystanding(frames, places, fps, length_m, width_m, rules=BystanderRules()):
    """Mask of the samples that show a bystander.

    ``places`` are field positions in metres, one per entry of ``frames``, with y = 0 on
    the touchline nearest the camera.
    """
    frames, places = np.asarray(frames), np.asarray(places, float)
    outside = -np.median(inside(places, length_m, width_m))
    if outside > rules.outside_m or _standing(places, length_m, width_m, rules):
        return np.ones(len(frames), bool)
    mask = np.zeros(len(frames), bool)
    span = rules.stretch_s * fps
    ends = np.searchsorted(frames, frames + span, side="right")
    for start, end in enumerate(ends):
        if frames[-1] - frames[start] < span:
            break
        window = slice(start, end)
        if _standing(places[window], length_m, width_m, rules):
            mask[window] = True
    return np.ones(len(frames), bool) if mask.mean() > rules.most else mask
