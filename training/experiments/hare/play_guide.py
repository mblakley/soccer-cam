"""Aim at play using real player samples and corroborated moving ball detections.

This is a camera preference, never an input to the tracker. The detector can
continue to search on either side of a gap. A new detection must earn its way
back into the camera even when it arrived through retrospective recovery.
"""

from dataclasses import replace

import cv2
import numpy as np

from video_grouper.inference.experiment_framer import SRC_HFOV


def _actors(boxes, polygon):
    """Foot positions, apparent heights and signed distances from the field."""
    if not boxes:
        return np.empty((0, 4))
    b = np.asarray(boxes, dtype=float)
    x, y = (b[:, 0] + b[:, 2]) / 2, b[:, 3]
    h = np.maximum(y - b[:, 1], 1.0)
    dist = [
        cv2.pointPolygonTest(polygon, (float(u), float(v)), True)
        for u, v in zip(x, y, strict=True)
    ]
    return np.column_stack((x, y, h, dist))


def _median(values, weights):
    order = np.argsort(values)
    total = np.cumsum(weights[order])
    return values[order[np.searchsorted(total, total[-1] * 0.5)]]


def _group(actors, neighbors, unit):
    """Discount persistent sideline figures before locating an active group."""
    if not len(actors):
        return None
    x, y, h, field_distance = actors.T
    distances = []
    for other in neighbors:
        if not len(other):
            continue
        delta = actors[:, None, :2] - other[None, :, :2]
        dh = (h[:, None] - other[:, 2]) / 2
        d = np.sqrt(np.sum(delta**2, axis=2) + dh**2)
        distances.append(np.min(d, axis=1) / np.maximum(h, 20 * unit))
    mobility = (
        np.minimum(1.0, np.median(distances, axis=0) / 1.5) ** 2
        if distances
        else np.ones(len(actors))
    )
    field = np.clip(0.6 + field_distance / np.maximum(h, 40 * unit), 0, 1)
    mass = mobility * field
    delta = actors[:, None, :2] - actors[None, :, :2]
    # The neighborhood of a far-side player should shrink along with the player.
    distance2 = np.sum(delta**2, axis=2) / (h[:, None] * h[None, :])
    weights = mass * (0.5 + np.exp(-distance2 / 32.0) @ mass)
    if weights.sum() > 1.0:
        return np.array([_median(x, weights), _median(y, weights)])
    # Set pieces can be stationary. Do not fall back to the crowd outside the field.
    on_pitch = actors[field_distance > -80 * unit]
    return np.median(on_pitch[:, :2], axis=0) if len(on_pitch) else None


def _moving_detections(times, detections, unit):
    """Reject isolated peaks, stationary props and discontinuous transfers."""
    points = np.asarray(
        [
            r[0][:2] if len(r) == 1 and r[0][2] >= 0.3 else [np.nan, np.nan]
            for r in detections
        ],
        dtype=float,
    )
    eligible = np.zeros(len(times), dtype=bool)
    good = np.flatnonzero(np.all(np.isfinite(points), axis=1))
    for i in good:
        span = good[np.abs(times[good] - times[i]) <= 0.6]
        if len(span) < 3:
            continue
        dt = np.diff(times[span])
        xy = points[span]
        speed = np.linalg.norm(np.diff(xy, axis=0), axis=1) / dt
        if np.max(dt) > 0.45 or np.max(speed) > 45 * unit:
            continue
        # A small stationary wobble at a high score is still a poor reason to pan.
        eligible[i] = np.linalg.norm(xy[-1] - xy[0]) >= 0.5 * unit
    return points, eligible


class PlayGuide:
    """A bounded guide for one recording. Time is the actual source PTS in seconds."""

    def __init__(self, seconds, person_step):
        self.clock = np.asarray(seconds, dtype=float)
        if (
            self.clock.ndim != 1
            or not len(self.clock)
            or not np.isfinite(self.clock).all()
            or np.any(np.diff(self.clock) <= 0)
            or person_step < 4
            or person_step % 4
        ):
            raise ValueError("Need increasing source times and aligned person samples")
        self.step = person_step

    @staticmethod
    def configure(cfg):
        # A fixed wide shot keeps the context of the pass while identity is uncertain.
        return replace(
            cfg,
            lens_min_deg=66.0,
            lens_max_deg=66.0,
            lens_lost_deg=66.0,
            pan_dead_zone=0.24,
            tilt_dead_zone=0.15,
            lost_weight=0.4,
            pan_speed_deg_s=18.0,
            pan_accel_deg_s2=14.0,
            tilt_speed_deg_s=5.0,
            tilt_accel_deg_s2=8.0,
            side_margin_deg=5.0,
            max_blank=0.004,
        )

    def aim(self, clipped, polygon, begin, end):
        """Compute a single target per picture. Ignore repeated proxy measurements."""
        width, height = clipped["src_w"], clipped["src_h"]
        if len(self.clock) != clipped["n_frames"] or not 0 <= begin < end <= len(
            self.clock
        ):
            raise ValueError("Guide and camera clocks differ")
        poly = np.asarray(polygon, np.float32).reshape(-1, 2)
        px = width / SRC_HFOV
        scale = width / 7680
        rows = clipped["people"]
        grid = np.array(sorted(int(i) for i in rows if int(i) < end), dtype=int)
        measured = grid[grid % self.step == 0]
        actors = [_actors(rows[str(i)], poly) for i in measured]
        stamps, centers = [], []
        for i, sample in enumerate(measured):
            age = self.clock[sample] - self.clock[measured]
            near = np.flatnonzero((age <= 16.5) & (age >= -2.2) & (age != 0))
            center = _group(actors[i], [actors[j] for j in near], scale)
            if center is not None:
                stamps.append(self.clock[sample])
                centers.append(center)
        have_players = bool(centers)
        if not have_players:
            stamps = [self.clock[begin]]
            centers = [(width / 2, height / 2)]
        # Only the small neighborhood that can affect this window needs ball tests.
        grid = grid[self.clock[grid] >= self.clock[begin] - 5.0]
        times = self.clock[grid]
        target = np.column_stack(
            [np.interp(times, stamps, v) for v in np.asarray(centers).T]
        )
        # The midfield players trail the attack. Leave space toward that end
        # of the pitch, at most a third of the half-view. A moving detection
        # can still bring the camera back toward the middle.
        if have_players and len(poly):
            midfield = (float(poly[:, 0].min()) + float(poly[:, 0].max())) / 2
            target[:, 0] += np.clip((target[:, 0] - midfield) / 3, -11 * px, 11 * px)
        points, use = _moving_detections(
            times, [clipped["frames"][str(i)] for i in grid], px
        )
        delta = (points - target) / px
        # The ball can lead the players. A lone far-away track cannot take over the shot.
        use &= (abs(delta[:, 0]) <= 40) & (abs(delta[:, 1]) <= 20)
        target[use] += px * np.clip(0.65 * delta[use], [-12, -7], [12, 7])
        # Smooth across a pass without placing new evidence outside the lookahead.
        dt = np.abs(self.clock[begin:end, None] - times[None, :])
        weights = np.maximum(0, 1 - dt / 3.0)
        # A discontinuous capture clock can leave pictures between measured samples.
        empty = weights.sum(axis=1) == 0
        weights[empty, np.argmin(dt[empty], axis=1)] = 1.0
        aim = (weights @ target) / weights.sum(axis=1, keepdims=True)
        return aim, grid[use].tolist()
