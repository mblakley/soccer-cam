"""Optional player-context veto for Hare's global recovery candidates."""

from collections import Counter

import numpy as np

from training.experiments.hare.rolling_camera import settings
from video_grouper.inference.experiment_framer import (
    SRC_HFOV,
    angle_distance,
    infield_player_angles,
    track_angles,
)
from video_grouper.inference.field_geometry import field_lateral_yaw_extent


class RecoveryPlayers:
    """Veto isolated candidates far from play using measured person boxes only.

    Pass a PersonWorker fed at indices 0, person_step, ... and a source clock in
    seconds. Passing this check leaves confirmation to the unique-motion test.
    """

    def __init__(self, polygon, width, height, clock, worker, person_step):
        if (
            not isinstance(person_step, int)
            or person_step <= 0
            or min(width, height) <= 0
        ):
            raise ValueError("Expected a positive person_step and source dimensions")
        self.width, self.height = width, height
        self.clock, self.worker, self.step = clock, worker, person_step
        self.cfg, _ = settings(history_s=60)
        self.polygon = np.asarray(
            polygon if polygon is not None else [], dtype=np.float32
        ).reshape(-1, 2)
        self.counts = Counter()
        self.events = []
        self._sample, self._angles = None, None
        self.scale = 1.0
        if len(self.polygon) >= 3 and np.isfinite(self.polygon).all():
            lo, hi = field_lateral_yaw_extent(self.polygon, width, SRC_HFOV)
            if self.cfg.play_zone_scale_by_field and hi - lo > 10:
                self.scale = float(np.clip((hi - lo) / 135, 0.5, 1.5))
        else:
            self.polygon = None

    def _context(self, t):
        # A flush can also complete a queued future frame. Never select that row
        # or substitute an older sample for a missing or empty measurement.
        sample = t - t % self.step
        if self.polygon is None:
            return None, None, ()
        if sample not in self.worker.rows:
            self.worker.flush()
        if sample not in self.worker.rows:
            return None, None, ()
        offset = float(self.clock[sample] - self.clock[t])
        if not np.isfinite(offset) or offset > 0:
            return None, None, ()
        if sample != self._sample:
            boxes = np.asarray(self.worker.rows[sample], dtype=float).reshape(-1, 4)
            boxes = boxes / [self.width, self.height, self.width, self.height]
            self._angles = infield_player_angles(
                [boxes], self.width, self.height, self.polygon, self.cfg
            )[0]
            self._sample = sample
        return sample, offset, self._angles

    def _vetoes(self, t, points, stage):
        if not points:
            return []
        sample, offset, feet = self._context(t)
        # Mirror experiment_framer.track_ball's uncorroborated angular play-zone
        # predicate. Its penalty is used here only to exclude a candidate.
        reliable = len(feet) >= 12
        if reliable:
            angles = track_angles(points, self.width, self.height, self.cfg)
            distances = angle_distance(angles, feet, self.cfg.great_circle)
            kth = self.cfg.play_zone_kth - 1
            fourth = np.partition(distances, kth, axis=1)[:, kth]
            center = np.abs(angles[:, 0] - np.median(feet[:, 0]))
            rejected = (
                (fourth > self.cfg.play_lonely_deg * self.scale)
                & (center > self.cfg.play_center_deg * self.scale)
            ).tolist()
        else:
            rejected = [False] * len(points)
        self.counts[f"{stage}_checked"] += len(points)
        for i, veto in enumerate(rejected):
            reason = "rejected" if veto else ("allowed" if reliable else "no_context")
            key = f"{stage}_{reason}"
            self.counts[key] += 1
            if self.counts[key] <= 2:
                self.events.append(
                    {
                        "stage": stage,
                        "frame": int(t),
                        "xy": list(map(float, points[i])),
                        "person_frame": sample,
                        "offset_s": offset,
                        "n_feet": len(feet),
                        "fourth_deg": float(fourth[i]) if reliable else None,
                        "center_deg": float(center[i]) if reliable else None,
                        "rejected": veto,
                    }
                )
        return rejected

    def rows(self, t, rows, forward):
        """Preserve the order and original scores of surviving detector rows."""
        rows = list(rows)
        vetoes = self._vetoes(t, [r[:2] for r in rows], "rows")
        return [r for r, veto in zip(rows, vetoes, strict=True) if not veto]

    def accept(self, t, candidate, forward):
        """Recheck the candidate's current position when motion qualifies."""
        return not self._vetoes(t, [candidate.xy], "accept")[0]
