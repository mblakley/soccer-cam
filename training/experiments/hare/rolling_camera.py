"""Plan a camera from a bounded window of Hare observations.

A caller supplies production ball and person rows on the four-frame grid.
The solver can revise the lookahead until those commands are committed.
All frame numbers are native source indices and all ends are exclusive.
"""

import json
from math import ceil, isfinite
from pathlib import Path
from time import perf_counter

import numpy as np

from video_grouper.inference import experiment_framer as framer
from video_grouper.inference.near_detector import NearCanvas
from video_grouper.pipeline.steps.clip_framer import (
    ClipFramerSettings,
    _observations,
    field_size_for_clip,
)


def settings(history_s):
    # Same overrides as solve_clip_framer, with explicitly bounded tracking context.
    return framer.config_from_overrides(
        {
            "track": {
                "angular_link": True,
                "great_circle": True,
                "angular_scale_gaps_by_size": True,
                "play_zone_cost": 2.5,
                "play_lonely_deg": 12.0,
                "play_center_deg": 30.0,
                "play_zone_kth": 4,
                "play_zone_scale_by_field": True,
                "play_zone_detector_agreement": True,
                "restart_deg_cost": 0.25,
                "fixed_tight_radius": 0.004,
                "fixed_tight_max_gap_s": 45.0,
                "fixed_wide_pass": False,
                "pad_s": history_s,
            },
            "path": {
                "view_width_m": 45.0,
                "lens_min_deg": 36.0,
                "lens_dead_zone_deg": 1.0,
                "lens_smooth": (2.0, 80.0, 800.0),
                "relax_caps_on_failure": True,
            },
        }
    )


def _grid(mapping, start, end):
    out = {}
    for i in range(start, end, 4):
        key = str(i)
        if key not in mapping and i not in mapping:
            raise ValueError(f"Missing observation key {i}")
        out[key] = mapping[key] if key in mapping else mapping[i]
    return out


def rounded(commands):
    return [
        [round(float(x), 1), round(float(y), 1), round(float(h), 2)]
        for x, y, h in commands
    ]


def peak(values, order):
    return float(np.max(np.abs(np.diff(values, n=order)), initial=0.0))


class RollingCamera:
    """Use one instance per source. Only committed commands reach the renderer.

    Keep observation rows from history_start through next_end - 1.
    Once those frames are available, call advance with that observation
    artifact and the exclusive end of known pictures. Continue until start
    reaches n_frames. A final window commits the whole remaining tail.
    """

    def __init__(
        self,
        field,
        n_frames,
        fps,
        *,
        commit=80,
        lookahead=100,
        history_s=60,
        limit_camera_holds=False,
        play_guide=None,
        pitch_bounds=None,
    ):
        if (
            not isfinite(fps)
            or fps <= 0
            or n_frames < 5
            or commit < 4
            or commit % 4
            or lookahead < 4
            or not isfinite(history_s)
            or history_s * fps < 4
        ):
            raise ValueError(
                "Need 4-aligned commits, positive lookahead and a usable observation clock"
            )
        self.field = (
            field if isinstance(field, dict) else json.loads(Path(field).read_bytes())
        )
        self.n_frames, self.fps, self.start = n_frames, fps, 0
        self.commit, self.lookahead, self.history_s = commit, lookahead, history_s
        self.limit_camera_holds = limit_camera_holds
        self.track_cfg, self.path_cfg = settings(history_s)
        self.play_guide, self.pitch_bounds = play_guide, pitch_bounds
        if play_guide is not None:
            self.path_cfg = play_guide.configure(self.path_cfg)
        self.field_size = field_size_for_clip(self.field, "11v11")
        self.commands, self.diagnostics = [], []
        self.track = {"frames": [], "ball_xy": [], "confidence": []}
        self._head, self._geometry = {}, {}
        self.size = None

    @property
    def next_end(self):
        return min(self.n_frames, self.start + self.commit + self.lookahead)

    @property
    def history_start(self):
        return max(0, 4 * ceil((self.start - self.history_s * self.fps) / 4))

    def advance(self, art, known_end):
        """Publish the next command block, retaining unrounded heads for all three axes."""
        before = perf_counter()
        first, end, start = self.history_start, self.next_end, self.start
        if start == self.n_frames or not end <= known_end <= self.n_frames:
            raise ValueError(
                f"Window needs pictures through {end - 1} before committing at {start}"
            )
        if (
            art["n_frames"] != self.n_frames
            or abs(art["fps"] - self.fps) > 1e-6
            or art.get("observation_profile", "production") != "production"
            or art.get("raw_candidate_frames") is not None
        ):
            raise ValueError("Expected matching production Hare observations")
        size = art["src_w"], art["src_h"]
        if self.size is not None and size != self.size:
            raise ValueError("Source changed during camera planning")
        # Four fixed samples include the preceding update and preserve alignment
        # of the blank-edge checks. The LP sees unrounded angular coordinates.
        overlap = 4 if start else 0
        begin = start - overlap
        stop = end if end == self.n_frames else start + self.commit
        length = stop - begin
        clipped = {
            **art,
            "frames": _grid(art["frames"], first, end),
            "people": _grid(art["people"], first, end),
        }
        options = ClipFramerSettings(
            select_clip_framer=True,
            select_framer_start=begin,
            select_framer_end=end,
            select_framer_observation_start=first,
            select_framer_observation_end=end,
        )
        obs, near, *_ = _observations(clipped, self.field, options)
        heads, caps = {}, {}

        def solve_axis(
            tiers,
            lo,
            hi,
            smooth,
            speed,
            accel,
            chunk,
            chunk_overlap,
            *,
            log,
            label,
            relax_caps,
        ):
            head = self._head.get(label)
            values = framer.l1_path(
                tiers,
                lo,
                hi,
                smooth,
                speed,
                accel,
                fixed_head=head,
                log=log,
                label=label,
                relax_caps=relax_caps,
            )
            if overlap and (
                head is None
                or not np.allclose(values[:overlap], head, atol=1e-8, rtol=0)
            ):
                raise RuntimeError(f"{label} changed a committed sample at {start}")
            segment = values[:length]
            d1, d2 = peak(segment, 1), peak(segment, 2)
            if (
                not np.isfinite(segment).all()
                or np.any(segment < lo[:length] - 1e-6)
                or np.any(segment > hi[:length] + 1e-6)
                or d1 > speed + 1e-6
                or d2 > accel + 1e-6
            ):
                raise RuntimeError(
                    f"Unsafe {label} at {start}: {(d1, d2)} vs {(speed, accel)}"
                )
            caps[label] = {"speed": speed, "accel": accel, "raw_peak": [d1, d2]}
            heads[label] = segment[-4:].copy()
            return values

        center, guided = None, []
        if self.play_guide is not None:
            center, guided = self.play_guide.aim(
                clipped, self.field["polygon"], begin, end
            )
        path, diag, track = framer.plan_clip(
            obs,
            near,
            begin,
            end,
            field_size=self.field_size,
            hybrid=False,
            track_cfg=self.track_cfg,
            path_cfg=self.path_cfg,
            near_canvas=NearCanvas.from_artifact(clipped, size),
            recover_camera_track=True,
            limit_camera_holds=self.limit_camera_holds,
            reference_projection=False,
            axis_solver=solve_axis,
            geometry_cache=self._geometry,
            play_center=center,
            pitch_bounds=self.pitch_bounds,
        )
        rows = rounded(path[:length])
        if len(rows) != length or (
            overlap and rows[:overlap] != self.commands[-overlap:]
        ):
            raise RuntimeError("Rounded committed camera prefix changed")
        for index, label in enumerate(("pan", "tilt", "lens")):
            step = framer.SRC_HFOV / size[0] if index < 2 else 1.0
            quantum = step * (0.1 if index < 2 else 0.01)
            axis = np.array([row[index] for row in rows]) * step
            d1, d2 = peak(axis, 1), peak(axis, 2)
            cap = caps[label]
            cap.update(
                rounded_peak=[d1, d2],
                quantum=quantum,
                seam_peak=[
                    peak(axis[max(0, overlap - 2) : overlap + 2], j) for j in (1, 2)
                ]
                if overlap
                else None,
            )
            if (
                d1 > cap["speed"] + quantum + 1e-6
                or d2 > cap["accel"] + 2 * quantum + 1e-6
            ):
                raise RuntimeError(
                    f"Rounding exceeds quantization allowance for {label}"
                )
        take = [i for i, t in enumerate(track["frames"]) if start <= t < stop]
        for key in self.track:
            self.track[key].extend(track[key][i] for i in take)
        self.commands.extend(rows[overlap:])
        self._head, self.size, self.start = heads, size, stop
        self.diagnostics.append(
            {
                "start": start,
                "stop": stop,
                "history_start": first,
                "known_end": end,
                "overlap": overlap,
                "seconds": perf_counter() - before,
                "axes": caps,
                "fallbacks": diag["path_solve_fallbacks"],
                "fixed_removed": diag["fixed_rows_removed_whole_half"],
                "moving_ball_updates": [t for t in guided if start <= t < stop],
                "expired_camera_hints": [
                    t
                    for t in diag.get("camera_track_recovery", {}).get(
                        "expired_frames", []
                    )
                    if start <= t < stop
                ],
            }
        )
        return rows[overlap:]

    def camera(self):
        if self.start != self.n_frames:
            raise ValueError("Camera is not complete")
        return {
            "schema": "camera_path/1",
            "g_start": 0,
            "src_w": self.size[0],
            "src_h": self.size[1],
            "fps": float(self.fps),
            "frames": self.commands,
            "experiment_projection": False,
        }
