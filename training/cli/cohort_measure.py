"""Measure a camera path the way the renderer applies it: ball-in-frame and motion.

Every figure comes from the renderer's own per-frame view (``_frame_view`` and
``_project_maps`` in ``video_grouper.pipeline.steps.render``), so a command the renderer
clamps is measured where it lands, not where it was asked to go.

Motion figures (one sample per presented frame):
- ``peak_deg_s``, ``p95_deg_s``, ``travel_deg``, ``reversals`` per axis (pan, tilt, hfov),
  with the 0.5-degree reversal hysteresis and 0.25-second speed window that the full-game
  run's ``camera-quality.json`` used, so the numbers compare with that run.
- ``max_blank``: the largest share of an output frame that samples outside the source
  (limit 0.05); ``tilt_pass``: peak tilt at or under 15 degrees per second.
"""

from functools import lru_cache
from typing import NamedTuple

import cv2
import numpy as np

from video_grouper.inference.cylindrical_view import crop_box
from video_grouper.inference.field_geometry import field_lateral_yaw_extent
from video_grouper.pipeline.steps.render import (
    RenderStepConfig,
    _frame_view,
    _project_maps,
    _resolve_geometry,
)
from video_grouper.pipeline.steps.render_motion import source_coordinates

MAX_BLANK_FRACTION = 0.05
MAX_TILT_DEG_S = 15.0
REVERSAL_DEG = 0.5
SPEED_WINDOW_S = 0.25


def output_border(map_x: np.ndarray, map_y: np.ndarray) -> np.ndarray:
    """The output image's outline in source pixels: its border traced through the maps."""
    top = np.stack([map_x[0, :], map_y[0, :]], 1)
    right = np.stack([map_x[:, -1], map_y[:, -1]], 1)
    bottom = np.stack([map_x[-1, ::-1], map_y[-1, ::-1]], 1)
    left = np.stack([map_x[::-1, 0], map_y[::-1, 0]], 1)
    return np.concatenate([top, right, bottom, left]).astype(np.float32)


class MeasuredView(NamedTuple):
    applied: tuple[float, float, float]  # yaw deg, pitch deg, hfov deg as rendered
    blank_fraction: float


class RenderedView:
    """The renderer's view of one source frame size and field polygon."""

    def __init__(self, polygon_px, width: int, height: int, *, motion=None) -> None:
        self.width = width
        self.height = height
        self.cfg = RenderStepConfig(render_experiment_projection=False)
        self.motion = motion
        polygon = np.asarray(polygon_px, dtype=np.float32).reshape(-1, 2)
        self.polygon = polygon
        self.geometry = _resolve_geometry(width, height, self.cfg, polygon)
        low, high = field_lateral_yaw_extent(polygon, width, self.geometry.src_hfov_deg)
        half = self.geometry.src_hfov_deg / 2
        self.yaw_min = max(low - self.cfg.render_yaw_padding_deg, -half)
        self.yaw_max = min(high + self.cfg.render_yaw_padding_deg, half)
        self.measure = lru_cache(maxsize=16384)(self._measure)

    def maps(self, command, frame=None):
        """``command`` = a camera_path/1 row ``(cx_px, cy_px, hfov_deg)``."""
        params, yaw = _frame_view(
            tuple(float(v) for v in command),
            self.geometry,
            self.cfg,
            self.yaw_min,
            self.yaw_max,
            self.width,
            self.height,
            self.cfg.render_output_width,
            self.cfg.render_output_height,
        )
        map_x, map_y = _project_maps(self.geometry, self.cfg, params, yaw)
        if self.motion is not None:
            if frame is None:
                raise ValueError("A stabilized view requires the global source frame")
            map_x, map_y = source_coordinates(
                map_x, map_y, self.motion.safe_inset, self.motion.sampling_for(frame)
            )
        return params, yaw, map_x, map_y

    def blank_fraction(self, map_x, map_y) -> float:
        valid = (map_x >= 0) & (map_x <= self.width - 1)
        valid &= (map_y >= 0) & (map_y <= self.height - 1)
        return float(np.count_nonzero(~valid) / valid.size)

    def _measure(self, command, frame=None) -> MeasuredView:
        params, yaw, map_x, map_y = self.maps(command, frame)
        hfov = params.view_hfov_deg
        pano = self.geometry.leveled_pano
        if self.cfg.render_projection == "cylindrical" and pano is not None:
            _, _, crop_width, _ = crop_box(
                pano, params, yaw, round_pixels=self.cfg.render_experiment_projection
            )
            hfov = (pano.az_hi - pano.az_lo) * crop_width / pano.map_x.shape[1]
        row, col = map_x.shape[0] // 2, map_x.shape[1] // 2
        src_hfov = self.geometry.src_hfov_deg
        return MeasuredView(
            (
                float(map_x[row, col] / self.width * src_hfov),
                float(
                    map_y[row, col] / self.height * src_hfov * self.height / self.width
                ),
                float(hfov),
            ),
            self.blank_fraction(map_x, map_y),
        )

    def contains(self, command, point_px, frame=None) -> tuple[bool, float]:
        """Is a source point inside the rendered frame; and its nearest-edge margin as a
        fraction of the output size (negative outside)."""
        _, _, map_x, map_y = self.maps(command, frame)
        border = output_border(map_x, map_y).reshape(-1, 1, 2)
        inside = cv2.pointPolygonTest(
            border, (float(point_px[0]), float(point_px[1])), False
        )
        if inside < 0:
            return False, -1.0
        stride = 8
        coarse = (map_x[::stride, ::stride] - point_px[0]) ** 2 + (
            map_y[::stride, ::stride] - point_px[1]
        ) ** 2
        row, col = np.unravel_index(coarse.argmin(), coarse.shape)
        h, w = map_x.shape
        u, v = col * stride / (w - 1), row * stride / (h - 1)
        return True, float(min(u, v, 1 - u, 1 - v))


def clip_command(command) -> tuple[float, float, float]:
    """Read the stored path without adding another rounding step."""
    return tuple(float(value) for value in command)


def motion_report(view: RenderedView, commands, fps: float, *, g_start=None) -> dict:
    """Applied motion of a per-frame command list (one command per presented frame)."""
    if g_start is None:
        measured = [view.measure(clip_command(c)) for c in commands]
    else:
        measured = [
            view.measure(clip_command(c), g) for g, c in enumerate(commands, g_start)
        ]
    angles = np.asarray([m.applied for m in measured])
    delta = np.diff(angles, axis=0)
    peak = np.max(np.abs(delta), axis=0) * fps if len(delta) else np.zeros(3)
    stride = max(1, round(SPEED_WINDOW_S * fps))
    dt = stride / fps
    speed = (angles[stride:] - angles[:-stride]) / dt
    accel = np.abs(speed[stride:] - speed[:-stride]) / dt

    def reversals(values):
        lo = hi = values[0]
        direction = count = 0
        for val in values[1:]:
            lo, hi = min(lo, val), max(hi, val)
            if direction <= 0 and val - lo >= REVERSAL_DEG:
                count += int(direction < 0)
                direction, hi = 1, val
            elif direction >= 0 and hi - val >= REVERSAL_DEG:
                count += int(direction > 0)
                direction, lo = -1, val
        return count

    seconds = len(commands) / fps
    rev = [reversals(axis) for axis in angles.T]
    max_blank = max(m.blank_fraction for m in measured)
    return {
        "frames": len(commands),
        "seconds": seconds,
        "max_blank": max_blank,
        "blank_pass": bool(max_blank <= MAX_BLANK_FRACTION),
        "peak_deg_s": peak.tolist(),
        "tilt_pass": bool(peak[1] <= MAX_TILT_DEG_S + 1e-6),
        "travel_deg": np.abs(delta).sum(0).tolist(),
        "travel_deg_per_min": (np.abs(delta).sum(0) / seconds * 60).tolist(),
        "p95_deg_s": np.percentile(np.abs(speed), 95, axis=0).tolist(),
        "p95_accel_deg_s2": np.percentile(accel, 95, axis=0).tolist()
        if len(accel)
        else None,
        "reversals": rev,
        "reversals_per_min": [r / seconds * 60 for r in rev],
        "hfov_p10_p50_p90": np.percentile(angles[:, 2], [10, 50, 90]).tolist(),
    }


def ball_in_frame(
    view: RenderedView, commands, g_start: int, rows, *, stabilized=False
) -> dict:
    """Score human-set positions against a per-frame command list starting at ``g_start``.

    ``rows``: dicts with ``frame`` (global), ``action`` (``ball`` | ``obscured``) and
    ``xy`` (source px). A row outside the path's frames counts as out of frame."""
    out = []
    for row in rows:
        j = row["frame"] - g_start
        if 0 <= j < len(commands):
            command = clip_command(commands[j])
            if stabilized:
                inside, margin = view.contains(command, row["xy"], row["frame"])
            else:
                inside, margin = view.contains(command, row["xy"])
        else:
            inside, margin = False, -1.0
        out.append({**row, "in_frame": inside, "edge_margin": margin})
    summary = {}
    for action in ("ball", "obscured"):
        sel = [r for r in out if r["action"] == action]
        summary[action] = {
            "in_frame": sum(r["in_frame"] for r in sel),
            "rows": len(sel),
        }
    return {"summary": summary, "rows": out}


def reference_positions(
    frames,
    rows,
    polygon_px,
    diameters,
    *,
    min_score=0.5,
    neighbour_score=0.3,
    reach_diameters=12.0,
    min_reach_px=40.0,
):
    """Per detected frame, one detector row trusted as the ball, or None.

    A row is trusted when it scores at least ``min_score``, lies inside the field outline,
    and both neighbouring detected frames hold a row of at least ``neighbour_score`` within
    ``reach_diameters`` expected diameters (at least ``min_reach_px``). A frame with more
    than one such row is ambiguous and gets None. ``rows``: per frame ``(x, y, score)`` source
    px rows; ``diameters``: per frame, the expected ball diameter of each row."""
    poly = np.asarray(polygon_px, dtype=np.float32).reshape(-1, 1, 2)
    out = [None] * len(frames)
    for k in range(1, len(frames) - 1):
        r = np.asarray(rows[k], dtype=np.float64).reshape(-1, 3)
        good = []
        for i in np.flatnonzero(r[:, 2] >= min_score):
            x, y = float(r[i, 0]), float(r[i, 1])
            if cv2.pointPolygonTest(poly, (x, y), False) < 0:
                continue
            reach = max(min_reach_px, reach_diameters * float(diameters[k][i]))
            ok = True
            for j in (k - 1, k + 1):
                n = np.asarray(rows[j], dtype=np.float64).reshape(-1, 3)
                n = n[n[:, 2] >= neighbour_score]
                if not len(n) or np.min(np.hypot(n[:, 0] - x, n[:, 1] - y)) > reach:
                    ok = False
                    break
            if ok:
                good.append((x, y))
        if len(good) == 1:
            out[k] = good[0]
    return out


def loss_report(
    view: RenderedView,
    commands,
    g_start: int,
    refs,
    fps: float,
    *,
    max_gap_s=2.0,
    stabilized=False,
):
    """Dense ball-in-frame: losses of view between trusted per-frame ball positions.

    ``refs``: ``(global frame, (x, y))`` in increasing frame order. Each position stands for
    the time half-way to its neighbours, at most ``max_gap_s / 2`` on each side, so sparse
    positions do not stretch a loss. A loss is a run of consecutive positions out of frame
    with no gap over ``max_gap_s`` between them."""
    refs = [(int(f), xy) for f, xy in refs if 0 <= int(f) - g_start < len(commands)]
    if not refs:
        return {
            "positions": 0,
            "in_frame": 0,
            "covered_s": 0.0,
            "lost_s": 0.0,
            "longest_loss_s": 0.0,
            "losses": [],
        }
    frames = np.asarray([f for f, _ in refs], dtype=np.float64)
    if stabilized:
        inside = np.asarray(
            [
                view.contains(clip_command(commands[f - g_start]), xy, f)[0]
                for f, xy in refs
            ]
        )
    else:
        inside = np.asarray(
            [
                view.contains(clip_command(commands[f - g_start]), xy)[0]
                for f, xy in refs
            ]
        )
    half = max_gap_s / 2 * fps
    gaps = np.diff(frames)
    left = np.r_[half, np.minimum(gaps / 2, half)]
    right = np.r_[np.minimum(gaps / 2, half), half]
    span = (left + right) / fps
    losses, run = [], []
    for i in range(len(refs)):
        if not inside[i] and run and gaps[i - 1] > max_gap_s * fps:
            losses.append(run)
            run = []
        if not inside[i]:
            run.append(i)
        elif run:
            losses.append(run)
            run = []
    if run:
        losses.append(run)
    items = [
        {
            "first_frame": int(frames[r[0]]),
            "last_frame": int(frames[r[-1]]),
            "seconds": float(span[r].sum()),
        }
        for r in losses
    ]
    return {
        "positions": len(refs),
        "in_frame": int(inside.sum()),
        "covered_s": float(span.sum()),
        "lost_s": float(span[~inside].sum()),
        "longest_loss_s": max((x["seconds"] for x in items), default=0.0),
        "losses": items,
    }
