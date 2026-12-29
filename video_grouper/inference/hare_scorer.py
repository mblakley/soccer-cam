"""The second scoring of the Hare's finds: the probability that each is the ball.

Beside its own score a find is judged by where it lies (px inside or outside the field outline) and by how often
the Hare finds something at the same place in looks more than some seconds away, before and after: furniture
stays, a ball moves. So every find of the recording is needed before any one can be scored. A logistic fit over
these gives the probability; its weights come with the model (``scorer.json``).
"""

from __future__ import annotations

from typing import Any

import numpy as np

BLOCK = 200  # looks worked on at once
WORKERS = 4
FORM = "whole game"


def edge_px(outline: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Signed distance to the outline in px, positive inside."""
    poly = np.asarray(outline, np.float32).astype(np.float64).reshape(-1, 2)
    points = np.asarray(points, np.float64).reshape(-1, 2)
    x, y = points[:, 0], points[:, 1]
    distance = np.full(len(points), np.inf)
    inside = np.zeros(len(points), bool)
    for (ax, ay), (bx, by) in zip(poly, np.roll(poly, -1, axis=0), strict=True):
        vx, vy = bx - ax, by - ay
        if vx == 0 and vy == 0:  # an outline that repeats a corner
            continue
        t = np.clip(((x - ax) * vx + (y - ay) * vy) / (vx * vx + vy * vy), 0, 1)
        distance = np.minimum(distance, np.hypot(x - (ax + t * vx), y - (ay + t * vy)))
        if vy != 0:
            inside ^= ((ay > y) != (by > y)) & (x < ax + (y - ay) * vx / vy)
    return np.where(inside, distance, -distance)


def persistence(
    frames: np.ndarray,
    counts: np.ndarray,
    finds: np.ndarray,
    fps: float,
    constants: dict,
) -> np.ndarray:
    """For every find, the share of the looks more than ``far_s`` away in which there is a find of ``sure`` or
    more within ``pers_px`` of its place. ``frames`` are the looks, ``counts`` their number of finds."""
    from scipy.spatial import cKDTree  # noqa: PLC0415 - slow to load, needed only here

    radius = float(constants["pers_px"])
    far = float(constants["far_s"]) * fps
    start = np.concatenate([[0], np.cumsum(counts)])
    frame_of = np.repeat(frames, counts)
    xy = finds[:, :2]
    keep = finds[:, 2] >= float(constants["sure"])
    sure_xy, sure_frame = xy[keep], frame_of[keep]  # in time order
    share = np.zeros(len(xy))
    if len(sure_xy):
        total = (
            cKDTree(sure_xy)
            .query_ball_point(xy, radius, return_length=True, workers=WORKERS)
            .astype(np.float64)
        )
        for a in range(0, len(frames), BLOCK):
            b = min(a + BLOCK, len(frames))
            q0, q1 = start[a], start[b]
            if q1 == q0:
                continue
            query, query_frame = xy[q0:q1], frame_of[q0:q1]
            lo = np.searchsorted(sure_frame, frames[a] - far, side="left")
            hi = np.searchsorted(sure_frame, frames[b - 1] + far, side="right")
            near = np.zeros(q1 - q0)
            if hi > lo:
                pairs = cKDTree(query).sparse_distance_matrix(
                    cKDTree(sure_xy[lo:hi]), radius, output_type="ndarray"
                )
                apart = sure_frame[lo:hi][pairs["j"]] - query_frame[pairs["i"]]
                near = np.bincount(
                    pairs["i"][np.abs(apart) <= far], minlength=q1 - q0
                ).astype(np.float64)
            share[q0:q1] = total[q0:q1] - near
    away = len(frames) - (
        np.searchsorted(frames, frames + far, side="right")
        - np.searchsorted(frames, frames - far, side="left")
    )
    return share / np.repeat(np.maximum(away, 1), counts)


def rescore(
    finds: dict[int, list], outline: np.ndarray, weights: dict[str, Any], fps: float
) -> dict[int, list]:
    """``finds`` (``{frame: [[x, y, score], ...]}``) with every score replaced by the probability of being the
    ball, in the same order."""
    frames = np.array(sorted(finds), np.int64)
    counts = np.array([len(finds[t]) for t in frames.tolist()], np.int64)
    parts = [
        np.asarray(finds[t], np.float64).reshape(-1, 3)
        for t in frames.tolist()
        if finds[t]
    ]
    flat = np.concatenate(parts) if parts else np.zeros((0, 3))
    constants = weights["constants"]
    edge = edge_px(outline, flat[:, :2])
    share = persistence(frames, counts, flat, float(fps), constants)
    score = np.clip(flat[:, 2], *constants["score_clip"])
    columns = {
        "logit_score": np.log(score / (1 - score)),
        "edge_100": np.clip(edge, *constants["edge_clip_px"]) / 100,
        "beside": (edge < -constants["line_px"]).astype(np.float64),
        "on_outline": (np.abs(edge) <= constants["line_px"]).astype(np.float64),
        "log_pers3": np.log(share + constants["pers_eps"]),
    }
    form = weights["forms"][FORM]
    x = np.column_stack([columns[name] for name in weights["features"]])
    z = ((x - np.asarray(form["mean"])) / np.asarray(form["scale"])) @ np.asarray(
        form["coef"]
    ) + form["intercept"]
    probability = (1 / (1 + np.exp(-z))).tolist()
    start = np.concatenate([[0], np.cumsum(counts)])
    return {
        t: [[r[0], r[1], probability[a + i]] for i, r in enumerate(finds[t])]
        for t, a in zip(frames.tolist(), start[:-1].tolist(), strict=True)
    }
