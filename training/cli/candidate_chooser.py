"""Cross-game learned candidate chooser (EXP-CHOOSER-01).

Scores per-frame merged ball candidates (Detector B + near-band detector) using
purely local stage-2 rows and the field polygon, with strict bans on:
- Detector B's synthesized ``size_norm`` (flat-homography rule, DECISIONS 2026-12-10 g),
- Hard filtering by the field polygon,
- Track-history self-feedback (exposure bias).

Evaluates three arms under Leave-One-Game-Out (LOGO) across unlocked Reolink
games against a raw top-1 detector-score baseline:
- ``single``: HistGradientBoostingClassifier on core features only.
- ``distance-as-input``: same model with ``y_norm``, ``x_center_dist``, ``depth_frac``.
- ``band-split``: separate near-band (``depth_frac < 0.5``) and far-band
  (``depth_frac >= 0.5``) models on core features.
"""

import argparse
import hashlib
import itertools
import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from training.data_prep.holdout_args import add_holdout_args, holdout_from_args
from video_grouper.inference.world_geometry import build_field_geometry

FLOOR = 0.05
NEAR_NMS_PX = 20.0
MERGE_RADIUS_PX = 25.0
MAX_FRAME_SNAP = 2
DWELL_RADIUS_PX = 20.0
SUPPORT_RADIUS_PX = 150.0
VEL_MAX_LINK_PX = 250.0
BAND_SPLIT_DEPTH = 0.5

UNSEEN_GAME = "heat__2026.05.31_vs_West_Seneca_Sc_away_14.40"

# Locked evaluation games: hard-fail if any of these ever appear in an input manifest.
LOCKED_GAME_TOKENS = (
    "irondequoit",
    "chili_vortex",
    "hilton",
    "sullivan",
    "cleveland",
    "2026.06.01_vs_pittsford",
    "2026.06.06_vs_fairport",
    "spencerport",
    "niagara",
)

CORE_FEATURES = (
    "b_score",
    "near_score",
    "raw_score",
    "has_b",
    "has_near",
    "near_w",
    "near_h",
    "near_aspect",
    "frame_cand_count",
    "rank_in_frame",
    "margin_to_best",
    "margin_to_second",
    "score_ratio_to_best",
    "dwell_frac_10s",
    "dwell_frac_3s",
    "dwell_count_10s",
    "min_dist_m4",
    "min_dist_p4",
    "min_dist_m8",
    "min_dist_p8",
    "min_dist_adj",
    "implied_vel_4",
    "accel_4",
    "linear_ratio_4",
    "support_pm16",
    "poly_signed_dist_px",
    "min_player_box_dist_px",
    "min_player_feet_dist_px",
    "players_within_100px",
    "players_within_250px",
    "players_within_500px",
)

DISTANCE_FEATURES = (
    "y_norm",
    "x_center_dist",
    "depth_frac",
)

ALL_FEATURES = CORE_FEATURES + DISTANCE_FEATURES


@dataclass
class FrameRecord:
    """One candidate-present human-labelled frame with candidate feature matrix."""

    game: str
    frame: int
    s2_frame: int
    target_xy: tuple[float, float]
    target_depth_frac: float
    target_exp_diam: float
    attr_radius: float
    cand_xy: np.ndarray  # (N, 2)
    cand_raw_score: np.ndarray  # (N,)
    cand_depth_frac: np.ndarray  # (N,)
    cand_dist_to_target: np.ndarray  # (N,)
    features: np.ndarray  # (N, len(ALL_FEATURES))
    labels: np.ndarray  # (N,) binary, 1 for nearest candidate within attr_radius


def is_locked_game(game_id: str) -> bool:
    low = game_id.lower()
    return any(tok in low for tok in LOCKED_GAME_TOKENS)


def nms_near_rows(
    rows: list[list[float]], radius_px: float = NEAR_NMS_PX
) -> list[list[float]]:
    """Greedy NMS on near-detector rows ``[x, y, score, w, h]`` by score descending."""
    filtered = [r for r in rows if len(r) >= 5 and float(r[2]) >= FLOOR]
    filtered.sort(key=lambda r: float(r[2]), reverse=True)
    kept: list[list[float]] = []
    r2 = radius_px * radius_px
    for r in filtered:
        rx, ry = float(r[0]), float(r[1])
        if any((rx - kx) ** 2 + (ry - ky) ** 2 <= r2 for kx, ky, *_ in kept):
            continue
        kept.append([rx, ry, float(r[2]), float(r[3]), float(r[4])])
    return kept


def merge_b_and_near(
    b_raw: list[list[float]],
    near_raw: list[list[float]],
    width: int,
    height: int,
    merge_radius_px: float = MERGE_RADIUS_PX,
) -> list[dict]:
    """Merge Detector B rows and NMS'd near rows into unified frame candidates.

    Strictly ignores B columns 3 (``size_norm``) and 4 (``flag``).
    """
    b_cands: list[tuple[float, float, float]] = []
    for row in b_raw:
        if len(row) < 3:
            continue
        score = float(row[2])
        if score < FLOOR:
            continue
        b_cands.append((float(row[0]) * width, float(row[1]) * height, score))

    near_cands = nms_near_rows(near_raw)
    near_used = [False] * len(near_cands)
    merged: list[dict] = []

    for bx, by, b_score in b_cands:
        best_j = -1
        best_d = merge_radius_px
        for j, nr in enumerate(near_cands):
            if near_used[j]:
                continue
            d = float(np.hypot(bx - nr[0], by - nr[1]))
            if d <= best_d:
                best_d = d
                best_j = j
        if best_j >= 0:
            near_used[best_j] = True
            nx, ny, n_score, nw, nh = near_cands[best_j]
            use_x, use_y = (nx, ny) if n_score > b_score else (bx, by)
            merged.append(
                {
                    "x": use_x,
                    "y": use_y,
                    "b_score": b_score,
                    "near_score": n_score,
                    "raw_score": max(b_score, n_score),
                    "has_b": 1.0,
                    "has_near": 1.0,
                    "near_w": nw,
                    "near_h": nh,
                    "near_aspect": nw / max(nh, 1.0),
                }
            )
        else:
            merged.append(
                {
                    "x": bx,
                    "y": by,
                    "b_score": b_score,
                    "near_score": 0.0,
                    "raw_score": b_score,
                    "has_b": 1.0,
                    "has_near": 0.0,
                    "near_w": np.nan,
                    "near_h": np.nan,
                    "near_aspect": np.nan,
                }
            )

    for j, nr in enumerate(near_cands):
        if near_used[j]:
            continue
        nx, ny, n_score, nw, nh = nr
        merged.append(
            {
                "x": nx,
                "y": ny,
                "b_score": 0.0,
                "near_score": n_score,
                "raw_score": n_score,
                "has_b": 0.0,
                "has_near": 1.0,
                "near_w": nw,
                "near_h": nh,
                "near_aspect": nw / max(nh, 1.0),
            }
        )

    return merged


def _interp_polyline_y(poly_pts: np.ndarray, x: float) -> float:
    """Linearly interpolate y(x) along an x-ordered polyline, clamping at ends."""
    order = np.argsort(poly_pts[:, 0])
    xs = poly_pts[order, 0]
    ys = poly_pts[order, 1]
    return float(np.interp(x, xs, ys))


def polygon_depth_frac(polygon_px: np.ndarray, x: float, y: float) -> float:
    """Polygon-normalized depth: 0 at near sideline (pts 0..4), 1 at far sideline (pts 9..5)."""
    poly = np.asarray(polygon_px, dtype=np.float64).reshape(-1, 2)
    if len(poly) >= 10:
        near_line = poly[:5]
        far_line = poly[5:10]
        y_near = _interp_polyline_y(near_line, x)
        y_far = _interp_polyline_y(far_line, x)
    else:
        y_near = float(poly[:, 1].max())
        y_far = float(poly[:, 1].min())
    denom = max(y_near - y_far, 1.0)
    return float((y_near - y) / denom)


def _point_to_box_dists(x: float, y: float, boxes_px: np.ndarray) -> np.ndarray:
    """Euclidean distance from (x, y) to each [x1, y1, x2, y2] box (0 if inside)."""
    dx = np.maximum(np.maximum(boxes_px[:, 0] - x, 0.0), x - boxes_px[:, 2])
    dy = np.maximum(np.maximum(boxes_px[:, 1] - y, 0.0), y - boxes_px[:, 3])
    return np.hypot(dx, dy)


def _nearest_in_frame(
    x: float, y: float, frame_xy: np.ndarray | None
) -> tuple[float, np.ndarray | None]:
    if frame_xy is None or len(frame_xy) == 0:
        return np.nan, None
    dists = np.hypot(frame_xy[:, 0] - x, frame_xy[:, 1] - y)
    idx = int(np.argmin(dists))
    return float(dists[idx]), frame_xy[idx]


def compute_frame_features(
    s2_frame: int,
    cands: list[dict],
    frame_xy_map: dict[int, np.ndarray],
    player_boxes_norm: list[list[float]],
    polygon_px: np.ndarray,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (N, len(ALL_FEATURES)) feature matrix and (N,) depth_frac vector."""
    n = len(cands)
    feats = np.full((n, len(ALL_FEATURES)), np.nan, dtype=np.float64)
    depths = np.zeros(n, dtype=np.float64)
    if n == 0:
        return feats, depths

    raw_scores = np.array([c["raw_score"] for c in cands], dtype=np.float64)
    order = np.argsort(-raw_scores, kind="stable")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(n, dtype=np.float64)
    best_score = float(raw_scores[order[0]])
    second_score = float(raw_scores[order[1]]) if n > 1 else 0.0

    # Pre-collect window frames for dwell calculation
    dwell_10s_frames = [
        frame_xy_map[f]
        for f in range(s2_frame - 200, s2_frame + 201, 4)
        if abs(f - s2_frame) > 10 and f in frame_xy_map
    ]
    dwell_3s_frames = [
        frame_xy_map[f]
        for f in range(s2_frame - 60, s2_frame + 61, 4)
        if abs(f - s2_frame) > 10 and f in frame_xy_map
    ]
    support_frames = [
        frame_xy_map.get(s2_frame + dt) for dt in (-16, -12, -8, -4, 4, 8, 12, 16)
    ]

    xy_m4 = frame_xy_map.get(s2_frame - 4)
    xy_p4 = frame_xy_map.get(s2_frame + 4)
    xy_m8 = frame_xy_map.get(s2_frame - 8)
    xy_p8 = frame_xy_map.get(s2_frame + 8)

    poly_cv = np.asarray(polygon_px, dtype=np.float32).reshape(-1, 1, 2)

    if player_boxes_norm:
        pb = np.asarray(player_boxes_norm, dtype=np.float64).reshape(-1, 4)
        boxes_px = np.column_stack(
            [pb[:, 0] * width, pb[:, 1] * height, pb[:, 2] * width, pb[:, 3] * height]
        )
        feet_px = np.column_stack(
            [(boxes_px[:, 0] + boxes_px[:, 2]) * 0.5, boxes_px[:, 3]]
        )
    else:
        boxes_px = np.zeros((0, 4), dtype=np.float64)
        feet_px = np.zeros((0, 2), dtype=np.float64)

    for i, c in enumerate(cands):
        x, y = float(c["x"]), float(c["y"])
        rs = float(c["raw_score"])

        # Dwell / persistence
        n10 = len(dwell_10s_frames)
        hits10 = 0
        for arr in dwell_10s_frames:
            if (
                len(arr)
                and float(np.hypot(arr[:, 0] - x, arr[:, 1] - y).min())
                <= DWELL_RADIUS_PX
            ):
                hits10 += 1
        dwell_frac_10s = hits10 / n10 if n10 > 0 else np.nan

        n3 = len(dwell_3s_frames)
        hits3 = 0
        for arr in dwell_3s_frames:
            if (
                len(arr)
                and float(np.hypot(arr[:, 0] - x, arr[:, 1] - y).min())
                <= DWELL_RADIUS_PX
            ):
                hits3 += 1
        dwell_frac_3s = hits3 / n3 if n3 > 0 else np.nan

        # Short-horizon motion continuity
        dm4, pm4 = _nearest_in_frame(x, y, xy_m4)
        dp4, pp4 = _nearest_in_frame(x, y, xy_p4)
        dm8, _ = _nearest_in_frame(x, y, xy_m8)
        dp8, _ = _nearest_in_frame(x, y, xy_p8)

        if np.isfinite(dm4) and np.isfinite(dp4):
            min_dist_adj = min(dm4, dp4)
        elif np.isfinite(dm4):
            min_dist_adj = dm4
        elif np.isfinite(dp4):
            min_dist_adj = dp4
        else:
            min_dist_adj = np.nan

        if (
            pm4 is not None
            and pp4 is not None
            and dm4 <= VEL_MAX_LINK_PX
            and dp4 <= VEL_MAX_LINK_PX
        ):
            implied_vel_4 = float(np.hypot(pp4[0] - pm4[0], pp4[1] - pm4[1]) * 0.5)
            accel_4 = float(
                np.hypot(pp4[0] + pm4[0] - 2.0 * x, pp4[1] + pm4[1] - 2.0 * y)
            )
            linear_ratio_4 = accel_4 / max(implied_vel_4, 1.0)
        else:
            implied_vel_4 = np.nan
            accel_4 = np.nan
            linear_ratio_4 = np.nan

        sup = 0
        for arr in support_frames:
            if (
                arr is not None
                and len(arr)
                and float(np.hypot(arr[:, 0] - x, arr[:, 1] - y).min())
                <= SUPPORT_RADIUS_PX
            ):
                sup += 1

        # Soft field-polygon signed distance
        poly_dist = float(cv2.pointPolygonTest(poly_cv, (x, y), True))

        # Player proximity
        if len(boxes_px):
            bd = _point_to_box_dists(x, y, boxes_px)
            fd = np.hypot(feet_px[:, 0] - x, feet_px[:, 1] - y)
            min_box_d = float(bd.min())
            min_feet_d = float(fd.min())
            p100 = float((bd <= 100.0).sum())
            p250 = float((bd <= 250.0).sum())
            p500 = float((bd <= 500.0).sum())
        else:
            min_box_d = np.nan
            min_feet_d = np.nan
            p100 = 0.0
            p250 = 0.0
            p500 = 0.0

        depth = polygon_depth_frac(polygon_px, x, y)
        depths[i] = depth

        feats[i] = [
            float(c["b_score"]),
            float(c["near_score"]),
            rs,
            float(c["has_b"]),
            float(c["has_near"]),
            float(c["near_w"]),
            float(c["near_h"]),
            float(c["near_aspect"]),
            float(n),
            float(ranks[i]),
            rs - best_score,
            rs - second_score,
            rs / max(best_score, 1e-6),
            float(dwell_frac_10s),
            float(dwell_frac_3s),
            float(hits10),
            float(dm4),
            float(dp4),
            float(dm8),
            float(dp8),
            float(min_dist_adj),
            float(implied_vel_4),
            float(accel_4),
            float(linear_ratio_4),
            float(sup),
            poly_dist,
            min_box_d,
            min_feet_d,
            p100,
            p250,
            p500,
            y / float(height),
            abs(x / float(width) - 0.5),
            depth,
        ]

    return feats, depths


def load_game_records(
    game_id: str,
    game_manifest: dict,
    s2_game_dir: Path,
) -> tuple[list[FrameRecord], dict]:
    """Load all stage-2 chunks for one Reolink game and build FrameRecords."""
    if is_locked_game(game_id):
        raise SystemExit(f"Refusing to load locked game: {game_id}")
    if game_manifest.get("camera") != "reolink":
        raise SystemExit(
            f"Refusing non-Reolink game {game_id} (camera={game_manifest.get('camera')})"
        )

    b_files = sorted(s2_game_dir.glob("b-*.json"))
    n_files = sorted(s2_game_dir.glob("near-*.json"))
    if not b_files or not n_files:
        raise SystemExit(f"Missing b-*.json or near-*.json in {s2_game_dir}")

    b_by_frame: dict[int, list] = {}
    pboxes_by_frame: dict[int, list] = {}
    near_by_frame: dict[int, list] = {}
    width = height = 0
    polygon_px = None
    b_shas: set[str] = set()
    near_shas: set[str] = set()

    for bf in b_files:
        doc = json.loads(bf.read_bytes())
        width = int(doc["width"])
        height = int(doc["height"])
        polygon_px = np.asarray(doc["polygon_px"], dtype=np.float64).reshape(-1, 2)
        if doc.get("b_sha256"):
            b_shas.add(str(doc["b_sha256"]))
        for f, balls, pboxes in zip(
            doc["frames"], doc["balls"], doc["player_boxes"], strict=True
        ):
            fi = int(f)
            b_by_frame[fi] = balls
            pboxes_by_frame[fi] = pboxes

    for nf in n_files:
        doc = json.loads(nf.read_bytes())
        if doc.get("checkpoint_sha256"):
            near_shas.add(str(doc["checkpoint_sha256"]))
        for f_str, nrows in doc["rows"].items():
            near_by_frame[int(f_str)] = nrows

    # Build merged candidate xy arrays for all s2 frames (for temporal dwell/motion context)
    merged_by_frame: dict[int, list[dict]] = {}
    frame_xy_map: dict[int, np.ndarray] = {}
    for fi, b_raw in b_by_frame.items():
        n_raw = near_by_frame.get(fi, [])
        cands = merge_b_and_near(b_raw, n_raw, width, height)
        merged_by_frame[fi] = cands
        if cands:
            frame_xy_map[fi] = np.array(
                [[c["x"], c["y"]] for c in cands], dtype=np.float64
            )
        else:
            frame_xy_map[fi] = np.zeros((0, 2), dtype=np.float64)

    geo = build_field_geometry(polygon_px)
    s2_frames_sorted = sorted(b_by_frame.keys())
    s2_frame_set = set(s2_frames_sorted)

    records: list[FrameRecord] = []
    stats = {
        "total_ball_labels": 0,
        "skipped_zero_xy": 0,
        "skipped_no_s2_frame": 0,
        "snapped_off_grid": 0,
        "no_candidate_in_radius": 0,
        "candidate_present": 0,
        "b_sha256": sorted(b_shas),
        "near_sha256": sorted(near_shas),
        "s2_frames": len(b_by_frame),
    }

    for f_str, row in sorted(game_manifest["rows"].items(), key=lambda kv: int(kv[0])):
        action, tx, ty = row[0], row[1], row[2]
        if action != "ball" or tx is None or ty is None:
            continue
        tx_f, ty_f = float(tx), float(ty)
        if tx_f == 0.0 and ty_f == 0.0:
            stats["skipped_zero_xy"] += 1
            continue
        stats["total_ball_labels"] += 1
        f_lbl = int(f_str)

        if f_lbl in s2_frame_set:
            s2_f = f_lbl
        else:
            # Snap to nearest s2 frame within MAX_FRAME_SNAP (cleanlink off-grid labels)
            best_f = None
            for d in range(1, MAX_FRAME_SNAP + 1):
                if (f_lbl - d) in s2_frame_set:
                    best_f = f_lbl - d
                    break
                if (f_lbl + d) in s2_frame_set:
                    best_f = f_lbl + d
                    break
            if best_f is None:
                stats["skipped_no_s2_frame"] += 1
                continue
            s2_f = best_f
            stats["snapped_off_grid"] += 1

        cands = merged_by_frame[s2_f]
        if not cands:
            stats["no_candidate_in_radius"] += 1
            continue

        exp_diam = float(geo.expected_ball_diameter_px(np.array([[tx_f, ty_f]]))[0])
        attr_r = max(40.0, 3.0 * exp_diam)
        cand_xy = frame_xy_map[s2_f]
        dists = np.hypot(cand_xy[:, 0] - tx_f, cand_xy[:, 1] - ty_f)
        min_idx = int(np.argmin(dists))
        if float(dists[min_idx]) >= attr_r:
            stats["no_candidate_in_radius"] += 1
            continue

        stats["candidate_present"] += 1
        labels = np.zeros(len(cands), dtype=np.int32)
        labels[min_idx] = 1

        feats, depths = compute_frame_features(
            s2_frame=s2_f,
            cands=cands,
            frame_xy_map=frame_xy_map,
            player_boxes_norm=pboxes_by_frame[s2_f],
            polygon_px=polygon_px,
            width=width,
            height=height,
        )
        target_depth = polygon_depth_frac(polygon_px, tx_f, ty_f)
        records.append(
            FrameRecord(
                game=game_id,
                frame=f_lbl,
                s2_frame=s2_f,
                target_xy=(tx_f, ty_f),
                target_depth_frac=target_depth,
                target_exp_diam=exp_diam,
                attr_radius=attr_r,
                cand_xy=cand_xy,
                cand_raw_score=np.array(
                    [c["raw_score"] for c in cands], dtype=np.float64
                ),
                cand_depth_frac=depths,
                cand_dist_to_target=dists,
                features=feats,
                labels=labels,
            )
        )

    return records, stats


def _make_hgb(seed: int):
    from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: PLC0415

    return HistGradientBoostingClassifier(
        max_iter=200,
        max_depth=5,
        learning_rate=0.05,
        min_samples_leaf=20,
        l2_regularization=1.0,
        random_state=seed,
    )


def _stack_records(
    records: list[FrameRecord], col_indices: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    x = np.vstack([r.features[:, col_indices] for r in records])
    y = np.concatenate([r.labels for r in records])
    return x, y


def fit_and_score_arm(
    arm: str,
    train_records: list[FrameRecord],
    test_records: list[FrameRecord],
    seed: int = 42,
) -> tuple[list[np.ndarray], object]:
    """Fit an arm on train_records and return per-frame candidate scores on test_records."""
    core_idx = list(range(len(CORE_FEATURES)))
    all_idx = list(range(len(ALL_FEATURES)))

    if arm == "baseline":
        return [r.cand_raw_score.copy() for r in test_records], None

    if arm == "single":
        x_tr, y_tr = _stack_records(train_records, core_idx)
        clf = _make_hgb(seed)
        clf.fit(x_tr, y_tr)
        preds = [clf.predict_proba(r.features[:, core_idx])[:, 1] for r in test_records]
        return preds, clf

    if arm == "distance-as-input":
        x_tr, y_tr = _stack_records(train_records, all_idx)
        clf = _make_hgb(seed)
        clf.fit(x_tr, y_tr)
        preds = [clf.predict_proba(r.features[:, all_idx])[:, 1] for r in test_records]
        return preds, clf

    if arm == "distance-nodwell":
        nodwell_idx = [
            i
            for i, name in enumerate(ALL_FEATURES)
            if name not in ("dwell_frac_10s", "dwell_frac_3s", "dwell_count_10s")
        ]
        x_tr, y_tr = _stack_records(train_records, nodwell_idx)
        clf = _make_hgb(seed)
        clf.fit(x_tr, y_tr)
        preds = [
            clf.predict_proba(r.features[:, nodwell_idx])[:, 1] for r in test_records
        ]
        return preds, clf

    if arm == "band-split":
        x_tr, y_tr = _stack_records(train_records, core_idx)
        d_tr = np.concatenate([r.cand_depth_frac for r in train_records])
        near_mask = d_tr < BAND_SPLIT_DEPTH
        far_mask = ~near_mask

        clf_near = _make_hgb(seed)
        clf_far = _make_hgb(seed)
        clf_near.fit(x_tr[near_mask], y_tr[near_mask])
        clf_far.fit(x_tr[far_mask], y_tr[far_mask])

        preds: list[np.ndarray] = []
        for r in test_records:
            scores = np.zeros(len(r.labels), dtype=np.float64)
            nm = r.cand_depth_frac < BAND_SPLIT_DEPTH
            fm = ~nm
            if nm.any():
                scores[nm] = clf_near.predict_proba(r.features[nm][:, core_idx])[:, 1]
            if fm.any():
                scores[fm] = clf_far.predict_proba(r.features[fm][:, core_idx])[:, 1]
            preds.append(scores)
        return preds, {"near": clf_near, "far": clf_far}

    raise ValueError(f"Unknown arm: {arm}")


def score_sequence_rows(
    arm: str,
    model: object,
    b_by_frame: dict[int, list],
    near_by_frame: dict[int, list],
    pboxes_by_frame: dict[int, list],
    polygon_px: np.ndarray,
    width: int,
    height: int,
) -> dict[int, np.ndarray]:
    """Score every frame of a stage-2 window and return ``{frame: (N, 3) [x, y, prob]}``."""
    core_idx = list(range(len(CORE_FEATURES)))
    all_idx = list(range(len(ALL_FEATURES)))

    merged_by_frame: dict[int, list[dict]] = {}
    frame_xy_map: dict[int, np.ndarray] = {}
    for fi, b_raw in b_by_frame.items():
        n_raw = near_by_frame.get(fi, [])
        cands = merge_b_and_near(b_raw, n_raw, width, height)
        merged_by_frame[fi] = cands
        if cands:
            frame_xy_map[fi] = np.array(
                [[c["x"], c["y"]] for c in cands], dtype=np.float64
            )
        else:
            frame_xy_map[fi] = np.zeros((0, 2), dtype=np.float64)

    out: dict[int, np.ndarray] = {}
    for fi, cands in merged_by_frame.items():
        if not cands:
            out[fi] = np.zeros((0, 3), dtype=np.float64)
            continue
        xy = frame_xy_map[fi]
        if arm == "baseline":
            scores = np.array([c["raw_score"] for c in cands], dtype=np.float64)
        else:
            feats, depths = compute_frame_features(
                s2_frame=fi,
                cands=cands,
                frame_xy_map=frame_xy_map,
                player_boxes_norm=pboxes_by_frame.get(fi, []),
                polygon_px=polygon_px,
                width=width,
                height=height,
            )
            if arm == "single":
                scores = model.predict_proba(feats[:, core_idx])[:, 1]
            elif arm == "distance-as-input":
                scores = model.predict_proba(feats[:, all_idx])[:, 1]
            elif arm == "distance-nodwell":
                nodwell_idx = [
                    i
                    for i, name in enumerate(ALL_FEATURES)
                    if name
                    not in ("dwell_frac_10s", "dwell_frac_3s", "dwell_count_10s")
                ]
                scores = model.predict_proba(feats[:, nodwell_idx])[:, 1]
            elif arm == "band-split":
                scores = np.zeros(len(cands), dtype=np.float64)
                nm = depths < BAND_SPLIT_DEPTH
                fm = ~nm
                if nm.any():
                    scores[nm] = model["near"].predict_proba(feats[nm][:, core_idx])[
                        :, 1
                    ]
                if fm.any():
                    scores[fm] = model["far"].predict_proba(feats[fm][:, core_idx])[
                        :, 1
                    ]
            else:
                raise ValueError(f"Unknown arm: {arm}")
        out[fi] = np.column_stack([xy[:, 0], xy[:, 1], scores])
    return out


def eval_predictions(records: list[FrameRecord], preds: list[np.ndarray]) -> dict:
    """Compute top-1 ball-hit metrics overall, near-band, and far-band."""
    hits = near_hits = far_hits = 0
    near_n = far_n = 0
    for r, s in zip(records, preds, strict=True):
        top_idx = int(np.argmax(s))
        hit = int(float(r.cand_dist_to_target[top_idx]) < r.attr_radius)
        hits += hit
        if r.target_depth_frac < BAND_SPLIT_DEPTH:
            near_n += 1
            near_hits += hit
        else:
            far_n += 1
            far_hits += hit
    total = len(records)
    return {
        "frames": total,
        "hits": hits,
        "acc": hits / total if total else 0.0,
        "near_frames": near_n,
        "near_hits": near_hits,
        "near_acc": near_hits / near_n if near_n else None,
        "far_frames": far_n,
        "far_hits": far_hits,
        "far_acc": far_hits / far_n if far_n else None,
    }


def run_logo(
    by_game: dict[str, list[FrameRecord]],
    arms: tuple[str, ...] = ("baseline", "single", "distance-as-input", "band-split"),
    seed: int = 42,
) -> tuple[dict, dict[str, dict[str, list[np.ndarray]]], dict[str, dict[str, object]]]:
    """Run Leave-One-Game-Out evaluation across all games for every arm."""
    games = sorted(by_game.keys())
    results: dict[str, dict] = {}
    all_preds: dict[str, dict[str, list[np.ndarray]]] = {a: {} for a in arms}
    all_models: dict[str, dict[str, object]] = {a: {} for a in arms}

    for arm in arms:
        per_game: dict[str, dict] = {}
        for held_out in games:
            train_recs = [r for g in games if g != held_out for r in by_game[g]]
            test_recs = by_game[held_out]
            preds, model = fit_and_score_arm(arm, train_recs, test_recs, seed=seed)
            all_preds[arm][held_out] = preds
            all_models[arm][held_out] = model
            per_game[held_out] = eval_predictions(test_recs, preds)

        total_frames = sum(v["frames"] for v in per_game.values())
        total_hits = sum(v["hits"] for v in per_game.values())
        near_frames = sum(v["near_frames"] for v in per_game.values())
        near_hits = sum(v["near_hits"] for v in per_game.values())
        far_frames = sum(v["far_frames"] for v in per_game.values())
        far_hits = sum(v["far_hits"] for v in per_game.values())

        macro_acc = float(np.mean([v["acc"] for v in per_game.values()]))
        near_accs = [
            v["near_acc"] for v in per_game.values() if v["near_acc"] is not None
        ]
        far_accs = [v["far_acc"] for v in per_game.values() if v["far_acc"] is not None]

        b_trained_games = [g for g in games if g != UNSEEN_GAME]
        b_tr_macro = float(np.mean([per_game[g]["acc"] for g in b_trained_games]))
        b_tr_hits = sum(per_game[g]["hits"] for g in b_trained_games)
        b_tr_frames = sum(per_game[g]["frames"] for g in b_trained_games)

        results[arm] = {
            "macro_acc": macro_acc,
            "pooled_acc": total_hits / total_frames if total_frames else 0.0,
            "total_hits": total_hits,
            "total_frames": total_frames,
            "near_macro_acc": float(np.mean(near_accs)) if near_accs else None,
            "near_pooled_acc": near_hits / near_frames if near_frames else None,
            "near_hits": near_hits,
            "near_frames": near_frames,
            "far_macro_acc": float(np.mean(far_accs)) if far_accs else None,
            "far_pooled_acc": far_hits / far_frames if far_frames else None,
            "far_hits": far_hits,
            "far_frames": far_frames,
            "b_trained_7_macro_acc": b_tr_macro,
            "b_trained_7_pooled_acc": b_tr_hits / b_tr_frames if b_tr_frames else 0.0,
            "unseen_game": per_game.get(UNSEEN_GAME),
            "per_game": per_game,
        }

    return results, all_preds, all_models


def run_learning_curve(
    by_game: dict[str, list[FrameRecord]],
    arm: str,
    ks: tuple[int, ...] = (2, 4, 6, 7),
    n_seeds: int = 5,
    base_seed: int = 100,
) -> dict:
    """Seeded learning curve over k training games in LOGO."""
    games = sorted(by_game.keys())
    curve: dict[str, dict] = {}
    for k in ks:
        seed_macros = []
        seed_pooled = []
        seed_unseen = []
        max_combos = len(list(itertools.combinations(range(len(games) - 1), k)))
        actual_seeds = 1 if max_combos == 1 else n_seeds
        for s_idx in range(actual_seeds):
            rng = np.random.default_rng(base_seed + k * 31 + s_idx)
            per_game_acc = []
            tot_hits = 0
            tot_frames = 0
            unseen_acc = None
            for held_out in games:
                others = [g for g in games if g != held_out]
                chosen = (
                    others
                    if k >= len(others)
                    else list(rng.choice(others, size=k, replace=False))
                )
                train_recs = [r for g in chosen for r in by_game[g]]
                test_recs = by_game[held_out]
                preds, _ = fit_and_score_arm(
                    arm, train_recs, test_recs, seed=base_seed + s_idx
                )
                ev = eval_predictions(test_recs, preds)
                per_game_acc.append(ev["acc"])
                tot_hits += ev["hits"]
                tot_frames += ev["frames"]
                if held_out == UNSEEN_GAME:
                    unseen_acc = ev["acc"]
            seed_macros.append(float(np.mean(per_game_acc)))
            seed_pooled.append(tot_hits / tot_frames if tot_frames else 0.0)
            if unseen_acc is not None:
                seed_unseen.append(unseen_acc)
        curve[str(k)] = {
            "k": k,
            "n_seeds": actual_seeds,
            "macro_acc_mean": float(np.mean(seed_macros)),
            "macro_acc_std": float(np.std(seed_macros)),
            "pooled_acc_mean": float(np.mean(seed_pooled)),
            "pooled_acc_std": float(np.std(seed_pooled)),
            "unseen_acc_mean": float(np.mean(seed_unseen)) if seed_unseen else None,
            "seed_macros": seed_macros,
        }
    return curve


def permutation_importance_logo(
    by_game: dict[str, list[FrameRecord]],
    arm: str,
    models_by_game: dict[str, object],
    n_repeats: int = 5,
    seed: int = 7,
) -> list[dict]:
    """Held-out LOGO permutation importance measured as drop in macro top-1 accuracy."""
    feat_names = ALL_FEATURES if arm == "distance-as-input" else CORE_FEATURES
    col_indices = list(range(len(feat_names)))
    games = sorted(by_game.keys())
    rng = np.random.default_rng(seed)

    def _score_game(
        g: str, recs: list[FrameRecord], feat_mats: list[np.ndarray]
    ) -> float:
        m = models_by_game[g]
        hits = 0
        for r, fm in zip(recs, feat_mats, strict=True):
            if arm == "band-split":
                scores = np.zeros(len(r.labels), dtype=np.float64)
                nm = r.cand_depth_frac < BAND_SPLIT_DEPTH
                fm_mask = ~nm
                if nm.any():
                    scores[nm] = m["near"].predict_proba(fm[nm])[:, 1]
                if fm_mask.any():
                    scores[fm_mask] = m["far"].predict_proba(fm[fm_mask])[:, 1]
            else:
                scores = m.predict_proba(fm)[:, 1]
            top_idx = int(np.argmax(scores))
            if float(r.cand_dist_to_target[top_idx]) < r.attr_radius:
                hits += 1
        return hits / len(recs) if recs else 0.0

    base_mats = {g: [r.features[:, col_indices] for r in by_game[g]] for g in games}
    base_macro = float(
        np.mean([_score_game(g, by_game[g], base_mats[g]) for g in games])
    )

    out = []
    for col_i, fname in enumerate(feat_names):
        drops = []
        for _ in range(n_repeats):
            per_game_scores = []
            for g in games:
                recs = by_game[g]
                all_vals = np.concatenate([m[:, col_i] for m in base_mats[g]])
                perm_vals = rng.permutation(all_vals)
                perm_mats = []
                offset = 0
                for m in base_mats[g]:
                    c = m.copy()
                    c[:, col_i] = perm_vals[offset : offset + len(m)]
                    offset += len(m)
                    perm_mats.append(c)
                per_game_scores.append(_score_game(g, recs, perm_mats))
            drops.append(base_macro - float(np.mean(per_game_scores)))
        out.append(
            {
                "feature": fname,
                "macro_acc_drop_mean": float(np.mean(drops)),
                "macro_acc_drop_std": float(np.std(drops)),
            }
        )
    out.sort(key=lambda d: d["macro_acc_drop_mean"], reverse=True)
    return out


def analyze_errors(
    by_game: dict[str, list[FrameRecord]],
    preds_by_game: dict[str, list[np.ndarray]],
) -> dict:
    """Categorize remaining top-1 misses across all held-out LOGO folds."""
    idx_poly = ALL_FEATURES.index("poly_signed_dist_px")
    idx_dwell = ALL_FEATURES.index("dwell_frac_10s")
    idx_adj = ALL_FEATURES.index("min_dist_adj")

    total = misses = 0
    near_miss = far_miss = 0
    chosen_outside_poly = 0
    chosen_static_decoy = 0
    chosen_blip = 0
    true_ball_higher_raw = 0
    true_ball_lower_raw = 0
    miss_rank_of_true: list[int] = []

    for g, recs in sorted(by_game.items()):
        for r, s in zip(recs, preds_by_game[g], strict=True):
            total += 1
            top_idx = int(np.argmax(s))
            if float(r.cand_dist_to_target[top_idx]) < r.attr_radius:
                continue
            misses += 1
            if r.target_depth_frac < BAND_SPLIT_DEPTH:
                near_miss += 1
            else:
                far_miss += 1
            if float(r.features[top_idx, idx_poly]) < 0.0:
                chosen_outside_poly += 1
            dwell_v = float(r.features[top_idx, idx_dwell])
            if np.isfinite(dwell_v) and dwell_v >= 0.3:
                chosen_static_decoy += 1
            adj_v = float(r.features[top_idx, idx_adj])
            if (not np.isfinite(adj_v)) or adj_v > 100.0:
                chosen_blip += 1

            true_idx = int(np.argmax(r.labels))
            if r.cand_raw_score[true_idx] > r.cand_raw_score[top_idx]:
                true_ball_higher_raw += 1
            else:
                true_ball_lower_raw += 1
            order = np.argsort(-s, kind="stable")
            miss_rank_of_true.append(int(np.where(order == true_idx)[0][0]) + 1)

    return {
        "total_frames": total,
        "total_misses": misses,
        "near_band_misses": near_miss,
        "far_band_misses": far_miss,
        "chosen_outside_polygon": chosen_outside_poly,
        "chosen_static_decoy_dwell_ge_0.3": chosen_static_decoy,
        "chosen_1frame_blip_adj_gt_100px": chosen_blip,
        "true_ball_had_higher_raw_score": true_ball_higher_raw,
        "true_ball_had_lower_or_eq_raw_score": true_ball_lower_raw,
        "true_ball_rank2_on_miss": sum(rk == 2 for rk in miss_rank_of_true),
        "true_ball_rank3plus_on_miss": sum(rk >= 3 for rk in miss_rank_of_true),
    }


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--s2-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    add_holdout_args(p)
    args = p.parse_args()
    holdout = holdout_from_args(args)
    if holdout.sets:
        raise SystemExit(
            "this manifest's rows do not say which set they came from: hold out games, "
            "or rebuild the manifest without the sets"
        )

    t0 = time.monotonic()
    manifest = json.loads(args.manifest.read_bytes())
    reolink_games = sorted(
        g
        for g, v in manifest["games"].items()
        if v.get("camera") == "reolink" and g not in holdout.games
    )
    if not reolink_games:
        raise SystemExit("No Reolink games found in manifest")

    by_game: dict[str, list[FrameRecord]] = {}
    game_stats: dict[str, dict] = {}
    for g in reolink_games:
        recs, st = load_game_records(g, manifest["games"][g], args.s2_dir / g)
        by_game[g] = recs
        game_stats[g] = st
        print(
            f"[load] {g}: cand_present={st['candidate_present']}/{st['total_ball_labels']} "
            f"(snapped={st['snapped_off_grid']}, no_cand={st['no_candidate_in_radius']})",
            flush=True,
        )

    load_s = time.monotonic() - t0
    print(f"Loaded {len(reolink_games)} Reolink games in {load_s:.1f}s", flush=True)

    arms = ("baseline", "single", "distance-as-input", "band-split")
    logo_results, all_preds, all_models = run_logo(by_game, arms=arms, seed=args.seed)

    # Determine winning learned arm by macro-LOGO accuracy
    learned_arms = ("single", "distance-as-input", "band-split")
    best_arm = max(learned_arms, key=lambda a: logo_results[a]["macro_acc"])
    base_res = logo_results["baseline"]
    best_res = logo_results[best_arm]

    games_improved = sum(
        best_res["per_game"][g]["acc"] > base_res["per_game"][g]["acc"]
        for g in reolink_games
    )
    unseen_delta = (
        best_res["per_game"][UNSEEN_GAME]["acc"]
        - base_res["per_game"][UNSEEN_GAME]["acc"]
    )
    macro_delta_pp = (best_res["macro_acc"] - base_res["macro_acc"]) * 100.0
    pass_rule = {
        "best_arm": best_arm,
        "macro_delta_pp": round(macro_delta_pp, 3),
        "meets_macro_ge_5pp": macro_delta_pp >= 5.0,
        "games_improved": games_improved,
        "total_games": len(reolink_games),
        "meets_games_ge_6_of_8": games_improved >= 6,
        "unseen_delta_pp": round(unseen_delta * 100.0, 3),
        "meets_unseen_no_regress": unseen_delta >= 0.0,
        "overall_pass": (
            macro_delta_pp >= 5.0 and games_improved >= 6 and unseen_delta >= 0.0
        ),
    }

    print(
        f"\nBest arm: {best_arm} | macro delta: {macro_delta_pp:+.2f} pp | improved: {games_improved}/8 | unseen delta: {unseen_delta * 100:+.2f} pp | PASS={pass_rule['overall_pass']}",
        flush=True,
    )

    # Learning curve for winning arm + baseline
    lc_best = run_learning_curve(by_game, best_arm, ks=(2, 4, 6, 7), n_seeds=5)
    lc_base = run_learning_curve(by_game, "baseline", ks=(2, 4, 6, 7), n_seeds=1)

    # Feature importances & error analysis for winning arm
    feat_imp = permutation_importance_logo(
        by_game, best_arm, all_models[best_arm], n_repeats=5, seed=args.seed
    )
    err_analysis = analyze_errors(by_game, all_preds[best_arm])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    provenance = {
        "experiment_id": "EXP-CHOOSER-01",
        "git_commit": _git_commit(),
        "manifest_path": str(args.manifest),
        "manifest_sha256": _file_sha256(args.manifest),
        "s2_dir": str(args.s2_dir),
        "games_included": reolink_games,
        "fairport_excluded_reason": "Fairport 05.30 (hyb07-20261210) has person_tiles=4 (vs 3) and lacks near-*.json with (x, y, score, w, h) rows; not mixed.",
        "dahua_excluded": True,
        "locked_games_touched": False,
        "holdout": holdout.record(),
        "banned_features_excluded": [
            "b_size_norm",
            "b_flag",
            "polygon_hard_filter",
            "track_history",
        ],
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }

    summary = {
        "provenance": provenance,
        "pass_rule": pass_rule,
        "logo_results": logo_results,
        "game_stats": game_stats,
        "top_10_features": feat_imp[:10],
        "all_feature_importances": feat_imp,
        "error_analysis": err_analysis,
    }
    (args.out_dir / "results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (args.out_dir / "learning_curve.json").write_text(
        json.dumps(
            {"winning_arm": best_arm, "winning": lc_best, "baseline": lc_base}, indent=2
        ),
        encoding="utf-8",
    )

    # Write human-readable markdown summary table
    lines = [
        "# EXP-CHOOSER-01 Results",
        "",
        f"- **Winning arm:** `{best_arm}`",
        f"- **Pass rule:** `{'PASS' if pass_rule['overall_pass'] else 'FAIL'}` "
        f"(macro delta `{macro_delta_pp:+.2f} pp`, improved `{games_improved}/8`, "
        f"unseen West Seneca delta `{unseen_delta * 100:+.2f} pp`)",
        f"- **Commit:** `{provenance['git_commit']}`",
        "",
        "## Arm Comparison (8-Game Reolink LOGO, Candidate-Present Frames)",
        "",
        "| Arm | Macro LOGO | Pooled | Near Macro / Pooled | Far Macro / Pooled | 7 B-trained Macro | Unseen West Seneca |",
        "|---|---|---|---|---|---|---|",
    ]
    for arm in arms:
        r = logo_results[arm]
        u = r["unseen_game"]
        lines.append(
            f"| `{arm}` | {r['macro_acc'] * 100:.2f}% | {r['pooled_acc'] * 100:.2f}% ({r['total_hits']}/{r['total_frames']}) "
            f"| {r['near_macro_acc'] * 100:.2f}% / {r['near_pooled_acc'] * 100:.2f}% "
            f"| {r['far_macro_acc'] * 100:.2f}% / {r['far_pooled_acc'] * 100:.2f}% "
            f"| {r['b_trained_7_macro_acc'] * 100:.2f}% "
            f"| {u['acc'] * 100:.2f}% ({u['hits']}/{u['frames']}) |"
        )
    lines.extend(
        [
            "",
            "## Per-Game Top-1 Accuracy",
            "",
            "| Game | Layer | Frames | Baseline | Single | Distance-as-Input | Band-Split |",
            "|---|---|---|---|---|---|---|",
        ]
    )
    for g in reolink_games:
        layer = "unseen" if g == UNSEEN_GAME else "ceiling (B-trained)"
        n_fr = logo_results["baseline"]["per_game"][g]["frames"]
        vals = [f"{logo_results[a]['per_game'][g]['acc'] * 100:.2f}%" for a in arms]
        lines.append(f"| `{g}` | {layer} | {n_fr} | {' | '.join(vals)} |")

    lines.extend(
        [
            "",
            f"## Learning Curve (`{best_arm}`)",
            "",
            "| Train Games (k) | Seeds | Macro LOGO (mean ± std) | Pooled | Unseen West Seneca |",
            "|---|---|---|---|---|",
        ]
    )
    for k in ("2", "4", "6", "7"):
        c = lc_best[k]
        lines.append(
            f"| {c['k']} | {c['n_seeds']} | {c['macro_acc_mean'] * 100:.2f}% ± {c['macro_acc_std'] * 100:.2f}% "
            f"| {c['pooled_acc_mean'] * 100:.2f}% | {c['unseen_acc_mean'] * 100:.2f}% |"
        )

    lines.extend(
        [
            "",
            f"## Top 10 Feature Importances (`{best_arm}`, LOGO Permutation Drop)",
            "",
            "| Rank | Feature | Macro Acc Drop (pp) |",
            "|---|---|---|",
        ]
    )
    for idx, fi in enumerate(feat_imp[:10], 1):
        lines.append(
            f"| {idx} | `{fi['feature']}` | {fi['macro_acc_drop_mean'] * 100:+.3f} ± {fi['macro_acc_drop_std'] * 100:.3f} |"
        )

    (args.out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved results to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
