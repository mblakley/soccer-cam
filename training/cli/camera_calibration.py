"""Calibrate the camera model on painted field lines, and measure it on lines it was not fitted on.

For each game: a median of several frames (players removed) and the human-set outline. Steps:

1. Outline-only pose: the outline's vertices lie on the touchlines and goal lines (0-4 near,
   5-9 far, 9-0 left, 4-5 right), fitted under the ideal panorama (no lens correction).
2. Painted-line pixels: bright, unsaturated, thin (white top-hat) pixels near the outline,
   assigned to the nearest field line (near, far, left, right, halfway) under the current
   model, in a narrowing band, refitting the pose between passes.
3. Hold-out split: each line's pixels are cut into ten runs along the line; even runs fit,
   odd runs measure. Games of one camera model share one lens, fitted on the other games
   (leave one game out) when there are at least two.
4. Residuals (pixel distance from the line's image) on the held-out runs, by line and by
   position across the frame (ends, middle, near the seam), for three models: the framer's
   flat homography on the outline, the ideal panorama with a fitted pose, and the lens model.

usage: python -m training.cli.camera_calibration <spec.json> <out_dir>
spec: {"games": [{"game", "camera", "image", "polygon" (10 x 2 px)}]}
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

from video_grouper.inference.camera_model import (
    CameraModel,
    Lens,
    field_lines,
    fit_lens_and_poses,
    fit_pose,
)
from video_grouper.inference.world_geometry import build_field_geometry

LINES = ("near", "far", "left", "right", "halfway")
OUTLINE = {
    "near": [0, 1, 2, 3, 4],
    "far": [5, 6, 7, 8, 9],
    "left": [9, 0],
    "right": [4, 5],
}
BANDS_PX = (40.0, 20.0, 10.0)
MAX_PER_LINE = 1500
RUNS = 10


def white_pixels(img, polygon, reach_px=120):
    """Pixels that look like paint: brighter than their surroundings, unsaturated, near the field."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2]
    k = max(9, int(round(img.shape[1] / 7680 * 25)) | 1)
    top = cv2.morphologyEx(
        v, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    )
    mask = (top > 30) & (hsv[:, :, 1] < 70) & (v > 140)
    field = np.zeros(v.shape, np.uint8)
    cv2.fillPoly(field, [np.asarray(polygon, np.int32).reshape(-1, 1, 2)], 255)
    field = cv2.dilate(
        field, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach_px + 1,) * 2)
    )
    ys, xs = np.nonzero(mask & (field > 0))
    return np.c_[xs, ys].astype(np.float64) + 0.5


def assign(cam, pts, band_px, margin_m=3.0):
    """Points within ``band_px`` of a line's image (and over the line's extent) -> {line: points}."""
    pose = cam.pose
    ref = field_lines(pose.length_m, pose.width_m)
    g = cam.ground(pts)
    res = np.full((len(pts), len(LINES)), np.inf)
    for j, name in enumerate(LINES):
        a, b = (np.asarray(p) for p in ref[name])
        d = b - a
        t = ((g - a) @ d) / (d @ d)
        span = (
            np.isfinite(t)
            & (t * np.linalg.norm(d) > -margin_m)
            & ((t - 1) * np.linalg.norm(d) < margin_m)
        )
        r = np.abs(cam.line_residual_px(pts, a, b))
        res[span, j] = r[span]
    best = np.argmin(res, axis=1)
    ok = res[np.arange(len(pts)), best] < band_px
    out = {}
    rng = np.random.default_rng(0)
    for j, name in enumerate(LINES):
        sel = pts[ok & (best == j)]
        if len(sel) > MAX_PER_LINE:
            sel = sel[np.sort(rng.choice(len(sel), MAX_PER_LINE, replace=False))]
        out[name] = sel
    return out


def split_runs(cam, lines):
    """Each line's points cut into RUNS runs along the line: (fit set, held-out set)."""
    ref = field_lines(cam.pose.length_m, cam.pose.width_m)
    fit, held = {}, {}
    for name, pts in lines.items():
        if not len(pts):
            fit[name], held[name] = pts, pts
            continue
        a, b = (np.asarray(p) for p in ref[name])
        t = np.clip(((cam.ground(pts) - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 0.9999)
        run = np.nan_to_num(t * RUNS, nan=0).astype(int)
        fit[name], held[name] = pts[run % 2 == 0], pts[run % 2 == 1]
    return fit, held


def homography_residuals(polygon, lines):
    """The framer's flat homography: pixel -> ground -> nearest point on the line -> pixel."""
    geo = build_field_geometry(np.asarray(polygon, np.float32))
    L, W = geo.field_length_m, geo.field_width_m
    ref = field_lines(L, W)
    out = {}
    for name, pts in lines.items():
        if not len(pts):
            out[name] = np.zeros(0)
            continue
        a, b = (np.asarray(p) for p in ref[name])
        g = geo.image_to_world(pts)
        t = ((g - a) @ (b - a)) / ((b - a) @ (b - a))
        back = geo.world_to_image(a + t[:, None] * (b - a))
        out[name] = np.linalg.norm(back - pts, axis=1)
    return out


def model_residuals(cam, lines):
    ref = field_lines(cam.pose.length_m, cam.pose.width_m)
    return {
        n: np.abs(cam.line_residual_px(p, *ref[n])) if len(p) else np.zeros(0)
        for n, p in lines.items()
    }


def zone_of(x, width, seam=0.5):
    f = x / width
    if f < 0.12 or f > 0.88:
        return "ends"
    if abs(f - seam) < 0.06:
        return "seam"
    return "middle"


def table(res, lines, width):
    rows = {}
    for name, r in res.items():
        if not len(r):
            continue
        z = np.array([zone_of(x, width) for x in lines[name][:, 0]])
        for zone in ("ends", "middle", "seam", "all"):
            m = np.ones(len(r), bool) if zone == "all" else z == zone
            if m.any():
                rows[f"{name}/{zone}"] = {
                    "n": int(m.sum()),
                    "median": round(float(np.median(r[m])), 2),
                    "p90": round(float(np.percentile(r[m], 90)), 2),
                }
    allr = np.concatenate([r for r in res.values() if len(r)])
    rows["ALL"] = {
        "n": len(allr),
        "median": round(float(np.median(allr)), 2),
        "p90": round(float(np.percentile(allr, 90)), 2),
    }
    return rows


def outline_lines(polygon):
    p = np.asarray(polygon, np.float64)
    return {name: p[idx] for name, idx in OUTLINE.items()}


def calibrate_game(g):
    img = cv2.imread(g["image"])
    h, w = img.shape[:2]
    size = (w, h)
    lens0 = Lens()
    pose, _ = fit_pose(lens0, size, outline_lines(g["polygon"]))
    cam = CameraModel(lens0, pose, w, h)
    pts = white_pixels(img, g["polygon"])
    for band in BANDS_PX:
        lines = assign(cam, pts, band)
        pose, _ = fit_pose(lens0, size, lines, length_m=pose.length_m)
        cam = cam.with_pose(pose)
    lines = assign(cam, pts, BANDS_PX[-1])
    fit, held = split_runs(cam, lines)
    pose_fit, _ = fit_pose(lens0, size, fit, length_m=pose.length_m)
    return {
        "size": size,
        "img": img,
        "lines": lines,
        "fit": fit,
        "held": held,
        "pose_ideal": pose_fit,
        "white": len(pts),
    }


def overlay(path, g, cal, cam_ideal, cam_lens):
    img = cal["img"].copy()
    colours = {
        "near": (0, 255, 0),
        "far": (0, 200, 255),
        "left": (255, 0, 255),
        "right": (255, 0, 255),
        "halfway": (255, 255, 0),
    }
    for name, pts in cal["lines"].items():
        for x, y in pts.astype(int):
            cv2.circle(img, (x, y), 2, colours[name], -1)
    geo = build_field_geometry(np.asarray(g["polygon"], np.float32))
    for cam, col in ((cam_ideal, (0, 0, 255)), (cam_lens, (255, 255, 255))):
        for a, b in field_lines(cam.pose.length_m, cam.pose.width_m).values():
            t = np.linspace(0, 1, 400)[:, None]
            px = cam.project(np.asarray(a) + t * (np.asarray(b) - np.asarray(a)))
            cv2.polylines(
                img, [px.astype(np.int32).reshape(-1, 1, 2)], False, col, 2, cv2.LINE_AA
            )
    for a, b in field_lines(geo.field_length_m, geo.field_width_m).values():
        t = np.linspace(0, 1, 400)[:, None]
        px = geo.world_to_image(np.asarray(a) + t * (np.asarray(b) - np.asarray(a)))
        cv2.polylines(
            img,
            [px.astype(np.int32).reshape(-1, 1, 2)],
            False,
            (0, 140, 255),
            2,
            cv2.LINE_AA,
        )
    cv2.imwrite(str(path), img)


def main():
    spec = json.load(open(sys.argv[1]))
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    cals = {}
    for g in spec["games"]:
        cals[g["game"]] = calibrate_game(g)
        c = cals[g["game"]]
        print(
            g["game"],
            "white px",
            c["white"],
            {k: len(v) for k, v in c["lines"].items()},
            flush=True,
        )
    report = {}
    by_camera = {}
    for g in spec["games"]:
        by_camera.setdefault(g["camera"], []).append(g)
    lenses = {}
    for camera, games in by_camera.items():
        # shared lens on all games of the model (for the 2 px sharing check and the overlays)
        items = [
            {
                "size": cals[g["game"]]["size"],
                "lines": cals[g["game"]]["fit"],
                "pose": cals[g["game"]]["pose_ideal"],
            }
            for g in games
        ]
        lens_all, poses_all = fit_lens_and_poses(items)
        lenses[camera] = {
            "lens": lens_all,
            "poses": dict(zip([g["game"] for g in games], poses_all, strict=True)),
        }
        print(camera, "shared lens", lens_all, flush=True)
        for i, g in enumerate(games):
            c = cals[g["game"]]
            w, h = c["size"]
            own_lens, (own_pose,) = fit_lens_and_poses([items[i]])
            if (
                len(games) > 1
            ):  # lens from the other games, pose from this game's fit runs
                lens_lo, _ = fit_lens_and_poses(
                    [it for j, it in enumerate(items) if j != i]
                )
            else:
                lens_lo = own_lens
            pose_lo, _ = fit_pose(
                lens_lo, c["size"], c["fit"], length_m=c["pose_ideal"].length_m
            )
            res = {
                "flat homography (framer today)": homography_residuals(
                    g["polygon"], c["held"]
                ),
                "ideal panorama + fitted pose": model_residuals(
                    CameraModel(Lens(), c["pose_ideal"], w, h), c["held"]
                ),
                "lens from other games + pose": model_residuals(
                    CameraModel(lens_lo, pose_lo, w, h), c["held"]
                ),
                "lens fitted on this game + pose": model_residuals(
                    CameraModel(own_lens, own_pose, w, h), c["held"]
                ),
            }
            report[g["game"]] = {
                "camera": camera,
                "pose_ideal": {
                    "rotvec": list(c["pose_ideal"].rotvec),
                    "centre_m": list(c["pose_ideal"].centre),
                    "length_m": c["pose_ideal"].length_m,
                },
                "lens_own": own_lens.to_vector().round(4).tolist(),
                "lens_others": lens_lo.to_vector().round(4).tolist(),
                "held_out_points": {k: len(v) for k, v in c["held"].items()},
                "residual_px": {k: table(v, c["held"], w) for k, v in res.items()},
            }
            overlay(
                out / f"{g['game']}-overlay.jpg",
                g,
                c,
                CameraModel(Lens(), c["pose_ideal"], w, h),
                CameraModel(lens_lo, pose_lo, w, h),
            )
            print(
                g["game"],
                {k: v["ALL"] for k, v in report[g["game"]]["residual_px"].items()},
                flush=True,
            )
    report["_lenses"] = {
        k: v["lens"].to_vector().round(5).tolist() for k, v in lenses.items()
    }
    (out / "calibration.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
