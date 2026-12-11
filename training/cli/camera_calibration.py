"""Calibrate the camera model on painted field lines, and measure it on lines it was not fitted on.

For each game: a median of several frames (players removed) and the human-set outline. Steps:

1. Outline-only pose: the outline's vertices lie on the touchlines and goal lines (0-4 near,
   5-9 far, 9-0 left, 4-5 right), fitted under the ideal panorama (no lens correction).
2. Painted-line pixels: bright, unsaturated, thin (white top-hat) pixels near the outline with
   grass on both sides of the stroke, cut into short elongated pieces. Each piece goes whole to
   the field line (near, far, left, right, halfway) it follows under the current model, in a
   narrowing band, refitting the pose between passes.
3. Hold-out split: each line's pixels are cut into ten runs along the line; even runs fit,
   odd runs measure. Games of one camera model share one lens, fitted on the other games
   (leave one game out) when there are at least two.
4. Residuals (pixel distance from the line's image) on the held-out runs, by line and by
   position across the frame (ends, middle, near the seam), for three models: the framer's
   flat homography on the outline, the ideal panorama with a fitted pose, and the lens model.

usage: python -m training.cli.camera_calibration <spec.json> <out_dir>
spec: {"games": [{"game", "video_format" (registry), "image", "polygon" (10 x 2 px)}]}
Each camera model (from ``video_format`` and the frame size) gets its own lens; nothing is
shared between models. A game entry may carry ``field_size_m`` ({"length", "width", "source"});
without it the field size is the prior of the team's age group on the game's date
(``training.world_model.geometry.game_field_size``). Every pose fit holds the camera height to
the soft 3.7-4.9 m prior (``HEIGHT_PRIOR_M``).
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

from training.cli import provenance
from training.cli.provenance import png_footer
from training.world_model.geometry import game_field_size
from video_grouper.inference.camera_model import (
    HEIGHT_PRIOR_M,
    CameraModel,
    camera_model_for,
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
BANDS_PX = (150.0, 80.0, 40.0, 20.0, 12.0)  # at 7680 px wide; scaled to the frame
MAX_PER_LINE = 1500
RUNS = 10


def _scaled(img, px):
    return max(1, int(round(img.shape[1] / 7680 * px)))


def grass_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    g = ((h >= 25) & (h <= 95) & (s >= 35) & (v >= 40)).astype(np.float32)
    k = _scaled(img, 5) | 1
    return cv2.blur(g, (k, k))


def white_pixels(img, polygon, reach_px=120, min_tophat=30, max_sat=70, min_v=140):
    """Paint: brighter than its surroundings, unsaturated, near the field, with grass on both
    sides across the stroke (cars, chairs and clothing beyond the touchline have grass on one
    side at most)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2]
    k = max(9, _scaled(img, 25) | 1)
    top = cv2.morphologyEx(
        v, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    )
    mask = (top > min_tophat) & (hsv[:, :, 1] < max_sat) & (v > min_v)
    field = np.zeros(v.shape, np.uint8)
    cv2.fillPoly(field, [np.asarray(polygon, np.int32).reshape(-1, 1, 2)], 255)
    reach = _scaled(img, reach_px)
    field = cv2.dilate(
        field, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1,) * 2)
    )
    ys, xs = np.nonzero(mask & (field > 0))
    grass = grass_mask(img)
    H, W = grass.shape
    ok = np.zeros(len(xs), bool)
    for r in (_scaled(img, 10), _scaled(img, 20)):
        for dx, dy in ((r, 0), (0, r), (r, r), (r, -r)):
            a = grass[np.clip(ys + dy, 0, H - 1), np.clip(xs + dx, 0, W - 1)]
            b = grass[np.clip(ys - dy, 0, H - 1), np.clip(xs - dx, 0, W - 1)]
            ok |= (a > 0.6) & (b > 0.6)
    return np.c_[xs[ok], ys[ok]].astype(np.float64) + 0.5


def paint_segments(img, pts, cell_px=64, min_px=12, min_elong=3.0):
    """Paint pixels grouped into short straight pieces: connected strokes cut by a grid of
    ``cell_px`` cells, kept when elongated (a stroke, not a blob). Assignment works on pieces,
    so a whole stroke goes to one line or none."""
    H, W = img.shape[:2]
    m = np.zeros((H, W), np.uint8)
    xi, yi = pts[:, 0].astype(int), pts[:, 1].astype(int)
    m[yi, xi] = 255
    _, lab = cv2.connectedComponents(m, connectivity=8)
    comp = lab[yi, xi]
    cell = _scaled(img, cell_px)
    key = comp.astype(np.int64) * 10**8 + (yi // cell) * 10**4 + (xi // cell)
    order = np.argsort(key, kind="stable")
    ks, starts = np.unique(key[order], return_index=True)
    segs = []
    for i, st in enumerate(starts):
        en = starts[i + 1] if i + 1 < len(starts) else len(order)
        idx = order[st:en]
        if len(idx) < min_px:
            continue
        q = pts[idx]
        c = np.cov((q - q.mean(0)).T)
        ev = np.sort(np.linalg.eigvalsh(c))
        if ev[1] <= 0 or np.sqrt(ev[1] / max(ev[0], 0.25)) < min_elong:
            continue
        segs.append(q)
    return segs


def halfway_seed(img, segs, polygon, max_tilt_deg=25.0, tol_px=30):
    """The halfway line is the one long stroke near the frame's middle that runs up the image
    (the camera stands near it). Pieces in the middle 40 % of the width, within ``max_tilt_deg``
    of vertical, inside the outline; the largest set lying on one straight line x = a + b y."""
    W = img.shape[1]
    poly = np.asarray(polygon, np.float32).reshape(-1, 1, 2)
    cand = []
    for i, q in enumerate(segs):
        c = q.mean(0)
        if not (0.3 * W < c[0] < 0.7 * W):
            continue
        if cv2.pointPolygonTest(poly, (float(c[0]), float(c[1])), False) < 0:
            continue
        ev, evec = np.linalg.eigh(np.cov((q - c).T))
        d = evec[:, 1]
        if np.degrees(np.arccos(min(1.0, abs(d[1])))) > max_tilt_deg:
            continue
        cand.append(i)
    if len(cand) < 2:
        return set()
    cs = np.array([segs[i].mean(0) for i in cand])
    tol = tol_px * W / 7680
    best = set()
    for a in range(len(cand)):
        for b in range(a + 1, len(cand)):
            (x1, y1), (x2, y2) = cs[a], cs[b]
            if abs(y2 - y1) < 1:
                continue
            k = (x2 - x1) / (y2 - y1)
            if abs(k) > np.tan(np.radians(max_tilt_deg)):
                continue
            r = np.abs(cs[:, 0] - (x1 + k * (cs[:, 1] - y1)))
            inl = {cand[i] for i in np.flatnonzero(r < tol)}
            if sum(len(segs[i]) for i in inl) > sum(len(segs[i]) for i in best):
                best = inl
    return best


def far_edge(img, polygon, step_px=8, search_px=200, guard_px=40):
    """Where the far touchline's paint is faded or absent, the grass ends at the apron's edge.
    Per column under the outline's far side, scanning up from the field, the first row with
    grass below (>0.7 over a short span) and none above (<0.3). Returns (N, 2) px."""
    H, W = img.shape[:2]
    grass = grass_mask(img)
    p = np.asarray(polygon, np.float64)
    far = p[OUTLINE["far"]][::-1] if p[5, 0] > p[9, 0] else p[OUTLINE["far"]]
    xs = np.arange(int(far[:, 0].min()), int(far[:, 0].max()), _scaled(img, step_px))
    yo = np.interp(xs, far[:, 0], far[:, 1])
    span = _scaled(img, 8)
    reach = _scaled(img, search_px)
    out = []
    for x, y0 in zip(xs, yo, strict=True):
        col = grass[:, x]
        lo, hi = max(span, int(y0) - reach), min(H - span, int(y0) + reach)
        # from the field upwards: the first place grass below gives way to no grass above
        # (scanning down from the top would stop on green trees)
        for y in range(hi, lo, -1):
            if col[y : y + span].mean() > 0.7 and col[y - span : y].mean() < 0.3:
                out.append((x + 0.5, y + 0.5))
                break
    out = np.asarray(out, np.float64).reshape(-1, 2)
    # The edge stands in for the touchline only where the human outline (which marks the
    # corners and the line) runs along it; where grass continues to a fence the edge is not the
    # line and is dropped.
    if len(out):
        tol = _scaled(img, guard_px)
        yo_at = np.interp(out[:, 0], far[:, 0], far[:, 1])
        out = out[np.abs(out[:, 1] - yo_at) <= tol]
    return out


def assign(cam, segs, band_px, margin_m=3.0, fixed=None):
    """Each paint piece goes whole to the line whose image it follows: the piece's 90th
    percentile distance from the line under the current model is below ``band_px`` and it lies
    over the line's extent. -> {line: points}."""
    pose = cam.pose
    ref = field_lines(pose.length_m, pose.width_m)
    out = {name: [] for name in LINES}
    fixed = fixed or {}
    for i, q in enumerate(segs):
        if i in fixed:
            out[fixed[i]].append(q)
            continue
        g = cam.ground(q.mean(0, keepdims=True))[0]
        best, bs = None, band_px
        for name in LINES:
            a, b = (np.asarray(p) for p in ref[name])
            d = b - a
            if np.isfinite(g).all():
                t = ((g - a) @ d) / (d @ d)
                if (
                    t * np.linalg.norm(d) < -margin_m
                    or (t - 1) * np.linalg.norm(d) > margin_m
                ):
                    continue
            r = np.abs(cam.line_residual_px(q, a, b))
            sc = float(np.percentile(r, 90))
            if sc < bs:
                best, bs = name, sc
        if best is not None:
            out[best].append(q)
    rng = np.random.default_rng(0)
    res = {}
    for name, qs in out.items():
        sel = np.concatenate(qs) if qs else np.zeros((0, 2))
        if len(sel) > MAX_PER_LINE:
            sel = sel[np.sort(rng.choice(len(sel), MAX_PER_LINE, replace=False))]
        res[name] = sel
    return res


def split_runs(cam, lines):
    """Each line's points cut into RUNS runs along the line (by rank along the points' main
    image direction, so points the model puts above the horizon still split): (fit, held-out)."""
    fit, held = {}, {}
    for name, pts in lines.items():
        if len(pts) < 2:
            fit[name], held[name] = pts, pts[:0]
            continue
        c = pts.mean(0)
        _, evec = np.linalg.eigh(np.cov((pts - c).T))
        s = (pts - c) @ evec[:, 1]
        rank = np.argsort(np.argsort(s))
        run = (rank * RUNS) // len(pts)
        fit[name], held[name] = pts[run % 2 == 0], pts[run % 2 == 1]
    return fit, held


def homography_residuals(polygon, lines, field):
    """The framer's flat homography: pixel -> ground -> nearest point on the line -> pixel."""
    geo = build_field_geometry(
        np.asarray(polygon, np.float32),
        field_length_m=field.length_m,
        field_width_m=field.width_m,
    )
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
    if img is None:
        raise FileNotFoundError(g["image"])
    h, w = img.shape[:2]
    size = (w, h)
    spec = camera_model_for(g["video_format"], w, h)
    lens0 = spec.seed
    field = game_field_size(g["game"], g)
    # a recorded size fixes the length; a prior leaves it free within the pose bounds
    sized = {
        "width_m": field.width_m,
        "height_prior_m": HEIGHT_PRIOR_M,
        "fit_length": not field.measured,
    }
    pose, _ = fit_pose(
        lens0, size, outline_lines(g["polygon"]), length_m=field.length_m, **sized
    )
    cam = CameraModel(lens0, pose, w, h)
    pts = white_pixels(img, g["polygon"])
    segs = paint_segments(img, pts)
    scale = w / 7680
    fixed = dict.fromkeys(halfway_seed(img, segs, g["polygon"]), "halfway")
    if not fixed:
        # a faded halfway line: look again with a fainter paint threshold (seed search only)
        faint = paint_segments(
            img, white_pixels(img, g["polygon"], min_tophat=12, max_sat=90, min_v=110)
        )
        seed = halfway_seed(img, faint, g["polygon"])
        if seed:
            base = len(segs)
            segs = segs + [faint[i] for i in sorted(seed)]
            fixed = dict.fromkeys(range(base, len(segs)), "halfway")
    edge = far_edge(img, g["polygon"])

    p = np.asarray(g["polygon"], np.float64)
    far_span = np.ptp(p[OUTLINE["far"], 0])

    def with_edge(lines):
        # the grass edge stands in for the far line when its paint is not seen along at least a
        # third of the far side (apron ignored: the edge sits a metre or two beyond the line)
        f = lines["far"]
        if len(edge) and (len(f) < 200 or np.ptp(f[:, 0]) < far_span / 3):
            lines = dict(lines, far=edge)
        return lines

    for band in BANDS_PX:
        lines = with_edge(assign(cam, segs, band * scale, fixed=fixed))
        pose, _ = fit_pose(lens0, size, lines, length_m=pose.length_m, **sized)
        cam = cam.with_pose(pose)
    lines = with_edge(assign(cam, segs, BANDS_PX[-1] * scale, fixed=fixed))
    far_source = "grass edge" if lines["far"] is edge else "paint"
    fit, held = split_runs(cam, lines)
    pose_fit, _ = fit_pose(lens0, size, fit, length_m=pose.length_m, **sized)
    return {
        "field": field,
        "size": size,
        "img": img,
        "spec": spec,
        "lines": lines,
        "fit": fit,
        "held": held,
        "pose_ideal": pose_fit,
        "white": len(pts),
        "segments": len(segs),
        "halfway_seed_pieces": len(fixed),
        "far_source": far_source,
    }


def overlay(path, g, cal, cam_ideal, cam_lens, block=None):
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
    geo = build_field_geometry(
        np.asarray(g["polygon"], np.float32),
        field_length_m=cal["field"].length_m,
        field_width_m=cal["field"].width_m,
    )
    for cam, col in ((cam_ideal, (0, 0, 255)), (cam_lens, (255, 255, 255))):
        if cam is None:
            continue
        for a, b in field_lines(cam.pose.length_m, cam.pose.width_m).values():
            t = np.linspace(0, 1, 400)[:, None]
            px = cam.project(np.asarray(a) + t * (np.asarray(b) - np.asarray(a)))
            px = px[np.isfinite(px).all(axis=1)]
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
    if block is not None:
        from PIL import Image  # noqa: PLC0415

        rgb = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        img = cv2.cvtColor(np.asarray(png_footer(rgb, block)), cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), img)


def main():
    spec = json.load(open(sys.argv[1]))
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    block = provenance.build(
        repo=Path(__file__).resolve().parents[2],
        inputs=[g["image"] for g in spec["games"]],
        configs={"spec": spec},
        games=[g["game"] for g in spec["games"]],
    )
    cals = {}
    for g in spec["games"]:
        cals[g["game"]] = calibrate_game(g)
        c = cals[g["game"]]
        print(
            g["game"],
            "white px",
            c["white"],
            {k: len(v) for k, v in c["lines"].items()},
            "halfway seed",
            c["halfway_seed_pieces"],
            "far from",
            c["far_source"],
            flush=True,
        )
    report = {}
    by_camera = {}
    for g in spec["games"]:
        by_camera.setdefault(cals[g["game"]]["spec"].name, []).append(g)
    lenses = {}
    for camera, games in by_camera.items():
        lspec = cals[games[0]["game"]]["spec"]
        # shared lens on all games of this camera model only (sharing check and overlays)
        items = [
            {
                "video_format": g["video_format"],
                "size": cals[g["game"]]["size"],
                "lines": cals[g["game"]]["fit"],
                "pose": cals[g["game"]]["pose_ideal"],
            }
            for g in games
        ]
        # the shared lens fit takes one fit_length for all games: free unless every game
        # has a recorded size
        fixed_length = all(cals[g["game"]]["field"].measured for g in games)
        lens_all, poses_all = fit_lens_and_poses(
            items, lspec, height_prior_m=HEIGHT_PRIOR_M, fit_length=not fixed_length
        )
        lenses[camera] = {
            "lens": lens_all,
            "poses": dict(zip([g["game"] for g in games], poses_all, strict=True)),
        }
        print(camera, "shared lens", lens_all, flush=True)
        for i, g in enumerate(games):
            c = cals[g["game"]]
            w, h = c["size"]
            own_lens, (own_pose,) = fit_lens_and_poses(
                [items[i]],
                lspec,
                height_prior_m=HEIGHT_PRIOR_M,
                fit_length=not c["field"].measured,
            )
            # lens from the other games of this camera model (none when it has one game),
            # pose from this game's fit runs
            lens_lo = pose_lo = cam_lo = None
            if len(games) > 1:
                lens_lo, _ = fit_lens_and_poses(
                    [it for j, it in enumerate(items) if j != i],
                    lspec,
                    height_prior_m=HEIGHT_PRIOR_M,
                    fit_length=not fixed_length,
                )
                pose_lo, _ = fit_pose(
                    lens_lo,
                    c["size"],
                    c["fit"],
                    length_m=c["pose_ideal"].length_m,
                    width_m=c["field"].width_m,
                    height_prior_m=HEIGHT_PRIOR_M,
                    fit_length=not c["field"].measured,
                )
                cam_lo = CameraModel(lens_lo, pose_lo, w, h)
            res = {
                "flat homography (framer today)": homography_residuals(
                    g["polygon"], c["held"], c["field"]
                ),
                "ideal panorama + fitted pose": model_residuals(
                    CameraModel(lspec.seed, c["pose_ideal"], w, h), c["held"]
                ),
                "lens from other games + pose": (
                    model_residuals(cam_lo, c["held"]) if cam_lo is not None else None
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
                "video_format": g["video_format"],
                "field_size_m": {
                    "length": c["field"].length_m,
                    "width": c["field"].width_m,
                    "source": c["field"].source,
                    "length_range": list(c["field"].length_range_m),
                    "width_range": list(c["field"].width_range_m),
                },
                "height_prior_m": list(HEIGHT_PRIOR_M),
                "pose_shared": {
                    "rotvec": list(lenses[camera]["poses"][g["game"]].rotvec),
                    "centre_m": list(lenses[camera]["poses"][g["game"]].centre),
                    "length_m": lenses[camera]["poses"][g["game"]].length_m,
                    "width_m": lenses[camera]["poses"][g["game"]].width_m,
                },
                "lens_own": own_lens.to_vector().round(4).tolist(),
                "lens_others": (
                    lens_lo.to_vector().round(4).tolist()
                    if lens_lo is not None
                    else None
                ),
                "held_out_points": {k: len(v) for k, v in c["held"].items()},
                "far_source": c["far_source"],
                "halfway_seed_pieces": c["halfway_seed_pieces"],
                "residual_px": {
                    k: (table(v, c["held"], w) if v is not None else None)
                    for k, v in res.items()
                },
            }
            overlay(
                out / f"{g['game']}-overlay.jpg",
                g,
                c,
                CameraModel(lspec.seed, c["pose_ideal"], w, h),
                cam_lo,
                block,
            )
            print(
                g["game"],
                {
                    k: (v["ALL"] if v else None)
                    for k, v in report[g["game"]]["residual_px"].items()
                },
                flush=True,
            )
    report["_lenses"] = {
        k: v["lens"].to_vector().round(5).tolist() for k, v in lenses.items()
    }
    report["_provenance"] = block
    (out / "calibration.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
