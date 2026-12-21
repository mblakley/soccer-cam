"""Detector B's full candidate list on human-labelled frames, with unrounded scores, plus the
pixel features and crops needed to see why a wrong candidate outranks the real ball.

For every sampled labelled frame: B's top ``TOP_K`` candidates ``(x, y, score, diameter)`` and, per
candidate, brightness, contrast against a ring, shape, colour and motion against the frame 8 earlier.
The same features are taken at the human label. For frames where B did not rank the real ball first
(or never listed it) crops of the real ball, B's first and second choice and a wide view are saved.
Scored as ``follow.score_frame`` does: a candidate is the real ball when it lies within
``max(D, MATCH_PX)`` of the label, D the geometry's expected diameter at the label.
"""

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from training.data_prep.game_sidecars import label_verdicts
from training.experiments.hare.common import verdict_tuples
from training.experiments.hare.follow import MATCH_PX, MOTION_LEVEL

LAG = 8  # frames back for the motion test
CROP = 200  # source px around a candidate, saved at full resolution
WIDE = 900  # minimum source px of the wide view
SAVE_RANK = 1  # crops for every frame where the real ball is not ranked first


def even_subsample(items, n):
    items = sorted(items)
    if n <= 0 or len(items) <= n:
        return items
    return [items[i] for i in np.linspace(0, len(items) - 1, n).astype(int)]


def patch(img, x, y, half):
    h, w = img.shape[:2]
    x0 = int(np.clip(round(x) - half, 0, w - 2 * half))
    y0 = int(np.clip(round(y) - half, 0, h - 2 * half))
    return img[y0 : y0 + 2 * half, x0 : x0 + 2 * half], x0, y0


def features(now, before, x, y, d):
    """Appearance numbers for the object at (x, y) with detector diameter ``d`` (px)."""
    r = float(np.clip(d / 2.0, 3.0, 24.0))
    half = 40
    p, x0, y0 = patch(now, x, y, half)
    grey = cv2.cvtColor(p, cv2.COLOR_BGR2GRAY).astype(np.float32)
    yy, xx = np.mgrid[0 : 2 * half, 0 : 2 * half]
    dist = np.hypot(xx + x0 - x, yy + y0 - y)
    inner, ring = dist <= r, (dist > 1.5 * r) & (dist <= 2.5 * r)
    out = {
        "r": round(r, 2),
        "bright": float(grey[inner].mean()),
        "ring_bright": float(grey[ring].mean()),
        "contrast": float(grey[inner].mean() - grey[ring].mean()),
        "inner_std": float(grey[inner].std()),
        "ring_std": float(grey[ring].std()),
    }
    bgr = p.astype(np.float32)
    mi, mr = bgr[inner].mean(axis=0), bgr[ring].mean(axis=0)
    out["bgr"] = [round(float(v), 1) for v in mi]
    out["ring_bgr"] = [round(float(v), 1) for v in mr]
    hsv = cv2.cvtColor(p, cv2.COLOR_BGR2HSV).astype(np.float32)
    out["sat"] = float(hsv[..., 1][inner].mean())
    # shape: the connected bright (or dark) blob under the centre, by the inner/ring midpoint
    thr = (out["bright"] + out["ring_bright"]) / 2
    mask = (grey > thr) if out["contrast"] >= 0 else (grey < thr)
    mask &= dist <= 3.5 * r
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    cy, cx = int(round(y - y0)), int(round(x - x0))
    k = lab[min(max(cy, 0), 2 * half - 1), min(max(cx, 0), 2 * half - 1)]
    if k == 0 and n > 1:  # centre fell just off the blob: the nearest one
        best, bk = 1e9, 0
        for j in range(1, n):
            ys, xs = np.nonzero(lab == j)
            dd = np.hypot(xs - cx, ys - cy).min()
            if dd < best:
                best, bk = dd, j
        k = bk if best < r else 0
    if k:
        blob = (lab == k).astype(np.uint8)
        area = float(blob.sum())
        cnts, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        per = max(cv2.arcLength(cnts[0], True), 1.0)
        m = cv2.moments(blob, True)
        mu = np.array([[m["mu20"], m["mu11"]], [m["mu11"], m["mu02"]]], float) / max(
            m["m00"], 1
        )
        ev = np.sort(np.linalg.eigvalsh(mu))
        out.update(
            blob_area=area,
            blob_circ=float(min(1.0, 4 * np.pi * area / per**2)),
            blob_aspect=float(np.sqrt(ev[1] / max(ev[0], 1e-6))),
            blob_diam=float(2 * np.sqrt(area / np.pi)),
        )
    else:
        out.update(blob_area=0.0, blob_circ=None, blob_aspect=None, blob_diam=0.0)
    if before is not None:
        b, _, _ = patch(before, x, y, half)
        ch = np.abs(p.astype(np.int16) - b.astype(np.int16)).max(axis=-1) > MOTION_LEVEL
        out["motion_disc"] = float(ch[dist <= 1.5 * r].mean())
        out["motion_ring"] = float(ch[ring].mean())
        out["motion_patch"] = float(ch[40 - 12 : 40 + 12, 40 - 12 : 40 + 12].mean())
    else:
        out["motion_disc"] = out["motion_ring"] = out["motion_patch"] = None
    return out


def save_crop(img, x, y, size, path):
    h, w = img.shape[:2]
    x0 = int(np.clip(round(x) - size // 2, 0, max(0, w - size)))
    y0 = int(np.clip(round(y) - size // 2, 0, max(0, h - size)))
    cv2.imwrite(str(path), np.ascontiguousarray(img[y0 : y0 + size, x0 : x0 + size]))
    return [x0, y0, size]


def save_wide(img, pts, path):
    """A window holding every point of ``pts``, at least WIDE px, saved at 450 px."""
    h, w = img.shape[:2]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    span = max(max(xs) - min(xs), max(ys) - min(ys)) * 1.3 + 100
    size = int(min(max(WIDE, span), min(h, w)))
    cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    x0 = int(np.clip(round(cx) - size // 2, 0, w - size))
    y0 = int(np.clip(round(cy) - size // 2, 0, h - size))
    win = cv2.resize(
        img[y0 : y0 + size, x0 : x0 + size], (450, 450), interpolation=cv2.INTER_AREA
    )
    cv2.imwrite(str(path), win, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return [x0, y0, size]


def run_game(g, a, detector_for, geo_for):
    from training.data_prep.segment_decode import (  # noqa: PLC0415
        iter_frames_from_segments,
    )
    from video_grouper.inference.ball_detector import DetectorFrame  # noqa: PLC0415

    game_dir = Path(g["game_dir"])
    gj = json.loads((game_dir / "game.json").read_bytes())
    offs = {s["seg"]: int(s["global_offset"]) for s in gj["segments"]}
    verdicts = verdict_tuples(
        label_verdicts(game_dir / "ball_labels.jsonl", game_id=g["game_id"])
    )
    labels = {
        offs[seg] + f: xy
        for (seg, f), (action, xy, _) in verdicts.items()
        if action == "ball" and seg in offs
    }
    chosen = even_subsample(labels, g.get("max", a.max_per_game))
    rot = int(gj.get("video_rotation", 0) or 0)
    polygon = np.asarray(gj["field_polygon"], np.float32)
    seg0 = gj["segments"][0]
    size = (int(seg0["w"]), int(seg0["h"]))
    geo = geo_for(polygon, size)
    det = detector_for(polygon, size)
    out_dir = Path(a.out) / g["game_id"]
    (out_dir / "crops").mkdir(parents=True, exist_ok=True)
    stage = Path(a.stage) / g["game_id"]
    stage.mkdir(parents=True, exist_ok=True)
    wanted = sorted(set(chosen) | {t - LAG for t in chosen if t - LAG >= 0})
    segs = sorted(gj["segments"], key=lambda s: int(s["global_offset"]))
    rows, held = [], {}
    chosen_set, need = set(chosen), {t - LAG for t in chosen}
    for s in segs:
        lo, hi = int(s["global_offset"]), int(s["global_offset"]) + int(s["frames"])
        want = [t for t in wanted if lo <= t < hi]
        if not want:
            continue
        local = stage / f"{s['seg']}.mp4"
        shutil.copy2(game_dir / local.name, local)
        held.clear()
        try:
            for t, img in iter_frames_from_segments(stage, [s], want, rot):
                if t in need:
                    held[t] = img
                if t not in chosen_set:
                    continue
                rows.append(
                    one_frame(
                        t,
                        img,
                        held.pop(t - LAG, None),
                        labels[t],
                        det,
                        geo,
                        polygon,
                        out_dir,
                        DetectorFrame,
                    )
                )
                print(f"{g['game_id']} {len(rows)}/{len(chosen)} t={t}", flush=True)
        finally:
            local.unlink(missing_ok=True)
    shutil.rmtree(stage, ignore_errors=True)
    (out_dir / "rows.json").write_text(
        json.dumps(
            {
                "game_id": g["game_id"],
                "uncertain_split": g.get("uncertain", False),
                "size": size,
                "rotation": rot,
                "polygon": polygon.tolist(),
                "labels_total": len(labels),
                "sampled": len(chosen),
                "rows": rows,
            }
        )
    )
    return rows


def one_frame(t, img, before, label, det, geo, polygon, out_dir, DetectorFrame):
    d_exp = float(geo.expected_ball_diameter_px(np.array([label], float))[0])
    tol = max(d_exp, MATCH_PX)
    cands = sorted(det.detect(DetectorFrame(img, 0, 0.0)), key=lambda c: -c[2])
    rec = []
    for rank, c in enumerate(cands, 1):
        f = features(img, before, c[0], c[1], c[3])
        rec.append(
            {
                "rank": rank,
                "x": float(c[0]),
                "y": float(c[1]),
                "score": float(c[2]),
                "diam": float(c[3]),
                "dist_label": float(np.hypot(c[0] - label[0], c[1] - label[1])),
                **f,
            }
        )
    hits = [c for c in rec if c["dist_label"] <= tol]
    real_rank = min(hits, key=lambda c: c["rank"])["rank"] if hits else None
    kind = (
        "top1"
        if real_rank == 1
        else ("outranked" if real_rank is not None else "never")
    )
    row = {
        "t": t,
        "label": [float(label[0]), float(label[1])],
        "d_exp": d_exp,
        "tol": tol,
        "kind": kind,
        "real_rank": real_rank,
        "nearest_dist": min((c["dist_label"] for c in rec), default=None),
        "cands": rec,
        "label_feat": features(img, before, label[0], label[1], d_exp),
        "has_before": before is not None,
    }
    if kind != "top1" and rec:
        pts = [label, (rec[0]["x"], rec[0]["y"])]
        base = out_dir / "crops" / str(t)
        row["crop_real"] = save_crop(img, label[0], label[1], CROP, f"{base}_real.png")
        row["crop_top1"] = save_crop(
            img, rec[0]["x"], rec[0]["y"], CROP, f"{base}_top1.png"
        )
        if len(rec) > 1:
            row["crop_top2"] = save_crop(
                img, rec[1]["x"], rec[1]["y"], CROP, f"{base}_top2.png"
            )
        row["wide"] = save_wide(img, pts, f"{base}_wide.jpg")
    elif kind != "top1":
        row["crop_real"] = save_crop(
            img, label[0], label[1], CROP, out_dir / "crops" / f"{t}_real.png"
        )
        row["wide"] = save_wide(img, [label], out_dir / "crops" / f"{t}_wide.jpg")
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--games", required=True, help='JSON [{"game_id","game_dir","max"?}]'
    )
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", required=True)
    ap.add_argument("--max-per-game", type=int, default=250)
    a = ap.parse_args(argv)
    import onnxruntime as ort  # noqa: PLC0415

    from video_grouper.inference.ball_detector import DetectorConfig  # noqa: PLC0415
    from video_grouper.inference.detr_detector import (  # noqa: PLC0415
        DetrBoxDetector,
    )
    from video_grouper.inference.world_geometry import (  # noqa: PLC0415
        build_field_geometry,
    )

    session = ort.InferenceSession(
        a.weights, providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise SystemExit("refused: the detector did not load on CUDA")

    def detector_for(polygon, size):
        cfg = DetectorConfig(polygon=polygon, src_w=size[0], src_h=size[1])
        return DetrBoxDetector(session, cfg)

    def geo_for(polygon, size):
        return build_field_geometry(np.asarray(polygon, float), image_size=size)

    Path(a.out).mkdir(parents=True, exist_ok=True)
    for g in json.loads(Path(a.games).read_bytes()):
        rows = run_game(g, a, detector_for, geo_for)
        k = {
            x: sum(r["kind"] == x for r in rows) for x in ("top1", "outranked", "never")
        }
        print(f"DONE {g['game_id']}: {len(rows)} frames {k}", flush=True)


if __name__ == "__main__":
    main()
