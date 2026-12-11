"""Measures for detector B on 2x-upscaled far-band tiles (``far_upscale_rows`` output), and the
rows spliced into a dense half so the clip framer can plan with them.

Arms: ``native`` (B's own tiles) and ``far2x`` (native rows plus the upscaled far-band rows,
merged as B merges its own tiles). Measures, per arm, against human-set ball rows (one row per
distinct frame, the first in file order):

- hits: rows with a row scoring at least 0.3 within ``max(12, 3 x expected diameter)`` px;
- recall under 14 px: the same hits on rows expecting a ball under 14 px across;
- far recall: rows whose expected diameter is under ``--far-px``; a hit is a row scoring at least
  0.3 (and 0.5) within ``max(12, 3 x expected diameter)`` px of the label; also the best score in
  that radius (0 when none), median;
- false rows: rows scoring at least 0.3 in the far band (expected diameter under ``--far-px``
  inside the outline, or the strip above the far touchline) farther than that radius from the
  frame's label, mean per labelled frame.

``--far-set labels.json`` (repeatable) scores a far-label set's visible ball rows the same way,
reported separately. ``--splice DENSE_HALF`` also writes, per arm, a copy of a dense half whose rows on the frames in
the rows file are replaced by that arm's rows (best 12, as the framer stores them).

    python -m training.cli.far_upscale_measure --rows far-rows.json --game-json game.json \
        --labels ball_labels.jsonl --output measure.json [--splice h1 --splice-out dir]
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from training.cli.b_person_rows import encode_candidates
from video_grouper.inference.detr_detector import MERGE_RADIUS, TOP_K, merge
from video_grouper.inference.world_geometry import build_field_geometry

ARMS = ("native", "far2x")
MID_PX = 14.0  # recall is also reported for balls expected under this size (the band stays --far-px)


def arm_rows(entry, arm):
    """Source-px rows ``(x, y, score, size)`` of one frame for an arm."""
    native = [tuple(r) for r in entry["native"]]
    if arm == "native":
        return native
    return merge(native + [tuple(r) for r in entry["far"]], MERGE_RADIUS, TOP_K)


def human_rows(labels_path, game):
    """``{global frame: (x, y)}``: the first human-set visible ball row of each frame."""
    offsets = {s["seg"]: int(s["global_offset"]) for s in game["segments"]}
    out = {}
    for line in Path(labels_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if "_meta" in r or r.get("a") != "ball" or not r.get("p"):
            continue
        g = offsets[r["seg"]] + int(r["f"])
        out.setdefault(g, (float(r["p"][0]), float(r["p"][1])))
    return out


def far_set_rows(path):
    """``{global frame: (x, y)}``: the visible ball rows of a far-label set (``labels.json``)."""
    doc = json.loads(Path(path).read_bytes())
    return {
        int(r["frame_idx"]): (float(r["x"]), float(r["y"]))
        for r in doc["labels"]
        if r.get("action") == "ball" and r.get("x") is not None
    }


def in_far_band(geometry, polygon, xy, far_px):
    """Whether each point is in the far band (as ``far_upscale_rows.far_tiles`` builds it)."""
    import cv2  # noqa: PLC0415

    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    if not len(xy):
        return np.zeros(0, bool)
    d = np.asarray(geometry.expected_ball_diameter_px(xy), np.float64)
    poly = np.asarray(polygon, np.float32).reshape(-1, 1, 2)
    inside = np.array(
        [cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0 for x, y in xy]
    )
    far_line = float(np.asarray(polygon)[:, 1].min())
    return (inside & np.isfinite(d) & (d < far_px)) | (
        ~inside & (xy[:, 1] < far_line + 40)
    )


def measure(doc, labels, geometry, polygon, far_px):
    out = {}
    frames = {int(k): v for k, v in doc["rows"].items()}
    scored = sorted(g for g in labels if g in frames)
    for arm in ARMS:
        far, best, false_rows, hits, mid_best = [], [], [], 0, []
        for g in scored:
            p = np.asarray(labels[g], np.float64)
            d = float(geometry.expected_ball_diameter_px(p[None])[0])
            tol = max(12.0, 3 * d)
            rows = np.asarray(arm_rows(frames[g], arm), np.float64).reshape(-1, 4)
            dist = np.hypot(rows[:, 0] - p[0], rows[:, 1] - p[1])
            near = rows[dist < tol, 2]
            top = float(near.max()) if len(near) else 0.0
            hits += top >= 0.3
            if np.isfinite(d) and d < far_px:
                far.append(g)
                best.append(top)
            if np.isfinite(d) and d < MID_PX:
                mid_best.append(top)
            strong = rows[(rows[:, 2] >= 0.3) & (dist >= tol)]
            band = in_far_band(geometry, polygon, strong[:, :2], far_px)
            false_rows.append(int(band.sum()))
        best, mid_best = np.asarray(best), np.asarray(mid_best)
        out[arm] = {
            "far_rows": len(far),
            "far_hits_0.3": int((best >= 0.3).sum()),
            "far_hits_0.5": int((best >= 0.5).sum()),
            "far_best_median": float(np.median(best)) if len(best) else 0.0,
            f"under_{MID_PX:g}px_rows": len(mid_best),
            f"under_{MID_PX:g}px_hits_0.3": int((mid_best >= 0.3).sum()),
            "labelled_frames": len(scored),
            "hits_0.3": int(hits),
            "false_rows_per_frame": float(np.mean(false_rows)) if false_rows else 0.0,
        }
    return out


def splice(doc, dense, out_root, polygon):
    """Per arm, a copy of ``dense`` whose rows on ``doc``'s frames are that arm's rows."""
    src = json.loads((dense / "source.json").read_bytes())
    width, height = src["dimensions"]
    offset, stride = src["global_offset"], src["stride"]
    rows = {int(k): v for k, v in doc["rows"].items()}
    written = {}
    for arm in ARMS:
        dest = out_root / arm
        (dest / "blocks").mkdir(parents=True)  # fails if the arm was written before
        for name in ("source.json", "result.json"):
            shutil.copyfile(dense / name, dest / name)
        replaced = 0
        for block in sorted((dense / "blocks").glob("frames-*.npz")):
            with np.load(block) as data:
                arrays = {k: data[k] for k in data.files}
            first = int(block.stem.split("-")[1]) // stride
            for k in range(len(arrays["ball"])):
                g = offset + stride * (first + k)
                if g in rows:
                    arrays["ball"][k] = encode_candidates(
                        [tuple(r) for r in arm_rows(rows[g], arm)],
                        polygon,
                        width,
                        height,
                    )
                    replaced += 1
            np.savez_compressed(dest / "blocks" / block.name, **arrays)
        written[arm] = replaced
    return written


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--rows", type=Path, required=True)
    p.add_argument("--game-json", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--far-set", type=Path, action="append", default=[])
    p.add_argument("--far-px", type=float, default=8.0)
    p.add_argument("--splice", type=Path, help="dense half to splice the rows into")
    p.add_argument("--splice-out", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    doc = json.loads(args.rows.read_bytes())
    game_bytes = args.game_json.read_bytes()
    game = json.loads(game_bytes)
    if doc["game_json_sha256"] != hashlib.sha256(game_bytes).hexdigest():
        raise SystemExit("the rows were made with another game.json")
    if doc.get("missing"):
        raise SystemExit("the rows file has missing frames")
    polygon = np.asarray(game["field_polygon"], np.float32).reshape(-1, 2)
    geometry = build_field_geometry(polygon)
    labels = human_rows(args.labels, game)
    result = {
        "rows_sha256": hashlib.sha256(args.rows.read_bytes()).hexdigest(),
        "labels_sha256": hashlib.sha256(args.labels.read_bytes()).hexdigest(),
        "far_px": args.far_px,
        "timing": doc["timing"],
        "native_tiles": doc["native_tiles"],
        "far_tiles": len(doc["far_tiles"]),
        "arms": measure(doc, labels, geometry, polygon, args.far_px),
        "far_sets": {},
    }
    for path in args.far_set:
        result["far_sets"][path.stem] = {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "arms": measure(doc, far_set_rows(path), geometry, polygon, args.far_px),
        }
    if args.splice:
        if args.splice_out is None:
            raise SystemExit("--splice needs --splice-out")
        result["spliced_rows"] = splice(doc, args.splice, args.splice_out, polygon)
    args.output.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(
        json.dumps({"arms": result["arms"], "far_sets": result["far_sets"]}), flush=True
    )


if __name__ == "__main__":
    main()
