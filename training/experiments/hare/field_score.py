"""Score the hare over the whole field on human-marked frames, beside a reference detector.

Every frame with a human ball mark near the camera (``--near-y``) and a seeded sample of the others is
searched crop by crop. Finds more than ``--margin`` px outside the field outline are dropped, then
the finds are ranked by score. "First" means the best-ranked find is within ``--tolerance`` px of the
mark; "found" means any find is. The reference is a detections file beside the video, one JSON row per
detection (``seg, f, x, y, conf``), read on the nearest frame it covers (at most two away) and ranked by
its own confidence, with no margin applied. The marks decide; the reference is only the bar to beat.

``--strips`` searches the same area in a few wide pieces, each in one run of the model, in place of a few
hundred overlapping crops.

This reads marks to score and writes no label or training sample. Final-check games are refused, and a
video clip is copied to ``--stage`` before it is decoded, then deleted.

Several games run one after another. Each finished game is written at once to ``OUT/<game id>.json``,
and the totals over all of them to ``OUT/total.json``.

Usage: python -m training.experiments.hare.field_score --game-dir DIR [DIR ...] --run RUN_DIR
       --stage DIR --out DIR --require-clean
"""

import argparse
import json
import math
import random
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from training.data_prep.game_sidecars import label_verdicts, seg_offsets
from training.experiments.hare import run_version
from training.experiments.hare.common import (
    active_ranges,
    copy_checked,
    crop_sides,
    keep_active,
    refuse_role,
    sha256_bytes,
    verdict_tuples,
    without_doubtful,
)
from video_grouper.inference.world_geometry import build_field_geometry

SCHEMA = "hare_field_score/1"
SPACING = 30  # two finds closer than this are one object
FLOOR = 0.2  # weaker finds are not recorded


def edge_px(polygon, point) -> float:
    """Signed distance to the field outline in px: negative is outside."""
    return cv2.pointPolygonTest(polygon, (float(point[0]), float(point[1])), True)


def search_grid(width, height, crop, polygon, margin, step=192) -> list[tuple]:
    """Crop centres that cover the field and ``margin`` px around it."""

    def centres(size):
        return sorted(
            {
                min(v, size - crop) + crop // 2
                for v in range(0, size - crop + step, step)
            }
        )

    reach = margin + crop * math.sqrt(0.5)
    return [
        (x, y)
        for y in centres(height)
        for x in centres(width)
        if edge_px(polygon, (x, y)) >= -reach
    ]


def sized_grid(width, height, crop, polygon, margin, ball_px) -> list[tuple]:
    """``(x, y, side)`` of crops that cover the same area, each part searched at the size that
    brings the expected ball nearest ``ball_px``. Every point belongs to the crop of its own size
    whose centre is nearest, so it is never close to a crop edge except at the frame edge."""
    field = build_field_geometry(polygon, image_size=(width, height))
    if not field.valid:
        raise SystemExit("refused: no ball size for this field outline")
    points = np.array(
        [
            (x, y)
            for y in range(16, height, 32)
            for x in range(16, width, 32)
            if edge_px(polygon, (x, y)) >= -margin
        ]
    )
    sides = crop_sides(field.expected_ball_diameter_px(points), crop, ball_px)
    grid = set()
    for side in map(int, np.unique(sides)):
        own, step = points[sides == side], side * 3 // 4
        near = []
        for size, v in zip((width, height), own.T, strict=True):
            at = np.unique(
                np.minimum(np.arange(0, size - side + step, step), size - side)
            )
            at = at + side // 2
            near.append(at[np.abs(v[:, None] - at).argmin(1)])
        grid |= {(int(x), int(y), side) for x, y in zip(*near, strict=True)}
    return sorted(grid, key=lambda g: (g[1], g[0]))


def crops_of(size, crop, polygon, margin, ball_px=None) -> list[tuple]:
    """The crops of a whole-field look of a model, sized to the ball if it was trained that way."""
    if ball_px:
        return sized_grid(*size, crop, polygon, margin, ball_px)
    return search_grid(*size, crop, polygon, margin)


def field_strips(width, height, polygon, margin, high=384, overlap=64) -> list[tuple]:
    """``(x0, y0, width, height)`` of wide strips that cover the field and ``margin`` px around it.
    Every point of it lies ``overlap / 2`` px or more inside a strip, except at the picture's edge."""
    unit, pad = 32, overlap // 2
    points = np.array(
        [
            (x, y)
            for y in range(0, height, 16)
            for x in range(0, width, 16)
            if edge_px(polygon, (x, y)) >= -margin - 16
        ]
    )
    top = max(0, points[:, 1].min() - pad)
    strips = []
    while top < points[:, 1].max():
        y0 = int(min(top, height - high))
        rows = points[(points[:, 1] >= y0) & (points[:, 1] < y0 + high), 0]
        left = max(0, int(rows.min()) - pad)
        right = min(width, int(rows.max()) + 16 + pad)
        wide = min(math.ceil((right - left) / unit) * unit, width // unit * unit)
        strips.append((min(left, width - wide), y0, wide, high))
        if y0 + high >= height:
            break
        top = y0 + high - overlap
    return strips


def ranked(peaks, polygon, margin) -> list[tuple]:
    """Finds on or near the field, best first, one per object."""
    keep: list[tuple] = []
    for p in sorted(peaks, key=lambda p: -p[2]):
        if edge_px(polygon, p) >= -margin and all(
            math.dist(p[:2], q[:2]) > SPACING for q in keep
        ):
            keep.append(tuple(map(float, p[:3])))
    return keep


def pick_marks(marks: dict, near_y: float, far: int, seed: int) -> list[int]:
    """Every near mark and a seeded sample of ``far`` others."""
    other = sorted(t for t, p in marks.items() if p[1] < near_y)
    sample = random.Random(seed).sample(other, min(far, len(other)))
    return sorted([t for t, p in marks.items() if p[1] >= near_y] + sample)


def read_reference(path, offsets: dict, wanted) -> dict[int, list]:
    """``{t: finds}`` from the nearest covered frame, at most two away; ``[]`` when there is none."""
    around: dict[int, list[int]] = {}
    for t in wanted:
        for d in range(-2, 3):
            around.setdefault(t + d, []).append(t)
    seen: dict[int, dict] = {t: {} for t in wanted}
    with Path(path).open(encoding="utf-8") as rows:
        for line in rows:
            r = json.loads(line)
            if "x" not in r or r.get("seg") not in offsets:
                continue
            k = offsets[r["seg"]] + int(r["f"])
            for t in around.get(k, ()):
                seen[t].setdefault(k, []).append((r["x"], r["y"], r["conf"]))
    return {
        t: sorted(v[min(v, key=lambda k: (abs(k - t), k))], key=lambda p: -p[2])
        if v
        else []
        for t, v in seen.items()
    }


def summarize(rows, near_y: float, tolerance: float) -> dict:
    """Counts over all, near and far marks, and those on the field or off it."""

    def first(finds, xy):
        return bool(finds) and math.dist(finds[0][:2], xy) <= tolerance

    def found(finds, xy, top=None):
        return any(math.dist(p[:2], xy) <= tolerance for p in finds[:top])

    out = {}
    for name, part in (
        ("all", rows),
        ("near", [r for r in rows if r["xy"][1] >= near_y]),
        ("far", [r for r in rows if r["xy"][1] < near_y]),
        ("on_field", [r for r in rows if r.get("edge", 0) >= 0]),
        ("off_field", [r for r in rows if r.get("edge", 0) < 0]),
    ):
        d: dict = {"marks": len(part)}
        for who in ("hare", "reference"):
            if any(r.get(who) is None for r in part):
                continue
            d[who] = {
                "first": sum(first(r[who], r["xy"]) for r in part),
                "in_top_3": sum(found(r[who], r["xy"], 3) for r in part),
                "found": sum(found(r[who], r["xy"]) for r in part),
                "silent": sum(not r[who] for r in part),
            }
        if "hare" in d and "reference" in d:
            pairs = [(first(r["hare"], r["xy"]), first(r["reference"], r["xy"])) for r in part]  # fmt: skip
            d["only_hare_first"] = sum(h and not q for h, q in pairs)
            d["only_reference_first"] = sum(q and not h for h, q in pairs)
        out[name] = d
    return out


def staged_frames(game_dir, segments, wanted, rotation, stage):
    """Yield wanted frames, holding one local clip copy at a time."""
    from training.data_prep.segment_decode import (  # noqa: PLC0415
        iter_frames_from_segments,
    )

    for s in segments:
        lo = int(s["global_offset"])
        mine = {t for t in wanted if lo <= t < lo + int(s["frames"])}
        if not mine:
            continue
        with tempfile.TemporaryDirectory(dir=stage) as tmp:
            source = Path(game_dir) / f"{s['seg']}.mp4"
            copy_checked(source, Path(tmp) / source.name)
            yield from iter_frames_from_segments(
                tmp, [s], mine, rotation, hwaccel=False
            )


def load_model(a):
    """The run's model on the asked provider, with the digest its manifest names."""
    import onnxruntime as ort  # noqa: PLC0415

    onnx = (a.run / "hare.onnx").read_bytes()
    want = json.loads((a.run / "manifest.json").read_bytes())["onnx_sha256"]
    if sha256_bytes(onnx) != want:
        raise SystemExit("refused: hare.onnx does not match its run manifest")
    options = ort.SessionOptions()
    options.intra_op_num_threads = a.threads
    session = ort.InferenceSession(onnx, options, providers=[a.provider])
    if session.get_providers()[0] != a.provider:
        raise SystemExit(f"refused: the model did not load on {a.provider}")
    return session, want


def search(a, game_dir, gj, segments, session, todo, polygon, pick=None):
    """The crop centres, and ``(t, ranked finds, seconds)`` for each wanted frame.

    ``pick(grid, t)`` may name the crops to search at ``t``; without it all are."""
    from training.experiments.hare.follow import HareModel  # noqa: PLC0415

    model = HareModel(a.run, session, 12)
    model.video_rotation = rotation = int(gj.get("video_rotation", 0) or 0)
    shifts, floor = model.spec["offsets"], getattr(a, "floor", FLOOR)
    where = (segments[0]["w"], segments[0]["h"], model.spec["crop"], polygon, a.margin)
    ball_px = model.spec.get("ball_px")
    batch, a.parts = getattr(a, "batch", None), {}
    if batch and a.strips:
        raise SystemExit("refused: batches are for crops, not strips")
    if a.strips:
        tall, shared = getattr(a, "strip_high", 384), getattr(a, "strip_overlap", 64)
        grid = field_strips(where[0], where[1], polygon, a.margin, tall, shared)
    else:
        grid = crops_of(where[:2], *where[2:], ball_px)

    def run():
        chosen = set(todo)
        wanted = {t + o for t in todo for o in shifts}
        for g, img in staged_frames(game_dir, segments, wanted, rotation, a.stage):
            model.add(g, img)
            t = g - max(shifts)
            if t not in chosen:
                continue
            tick, peaks = time.time(), []
            crops = pick(grid, t) if pick else grid
            if batch:
                peaks = [p for p in model.many(t, crops, batch) or () if p[2] >= floor]
                for part, seconds in model.last_seconds.items():
                    a.parts[part] = a.parts.get(part, 0.0) + seconds
                crops = ()
            for x, y, *side in crops:
                looked = (
                    model.strip(t, (x, y, *side))
                    if a.strips
                    else model(t, (x, y), *side)
                )
                if looked is not None:
                    peaks += [p for p in model.last_candidate_peaks if p[2] >= floor]
            run_version.progress(f"frame {t}, the last is {max(todo)}")
            yield t, ranked(peaks, polygon, a.margin), time.time() - tick

    return grid, run()


def score_game(a, game_dir: Path, gj: dict, session) -> dict:
    segments = sorted(gj["segments"], key=lambda s: int(s["global_offset"]))
    offsets = seg_offsets(segments)
    verdicts = verdict_tuples(label_verdicts(game_dir / "ball_labels.jsonl"))
    verdicts = without_doubtful(verdicts, gj["game_id"], offsets)
    active = keep_active(verdicts, offsets, active_ranges(gj))
    marks = {offsets[k[0]] + k[1]: v[1] for k, v in active.items() if v[0] == "ball"}
    todo = pick_marks(marks, a.near_y, a.far, a.seed)
    if not todo:
        raise SystemExit("refused: no human ball marks inside the two halves")
    path = game_dir / a.reference
    reference = read_reference(path, offsets, todo) if path.exists() else None
    polygon = np.asarray(gj["field_polygon"], np.float32)
    rows, busy, start = [], [], time.time()
    grid, found = search(a, game_dir, gj, segments, session, todo, polygon)
    for t, finds, seconds in found:
        busy.append(seconds)
        rows.append(
            {
                "t": t,
                "xy": list(marks[t]),
                "edge": edge_px(polygon, marks[t]),
                "hare": finds,
                "reference": None if reference is None else reference[t],
            }
        )
        if len(rows) % 20 == 0:
            print(f"{len(rows)}/{len(todo)} {time.time() - start:.0f}s", flush=True)
    missing = sorted(set(todo) - {r["t"] for r in rows})
    # every mark counts, so a frame that could not be decoded fails the run instead of shrinking it
    if missing:
        raise SystemExit(f"refused: {len(missing)} frames not decoded: {missing[:5]}")
    return {
        "crops_per_frame": len(grid),
        "strips": a.strips,
        "strip_size": [a.strip_high, a.strip_overlap] if a.strips else None,
        "batch": getattr(a, "batch", None),
        "seconds_per_frame": sum(busy) / len(rows),
        # the search alone, without reading the video
        "median_seconds": float(np.median(busy)),
        "summary": summarize(rows, a.near_y, a.tolerance),
        "rows": rows,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--game-dir", type=Path, required=True, nargs="+")
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--stage", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reference", default="autocam_detections.jsonl")
    ap.add_argument("--margin", type=float, default=100)
    ap.add_argument("--tolerance", type=float, default=30)
    ap.add_argument(
        "--strips", action="store_true", help="search wide strips, not crops"
    )
    ap.add_argument("--near-y", type=float, default=1000)
    ap.add_argument("--far", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--floor", type=float, default=FLOOR, help="weakest find kept")
    ap.add_argument("--provider", default="CPUExecutionProvider")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--strip-high", type=int, default=384)
    ap.add_argument("--strip-overlap", type=int, default=64)
    ap.add_argument("--batch", type=int, help="run the model on this many crops at once; look_speed.py compares two such folders")  # fmt: skip
    ap.add_argument("--require-clean", action="store_true")
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    version = run_version.capture(a)
    # every game is read and allowed before the first one is scored
    games = [(d, json.loads((d / "game.json").read_bytes())) for d in a.game_dir]
    for _, gj in games:
        refuse_role(gj["game_id"], "test")
    session, digest = load_model(a)
    a.stage.mkdir(parents=True, exist_ok=True)
    a.out.mkdir(parents=True)
    pooled: list[dict] = []

    def write(name, doc):
        if a.require_clean:
            run_version.check_unchanged(version)
        head = {"schema": SCHEMA, "onnx_sha256": digest, "version": version, "margin": a.margin}  # fmt: skip
        (a.out / f"{name}.json").write_text(json.dumps(head | doc))
        print(json.dumps({"game": name, **doc["summary"]}), flush=True)

    for game_dir, gj in games:
        doc = score_game(a, game_dir, gj, session)
        write(gj["game_id"], {"game_id": gj["game_id"]} | doc)
        pooled += doc["rows"]
    ids = [gj["game_id"] for _, gj in games]
    write("total", {"games": ids, "summary": summarize(pooled, a.near_y, a.tolerance)})


if __name__ == "__main__":
    main()
