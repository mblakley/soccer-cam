"""Score the hare over the whole field on human-marked frames, beside a reference detector.

Every frame with a human ball mark near the camera (``--near-y``) and a seeded sample of the others is
searched crop by crop. Finds more than ``--margin`` px outside the field outline are dropped, then
the finds are ranked by score. "First" means the best-ranked find is within ``--tolerance`` px of the
mark; "found" means any find is. The reference is a detections file beside the video, one JSON row per
detection (``seg, f, x, y, conf``), read on the nearest frame it covers (at most two away) and ranked by
its own confidence, with no margin applied. The marks decide; the reference is only the bar to beat.

This reads marks to score and writes no label or training sample. Final-check games are refused, and a
video clip is copied to ``--stage`` before it is decoded, then deleted.

Usage: python -m training.experiments.hare.field_score --game-dir DIR --run RUN_DIR --stage DIR
       --out score.json --require-clean
"""

import argparse
import json
import math
import random
import shutil
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from training.data_prep.game_sidecars import label_verdicts, seg_offsets
from training.experiments.hare import run_version
from training.experiments.hare.common import (
    active_ranges,
    keep_active,
    refuse_role,
    sha256_bytes,
    verdict_tuples,
)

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
    """Counts over all, near and far marks."""

    def first(finds, xy):
        return bool(finds) and math.dist(finds[0][:2], xy) <= tolerance

    def found(finds, xy):
        return any(math.dist(p[:2], xy) <= tolerance for p in finds)

    out = {}
    for name, part in (
        ("all", rows),
        ("near", [r for r in rows if r["xy"][1] >= near_y]),
        ("far", [r for r in rows if r["xy"][1] < near_y]),
    ):
        d: dict = {"marks": len(part)}
        for who in ("hare", "reference"):
            if any(r.get(who) is None for r in part):
                continue
            d[who] = {
                "first": sum(first(r[who], r["xy"]) for r in part),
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
            copy = Path(shutil.copyfile(source, Path(tmp) / source.name))
            if copy.stat().st_size != source.stat().st_size:
                raise SystemExit(f"refused: {source.name} was not copied whole")
            yield from iter_frames_from_segments(
                tmp, [s], mine, rotation, hwaccel=False
            )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--game-dir", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--stage", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reference", default="autocam_detections.jsonl")
    ap.add_argument("--margin", type=float, default=100)
    ap.add_argument("--tolerance", type=float, default=30)
    ap.add_argument("--near-y", type=float, default=1000)
    ap.add_argument("--far", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--provider", default="CPUExecutionProvider")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--require-clean", action="store_true")
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    version = run_version.capture(a)
    import onnxruntime as ort  # noqa: PLC0415

    from training.experiments.hare.follow import HareModel  # noqa: PLC0415

    gj = json.loads((a.game_dir / "game.json").read_bytes())
    refuse_role(gj["game_id"], "test")
    onnx = (a.run / "hare.onnx").read_bytes()
    want_sha = json.loads((a.run / "manifest.json").read_bytes())["onnx_sha256"]
    if sha256_bytes(onnx) != want_sha:
        raise SystemExit("refused: hare.onnx does not match its run manifest")
    segments = sorted(gj["segments"], key=lambda s: int(s["global_offset"]))
    offsets = seg_offsets(segments)
    verdicts = verdict_tuples(label_verdicts(a.game_dir / "ball_labels.jsonl"))
    active = keep_active(verdicts, offsets, active_ranges(gj))
    marks = {offsets[k[0]] + k[1]: v[1] for k, v in active.items() if v[0] == "ball"}
    todo = pick_marks(marks, a.near_y, a.far, a.seed)
    if not todo:
        raise SystemExit("refused: no human ball marks inside the two halves")
    reference_path = a.game_dir / a.reference
    reference = (
        read_reference(reference_path, offsets, todo)
        if reference_path.exists()
        else None
    )
    polygon = np.asarray(gj["field_polygon"], np.float32)
    options = ort.SessionOptions()
    options.intra_op_num_threads = a.threads
    session = ort.InferenceSession(onnx, options, providers=[a.provider])
    if session.get_providers()[0] != a.provider:
        raise SystemExit(f"refused: the model did not load on {a.provider}")
    model = HareModel(a.run, session, 12)
    model.video_rotation = rotation = int(gj.get("video_rotation", 0) or 0)
    shifts = model.spec["offsets"]
    grid = search_grid(
        segments[0]["w"], segments[0]["h"], model.spec["crop"], polygon, a.margin
    )
    a.stage.mkdir(parents=True, exist_ok=True)
    rows, busy, start = [], 0.0, time.time()
    wanted = {t + o for t in todo for o in shifts}
    for g, img in staged_frames(a.game_dir, segments, wanted, rotation, a.stage):
        model.add(g, img)
        t = g - max(shifts)
        if t not in marks or t not in todo:
            continue
        tick, peaks = time.time(), []
        for centre in grid:
            if model(t, centre) is not None:
                peaks += [p for p in model.last_candidate_peaks if p[2] >= FLOOR]
        busy += time.time() - tick
        rows.append(
            {
                "t": t,
                "xy": list(marks[t]),
                "edge": edge_px(polygon, marks[t]),
                "hare": ranked(peaks, polygon, a.margin),
                "reference": None if reference is None else reference[t],
            }
        )
        if len(rows) % 20 == 0:
            print(f"{len(rows)}/{len(todo)} {time.time() - start:.0f}s", flush=True)
    missing = sorted(set(todo) - {r["t"] for r in rows})
    # every mark counts, so a frame that could not be decoded fails the run instead of shrinking it
    if missing:
        raise SystemExit(f"refused: {len(missing)} frames not decoded: {missing[:5]}")
    if a.require_clean:
        run_version.check_unchanged(version)
    summary = summarize(rows, a.near_y, a.tolerance)
    doc = {
        "schema": SCHEMA,
        "game_id": gj["game_id"],
        "onnx_sha256": want_sha,
        "version": version,
        "crops_per_frame": len(grid),
        "seconds_per_frame": busy / len(rows),
        "summary": summary,
        "rows": rows,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(doc))
    print(json.dumps({"game_id": gj["game_id"], **summary}))


if __name__ == "__main__":
    main()
