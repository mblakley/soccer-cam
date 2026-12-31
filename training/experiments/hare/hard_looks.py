"""Where the small model ranks a human-marked ball low: the rule is in PLAN.md, 2026-12-31 (arm A2).

One training game. Every human mark is searched by the model over the whole field; B looks only at the hard
ones, to screen the finds that outranked the ball. Writes ``<out>/<game>.json`` (every look) and, for each
hard look, the stored windows of the model's three pictures at the mark and at each screened find, so that
nothing has to be decoded again. Counts and pictures only: no training data is changed.

    python -m training.experiments.hare.hard_looks --game-dir DIR --run RUN --second B.onnx --data DIR \
        --selection set.json --stage DIR --out DIR --holdout FILE [--trial 20]
"""

import argparse
import bisect
import json
import math
import time
from pathlib import Path

import numpy as np

from training.data_prep.holdout_args import add_holdout_args
from training.experiments.hare.common import (
    depth_band,
    load_hare_holdout,
    refuse_role,
    sha256_bytes,
    store_window,
)
from training.experiments.hare.field_score import (
    crops_of,
    load_model,
    ranked,
    staged_frames,
)
from training.experiments.hare.mine_finds import (
    RADIUS,
    REACH,
    STORE,
    marks_of,
    near,
    refused,
)
from training.experiments.tile_gate.common import jpeg, save_npz

SEEN_WITHIN, HARD_RANK, NEGATIVES = 8, 3, 3


def rank_of(finds, mark, reach) -> int | None:
    """1-based place of the best find within ``reach`` of the mark, or None."""
    return next(
        (n for n, f in enumerate(finds, 1) if math.dist(f[:2], mark) <= reach), None
    )


def seen_frames(data: Path, selection: Path, game: str) -> list[int]:
    keep = set(json.loads(selection.read_bytes())["keep"][game])
    with open(data / game / "samples.jsonl") as fh:
        rows = [json.loads(line) for line in fh]
    return sorted(r["t"] for r in rows if r["i"] in keep and r["kind"] == "ball")


def is_seen(seen: list[int], t: int) -> bool:
    at = bisect.bisect_left(seen, t - SEEN_WITHIN)
    return at < len(seen) and seen[at] <= t + SEEN_WITHIN


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("game-dir", "run", "second", "data", "selection", "stage", "out"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    ap.add_argument("--margin", type=float, default=200)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--provider", default="CUDAExecutionProvider")
    ap.add_argument(
        "--trial", type=int, default=0, help="only so many marks, for the time"
    )
    add_holdout_args(ap)
    a = ap.parse_args(argv)

    import onnxruntime as ort  # noqa: PLC0415

    from training.experiments.hare.follow import HareModel  # noqa: PLC0415
    from training.experiments.hare.path_score import ball_diameter  # noqa: PLC0415
    from video_grouper.inference.ball_detector import (  # noqa: PLC0415
        DetectorConfig,
        DetectorFrame,
    )
    from video_grouper.inference.detr_detector import DetrBoxDetector  # noqa: PLC0415

    holdout = load_hare_holdout(a)
    raw = (a.game_dir / "game.json").read_bytes()
    gj = json.loads(raw)
    gid = gj["game_id"]
    refuse_role(gid, "train", holdout.games)
    marks, counted = marks_of(a.game_dir, gj, holdout, 10**9)
    seen = seen_frames(a.data, a.selection, gid)
    if a.trial:
        marks = dict(list(marks.items())[: a.trial])
    print(f"{gid}: {counted}; searching {len(marks)}", flush=True)
    segments = sorted(gj["segments"], key=lambda s: int(s["global_offset"]))
    size = (int(segments[0]["w"]), int(segments[0]["h"]))
    polygon = np.asarray(gj["field_polygon"], np.float32)
    width = ball_diameter(gj["field_polygon"], size)
    session, model_sha = load_model(a)
    model = HareModel(a.run, session, 12)
    model.video_rotation = rotation = int(gj.get("video_rotation", 0) or 0)
    grid = crops_of(size, model.spec["crop"], polygon, a.margin)
    lo, hi = polygon.min(0), polygon.max(0)
    box = np.array(
        [
            [lo[0] - REACH + 40, lo[1] - REACH + 160],
            [hi[0] + REACH - 40, hi[1] + REACH - 60],
        ],
        np.float32,
    )
    config = DetectorConfig(
        polygon=box, src_w=size[0], src_h=size[1], video_rotation=rotation
    )
    second = DetrBoxDetector(
        ort.InferenceSession(str(a.second), providers=[a.provider]), config
    )
    offsets = model.spec["offsets"]
    pictures = a.out / gid
    pictures.mkdir(parents=True, exist_ok=True)
    a.stage.mkdir(parents=True, exist_ok=True)
    kept: dict[int, np.ndarray] = {}
    looks, began, spent = [], time.time(), {"model": 0.0, "second": 0.0}

    def save(name, at, t):
        x0, y0 = store_window(*at, *size, STORE)
        save_npz(
            pictures / f"{name}.npz",
            {
                f"f{o + RADIUS}": jpeg(
                    np.ascontiguousarray(kept[t + o][y0 : y0 + STORE, x0 : x0 + STORE])
                )
                for o in offsets
            },
        )
        return [x0, y0]

    wanted = {t + o for t in marks for o in offsets}
    for g, img in staged_frames(a.game_dir, segments, wanted, rotation, a.stage):
        model.add(g, img)
        kept[g] = img
        for old in [k for k in kept if k < g - 2 * RADIUS]:
            del kept[old]
        t = g - max(offsets)
        if t not in marks:
            continue
        mark = marks[t]
        tick = time.time()
        finds = ranked(model.many(t, grid, a.batch) or [], polygon, a.margin)
        spent["model"] += time.time() - tick
        reach = near(width, mark)
        rank = rank_of(finds, mark, reach)
        seg = next(
            s for s in segments if 0 <= t - int(s["global_offset"]) < int(s["frames"])
        )
        look = {
            "t": t,
            "seg": seg["seg"],
            "f": t - int(seg["global_offset"]),
            "mark": [round(float(v), 1) for v in mark],
            "band": depth_band(mark[1], polygon),
            "seen": is_seen(seen, t),
            "rank": rank,
            "finds": len(finds),
            "score": None if rank is None else round(finds[rank - 1][2], 4),
            "top_score": round(finds[0][2], 4) if finds else None,
        }
        if rank is None or rank >= HARD_RANK:
            tick = time.time()
            theirs = second.detect(DetectorFrame(kept[t], 0, 0.0))
            spent["second"] += time.time() - tick
            look["window"] = save(f"t{t}", mark, t)
            above = finds if rank is None else finds[: rank - 1]
            negatives = []
            for f in above:
                if len(negatives) == NEGATIVES:
                    break
                if refused(f[:2], mark, theirs, size, width):
                    continue
                negatives.append(
                    {
                        "at": [round(f[0], 1), round(f[1], 1)],
                        "score": round(f[2], 4),
                        "window": save(f"t{t}n{len(negatives)}", f[:2], t),
                    }
                )
            look["negatives"] = negatives
        looks.append(look)
        if len(looks) % 25 == 0:
            print(f"{len(looks)} of {len(marks)} looks", flush=True)
    second.close()
    if len(looks) != len(marks):
        raise SystemExit(f"refused: only {len(looks)} of {len(marks)} looks were read")
    hard = sum("window" in x for x in looks)
    done = {
        "schema": "hare_hard_looks/1",
        "game": gid,
        "game_json_sha256": sha256_bytes(raw),
        "model_sha256": model_sha,
        "trial": a.trial,
        "marks": counted,
        "seconds": round(time.time() - began),
        "seconds in": {k: round(v, 1) for k, v in spent.items()},
        "looks": looks,
    }
    (a.out / f"{gid}.json").write_text(json.dumps(done))
    print(
        f"{gid}: {len(looks)} looks, {hard} hard, {done['seconds']} s "
        f"(model {done['seconds in']['model']}, B {done['seconds in']['second']})",
        flush=True,
    )


if __name__ == "__main__":
    main()
