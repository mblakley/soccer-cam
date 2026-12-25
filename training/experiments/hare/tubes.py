"""Does scoring a find on several frames tell the ball from what looks like it?

For every mark that ``field_score`` has scored, the best ``TOP`` finds on the field are followed
``REACH`` frames each way: in the next frame the hare looks at one crop where the find should be, and the
peak that is strong and near is taken; with none, the find is thought to go on as it did and that frame
scores 0. The marked frame itself is not scored again, because the finds were picked by their score on it.
Two ways to rank the finds, beside the one-frame score they came with:

``mean``: the plain average of the score on the ``2 * REACH`` other frames.
``input``: the hare's score on an averaged input. For each of the other frames its usual input (three crops
and their differences) is cut at the followed place, and these inputs are averaged: what moves with the
find becomes clearer, the rest blurs.

A find is right within ``TOLERANCE`` px of the mark. The run counts the marks whose first find is the ball for
each score, per game, near and far apart, and applies the rule of EXPERIMENTS.md; every find is written to
``finds.csv``. ``--trial`` does the first three marks of each game and only says how long the whole run takes.

``--pairs`` asks first whether the following works, on practice games: from one human mark to the next one at
most ``REACH`` frames later. It holds if it ends within ``TOLERANCE`` px of the second mark. Beside it: the
frames without a peak, and how many pairs would hold if the place were just left where it was.

Reads marks to score only; final-check games are refused.

Usage: python -m training.experiments.hare.tubes --game-dir DIR [DIR ...] --run RUN_DIR --scores DIR
       --stage DIR --out DIR [--trial] --require-clean
   or: ... tubes --pairs --game-dir DIR [DIR ...] --run RUN_DIR --stage DIR --out DIR --require-clean
"""

import argparse
import csv
import json
import math
import random
import time
from bisect import bisect
from itertools import pairwise
from pathlib import Path

import numpy as np

from training.data_prep.game_sidecars import label_verdicts, seg_offsets
from training.experiments.hare import run_version
from training.experiments.hare.common import build_input, refuse_role
from training.experiments.hare.field_score import edge_px, load_model, staged_frames
from training.experiments.hare.follow import FrameStore, HareModel
from training.experiments.hare.path_score import ball_diameter

SCHEMA = "hare_tubes/2"
TOLERANCE, NEAR_Y = 30, 1000
TOP, REACH, SIDE_FRAMES = 12, 4, 2  # finds; frames each way; how far the input reaches
STEP = 4.0  # ball widths a followed find may be off its expected place, one frame on
WAYS = ("mean", "input")  # the first is the one that decides
PAIRS, HOLDS, SEED = (
    15,
    0.8,
    20261224,
)  # pairs a game, near and far; the share that must hold
GAIN, WORST_GAME, DRAWS = 24, -2, 10_000


def cut(img, x0: int, y0: int, side: int) -> np.ndarray:
    """A square of ``img``; outside the picture its edge goes on."""
    rows = np.clip(np.arange(y0, y0 + side), 0, img.shape[0] - 1)
    cols = np.clip(np.arange(x0, x0 + side), 0, img.shape[1] - 1)
    part = img[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
    return part[np.ix_(rows - rows[0], cols - cols[0])]


def averaged_peaks(model, t: int, path: dict[int, tuple]) -> list[tuple]:
    """The peaks at ``t`` on the mean of the inputs around the other followed frames."""
    spec, side = model.spec, model.spec["crop"]
    total, n = 0.0, 0
    for u, (x, y) in path.items():
        if u == t:
            continue
        x0, y0 = round(x) - side // 2, round(y) - side // 2
        crops = {o: cut(model.frames[u + o], x0, y0, side) for o in spec["offsets"]}
        total = total + build_input(crops, spec["offsets"], spec["diff"], spec["colour_all"], None)  # fmt: skip
        n += 1
    h, w = model.frames[t].shape[:2]
    x, y = path[t]
    model._run(total / n, round(x) - side // 2, round(y) - side // 2, w, h)
    return model.last_candidate_peaks


def nearest(peaks, at, step: float) -> tuple | None:
    """The peak that is strong and close to ``at``; none further than ``2 * step`` px."""
    best, value = None, 0.0
    for p in peaks:
        off = math.dist(p[:2], at) / step
        worth = p[2] * math.exp(-off * off)
        if off <= 2 and worth > value:
            best, value = p, worth
    return best


def follow(model, t: int, at, diameter, ends=(-REACH, REACH)) -> tuple[dict, dict]:
    """``{frame: (x, y)}`` of what is at ``at`` in frame ``t``, up to ``ends`` frames before and after, and
    ``{frame: score}`` of the other frames; a frame without a peak has None."""
    path, score = {t: tuple(map(float, at[:2]))}, {}
    for end in ends:
        way = 1 if end > 0 else -1
        x, y, vx, vy = *path[t], 0.0, 0.0
        for k in range(1, abs(end) + 1):
            u, want = t + way * k, (x + vx, y + vy)
            model(u, want)
            got = nearest(model.last_candidate_peaks, want, STEP * diameter(want))
            path[u] = tuple(map(float, got[:2])) if got else want
            score[u] = float(got[2]) if got else None
            vx, vy = path[u][0] - x, path[u][1] - y
            x, y = path[u]
    return path, score


def tube(model, t: int, find, diameter) -> dict:
    """The find with its path and its three scores."""
    path, score = follow(model, t, find, diameter)
    peaks = [
        p
        for p in averaged_peaks(model, t, path)
        if math.dist(p[:2], path[t]) <= TOLERANCE  # fmt: skip
    ]
    return {
        "path": [[*path[u], score.get(u)] for u in sorted(path)],
        "single": float(find[2]),
        "mean": sum(s or 0.0 for s in score.values()) / len(score),
        "input": max((float(p[2]) for p in peaks), default=0.0),
        "missed": sum(s is None for s in score.values()),
    }


def is_ball(find: dict, xy) -> bool:
    return math.dist(find["path"][REACH][:2], xy) <= TOLERANCE


def right(row, way: str) -> bool:
    """Is the find ranked first the ball? Of equal finds the one with the better one-frame score is first."""
    best = max(row["tubes"], key=lambda f: f[way], default=None)
    return best is not None and is_ball(best, row["xy"])


def count(rows) -> dict:
    """Marks where each way puts the ball first, and won and lost against the one-frame score."""
    out = {}
    for name, part in (
        ("all", rows),
        ("on_field", [r for r in rows if r["edge"] >= 0]),
        ("near", [r for r in rows if r["xy"][1] >= NEAR_Y]),
        ("far", [r for r in rows if r["xy"][1] < NEAR_Y]),
    ):
        before = [right(r, "single") for r in part]
        out[name] = {"marks": len(part), "single": sum(before)}
        for way in WAYS:
            after = [right(r, way) for r in part]
            out[name][way] = {
                "first": sum(after),
                "won": sum(b and not a for a, b in zip(before, after, strict=True)),
                "lost": sum(a and not b for a, b in zip(before, after, strict=True)),
            }
    return out


def net(c: dict, way: str) -> int:
    return c[way]["won"] - c[way]["lost"]


def verdict(rows, games: dict, way: str) -> dict:
    """The rule: a clear gain together, in most games, in none a loss, neither near nor far worse."""
    change = np.array([right(r, way) - right(r, "single") for r in rows], int)
    rng = np.random.default_rng(SEED)
    draws = [rng.choice(change, len(change)).sum() for _ in range(DRAWS)]
    low, high = np.percentile(draws, [2.5, 97.5])
    together, nets = count(rows), [net(c["all"], way) for c in games.values()]
    held = {
        "gain": bool(change.sum() >= GAIN and low > 0),
        "games": sum(n > 0 for n in nets) >= 3 and min(nets) >= WORST_GAME,
        "near_and_far": net(together["near"], way) >= 0
        and net(together["far"], way) >= 0,  # fmt: skip
    }
    return {"net": int(change.sum()), "interval": [float(low), float(high)], "holds": held, "passes": all(held.values())}  # fmt: skip


def close_pairs(marks: dict, starts) -> list[tuple]:
    """``(t, u, place at t, place at u)`` of a seeded few neighbouring marks at most ``REACH`` apart, with the
    frames around them in one recording. ``starts``: the first frame of each, and the end of the last."""

    def whole(t, u):
        return bisect(starts, t - SIDE_FRAMES) == bisect(starts, u + SIDE_FRAMES)

    times = sorted(marks)
    pairs = [
        (t, u, marks[t], marks[u])
        for t, u in pairwise(times)
        if u - t <= REACH and whole(t, u)
    ]
    rng, out = random.Random(SEED), []
    for near in (True, False):
        part = [p for p in pairs if (p[2][1] >= NEAR_Y) == near]
        out += rng.sample(part, min(PAIRS, len(part)))
    return sorted(out)


def held_pairs(rows) -> dict:
    """Near and far: the pairs, those held by following and by standing still, and frames with no peak."""
    out = {}
    for name in ("near", "far"):
        part = [r for r in rows if r["near"] == (name == "near")]
        frames = sum(r["frames"] for r in part)
        out[name] = {
            "pairs": len(part),
            "held": sum(r["off"] <= TOLERANCE for r in part),
            "held_without_following": sum(r["moved"] <= TOLERANCE for r in part),
            "frames": frames,
            "frames_without_a_peak": sum(r["missed"] for r in part),
        }
    return out


def finds_of(r, outline) -> list:
    """The best ``TOP`` finds of a scored mark that lie on the field."""
    finds = [f for f in r["hare"] if edge_px(outline, f) >= 0]
    return sorted(finds, key=lambda f: -f[2])[:TOP]


def write_finds(rows, path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        out = csv.writer(file)
        out.writerow("game frame mark_x mark_y near on_field rank x y ball single mean input missed".split())  # fmt: skip
        for r in rows:
            for rank, f in enumerate(r["tubes"], 1):
                x, y = f["path"][REACH][:2]
                near, field = int(r["xy"][1] >= NEAR_Y), int(r["edge"] >= 0)
                scores = [round(f[k], 5) for k in ("single", *WAYS)]
                out.writerow([r["game"], r["t"], *r["xy"], near, field, rank, round(x, 1), round(y, 1), int(is_ball(f, r["xy"])), *scores, f["missed"]])  # fmt: skip


def open_game(folder: Path, model) -> tuple:
    """The game's record, recordings, outline and ball size; the model is told how the game is turned."""
    gj = json.loads((folder / "game.json").read_bytes())
    refuse_role(gj["game_id"], "test")
    segments = sorted(gj["segments"], key=lambda s: int(s["global_offset"]))
    model.video_rotation = int(gj.get("video_rotation", 0) or 0)
    outline = np.asarray(gj["field_polygon"], np.float32)
    diameter = ball_diameter(outline, (segments[0]["w"], segments[0]["h"]))
    return gj, segments, outline, diameter


def check_pairs(a, model) -> dict:
    rows = []
    for folder in a.game_dir:
        gj, segments, _, diameter = open_game(folder, model)
        offsets = seg_offsets(gj["segments"])
        marks = {
            offsets[k[0]] + int(k[1]): tuple(map(float, r["p"]))
            for k, r in label_verdicts(folder / "ball_labels.jsonl").items()
            if r.get("a") == "ball" and k[0] in offsets
        }
        todo: dict[int, list] = {}  # by the last frame a pair needs
        starts = [int(s["global_offset"]) for s in segments]
        starts.append(starts[-1] + int(segments[-1]["frames"]))
        for pair in close_pairs(marks, starts):
            todo.setdefault(pair[1] + SIDE_FRAMES, []).append(pair)
        wanted = {
            f
            for part in todo.values()
            for t, u, *_ in part
            for f in range(t - SIDE_FRAMES, u + SIDE_FRAMES + 1)
        }
        frames = staged_frames(folder, segments, wanted, model.video_rotation, a.stage)
        for g, img in frames:
            model.add(g, img)
            for t, u, one, two in todo.pop(g, ()):
                if not all(f in model.frames for f in range(t - SIDE_FRAMES, g + 1)):
                    raise SystemExit(f"refused: no frames around {t} of {gj['game_id']}")  # fmt: skip
                path, score = follow(model, t, one, diameter, ends=(u - t,))
                missed = sum(v is None for v in score.values())
                rows.append({"game": gj["game_id"], "t": t, "u": u, "near": one[1] >= NEAR_Y, "off": math.dist(path[u], two), "moved": math.dist(one, two), "frames": u - t, "missed": missed})  # fmt: skip
            run_version.progress(f"{gj['game_id']}: {len(todo)} pairs left")
        if todo:
            raise SystemExit(f"refused: {len(todo)} pairs of {gj['game_id']} not read")
    got = held_pairs(rows)
    works = all(p["pairs"] and p["held"] >= HOLDS * p["pairs"] for p in got.values())
    return {"follows": works, "pairs": got, "rows": rows}


def rank_again(a, model, digest) -> tuple[list[dict], dict]:
    """Every scored mark with its finds followed and scored, and what that cost."""
    rows, opening = [], []
    begun, crops, whole, marks_all, parts_all = time.time(), 0, 0, 0, 0
    span = REACH + SIDE_FRAMES
    for folder in a.game_dir:
        gj, segments, outline, diameter = open_game(folder, model)
        gid = gj["game_id"]
        doc = json.loads((a.scores / f"{gid}.json").read_bytes())
        if doc["onnx_sha256"] != digest:
            raise SystemExit(f"refused: the scores of {gid} are of another model")
        whole = max(whole, doc.get("crops_per_frame", 0))
        starts = sorted(seg_offsets(gj["segments"]).values())
        marks_all += len(doc["rows"])
        parts_all += len({bisect(starts, r["t"]) for r in doc["rows"]})
        scored = sorted(doc["rows"], key=lambda r: r["t"])
        todo = {r["t"]: r for r in (scored[:3] if a.trial else scored)}
        wanted = {t + d for t in todo for d in range(-span, span + 1)}
        now, before = None, time.time()
        for g, img in staged_frames(
            folder, segments, wanted, model.video_rotation, a.stage
        ):
            if bisect(starts, g) != now:
                now = bisect(starts, g)
                opening.append(time.time() - before)
            model.add(g, img)
            t = g - span
            if t in todo and all(t + d in model.frames for d in range(-span, span + 1)):
                r = todo.pop(t)
                best = finds_of(r, outline)
                crops += len(best) * (2 * REACH + 1)
                tubes = [tube(model, t, f, diameter) for f in best]
                rows.append({"game": gid, "t": t, "xy": r["xy"], "edge": r["edge"], "tubes": tubes})  # fmt: skip
                run_version.progress(f"{gid}: {len(todo)} marks left")
            before = time.time()
        if todo:
            raise SystemExit(f"refused: no frames around {sorted(todo)[:5]} of {gid}")
    each = max(time.time() - begun - sum(opening), 0) / len(rows)
    whole_run = float(np.mean(opening)) * parts_all + each * marks_all
    return rows, {
        "whole_run_minutes": round(whole_run / 60, 1),
        "extra_crops_per_search": round(crops / len(rows), 1),
        "crops_of_the_search": whole,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--game-dir", type=Path, nargs="+", required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--scores", type=Path)
    ap.add_argument("--stage", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    kind = ap.add_mutually_exclusive_group()
    kind.add_argument("--pairs", action="store_true", help="only see whether following works")  # fmt: skip
    kind.add_argument("--trial", action="store_true", help="only see how long it takes")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--provider", default="CPUExecutionProvider")
    ap.add_argument("--require-clean", action="store_true")
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    if not a.pairs and not a.scores:
        raise SystemExit("refused: --scores is needed")
    version = run_version.capture(a)
    session, digest = load_model(a)
    held = 2 * (REACH + SIDE_FRAMES) + 1
    model = HareModel(a.run, session, held)
    model.frames = FrameStore(held, raw=held)  # as decoded, never compressed
    spec = model.spec
    if spec["offsets"] != [-SIDE_FRAMES, 0, SIDE_FRAMES] or any(spec.get(k) for k in ("ball_px", "pos", "pre", "extra")):  # fmt: skip
        raise SystemExit(f"refused: {a.run} is another kind of model")
    begun, rows = time.time(), []
    if a.pairs:
        got = check_pairs(a, model)
    else:
        rows, got = rank_again(a, model, digest)
    if rows and not a.trial:
        ids = dict.fromkeys(r["game"] for r in rows)
        games = {gid: count([r for r in rows if r["game"] == gid]) for gid in ids}
        got |= {"games": games, "together": count(rows)}
        got["rule"] = {way: verdict(rows, games, way) for way in WAYS}
    if a.require_clean:
        run_version.check_unchanged(version)
    a.out.mkdir(parents=True)
    if rows and not a.trial:
        write_finds(rows, a.out / "finds.csv")
        (a.out / "rows.json").write_text(json.dumps(rows, allow_nan=False))
    doc = {"schema": SCHEMA, "version": version, "onnx_sha256": digest, "seconds": round(time.time() - begun)} | got  # fmt: skip
    (a.out / "report.json").write_text(json.dumps(doc, indent=1, allow_nan=False))
    print(json.dumps({k: v for k, v in doc.items() if k not in ("version", "rows")}, indent=1))  # fmt: skip


if __name__ == "__main__":
    main()
