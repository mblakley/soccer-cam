"""Does following a find for a few frames tell the ball from what looks like it?

For every mark that ``field_score`` has scored, the best ``TOP`` finds on the field are followed
``REACH`` frames each way: in the next frame the hare looks at one crop where the find should be, and the
peak that is strong and near is taken; with none, the find is thought to go on as it did and that frame
scores 0. Two ways to rank the finds again, beside the score the hare gave them:

``mean``: the plain average of the score along the followed frames.
``average``: the hare's score on an averaged picture. Each of its input frames is replaced by the mean of
five neighbouring frames, shifted so that the followed find stays in one place: a ball becomes clearer, and
what does not move with it blurs.

Counted for each: marks where the first find is the ball, near and far apart, and marks won and lost
against the hare's own score. The finds, their paths and every score are kept in the report, for other
measures. ``--run`` and ``--scores`` come in pairs, so several models share one decode. Reads marks to score
only; final-check games are refused.

Usage: python -m training.experiments.hare.tubes --game-dir DIR [DIR ...] --run RUN_DIR [RUN_DIR ...]
       --scores DIR [DIR ...] --stage DIR --out FILE [--first N] --require-clean
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from training.experiments.hare import run_version
from training.experiments.hare.common import refuse_role
from training.experiments.hare.field_score import edge_px, load_model, staged_frames
from training.experiments.hare.follow import FrameStore, HareModel
from training.experiments.hare.path_score import ball_diameter

SCHEMA = "hare_tubes/1"
TOLERANCE, NEAR_Y = 30, 1000
TOP, REACH, SPREAD = (
    5,
    4,
    2,
)  # finds; frames followed each way; frames averaged each way
STEP = 4.0  # ball widths a followed find may be off its expected place, one frame on
WAYS = ("hare", "mean", "average")


class Averaged(HareModel):
    """The hare on pictures averaged along a path ``{frame: (x, y)}``."""

    path: dict[int, tuple] | None = None

    def _view(self, t, o, x0, y0, wide, high):
        if self.path is None:
            return super()._view(t, o, x0, y0, wide, high)
        at = self.path[t + o]
        total = np.zeros((high, wide, 3), np.float32)
        for u in range(t + o - SPREAD, t + o + SPREAD + 1):
            img = self.frames[u]
            dx = round(self.path[u][0] - at[0])
            dy = round(self.path[u][1] - at[1])
            rows = np.clip(np.arange(y0 + dy, y0 + dy + high), 0, img.shape[0] - 1)
            cols = np.clip(np.arange(x0 + dx, x0 + dx + wide), 0, img.shape[1] - 1)
            total += img[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1][
                np.ix_(rows - rows[0], cols - cols[0])
            ]
        return np.rint(total / (2 * SPREAD + 1)).astype(np.uint8)


def nearest(peaks, at, step: float) -> tuple | None:
    """The peak that is strong and close to ``at``; none further than ``2 * step`` px."""
    best, value = None, 0.0
    for p in peaks:
        off = math.dist(p[:2], at) / step
        worth = p[2] * math.exp(-off * off)
        if off <= 2 and worth > value:
            best, value = p, worth
    return best


def follow(model, t: int, find, diameter) -> tuple[dict, dict]:
    """``{frame: (x, y)}`` and ``{frame: score}`` of ``find`` from ``t - REACH`` to ``t + REACH``."""
    path, score = {t: tuple(find[:2])}, {t: float(find[2])}
    for way in (-1, 1):
        x, y, vx, vy = *path[t], 0.0, 0.0
        for k in range(1, REACH + 1):
            u, want = t + way * k, (x + vx, y + vy)
            model(u, want)
            got = nearest(model.last_candidate_peaks, want, STEP * diameter(want))
            path[u] = tuple(map(float, got[:2])) if got else want
            score[u] = float(got[2]) if got else 0.0
            vx, vy = path[u][0] - x, path[u][1] - y
            x, y = path[u]
    return path, score


def tube(model, t: int, find, diameter) -> dict:
    """The find with its path and the three scores."""
    path, score = follow(model, t, find, diameter)
    model.path = path
    try:
        model(t, path[t])
        peaks = [
            p
            for p in model.last_candidate_peaks
            if math.dist(p[:2], path[t]) <= diameter(path[t])  # fmt: skip
        ]
    finally:
        model.path = None
    return {
        "path": [[*path[u], score[u]] for u in sorted(path)],
        "hare": float(find[2]),
        "mean": float(np.mean(list(score.values()))),
        "average": max((float(p[2]) for p in peaks), default=0.0),
    }


def count(rows) -> dict:
    """Marks where each way puts the ball first, and won and lost against the hare's own score."""

    def right(r, way):
        best = max(r["tubes"], key=lambda f: f[way], default=None)
        return best is not None and math.dist(best["path"][REACH][:2], r["xy"]) <= TOLERANCE  # fmt: skip

    out = {}
    for name, part in (
        ("all", rows),
        ("near", [r for r in rows if r["xy"][1] >= NEAR_Y]),
        ("far", [r for r in rows if r["xy"][1] < NEAR_Y]),
    ):
        before = [right(r, "hare") for r in part]
        out[name] = {"marks": len(part), "hare": sum(before)}
        for way in WAYS[1:]:
            after = [right(r, way) for r in part]
            out[name][way] = {
                "first": sum(after),
                "won": sum(b and not a for a, b in zip(before, after, strict=True)),
                "lost": sum(a and not b for a, b in zip(before, after, strict=True)),
            }
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--game-dir", type=Path, nargs="+", required=True)
    ap.add_argument("--run", type=Path, nargs="+", required=True)
    ap.add_argument("--scores", type=Path, nargs="+", required=True)
    ap.add_argument("--stage", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--first", type=int, help="only this many marks a game, for a trial"
    )
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--provider", default="CPUExecutionProvider")
    ap.add_argument("--require-clean", action="store_true")
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    if len(a.run) != len(a.scores):
        raise SystemExit("refused: --run and --scores come in pairs")
    version = run_version.capture(a)
    models = {}
    for run, scores in zip(a.run, a.scores, strict=True):
        one = argparse.Namespace(run=run, threads=a.threads, provider=a.provider)
        session, digest = load_model(one)
        window = 2 * (REACH + SPREAD) + 1
        model = Averaged(run, session, window)
        model.frames = FrameStore(window, raw=window)  # as decoded, never compressed
        if model.spec["offsets"] != [-2, 0, 2] or model.spec.get("ball_px"):
            raise SystemExit(f"refused: {run} is another kind of model")
        models[run.name] = (model, scores, digest)
    rows: dict[str, list] = {name: [] for name in models}
    begun, crops = time.time(), 0
    for folder in a.game_dir:
        gj = json.loads((folder / "game.json").read_bytes())
        refuse_role(gj["game_id"], "test")
        segments = sorted(gj["segments"], key=lambda s: int(s["global_offset"]))
        rotation = int(gj.get("video_rotation", 0) or 0)
        outline = np.asarray(gj["field_polygon"], np.float32)
        diameter = ball_diameter(outline, (segments[0]["w"], segments[0]["h"]))
        todo: dict[int, dict] = {}
        for name, (model, scores, digest) in models.items():
            model.video_rotation = rotation
            doc = json.loads((scores / f"{gj['game_id']}.json").read_bytes())
            if doc["onnx_sha256"] != digest:
                raise SystemExit(f"refused: {scores} is of another model than {name}")
            for r in doc["rows"]:
                if r["edge"] >= 0:
                    todo.setdefault(r["t"], {})[name] = r
        marks = sorted(todo)[: a.first]
        span = REACH + SPREAD
        wanted = {t + d for t in marks for d in range(-span, span + 1)}
        left = set(marks)
        for g, img in staged_frames(folder, segments, wanted, rotation, a.stage):
            for model, *_ in models.values():
                model.add(g, img)
            t = g - span
            held = next(iter(models.values()))[0].frames
            if t not in left or any(t + d not in held for d in range(-span, span + 1)):
                continue
            left.discard(t)
            for name, r in todo[t].items():
                finds = [f for f in r["hare"] if edge_px(outline, f) >= 0]
                best = sorted(finds, key=lambda f: -f[2])[:TOP]
                crops += len(best) * (2 * REACH + 1)
                tubes = [tube(models[name][0], t, f, diameter) for f in best]
                rows[name].append({"game": gj["game_id"], "t": t, "xy": r["xy"], "tubes": tubes})  # fmt: skip
            run_version.progress(f"{gj['game_id']}: {len(left)} marks left")
        if left:
            raise SystemExit(f"refused: no frames around {sorted(left)[:5]}")
    report = {name: count(part) for name, part in rows.items()}
    if a.require_clean:
        run_version.check_unchanged(version)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    doc = {"schema": SCHEMA, "version": version, "seconds": time.time() - begun, "crops": crops}  # fmt: skip
    a.out.write_text(json.dumps(doc | {"counts": report, "rows": rows}, allow_nan=False))  # fmt: skip
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
