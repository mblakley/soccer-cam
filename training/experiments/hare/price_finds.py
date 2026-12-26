"""What a find of the Hare is worth: the share of finds of its score that are the ball, read off one curve, in place of the score.

The path chooser charges -log(score) as if a score were a probability. ``fit`` learns the curve from the marks of one game, ``apply`` writes
another game's finds with the share as their score (rule: EXPERIMENTS.md, 2026-12-26, "what a find costs the path chooser"):

- a logistic fit with the log-odds of the Hare's score as its only input, so the order of the finds stays;
- learned at the marks in play at most ``LATE`` frames from a look, from the best ``TOP`` finds of ``FLOOR`` or more of that look. The find
  nearest to the ball and within ``WIDTHS`` ball widths (``LEAST_PX`` at least) is the ball, others that near are left out, the rest is not;
- a game is never priced by a curve fitted on it.

Usage: python -m training.experiments.hare.price_finds fit --game NAME --hare h1.json h2.json --rows ROWS_DIR --out curve.json
       python -m training.experiments.hare.price_finds apply --game NAME --hare h1.json h2.json --curve curve.json --out FOLDER
"""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

TOP, FLOOR, LATE = 12, 0.05, 2
WIDTHS, LEAST_PX = 3.0, 30.0
CLIP = 1e-6  # a score is kept this far from 0 and 1
MISS = 2.1  # what the chooser charges for a look without a find


def given(rows: list) -> list:
    """What the chooser is given of a look today."""
    return [f for f in sorted(rows, key=lambda f: -f[2])[:TOP] if f[2] >= FLOOR]


def odds(scores) -> np.ndarray:
    s = np.clip(np.asarray(scores, float), CLIP, 1 - CLIP)
    return np.log(s / (1 - s))


def examples(finds: dict, marks: list[dict], widths) -> list[tuple[float, bool]]:
    """``(score, is it the ball)`` of the finds at the looks beside ``marks`` (rows of ``marks.csv`` in play)."""
    looks, out = np.array(sorted(finds)), []
    for m, wide in zip(marks, widths, strict=True):
        t, ball = int(m["frame"]), (float(m["ball_x"]), float(m["ball_y"]))
        look = int(looks[np.abs(looks - t).argmin()])
        if abs(look - t) > LATE:
            continue
        rows = given(finds[look])
        off = [math.dist(f[:2], ball) for f in rows]
        limit = max(LEAST_PX, WIDTHS * wide) if np.isfinite(wide) else LEAST_PX
        near = min(off, default=np.inf)
        out += [(f[2], d == near) for f, d in zip(rows, off, strict=True) if d > limit or d == near]  # fmt: skip
        if near > limit and rows:  # the nearest is not the ball either
            out[-len(rows) + off.index(near)] = (rows[off.index(near)][2], False)
    return out


def fit(pairs) -> list[float]:
    """``[a, b]`` of share = 1 / (1 + exp(-(a + b * log-odds of the score)))."""
    from scipy.optimize import minimize  # noqa: PLC0415

    x, y = odds([s for s, _ in pairs]), np.array([b for _, b in pairs], float)

    def loss(c):
        z = c[0] + c[1] * x
        gap = 1 / (1 + np.exp(-z)) - y
        return np.sum(np.logaddexp(0, z) - y * z), np.array([gap.sum(), (gap * x).sum()])  # fmt: skip

    got = minimize(loss, [0.0, 1.0], jac=True, method="BFGS")
    if got.x[1] <= 0:
        raise SystemExit("refused: a higher score is not the ball more often")
    return got.x.tolist()


def share(curve, scores) -> np.ndarray:
    return 1 / (1 + np.exp(-(curve[0] + curve[1] * odds(scores))))


def priced(finds: dict, curve) -> dict:
    """The finds the chooser is given today, each with its share as its score."""
    out = {}
    for t, rows in finds.items():
        kept = given(rows)
        new = share(curve, [f[2] for f in kept]).tolist()
        out[t] = [[*f[:2], p, *f[3:]] for f, p in zip(kept, new, strict=True)]
    return out


def main(argv=None):
    from training.experiments.hare.scoreboard import widths_at  # noqa: PLC0415
    from training.experiments.hare.two_stage_finds import join  # noqa: PLC0415

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("step", choices=("fit", "apply"))
    ap.add_argument("--game", required=True)
    ap.add_argument("--hare", type=Path, nargs="+", required=True)
    ap.add_argument("--rows", type=Path, help="for fit: the rows folder of a table of this game")  # fmt: skip
    ap.add_argument("--curve", type=Path, help="for apply")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    docs = {f: json.loads(f.read_bytes()) for f in a.hare}
    if (made := {d.get("source_sha256") for d in docs.values()}) != {a.game}:
        raise SystemExit(f"refused: finds of {made}, asked for {a.game}")
    (model,) = {d["onnx_sha256"] for d in docs.values()}
    finds = join(a.hare)
    if a.step == "fit":
        with (a.rows / "marks.csv").open(newline="") as f:
            marks = [r for r in csv.DictReader(f) if r["in_play"] == "1"]
        outline = json.loads((a.rows / "outline.json").read_bytes())
        at = [(float(r["ball_x"]), float(r["ball_y"])) for r in marks]
        pairs = examples(finds, marks, widths_at(at, outline["polygon"], outline["picture"]))  # fmt: skip
        curve = fit(pairs)
        a.out.write_text(json.dumps({"fitted_on": a.game, "onnx_sha256": model, "curve": curve, "finds": len(pairs), "the ball": sum(b for _, b in pairs)}, indent=1))  # fmt: skip
        print(f"{a.game}: {len(pairs)} finds, {sum(b for _, b in pairs)} the ball, curve {curve}")  # fmt: skip
        for low in np.arange(0.0, 1.0, 0.1):
            some = [b for s, b in pairs if low <= s < low + 0.1]
            told = float(share(curve, [low + 0.05])[0])
            print(f"  {low:.1f} to {low + 0.1:.1f}: {len(some)} finds, {sum(some)} the ball; the curve in the middle {told:.3f}, cost {-math.log(max(told, 1e-3)):.2f}")  # fmt: skip
        return
    doc = json.loads(a.curve.read_bytes())
    if doc["fitted_on"] == a.game or doc["onnx_sha256"] != model:
        raise SystemExit(f"refused: the curve was fitted on {doc['fitted_on']} or on another model's finds")  # fmt: skip
    new = priced(finds, doc["curve"])
    a.out.mkdir(parents=True)
    for f, d in docs.items():
        frames = {t: new[int(t)] for t in d["frames"]}
        (a.out / f.name).write_text(json.dumps(d | {"priced": doc, "frames": frames}, allow_nan=False))  # fmt: skip
    cheap = [sum(-math.log(max(f[2], 1e-3)) < MISS for f in rows) for rows in new.values()]  # fmt: skip
    print(f"{a.game}: {len(new)} looks priced by the curve of {doc['fitted_on']}; {sum(cheap)} of {sum(map(len, new.values()))} finds cost less than a miss, at {sum(map(bool, cheap))} looks")  # fmt: skip


if __name__ == "__main__":
    main()
