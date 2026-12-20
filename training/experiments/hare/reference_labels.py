"""Extra training positions from a reference model's stored full-game finds (``b_person_rows/1``).

A find is kept when it is confident, something is found near it on the stored frames before and
after, and it moves between them (a boot or a flag that sits still would pass the first two).
Kept finds are spaced out and capped. ``--labels`` (a game's human ``ball_labels.jsonl``, mapped
with ``--game-json``) only reports how often a kept find agrees with a person; it does not change
the output.
"""

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from training.experiments.hare.common import human_verdicts


def load_rows(pattern):
    frames, size, meta = {}, None, set()
    for path in sorted(glob.glob(pattern)):
        doc = json.loads(Path(path).read_bytes())
        if doc["schema"] != "b_person_rows/1":
            raise SystemExit(f"refused: {path} is {doc['schema']}")
        frames.update(zip(doc["frames"], doc["balls"], strict=True))
        size = (doc["width"], doc["height"])
        meta.add((doc["game"], doc["game_json_sha256"], doc["b_sha256"]))
    if len(meta) != 1:
        raise SystemExit(f"refused: {pattern} matched {len(meta)} different runs")
    return frames, size, meta.pop()


def keep(frames, size, a) -> list[list[float]]:
    """``[t, x, y, score]`` in frame px."""
    w, h = size
    order = sorted(frames)
    out, last = [], -(10**9)
    for before, t, after in zip(order, order[1:], order[2:], strict=False):
        if t - before > a.max_gap or after - t > a.max_gap or t - last < a.spacing:
            continue
        top = max(frames[t], key=lambda c: c[2], default=None)
        if top is None or top[2] < a.score:
            continue
        here = np.array([top[0] * w, top[1] * h])
        ends = []
        for other in (before, after):
            gap = abs(other - t)
            near = [
                np.array([c[0] * w, c[1] * h])
                for c in frames[other]
                if c[2] >= a.link_score
            ]
            near = [p for p in near if np.linalg.norm(p - here) <= a.max_speed * gap]
            if not near:
                break
            ends.append(min(near, key=lambda p: np.linalg.norm(p - here)))
        if len(ends) != 2:
            continue
        if np.linalg.norm(ends[1] - ends[0]) < a.min_speed * (after - before):
            continue
        out.append([int(t), float(here[0]), float(here[1]), float(top[2])])
        last = t
    if len(out) > a.cap:  # evenly through the game
        out = [out[i] for i in np.linspace(0, len(out) - 1, a.cap).astype(int)]
    return out


def agreement(kept, labels: Path, game_json: Path, near: int = 2):
    """(agreeing, comparable): kept finds within ``near`` frames of a human ball label."""
    segs = json.loads(game_json.read_bytes())["segments"]
    offs = {s["seg"]: int(s["global_offset"]) for s in segs}
    human = {
        offs[seg] + f: xy
        for (seg, f), (action, xy, _) in human_verdicts(
            labels.read_text(encoding="utf-8").splitlines()
        ).items()
        if action == "ball" and seg in offs
    }
    ok = seen = 0
    for t, x, y, _ in kept:
        close = [human[t + d] for d in range(-near, near + 1) if t + d in human]
        if close:
            seen += 1
            ok += min(np.hypot(x - p[0], y - p[1]) for p in close) <= 40
    return ok, seen


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", required=True, help="glob of one game's stored runs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--score", type=float, default=0.6)
    ap.add_argument("--link-score", type=float, default=0.3)
    ap.add_argument(
        "--max-gap", type=int, default=12, help="frames between stored rows"
    )
    ap.add_argument("--max-speed", type=float, default=30, help="px per frame")
    ap.add_argument("--min-speed", type=float, default=1.0, help="px per frame")
    ap.add_argument("--spacing", type=int, default=20, help="frames between kept finds")
    ap.add_argument("--cap", type=int, default=1500)
    ap.add_argument("--labels")
    ap.add_argument("--game-json")
    a = ap.parse_args(argv)
    frames, size, (game, game_json_sha256, detector) = load_rows(a.rows)
    kept = keep(frames, size, a)
    Path(a.out).write_text(
        json.dumps(
            {
                "schema": "hare_reference/1",
                "game": game,
                "game_json_sha256": game_json_sha256,
                "detector_sha256": detector,
                "rule": {k: v for k, v in vars(a).items() if k not in ("rows", "out")},
                "finds": kept,
            }
        )
    )
    line = f"{game}: {len(frames)} stored frames, {len(kept)} kept"
    if a.labels:
        ok, seen = agreement(kept, Path(a.labels), Path(a.game_json))
        line += f"; agrees with a person on {ok} of {seen} comparable"
    print(line, flush=True)


if __name__ == "__main__":
    main()
