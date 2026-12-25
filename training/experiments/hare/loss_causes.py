"""Every stretch off the ball with one cause, the costliest cause first: what should the next change be about?

Works on one folder of ``clip_path`` and the finds and players it was made from, like ``lost_ball``. No video is
decoded and no model runs. Reads marks to score only.

A stretch is judged time (marks at most 1.25 s apart) in which the position is more than 5 degrees off or missing, for
at least ``path_score.MIN_LOSS_S``. Its cause is the first of these that holds:

- ``out of play``: the ball is outside the outline for more than half of it, or a person said it is out of play;
- ``hidden``: a person said in it that the ball cannot be seen;
- ``best, not chosen``: the ball is among the finds the chooser was given at half or more of the looks, and at most of these
  it is the finder's best;
- ``seen, not chosen``: it is among them, and mostly another find is better;
- ``seen, left out``: the same counting finds that were taken away before (spare balls by the rule, or not in the best 12);
- ``not seen``.

``instead`` says what the position was on for most of the stretch: ``nothing``, or an object, by the first that holds:
``lies still`` (finds within ``STILL_PX`` for ``STILL_S`` or more), ``head``, ``body`` or ``feet`` of a player, ``beside the
field``, ``open field``. A position 5 to 10 degrees off is ``close by``.

What the marks cannot judge is counted beside it: the play outside the judged time, and in it every wait of more than
``WAIT_S`` for a sighting. A cause is a pointer to stretches to look at, not a proof.

Usage: python -m training.experiments.hare.loss_causes --work DIR --marks FILE --players FILE [FILE ...]
       [--finds FILE [FILE ...]] --play FIRST:LAST,FIRST:LAST --out FILE --require-clean
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from training.experiments.hare import run_version
from training.experiments.hare.clip_path import join
from training.experiments.hare.field_score import edge_px
from training.experiments.hare.lost_ball import LOOK_AWAY, SEEN, read_way, seen
from training.experiments.hare.path_score import MIN_LOSS_S

SCHEMA = "hare_loss_causes/1"
STILL_PX, STILL_S, STILL_GAP_S = 8, 3.0, 2.0
WAIT_S = 2.0
HIDDEN = ("not_visible", "obscured")


def lies_still(finds, fps):
    """A function: do finds stay at ``xy`` for ``STILL_S`` or more around frame ``t``?"""
    from scipy.spatial import cKDTree  # noqa: PLC0415

    rows = [(t, *f[:2]) for t, found in finds.items() for f in found if f[2] >= SEEN]
    if not rows:
        return lambda t, xy: False
    when = np.array([r[0] for r in rows]) / fps
    tree = cKDTree(np.array([r[1:] for r in rows], float))

    def still(t, xy) -> bool:
        times = np.unique(when[tree.query_ball_point(xy, STILL_PX)])
        runs = np.split(times, np.flatnonzero(np.diff(times) > STILL_GAP_S) + 1)
        return any(
            len(r)
            and r[0] - STILL_GAP_S <= t / fps <= r[-1] + STILL_GAP_S
            and r[-1] - r[0] >= STILL_S
            for r in runs
        )

    return still


def on_player(xy, boxes) -> str | None:
    """The part of a player ``xy`` lies on: ``feet`` if they are at any player's, else ``body``, else ``head``."""
    heights = [
        (xy[1] - y1) / (y2 - y1)
        for x1, y1, x2, y2 in (b[:4] for b in boxes)
        if y2 > y1
        and abs(xy[0] - (x1 + x2) / 2) <= 0.65 * (x2 - x1)
        and -0.08 <= (xy[1] - y1) / (y2 - y1) <= 1.05
    ]
    if not heights:
        return None
    low = max(heights)
    return "head" if low < 0.3 else "body" if low < 0.75 else "feet"


def most(kinds) -> str:
    """The commonest; of equal ones the first by name, so that a run repeats."""
    count = Counter(kinds)
    return min(count, key=lambda k: (-count[k], k))


def causes(way, found, people, play) -> dict:
    fps, state, known = way["fps"], way["state"], way["known"]
    looks, polygon = way["looks"], way["polygon"]
    still = lies_still(found, fps)
    said = {r["frame"]: r["state"] for r in way["samples"]}
    at = np.array(way["frames"])

    def what(t) -> str:
        if state[t] in ("none", "near"):
            return {"none": "nothing", "near": "close by"}[state[t]]
        k = int(at[np.abs(at - t).argmin()])  # the sighting this position comes from
        xy = way["path"][k]
        if still(k, xy):
            return "lies still"
        part = on_player(xy, people.get(k, ()))
        return part or ("beside the field" if edge_px(polygon, xy) < 0 else "open field")  # fmt: skip

    out = []
    judged = sorted(state)
    off = [t for t in judged if state[t] != "right"]
    parts = np.split(off, np.flatnonzero(np.diff(off) > 1) + 1) if off else []
    for part in parts:
        a, b = int(part[0]), int(part[-1])
        if len(part) < MIN_LOSS_S * fps:
            continue
        inside = [int(t) for t in looks if a <= t <= b]
        if not inside and len(looks):  # shorter than the wait for a look
            near = int(looks[np.abs(looks - (a + b) // 2).argmin()])
            inside = [near] if a - LOOK_AWAY <= near <= b + LOOK_AWAY else []
        ball = Counter(
            seen(t, known[min(max(t, a), b)], known, looks, way["given"], found)
            for t in inside
        )
        verdicts = [said[t] for t in said if a <= t <= b]
        outside = np.mean([edge_px(polygon, known[t]) < 0 for t in part])
        had = ball["best"] + ball["given"]
        if outside > 0.5 or "out_of_play" in verdicts:
            cause = "out of play"
        elif any(v in HIDDEN for v in verdicts):
            cause = "hidden"
        elif inside and had >= len(inside) / 2:
            best = ball["best"] > ball["given"]
            cause = "best, not chosen" if best else "seen, not chosen"
        elif inside and had + ball["left_out"] >= len(inside) / 2:
            cause = "seen, left out"
        else:
            cause = "not seen"
        out.append(
            {
                "first": a,
                "at_s": round(a / fps, 1),
                "seconds": len(part) / fps,
                "cause": cause,
                "instead": most(what(int(t)) for t in part),
                "near": bool(np.median(known[part, 1]) >= 1000),
                "looks": dict(ball),
                # the marks began or ended while the ball was lost, so it may have been longer
                "cut_off": a - 1 not in state or b + 1 not in state,
            }
        )
    out.sort(key=lambda r: (-r["seconds"], r["first"]))
    waits = []
    for a, b in play:
        inside = [a, *(t for t in way["frames"] if a <= t < b), b]
        waits += [(p, q) for p, q in zip(inside, inside[1:], strict=False) if q - p > WAIT_S * fps]  # fmt: skip
    unjudged = [w for w in waits if not any(t in state for t in range(*w))]
    total = sum(b - a for a, b in play) / fps
    return {
        "judged_s": len(state) / fps,
        "judged_lost_s": len(off) / fps,
        "by_cause": totals(out, "cause"),
        "by_cause_and_object": totals(out, "cause", "instead"),
        "too_short_to_list_s": len(off) / fps - sum(r["seconds"] for r in out),
        "not_judged": {
            "play_s": total - len(state) / fps,
            "waits_longer_than_2_s": len(unjudged),
            "waits_s": sum(b - a for a, b in unjudged) / fps,
            "longest_at_s": [
                [round(a / fps, 1), round((b - a) / fps, 1)]
                for a, b in sorted(unjudged, key=lambda w: w[0] - w[1])[:10]
            ],
        },
        "stretches": out,
    }


def totals(rows, *keys) -> list[dict]:
    """Seconds and stretches of every kind, the most seconds first."""
    sums: dict[str, list] = {}
    for r in rows:
        s = sums.setdefault(" / ".join(r[k] for k in keys), [0.0, 0, 0.0])
        s[0] += r["seconds"]
        s[1] += 1
        s[2] += r["seconds"] if r["near"] else 0
    order = sorted(sums.items(), key=lambda kv: (-kv[1][0], kv[0]))
    return [{"what": k, "seconds": v[0], "stretches": v[1], "near_s": v[2]} for k, v in order]  # fmt: skip


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--marks", type=Path, required=True)
    ap.add_argument("--players", type=Path, nargs="+", required=True)
    ap.add_argument("--finds", type=Path, nargs="+", help="to tell left out from not seen")  # fmt: skip
    ap.add_argument("--play", required=True, help="first:last frames of each half")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--require-clean", action="store_true")
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    version = run_version.capture(a)
    play = [tuple(map(int, p.split(":"))) for p in a.play.split(",")]
    way = read_way(a.work, a.marks, play)
    found = join(a.finds)[0] if a.finds else way["given"]
    doc = causes(way, found, join(a.players)[1], play)
    if a.require_clean:
        run_version.check_unchanged(version)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    head = {"schema": SCHEMA, "version": version}
    a.out.write_text(json.dumps(head | doc, indent=1, allow_nan=False))
    print(json.dumps(doc | {"stretches": doc["stretches"][:20]}, indent=1))


if __name__ == "__main__":
    main()
