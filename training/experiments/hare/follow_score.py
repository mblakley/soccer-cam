"""Count how often a film's tracker was on the ball, and where the other marks were lost.

Works on the folder a film run leaves behind (``film_cpu``) and the game's own folder. It reads the
saved track and the saved searches; no video is decoded and no model runs.

Every ball mark in the halves is one of: ``right``, the published position is within ``--tolerance`` px
of the marked ball; ``wrong``, it is at least 10 degrees away; ``near``, in between; ``none``, there is no
position, or only a guess between two finds.

Every mark that is not right gets one cause, from the searches after the tracker was last seen on the ball:

- ``let_go``: it was on the ball less than ``PATIENCE`` frames ago and no search was asked for since
- ``not_asked``: no search was asked for, and it was not on the ball just before
- ``refused``: the last request that mattered was refused by the time allowance
- ``looked_elsewhere``: only the tiles near the last place were searched, and the ball was not in the finds
- ``not_found``: the whole field was searched and the ball was not in the finds
- ``too_weak``: the ball was in the finds, below the score the tracker accepts
- ``not_kept``: the ball was in the finds with enough score, and the tracker is not on it at the mark
- ``cannot_tell``: no marks close enough to know where the ball was at that search

Frames where a person saw no ball are counted too: a position there, other than a guess between two finds,
is false.

Where the ball was between two marks is taken on the straight line between them, only if they are at
most ``GAP`` frames apart, and with twice the tolerance.

Reads marks to score only. Usage: python -m training.experiments.hare.follow_score --work RUN_DIR
       --game-dir DIR --out FILE [--segment NAME] --require-clean
"""

import argparse
import json
import math
from bisect import bisect_right
from collections import Counter
from pathlib import Path

import numpy as np

from training.experiments.hare import run_version
from training.experiments.hare.field_score import edge_px
from training.experiments.hare.film_score import (
    GROSS_DEG,
    cut,
    load_marks,
    pick_segment,
    read,
)
from video_grouper.inference.experiment_framer import angle_distance, track_angles

SCHEMA = "hare_follow_score/1"
PATIENCE = 20  # frames without the ball before the tracker asks for a search
ACCEPT = 0.3  # the score a find needs to be taken
GAP = 20


class Ball:
    """Where people marked the ball, and between two marks close together, where it must have been."""

    def __init__(self, marks: dict[int, list], tolerance: float):
        self.marks, self.frames = marks, sorted(marks)
        self.tolerance = tolerance

    def at(self, t: int):
        """``(xy, allowed distance)`` or None when the marks do not say."""
        if t in self.marks:
            return self.marks[t], self.tolerance
        i = bisect_right(self.frames, t)
        if not 0 < i < len(self.frames):
            return None
        a, b = self.frames[i - 1], self.frames[i]
        if b - a > GAP:
            return None
        w = (t - a) / (b - a)
        (ax, ay), (bx, by) = self.marks[a], self.marks[b]
        return [ax + w * (bx - ax), ay + w * (by - ay)], 2 * self.tolerance

    def score_in(self, t: int, finds):
        """The best score among finds on the ball, 0 when none is, None when unknown."""
        known = self.at(t)
        if known is None:
            return None
        xy, allowed = known
        return max((f[2] for f in finds if math.dist(f[:2], xy) <= allowed), default=0)


def last_on_ball(ball: Ball, forward: dict, t: int) -> int:
    """The last frame before ``t`` where the tracker was known to be on the ball, or -1."""
    for s in sorted((int(k) for k, v in forward.items() if v and int(k) < t))[::-1]:
        known = ball.at(s)
        if known and math.dist(forward[str(s)][:2], known[0]) <= known[1]:
            return s
    return -1


def cause(ball: Ball, forward: dict, scans: list[dict], t: int) -> dict:
    """Why the tracker is not on the ball at mark ``t``: the cause and the search it rests on."""
    since = last_on_ball(ball, forward, t)
    asked = [s for s in scans if since < s["frame"] <= t]
    if not asked:
        held = since >= 0 and t - since <= PATIENCE
        return {"cause": "let_go" if held else "not_asked", "on_ball": since}
    answered = [s for s in asked if s["search_mode"] != "deferred"]
    last = answered[-1] if answered else None
    refused_since = asked[-1]["search_mode"] == "deferred"
    if last is None or (refused_since and t - last["frame"] > PATIENCE):
        return {"cause": "refused", "on_ball": since, "search": asked[-1]["frame"]}
    found = ball.score_in(last["frame"], last["candidates"])
    if found is None:
        why = "cannot_tell"
    elif not found:
        local = last["search_mode"] == "local"
        why = "looked_elsewhere" if local else "not_found"
    else:
        why = "not_kept" if found >= ACCEPT else "too_weak"
    return {"cause": why, "on_ball": since, "search": last["frame"]}


def outcome(position, xy, size, tolerance: float) -> str:
    if not position or position[2] == "interp":
        return "none"
    if math.dist(position[:2], xy) <= tolerance:
        return "right"
    mark, found = track_angles([xy, position[:2]], *size)
    gross = angle_distance([mark], [found], True)[0, 0] >= GROSS_DEG
    return "wrong" if gross else "near"


def summarize(rows) -> dict:
    counts = Counter(r["outcome"] for r in rows)
    return {
        "marks": len(rows),
        **{k: counts[k] for k in ("right", "near", "wrong", "none")},
        "right_less_wrong": counts["right"] - counts["wrong"],
        "causes": dict(Counter(r["cause"] for r in rows if "cause" in r).most_common()),
    }


def score(work, game_dir, *, segment=None, tolerance=30.0) -> dict:
    work, gj = Path(work), read(Path(game_dir) / "game.json")
    if gj.get("video_rotation"):
        raise SystemExit("refused: rotated games are not supported")
    rows, receipt = load_marks(game_dir, gj), read(work / "cpu-receipt.json")
    if segment:
        first, gj = pick_segment(game_dir, gj, segment)
        rows = cut(rows, first, int(gj["segments"][0]["frames"]))
        if gj["filmed_sha256"] != receipt["source_sha256"]:
            raise SystemExit("refused: the film is of another segment")
    n = receipt["frame_count"]
    if n != sum(int(s["frames"]) for s in gj["segments"]):
        raise SystemExit("refused: the film and the game have different frame counts")
    track = read(work / "hare-track-evidence.json")
    if track["variant"] == "players_only":
        raise SystemExit("refused: this film did not follow the ball")
    size = (receipt["source_width"], receipt["source_height"])
    polygon = np.asarray(gj["field_polygon"], np.float32).reshape(-1, 2)
    marked = [r for r in rows if r["state"] == "ball"]
    ball = Ball({r["frame"]: r["source_xy"] for r in marked}, tolerance)
    scans = sorted(track["scans"], key=lambda s: s["frame"])
    for r in marked:
        t = r["frame"]
        r["field"] = edge_px(polygon, r["source_xy"]) >= 0
        r["position"] = track["final"].get(str(t))
        r["outcome"] = outcome(r["position"], r["source_xy"], size, tolerance)
        if r["outcome"] != "right":
            r.update(cause(ball, track["forward"], scans, t))
    unseen = [r for r in rows if r["state"] != "ball"]
    for r in unseen:
        r["position"] = track["final"].get(str(r["frame"]))
        guess = not r["position"] or r["position"][2] == "interp"
        r["outcome"] = "none" if guess else "false_position"
    return {
        "game_id": gj["game_id"],
        "segment": segment,
        "summary": {
            "source_sha256": receipt["source_sha256"],
            "search_policy": receipt["global_search_policy"],
            "frames": n,
            "frames_with_position": sum(
                bool(p) and p[2] != "interp" for p in track["final"].values()
            ),
            "searches": dict(Counter(s["search_mode"] for s in scans)),
            "search_seconds_per_frame": {
                "field": receipt.get("field_pass_seconds", 0.0) / n,
                "detector_b": (receipt["b_full_seconds"] + receipt["b_local_seconds"])
                / n,
            },
            "processing_seconds_per_frame": receipt["processing_seconds"] / n,
            "no_ball_seen": {
                "frames": len(unseen),
                "with_position": sum(r["outcome"] != "none" for r in unseen),
                "states": dict(Counter(r["state"] for r in unseen)),
            },
            "all": summarize(marked),
            "field": summarize([r for r in marked if r["field"]]),
        },
        "samples": marked + unseen,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--game-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--segment", help="the film shows only this camera segment")
    ap.add_argument("--tolerance", type=float, default=30)
    ap.add_argument("--require-clean", action="store_true")
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    version = run_version.capture(a)
    result = score(a.work, a.game_dir, segment=a.segment, tolerance=a.tolerance)
    if a.require_clean:
        run_version.check_unchanged(version)
    rule = {"tolerance": a.tolerance, "gap": GAP, "patience": PATIENCE}
    doc = {"schema": SCHEMA, "version": version, "rule": rule, **result}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(doc, indent=1, allow_nan=False))
    print(json.dumps(result["summary"], indent=1))


if __name__ == "__main__":
    main()
