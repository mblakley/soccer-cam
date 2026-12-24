"""Scores FollowGame's output against ball positions set by a person.

python score_follow.py views.csv ball.csv [offset seconds]
ball.csv: seconds,x,y with x and y from 0 to 1 across the full picture. Prints one line of results.
"""

import bisect
import csv
import sys


def score(views, balls, offset=0.0):
    times = [v[0] for v in views]
    hits = []
    fixed = 0
    for t, x in sorted(balls):
        i = bisect.bisect_right(times, t - offset) - 1
        if i < 0 or t - offset - times[i] > 1:
            continue
        hits.append((t, views[i][1] <= x <= views[i][2]))
        fixed += 0.25 <= x <= 0.75
    if not hits:
        raise SystemExit("no ball position falls inside the video")
    # Longest stretch between two positions in view with only misses in between.
    longest = 0.0
    start = None
    for t, ok in hits:
        if ok:
            start = None
        else:
            start = t if start is None else start
            longest = max(longest, t - start)
    middles = [(a + b) / 2 for _, a, b in views]
    steps = [abs(b - a) for a, b in zip(middles, middles[1:], strict=False)]
    seconds = times[-1] - times[0]
    moves = [
        b - a for a, b in zip(middles, middles[1:], strict=False) if abs(b - a) > 1e-4
    ]
    turns = sum(1 for a, b in zip(moves, moves[1:], strict=False) if a * b < 0)
    per_second = [
        abs(middles[min(i + 4, len(middles) - 1)] - m) for i, m in enumerate(middles)
    ]
    return {
        "positions": len(hits),
        "in view": round(sum(ok for _, ok in hits) / len(hits), 3),
        "fixed view": round(fixed / len(hits), 3),
        "longest without ball, s": round(longest, 1),
        "moves per second, % of width": round(100 * sum(steps) / seconds, 2),
        "fastest second, % of width": round(100 * max(per_second), 1),
        "turns per minute": round(60 * turns / seconds, 1),
    }


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as f:
        view_rows = [
            (float(r["seconds"]), float(r["left"]), float(r["right"]))
            for r in csv.DictReader(f)
        ]
    with open(sys.argv[2], encoding="utf-8") as f:
        ball_rows = [(float(r["seconds"]), float(r["x"])) for r in csv.DictReader(f)]
    print(score(view_rows, ball_rows, float(sys.argv[3]) if len(sys.argv) > 3 else 0.0))
