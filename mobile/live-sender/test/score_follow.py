"""Scores FollowGame's output against ball positions set by a person.

python score_follow.py views.csv ball.csv [offset seconds]
ball.csv: seconds,x,y with x and y from 0 to 1 across the full picture. Prints one line of results.
"""

import bisect
import csv
import sys


def best_share(balls, speed=0.25, half=0.25, grid=200):
    """Most positions that any view could hold if it knew them all and moved at most `speed` widths a second."""
    lefts = [half + (1 - 2 * half) * i / grid for i in range(grid + 1)]
    best = [0] * (grid + 1)
    last = None
    for t, x in sorted(balls):
        if last is not None:
            reach = int(speed * (t - last) / (1 - 2 * half) * grid)
            best = [
                max(best[max(0, i - reach) : i + reach + 1]) for i in range(grid + 1)
            ]
        best = [b + (abs(x - m) <= half) for b, m in zip(best, lefts, strict=True)]
        last = t
    return max(best) / len(balls)


def spread(balls, gap=5.0):
    """Leaves out marks closer than `gap` seconds, so that one densely marked clip can't decide a game."""
    kept = []
    for t, x in sorted(balls):
        if not kept or t - kept[-1][0] >= gap:
            kept.append((t, x))
    return kept


def turns(middles, least=0.05):
    """How often the view goes back the other way by at least `least` of the width."""
    count = 0
    way = 0
    edge = middles[0]
    for m in middles:
        if way == 0:
            way = (m > edge + least) - (m < edge - least)
            edge = m if way else edge
        elif (m - edge) * way > 0:
            edge = m
        elif (edge - m) * way > least:
            way, edge, count = -way, m, count + 1
    return count


def score(views, balls, offset=0.0):
    times = [v[0] for v in views]
    hits = []
    used = []
    fixed = 0
    for t, x in sorted(balls):
        i = bisect.bisect_right(times, t - offset) - 1
        if i < 0 or t - offset - times[i] > 1:
            continue
        hits.append((t, views[i][1] <= x <= views[i][2]))
        used.append((t, x))
        fixed += 0.25 <= x <= 0.75
    if not hits:
        raise SystemExit("no ball position falls inside the video")
    # Longest run of misses. Where nobody marked the ball for over 30 s, nobody knows: a new run starts.
    longest = 0.0
    start = None
    last = 0.0
    for t, ok in hits:
        if ok:
            start = None
        else:
            start = t if start is None or t - last > 30 else start
            longest = max(longest, t - start)
        last = t
    middles = [(a + b) / 2 for _, a, b in views]
    steps = [abs(b - a) for a, b in zip(middles, middles[1:], strict=False)]
    seconds = times[-1] - times[0]
    per_second = [
        abs(middles[min(i + 4, len(middles) - 1)] - m) for i, m in enumerate(middles)
    ]
    return {
        "positions": len(hits),
        "in view": round(sum(ok for _, ok in hits) / len(hits), 3),
        "fixed view": round(fixed / len(hits), 3),
        "best at top speed": round(best_share(used), 3),
        "longest without ball, s": round(longest, 1),
        "moves per second, % of width": round(100 * sum(steps) / seconds, 2),
        "fastest second, % of width": round(100 * max(per_second), 1),
        "turns per minute": round(60 * turns(middles) / seconds, 1),
    }


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as f:
        view_rows = [
            (float(r["seconds"]), float(r["left"]), float(r["right"]))
            for r in csv.DictReader(f)
        ]
    with open(sys.argv[2], encoding="utf-8") as f:
        ball_rows = [(float(r["seconds"]), float(r["x"])) for r in csv.DictReader(f)]
    shift = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
    print("spread:", score(view_rows, spread(ball_rows), shift))
    print("   all:", score(view_rows, ball_rows, shift))
