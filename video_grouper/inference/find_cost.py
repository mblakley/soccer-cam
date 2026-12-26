"""One graded cost for every ball find of a game: how unlikely is it that this is the match ball?

The tracker (``experiment_framer.track_ball``) pays a cost for each find it takes and a fixed cost for a look without one. The cost
here is a weighted sum of signs. Besides the detector's score they say where the find is against the field outline and the players, how
long the thing stays in its place, and where it comes from and goes to: finds are linked from look to look into runs, and a ball that
went over a line has a run that was on the field, while a spare ball beside the field has none. The whole game is known before a path is
chosen, so a run may look ahead as well as back.
"""

from collections import deque

import numpy as np

SIGNS = (
    "score",  # -log of the detector's score
    "outside",  # 1 beyond the outline
    "metres_out",  # how far beyond it, by the ball's size there, up to 10
    "away_inside",  # on the field: how far from the players, 1 at the limits of the play zone, up to 2
    "away_outside",  # beyond the outline: the same
    "came",  # beyond the outline, and its run was on the field before
    "returns",  # beyond the outline, and its run is on the field afterwards
    "still_inside",  # on the field: how long it stays within STILL_PX, log scale, 1 at 10 s
    "still_outside",  # beyond the outline: the same
    "lasts",  # how long its run is, log scale, 1 at 10 s
    "moves",  # how far its run gets from its first place, log scale, 1 at 20 m
)
MOST = 9.0  # what a find can cost at most
OUT_M, AWAY, LONG_S, FAR_M = 10.0, 2.0, 10.0, 20.0
STILL_PX = 24.0
GAP_S, SLACK_M = 0.6, 1.5
BALL_M = 0.22


def link_runs(times, places, metre_px, limit_m_s: float) -> list[np.ndarray]:
    """For every look the number of the run each of its finds belongs to.

    Finds are linked one to one, first the pair that lies nearest to where the thing would be if it went on as before. A
    link bridges at most ``GAP_S`` and is at most ``SLACK_M`` and ``limit_m_s`` metres a second long, by the ball's size there."""
    live: deque = deque()  # [number, time, place, px a metre, speed in px a second]
    out, made = [], 0
    for k, xy in enumerate(places):
        t = float(times[k])
        live = deque(r for r in live if t - r[1] <= GAP_S + 1e-6)
        names = np.full(len(xy), -1, dtype=np.int64)
        pairs = []
        for i, r in enumerate(live):
            if not len(xy):
                break
            dt = t - r[1]
            px = (r[3] + metre_px[k]) / 2
            away = np.hypot(*(xy - r[2]).T)
            miss = np.hypot(*(xy - r[2] - r[4] * dt).T) / px
            for j in np.flatnonzero(away <= (SLACK_M + limit_m_s * dt) * px):
                pairs.append((float(miss[j]), i, int(j)))
        used = set()
        for _, i, m in sorted(pairs):
            if i in used or names[m] >= 0:
                continue
            used.add(i)
            r = live[i]
            names[m] = r[0]
            r[4] = (xy[m] - r[2]) / (t - r[1])
            r[1], r[2], r[3] = t, xy[m], metre_px[k][m]
        for j in np.flatnonzero(names < 0):
            names[j] = made
            live.append([made, t, xy[j], metre_px[k][j], np.zeros(2)])
            made += 1
        out.append(names)
    return out


def _log_share(value: float, full: float) -> float:
    return float(np.log1p(min(value, full)) / np.log1p(full))


def run_signs(times, places, metre_px, inside, runs) -> list[np.ndarray]:
    """For every find ``came, returns, stays, lasts, moves`` of its run; ``stays`` is not yet split by the outline."""
    members: dict[int, list[tuple[int, int]]] = {}
    for k, names in enumerate(runs):
        for j, name in enumerate(names):
            members.setdefault(int(name), []).append((k, j))
    out = [np.zeros((len(xy), 5)) for xy in places]
    for run in members.values():
        t = np.array([times[k] for k, _ in run], dtype=float)
        xy = np.array([places[k][j] for k, j in run], dtype=float)
        on = np.array([inside[k][j] for k, j in run], dtype=bool)
        lasts = _log_share(t[-1] - t[0], LONG_S)
        k0, j0 = run[0]
        moves = _log_share(np.hypot(*(xy - xy[0]).T).max() / metre_px[k0][j0], FAR_M)
        before = np.r_[False, np.logical_or.accumulate(on)[:-1]]
        after = np.r_[np.logical_or.accumulate(on[::-1])[::-1][1:], False]
        for n, (look, find) in enumerate(run):
            a = b = n
            while a > 0 and t[n] - t[a] < LONG_S and np.hypot(*(xy[a - 1] - xy[n])) <= STILL_PX:  # fmt: skip
                a -= 1
            while b < len(run) - 1 and t[b] - t[n] < LONG_S and np.hypot(*(xy[b + 1] - xy[n])) <= STILL_PX:  # fmt: skip
                b += 1
            stays = _log_share(t[b] - t[a], LONG_S)
            out[look][find] = before[n], after[n], stays, lasts, moves
    return out


def find_signs(times, rows, metre_px, metres_out, away, limit_m_s: float) -> list:
    """For every look an array with one row a find and one column for each of ``SIGNS``.

    ``rows`` hold x, y and score in source pixels, ``metre_px`` the pixels of a metre at each find, ``metres_out`` how
    far it lies beyond the outline (below zero within it) and ``away`` how far from the players, 1 at the limits."""
    places = [np.asarray(r, dtype=float).reshape(-1, 3)[:, :2] for r in rows]
    inside = [m <= 0 for m in metres_out]
    runs = link_runs(times, places, metre_px, limit_m_s)
    of_run = run_signs(times, places, metre_px, inside, runs)
    out = []
    for k, r in enumerate(rows):
        r = np.asarray(r, dtype=float).reshape(-1, 3)
        beyond = (~inside[k]).astype(float)
        far = np.clip(away[k], 0.0, AWAY)
        came, returns, stays, lasts, moves = of_run[k].T
        columns = {
            "score": -np.log(np.clip(r[:, 2], 1e-3, 1.0)),
            "outside": beyond,
            "metres_out": np.clip(metres_out[k], 0.0, OUT_M),
            "away_inside": far * (1 - beyond),
            "away_outside": far * beyond,
            "came": came * beyond,
            "returns": returns * beyond,
            "still_inside": stays * (1 - beyond),
            "still_outside": stays * beyond,
            "lasts": lasts,
            "moves": moves,
        }
        out.append(np.column_stack([columns[s] for s in SIGNS]))
    return out


def find_costs(signs: list, weights) -> list[np.ndarray]:
    """The cost of every find, one weight for each of ``SIGNS``."""
    w = np.asarray(weights, dtype=float)
    if w.shape != (len(SIGNS),) or not np.isfinite(w).all():
        raise ValueError(f"find_weights needs {len(SIGNS)} numbers")
    return [np.clip(s @ w, 0.0, MOST) for s in signs]
