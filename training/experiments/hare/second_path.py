"""How close the chooser was: for every find, what the best whole-game path through it costs more than the path the product chose.

The costs are the product's own. ``watched`` runs a product checkout's ``track_ball`` and takes its emissions, angles and sizes out of
it, so only the cost of a step is written again here, and ``as_the_product`` must give the product's own table back, find for find.

The product starts afresh ("restart") only from the best end so far, and charges the distance from there. That is a short cut: the cheapest
path may start afresh from another find. ``solve`` looks at every find as a start, so its best path can cost a little less than the
product's; it is never dearer. What a find costs is told against the product's path.

``through`` gives the path itself, and ``branch`` where it leaves the chosen one and where it comes back.
"""

from dataclasses import dataclass, field

import numpy as np

FULL_TURN_DEG = 180.0  # no two places are further apart


@dataclass
class Chain:
    """One game as the chooser sees it: at every look its finds' angles, sizes, scores and own costs."""

    times: np.ndarray
    angles: list
    scores: list
    emit: list
    scale: list
    reach: int  # looks a step between linked finds may span
    miss: float
    restart: float
    per_deg: float
    speed: float
    speed_sigma: float
    pos_sigma: float
    far: int = 0  # looks after which a fresh start is never charged for its distance
    rays: list = field(default_factory=list)

    def __post_init__(self) -> None:
        for a in self.angles:
            y, p = np.radians(a[:, 0]), np.radians(a[:, 1])
            self.rays.append(np.column_stack([np.cos(p) * np.sin(y), np.sin(p), np.cos(p) * np.cos(y)]))  # fmt: skip
        least = min((float(s.min()) for s in self.scale if len(s)), default=1.0)
        step = float(np.min(np.diff(self.times))) if len(self.times) > 1 else 1.0
        self.far = int(np.ceil(FULL_TURN_DEG / (self.speed * least * step))) + 1

    def apart(self, k: int, before: int) -> np.ndarray:
        return np.degrees(np.arccos(np.clip(self.rays[k] @ self.rays[before].T, -1.0, 1.0)))  # fmt: skip


def watched(track_ball):
    """``track_ball`` wrapped: called as before, it also returns what it had worked out, by the names of its own variables."""
    import sys  # noqa: PLC0415

    def run(*a, **k):
        kept: dict = {}

        def look(frame, event, _):
            if event == "return" and frame.f_code is track_ball.__code__:
                kept.update(frame.f_locals)

        old = sys.getprofile()
        sys.setprofile(look)
        try:
            out = track_ball(*a, **k)
        finally:
            sys.setprofile(old)
        return out, kept

    return run


def chain(kept: dict) -> Chain:
    """The product's variables as a :class:`Chain`. Refused if it did not choose by angles with the size of the ball."""
    cfg = kept["cfg"]
    if not (kept["use_angular"] and kept["gc"] and cfg.angular_scale_gaps_by_size and cfg.restart_deg_cost > 0):  # fmt: skip
        raise SystemExit("refused: the product chose by other costs")
    return Chain(
        np.asarray(kept["times"], float), kept["pts"], [np.asarray(r)[:, 2] if len(r) else np.zeros(0) for r in kept["rows"]],
        kept["emit"], kept["angular_scales"], kept["K"], cfg.miss_cost, cfg.restart_cost, cfg.restart_deg_cost,
        kept["max_speed"], kept["speed_sigma"], kept["pos_sigma"],
    )  # fmt: skip


def steps(c: Chain) -> tuple[list[dict], list[dict]]:
    """``links[k][before]`` and ``fresh[k][before]``: the cost of a step to every find of look k (rows) from every find of ``before``
    (columns), with the looks missed on the way, without the find's own cost."""
    n = len(c.times)
    links: list[dict] = [{} for _ in range(n)]
    fresh: list[dict] = [{} for _ in range(n)]
    support = [np.zeros(len(e), int) for e in c.emit]
    for k in range(n):
        if not len(c.emit[k]):
            continue
        for b in range(max(0, k - c.far), k):
            if not len(c.emit[b]):
                continue
            d, dt, missed = c.apart(k, b), c.times[k] - c.times[b], c.miss * (k - b - 1)  # fmt: skip
            size = np.maximum(c.scale[k][:, None], c.scale[b][None, :])
            fresh[k][b] = missed + c.restart + c.per_deg * np.maximum(0.0, d - c.speed * size * dt)  # fmt: skip
            if b < k - c.reach:
                continue
            travel = dt * size if k - b > 1 else dt * np.ones_like(size)
            cost = 0.5 * (d / (c.speed_sigma * travel + c.pos_sigma)) ** 2
            cost[d > c.speed * travel + c.pos_sigma] = np.inf
            near = d <= 2 * c.pos_sigma
            if k - b > 1:
                cost[~near & (support[b][None, :] >= 2)] = np.inf
            support[b] += np.any(near & (c.scores[k][:, None] >= 0.30), axis=0)
            links[k][b] = missed + cost
    return links, fresh


def as_the_product(c: Chain, links: list[dict]) -> list[np.ndarray]:
    """The table of ``track_ball``: the cost of the best path that ends at each find, fresh starts from the best end so far only."""
    table: list[np.ndarray] = []
    low, at = np.inf, None
    for k, own in enumerate(c.emit):
        if not len(own):
            table.append(np.zeros(0))
            continue
        cost = np.full(len(own), c.miss * k)
        if at is not None:
            b, j = at
            again = low + c.miss * (k - 1) + c.restart
            size = np.maximum(c.scale[k], c.scale[b][j])
            over = np.maximum(0.0, c.apart(k, b)[:, j] - c.speed * size * (c.times[k] - c.times[b]))  # fmt: skip
            cost = np.minimum(cost, again + c.per_deg * over)
        for b, e in links[k].items():
            cost = np.minimum(cost, (table[b][None, :] + e).min(1))
        table.append(cost + own)
        if np.isfinite(table[k]).any() and table[k].min() - c.miss * k < low:
            low, at = table[k].min() - c.miss * k, (k, int(table[k].argmin()))
    return table


@dataclass
class Solved:
    """``total[k][i]``: the best whole path through find i of look k. ``missed[k]``: the best that takes none at look k."""

    chain: Chain
    total: list
    missed: np.ndarray
    best: float
    back: list  # [k][i] = (look, find, linked) before it, or None at the start
    on: list  # [k][i] = the same after it, or None at the end
    over: list  # [k] = (step before, step after) of the best path that misses look k, as nodes or None


def solve(c: Chain, links: list[dict], fresh: list[dict]) -> Solved:
    n, m = len(c.times), c.miss
    size = [len(e) for e in c.emit]
    ahead = [np.zeros(s) for s in size]
    back: list = [[None] * s for s in size]
    pre = np.full(n + 1, np.inf)  # best end before look k, freed of its looks missed
    pre_at: list = [None] * (n + 1)
    for k in range(n):
        if size[k]:
            cost, come = np.full(size[k], m * k), [None] * size[k]
            old = k - c.far
            if old > 0 and pre[old] < np.inf:  # any find before look ``old``
                v = pre[old] + m * (k - 1) + c.restart
                come = [(*pre_at[old], False) if v < x else y for x, y in zip(cost, come, strict=True)]  # fmt: skip
                cost = np.minimum(cost, v)
            for kind, linked in ((links, True), (fresh, False)):
                for b, e in kind[k].items():
                    t = ahead[b][None, :] + e
                    j = t.argmin(1)
                    v = t[np.arange(size[k]), j]
                    for i in np.flatnonzero(v < cost):
                        come[i] = (b, int(j[i]), linked)
                    cost = np.minimum(cost, v)
            ahead[k], back[k] = cost + c.emit[k], come
        pre[k + 1], pre_at[k + 1] = pre[k], pre_at[k]
        if size[k] and ahead[k].min() - m * k < pre[k]:
            pre[k + 1], pre_at[k + 1] = ahead[k].min() - m * k, (k, int(ahead[k].argmin()))  # fmt: skip
    rest = [np.zeros(s) for s in size]
    on: list = [[None] * s for s in size]
    post = np.full(
        n + 2, np.inf
    )  # best go-on from look k or later, with the looks up to it
    post_at: list = [None] * (n + 2)
    later: list[list] = [[] for _ in range(n)]
    for k in range(n):
        for kind, linked in ((links, True), (fresh, False)):
            for b, e in kind[k].items():
                later[b].append((k, e, linked))
    for k in range(n - 1, -1, -1):
        if size[k]:
            cost, go = np.full(size[k], m * (n - 1 - k)), [None] * size[k]
            old = k + c.far + 1
            if old < n and post[old] < np.inf:
                v = post[old] - m * (k + 1) + c.restart
                go = [(*post_at[old], False) if v < x else y for x, y in zip(cost, go, strict=True)]  # fmt: skip
                cost = np.minimum(cost, v)
            for a, e, linked in later[k]:
                t = e + (c.emit[a] + rest[a])[:, None]
                i = t.argmin(0)
                v = t[i, np.arange(size[k])]
                for j in np.flatnonzero(v < cost):
                    go[j] = (a, int(i[j]), linked)
                cost = np.minimum(cost, v)
            rest[k], on[k] = cost, go
        post[k], post_at[k] = post[k + 1], post_at[k + 1]
        if size[k]:
            v = c.emit[k] + rest[k] + m * k
            if v.min() < post[k]:
                post[k], post_at[k] = v.min(), (k, int(v.argmin()))
    total = [a + r for a, r in zip(ahead, rest, strict=True)]
    missed, over = _missed(c, links, fresh, ahead, rest, pre, pre_at, post, post_at)
    ends = [t.min() for t in total if len(t)]
    return Solved(c, total, missed, min([m * n, *ends]), back, on, over)


def _missed(c, links, fresh, ahead, rest, pre, pre_at, post, post_at):
    n, m = len(c.times), c.miss
    cost, over = np.full(n, m * n), [(None, None)] * n
    for k in range(
        n
    ):  # the first find after look k, the last one before it, or none at all
        for v, step in (
            (post[k + 1], (None, post_at[k + 1])),
            (pre[k] + m * (n - 1), (pre_at[k], None)),
        ):
            if v < cost[k]:
                cost[k], over[k] = v, step
    for a in range(n):
        for kind, linked in ((links, True), (fresh, False)):
            for b, e in kind[a].items():
                if a - b < 2:
                    continue
                t = ahead[b][None, :] + e + (c.emit[a] + rest[a])[:, None]
                v = t.min()
                if (v < cost[b + 1 : a]).any():
                    i, j = np.unravel_index(int(t.argmin()), t.shape)
                    for k in range(b + 1, a):
                        if v < cost[k]:
                            cost[k], over[k] = v, ((b, int(j)), (a, int(i), linked))
    # steps longer than ``far``: a fresh start that is not charged for its distance
    first = np.array([(c.emit[a] + rest[a]).min() + m * (a - 1) + c.restart if len(c.emit[a]) else np.inf for a in range(n)])  # fmt: skip
    for k in range(n):
        after = np.arange(k + 1, n)
        if not len(after):
            continue
        before = np.clip(np.minimum(k, after - c.far), 0, None)  # finds of looks < this
        v = first[after] + pre[before]
        if len(v) and v.min() < cost[k]:
            w = int(v.argmin())
            a = int(after[w])
            cost[k] = v[w]
            over[k] = pre_at[before[w]], (a, int((c.emit[a] + rest[a]).argmin()), False)  # fmt: skip
    return cost, over


def through(s: Solved, k: int, i: int | None) -> tuple[np.ndarray, np.ndarray]:
    """The best path through find ``i`` of look ``k`` (None: through no find there), as ``track_ball`` gives a path: the find of every
    look or -1, and whether it is linked to the one before."""
    n = len(s.chain.times)
    choice, linked = np.full(n, -1), np.zeros(n, bool)
    before, after = ((k, i), (k, i)) if i is not None else s.over[k]
    if before is not None:
        a, j = before[:2]
        while True:
            choice[a] = j
            come = s.back[a][j]
            linked[a] = bool(come and come[2])
            if come is None:
                break
            a, j = come[:2]
    if after is not None:
        a, j = after[:2]
        if i is None:
            choice[a], linked[a] = j, bool(before is not None and len(after) > 2 and after[2])  # fmt: skip
        while (go := s.on[a][j]) is not None:
            a, j = go[:2]
            choice[a], linked[a] = j, go[2]
    return choice, linked


def price(c: Chain, links, choice, linked) -> float:
    """What a path costs, added up step by step."""
    at = np.flatnonzero(np.asarray(choice) >= 0)
    if not len(at):
        return c.miss * len(c.times)
    cost = c.miss * at[0] + c.miss * (len(c.times) - 1 - at[-1])
    for n, k in enumerate(at):
        cost += c.emit[k][choice[k]]
        if not n:
            continue
        b = at[n - 1]
        if linked[k]:
            cost += links[k][b][choice[k], choice[b]]
            continue
        d = c.apart(k, b)[choice[k], choice[b]]
        size = max(c.scale[k][choice[k]], c.scale[b][choice[b]])
        cost += c.miss * (k - b - 1) + c.restart + c.per_deg * max(0.0, d - c.speed * size * (c.times[k] - c.times[b]))  # fmt: skip
    return float(cost)


def branch(chosen, other, k: int) -> tuple[int, int]:
    """The looks at which ``other`` leaves ``chosen`` before look ``k`` and is back on it after: the last and the first look at which both
    take the same find, or -1 and the number of looks."""
    both = np.flatnonzero((np.asarray(chosen) == other) & (np.asarray(chosen) >= 0))
    before, after = both[both < k], both[both > k]
    return (int(before[-1]) if len(before) else -1, int(after[0]) if len(after) else len(chosen))  # fmt: skip


def rivals(finds, cost, place, wide: float, widths, apart: float = 3.0) -> list[int]:
    """The finds of a look that are other objects than ``place`` (None: no place), the cheapest first and one for each object: further than
    ``apart`` ball widths from the place, and from every cheaper one taken. ``wide``: the width at ``place``; ``widths``: at each find."""
    out: list[int] = []
    for i in np.argsort(cost, kind="stable"):
        if not np.isfinite(cost[i]):
            continue
        if place is not None and np.hypot(*(finds[i, :2] - place)) <= apart * wide:
            continue
        if all(np.hypot(*(finds[i, :2] - finds[j, :2])) > apart * widths[j] for j in out):  # fmt: skip
            out.append(int(i))
    return out
