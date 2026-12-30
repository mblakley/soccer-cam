"""The joining steps of :mod:`tracking` for a whole game.

``tracking.join_pieces`` and ``tracking.splice_gaps`` compare every piece with every
other, again after each join, which is fine for a five-minute clip and far too slow for a
game. These give the same result while looking only at pairs that can be joined at all
(close in time, or carrying the same number) and re-checking only what a join changed.
The rules themselves are ``tracking``'s own ``join_cost``.
"""

import time
from bisect import bisect_left, bisect_right, insort
from collections import defaultdict
from heapq import heappop, heappush

import numpy as np

from training.player_tracks.numbers import vote
from training.player_tracks.tracking import (
    BLOCKED,
    LISTS,
    Piece,
    join_cost,
    numbers_worn,
    weak,
)

EDGE = 64  # boxes kept at each end of a brief: far more than any end rule reads
BUCKET = 5.0  # seconds


class Index:
    """Running totals over a piece, so that any stretch of it is summed at once."""

    def __init__(self, piece):
        self.piece = piece
        teams = piece.teams
        count = len(teams)
        strong = np.zeros((count + 1, 2))
        hint = np.zeros((count + 1, 2))
        for i, team in enumerate(teams):
            if team:
                side = "AB".index(team.lstrip("~"))
                if not weak(team):
                    strong[i + 1, side] = 1
                hint[i + 1, side] = 0.5 if weak(team) else 1.0
        self.strong, self.hint = strong.cumsum(0), hint.cumsum(0)
        seen = [(i, c) for i, c in enumerate(piece.colours) if c is not None]
        width = len(seen[0][1]) if seen else 1
        colour, has = np.zeros((count + 1, width)), np.zeros(count + 1, dtype=int)
        for i, c in seen:
            colour[i + 1], has[i + 1] = c, 1
        self.colour, self.has = colour.cumsum(0), has.cumsum()
        self.at = [i for i, r in enumerate(piece.reads) if r is not None]
        self.reads = [piece.reads[i] for i in self.at]
        self.names = list(dict.fromkeys(r[0] for r in self.reads))
        total = np.zeros((len(self.reads) + 1, len(self.names)))
        for k, read in enumerate(self.reads):
            total[k + 1, self.names.index(read[0])] = read[1]
        self.total = total.cumsum(0)


class Brief(Piece):
    """What joining needs to know of boxes ``lo:hi`` of an indexed piece."""

    def __init__(self, index, lo=0, hi=None, known=None):
        piece = index.piece
        hi = len(piece.frames) if hi is None else hi
        parts = (
            [slice(lo, hi)]
            if hi - lo <= 2 * EDGE
            else [slice(lo, lo + EDGE), slice(hi - EDGE, hi)]
        )
        lists = {
            name: [v for part in parts for v in getattr(piece, name)[part]]
            for name in ("frames", "times", "boxes", "keys")
        }
        self.first, self.last = bisect_left(index.at, lo), bisect_left(index.at, hi)
        super().__init__(**lists, reads=index.reads[self.first : self.last])
        self.index, self.lo, self.hi = index, lo, hi
        self.cache = {}
        if known is not None:
            self.known = known[0]

    def _kept(self, key, make):
        if key not in self.cache:
            self.cache[key] = make()
        return self.cache[key]

    def number(self, support=2.4):
        def make():
            total = self.index.total[self.last] - self.index.total[self.first]
            return vote(
                [(n, w) for n, w in zip(self.index.names, total, strict=True) if w > 0],
                support=support,
            )

        return self._kept(("number", support), make)

    def box_team(self):
        def make():
            votes = self.index.strong[self.hi] - self.index.strong[self.lo]
            if votes.sum() < 3:
                return None
            best = int(np.argmax(votes))
            return "AB"[best] if votes[best] >= 0.7 * votes.sum() else None

        return self._kept("team", make)

    def box_hint(self):
        def make():
            weight = self.index.hint[self.hi] - self.index.hint[self.lo]
            side = int(np.argmax(weight))
            sure = weight[side] >= 1.5 and weight[side] >= 0.7 * weight.sum()
            return "AB"[side] if sure else None

        return self._kept("hint", make)

    def colour(self, last=None):
        def make():
            lo = max(self.lo, self.hi - last) if last else self.lo
            count = self.index.has[self.hi] - self.index.has[lo]
            if count < 3:
                return None
            return (self.index.colour[self.hi] - self.index.colour[lo]) / count

        return self._kept(("colour", last), make)


def chain_ok(first, second):
    return second.times[0] > first.times[-1]


class Joiner:
    """The state of one run of :func:`join_pieces`."""

    def __init__(self, pieces, cfg, looks):
        self.pieces = sorted(pieces, key=lambda p: p.times[0])
        self.cfg, self.looks = cfg, looks
        self.briefs = [Brief(Index(p)) for p in self.pieces]
        self.roster, self.owners = numbers_worn(self.briefs, cfg)
        for b in self.briefs:
            b.known = self.named(b)
        self.starts = [p.times[0] for p in self.pieces]  # never changes: sorted
        self.ends = sorted((p.times[-1], i) for i, p in enumerate(self.pieces))
        self.alive = [True] * len(self.pieces)
        self.wearing = defaultdict(set)
        for i, b in enumerate(self.briefs):
            if b.known:
                self.wearing[b.known].add(i)
        # Possible joins, split by the sign of the cost: a same-number join (below
        # zero) is only disputed by the others, so it never needs to see its own kind.
        self.out = [defaultdict(dict), defaultdict(dict)]
        self.into = [defaultdict(dict), defaultdict(dict)]
        self.passing = {}
        self.heaps = [[], []]  # now, and long same-number gaps left for later

    def named(self, brief):
        cfg = self.cfg
        return brief.shirt(
            self.roster,
            cfg.lone_read,
            cfg.lone_clear,
            self.owners,
            cfg.shirt_overlap,
            cfg.lone_raw,
        )

    def targets(self, i):
        end = self.briefs[i].times[-1]
        early = end - self.cfg.shirt_overlap
        lo = bisect_left(self.starts, early)
        hi = bisect_right(self.starts, end + self.cfg.join_seconds + 1e-6)
        found = set(range(lo, hi))
        number = self.briefs[i].known
        if number:
            found.update(j for j in self.wearing[number] if self.starts[j] >= early)
        return [j for j in found if j != i and self.alive[j]]

    def sources(self, j):
        start = self.starts[j]
        lo = bisect_left(self.ends, (start - self.cfg.join_seconds - 1e-6, -1))
        hi = bisect_right(self.ends, (start + self.cfg.shirt_overlap, len(self.pieces)))
        found = {i for _, i in self.ends[lo:hi]}
        number = self.briefs[j].known
        if number:
            found.update(self.wearing[number])
        return [i for i in found if i != j and self.alive[i]]

    def add(self, i, j):
        cost = join_cost(self.briefs[i], self.briefs[j], self.cfg, self.looks)
        if cost < BLOCKED:
            sign = int(cost >= 0)
            self.out[sign][i][j] = self.into[sign][j][i] = float(cost)

    def forget(self, i):
        """Drop every entry from and to piece ``i``; returns them as ``(a, b, sign)``."""
        gone = []
        for sign in (0, 1):
            for j in self.out[sign].pop(i, {}):
                del self.into[sign][j][i]
                gone.append((i, j, sign))
            for k in self.into[sign].pop(i, {}):
                del self.out[sign][k][i]
                gone.append((k, i, sign))
        for a, b, _ in gone:
            self.passing.pop((a, b), None)
        return gone

    def cost_of(self, i, j):
        for sign in (0, 1):
            value = self.out[sign].get(i, {}).get(j)
            if value is not None:
                return value
        return None

    def clear(self, i, j, value):
        """Whether no rival of ``i -> j`` comes within the margin."""
        limit = value + self.cfg.join_margin
        a, b = self.briefs[i], self.briefs[j]
        for sign in (1, 0) if value >= 0 else (1,):
            for k, rival in self.out[sign].get(i, {}).items():
                if rival - value < self.cfg.join_margin and k != j:
                    if not chain_ok(b, self.briefs[k]):
                        return False
            for k, rival in self.into[sign].get(j, {}).items():
                if rival - value < self.cfg.join_margin and k != i:
                    if not chain_ok(self.briefs[k], a):
                        return False
        return BLOCKED >= limit

    def judge(self, i, j):
        value = self.cost_of(i, j)
        if value is None or value >= self.cfg.join_limit or not self.clear(i, j, value):
            self.passing.pop((i, j), None)
            return
        gap = self.briefs[j].times[0] - self.briefs[i].times[-1]
        later = int(
            bool(self.cfg.shirt_defer) and value < 0 and gap > self.cfg.shirt_defer
        )
        if self.passing.get((i, j)) != (value, later):
            self.passing[i, j] = (value, later)
            heappush(self.heaps[later], (value, i, j))

    def best(self, limit, deferring):
        found = None
        for later in (0,) if deferring else (0, 1):
            heap = self.heaps[later]
            while heap and self.passing.get(heap[0][1:]) != (heap[0][0], later):
                heappop(heap)
            if heap and (found is None or heap[0] < found):
                found = heap[0]
        return found if found and found[0] < limit else None

    def join(self, i, j):
        a, b = self.pieces[i], self.pieces[j]
        old = self.briefs[i]
        self.ends.pop(bisect_left(self.ends, (old.times[-1], i)))
        self.ends.pop(bisect_left(self.ends, (self.briefs[j].times[-1], j)))
        # Pieces cut at a crossing may overlap by a sample or two.
        keep = bisect_left(a.times, b.times[0])
        for name in LISTS:
            del getattr(a, name)[keep:]
            getattr(a, name).extend(getattr(b, name))
        self.alive[j] = False
        for k in (i, j):
            if self.briefs[k].known:
                self.wearing[self.briefs[k].known].discard(k)
        gone = self.forget(j) + self.forget(i)
        new = self.briefs[i] = Brief(Index(a))
        new.known = self.named(new)
        if new.known:
            self.wearing[new.known].add(i)
        insort(self.ends, (new.times[-1], i))
        for k in self.targets(i):
            self.add(i, k)
        for k in self.sources(i):
            self.add(k, i)
        for sign in (0, 1):
            gone += [(i, k, sign) for k in self.out[sign].get(i, {})]
            gone += [(k, i, sign) for k in self.into[sign].get(i, {})]
        # A changed rival at or above zero can change any verdict in its row or column;
        # one below zero only the verdicts on joins that are themselves not below zero.
        rows, cols = [set(), set()], [set(), set()]
        for x, y, sign in gone:
            rows[sign].add(x)
            cols[sign].add(y)
        dirty = set()
        for sign in (0, 1):
            dirty.update((i, k) for k in self.out[sign].get(i, {}))
            dirty.update((k, i) for k in self.into[sign].get(i, {}))
        for changed in (0, 1):
            for judged in (0, 1) if changed else (1,):
                for x in rows[changed]:
                    dirty.update((x, y) for y in self.out[judged].get(x, {}))
                for y in cols[changed]:
                    dirty.update((x, y) for x in self.into[judged].get(y, {}))
        for x, y in dirty:
            self.judge(x, y)

    def run(self):
        cfg = self.cfg
        began = time.time()
        for i in range(len(self.pieces)):
            for j in self.targets(i):
                self.add(i, j)
        for sign in (0, 1):
            for i, row in self.out[sign].items():
                for j in row:
                    self.judge(i, j)
        pairs = sum(len(r) for side in self.out for r in side.values())
        print(
            f"joining {len(self.pieces)} pieces, {pairs} possible pairs"
            f" ({time.time() - began:.0f} s)",
            flush=True,
        )
        joins = []
        steps = [x for x in (0.5, 0.8, 1.1, 1.4) if x < cfg.join_limit]
        phases = [True, False] if cfg.shirt_defer else [False]
        for limit, deferring in [
            (x, d) for d in phases for x in [*steps, cfg.join_limit]
        ]:
            while found := self.best(limit, deferring):
                value, i, j = found
                joins.append(
                    {
                        "from_frame": self.pieces[i].frames[-1],
                        "to_frame": self.pieces[j].frames[0],
                        "cost": round(value, 3),
                    }
                )
                self.join(i, j)
                if len(joins) % 500 == 0:
                    print(
                        f"{len(joins)} joins, {time.time() - began:.0f} s", flush=True
                    )
        out = []
        for piece, brief, alive in zip(
            self.pieces, self.briefs, self.alive, strict=True
        ):
            if alive:
                piece.known = brief.known
                out.append(piece)
        return out, joins


def join_pieces(pieces, cfg, looks=None):
    """:func:`tracking.join_pieces`, for thousands of pieces."""
    if cfg.roster_live or cfg.piece_kit_joins:
        raise ValueError("roster_live and piece_kit_joins work on single clips only")
    return Joiner(pieces, cfg, looks).run()


class Splicer:
    """The state of one run of :func:`splice_gaps`."""

    def __init__(self, pieces, cfg, looks):
        self.pieces, self.cfg, self.looks = list(pieces), cfg, looks
        self.known = [getattr(p, "known", None) for p in self.pieces]
        self.index = [Index(p) for p in self.pieces]
        self.briefs = [
            Brief(x, known=(k,)) for x, k in zip(self.index, self.known, strict=True)
        ]
        self.alive = [True] * len(self.pieces)
        # Splicing puts a piece inside a track, so no track's start or end moves.
        self.starts = sorted((p.times[0], i) for i, p in enumerate(self.pieces))
        self.ends = sorted((p.times[-1], i) for i, p in enumerate(self.pieces))
        self.wearing = defaultdict(set)
        self.present, self.near = defaultdict(set), defaultdict(set)
        for i, piece in enumerate(self.pieces):
            if self.known[i]:
                self.wearing[self.known[i]].add(i)
            else:
                for bucket in self.window(i):
                    self.near[bucket].add(i)
            self.occupy(i, piece.times)
        self.found, self.heap = {}, []
        self.involved = defaultdict(set)

    def window(self, p):
        times, reach = self.pieces[p].times, self.cfg.join_seconds
        return range(
            int((times[0] - reach) // BUCKET), int((times[-1] + reach) // BUCKET) + 1
        )

    def occupy(self, track, times):
        for bucket in {int(t // BUCKET) for t in times}:
            self.present[bucket].add(track)

    def between(self, table, lo, hi):
        a = bisect_left(table, (lo, -1))
        b = bisect_right(table, (hi, len(self.pieces)))
        return [i for _, i in table[a:b]]

    def cost(self, a, b):
        return join_cost(a, b, self.cfg, self.looks)

    def evaluate(self, p, t):
        """Whether piece ``p`` may go into a gap of track ``t``, and at what cost."""
        self.found.pop((p, t), None)
        piece, track = self.pieces[p], self.pieces[t]
        if p == t or not (self.alive[p] and self.alive[t]):
            return
        if len(track.frames) <= len(piece.frames):
            return
        times = track.times
        k = bisect_left(times, piece.times[0])
        if k == 0 or k == len(times) or times[k] <= piece.times[-1]:
            return
        cfg = self.cfg
        reach = cfg.join_seconds + 1e-6
        if piece.times[0] - times[k - 1] > reach and times[k] - piece.times[-1] > reach:
            return  # too far from both sides of the gap to join either
        mine = self.briefs[p]
        before = Brief(self.index[t], 0, k, known=(self.known[t],))
        after = Brief(self.index[t], k, len(times), known=(self.known[t],))
        into, out = self.cost(before, mine), self.cost(mine, after)
        limit = cfg.splice_limit or cfg.join_limit
        ends = [into < limit, out < limit]
        if not (any(ends) if cfg.splice_one_end else all(ends)):
            return
        start, end = before.times[-1], after.times[0]
        same = self.wearing.get(self.known[t], set()) if self.known[t] else set()
        skip = (p, t)
        # Rivals before the gap: others carrying on from it, others leading into the piece.
        on = set(self.between(self.starts, start, min(end, start + reach))) | same
        on = [
            o
            for o in on
            if o not in skip
            and start < self.pieces[o].times[0] < end
            and self.pieces[o].times[0] <= piece.times[-1]
        ]
        lead = self.between(self.ends, piece.times[0] - reach, piece.times[0])
        lead = [o for o in lead if o not in skip]
        # Rivals after it: others leading back into it, others carrying on from the piece.
        back = set(self.between(self.ends, max(start, end - reach), end)) | same
        back = [
            o
            for o in back
            if o not in skip
            and start < self.pieces[o].times[-1] < end
            and self.pieces[o].times[-1] >= piece.times[0]
        ]
        follow = self.between(self.starts, piece.times[-1], piece.times[-1] + reach)
        follow = [o for o in follow if o not in skip]
        for o in (*on, *lead, *back, *follow):
            if self.alive[o]:
                self.involved[o].add((p, t))

        def beaten(value, pairs):
            return any(self.cost(a, b) - value < cfg.join_margin for a, b in pairs)

        def pairs_in():
            for o in on:
                if self.alive[o]:
                    yield before, self.briefs[o]
            for o in lead:
                if self.alive[o]:
                    yield self.briefs[o], mine

        def pairs_out():
            for o in back:
                if self.alive[o]:
                    yield self.briefs[o], after
            for o in follow:
                if self.alive[o]:
                    yield mine, self.briefs[o]

        clear = [
            ends[0] and not beaten(into, pairs_in()),
            ends[1] and not beaten(out, pairs_out()),
        ]
        if cfg.splice_one_end:
            if not any(clear) or any(
                e and not c for e, c in zip(ends, clear, strict=True)
            ):
                return
            value = min(v for v, e in zip((into, out), ends, strict=True) if e)
        elif not all(clear):
            return
        else:
            value = into + out
        self.found[p, t] = (value, into, out)
        heappush(self.heap, (value, p, t))

    def candidates(self, t):
        near = set()
        for bucket in {int(x // BUCKET) for x in self.pieces[t].times}:
            near |= self.near.get(bucket, set())
        return {(p, t) for p in near}

    def splice(self, p, t):
        piece, track = self.pieces[p], self.pieces[t]
        order = np.argsort(list(track.times) + list(piece.times), kind="stable")
        for name in LISTS:
            both = getattr(track, name) + getattr(piece, name)
            setattr(track, name, [both[i] for i in order])
        self.alive[p] = False
        for bucket in self.window(p):
            self.near[bucket].discard(p)
        for bucket in {int(x // BUCKET) for x in piece.times}:
            self.present[bucket].discard(p)
        self.occupy(t, piece.times)
        self.index[t] = Index(track)
        self.briefs[t] = Brief(self.index[t], known=(self.known[t],))
        dirty = self.candidates(t) | self.involved.pop(t, set())
        dirty |= self.involved.pop(p, set())
        for pair in [k for k in self.found if p in k or t in k]:
            del self.found[pair]
        for q, u in dirty:
            self.evaluate(q, u)

    def run(self):
        began = time.time()
        for i, alive in enumerate(self.alive):
            if alive and not self.known[i]:
                tracks = set()
                for bucket in self.window(i):
                    tracks |= self.present.get(bucket, set())
                # A track spanning the whole window also has it inside one of its gaps.
                for t in tracks:
                    self.evaluate(i, t)
        joins = []
        while self.heap:
            value, p, t = heappop(self.heap)
            got = self.found.get((p, t))
            if got is None or got[0] != value:
                continue
            _, into, out = got
            piece = self.pieces[p]
            cost = min(into, out) if self.cfg.splice_one_end else into + out
            joins.append(
                {
                    "from_frame": piece.frames[0],
                    "to_frame": piece.frames[-1],
                    "cost": round(float(cost), 3),
                    "by": "splice",
                }
            )
            self.splice(p, t)
            if len(joins) % 100 == 0:
                print(f"{len(joins)} splices, {time.time() - began:.0f} s", flush=True)
        return [p for p, on in zip(self.pieces, self.alive, strict=True) if on], joins


def splice_gaps(pieces, cfg, looks=None):
    """:func:`tracking.splice_gaps`, for thousands of pieces."""
    return Splicer(pieces, cfg, looks).run()
