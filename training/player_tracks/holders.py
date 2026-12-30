"""One shirt number, one place at a time.

A track is named by a vote over all its reads, so a long track that passed from one
player to another carries the first player's number while the player wearing it is
tracked elsewhere. tracked elsewhere. Each named track is cut into stretches where it could have changed
hands (a gap, or a move faster than a player runs). Stretches claim numbers moment by
moment, those that show the number themselves first and the best shown first. Where a
track's number is already held it loses the number for that time, and a stretch whose
own reads show another of the team's numbers takes that one.

With ``HolderRules.sure`` set, a track no vote names is named by one clear read (sure, from a box nobody else overlaps,
of a number the team is voted to wear) if all its clear reads agree; such names are
claimed last. Pieces too short to stand alone are then joined to the one neighbour of
their team they run on from or into.
"""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from training.player_tracks.numbers import vote
from training.player_tracks.tracking import LISTS, Piece


@dataclass(frozen=True)
class HolderRules:
    gap_s: float = 1.0  # unseen this long, a track may come back as someone else
    speed: float = 9.0  # m/s
    noise_metres: float = 3.0  # far-side foot points jitter by metres
    short_s: float = 1.0  # a shorter remnant of a contested stretch is not named
    # Reader's confidence of a read that alone names a track no vote names. Off: on a
    # whole game such names were wrong far more often than voted ones when checked by eye.
    sure: float = 0.0
    # ...from a box this tall: far off, shirts and spectators' clothes pass for numbers
    sure_px: float = 70.0
    sliver_s: float = 2.0  # a shorter piece is joined to a neighbour (0: off)


def stretches(piece, rules=HolderRules()):
    """``[(lo, hi)]`` of the piece's samples with no gap or jump inside."""
    cuts = [0]
    for i in range(1, len(piece.frames)):
        dt = piece.times[i] - piece.times[i - 1]
        here, before = piece.spots[i], piece.spots[i - 1]
        jumped = (
            here is not None
            and before is not None
            and np.linalg.norm(np.subtract(here, before))
            > rules.speed * dt + rules.noise_metres
        )
        if dt > rules.gap_s or jumped:
            cuts.append(i)
    return list(zip(cuts, [*cuts[1:], len(piece.frames)], strict=True))


def proof(reads, number):
    """Weight the reads give ``number``, less its best rival's."""
    total = defaultdict(float)
    for read in reads:
        if read is not None:
            total[read[0]] += read[1]
    # "4" read from a half hidden "47" is no rival to it.
    rival = max((w for n, w in total.items() if n not in number), default=0.0)
    return total.get(number, 0.0) - rival


def lone_number(piece, worn, rules=HolderRules()):
    """The number of the piece's clear reads if they all agree, else ``None``.

    Clear: sure, from a tall enough box no other player overlaps, and a number the piece's team is
    voted to wear (``worn``). "1" is left out: stripes and creases read as it.
    """
    seen = {
        r[0]
        for r, box in zip(piece.reads, piece.boxes, strict=True)
        if r is not None
        and box[3] - box[1] >= rules.sure_px
        and len(r) > 3
        and not r[2]
        and rules.sure
        and r[3] >= rules.sure
        and r[0] != "1"
        and r[0] in worn
    }
    if len(seen) != 1:
        return None
    number = seen.pop()
    # The weaker reads may not outweigh it, as they do when "80" was once read "8".
    return number if proof(piece.reads, number) > 0 else None


def one_holder(pieces, rules=HolderRules()):
    """The pieces, cut where needed so that no number is on two of a team at once.

    Every piece returned has ``held`` (its number or ``None``) and ``side`` (its team).
    A piece that loses nothing is returned as it was.
    """
    sides = [p.team() for p in pieces]
    named = [getattr(p, "known", None) or p.number() for p in pieces]
    worn = defaultdict(set)
    for side, number in zip(sides, named, strict=True):
        if number:
            worn[side].add(number)
    cuts, claims = {}, []  # claims: (rank, -strength, piece, lo, hi, number)
    for k, piece in enumerate(pieces):
        number, side = named[k], sides[k]
        if not number:
            number = lone_number(piece, worn[side], rules)
            if number:
                cuts[k] = stretches(piece, rules)
                sure = max(r[3] for r in piece.reads if r and r[0] == number)
                claims += [(2, -sure, k, lo, hi, number) for lo, hi in cuts[k]]
            continue
        cuts[k] = stretches(piece, rules)
        shown = [proof(piece.reads[lo:hi], number) for lo, hi in cuts[k]]
        strength = sum(max(x, 0.0) for x in shown)
        for (lo, hi), own in zip(cuts[k], shown, strict=True):
            other = vote(piece.reads[lo:hi])
            if other and other not in number and other in worn[side]:
                claims.append((0, -proof(piece.reads[lo:hi], other), k, lo, hi, other))
            elif own > 0:
                claims.append((0, -own, k, lo, hi, number))
            else:
                claims.append((1, -strength, k, lo, hi, number))
    taken = defaultdict(set)  # (team, number) -> frames held
    held = {k: [None] * len(pieces[k].frames) for k in cuts}
    for rank, _, k, lo, hi, number in sorted(claims):
        piece, mine = pieces[k], taken[sides[k], number]
        free = np.array([f not in mine for f in piece.frames[lo:hi]])
        edges = np.flatnonzero(np.diff(np.r_[False, free, False].astype(int)))
        for a, b in zip(edges[::2] + lo, edges[1::2] + lo, strict=True):
            whole = a == lo and b == hi
            if not whole and piece.times[b - 1] - piece.times[a] < rules.short_s:
                continue
            held[k][a:b] = [number] * (b - a)
            mine.update(piece.frames[a:b])
    out = []
    for k, piece in enumerate(pieces):
        names = held.get(k, [None] * len(piece.frames))
        turns = [i for i in range(1, len(names)) if names[i] != names[i - 1]]
        if not turns:
            piece.held, piece.side = names[0] if names else None, sides[k]
            out.append(piece)
            continue
        for lo, hi in zip([0, *turns], [*turns, len(names)], strict=True):
            part = Piece(
                **{name: getattr(piece, name)[lo:hi] for name in LISTS},
                ground=piece.ground,
                judge=piece.judge,
            )
            part.held, part.side = names[lo], sides[k]
            out.append(part)
    return join_slivers(out, rules)


def _seconds(piece):
    return piece.times[-1] - piece.times[0]


def _reach(early, late, rules):
    """Share of a running player's reach between one piece's end and the next's start."""
    gap = late.times[0] - early.times[-1]
    here, there = early.spots[-1], late.spots[0]
    if not 0 < gap <= rules.gap_s or here is None or there is None:
        return np.inf
    away = np.linalg.norm(np.subtract(there, here))
    return float(away / (rules.speed * gap + rules.noise_metres))


def join_slivers(pieces, rules=HolderRules()):
    """Each piece shorter than ``sliver_s`` joined to the neighbour it runs into or on from.

    Only a neighbour of the same team, clearly nearer than any other, takes it; the
    sliver then carries that neighbour's number, unless the number is held elsewhere
    during it.
    """
    alive = dict(enumerate(pieces))
    held = defaultdict(set)
    for p in pieces:
        if p.held:
            held[p.side, p.held].update(p.frames)
    ends = defaultdict(list)  # (team, end or start second) -> pieces
    for i, p in alive.items():
        ends[p.side, int(p.times[0]), 0].append(i)
        ends[p.side, int(p.times[-1]), 1].append(i)
    short = [i for i, p in alive.items() if p.side and _seconds(p) < rules.sliver_s]
    for i in sorted(short, key=lambda i: pieces[i].times[0]):
        piece = alive.get(i)
        if piece is None or _seconds(piece) >= rules.sliver_s:
            continue
        span = int(rules.gap_s) + 1
        found = []
        for side, moment in ((1, int(piece.times[0])), (0, int(piece.times[-1]))):
            for offset in range(-span, span + 1):
                for j in ends.get((piece.side, moment + offset, side), []):
                    other = alive.get(j)
                    if other is None or j == i:
                        continue
                    early, late = (other, piece) if side else (piece, other)
                    miss = _reach(early, late, rules)
                    if miss <= 1:
                        found.append((miss, j, side))
        found.sort()
        if not found or (len(found) > 1 and found[1][0] < 2 * found[0][0]):
            continue
        _, j, before = found[0]
        other = alive[j]
        number = other.held
        if number != piece.held:
            if number and held[piece.side, number].intersection(piece.frames):
                continue
            if piece.held:
                held[piece.side, piece.held].difference_update(piece.frames)
            if number:
                held[piece.side, number].update(piece.frames)
        early, late = (other, piece) if before else (piece, other)
        joined = Piece(
            **{name: getattr(early, name) + getattr(late, name) for name in LISTS},
            ground=other.ground,
            judge=other.judge,
        )
        joined.held, joined.side = number, piece.side
        del alive[i]
        alive[j] = joined
        ends[joined.side, int(joined.times[0]), 0].append(j)
        ends[joined.side, int(joined.times[-1]), 1].append(j)
    return list(alive.values())
