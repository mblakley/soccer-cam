"""One shirt number, one place at a time.

A track is named by a vote over all its reads, so a long track that passed from one
player to another carries the first player's number while the player wearing it is
tracked elsewhere. Each named track is cut into stretches where it could have changed
hands (a gap, or a move faster than a player runs). Stretches claim numbers moment by
moment, those that show the number themselves first and the best shown first. Where a
track's number is already held it loses the number for that time, and a stretch whose
own reads show another of the team's numbers takes that one.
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


def one_holder(pieces, rules=HolderRules()):
    """The pieces, cut where needed so that no number is on two of a team at once.

    Every piece returned has ``held`` (its number or ``None``) and ``side`` (its team).
    A piece that loses nothing is returned as it was.
    """
    sides = [p.team() for p in pieces]
    named = [getattr(p, "known", None) or p.number() for p in pieces]
    worn = {(s, n) for s, n in zip(sides, named, strict=True) if n}
    cuts, claims = {}, []  # claims: (rank, -strength, piece, lo, hi, number)
    for k, piece in enumerate(pieces):
        number, side = named[k], sides[k]
        if not number:
            continue
        cuts[k] = stretches(piece, rules)
        shown = [proof(piece.reads[lo:hi], number) for lo, hi in cuts[k]]
        strength = sum(max(x, 0.0) for x in shown)
        for (lo, hi), own in zip(cuts[k], shown, strict=True):
            other = vote(piece.reads[lo:hi])
            if other and other not in number and (side, other) in worn:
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
            if (
                rank
                and not whole
                and piece.times[b - 1] - piece.times[a] < rules.short_s
            ):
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
    return out
