"""Short-range tracking, then whole-clip joining of the pieces.

Distances are measured in body heights, so one set of limits works for near and far
players. A wrong join is treated as worse than a gap: where two continuations look
about equally good, the track is left broken.
"""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from training.player_tracks.looks import look_gap
from training.player_tracks.numbers import vote

BLOCKED = 1e6
JOIN_BOXES = 15  # boxes at a piece end used to judge its size when joining
LISTS = ("frames", "times", "boxes", "teams", "inside", "colours", "reads")


@dataclass(frozen=True)
class Settings:
    strong: float = 0.30  # score needed to start a track
    gate: float = 0.35  # allowed miss, body heights, with no time elapsed
    gate_per_second: float = 2.0  # extra allowance per second since last seen
    max_gate: float = 1.2
    size_change: float = 0.35  # allowed |log height ratio|
    lost_seconds: float = 1.5
    colour_weight: float = 0.25
    colour_limit: float = 0.75  # shirts this different are different people
    edge_margin: float = 0.35  # body heights outside the field still kept
    join_seconds: float = 6.0
    join_gate: float = 0.8
    join_per_second: float = 1.6
    join_max: float = 4.0
    join_margin: float = 0.35
    min_seconds: float = 1.0
    blip_seconds: float = 0.5
    block_support: float = 5.0
    look_weight: float = 3.0
    look_free: float = 0.12
    look_limit: float = 0.45
    crossing_overlap: float = 0.3
    lone_read: float = (
        0.85  # one read this sure names a piece if the team has that number
    )
    shirt_overlap: float = 0.25  # seconds two same-number pieces may overlap at a cut
    lone_clear: bool = (
        True  # a lone read counts only from a box no other player overlaps
    )
    lone_exclusive: bool = (
        True  # ...and only while no well-read piece wears that number
    )
    join_limit: float = 1.0  # highest join cost ever accepted (1.4 before r25)
    gallery: bool = False  # match unnamed pieces to numbered players by look
    gallery_limit: float = 0.30  # look distance beyond which no player is close enough
    gallery_margin: float = 0.06  # the best player must beat the next by this much
    absorb: bool = False  # cut a piece where a hidden player's piece ends in or starts from its box
    absorb_seconds: float = (
        0.6  # how soon after (or before) the other piece's end (start)
    )
    absorb_inside: float = 0.5  # share of the hidden player's box inside the other box


def weak(team):
    """A team call marked ``~`` only leans that way and never votes."""
    return team.startswith("~")


@dataclass
class Piece:
    frames: list = field(default_factory=list)
    times: list = field(default_factory=list)
    boxes: list = field(default_factory=list)
    teams: list = field(default_factory=list)
    inside: list = field(default_factory=list)
    colours: list = field(default_factory=list)
    reads: list = field(default_factory=list)
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))

    @property
    def height(self):
        return float(np.median([b[3] - b[1] for b in self.boxes[-5:]]))

    @property
    def start_height(self):
        return float(np.median([b[3] - b[1] for b in self.boxes[:JOIN_BOXES]]))

    @property
    def end_height(self):
        """Steadier than :attr:`height`: a piece often ends on a clipped box."""
        return float(np.median([b[3] - b[1] for b in self.boxes[-JOIN_BOXES:]]))

    def team(self):
        votes = [t for t in self.teams if t and not weak(t)]
        if len(votes) < 3:
            return None
        names, counts = np.unique(votes, return_counts=True)
        best = int(np.argmax(counts))
        return str(names[best]) if counts[best] >= 0.7 * len(votes) else None

    def team_hint(self):
        """Team from every kit vote, weak leans counting half; for joining only."""
        weight = {}
        for t in self.teams:
            if t:
                name = t.lstrip("~")
                weight[name] = weight.get(name, 0.0) + (0.5 if weak(t) else 1.0)
        if not weight:
            return None
        side = max(weight, key=weight.get)
        total = sum(weight.values())
        return side if weight[side] >= 1.5 and weight[side] >= 0.7 * total else None

    def number(self, support=2.4):
        return vote(self.reads, support=support)

    def shirt(self, roster, sure=0.85, clear=True, owners=None, overlap=0.25):
        """The voted number, else one sure read of a number this team is known to wear.

        A number is worn all game, so one clear sighting names the piece. Partial reads
        ("1" from a sideways "17") are common, hence the roster check. With ``clear``,
        only reads from a box no other player overlapped count: a teammate's shirt shows
        in a crowded crop. ``owners[(team, number)]`` lists the time spans of pieces that
        carry the number by vote; a lone read cannot name a piece on the field with them.
        """
        voted = self.number()
        if voted or not sure:
            return voted
        team = self.team() or self.team_hint()
        seen = {
            r[0]
            for r in self.reads
            if r is not None and r[1] >= sure and not (clear and len(r) > 2 and r[2])
        }
        seen &= roster.get(team, set())
        if len(seen) != 1:
            return None
        number = seen.pop()
        for lo, hi in (owners or {}).get((team, number), []):
            if min(hi, self.times[-1]) - max(lo, self.times[0]) > overlap:
                return None
        return number

    def part(self, lo, hi):
        """The same piece limited to boxes ``lo:hi``."""
        return Piece(**{name: getattr(self, name)[lo:hi] for name in LISTS})

    def colour(self, last=None):
        """Typical shirt colour, over the whole piece or its last few boxes."""
        seen = [
            c for c in (self.colours[-last:] if last else self.colours) if c is not None
        ]
        return np.mean(seen, axis=0) if len(seen) >= 3 else None

    def add(self, frame, time, box, team, inside, colour=None, read=None):
        if self.boxes:
            step = max(time - self.times[-1], 1e-6)
            # Head and foot shift separately when a box is cut or shared.
            shift = box_shift(self.boxes[-1], box)
            speed = shift / step
            limit = 5.0 * self.height
            norm = np.linalg.norm(speed)
            if norm > limit:
                speed *= limit / norm
            mix = min(0.5, 0.15 + step)
            self.velocity = (1 - mix) * self.velocity + mix * speed
        self.frames.append(frame)
        self.times.append(time)
        self.boxes.append(np.asarray(box, dtype=float))
        self.teams.append(team)
        self.inside.append(inside)
        self.colours.append(colour)
        self.reads.append(read)


def ends(box):
    """Foot and head points of a box."""
    x = (box[0] + box[2]) / 2
    return np.array([[x, box[3]], [x, box[1]]])


def box_shift(before, after):
    """Movement of the more stable end (foot or head)."""
    shifts = ends(after) - ends(before)
    return shifts[int(np.argmin(np.linalg.norm(shifts, axis=1)))]


def box_gap(box, other, offset):
    """Distance between two boxes after moving ``box`` by ``offset``, at the better end."""
    return float(np.linalg.norm(ends(other) - ends(box) - offset, axis=1).min())


def field_distance(polygon, box):
    """Signed distance of the feet from the field edge in body heights (inside > 0)."""
    contour = np.asarray(polygon, np.float32).reshape(-1, 1, 2)
    foot = (float((box[0] + box[2]) / 2), float(box[3]))
    return cv2.pointPolygonTest(contour, foot, True) / max(box[3] - box[1], 1.0)


def colour_gap(one, other):
    """0 for the same shirt, about 1.4 for nothing in common; None if unknown."""
    if one is None or other is None:
        return None
    return float(np.linalg.norm(one - other))


def crowded_reads(boxes, reads):
    """Mark each read whose box another box in the frame overlaps: ``(number, weight, crowded)``."""
    out = []
    for i, read in enumerate(reads):
        if read is None:
            out.append(None)
            continue
        crowded = any(
            j != i and box_iou(np.asarray(boxes[i][:4]), np.asarray(boxes[j][:4])) > 0.0
            for j in range(len(boxes))
        )
        out.append((read[0], read[1], crowded))
    return out


def short_tracks(samples, polygon, cfg):
    """``samples``: ``(frame, time, boxes[n,5], teams[n], colours[n], reads[n])`` in time order.

    Colours are square roots of :func:`appearance.shirt_colour`, or None.
    """
    active, finished = [], []
    for frame, time, boxes, teams, colours, reads in samples:
        reads = crowded_reads(boxes, reads)
        edge = [field_distance(polygon, b) for b in boxes]
        keep = [i for i, e in enumerate(edge) if e >= -cfg.edge_margin]
        finished += [p for p in active if time - p.times[-1] > cfg.lost_seconds]
        active = [p for p in active if time - p.times[-1] <= cfg.lost_seconds]
        free = set(keep)
        waiting = list(range(len(active)))
        # Confident boxes choose first; weak boxes can only continue a track.
        for strong in (True, False):
            group = [i for i in free if (boxes[i][4] >= cfg.strong) == strong]
            if not group or not waiting:
                continue
            cost = np.full((len(waiting), len(group)), BLOCKED)
            for r, a in enumerate(waiting):
                piece = active[a]
                age = time - piece.times[-1]
                last, height, team = piece.boxes[-1], piece.height, piece.team()
                gate = min(cfg.max_gate, cfg.gate + cfg.gate_per_second * age)
                shirt = piece.colour(last=30)
                for c, i in enumerate(group):
                    box = boxes[i]
                    size = abs(np.log((box[3] - box[1]) / height))
                    if size > cfg.size_change:
                        continue
                    if team and teams[i] and team != teams[i].lstrip("~"):
                        continue
                    miss = box_gap(last, box, piece.velocity * age) / height
                    if miss <= gate:
                        tint = colour_gap(shirt, colours[i]) or 0.0
                        if tint <= cfg.colour_limit:
                            cost[r, c] = miss + 0.5 * size + cfg.colour_weight * tint
            rows, cols = linear_sum_assignment(cost)
            matched = set()
            for r, c in zip(rows, cols, strict=True):
                if cost[r, c] >= BLOCKED:
                    continue
                i = group[c]
                active[waiting[r]].add(
                    frame, time, boxes[i], teams[i], edge[i] >= 0, colours[i], reads[i]
                )
                matched.add(waiting[r])
                free.discard(i)
            waiting = [a for a in waiting if a not in matched]
        for i in sorted(free):
            if boxes[i][4] >= cfg.strong:
                piece = Piece()
                piece.add(
                    frame, time, boxes[i], teams[i], edge[i] >= 0, colours[i], reads[i]
                )
                active.append(piece)
    return finished + active


def end_velocity(piece, at_end, seconds=0.6):
    """Robust velocity (px/s) over the last or first part of a piece."""
    times = np.asarray(piece.times)
    pick = times >= times[-1] - seconds if at_end else times <= times[0] + seconds
    if pick.sum() < 3:
        return np.zeros(2)
    centre = np.array(
        [ends(b).mean(axis=0) for b, p in zip(piece.boxes, pick, strict=True) if p]
    )
    slope = np.polyfit(times[pick] - times[pick].mean(), centre, 1)[0]
    return slope


def join_cost(a, b, cfg, looks=None):
    gap = b.times[0] - a.times[-1]
    if gap <= -cfg.shirt_overlap or b.times[0] <= a.times[0]:
        return BLOCKED
    one, other = getattr(a, "known", a.number()), getattr(b, "known", b.number())
    # Refusing a join takes more reads than making one: misreads such as "19" recur.
    sure_one, sure_other = a.number(cfg.block_support), b.number(cfg.block_support)
    if sure_one and sure_other and sure_one != sure_other:
        return BLOCKED
    if one and other and one != other:
        one = other = None
    same_shirt = one is not None and one == other
    if gap <= 0 and not same_shirt:
        return BLOCKED
    if gap > cfg.join_seconds and not same_shirt:
        return BLOCKED
    team_a, team_b = a.team(), b.team()
    hint_a, hint_b = a.team_hint(), b.team_hint()
    if hint_a and hint_b and hint_a != hint_b:
        return BLOCKED
    tint = colour_gap(a.colour(), b.colour()) or 0.0
    if tint > 0.6 * cfg.colour_limit:
        return BLOCKED
    if same_shirt and team_a and team_a == team_b:
        # The number settles who it is; only check that a player could get there.
        far = box_gap(a.boxes[-1], b.boxes[0], 0.0) / min(a.end_height, b.start_height)
        # Negative, so only another piece with the same number can rival it.
        return -1.0 + 0.001 * max(gap, 0) if far <= 2 + 5 * max(gap, 0) else BLOCKED
    size = abs(np.log(b.start_height / a.end_height))
    if size > cfg.size_change + 0.1 * gap:
        return BLOCKED
    height = (a.end_height + b.start_height) / 2
    # Speed fades: a player rarely keeps one course for seconds.
    reach = 0.7 * (1 - np.exp(-gap / 0.7))
    forward = box_gap(a.boxes[-1], b.boxes[0], end_velocity(a, True) * reach) / height
    back = box_gap(b.boxes[0], a.boxes[-1], -end_velocity(b, False) * reach) / height
    miss = (forward + back) / 2
    gate = min(cfg.join_max, cfg.join_gate + cfg.join_per_second * gap)
    if miss > gate:
        return BLOCKED
    cost = miss / gate + 0.5 * size + 0.08 * gap + cfg.colour_weight * tint
    if looks is not None:
        seen = look_gap(looks(a, True), looks(b, False))
        if seen is not None:
            if seen > cfg.look_limit:
                return BLOCKED
            cost += cfg.look_weight * max(0.0, seen - cfg.look_free)
    return cost


def box_iou(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    both = w * h
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both)


def split_crossings(pieces, overlap):
    """Cut pieces where their boxes overlap, since that is where tracks swap.

    Joining then decides who carries on, and leaves a break when it cannot tell.
    """
    seen = {}
    cuts = [set() for _ in pieces]
    for n, piece in enumerate(pieces):
        for i, frame in enumerate(piece.frames):
            seen.setdefault(frame, []).append((n, i))
    touching = {}
    for frame in sorted(seen):
        here = seen[frame]
        for x in range(len(here)):
            for y in range(x + 1, len(here)):
                (m, i), (n, j) = here[x], here[y]
                if box_iou(pieces[m].boxes[i], pieces[n].boxes[j]) > overlap:
                    touching.setdefault((m, n), []).append((i, j))
    for (m, n), hits in touching.items():
        one, other = pieces[m].team_hint(), pieces[n].team_hint()
        if one and other and one != other:
            continue  # the team check already keeps opponents apart
        runs = [[hits[0]]]
        for hit in hits[1:]:
            if hit[0] - runs[-1][-1][0] <= 2:
                runs[-1].append(hit)
            else:
                runs.append([hit])
        for run in runs:
            for k, piece in ((0, m), (1, n)):
                cuts[piece].update({run[0][k], run[-1][k] + 1})
    out = []
    for piece, marks in zip(pieces, cuts, strict=True):
        edges = [0] + sorted(c for c in marks if 0 < c < len(piece.frames)) + [None]
        out += [piece.part(lo, hi) for lo, hi in zip(edges, edges[1:], strict=False)]
    return out


def box_inside(small, big):
    """Share of ``small``'s area that lies inside ``big``."""
    w = max(0.0, min(small[2], big[2]) - max(small[0], big[0]))
    h = max(0.0, min(small[3], big[3]) - max(small[1], big[1]))
    return w * h / max(1e-9, (small[2] - small[0]) * (small[3] - small[1]))


def split_absorbed(pieces, cfg):
    """Cut a piece where another player disappears behind it or comes out from it.

    When one player passes in front of another the detector often draws a single
    box over both: the hidden player's piece ends with its last box inside the
    other's next boxes, and a piece starts out of them when they part. Those
    stretches show two people, so they are cut off; joining then never starts
    from a box that holds someone else.
    """
    at = {}
    for n, piece in enumerate(pieces):
        for i, time in enumerate(piece.times):
            at.setdefault(time, []).append((n, i))
    times = sorted(at)
    first, last = times[0], times[-1]
    cuts = [set() for _ in pieces]

    def covering(box, window, n):
        for t in window:
            for m, j in at[t]:
                if m != n and box_inside(box, pieces[m].boxes[j]) >= cfg.absorb_inside:
                    yield m, j

    step = (
        min(b - a for a, b in zip(times, times[1:], strict=False))
        if len(times) > 1
        else 0
    )
    for n, piece in enumerate(pieces):
        # Where the piece goes unseen: its end, its start, and any gap it was
        # carried across.
        gone = [
            i
            for i in range(len(piece.times) - 1)
            if piece.times[i + 1] - piece.times[i] > 1.5 * step
        ]
        vanish = [(piece.times[i], piece.boxes[i]) for i in gone]
        appear = [(piece.times[i + 1], piece.boxes[i + 1]) for i in gone]
        if piece.times[-1] < last:
            vanish.append((piece.times[-1], piece.boxes[-1]))
        if piece.times[0] > first:
            appear.append((piece.times[0], piece.boxes[0]))
        for end, box in vanish:  # hidden behind someone: cut them where it starts
            k = bisect_right(times, end)
            window = [t for t in times[k:] if t - end <= cfg.absorb_seconds]
            for m, j in covering(box, window, n):
                cuts[m].add(j)
                break
        for start, box in appear:  # out from behind someone: cut them where it ends
            k = bisect_left(times, start)
            window = [t for t in reversed(times[:k]) if start - t <= cfg.absorb_seconds]
            for m, j in covering(box, window, n):
                cuts[m].add(j + 1)
                break
    out = []
    for piece, marks in zip(pieces, cuts, strict=True):
        edges = [0] + sorted(c for c in marks if 0 < c < len(piece.frames)) + [None]
        out += [piece.part(lo, hi) for lo, hi in zip(edges, edges[1:], strict=False)]
    return out


def split_numbers(pieces):
    """Cut a piece that carries one number early and another later.

    The cut goes where a same-team player came closest between the two numbers, since
    that is where tracks swap.
    """
    done, queue = [], list(pieces)
    while queue:
        piece = queue.pop()
        marks = [i for i, read in enumerate(piece.reads) if read is not None]
        best = None
        for before, after in zip(marks, marks[1:], strict=False):
            first, second = vote(piece.reads[: before + 1]), vote(piece.reads[after:])
            if first and second and first != second:
                support = sum(r[1] for r in piece.reads[:after] if r and r[0] == first)
                support += sum(
                    r[1] for r in piece.reads[after:] if r and r[0] == second
                )
                if best is None or support > best[0]:
                    best = (support, before, after)
        if best is None:
            done.append(piece)
            continue
        _, before, after = best
        others = [p for p in done + queue if p is not piece]
        cut = min(
            range(before + 1, after + 1), key=lambda i: nearest_player(piece, i, others)
        )
        queue += [piece.part(0, cut), piece.part(cut, None)]
    return done


def nearest_player(piece, i, others):
    """Distance in body heights to the closest other piece at box ``i``."""
    frame, best = piece.frames[i], BLOCKED
    for other in others:
        if other.frames[0] - 8 <= frame <= other.frames[-1] + 8:
            k = int(np.argmin(np.abs(np.asarray(other.frames) - frame)))
            if abs(other.frames[k] - frame) <= 8:
                best = min(best, box_gap(piece.boxes[i], other.boxes[k], 0.0))
    return best / piece.height


def chained(first, second):
    """``second`` starts after ``first`` ends, so both can belong to one player."""
    return second.times[0] > first.times[-1]


def same_player(value, rival):
    """Two joins by the same number are no rivals: either way it is one player."""
    return value < 0 and rival < 0


def join_pieces(pieces, cfg, looks=None):
    """Join pieces end to start, easiest first, refusing close calls."""
    pieces = sorted(pieces, key=lambda p: p.times[0])
    roster = defaultdict(set)
    for p in pieces:
        if p.number() and p.team():
            roster[p.team()].add(p.number())
    owners = defaultdict(list)
    if cfg.lone_exclusive:
        for p in pieces:
            if p.number() and p.team():
                owners[p.team(), p.number()].append((p.times[0], p.times[-1]))

    def named(p):
        return p.shirt(roster, cfg.lone_read, cfg.lone_clear, owners, cfg.shirt_overlap)

    for p in pieces:
        p.known = named(p)
    joins = []
    n = len(pieces)
    alive = np.ones(n, dtype=bool)
    cost = np.array(
        [
            [
                BLOCKED if i == j else join_cost(a, b, cfg, looks)
                for j, b in enumerate(pieces)
            ]
            for i, a in enumerate(pieces)
        ]
    ).reshape(n, n)
    steps = [x for x in (0.5, 0.8, 1.1, 1.4) if x < cfg.join_limit]
    for limit in [*steps, cfg.join_limit]:
        while True:
            best = None
            for i, j in zip(*np.nonzero(cost < limit), strict=True):
                value = cost[i, j]
                rival = min(
                    (
                        cost[i, k]
                        for k in np.flatnonzero(cost[i] < BLOCKED)
                        if k != j
                        and not chained(pieces[j], pieces[k])
                        and not same_player(value, cost[i, k])
                    ),
                    default=BLOCKED,
                )
                rival = min(
                    [rival]
                    + [
                        cost[k, j]
                        for k in np.flatnonzero(cost[:, j] < BLOCKED)
                        if k != i
                        and not chained(pieces[k], pieces[i])
                        and not same_player(value, cost[k, j])
                    ]
                )
                if rival - value >= cfg.join_margin and (
                    best is None or value < best[0]
                ):
                    best = (float(value), int(i), int(j))
            if best is None:
                break
            value, i, j = best
            a, b = pieces[i], pieces[j]
            joins.append(
                {
                    "from_frame": a.frames[-1],
                    "to_frame": b.frames[0],
                    "cost": round(value, 3),
                }
            )
            # Pieces cut at a crossing may overlap by a sample or two.
            keep = int(np.searchsorted(a.times, b.times[0]))
            for name in LISTS:
                del getattr(a, name)[keep:]
                getattr(a, name).extend(getattr(b, name))
            a.known = named(a)
            alive[j] = False
            cost[j, :] = cost[:, j] = BLOCKED
            # Only the joined piece changed, so only its row and column do.
            for k in np.flatnonzero(alive):
                if k != i:
                    cost[i, k] = join_cost(a, pieces[k], cfg, looks)
                    cost[k, i] = join_cost(pieces[k], a, cfg, looks)
    return [p for p, keep in zip(pieces, alive, strict=True) if keep], joins


def whole_look(looks, piece):
    """One look for a whole piece: spread crops if offered, else both ends."""
    if hasattr(looks, "whole"):
        return looks.whole(piece)
    seen = [v for v in (looks(piece, False), looks(piece, True)) if v is not None]
    if not seen:
        return None
    mean = np.mean(seen, axis=0)
    return mean / np.linalg.norm(mean)


def gallery_fit(player, piece, overlap):
    """Whether ``piece`` fits in a gap of ``player``: never on the field together
    for more than ``overlap`` seconds, and reachable from the boxes either side."""
    times = np.asarray(player.times)
    step = np.median(np.diff(piece.times)) if len(piece.times) > 1 else 0.1
    near = (
        np.abs(
            times[np.searchsorted(times, piece.times).clip(0, len(times) - 1)]
            - np.asarray(piece.times)
        )
        < step / 2
    )
    if near.sum() * step > overlap:
        return False
    before = np.searchsorted(times, piece.times[0]) - 1
    after = np.searchsorted(times, piece.times[-1], side="right")
    checks = []
    if before >= 0:
        checks.append(
            (player.boxes[before], piece.boxes[0], piece.times[0] - times[before])
        )
    if after < len(times):
        checks.append(
            (piece.boxes[-1], player.boxes[after], times[after] - piece.times[-1])
        )
    for one, other, gap in checks:
        height = min(one[3] - one[1], other[3] - other[1])
        if box_gap(one, other, 0.0) / height > 2 + 5 * max(gap, 0):
            return False
    return True


def match_unnamed(pieces, cfg, looks):
    """Give pieces with no number to the numbered player they look most like.

    A number is worn all game, so each numbered track is a player whose look is
    known. An unnamed piece joins one only where that player is off the field and
    could have got there, and only when the best player clearly beats the next.
    Settled best match first; each join changes where that player is.
    """
    named = [p for p in pieces if getattr(p, "known", None)]
    unnamed = [p for p in pieces if not getattr(p, "known", None)]
    look = {id(p): whole_look(looks, p) for p in pieces}
    joins = []
    while True:
        best = None
        for piece in unnamed:
            mine = look[id(piece)]
            side = piece.team() or piece.team_hint()
            if mine is None or side is None:
                continue
            gaps = sorted(
                (look_gap(mine, look[id(p)]), k)
                for k, p in enumerate(named)
                if (p.team() or p.team_hint()) == side
                and look[id(p)] is not None
                and gallery_fit(p, piece, cfg.shirt_overlap)
            )
            if not gaps or gaps[0][0] > cfg.gallery_limit:
                continue
            rival = gaps[1][0] if len(gaps) > 1 else 1.0
            if rival - gaps[0][0] < cfg.gallery_margin:
                continue
            if best is None or gaps[0][0] < best[0]:
                best = (gaps[0][0], piece, gaps[0][1])
        if best is None:
            break
        value, piece, k = best
        player = named[k]
        order = np.argsort(list(player.times) + list(piece.times), kind="stable")
        for name in LISTS:
            both = getattr(player, name) + getattr(piece, name)
            setattr(player, name, [both[i] for i in order])
        unnamed.remove(piece)
        joins.append(
            {
                "from_frame": piece.frames[0],
                "to_frame": piece.frames[-1],
                "cost": round(value, 3),
                "by": "gallery",
                "number": player.known,
            }
        )
    keep = {id(p) for p in named + unnamed}
    return [p for p in pieces if id(p) in keep], joins


def players_only(pieces, cfg):
    """Drop brief pieces and people who stay off the field."""
    return [
        p
        for p in pieces
        if p.times[-1] - p.times[0] >= cfg.min_seconds and np.mean(p.inside) >= 0.3
    ]


def join_candidates(samples, polygon, cfg):
    """The pieces whole-clip joining starts from."""
    pieces = split_numbers(short_tracks(samples, polygon, cfg))
    if cfg.crossing_overlap:
        pieces = split_crossings(pieces, cfg.crossing_overlap)
    if cfg.absorb:
        pieces = split_absorbed(pieces, cfg)
    # Off-field people and blips would only stand as false rivals.
    return [
        p
        for p in pieces
        if p.times[-1] - p.times[0] >= cfg.blip_seconds and np.mean(p.inside) >= 0.3
    ]


def track_clip(samples, polygon, cfg=None, join=True, looks=None):
    """``looks(piece, at_end)`` optionally tells teammates apart when joining."""
    cfg = cfg or Settings()
    if not join:
        return players_only(short_tracks(samples, polygon, cfg), cfg), []
    pieces = join_candidates(samples, polygon, cfg)
    if looks is not None and hasattr(looks, "prepare"):
        looks.prepare(pieces)
    pieces, joins = join_pieces(pieces, cfg, looks)
    if cfg.gallery and looks is not None:
        pieces, matched = match_unnamed(pieces, cfg, looks)
        joins += matched
    return players_only(pieces, cfg), joins
