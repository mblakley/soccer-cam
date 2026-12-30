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
from training.player_tracks.numbers import COMMON_MISREADS, vote
from training.player_tracks.shape import inside_share
from video_grouper.inference.world_geometry import build_field_geometry

BLOCKED = 1e6
JOIN_BOXES = 15  # boxes at a piece end used to judge its size when joining
LONG_GAP = 600.0  # seconds; longer than a clip, so only timelines reach it
LISTS = (
    "frames",
    "times",
    "boxes",
    "teams",
    "inside",
    "colours",
    "reads",
    "spots",
    "keys",
    "kits",
)
COVER_GRACE = 0.3  # seconds a hidden piece may be out of every box and still kept
SURPRISE = 40.0  # squared noise units: 99th-99.5th percentile of isolated matches
PIXEL_METRES = 0.018  # without a usable field outline: a 100 px player is 1.8 m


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
    # Motion on the field, in metres (field size assumed 95 x 60 m, so "metres" are
    # nominal). Off by default until it wins on all three clips.
    metres: bool = False  # frame-to-frame prediction from a field-metre motion model
    metres_join: bool = False  # join prediction from field-metre velocity
    foot_noise: float = 0.03  # foot point noise, body heights (measured 0.02-0.025)
    accel: float = 1.5  # random acceleration, m/s^2 (one sigma; fits the innovations)
    top_speed: float = 9.0  # fastest player, m/s (99th percentile 8-10)
    # Physics limits on top of the field motion model (needs metres / metres_join).
    physics: bool = False
    physics_gate: float = (
        40.0  # most surprising match allowed, squared noise units (0: none)
    )
    physics_weight: float = 0.3  # cost of a match SURPRISE squared noise units off
    top_accel: float = 6.0  # fastest change of velocity, m/s^2 (99.9th percentile 5-6)
    # A player hidden behind another (needs metres): kept alive along their predicted
    # path while it stays inside another box, up to this long (0: off).
    hide_seconds: float = 0.0
    # A box this many times wider than a piece's usual width is read as covering two
    # players: only its edge that fits the piece moves it (0: off; one player's
    # width varies up to 1.45 times at the 99th percentile).
    combined_width: float = 0.0
    # Keep a full-height player box that lies inside a wider box drawn over two
    # players (the detector often gives both). Off: any box mostly inside a better one
    # is dropped. On: wide boxes rank below single-width ones, and a second box is
    # dropped only as a near copy (IoU >= inner_iou) or when the pair is too narrow to
    # hold two players (union under inner_room times the narrower box; 0: no check).
    inner_boxes: bool = False
    inner_iou: float = 0.65
    inner_room: float = 1.4
    # With inner_boxes: the wide box that holds a kept inner box is cut down to the
    # other player, its far side at the clip's usual player width.
    inner_trim: bool = False
    # Split a box drawn over two players: when a piece that went unmatched is
    # predicted inside a box another piece took, and that box is at least split_wide
    # times the taker's usual width, each piece gets its own width at its own side of
    # the box (sides from the predicted positions, so momentum decides who is who).
    # A piece lives on split parts for at most split_seconds after its last own box
    # (0: off).
    split_wide: float = 0.0
    split_seconds: float = 1.5
    split_uncut: bool = True  # boxes made by splitting never count as crossings
    # With split_wide: split only where the detector also drew a full-height box
    # inside the wide one (box columns 7-10), and use that box as one of the parts.
    split_inner: bool = False
    # Kits per piece (r29). kit_lean_cap: a box farther than this many times the kit
    # limit from both kits gets no weak lean (0: off). piece_kits: a piece's team comes
    # from the median kit features of its uncrowded boxes; a piece farther from its
    # nearest kit than that kit's own players stray (share piece_kit_share of the
    # boxes clearly given it) is no team's (keepers, officials). A piece not clearly
    # nearer one kit (by piece_kit_margin), or with fewer than piece_kit_boxes
    # uncrowded boxes, keeps the per-box vote. piece_kits on since r29 (needs the
    # kits from run.load_samples; without them nothing changes).
    kit_lean_cap: float = 0.0
    piece_kits: bool = True
    piece_kit_share: float = 0.95
    piece_kit_margin: float = 1.0
    piece_kit_boxes: int = 5
    # ...and a piece is "no team's" only with at least this many uncrowded boxes: a
    # short piece's median is too noisy to call a third kit (far, tiny players).
    piece_kit_other: int = 20
    # The piece verdicts also steer joining (team checks between pieces). Off: they
    # only name each finished track's team, and joining keeps the per-box votes.
    piece_kit_joins: bool = False
    # Shirt numbers (r29). lone_raw: a misread-prone digit ("1", "2", "4", "7", "11")
    # names a piece by one read when the reader's own confidence reaches lone_raw
    # (0: off; the read then counts at its lowered weight, so it never does).
    # vote_raw: votes count the reader's confidence, misread-prone digits unlowered.
    # vote_clear: reads from boxes another box overlaps never count (vote, roster);
    # crowded_weight: they count at this share of their weight instead (1: in full).
    # roster_live: the team's number list and who wears each number are updated after
    # every join, so a join that brings a vote can name more pieces.
    lone_raw: float = 0.0
    vote_raw: bool = False
    vote_clear: bool = False
    crowded_weight: float = 1.0
    roster_live: bool = False
    # Joining order (r29). shirt_defer: a same-number join across a gap longer than
    # this (seconds) waits until every other join has been tried, so the pieces in
    # between can chain first (0: off). splice: afterwards, a leftover unnamed piece
    # that fits a gap inside a track goes into it when the join costs at both ends
    # are acceptable and each beats every rival by join_margin. All on since r29.
    shirt_defer: float = 1.5
    splice: bool = True
    # With splice: one acceptable end is enough, so a gap held by a chain of pieces
    # fills piece by piece from either side.
    splice_one_end: bool = True
    # Highest join cost an end used by a splice may have (0: join_limit). 0.7 refused
    # the one wrong splice seen (Flash pair p058, cost 0.77).
    splice_limit: float = 0.7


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
    spots: list = field(default_factory=list)  # foot points in field metres
    # The detector box each entry came from, ``(x1, y1)``, or None for a box made by
    # splitting; scoring and crops are keyed by it.
    keys: list = field(default_factory=list)
    kits: list = field(default_factory=list)  # kit features of uncrowded boxes, or None
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))
    ground: object = None  # the Ground the spots are measured on
    state: np.ndarray | None = None  # field position and velocity, metres
    cov: np.ndarray | None = None
    covered: float | None = None  # last time its predicted feet were inside another box
    before: np.ndarray | None = None  # velocity before the last box was added
    judge: object = None  # PieceKits: team from the whole piece's kit, when set

    @property
    def height(self):
        return float(np.median([b[3] - b[1] for b in self.boxes[-5:]]))

    @property
    def start_height(self):
        return float(np.median([b[3] - b[1] for b in self.boxes[:JOIN_BOXES]]))

    @property
    def end_width(self):
        return float(np.median([b[2] - b[0] for b in self.boxes[-JOIN_BOXES:]]))

    @property
    def end_height(self):
        """Steadier than :attr:`height`: a piece often ends on a clipped box."""
        return float(np.median([b[3] - b[1] for b in self.boxes[-JOIN_BOXES:]]))

    def team(self):
        if self.judge is not None:
            # A clear piece verdict decides; one no kit fits has no team; otherwise
            # (few uncrowded boxes, or not clearly nearer one kit) the boxes vote.
            verdict = self.judge.verdict(self)
            if verdict in ("A", "B"):
                return verdict
            if verdict == "other" or (verdict == "unsure" and self.judge.final):
                return None
        return self.box_team()

    def team_hint(self):
        """Team from every kit vote, weak leans counting half; for joining only.

        With a piece judge, a piece no kit fits is ``"other"``: it never joins a team.
        """
        if self.judge is not None:
            verdict = self.judge.verdict(self)
            if verdict in ("A", "B", "other"):
                return verdict
        return self.box_hint()

    def box_team(self):
        votes = [t for t in self.teams if t and not weak(t)]
        if len(votes) < 3:
            return None
        names, counts = np.unique(votes, return_counts=True)
        best = int(np.argmax(counts))
        return str(names[best]) if counts[best] >= 0.7 * len(votes) else None

    def box_hint(self):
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

    def shirt(
        self, roster, sure=0.85, clear=True, owners=None, overlap=0.25, raw_sure=0.0
    ):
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
            if r is not None
            and (
                r[1] >= sure
                or (
                    raw_sure
                    and r[0] in COMMON_MISREADS
                    and len(r) > 3
                    and r[3] >= raw_sure
                )
            )
            and not (clear and len(r) > 2 and r[2])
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
        return Piece(
            **{name: getattr(self, name)[lo:hi] for name in LISTS},
            ground=self.ground,
            judge=self.judge,
        )

    def colour(self, last=None):
        """Typical shirt colour, over the whole piece or its last few boxes."""
        seen = [
            c for c in (self.colours[-last:] if last else self.colours) if c is not None
        ]
        return np.mean(seen, axis=0) if len(seen) >= 3 else None

    def add(
        self,
        frame,
        time,
        box,
        team,
        inside,
        colour=None,
        read=None,
        spot=None,
        key=(),
        kit=None,
    ):
        """Append one sighting; ``key`` defaults to the box's own corner."""
        self.before = self.velocity.copy()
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
        self.spots.append(spot)
        self.kits.append(kit)
        if key == ():
            # Columns 5 and 6, when present, name the detector box a trimmed box came from.
            corner = box[5:7] if len(box) >= 7 else box[:2]
            key = (round(float(corner[0]), 1), round(float(corner[1]), 1))
        self.keys.append(key)

    def anchor(self):
        """Index of the last entry the detector drew (not made by splitting)."""
        for i in range(len(self.keys) - 1, -1, -1):
            if self.keys[i] is not None:
                return i
        return len(self.boxes) - 1

    def last_own(self):
        """Time of the last sighting the detector drew."""
        return self.times[self.anchor()]

    def reshape_last(self, box):
        """Replace the last box (its key stays), redoing the velocity step."""
        key = self.keys[-1]
        self.velocity = self.before
        entry = [getattr(self, name).pop() for name in LISTS]
        frame, time, _, team, inside, colour, read, spot, _, kit = entry
        self.add(frame, time, box, team, inside, colour, read, spot, key, kit)


class Ground:
    """Foot points on the field in metres, read through the field outline.

    Without a usable outline (an odd polygon, or the square fields of the tests),
    pixels are scaled by ``PIXEL_METRES``: the motion model still runs, but its
    limits are then only rough.
    """

    def __init__(self, polygon, size=(7680, 2160)):
        geometry = build_field_geometry(
            np.asarray(polygon, dtype=np.float64), image_size=tuple(size)
        )
        self.geometry = geometry if geometry.valid else None

    def metres(self, pixels):
        pixels = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
        if self.geometry is None:
            return pixels * PIXEL_METRES
        return self.geometry.image_to_world(pixels)

    def pixels(self, metres):
        metres = np.asarray(metres, dtype=np.float64).reshape(-1, 2)
        if self.geometry is None:
            return metres / PIXEL_METRES
        return self.geometry.world_to_image(metres)

    def measure(self, boxes, noise):
        """Foot spots ``[n, 2]`` and their noise covariances ``[n, 2, 2]`` in metres.

        A foot point is off by about ``noise`` body heights either way in the image;
        far from the camera that becomes metres along the line of sight.
        """
        boxes = np.asarray(boxes, dtype=np.float64)
        boxes = boxes.reshape(-1, boxes.shape[-1])[:, :4]
        foot = np.column_stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]])
        step = noise * (boxes[:, 3] - boxes[:, 1])
        zero = np.zeros_like(step)
        moved = np.vstack(
            [
                foot,
                foot + np.column_stack([step, zero]),
                foot + np.column_stack([zero, step]),
            ]
        )
        base, across, down = np.split(self.metres(moved), 3)
        across, down = across - base, down - base
        cov = np.einsum("ni,nj->nij", across, across) + np.einsum(
            "ni,nj->nij", down, down
        )
        return base, cov


def motion(age, accel):
    """Constant-velocity step over ``age`` seconds with random acceleration ``accel``."""
    move = np.eye(4)
    move[0, 2] = move[1, 3] = age
    push = np.array([[age**2 / 2, 0], [0, age**2 / 2], [age, 0], [0, age]])
    return move, accel**2 * push @ push.T


def predicted(piece, age, accel):
    """Field state ``(position, velocity)`` and covariance ``age`` seconds after last seen."""
    move, noise = motion(age, accel)
    return move @ piece.state, move @ piece.cov @ move.T + noise


def settle(piece, state, cov, spot, noise, top_speed):
    """Kalman update of a piece's field state with a foot spot."""
    gain = cov[:, :2] @ np.linalg.inv(cov[:2, :2] + noise)
    state = state + gain @ (spot - state[:2])
    cov = cov - gain @ cov[:2, :]
    speed = np.linalg.norm(state[2:])
    if speed > top_speed:
        state[2:] *= top_speed / speed
    piece.state, piece.cov = state, cov


def mahalanobis(state, cov, spot, noise):
    """Squared distance of a foot spot from the predicted one, in noise units."""
    miss = spot - state[:2]
    return float(miss @ np.linalg.solve(cov[:2, :2] + noise, miss))


def steadier_spot(ground, piece, box, state, cov, spot, noise, cfg):
    """The foot spot, or the one implied by the head and the piece's usual height,
    whichever fits the prediction better: a box cut off at the feet keeps its head."""
    head = np.array([box[0], box[1], box[2], box[1] + piece.end_height, 1.0])
    spots, covs = ground.measure(head, cfg.foot_noise)
    if mahalanobis(state, cov, spots[0], covs[0]) < mahalanobis(
        state, cov, spot, noise
    ):
        return spots[0], covs[0]
    return spot, noise


def own_edge(piece, box, offset, cfg):
    """For a box much wider than the piece, the piece's own width at whichever edge
    fits its predicted move better; otherwise the box itself."""
    width = piece.end_width
    if not cfg.combined_width or box[2] - box[0] <= cfg.combined_width * width:
        return box
    left = np.array([box[0], box[1], box[0] + width, box[3], box[4]])
    right = np.array([box[2] - width, box[1], box[2], box[3], box[4]])
    last = piece.boxes[-1]
    return min((left, right), key=lambda b: box_gap(last, b, offset))


def hidden_behind(foot, boxes):
    """Whether a predicted foot point lies inside a box, below its upper quarter:
    there the player in front covers the feet of the one behind."""
    for b in boxes:
        height = b[3] - b[1]
        if (
            b[0] <= foot[0] <= b[2]
            and b[1] + 0.25 * height <= foot[1] <= b[3] + 0.1 * height
        ):
            return True
    return False


def start_state(piece, spot, noise, speed=3.0):
    piece.state = np.array([spot[0], spot[1], 0.0, 0.0])
    piece.cov = np.zeros((4, 4))
    piece.cov[:2, :2] = noise
    piece.cov[2:, 2:] = np.eye(2) * speed**2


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


def crowded(boxes, i):
    """Whether another box in the frame overlaps box ``i``."""
    return any(
        j != i and box_iou(np.asarray(boxes[i][:4]), np.asarray(boxes[j][:4])) > 0.0
        for j in range(len(boxes))
    )


def crowded_reads(boxes, reads):
    """Mark each read whose box another box in the frame overlaps: ``(number, weight, crowded)``."""
    return [
        None if read is None else (read[0], read[1], crowded(boxes, i), *read[2:])
        for i, read in enumerate(reads)
    ]


class PieceKits:
    """A piece's team from the median kit features of its uncrowded boxes.

    ``centres`` are the two kits and ``radius`` how far each kit's own clearly called
    boxes stray, both in the units of the features handed to the pieces. One box can
    be shaded or show a neighbour; the median over a piece rarely is.
    """

    def __init__(self, centres, radius, margin, min_boxes, min_other=0, final=False):
        self.centres = np.asarray(centres, dtype=float)
        self.radius = np.asarray(radius, dtype=float)
        self.margin, self.min_boxes, self.min_other = margin, min_boxes, min_other
        # final: naming finished tracks, where an unsure piece is better left with
        # no team than given the per-box vote (which no longer steers any join).
        self.final = final
        self.cache = {}

    def verdict(self, piece):
        """``"A"``/``"B"``; ``"other"`` (no kit fits); ``"unsure"``; ``"few"`` boxes."""
        seen = [k for k in piece.kits if k is not None]
        key = (id(piece), len(piece.frames), piece.frames[0], piece.frames[-1])
        if key in self.cache:
            return self.cache[key]
        if len(seen) < self.min_boxes:
            out = "few"
        else:
            distance = np.linalg.norm(np.median(seen, axis=0) - self.centres, axis=1)
            k = int(distance.argmin())
            if distance[k] > self.radius[k]:
                out = "other" if len(seen) >= self.min_other else "unsure"
            elif distance[1 - k] - distance[k] < self.margin:
                out = "unsure"
            else:
                out = "AB"[k]
        self.cache[key] = out
        return out


def short_tracks(samples, polygon, cfg, size=(7680, 2160)):
    """``samples``: ``(frame, time, boxes[n,5], teams[n], colours[n], reads[n])`` in time order.

    Colours are square roots of :func:`appearance.shirt_colour`, or None. With
    ``cfg.metres`` each piece predicts where it goes from a motion model on the
    field, in metres; otherwise from its velocity in pixels.
    """
    ground = Ground(polygon, size) if cfg.metres or cfg.metres_join else None
    active, finished = [], []
    for frame, time, boxes, teams, colours, reads, *extra in samples:
        reads = crowded_reads(boxes, reads)
        if cfg.vote_clear:
            reads = [None if r is not None and r[2] else r for r in reads]
        elif cfg.crowded_weight != 1.0:
            reads = [
                (r[0], r[1] * cfg.crowded_weight, *r[2:])
                if r is not None and r[2]
                else r
                for r in reads
            ]
        kits = [None] * len(boxes)
        if extra and extra[0] is not None:
            # Kit features count for the piece's team only from uncrowded boxes.
            kits = [
                None if crowded(boxes, i) else extra[0][i] for i in range(len(boxes))
            ]
        spots = covs = [None] * len(boxes)
        if ground is not None and len(boxes):
            spots, covs = ground.measure(boxes, cfg.foot_noise)
        edge = [field_distance(polygon, b) for b in boxes]
        keep = [i for i, e in enumerate(edge) if e >= -cfg.edge_margin]

        def kept(p):
            age = time - p.times[-1]
            return age <= cfg.lost_seconds or (
                cfg.hide_seconds
                and age <= cfg.hide_seconds
                and p.covered is not None
                and time - p.covered <= COVER_GRACE
            )

        finished += [p for p in active if not kept(p)]
        active = [p for p in active if kept(p)]
        free = set(keep)
        waiting = list(range(len(active)))
        taken = {}  # box index -> active index that took it this frame
        offsets = {}
        if cfg.metres and active:
            ahead = [predicted(p, time - p.times[-1], cfg.accel) for p in active]
            # Only the motion moves the last box: its own ends stay the anchor, as
            # with pixel velocity, so foot jitter does not shift the head end too.
            there = ground.pixels([state[:2] for state, _ in ahead])
            here = ground.pixels([p.state[:2] for p in active])
            for a in range(len(active)):
                offsets[a] = there[a] - here[a]
        # Confident boxes choose first; weak boxes can only continue a track.
        for strong in (True, False):
            group = [i for i in free if (boxes[i][4] >= cfg.strong) == strong]
            if not group or not waiting:
                continue
            cost = np.full((len(waiting), len(group)), BLOCKED)
            for r, a in enumerate(waiting):
                piece = active[a]
                # A box made by splitting is a guess: match from the last real one.
                seen = piece.anchor()
                age = time - piece.times[seen]
                last, height, team = piece.boxes[seen], piece.height, piece.team()
                gate = min(cfg.max_gate, cfg.gate + cfg.gate_per_second * age)
                shirt = piece.colour(last=30)
                for c, i in enumerate(group):
                    box = boxes[i]
                    size = abs(np.log((box[3] - box[1]) / height))
                    if size > cfg.size_change:
                        continue
                    if team and teams[i] and team != teams[i].lstrip("~"):
                        continue
                    offset = offsets.get(a, piece.velocity * age)
                    box = own_edge(piece, box, offset, cfg)
                    miss = box_gap(last, box, offset) / height
                    if miss > gate:
                        continue
                    tint = colour_gap(shirt, colours[i]) or 0.0
                    if tint > cfg.colour_limit:
                        continue
                    surprise = 0.0
                    if cfg.physics and cfg.metres:
                        state, cov = ahead[a]
                        seen, seen_noise = spots[i], covs[i]
                        if box is not boxes[i]:
                            seen, seen_noise = (
                                v[0] for v in ground.measure(box, cfg.foot_noise)
                            )
                        spot, noise = steadier_spot(
                            ground, piece, box, state, cov, seen, seen_noise, cfg
                        )
                        surprise = mahalanobis(state, cov, spot, noise)
                        if cfg.physics_gate and surprise > cfg.physics_gate:
                            continue
                    cost[r, c] = (
                        miss
                        + 0.5 * size
                        + cfg.colour_weight * tint
                        + cfg.physics_weight * min(surprise, 2 * SURPRISE) / SURPRISE
                    )
            rows, cols = linear_sum_assignment(cost)
            matched = set()
            for r, c in zip(rows, cols, strict=True):
                if cost[r, c] >= BLOCKED:
                    continue
                i = group[c]
                piece = active[waiting[r]]
                if cfg.metres:
                    state, cov = ahead[waiting[r]]
                    read = own_edge(piece, boxes[i], offsets[waiting[r]], cfg)
                    seen, seen_noise = spots[i], covs[i]
                    if read is not boxes[i]:
                        seen, seen_noise = (
                            v[0] for v in ground.measure(read, cfg.foot_noise)
                        )
                    spot, noise = steadier_spot(
                        ground, piece, read, state, cov, seen, seen_noise, cfg
                    )
                    settle(piece, state, cov, spot, noise, cfg.top_speed)
                piece.add(
                    frame,
                    time,
                    boxes[i],
                    teams[i],
                    edge[i] >= 0,
                    colours[i],
                    reads[i],
                    spots[i],
                    kit=kits[i],
                )
                matched.add(waiting[r])
                taken[i] = waiting[r]
                free.discard(i)
            waiting = [a for a in waiting if a not in matched]
        if cfg.split_wide:
            waiting = split_wide_boxes(
                active, waiting, taken, boxes, offsets, frame, time, edge, cfg
            )
        if cfg.hide_seconds and cfg.metres:
            shown = [boxes[i] for i in keep]
            for a in waiting:
                piece = active[a]
                if hidden_behind(ends(piece.boxes[-1])[0] + offsets[a], shown):
                    piece.covered = time
        for i in sorted(free):
            if boxes[i][4] >= cfg.strong:
                piece = Piece(ground=ground)
                if ground is not None:
                    start_state(piece, spots[i], covs[i])
                piece.add(
                    frame,
                    time,
                    boxes[i],
                    teams[i],
                    edge[i] >= 0,
                    colours[i],
                    reads[i],
                    spots[i],
                    kit=kits[i],
                )
                active.append(piece)
    return [own_ends(p) for p in finished + active]


def own_ends(piece):
    """The piece without trailing boxes made by splitting: those are only guesses."""
    last = max(i for i, k in enumerate(piece.keys) if k is not None)
    if last == len(piece.keys) - 1:
        return piece
    cut = piece.part(0, last + 1)
    cut.velocity, cut.state, cut.cov = piece.velocity, piece.state, piece.cov
    return cut


def split_parts(box, ahead, behind_x, width, other_width):
    """Two boxes inside ``box``: ``width`` wide at the side of ``ahead`` (whose centre
    is compared with ``behind_x``) and ``other_width`` wide at the other side. The first
    keeps the vertical extent of ``ahead``, the second that of ``box``."""
    full = box[2] - box[0]
    width, other_width = min(width, 0.75 * full), min(other_width, 0.75 * full)
    if (ahead[0] + ahead[2]) / 2 < behind_x:
        mine = [box[0], ahead[1], box[0] + width, ahead[3], box[4]]
        theirs = [box[2] - other_width, box[1], box[2], box[3], box[4]]
    else:
        mine = [box[2] - width, ahead[1], box[2], ahead[3], box[4]]
        theirs = [box[0], box[1], box[0] + other_width, box[3], box[4]]
    return np.array(mine), np.array(theirs)


def inner_parts(box, ahead, there, width, other_width):
    """Split ``box`` into the detector's inner box (columns 7-10) and the rest beside
    it. The inner box goes to whichever prediction (``ahead`` for the unmatched
    piece, ``there`` for the taker) is closer to it. Returns the unmatched piece's
    part, the taker's part, and whether the unmatched piece got the inner box."""
    inner = np.array([*box[7:11], box[4]])
    centre = (inner[0] + inner[2]) / 2
    mine_inner = abs((ahead[0] + ahead[2]) / 2 - centre) < abs(
        (there[0] + there[2]) / 2 - centre
    )
    full = box[2] - box[0]
    left = centre < (box[0] + box[2]) / 2
    rest_width = min(
        0.75 * full,
        max(
            box[2] - inner[2] if left else inner[0] - box[0],
            other_width if mine_inner else width,
        ),
    )
    top, bottom = (box[1], box[3]) if mine_inner else (ahead[1], ahead[3])
    if left:
        rest = np.array([box[2] - rest_width, top, box[2], bottom, box[4]])
    else:
        rest = np.array([box[0], top, box[0] + rest_width, bottom, box[4]])
    return (inner, rest, True) if mine_inner else (rest, inner, False)


def predicted_box(piece):
    """Where a piece that has just taken a box was expected to be, from the entry
    before it and its velocity then."""
    if len(piece.boxes) < 2:
        return piece.boxes[-1][:4]
    step = piece.times[-1] - piece.times[-2]
    return piece.boxes[-2][:4] + np.tile(piece.before * step, 2)


def split_wide_boxes(active, waiting, taken, boxes, offsets, frame, time, edge, cfg):
    """Give unmatched pieces predicted inside a wide taken box their side of it.

    Returns the pieces still unmatched.
    """
    claims = []
    for a in waiting:
        piece = active[a]
        seen = piece.anchor()
        if time - piece.times[seen] > cfg.split_seconds:
            continue
        ahead = piece.boxes[seen].copy()
        ahead[:4] += np.tile(piece.velocity * (time - piece.times[seen]), 2)
        for i, c in taken.items():
            box, other = boxes[i], active[c]
            # The player behind stands higher and looks smaller, so the box over both
            # is taller than either: ask only that the predicted box lies mostly in it.
            if inside_share(ahead, box) < 0.6:
                continue
            if ahead[3] - ahead[1] < 0.5 * (box[3] - box[1]):
                continue
            if cfg.split_inner and (len(box) < 11 or np.isnan(box[7])):
                continue
            widths = (piece.end_width, other.end_width)
            if box[2] - box[0] < cfg.split_wide * max(widths):
                continue
            # Two pieces predicted at one spot follow one player: no split.
            there = predicted_box(other)
            if abs((ahead[0] + ahead[2] - there[0] - there[2]) / 2) < 0.25 * min(
                widths
            ):
                continue
            gap = box_gap(piece.boxes[seen], ahead, 0.0) / piece.height
            claims.append((gap, a, i, ahead))
    done, split = set(), set()
    for _, a, i, ahead in sorted(claims, key=lambda c: c[0]):
        if a in done or i in split:
            continue
        piece, other = active[a], active[taken[i]]
        there = predicted_box(other)
        key = None
        if cfg.split_inner:
            mine, theirs, inner_mine = inner_parts(
                boxes[i], ahead, there, piece.end_width, other.end_width
            )
            if inner_mine:  # a box the detector drew: it counts as a real sighting
                key = (round(float(mine[0]), 1), round(float(mine[1]), 1))
        else:
            mine, theirs = split_parts(
                boxes[i],
                ahead,
                (there[0] + there[2]) / 2,
                piece.end_width,
                other.end_width,
            )
        if box_gap(ahead, mine, 0.0) / piece.height > cfg.gate:
            continue
        other.reshape_last(theirs)
        piece.add(frame, time, mine, None, edge[i] >= 0, key=key)
        piece.velocity = piece.before  # a guess carries no news about motion
        done.add(a)
        split.add(i)
    return [a for a in waiting if a not in done]


def end_velocity(piece, at_end, seconds=0.6):
    """Robust velocity (px/s) over the last or first part of a piece."""
    # Times are in order, so only the end asked for is read: tracks can be game long.
    if at_end:
        lo, hi = bisect_left(piece.times, piece.times[-1] - seconds), len(piece.times)
    else:
        lo, hi = 0, bisect_right(piece.times, piece.times[0] + seconds)
    if hi - lo < 3:
        return np.zeros(2)
    times = np.asarray(piece.times[lo:hi])
    centre = np.array([ends(b).mean(axis=0) for b in piece.boxes[lo:hi]])
    slope = np.polyfit(times - times.mean(), centre, 1)[0]
    return slope


def field_offset(piece, at_end, reach, top_speed, seconds=0.6):
    """Pixel shift of a piece's foot after ``reach`` seconds along its field velocity,
    forward from its end or backward from its start, measured from that end box."""
    times = np.asarray(piece.times)
    pick = times >= times[-1] - seconds if at_end else times <= times[0] + seconds
    spots = np.array([s for s, p in zip(piece.spots, pick, strict=True) if p])
    edge = times[-1] if at_end else times[0]
    if len(spots) >= 3:
        centre = times[pick].mean()
        velocity, place = np.polyfit(times[pick] - centre, spots, 1)
        place = place + velocity * (edge - centre)
        speed = np.linalg.norm(velocity)
        if speed > top_speed:
            velocity *= top_speed / speed
    else:
        place, velocity = spots[-1 if at_end else 0], np.zeros(2)
    target = place + velocity * (reach if at_end else -reach)
    box = piece.boxes[-1] if at_end else piece.boxes[0]
    return piece.ground.pixels(target)[0] - ends(box)[0]


def field_fit(piece, at_end, cfg, seconds=0.6):
    """Field position at a piece end, velocity there, and the variance of that velocity
    along each axis pair, from a straight-line fit over ``seconds``."""
    times = np.asarray(piece.times)
    pick = times >= times[-1] - seconds if at_end else times <= times[0] + seconds
    spots = np.array([s for s, p in zip(piece.spots, pick, strict=True) if p])
    edge = times[-1] if at_end else times[0]
    box = piece.boxes[-1] if at_end else piece.boxes[0]
    _, noise = piece.ground.measure(np.append(box[:4], 1.0), cfg.foot_noise)
    if len(spots) < 3:  # velocity unknown: nothing to limit
        return spots[-1 if at_end else 0], np.zeros(2), noise[0], np.eye(2) * 1e6
    centre = times[pick].mean()
    velocity, place = np.polyfit(times[pick] - centre, spots, 1)
    place = place + velocity * (edge - centre)
    speed = np.linalg.norm(velocity)
    if speed > cfg.top_speed:
        velocity *= cfg.top_speed / speed
    spread = float(((times[pick] - centre) ** 2).sum())
    return place, velocity, noise[0], noise[0] / max(spread, 1e-3)


def beyond(excess, cov):
    """How many noise sigmas a shortfall vector ``excess`` is, along its direction."""
    size = np.linalg.norm(excess)
    if size == 0:
        return 0.0
    way = excess / size
    return size / np.sqrt(max(way @ cov @ way, 1e-9))


def impossible(a, b, gap, cfg, sigmas=3.0):
    """A join that needs a player faster than ``top_speed`` or a velocity change
    sharper than ``top_accel`` allows, beyond the noise of the two ends."""
    place_a, vel_a, noise_a, vnoise_a = field_fit(a, True, cfg)
    place_b, vel_b, noise_b, vnoise_b = field_fit(b, False, cfg)
    gap = max(gap, 0.0)
    move = place_b - place_a
    reach = cfg.top_speed * gap
    far = np.linalg.norm(move)
    if far > reach and beyond(move * (1 - reach / far), noise_a + noise_b) > sigmas:
        return True
    turn = vel_b - vel_a
    allowed = cfg.top_accel * gap
    size = np.linalg.norm(turn)
    return size > allowed and (
        beyond(turn * (1 - allowed / size), vnoise_a + vnoise_b) > sigmas
    )


def on_field(piece):
    """Whether a piece carries field spots to predict with."""
    return piece.ground is not None and all(s is not None for s in piece.spots)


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
        if far > 2 + 5 * max(gap, 0):
            return BLOCKED
        # Sooner is likelier, but over a game's gaps it must still stay below zero.
        wait = min(max(gap, 0), LONG_GAP) + 0.001 * max(gap - LONG_GAP, 0)
        return -1.0 + 0.001 * wait
    size = abs(np.log(b.start_height / a.end_height))
    if size > cfg.size_change + 0.1 * gap:
        return BLOCKED
    height = (a.end_height + b.start_height) / 2
    # Speed fades: a player rarely keeps one course for seconds.
    reach = 0.7 * (1 - np.exp(-gap / 0.7))
    if cfg.metres_join and on_field(a) and on_field(b):
        ahead = field_offset(a, True, reach, cfg.top_speed)
        behind = field_offset(b, False, reach, cfg.top_speed)
    else:
        ahead, behind = end_velocity(a, True) * reach, -end_velocity(b, False) * reach
    if cfg.physics and on_field(a) and on_field(b) and impossible(a, b, gap, cfg):
        return BLOCKED
    forward = box_gap(a.boxes[-1], b.boxes[0], ahead) / height
    back = box_gap(b.boxes[0], a.boxes[-1], behind) / height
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


def made_up(piece, i):
    """Whether entry ``i`` is a box made by splitting, not one the detector drew."""
    return len(piece.keys) > i and piece.keys[i] is None


def split_crossings(pieces, overlap, uncut=True):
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
                if uncut and (made_up(pieces[m], i) or made_up(pieces[n], j)):
                    continue  # a split box: who is who was decided by splitting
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
        # Only pieces on screen near this one can be the nearest player.
        others = [
            p
            for p in done + queue
            if p is not piece
            and p.frames[0] - 8 <= piece.frames[-1]
            and p.frames[-1] + 8 >= piece.frames[0]
        ]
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


def numbers_worn(pieces, cfg):
    """Each team's numbers by vote, and the time spans of the pieces wearing each."""
    roster, owners = defaultdict(set), defaultdict(list)
    for p in pieces:
        number, team = p.number(), p.team()
        if number and team:
            roster[team].add(number)
            if cfg.lone_exclusive:
                owners[team, number].append((p.times[0], p.times[-1]))
    return roster, owners


def join_pieces(pieces, cfg, looks=None):
    """Join pieces end to start, easiest first, refusing close calls."""
    pieces = sorted(pieces, key=lambda p: p.times[0])
    roster, owners = numbers_worn(pieces, cfg)

    def named(p):
        return p.shirt(
            roster,
            cfg.lone_read,
            cfg.lone_clear,
            owners,
            cfg.shirt_overlap,
            cfg.lone_raw,
        )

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
    # With shirt_defer, the passes run twice: first without long same-number joins.
    phases = [True, False] if cfg.shirt_defer else [False]
    for limit, deferring in [(x, d) for d in phases for x in [*steps, cfg.join_limit]]:
        while True:
            best = None
            for i, j in zip(*np.nonzero(cost < limit), strict=True):
                value = cost[i, j]
                if (
                    deferring
                    and value < 0
                    and pieces[j].times[0] - pieces[i].times[-1] > cfg.shirt_defer
                ):
                    continue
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
            alive[j] = False
            cost[j, :] = cost[:, j] = BLOCKED
            changed = {i}
            if cfg.roster_live:
                # The join may bring a new vote: who wears what, and so the names
                # of other pieces, can change.
                roster, owners = numbers_worn(
                    [p for p, on in zip(pieces, alive, strict=True) if on], cfg
                )
                for k in np.flatnonzero(alive):
                    name = named(pieces[k])
                    if name != pieces[k].known:
                        pieces[k].known = name
                        changed.add(int(k))
            a.known = named(a)
            # Only the changed pieces' rows and columns change.
            for c in changed:
                for k in np.flatnonzero(alive):
                    if k != c:
                        cost[c, k] = join_cost(pieces[c], pieces[k], cfg, looks)
                        cost[k, c] = join_cost(pieces[k], pieces[c], cfg, looks)
    return [p for p, keep in zip(pieces, alive, strict=True) if keep], joins


def gap_parts(track, piece):
    """``(before, after)``: ``track`` cut around the gap ``piece`` sits in, or None
    when ``piece`` does not fall inside one of its gaps."""
    times = np.asarray(track.times)
    k = int(np.searchsorted(times, piece.times[0]))
    if k == 0 or k == len(times) or times[k] <= piece.times[-1]:
        return None
    before, after = track.part(0, k), track.part(k, None)
    for part in (before, after):
        part.known = getattr(track, "known", None)
    return before, after


def splice_gaps(pieces, cfg, looks=None):
    """Put leftover unnamed pieces into gaps inside longer tracks.

    A same-number join can bridge a gap in which the player was tracked by a piece
    that never showed the number. Such a piece goes in when the join costs at both
    ends are under ``join_limit`` and each beats, by ``join_margin``, every other way
    of continuing either side: other pieces in the gap, and other tracks the piece
    could follow or lead into. Cheapest first; each splice changes the gaps.
    """
    joins = []
    while True:
        best = None
        free = [p for p in pieces if not getattr(p, "known", None)]
        for piece in free:
            for track in pieces:
                if track is piece or len(track.frames) <= len(piece.frames):
                    continue
                parts = gap_parts(track, piece)
                if parts is None:
                    continue
                before, after = parts
                into = join_cost(before, piece, cfg, looks)
                out = join_cost(piece, after, cfg, looks)
                limit = cfg.splice_limit or cfg.join_limit
                ends = [into < limit, out < limit]
                if not (any(ends) if cfg.splice_one_end else all(ends)):
                    continue
                rivals_in, rivals_out = [], []
                for other in pieces:
                    if other is piece or other is track:
                        continue
                    # Another piece that could carry on either side of the gap.
                    if before.times[-1] < other.times[0] < after.times[0]:
                        if not chained(piece, other):
                            rivals_in.append(join_cost(before, other, cfg, looks))
                    if before.times[-1] < other.times[-1] < after.times[0]:
                        if not chained(other, piece):
                            rivals_out.append(join_cost(other, after, cfg, looks))
                    # Another track the piece could follow or lead into instead.
                    rivals_in.append(join_cost(other, piece, cfg, looks))
                    rivals_out.append(join_cost(piece, other, cfg, looks))
                clear = [
                    ends[0]
                    and min(rivals_in, default=BLOCKED) - into >= cfg.join_margin,
                    ends[1]
                    and min(rivals_out, default=BLOCKED) - out >= cfg.join_margin,
                ]
                # Each end used must win clearly; an end that is unused (one-end
                # splices) must not be a clear loss to a rival either.
                if cfg.splice_one_end:
                    if not any(clear) or any(
                        e and not c for e, c in zip(ends, clear, strict=True)
                    ):
                        continue
                    value = min(v for v, e in zip((into, out), ends, strict=True) if e)
                elif not all(clear):
                    continue
                else:
                    value = into + out
                if best is None or value < best[0]:
                    best = (value, piece, track, into, out)
        if best is None:
            return pieces, joins
        _, piece, track, into, out = best
        order = np.argsort(list(track.times) + list(piece.times), kind="stable")
        for name in LISTS:
            both = getattr(track, name) + getattr(piece, name)
            setattr(track, name, [both[i] for i in order])
        pieces = [p for p in pieces if p is not piece]
        joins.append(
            {
                "from_frame": piece.frames[0],
                "to_frame": piece.frames[-1],
                "cost": round(
                    float(min(into, out) if cfg.splice_one_end else into + out), 3
                ),
                "by": "splice",
            }
        )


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
        pieces = split_crossings(pieces, cfg.crossing_overlap, cfg.split_uncut)
    # Off-field people and blips would only stand as false rivals.
    return [
        p
        for p in pieces
        if p.times[-1] - p.times[0] >= cfg.blip_seconds and np.mean(p.inside) >= 0.3
    ]


def track_clip(
    samples, polygon, cfg=None, join=True, looks=None, kits=None, joiner=None
):
    """``looks(piece, at_end)`` optionally tells teammates apart when joining.

    ``kits`` (``{"centres", "radius"}``, in the units of each sample's optional
    seventh entry, per-box kit features) lets ``cfg.piece_kits`` judge teams per piece.
    ``joiner`` (``(join, splice)``) replaces the joining steps for timelines too long
    to compare every piece with every other; see :mod:`long_join`.
    """
    cfg = cfg or Settings()
    if not join:
        return players_only(short_tracks(samples, polygon, cfg), cfg), []
    pieces = join_candidates(samples, polygon, cfg)
    judges = [None, None]
    if cfg.piece_kits and kits is not None:
        judges = [
            PieceKits(
                kits["centres"],
                kits["radius"],
                cfg.piece_kit_margin,
                cfg.piece_kit_boxes,
                cfg.piece_kit_other,
                final,
            )
            for final in (False, True)
        ]
    if cfg.piece_kit_joins:
        for p in pieces:
            p.judge = judges[0]
    if looks is not None and hasattr(looks, "prepare"):
        looks.prepare(pieces)
    join_all, splice_all = joiner or (join_pieces, splice_gaps)
    pieces, joins = join_all(pieces, cfg, looks)
    if cfg.splice:
        pieces, spliced = splice_all(pieces, cfg, looks)
        joins += spliced
    if cfg.gallery and looks is not None:
        pieces, matched = match_unnamed(pieces, cfg, looks)
        joins += matched
    if judges[1] is not None:
        for p in pieces:
            p.judge = judges[1]
    return players_only(pieces, cfg), joins
