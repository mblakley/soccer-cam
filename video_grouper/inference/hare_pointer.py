"""Ball finds by the Hare pointer: the ball detector looks only where a small whole-field model points.

At every ``LOOK``-th frame the Hare (:mod:`video_grouper.inference.hare_search`) searches the whole field and the
players are found at every ``PLAYERS_EVERY``-th look. When the whole recording has been searched, its finds are
scored again (:mod:`video_grouper.inference.hare_scorer`), and the ball detector then reads, at every look, only
the tiles that hold the best of them and the tile of its own best find of the look before. So the recording is read
twice. The finds go to the same framer as the detector's whole-field finds.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable, Generator
from typing import Any

import numpy as np

from video_grouper.inference.detr_detector import TILE
from video_grouper.inference.hare_scorer import rescore
from video_grouper.inference.hare_search import HareSearch

LOOK = 8  # frames between looks
PLAYERS_EVERY = 4  # looks between searches for players
PREVIOUS_FLOOR = 0.2  # a weaker find of the look before points at nothing
#: the least score a find of the window between two looks may have
WINDOW_SURE = 0.3
TOP = 12  # finds a look hands to the framer
#: a way's name -> how many of the Hare's best finds point at tiles
WAYS = {"b-hare2s-prev": 2, "b-hare1s-prev-fill": 1}
#: ways whose framer also chooses a track from the Hare's own finds, to stand in where the other has none
FILL_WAYS = ("b-hare1s-prev-fill",)

#: ``frames(wanted)`` yields ``(index, bgr)`` of the frames ``wanted(index)`` accepts, in order from the start, and
#: returns how many frames it decoded
Frames = Callable[[Callable[[int], bool]], Generator[tuple[int, np.ndarray], None, int]]


def best(rows: list, k: int) -> list:
    return sorted(rows, key=lambda r: -r[2])[:k]


def holding(origins: list[tuple[int, int]], x: float, y: float) -> int | None:
    """The tile that holds the point and whose centre is nearest to it."""
    inside = [
        (max(abs(x - ox - TILE / 2), abs(y - oy - TILE / 2)), i)
        for i, (ox, oy) in enumerate(origins)
        if ox <= x < ox + TILE and oy <= y < oy + TILE
    ]
    return min(inside)[1] if inside else None


def tiles_of_look(
    origins: list[tuple[int, int]], hare: list, previous: list, k: int
) -> list[tuple[int, int]]:
    """``hare``: the look's finds with their second scores; ``previous``: the detector's finds of the look before."""
    points = best(hare, k)
    points += [f for f in best(previous, 1) if f[2] >= PREVIOUS_FLOOR]
    held = {holding(origins, p[0], p[1]) for p in points} - {None}
    return [origins[i] for i in sorted(i for i in held if i is not None)]


def between(
    frames: Frames, search: Any, path: dict[int, tuple[float, float]]
) -> dict[int, list]:
    """A position halfway between two looks of a chosen ``path`` (by frame): the surest find of ``WINDOW_SURE`` or more in one
    crop centred where the path has the ball then. A frame without such a find is left out."""
    places = {}
    for t, at in path.items():
        if (after := path.get(t + LOOK)) is not None:
            places[t + LOOK // 2] = ((at[0] + after[0]) / 2, (at[1] + after[1]) / 2)
    offsets = search.offsets
    of_frame: dict[int, list[int]] = {}
    for t in places:
        for o in offsets:
            of_frame.setdefault(t + o, []).append(t)
    out: dict[int, list] = {}
    held: dict[int, np.ndarray] = {}
    with contextlib.closing(frames(lambda i: i in of_frame)) as reading:
        for i, bgr in reading:
            held[i] = bgr
            t = i - max(offsets)
            if t in places and all(t + o in held for o in offsets):
                at = places[t]
                sure: list[tuple] = [
                    f
                    for f in search.window({o: held[t + o] for o in offsets}, at)
                    if f[2] >= WINDOW_SURE
                    and max(abs(f[0] - at[0]), abs(f[1] - at[1])) <= search.crop / 2
                ]
                if sure:
                    surest = max(sure, key=lambda f: f[2])
                    out[t] = list(surest)
            for old in [j for j in held if j <= i - (max(offsets) - min(offsets))]:
                del held[old]
    return out


def counted(frames: Frames, counts: list[int]) -> Frames:
    """``frames``, noting in ``counts`` how many frames each finished reading decoded."""

    def reading(wanted):
        counts.append((yield from frames(wanted)))
        return counts[-1]

    return reading


def search_and_players(
    frames: Frames, search: HareSearch, persons: Callable[[np.ndarray], list]
) -> tuple[dict[int, list], dict[int, list], int]:
    """The first reading: the Hare's finds and the players of every look, and the number of looks."""
    offsets = search.offsets
    phases = {o % LOOK for o in offsets} | {0}
    first, last = min(offsets), max(offsets)
    pictures: dict[int, np.ndarray] = {}
    finds: dict[int, list] = {}
    people: dict[int, list] = {}
    boxes: list = []
    # closed here, so that a failing model lets go of the video at once
    with contextlib.closing(frames(lambda i: i % LOOK in phases)) as reading:
        for i, bgr in reading:
            pictures[i] = bgr
            if i % LOOK == 0:
                finds[i] = []
                if i % (LOOK * PLAYERS_EVERY) == 0:
                    boxes = [list(map(float, box)) for box in persons(bgr)]
                people[i] = boxes
            t = i - last
            if t % LOOK == 0 and all(t + o in pictures for o in offsets):
                finds[t] = search.search({o: pictures[t + o] for o in offsets})
            for old in [j for j in pictures if j <= i - (last - first)]:
                del pictures[old]
    return finds, people, len(finds)


def detect_tiles(
    frames: Frames,
    detector: Any,
    finds: dict[int, list],
    k: int,
    ran: Callable[[], None] = lambda: None,
) -> tuple[dict[int, list], float]:
    """The second reading: the detector on the tiles of every look. Returns its finds and the tiles a look."""
    rows_of: dict[int, list] = {}
    previous: list = []
    tiles = 0
    # closed here, so that a failing model lets go of the video at once
    with contextlib.closing(frames(lambda i: i % LOOK == 0)) as reading:
        for i, bgr in reading:
            if i not in finds:
                raise ValueError("hare: the two readings of the recording differ")
            origins = tiles_of_look(detector.origins, finds[i], previous, k)
            previous = detector.detect_tiles(bgr, origins)
            rows_of[i] = best(previous, TOP)
            tiles += len(origins)
            if origins:
                ran()
    if rows_of.keys() != finds.keys():
        raise ValueError("hare: the two readings of the recording differ")
    return rows_of, tiles / max(1, len(rows_of))


def run(
    frames: Frames,
    search: HareSearch,
    persons: Callable[[np.ndarray], list],
    detector: Any,
    weights: dict,
    fps: float,
    way: str,
    ran: Callable[[], None] = lambda: None,
) -> dict:
    """``{"frames": finds by look, "people": boxes by look, "tiles_a_look": mean, "decoded": frames of the
    recording, "scored_s": when the second reading began}``; a way of ``FILL_WAYS`` also
    gives ``"alone"``, the Hare's best ``TOP`` finds by its own score at every look."""
    counts: list[int] = []
    frames = counted(frames, counts)
    hare, people, looks = search_and_players(frames, search, persons)
    if not looks:
        raise ValueError("hare: the recording has no frames")
    scored = rescore(hare, search.polygon, weights, fps)
    second = time.monotonic()
    finds, tiles_a_look = detect_tiles(frames, detector, scored, WAYS[way], ran)
    if counts[0] != counts[1]:
        raise ValueError(
            f"hare: the two readings decoded {counts[0]} and {counts[1]} frames"
        )
    out = {
        "frames": finds,
        "people": people,
        "tiles_a_look": tiles_a_look,
        "decoded": counts[0],
        "scored_s": second,
        "hare_finds": {t: best(rows, TOP) for t, rows in hare.items()},
    }
    if way in FILL_WAYS:
        out["alone"] = out["hare_finds"]
    return out
