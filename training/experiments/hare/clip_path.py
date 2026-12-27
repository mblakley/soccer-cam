"""Choose the ball's path over a whole clip with the shared clip framer, from any finder's finds.

The shared framer (``solve_clip_framer``) looks at every find of the whole field at each look and picks
the best path afterwards, over the whole clip. The hare's film follows one small crop and decides as it
goes. This puts the finds of different finders through the same path chooser, so what differs is only the
finder (``--finds``) and how often it looked (``--every``). Players come from ``--players`` and are the
same for every finder.

Writes the files ``path_score`` reads: a receipt, the path, the outline and the clip's marks. A gap the
chooser bridged itself is marked ``interp``, so ``path_score`` treats it as a gap and fills it itself.
No video is decoded and no model runs. The seconds in the receipt are for choosing the path only; the
finder's own seconds are in its finds file.

Finds and players are read from a framer input (``frames`` and ``people`` in pixels), archived rows of a
clip or of half a game (both normalised), or ``clip_finds`` output. Several files, such as the two halves of
a game, are joined. A whole game is given with ``--game-dir`` in place of ``--case`` and ``--frame-map``.

Usage: python -m training.experiments.hare.clip_path --case CASE.json --frame-map MAP.json
       --field field_polygon.json --players ROWS.json --finds ROWS.json --every N --out DIR --require-clean
"""

import argparse
import contextlib
import json
import math
import time
from pathlib import Path

import numpy as np

from training.experiments.hare import run_version
from training.experiments.hare.common import doubtful_frames

TOP = 12  # finds a look keeps, as the shared framer does
SAME = 12  # px between two finders' finds of one thing
NEAR_Y = 1000  # px from the top of a 2160 px picture: near the camera from here down, as the marks are split
OUTSIDE_GAP_S = 10.0  # sightings beside the field this close in time are one passage
STRIKE_PX, STRIKE_ROUNDS, PLAYING = 60, 5, 12
CHECK_ROUNDS = 3  # how often a second finder looks at one tile on the chosen path
ASK_ROUNDS = 3  # how often a second finder is asked where the chosen path is in doubt
# The path chooser charges a find that lies far from the players (against spare balls). "off" charges nothing. "metres"
# has the limits the degrees have in the middle of an 11v11 field, but the same everywhere on it. "beside" is the charge
# of the product, but only for finds outside the field outline (beyond the line, no margin).
CROWD: dict[str, dict | None] = {
    "degrees": None,  # as in the product
    "off": {"play_lonely_deg": 360.0},
    "metres": {"play_lonely_m": 15.0, "play_center_m": 35.0},
    "beside": {"play_only_beside": True},
    # and what stays alone in one place on the field for a second (alone_rule.py chose it on Lakefront 06.07)
    "alone": {"play_only_beside": True, "play_alone_s": 1.0},
}


# The path chooser adds up its charges look by look (a missed look 2.1, a find -log(score)), but a new start costs a
# fixed 6.0 and 0.25 a degree. With half the looks a new start weighs twice as much. These are the released values
# for a look every 4 frames; ``restart_costs`` keeps the balance they have there at any other step.
RELEASED_EVERY = 4
RESTART = {"restart_cost": 6.0, "restart_deg_cost": 0.25}


def restart_costs(every: int) -> dict[str, float]:
    """The charges for a new start that weigh as much against the looks as in a search every 4 frames."""
    return {k: v * RELEASED_EVERY / every for k, v in RESTART.items()}


def read_rows(path) -> tuple[dict, dict]:
    """``({frame: finds}, {frame: player boxes})`` in source pixels; a finder's file has no players."""
    d = json.loads(Path(path).read_bytes())
    if "samples" in d:  # archived rows of a clip
        w, h = d["source_size"]
        frames = [s["native_frame"] for s in d["samples"]]
        balls = [s["ball_candidates"] for s in d["samples"]]
        boxes = [s["player_boxes"] for s in d["samples"]]
    elif "balls" in d:  # archived rows of half a game
        w, h = d["width"], d["height"]
        frames, balls, boxes = d["frames"], d["balls"], d["player_boxes"]
    else:
        people = {int(k): v for k, v in d.get("people", {}).items()}
        return {int(k): v for k, v in d["frames"].items()}, people
    finds = {
        int(t): [[b[0] * w, b[1] * h, b[2], b[3] * h] for b in rows]
        for t, rows in zip(frames, balls, strict=True)
    }
    people = {
        int(t): [[b[0] * w, b[1] * h, b[2] * w, b[3] * h] for b in rows]
        for t, rows in zip(frames, boxes, strict=True)
    }
    return finds, people


def read_case(case, frame_map) -> tuple[dict, dict]:
    """The clip's size, length and speed, and its marks in clip frames."""
    c = json.loads(Path(case).read_bytes())
    m = json.loads(Path(frame_map).read_bytes())
    rows = m["frames"]
    unit = m["time_base"][0] / m["time_base"][1]
    clip = {
        "game_id": c["game_id"],
        "source_sha256": m["source_sha256"],
        "size": tuple(c["source_frame_size"]),
        "n": len(rows),
        "fps": (len(rows) - 1) / ((rows[-1]["pts"] - rows[0]["pts"]) * unit),
    }
    unsure = doubtful_frames(c["game_id"])
    at = {r["g"]: i for i, r in enumerate(rows) if r["g"] not in unsure}
    marks = [
        {
            "frame": at[r["g"]],
            "state": r["state"],
            "source_xy": [r["x"], r["y"]] if r.get("x") is not None else None,
        }
        for r in c["labels"]
        if r["g"] in at
    ]
    return clip, {
        "provenance": {"source_sha256": clip["source_sha256"]},
        "samples": marks,
    }


def read_game(folder, with_marks: bool = True) -> tuple[dict, dict]:
    """The same for a whole recorded game, frames counted over all its segments.

    A search needs no marks, and a new game has none: ``with_marks=False`` does not open them."""
    from training.experiments.hare.film_score import load_marks  # noqa: PLC0415

    gj = json.loads((Path(folder) / "game.json").read_bytes())
    segments = gj["segments"]
    n = sum(int(s["frames"]) for s in segments)
    clip = {
        "game_id": gj["game_id"],
        "source_sha256": gj["game_id"],  # many files, so the game stands for them
        "size": (segments[0]["w"], segments[0]["h"]),
        "n": n,
        "fps": n / sum(int(s["frames"]) / float(s["fps"]) for s in segments),
    }
    marks = [
        {k: r.get(k) for k in ("frame", "state", "source_xy")}
        for r in (load_marks(folder, gj) if with_marks else ())
    ]
    return clip, {"provenance": {"source_sha256": gj["game_id"]}, "samples": marks}


def join(paths) -> tuple[dict, dict]:
    """The rows of several files, which may not cover the same frame twice."""
    finds: dict = {}
    people: dict = {}
    for path in paths:
        f, p = read_rows(path)
        if finds.keys() & f.keys():
            raise SystemExit(f"refused: {path} covers frames another file has")
        finds |= f
        people |= p
    return finds, people


def reference_finds(path, folder, frames) -> dict[int, list]:
    """The reference detector's saved finds of a game at ``frames``, or up to two frames beside them."""
    from training.data_prep.game_sidecars import seg_offsets  # noqa: PLC0415
    from training.experiments.hare.field_score import read_reference  # noqa: PLC0415

    gj = json.loads((Path(folder) / "game.json").read_bytes())
    if gj.get("video_rotation"):
        raise SystemExit("refused: reference finds of a rotated game are not checked")
    finds = read_reference(path, seg_offsets(gj["segments"]), sorted(frames))
    empty = sum(not f for f in finds.values())
    if empty > len(finds) / 2:
        raise SystemExit(
            f"refused: {path} has no find at {empty} of {len(finds)} looks"
        )
    return {t: [list(f) for f in rows] for t, rows in finds.items()}


def thin(finds: dict, people: dict, every: int, start: int = 0, top: int = TOP) -> tuple[dict, dict]:  # fmt: skip
    """The looks on every ``every``-th frame from ``start`` that both have, best finds first."""
    grid = sorted(t for t in finds.keys() & people.keys() if t % every == start)
    steps = set(np.diff(grid).tolist())
    # a game's halves may leave a hole between them
    if len(grid) < 2 or min(steps) != every:
        raise SystemExit(f"refused: no look every {every} frames, but steps {steps}")
    return (
        {str(t): sorted(finds[t], key=lambda r: -r[2])[:top] for t in grid},
        {str(t): people[t] for t in grid},
    )


def fewer_players(people: dict, every: int) -> dict:
    """The players of every ``every``-th look; the looks between keep the ones seen last. It begins anew after a hole between halves.
    With 0 nobody looks for players, and every look is without one."""
    if every == 0:
        return {t: [] for t in people}
    out, last, n, before = {}, None, 0, None
    step = min(np.diff([int(t) for t in people]), default=0)
    for t in people:
        n = 0 if before is not None and int(t) - before > step else n
        last, n, before = people[t] if n % every == 0 else last, n + 1, int(t)
        out[t] = last
    return out


def drop_spares(finds: dict, polygon, fps: float, seconds: float, edge: float) -> dict:
    """``finds`` without balls that lie still beside the field.

    A ball at rest on the field is the game ball; one that rests for ``seconds`` at the line or outside
    it is a spare (owner's rule, DECISIONS 2026-12-24). ``edge`` px inside the outline still count as the
    line, because outlines are drawn by hand. Still means finds of 0.2 or more within 8 px, never more
    than 2 s apart. A game ball waiting that long at the line is dropped too: the path then has a gap
    there and goes on when the ball is played.
    """
    from scipy.spatial import cKDTree  # noqa: PLC0415

    from training.experiments.hare.field_score import edge_px  # noqa: PLC0415

    seen = [(int(t), *f[:2]) for t, rows in finds.items() for f in rows if f[2] >= 0.2]
    if not seen:
        return finds
    when = np.array([f[0] for f in seen]) / fps
    tree = cKDTree(np.array([f[1:] for f in seen], float))
    outline = np.asarray(polygon, np.float32)

    def spare(t: float, f) -> bool:
        if edge_px(outline, f) >= edge:
            return False
        times = np.unique(when[tree.query_ball_point(f[:2], 8)])
        runs = np.split(times, np.flatnonzero(np.diff(times) > 2) + 1)
        return any(
            len(run) and run[0] - 2 <= t <= run[-1] + 2 and run[-1] - run[0] >= seconds
            for run in runs
        )

    return {
        t: [f for f in rows if not spare(int(t) / fps, f)] for t, rows in finds.items()
    }


def doubt_heads(finds: dict, people: dict, weight: float) -> tuple[dict, int]:
    """``finds`` with the score of those on a player's head times ``weight``, and how many those are.

    A head is the top 30% of a player's box. A find lower down on another player keeps its score: the ball
    may be at that player's feet. Heads are doubted, not dropped, because a ball passes in front of them.
    """

    def head(f, boxes) -> bool:
        heights = [
            (f[1] - y1) / (y2 - y1)
            for x1, y1, x2, y2 in boxes
            if y2 > y1
            and abs(f[0] - (x1 + x2) / 2) <= 0.65 * (x2 - x1)
            and -0.08 <= (f[1] - y1) / (y2 - y1) <= 1.05
        ]
        return bool(heights) and max(heights) < 0.3

    out, count = {}, 0
    for t, rows in finds.items():
        boxes = [b[:4] for b in people.get(t, [])]
        on = [head(f, boxes) for f in rows]
        count += sum(on)
        out[t] = [
            [*f[:2], f[2] * weight, *f[3:]] if h else f
            for f, h in zip(rows, on, strict=True)
        ]
    return out, count


def charge_outside(
    finds: dict, polygon, weight: float, edge: float
) -> tuple[dict, int]:
    """``finds`` with the score of those more than ``edge`` px outside the field times ``weight``, and their number.

    The path chooser pays minus the logarithm of a score, so this is a charge of ``-log(weight)`` a look: a second
    ball that people play with beside the field costs more than the game ball. It is not a ban, because a high ball
    over the far line is drawn outside the outline too, and a ball that went out is followed to where it lies.
    """
    from training.experiments.hare.field_score import edge_px  # noqa: PLC0415

    outline = np.asarray(polygon, np.float32)
    out, count = {}, 0
    for t, rows in finds.items():
        beyond = [edge_px(outline, f) < -edge for f in rows]
        count += sum(beyond)
        out[t] = [
            [*f[:2], f[2] * weight, *f[3:]] if b else f
            for f, b in zip(rows, beyond, strict=True)
        ]
    return out, count


def passages_outside(path: dict, polygon, fps: float) -> list[list[tuple]]:
    """The passages of a path beside the field, as lists of its sightings ``(frame, x, y)``.

    Two sightings outside the outline belong to one if they are at most ``OUTSIDE_GAP_S`` apart, with none inside
    between them. ``path`` is what ``choose`` returns; places it bridged itself are no sightings."""
    from training.experiments.hare.field_score import edge_px  # noqa: PLC0415

    outline = np.asarray(polygon, np.float32)
    out: list[list[tuple]] = []
    was_outside = False
    for t in sorted(map(int, path)):
        x, y, source = path[str(t)]
        if source == "interp":
            continue
        outside = edge_px(outline, (x, y)) < 0
        if outside:
            if was_outside and t - out[-1][-1][0] <= OUTSIDE_GAP_S * fps:
                out[-1].append((t, x, y))
            else:
                out.append([(t, x, y)])
        was_outside = outside
    return out


def strike(finds: dict, path: dict, playing: set[int], polygon, fps, seconds):
    """``finds`` without those the path followed beside the field for longer than ``seconds``, and these passages.

    Only while the game goes on: ``playing`` are the looks with twelve or more players on the field, and at least half
    of a passage's sightings must be among them. A find is what the path followed if it lies outside the outline within
    ``STRIKE_PX`` of the passage, taken straight from sighting to sighting.
    """
    from training.experiments.hare.field_score import edge_px  # noqa: PLC0415

    outline = np.asarray(polygon, np.float32)
    struck, left = [], dict(finds)
    for passage in passages_outside(path, polygon, fps):
        when, x, y = map(np.array, zip(*passage, strict=True))
        if when[-1] - when[0] <= seconds * fps:
            continue
        if 2 * sum(int(t) in playing for t in when) < len(when):
            continue
        count = 0
        for t in (t for t in finds if when[0] <= int(t) <= when[-1]):
            at = np.interp(int(t), when, x), np.interp(int(t), when, y)
            keep = [
                f
                for f in left[t]
                if np.hypot(f[0] - at[0], f[1] - at[1]) > STRIKE_PX
                or edge_px(outline, f) >= 0
            ]
            count += len(left[t]) - len(keep)
            left[t] = keep
        if count:
            struck.append(
                {
                    "first": int(when[0]),
                    "last": int(when[-1]),
                    "seconds": float(when[-1] - when[0]) / fps,
                    "finds": count,
                    "path": [[int(t), float(u), float(v)] for t, u, v in passage],
                }
            )
    return left, struck


def ask_where_in_doubt(finds: dict, path: dict, other: dict, passes, fps, reach, run=1):
    """``finds`` with the second finder's at the looks where ``path`` is in doubt (``watch.doubts``), and why at each.
    With ``run`` 3 also at the looks beside each, so that the chooser can link them.
    ``passes``: the looks the second finder has seen already, before or after the path was chosen; none is asked again."""
    from training.experiments.hare.watch import doubts  # noqa: PLC0415

    seen = {int(t): (x, y) for t, (x, y, how) in path.items() if how == "chosen"}
    looks = [int(t) for t in finds]
    why = doubts(seen, looks, fps, reach)
    step = min(np.diff(sorted(looks)))
    for t, w in list(why.items()):
        for k in range(1, run // 2 + 1):
            for beside in (t - k * step, t + k * step):
                if str(beside) in finds:
                    why.setdefault(int(beside), w)
    new = {str(t): w for t, w in why.items() if t not in passes}
    if missing := new.keys() - other.keys():
        raise SystemExit(f"refused: no finds to ask for at {len(missing)} looks")
    return finds | {t: other[t] for t in new}, new


def repair(finds: dict, path: dict, starts, hare: dict, passes, grid, fps, close):
    """``finds`` with what the first finder sees around every find of the looks ``starts`` that ``path`` does not go through
    (``watch.follower``), and what that costs. ``hare``: its finds over the whole field; ``passes``: the second finder's looks."""
    from training.experiments.hare.watch import START, follower  # noqa: PLC0415

    looks = sorted(map(int, finds))
    rows = {t: finds[str(t)] if t in passes else hare.get(str(t), []) for t in looks}
    places = {int(t): xy[:2] for t, xy in path.items()}
    out, cost = dict(finds), {"followers": 0, "crops": 0, "looks": 0}
    for t in sorted(starts):
        for f in rows[t]:
            if f[2] < START or t in places and close(f, places[t]):
                continue
            seen, crops, n = follower(rows, looks, grid, fps, t, f, places, close)
            cost = {"followers": cost["followers"] + 1, "crops": cost["crops"] + crops, "looks": cost["looks"] + n}  # fmt: skip
            for u, more in seen.items():
                have = out[str(u)]
                out[str(u)] = sorted(have + [m for m in more if m not in have], key=lambda r: -r[2])[:TOP]  # fmt: skip
    return out, cost


def look_between(finds, people, path: dict, other: dict, every: int, fps: float):
    """``finds`` and ``people`` with a look more in the middle of every two, and what these are.

    There the second finder sees one tile centred on the place ``path`` has at that frame, as ``game_table.load`` fills it in:
    ``other`` has its finds over the whole field. Without a place no tile is seen and the look is empty. The players are the ones seen
    last. A hole between two halves gets no look."""
    from training.experiments.hare.between_looks import TILE_PX  # noqa: PLC0415
    from training.experiments.hare.game_table import BRIDGE_S  # noqa: PLC0415
    from training.experiments.hare.path_score import fill  # noqa: PLC0415

    seen = sorted(int(t) for t, p in path.items() if p[2] != "interp")
    xy = np.array([path[str(t)][:2] for t in seen], float).reshape(-1, 2)
    places = fill(seen, xy, max(map(int, finds)) + 1, round(BRIDGE_S * fps))
    new = [int(t) + every // 2 for t in finds if str(int(t) + every) in finds]
    if missing := [t for t in new if t not in other]:
        raise SystemExit(f"refused: no finds at {len(missing)} looks between, the first {missing[0]}")  # fmt: skip
    rows, seen_last, empty = dict(finds), dict(people), 0
    for t in new:
        x, y = places[t]
        empty += bool(np.isnan(x))
        there = [f for f in other[t] if abs(f[0] - x) <= TILE_PX and abs(f[1] - y) <= TILE_PX]  # fmt: skip
        rows[str(t)] = sorted(there, key=lambda f: -f[2])[:TOP]
        seen_last[str(t)] = people[str(t - every // 2)]
    did = {"looks": len(new), "without a place": empty, "without a find": sum(not rows[str(t)] for t in new)}  # fmt: skip
    order = sorted(rows, key=int)
    return {t: rows[t] for t in order}, {t: seen_last[t] for t in order}, did


def together(first: dict, second: dict) -> dict:
    """The finds of two finders. Two within ``SAME`` px are one, at the place of the surer finder, with the
    score 1 - (1 - a)(1 - b). A frame that only one of them searched has that one's finds."""
    out = {}
    for t in first.keys() | second.keys():
        rows = [list(f) for f in first.get(t, [])]
        own = len(rows)
        used = set()
        for f in sorted(second.get(t, []), key=lambda r: -r[2]):
            near = [
                (np.hypot(r[0] - f[0], r[1] - f[1]), i)
                for i, r in enumerate(rows[:own])
                if i not in used
            ]
            gap, i = min(near, default=(np.inf, -1))
            if gap > SAME:
                rows.append(list(f))
                continue
            used.add(i)
            score = 1 - (1 - rows[i][2]) * (1 - f[2])
            surer, other = (rows[i], f) if rows[i][2] >= f[2] else (f, rows[i])
            size = surer[3:] or other[3:]  # one finder does not say how large it is
            rows[i] = [*surer[:2], score, *size]
        out[t] = rows
    return out


def near_and_far(near: dict, far: dict, height: int) -> dict:
    """One finder's finds near the camera and another's beyond, at the looks both have.

    Their scores are taken as they are, though 0.5 does not mean the same for two finders."""
    line = NEAR_Y * height / 2160
    return {
        t: [list(f) for f in near[t] if f[1] >= line]
        + [list(f) for f in far[t] if f[1] < line]
        for t in near.keys() & far.keys()
    }


# Framings to compare; the ball path is the same in all. The product's own shows 36 to 66 degrees and lets
# 4% of the picture lie outside the recording. These may come closer when play is far away, keep the picture
# inside the recording (wider than 54 degrees does not fit in it near the ends of a field), and hold the ball
# a little above the middle.
CLOSER = {
    "lens_max_deg": 54.0,
    "max_blank": 0.0,
    "blank_margin_deg": 0.5,
    "tilt_aim": 0.15,
    "tilt_dead_zone": 0.2,
}
# each replaces values of the product's wider view; "wide45" is that view itself, the default until 2026-12-24
FRAMINGS = {
    "wide45": {},
    "close28": {"lens_min_deg": 28.0, **CLOSER},
    "close22": {"lens_min_deg": 22.0, **CLOSER},
    # 32 m of field around the ball in place of 45 m
    "tight22": {"lens_min_deg": 22.0, "view_width_m": 32.0, **CLOSER},
}
# The same, with a far ball at mid-height and a near one in the lower half, players behind it in view.
FRAMINGS["middle22"] = FRAMINGS["tight22"] | {
    "tilt_aim": 0.0,
    "tilt_aim_near": -0.25,
    "tilt_dead_zone": 0.1,
}


@contextlib.contextmanager
def without_floor():
    """The chooser drops finds under 0.05 of a finder's own score. For finds that carry another number as their score it drops none."""
    from video_grouper.inference import experiment_framer  # noqa: PLC0415

    was, experiment_framer.FLOOR = experiment_framer.FLOOR, 0.0
    try:
        yield
    finally:
        experiment_framer.FLOOR = was


@contextlib.contextmanager
def fixed_by_strength():
    """The chooser first deletes the finds that stay at one spot longer than a ball rests, from the weakest find on. Here a find of
    ``CLEAR`` or more is deleted only if such finds alone make a fixed thing, so weak finds around a ball at rest do not take it along.
    Yields how many finds were spared."""
    from video_grouper.inference import experiment_framer  # noqa: PLC0415

    was, told = experiment_framer.fixed_response_rows, {"strong": CLEAR, "spared": 0}

    def marked(times, frames, height, **how):
        every = was(times, frames, height, **how)
        alone = was(times, frames, height, **{**how, "floor": CLEAR})
        out = []
        for rows, m, s in zip(frames, every, alone, strict=True):
            sure = np.asarray(rows, float).reshape(-1, 3)[:, 2] >= CLEAR
            told["spared"] += int((m & sure & ~s).sum())
            out.append(np.where(sure, s, m))
        return out

    experiment_framer.fixed_response_rows = marked
    try:
        yield told
    finally:
        experiment_framer.fixed_response_rows = was


@contextlib.contextmanager
def without_camera():
    """The ball's path alone: the camera's lens, pan and tilt stay at one value and are not worked out.

    The planner chooses the ball's path first and plans the camera from it afterwards, so the path is the same. The
    camera written with it means nothing; the receipt says so and ``game_table`` refuses it."""
    from video_grouper.inference import experiment_framer  # noqa: PLC0415

    def still(tiers, lo, hi, *_, **__):
        return np.clip(np.zeros(len(lo)), lo, hi)

    def free(polygon, width, height, pan, lens, lo, hi, *_, **__):
        return np.full(len(pan), lo), np.full(len(pan), hi)

    was = experiment_framer.l1_path_chunked, experiment_framer.blank_bounds
    experiment_framer.l1_path_chunked, experiment_framer.blank_bounds = still, free
    try:
        yield
    finally:
        experiment_framer.l1_path_chunked, experiment_framer.blank_bounds = was


# a find of the path under WEAK that it comes to by a restart, or more than BREAK_S after the one before, must be confirmed: of the next
# LOOKS_ON looks the path is on finds linked to it at SEEN_AGAIN or more, at one or more of them within SAME_PX of a find of the Hare
WEAK, BREAK_S, LOOKS_ON, SEEN_AGAIN, SAME_PX, WARY_ROUNDS = 0.3, 1.0, 3, 2, 60.0, 100
# a find outside the field's outline is in doubt under this, wherever it stands, and must also move to be confirmed
CLEAR = 0.5


def widths_outside(places, polygon, size) -> np.ndarray:
    """How wide the ball should be at each place outside the outline, px; 0 for a place inside it or on it. Where the outline does not say
    how wide, it is the width at its nearest point."""
    import cv2  # noqa: PLC0415

    from training.experiments.hare.scoreboard import (  # noqa: PLC0415
        LEAST_PX,
        widths_at,
    )

    places = np.asarray(places, float).reshape(-1, 2)
    ring, out = np.asarray(polygon, np.float32).reshape(-1, 1, 2), np.zeros(len(places))
    far = np.array([cv2.pointPolygonTest(ring, (float(x), float(y)), False) < 0 for x, y in places], bool)  # fmt: skip
    if not far.any():
        return out
    out[far] = widths_at(places[far], polygon, size)
    if (unknown := np.flatnonzero(np.isnan(out))).size:
        a = np.asarray(polygon, float)
        along = np.roll(a, -1, 0) - a
        at = []
        for p in places[unknown]:
            share = np.clip(((p - a) * along).sum(1) / np.maximum((along**2).sum(1), 1e-9), 0, 1)  # fmt: skip
            near = a + share[:, None] * along
            at.append(near[np.hypot(*(near - p).T).argmin()])
        out[unknown] = np.nan_to_num(widths_at(at, polygon, size), nan=LEAST_PX)
    return out


def unconfirmed(times, rows, choice, links, hare, outside=None) -> list[tuple[int, int]]:  # fmt: skip
    """The finds of the path, as (look, find), that are in doubt and not confirmed. The ones linked behind such a find are looked at as
    if the path came to each afresh. ``hare``: the places of the other finder at every look. The looks after half-time confirm nothing
    before it, although the chooser may link over it. ``outside``: ``widths_outside`` of every look's finds; one outside under ``CLEAR`` is in
    doubt wherever it stands, must also have moved by more than that width, and the looks that confirm it are confirmed with it."""
    on, out, gone = np.flatnonzero(np.asarray(choice) >= 0), [], False
    with_it: set[int] = set()
    reach = (LOOKS_ON + 0.5) * min(np.diff(times), default=0)

    def met(k):
        return len(hare[k]) and np.hypot(*(np.asarray(hare[k], float)[:, :2] - rows[k][choice[k], :2]).T).min() <= SAME_PX  # fmt: skip

    for n, k in enumerate(on):
        fresh = n == 0 or not links[k] or times[k] - times[on[n - 1]] > BREAK_S or gone
        gone = False
        score, wide = rows[k][choice[k], 2], outside[k][choice[k]] if outside else 0.0
        if fresh and score < WEAK or wide and score < CLEAR:
            after = []
            for m in on[n + 1 :]:
                if times[m] - times[k] > reach or not links[m]:
                    break
                after.append(m)
            gone = not (len(after) >= SEEN_AGAIN and any(met(m) for m in after))
            if wide and not gone:
                m = after[-1]
                gone = np.hypot(*(rows[m][choice[m], :2] - rows[k][choice[k], :2])) <= wide  # fmt: skip
                with_it |= set() if gone else set(after)
            gone = gone and k not in with_it
        if gone:
            out.append((int(k), int(choice[k])))
    return out


@contextlib.contextmanager
def wary(hare: dict[int, list], field=None):
    """The chooser takes up no find that ``unconfirmed`` names: such finds are taken off its list and the path is chosen again, until none
    is left. Only the choice is done again; the camera is planned once, from the last path. Gives what it did. ``field``: the outline and the
    size of the picture, if finds outside it are to be confirmed too."""
    from video_grouper.inference import experiment_framer  # noqa: PLC0415

    was, looks, did = experiment_framer.track_ball, sorted(hare), {}
    places = [hare[t] for t in looks]

    def careful(times, rows, *more, **options):
        if len(times) != len(looks) or options.get("play_zone_support") is not None:
            raise SystemExit("refused: --wary is for the whole game and one finder")
        choice, links = was(times, rows, *more, **options)
        first = np.array(choice)
        rest = [np.arange(len(r)) for r in rows]
        tick, taken, again = time.time(), [], 0
        outside = None
        if field and any(map(len, rows)):
            every = np.concatenate([np.asarray(r, float).reshape(len(r), -1)[:, :2] for r in rows if len(r)])  # fmt: skip
            outside = np.split(widths_outside(every, *field), np.cumsum([len(r) for r in rows])[:-1])  # fmt: skip
        while (bad := unconfirmed(times, rows, choice, links, places, outside)) and again < WARY_ROUNDS:  # fmt: skip
            for k, i in bad:
                rest[k] = rest[k][rest[k] != i]
                taken.append([looks[k], *map(float, rows[k][i, :3])])
            short, links = was(times, [r[i] for r, i in zip(rows, rest, strict=True)], *more, **options)  # fmt: skip
            choice = np.array([i[c] if c >= 0 else -1 for c, i in zip(short, rest, strict=True)])  # fmt: skip
            again += 1
        if bad:
            raise SystemExit(f"refused: --wary still finds {len(bad)} unconfirmed finds after {again} rounds")  # fmt: skip
        on = np.flatnonzero(choice >= 0)
        steps = [k for a, k in zip(on, on[1:], strict=False) if links[k] and times[k] - times[a] <= BREAK_S and rows[k][choice[k], 2] < WEAK
                 and np.hypot(*(rows[k][choice[k], :2] - rows[a][choice[a], :2])) > 280]  # fmt: skip
        did.update({
            "rounds": again, "taken off": taken, "seconds": time.time() - tick,
            "looks without a find before and after": [int((c < 0).sum()) for c in (first, choice)],
            "weak finds a linked step of over 280 px away": [looks[k] for k in steps],
            "finds outside the outline before and after": outside and [sum(bool(outside[k][c]) for k, c in enumerate(cs) if c >= 0) for cs in (first, choice)],
        })  # fmt: skip
        return choice, links

    experiment_framer.track_ball = careful
    try:
        yield did
    finally:
        experiment_framer.track_ball = was


@contextlib.contextmanager
def filling(places: dict[int, tuple]):
    """The ball's track with ``places`` = {look: (x, y)} put in, once it is chosen and before the camera is planned from it. For the
    camera a place put in is as good as a find."""
    from video_grouper.inference import continuity_recovery  # noqa: PLC0415

    was = continuity_recovery.recover_track

    def put_in(frames, *more, **options):
        xy, sure, events = was(frames, *more, **options)
        xy, sure = np.array(xy, float), np.array(sure, float)
        for i, t in enumerate(frames):
            if int(t) in places:
                xy[i], sure[i] = places[int(t)], 1.0
        return xy, sure, events

    continuity_recovery.recover_track = put_in
    try:
        yield
    finally:
        continuity_recovery.recover_track = was


def across(frames, times, xy, sure, hold_s: float, hold=False) -> tuple:
    """A track with a straight line over every hole between two places, however long, and as sure there as the framer is of a hole it
    bridges itself. A hole with a longer step between looks in it, as at half-time, stays one; with ``hold`` its looks up to that
    step stay at the last place and those after it stand at the next one. Also which looks were given a place."""
    xy, sure = np.array(xy, float), np.array(sure, float)
    given = np.zeros(len(xy), bool)
    frames, times = np.asarray(frames), np.asarray(times, float)
    have, step = np.flatnonzero(np.isfinite(xy).all(1)), min(np.diff(frames), default=0)
    for a, b in zip(have[:-1], have[1:], strict=True):
        if b - a == 1 or np.diff(frames[a : b + 1]).max() > step:
            continue
        k = np.arange(a + 1, b)
        since, left = times[k] - times[a], times[b] - times[k]
        xy[k] = xy[a] + (since / (times[b] - times[a]))[:, None] * (xy[b] - xy[a])
        sure[k] = np.maximum(0.3, 1.0 - np.minimum(since, left) / hold_s)
        given[k] = True
    if hold and len(have):
        breaks = np.flatnonzero(np.diff(frames) > step) + 1
        for part in np.split(np.arange(len(xy)), breaks):
            here = np.intersect1d(part, have)
            for k in part[~np.isin(part, have) & ~given[part]] if len(here) else []:
                xy[k], sure[k] = xy[here[0] if k < here[0] else here[-1]], 0.3
                given[k] = True
    return xy, sure, given


@contextlib.contextmanager
def aiming(how: str, people: dict, size, path: dict):
    """What the camera is given in a hole of the ball's track: ``line``, the straight line between the places on both sides, or ``mid``,
    halfway between that and the middle of the players, which is taken on a straight line between the looks with players. A hole is
    where the finished ``path`` is on no find and the framer has no place, or holds the camera at an earlier one; a hole it goes
    over in a straight line itself is none. At the ends of a half the camera does as the framer has it, but without a single player
    in ``people``, whom it would turn to, it stays at the last place. Gives the looks that got a place."""
    from video_grouper.inference import continuity_recovery  # noqa: PLC0415
    from video_grouper.inference.experiment_framer import (  # noqa: PLC0415
        players_center,
    )

    was = continuity_recovery.recover_track

    looks: list[int] = []

    def put_in(frames, times, active, positions, *more, **options):
        xy, sure, events = was(frames, times, active, positions, *more, **options)
        cfg, was_xy, was_sure = options["track_cfg"], np.array(xy, float), sure
        xy = was_xy.copy()
        found = np.array([path.get(str(int(t)), ("", "", ""))[2] == "chosen" for t in frames])  # fmt: skip
        xy[~found & ~(xy == positions).all(1)] = np.nan  # held, or lost
        xy, sure, given = across(
            frames, times, xy, sure, cfg.interp_max_s, not any(people.values())
        )
        if how == "mid" and given.any():
            boxes = [np.asarray(people.get(str(int(t))) or [], float).reshape(-1, 4) / [*size, *size] for t in frames]  # fmt: skip
            middle = players_center(boxes, *size, options["polygon"] if cfg.play_zone_cost > 0 else None)  # fmt: skip
            known = np.isfinite(middle).all(1)
            if not known.any():
                raise SystemExit("refused: --aim mid without a single player")
            there = np.stack([np.interp(frames, np.asarray(frames)[known], middle[known, i]) for i in (0, 1)], 1)  # fmt: skip
            xy[given] = (xy[given] + there[given]) / 2
        looks[:] = np.asarray(frames)[given].tolist()
        return np.where(given[:, None], xy, was_xy), np.where(given, sure, was_sure), events  # fmt: skip

    continuity_recovery.recover_track = put_in
    try:
        yield looks
    finally:
        continuity_recovery.recover_track = was


# where the ball left the field: the last find is at most EXIT_PX from the outline and none follows for GONE_S; the camera stays there until
# LEAD_S before the next ON_AGAIN looks in a row on a find, at most HOLD_S, as sure as the framer is of the holds it makes itself
EXIT_PX, GONE_S, ON_AGAIN, LEAD_S, HOLD_S, HELD_SURE = 150.0, 2.0, 3, 1.0, 60.0, 0.35


def exits(frames, times, on, xy, polygon) -> list[dict]:
    """The holds of a track. ``on``: whether each look is on a find, ``xy`` its place. Each has the look it holds at (``from``), its
    ``place``, the looks held (``held``), those that already have the place the ball comes back at (``ahead``), and ``back``, the first of
    the looks on a find that end it, or None. No hold goes over a break in the looks. All looks are positions in ``frames``."""
    import cv2  # noqa: PLC0415

    frames, times = np.asarray(frames), np.asarray(times, float)
    on, outline = np.asarray(on, bool), np.asarray(polygon, np.float32)
    step, out = min(np.diff(frames), default=0), []
    for part in np.split(np.arange(len(frames)), np.flatnonzero(np.diff(frames) > step) + 1):  # fmt: skip
        found = part[on[part]]
        runs = [k for k in found if k + ON_AGAIN - 1 <= part[-1] and on[k : k + ON_AGAIN].all()]  # fmt: skip
        ready = -1
        for n, a in enumerate(found):
            after = found[n + 1] if n + 1 < len(found) else None
            if a < ready or times[part[-1] if after is None else after] - times[a] < GONE_S - 1e-6:  # fmt: skip
                continue
            place = tuple(map(float, xy[a]))
            if abs(cv2.pointPolygonTest(outline, place, True)) > EXIT_PX:
                continue
            back = next((k for k in runs if k > a), None)
            looks = np.arange(a + 1, part[-1] + 1 if back is None else back)
            looks = looks[times[looks] - times[a] <= HOLD_S + 1e-6]
            ahead = times[looks] >= (
                np.inf if back is None else times[back] - LEAD_S - 1e-6
            )
            out.append({"from": int(a), "place": place, "held": looks[~ahead].tolist(), "ahead": looks[ahead].tolist(),
                        "back": None if back is None else int(back)})  # fmt: skip
            ready = len(frames) if back is None else back
    return out


@contextlib.contextmanager
def holding(near_back=False):
    """The camera is held where the ball left the field (``exits``). Only what the camera is given changes, after the path is chosen.
    ``near_back``: a hold is kept only where the ball is found again, three looks in a row, at most EXIT_PX from the place held; it is a
    sign that the ball really was out, and it needs the recording's later looks. Gives the holds, in frames."""
    from video_grouper.inference import continuity_recovery  # noqa: PLC0415

    was, done = continuity_recovery.recover_track, []

    def put_in(frames, times, active, positions, confidence, **options):
        xy, sure, events = was(frames, times, active, positions, confidence, **options)
        xy, sure = np.array(xy, float), np.array(sure, float)
        holds = exits(frames, times, np.asarray(confidence) >= 1.0, positions, options["polygon"])  # fmt: skip
        if near_back:
            holds = [h for h in holds if h["back"] is not None and math.dist(h["place"], positions[h["back"]]) <= EXIT_PX]  # fmt: skip
        for h in holds:
            xy[h["held"]] = h["place"]
            if h["ahead"]:
                xy[h["ahead"]] = positions[h["back"]]
            sure[h["held"] + h["ahead"]] = HELD_SURE
            named = {k: [int(frames[i]) for i in h[k]] for k in ("held", "ahead")}
            done.append({"from": int(frames[h["from"]]), "place": h["place"], **named,
                         "back": None if h["back"] is None else int(frames[h["back"]]),
                         "back at": None if h["back"] is None else [float(v) for v in positions[h["back"]]]})  # fmt: skip
        return xy, sure, events

    continuity_recovery.recover_track = put_in
    try:
        yield done
    finally:
        continuity_recovery.recover_track = was


def empty_looks(path: dict, other: dict, looks, fps: float) -> dict[int, tuple]:
    """Where ``other`` is at the looks at which ``path`` has no position. Both are read as ``game_table.load`` does: the finds
    the path goes through and the straight line over holes of up to ``BRIDGE_S``."""
    from training.experiments.hare.game_table import BRIDGE_S  # noqa: PLC0415
    from training.experiments.hare.path_score import fill  # noqa: PLC0415

    def table(places):
        seen = sorted(int(t) for t, p in places.items() if p[2] != "interp")
        xy = np.array([places[str(t)][:2] for t in seen], float).reshape(-1, 2)
        return fill(seen, xy, max(looks) + 1, round(BRIDGE_S * fps))

    mine, theirs = table(path), table(other)
    return {t: tuple(map(float, theirs[t])) for t in looks if np.isnan(mine[t][0]) and not np.isnan(theirs[t][0])}  # fmt: skip


def choose(
    clip,
    field,
    finds,
    people,
    out: Path,
    field_format="11v11",
    framing=None,
    only=None,
    crowd="degrees",
    restart=None,
    top=TOP,
) -> dict:
    """Run the shared framer; returns ``{frame: [x, y, source]}``. ``only`` = (first, last) plans that part."""
    from video_grouper.pipeline.steps.clip_framer import (  # noqa: PLC0415
        ClipFramerSettings,
        solve_clip_framer,
    )

    art = {
        "src_w": clip["size"][0],
        "src_h": clip["size"][1],
        "n_frames": clip["n"],
        "fps": clip["fps"],
        "frames": finds,
        "people": people,
        "observation_profile": "production",
    }
    first, last = only or (0, None)
    settings = ClipFramerSettings(
        select_clip_framer=True,
        select_framer_field_format=field_format,
        select_framer_view="auto" if framing is None else "wider",
        select_framer_path=framing,
        select_framer_track={**(CROWD[crowd] or {}), **(restart or {})} or None,
        select_framer_start=first,
        select_framer_end=last,
        select_framer_observation_start=first,
        select_framer_observation_end=last,
        select_framer_finds=top,
    )
    solve_clip_framer(art, str(field), out / "trajectory.json", settings)
    track = json.loads((out / "clip-framer-track.json").read_bytes())
    path = {}
    for t, xy in zip(track["frames"], track["ball_xy"], strict=True):
        if xy is None:
            continue
        # the chooser moves a find a little when it smooths; a bridged look has none near it
        seen = any(np.hypot(r[0] - xy[0], r[1] - xy[1]) <= 30 for r in finds[str(t)])
        path[str(t)] = [*map(float, xy), "chosen" if seen else "interp"]
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", type=Path)
    ap.add_argument("--frame-map", type=Path)
    ap.add_argument("--game-dir", type=Path)
    ap.add_argument("--field", type=Path, required=True)
    ap.add_argument("--players", type=Path, nargs="+", required=True)
    ap.add_argument("--finds", type=Path, nargs="+", required=True)
    ap.add_argument("--every", type=int, required=True)
    ap.add_argument("--start", type=int, default=0, help="the first look's frame")
    ap.add_argument(
        "--top", type=int, default=TOP, help="finds a look the path is chosen from"
    )
    ap.add_argument("--no-floor", action="store_true", help="the scores are no finder's own: finds under 0.05 are not dropped")  # fmt: skip
    ap.add_argument("--fixed-by-strength", action="store_true", help="a find of CLEAR or more is deleted as a fixed thing only if such finds alone make one")  # fmt: skip
    ap.add_argument("--field-format", default="11v11")
    ap.add_argument(
        "--spare-seconds",
        type=float,
        help="leave out balls that lie still this long at or outside the line",
    )
    ap.add_argument("--spare-edge", type=float, default=25)
    ap.add_argument(
        "--head-weight",
        type=float,
        help="multiply the score of finds on a player's head by this",
    )
    ap.add_argument(
        "--outside-weight",
        type=float,
        help="multiply the score of finds beside the field by this",
    )
    ap.add_argument("--outside-edge", type=float, default=25)
    ap.add_argument(
        "--strike-outside",
        type=float,
        metavar="SECONDS",
        help="choose again without what the path followed beside the field for longer",
    )
    ap.add_argument(
        "--also", type=Path, nargs="+", help="a second finder's finds, used together"
    )
    ap.add_argument(
        "--players-every",
        type=int,
        default=1,
        metavar="N",
        help="look for players at every N-th look only, 0 = never",
    )
    ap.add_argument(
        "--near-far",
        action="store_true",
        help="with --also: --finds near the camera only, --also only beyond",
    )
    ap.add_argument(
        "--watch",
        type=int,
        help="keep only finds a search around this many candidates would see",
    )
    ap.add_argument(
        "--ask",
        type=Path,
        nargs="+",
        help="a second finder's finds over the whole field, taken only at the looks where the chosen path is in doubt; "
        f"then the path is chosen again, at most {ASK_ROUNDS} times",
    )
    ap.add_argument(
        "--ask-run", type=int, choices=(1, 3), default=1, help="looks for each doubt"
    )
    ap.add_argument(
        "--check",
        type=Path,
        nargs="+",
        help="a second finder's finds over the whole field: it sees one tile on the chosen path at every look, only its finds count "
        f"there, and the path is chosen again, {CHECK_ROUNDS} rounds at most; where it still does not see the path for a second it is "
        "asked for the whole field once (watch.check_path, watch.refused)",
    )
    ap.add_argument(
        "--check-keeps-scores",
        action="store_true",
        help="with --check: the second finder says yes or no in its tiles, and a find it also sees keeps its score",
    )
    ap.add_argument(
        "--repair",
        type=Path,
        nargs="+",
        help="the first finder's finds over the whole field: every find of a look over the whole field (those of --ask and the "
        "ones --finds names as 'whole') that the path does not go through starts a follower, forwards and backwards; then the path is chosen again",
    )
    ap.add_argument(
        "--between",
        type=Path,
        nargs="+",
        help="a second finder's finds over the whole field: it sees one tile on the chosen path at the frame between two looks, "
        "and the path is chosen once more from all of them, at half the step",
    )
    ap.add_argument(
        "--fill",
        type=Path,
        nargs=2,
        metavar=("SAME", "OTHER"),
        help="folders of two chosen paths, the first chosen with this call: its looks without a position get the other's, and the "
        "camera is planned from both",
    )
    ap.add_argument("--aim", choices=("line", "mid", "exit", "exit-back"), help="with --of: only the camera is planned anew, with this place to look at where the path has none (aiming), or held where the ball left the field, with exit-back only where it also comes back (holding)")  # fmt: skip
    ap.add_argument("--of", type=Path, metavar="SAME", help="folder of the finished path, chosen with this call; it stays as it is")  # fmt: skip
    ap.add_argument("--wary", type=Path, nargs="+", metavar="FILE", help="the Hare's finds: a weak find is taken up only if it is confirmed (unconfirmed)")  # fmt: skip
    ap.add_argument("--wary-field", action="store_true", help="with --wary: a find outside the outline under CLEAR must be confirmed wherever it stands")  # fmt: skip
    ap.add_argument("--ball-px", type=float, help="px a model's crops are sized to the ball for (sized10: 10); none for crops of one size")  # fmt: skip
    ap.add_argument("--hare-margin", type=float, default=100, help="px beyond the outline the first finder's crops reach")  # fmt: skip
    ap.add_argument(
        "--framing", choices=FRAMINGS, help="instead of the product's own framing"
    )
    ap.add_argument(
        "--ball-only",
        action="store_true",
        help="do not work out the camera; the ball's path is the same",
    )
    ap.add_argument(
        "--crowd", choices=CROWD, default="degrees", help="how far from the players"
    )
    ap.add_argument(
        "--find-weights",
        type=Path,
        help="a graded cost for every find in place of the charge (find_cost_fit.py)",
    )
    ap.add_argument(
        "--restart-by-time",
        action="store_true",
        help="a new start weighs as much as in a search every 4 frames",
    )
    ap.add_argument("--only", help="first:last frame, for a trial: plan nothing else")
    ap.add_argument("--fps", type=float, help="instead of the clip's measured speed")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--require-clean", action="store_true")
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    version = run_version.capture(a)
    if not 0 <= a.start < a.every or (a.start and (a.watch or a.game_dir)):
        raise SystemExit("refused: --start is below --every, and only for a clip")
    if bool(a.game_dir) == bool(a.case and a.frame_map):
        raise SystemExit("refused: give --game-dir, or --case and --frame-map")
    clip, marks = (
        read_game(a.game_dir) if a.game_dir else read_case(a.case, a.frame_map)
    )
    clip["fps"] = a.fps or clip["fps"]
    only = tuple(map(int, a.only.split(":"))) if a.only else None
    if only and not 0 <= only[0] < only[1] <= clip["n"]:
        raise SystemExit("refused: --only leaves the video")
    saved = [p for p in a.finds if p.suffix == ".jsonl"]  # the reference detector's
    if saved and (len(a.finds) > 1 or not a.game_dir):
        raise SystemExit("refused: a .jsonl of finds goes alone, with --game-dir")
    if a.also and (saved or a.watch):
        raise SystemExit("refused: --also goes with files of finds, without --watch")
    if a.players_every < 0 or a.players_every != 1 and a.head_weight is not None:
        raise SystemExit("refused: --players-every is 0 or more, without --head-weight")
    if a.players_every == 0 and (a.watch or a.strike_outside):
        raise SystemExit("refused: --watch and --strike-outside need the players")
    if (a.ask or a.repair) and (a.strike_outside or saved):
        raise SystemExit("refused: --ask and --repair go without --strike-outside")
    if a.check and (a.ask or a.repair or a.strike_outside or saved):
        raise SystemExit("refused: --check goes alone")
    if a.check_keeps_scores and not a.check:
        raise SystemExit("refused: --check-keeps-scores goes with --check")
    if a.between and (a.ask or a.repair or a.check or a.strike_outside or saved or a.start or a.restart_by_time or a.top != TOP or a.every % 2):  # fmt: skip
        raise SystemExit("refused: --between goes alone, with an even --every")
    if bool(a.aim) != bool(a.of):
        raise SystemExit("refused: --aim and --of go together")
    if (a.fill or a.aim) and (a.ask or a.repair or a.check or a.strike_outside or a.between or saved or a.ball_only or a.only or a.fill and a.aim):  # fmt: skip
        raise SystemExit("refused: --fill goes alone, and so does --aim")
    if a.wary and (a.ask or a.repair or a.check or a.strike_outside or a.between or saved or a.only or a.no_floor or a.find_weights):  # fmt: skip
        raise SystemExit("refused: --wary goes alone, or with --aim or --fill")
    if a.wary_field and not a.wary:
        raise SystemExit("refused: --wary-field needs --wary")
    if a.top < 1 or a.top != TOP and (a.check or a.repair):
        raise SystemExit("refused: --top is 1 or more, without --check and --repair")
    if a.near_far and not a.also:
        raise SystemExit("refused: --near-far needs --also")
    if a.outside_weight is not None and not 0 < a.outside_weight <= 1:
        raise SystemExit("refused: --outside-weight is above 0 and at most 1")
    weights = None
    if a.find_weights:
        from training.experiments.hare.find_cost_fit import (  # noqa: PLC0415
            read_weights,
        )

        if a.crowd != "degrees":
            raise SystemExit("refused: --find-weights stands in place of --crowd")
        weights = read_weights(a.find_weights, clip["game_id"])
    also = a.also or []
    ask, mend, check = a.ask or [], a.repair or [], a.check or []
    twice = a.between or []
    for path in (
        a.players if saved else a.finds + also + ask + mend + check + twice + a.players
    ):
        head = json.loads(path.read_bytes())
        named = head.get("source_sha256") or head.get("game")
        if named and named not in (clip["source_sha256"], clip["game_id"]):
            raise SystemExit(f"refused: {path} is of another video")
    people = join(a.players)[1]
    if saved:
        looks = [t for t in people if t % a.every == 0]
        finds = reference_finds(saved[0], a.game_dir, looks)
    else:
        finds = join(a.finds)[0]
        if also:
            finds = {t: f for t, f in finds.items() if t % a.every == a.start}
            other = {t: f for t, f in join(also)[0].items() if t % a.every == a.start}
            if len(finds.keys() & other.keys()) < 2:
                raise SystemExit("refused: the two finders share no looks")
            finds = (
                near_and_far(finds, other, clip["size"][1])
                if a.near_far
                else together(finds, other)
            )
    watched = None
    if a.watch:
        from training.experiments.hare.field_score import crops_of  # noqa: PLC0415
        from training.experiments.hare.watch import CROP, replay  # noqa: PLC0415

        outline = np.asarray(json.loads(a.field.read_bytes())["polygon"], np.float32)
        finds = {t: f for t, f in finds.items() if int(t) % a.every == 0}
        weight = 1.0 if a.head_weight is None else a.head_weight
        scores, _ = doubt_heads(finds, people, weight)
        grid = crops_of(clip["size"], CROP, outline, a.hare_margin, a.ball_px)
        finds, watched = replay(finds, scores, grid, clip["fps"], a.watch)
        for name in ("whole_field_looks", "best", "places"):
            del watched[name]
    count = sum(map(len, finds.values()))
    if a.spare_seconds:
        outline = json.loads(a.field.read_bytes())["polygon"]
        finds = drop_spares(finds, outline, clip["fps"], a.spare_seconds, a.spare_edge)
    spares = count - sum(map(len, finds.values()))
    heads = 0
    if a.head_weight is not None:
        finds, heads = doubt_heads(finds, people, a.head_weight)
    outside = 0
    if a.outside_weight is not None:
        outline = json.loads(a.field.read_bytes())["polygon"]
        finds, outside = charge_outside(
            finds, outline, a.outside_weight, a.outside_edge
        )
    other = thin(join(ask)[0], people, a.every, a.start)[0] if ask else {}
    hare = thin(join(mend)[0], people, a.every, a.start)[0] if mend else {}
    # the lists are cut to the best TOP after the check has dropped what it does not see, not before
    uncut = {t: [list(f) for f in rows] for t, rows in finds.items()} if a.check_keeps_scores else {}  # fmt: skip
    sure_finds = thin(join(check)[0], people, a.every, a.start)[0] if check else {}
    finds, people = thin(finds, people, a.every, a.start, a.top)
    people = fewer_players(people, a.players_every)
    a.out.mkdir(parents=True)
    tick = time.time()
    framing = FRAMINGS.get(a.framing)
    restart = restart_costs(a.every) if a.restart_by_time else None

    choosings, by_strength = 0, {}

    def chosen(ball_only=a.ball_only):
        nonlocal choosings, by_strength
        choosings += 1
        with (
            without_camera() if ball_only else contextlib.nullcontext(),
            without_floor() if a.no_floor else contextlib.nullcontext(),
            fixed_by_strength()
            if a.fixed_by_strength
            else contextlib.nullcontext({}) as by_strength,  # fmt: skip
        ):
            return choose(
                clip,
                a.field,
                finds,
                people,
                a.out,
                a.field_format,
                framing,
                only,
                a.crowd,
                {**(restart or {}), **(weights or {})} or None,
                a.top,
            )

    asked: dict[str, dict] = {}
    asks, sure = 0, True
    followed: dict[str, int] = {}
    if ask or mend:  # the camera is worked out once, from the last path
        from training.experiments.hare.path_score import (  # noqa: PLC0415
            ball_diameter,
            reachable,
        )

        outline = json.loads(a.field.read_bytes())["polygon"]
        size = ball_diameter(outline, tuple(clip["size"]))

        def reach(p, q, s):
            return reachable(p, q, s, size)

        def close(p, q):
            return np.hypot(p[0] - q[0], p[1] - q[1]) <= 3 * max(size(p), 6.0)

        from training.experiments.hare.field_score import crops_of  # noqa: PLC0415
        from training.experiments.hare.watch import CROP  # noqa: PLC0415

        crops = crops_of(clip["size"], CROP, np.asarray(outline, np.float32), a.hare_margin, a.ball_px)  # fmt: skip
        whole = [json.loads(p.read_bytes()).get("whole") or [] for p in a.finds]
        passes = {int(t) for part in whole for t in part}
        todo = set(passes) if mend else set()
        while True:
            first = chosen(ball_only=True)
            more, new = finds, {}
            if ask:
                more, new = ask_where_in_doubt(finds, first, other, passes, clip["fps"], reach, a.ask_run)  # fmt: skip
            sure = not new and not todo
            if sure or asks == ASK_ROUNDS:
                break
            finds, asks = more, asks + 1
            asked |= {t: {"why": why, "round": asks} for t, why in new.items()}
            passes |= {int(t) for t in new}
            if mend:
                starts = todo | {int(t) for t in new}
                finds, cost = repair(finds, first, starts, hare, passes, crops, clip["fps"], close)  # fmt: skip
                followed = {k: followed.get(k, 0) + v for k, v in cost.items()}
                todo = set()
    checked: dict = {}
    if check:
        from training.experiments.hare.path_score import ball_diameter  # noqa: PLC0415
        from training.experiments.hare.watch import check_path, refused  # noqa: PLC0415

        size = ball_diameter(json.loads(a.field.read_bytes())["polygon"], tuple(clip["size"]))  # fmt: skip
        rows = {int(t): sorted(uncut[int(t)], key=lambda f: -f[2]) if uncut else f for t, f in finds.items()}  # fmt: skip
        theirs = {int(t): f for t, f in sure_finds.items()}
        if missing := rows.keys() - theirs.keys():
            raise SystemExit(f"refused: no finds to check with at {len(missing)} looks")
        tiles: dict[int, list] = {}
        by_round: list[int] = []
        while True:
            places = {int(t): tuple(p[:2]) for t, p in chosen(ball_only=True).items() if int(t) in rows}  # fmt: skip
            runs = refused(places, theirs, list(rows), clip["fps"], size)
            if not by_round:
                checked["refused_first"] = [t for r in runs for t in r]
            rows, new = check_path(rows, theirs, places, tiles, size, a.check_keeps_scores)  # fmt: skip
            by_round.append(len(new))
            finds = {str(t): f[:TOP] for t, f in rows.items()}
            if not new or len(by_round) == CHECK_ROUNDS:
                break
        for run in runs:
            t = run[len(run) // 2]
            finds[str(t)] = theirs[t]
            asked[str(t)] = {"why": "refused", "round": len(by_round)}
        checked |= {"tiles": sum(by_round), "tiles_by_round": by_round}
        checked["refused_last"] = [t for r in runs for t in r]
    between: dict = {}
    if twice:
        first = chosen(ball_only=True)
        finds, people, between = look_between(finds, people, first, join(twice)[0], a.every, clip["fps"])  # fmt: skip
    put_in: dict[int, tuple] = {}
    if a.fill:
        receipts, paths = (
            [json.loads((folder / name).read_bytes()) for folder in a.fill]
            for name in ("cpu-receipt.json", "hare-track-evidence.json")
        )
        for r, folder in zip(receipts, a.fill, strict=True):
            if (r["source_sha256"], r["every"]) != (clip["source_sha256"], a.every):
                raise SystemExit(f"refused: {folder} is of another video or step")
        base = paths[0]["final"]
        put_in = empty_looks(base, paths[1]["final"], list(map(int, finds)), clip["fps"])  # fmt: skip
    told, doubted, about = {}, {}, None
    if a.wary_field:
        about = json.loads(a.field.read_bytes())["polygon"], clip["size"]
    if a.wary:
        reading = time.time()
        theirs = {str(t): rows for t, rows in join(a.wary)[0].items()}
        if missing := finds.keys() - theirs.keys():
            raise SystemExit(f"refused: --wary has no finds at {len(missing)} looks")
        told = {int(t): sorted(theirs[t], key=lambda r: -r[2])[:TOP] for t in finds}
        tick += time.time() - reading  # read beside the choosing, not part of it
    if a.aim:
        done, base = (json.loads((a.of / name).read_bytes()) for name in ("cpu-receipt.json", "hare-track-evidence.json"))  # fmt: skip
        if (done["source_sha256"], done["every"]) != (clip["source_sha256"], a.every):
            raise SystemExit(f"refused: {a.of} is of another video or step")
        base = base["final"]
        held = a.aim in ("exit", "exit-back")
        aim = holding(a.aim == "exit-back") if held else aiming(a.aim, people, clip["size"], base)  # fmt: skip
        with aim as given, wary(told, about) if a.wary else contextlib.nullcontext({}) as doubted:  # fmt: skip
            path = chosen()
        if doubted.get("taken off") != (done.get("wary") or {}).get("taken off"):
            raise SystemExit(f"refused: chosen again, other finds are taken off than for {a.of}")  # fmt: skip
        kept = [t for h in given for t in h["held"] + h["ahead"]] if held else []  # fmt: skip
        found = {t: p for t, p in base.items() if p[2] == "chosen" and int(t) not in set(kept)}  # fmt: skip
        if found != {t: path.get(t) for t in found}:
            raise SystemExit(f"refused: chosen again, the path of {a.of} is another")  # fmt: skip
        aimed = {"how": a.aim, "looks": len(given), "of": a.of.name}
        if held:
            aimed |= {"looks": len(kept), "holds": given}
        else:
            aimed["held before"] = sum(str(t) in base for t in given)
        path, choosings = base, done["choosings"]
    else:
        aimed = {}
        with filling(put_in) if a.fill else contextlib.nullcontext(), wary(told, about) if a.wary else contextlib.nullcontext({}) as doubted:  # fmt: skip
            path = chosen()
        for t in {s[0] for s in doubted.get("taken off", ())}:
            # a line that passes a find taken off is a line, not a find
            p, off = path.get(str(t)), [s[1:3] for s in doubted["taken off"] if s[0] == t]  # fmt: skip
            left = [r for r in finds[str(t)] if min(np.hypot(r[0] - x, r[1] - y) for x, y in off) > 1]  # fmt: skip
            if p and not any(np.hypot(r[0] - p[0], r[1] - p[1]) <= 30 for r in left):
                p[2] = "interp"
    if a.fill:
        if doubted.get("taken off") != (receipts[0].get("wary") or {}).get("taken off"):
            raise SystemExit(f"refused: chosen again, other finds are taken off than for {a.fill[0]}")  # fmt: skip
        # only the empty looks may be new, or this is not that path
        kept = {t: p for t, p in path.items() if int(t) not in put_in}
        if kept != {t: p for t, p in base.items() if int(t) not in put_in}:
            raise SystemExit(f"refused: chosen again, the path of {a.fill[0]} is another")  # fmt: skip
        path = kept | {str(t): [*xy, "filled"] for t, xy in put_in.items()}
        path = {t: path[t] for t in sorted(path, key=int)}
        choosings = sum(r["choosings"] for r in receipts)
    if check:
        # places the last choosing took that no tile was put on
        last = {int(t): tuple(p[:2]) for t, p in path.items() if int(t) in rows}
        checked["never_checked"] = len(check_path(rows, theirs, last, tiles, size)[1].keys() - set(map(int, asked)))  # fmt: skip
    struck: list[dict] = []
    rounds, settled = 0, True
    if a.strike_outside:
        from training.experiments.hare.release_check import (
            on_field_counts,  # noqa: PLC0415
        )

        outline = json.loads(a.field.read_bytes())["polygon"]
        counts = on_field_counts(people, outline, clip["size"])
        playing = {int(t) for t, n in counts.items() if n >= PLAYING}
        # the path can go back to the same ball a second later, so it is looked at again after every round
        while True:
            left, more = strike(
                finds, path, playing, outline, clip["fps"], a.strike_outside
            )
            settled = not more
            if settled or rounds == STRIKE_ROUNDS:
                break
            finds, struck, rounds = left, struck + more, rounds + 1
            path = chosen()
    receipt = {
        "source_sha256": clip["source_sha256"],
        "frame_count": clip["n"],
        "source_seconds": clip["n"] / clip["fps"],
        "source_width": clip["size"][0],
        "source_height": clip["size"][1],
        "looks": len(finds),
        "every": a.every // 2 if between else a.every,
        "start": a.start,
        "players_every": a.players_every * (2 if between else 1),  # in looks
        "finds_a_look": a.top,
        "no_floor": a.no_floor,
        "only": only,
        "framing": a.framing,
        "ball_only": a.ball_only,
        "crowd": a.crowd,
        "find_weights": weights,
        "restart_costs": restart or RESTART,
        "spare_finds_left_out": spares,
        "head_finds_doubted": heads,
        "two_finders": bool(also),
        "near_far": a.near_far,
        "outside_weight": a.outside_weight,
        "outside_finds_charged": outside,
        "strike_outside_s": a.strike_outside,
        "struck": struck,
        "strike_rounds": rounds,
        "strike_settled": settled,
        "watched": watched,
        "asked": asked,
        "followed": followed,
        "checked": checked,
        "between": between,
        "filled": {"looks": len(put_in), "from": a.fill[1].name} if a.fill else {},
        "aimed": aimed,
        "wary": doubted,
        "fixed_by_strength": by_strength,
        "ask_run": a.ask_run,
        "ask_rounds": asks,
        "ask_settled": sure,
        "choosings": choosings,
        "choose_seconds": time.time() - tick,
        "version": version,
    }
    if a.require_clean:
        run_version.check_unchanged(version)
    for name, doc in (
        ("cpu-receipt.json", receipt),
        ("hare-track-evidence.json", {"variant": "chosen", "final": path}),
        ("field_polygon.json", json.loads(a.field.read_bytes())),
        # what the chooser could choose from, to tell "not seen" from "seen, not chosen"
        ("looks.json", {"frames": finds}),
        ("marks.json", marks),
    ):
        (a.out / name).write_text(json.dumps(doc, allow_nan=False))
    sources = [p[2] for p in path.values()]
    print(
        f"{clip['game_id']} every {receipt['every']}: {len(finds)} looks, "
        f"{sources.count('chosen')} on a find, {sources.count('interp')} bridged"
    )
    if doubted:
        n, m = (len(doubted[k]) for k in ("taken off", "weak finds a linked step of over 280 px away"))  # fmt: skip
        print(f"wary: chosen again {doubted['rounds']} times in {doubted['seconds']:.0f} s, {n} finds taken off, {m} weak finds a linked "
              f"step of over 280 px away stay, looks without a find {doubted['looks without a find before and after']}, "
              f"finds outside the outline {doubted['finds outside the outline before and after']}")  # fmt: skip


if __name__ == "__main__":
    main()
