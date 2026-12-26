"""One table for a whole game: ours beside the released version's, and three passages to watch.

``table`` reads what ``run_game_test.ps1`` left in each path's folder; no video is decoded and no model runs. All
paths are measured on their raw sightings with gaps of up to ``BRIDGE_S`` filled in ("found" in ``path_score``):

- the share of the marks, and of the time that marks at most 1.25 s apart tell the ball's place, in which the
  position is right (within 5 degrees), near, on a wrong object (10 or more off) or missing;
- the losses longer than 2, 5 and 10 s in that time, and over all the play the stretches without any position;
- the share of the marks whose ball is in the picture;
- how often the picture jumps: it swings at least 15 (and, beside it, 10) degrees one way and as far back within
  ``SWING_S``. Real play can do that too, so of the swings that touch the judged time it says how many had the
  position on a wrong object.

*Play only* leaves out what is out of play: marks at most 1.25 s from a moment that a person called so, and runs of
marks outside the outline longer than 4 s. Stopped play counts from the restart only (DECISIONS 2026-12-24). A high ball
over the far line is drawn outside the outline too, so a shorter run stays in play and is counted (``outside_brief``);
one line shows the marks without those as well.

*Beside the field* needs no marks: how many passages of 10 s or more the path spends outside the outline, and their
seconds, over the whole play.

``--against`` compares every path with one of them: the difference in right marks with its 95% interval. Marks at most
``PASSAGE_GAP_S`` apart repeat each other, so whole passages of marks are drawn again, not single marks.

``--pictures`` says how many pictures a finder's model sees at one look (60 tiles for Detector B), so that the search is
also given in looks and pictures, which hold on any computer.

It also names three passages of ``PASSAGE_S``, by a rule fixed before the first run, each inside one file of the
recording and inside a half, none overlapping another: ``loss`` lies around the first path's longest loss in the
judged time (its longest stretch without a position if there is none), ``turns`` has the most changes of the pan's
direction of 5 degrees or more, and ``quiet`` the least panning, both added up over the two paths to be filmed.

``films`` cuts those passages out of the recording without encoding again and draws each with both cameras
through ``clip_film``, alone and one above the other (the released version on top). Without stabilization and
seam correction, for both alike.

``showcase`` picks six passages that show a changed path beside the released one, by rule from the files of ``rows``, for
``films``: ``near-1`` and ``near-2``, the two passages of marks with the largest gain in near marks right; ``corner``, the middle
of the stretch given with ``--stretch``; ``ordinary``, the passage with the most marks in which both are right on every mark;
``no-position``, the changed path's longest stretch without a position; ``worse``, the passage in which it loses the most marks.
Each lies around the middle of its passage, moved only as far as it must be to lie inside one file.

``rows`` writes what the table was added up from, so that somebody else can count again: ``marks.csv`` (every mark
with the place and state of every path, whether the ball was in its picture, and whether it was in play),
``stretches_off_the_ball.csv`` (from the ``loss_causes`` files, if given), ``without_a_position.csv`` (over 2 s),
``beside_the_field.csv`` (10 s or more) and ``picture_jumps.csv``. For a recount of everything, ``looks.csv`` has every
frame at which a path has a find of its own, ``judged.csv`` every frame at which the marks tell the ball's place, and
``outline.json`` the outline and the limits.

Usage: python -m training.experiments.hare.game_table table --out-dirs OUT --ways hare release b reference
       --film hare release --game-json game.json --play FIRST:LAST,FIRST:LAST --out table.json --require-clean
   or: ... game_table table without --film and --game-json: the numbers alone, also for a clip
   or: ... game_table rows --table table.json --out-dirs OUT [--causes WAY=causes.json ...] --out FOLDER
       --require-clean
   or: ... game_table films --table table.json --out-dirs OUT --game-dir DIR --out FOLDER --require-clean
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from training.experiments.hare import run_version
from training.experiments.hare.clip_path import OUTSIDE_GAP_S, passages_outside
from training.experiments.hare.field_score import edge_px
from training.experiments.hare.path_score import (
    GROSS_DEG,
    ROUGH_DEG,
    TRUTH_GAP_S,
    compare,
    degrees_off,
    fill,
    judge,
    known_places,
    recovery,
)

SCHEMA = "hare_game_table/1"
BRIDGE_S = 1.0
SWING_DEG, SWING_S = (15.0, 10.0), 4.0  # fixed before the first run
PASSAGE_S, TURN_DEG = 60.0, 5.0
OUT_S = 4.0  # marks outside the outline for longer than this: out of play
LONG_S = 10.0  # beside the field, the ball elsewhere: too long
PASSAGE_GAP_S, DRAWS, SEED = 10.0, 10_000, 0
SIDES = {"near": lambda y: y >= 1000, "far": lambda y: y < 1000}


def swings(yaw, fps, degrees) -> list[tuple[int, int]]:
    """``(first, last)`` of every swing of at least ``degrees`` out and back within ``SWING_S``.

    Swings that overlap in time are one."""
    yaw, reach = np.asarray(yaw, float), round(SWING_S * fps)
    found: list[tuple[int, int]] = []
    for t in range(1, len(yaw) - 1):
        for side in (yaw, -yaw):
            if side[t] < side[t - 1] or side[t] < side[t + 1]:
                continue  # only a turning point, or a hold at one
            low = side[t] - degrees
            before = np.flatnonzero(side[max(0, t - reach) : t] <= low)
            after = np.flatnonzero(side[t + 1 : t + reach + 1] <= low)
            if not len(before) or not len(after):
                continue
            a, b = max(0, t - reach) + int(before[-1]), t + 1 + int(after[0])
            if b - a > reach:
                continue
            if found and a <= found[-1][1]:
                found[-1] = (min(a, found[-1][0]), max(b, found[-1][1]))
            else:
                found.append((a, b))
    return found


def turns(yaw, degrees=TURN_DEG) -> int:
    """How often the pan changes direction, small wobbles left out."""
    low = high = yaw[0]
    direction = count = 0
    for v in yaw[1:]:
        low, high = min(low, v), max(high, v)
        if direction <= 0 and v - low >= degrees:
            count += direction < 0
            direction, high = 1, v
        elif direction >= 0 and high - v >= degrees:
            count += direction > 0
            direction, low = -1, v
    return int(count)


def losses(state: dict[int, str]) -> list[tuple[int, int]]:
    """``(first, last + 1)`` of every stretch of judged frames off the ball."""
    out: list[tuple[int, int]] = []
    for t in sorted(state):
        if state[t] == "right":
            continue
        if out and out[-1][1] == t:
            out[-1] = (out[-1][0], t + 1)
        else:
            out.append((t, t + 1))
    return out


def empty(frames, play) -> list[tuple[int, int]]:
    """``(first, last)`` of every wait between sightings, from the start of each half to its end."""
    out = []
    for a, b in play:
        inside = [a, *(t for t in frames if a <= t < b), b]
        out += list(zip(inside, inside[1:], strict=False))
    return out


SETTINGS = ("every", "looks", "players_every", "framing", "crowd")
# Seconds on an i7-1270P with Iris Xe, 2026-12-25: a tile of Detector B and one search for players on the graphics
# chip, measured on one recording. A crop of the hare on the processor: 1.0 to 1.4 s a look of about 280 crops
# (2026-12-23 and 24). The film alone, release 0.6.1 without shake correction, 98 ms a frame over 1,760 frames; measuring
# the shake in a pass of its own would add 3.05 hours.
LAPTOP_S = {"b": 0.165, "hare": 1.2 / 281}
LAPTOP_PLAYERS_S = 0.85
LAPTOP_FILM_H = 2.9
LAPTOP_FRAMES = 108_000


def load(work: Path, ball_only: bool = False) -> dict:
    """A finished path with its camera. One chosen without a camera is refused unless ``ball_only`` allows it."""
    receipt = json.loads((work / "cpu-receipt.json").read_bytes())
    if receipt.get("ball_only") and not ball_only:
        raise SystemExit(f"refused: {work} was chosen without a camera")
    camera = json.loads((work / "clip-framer-camera-path.json").read_bytes())
    n = receipt["frame_count"]
    if len(camera["frames"]) != n or camera["g_start"]:
        raise SystemExit(f"refused: {work} has no camera for every frame")
    seen = json.loads((work / "sightings.json").read_bytes())
    fps = n / receipt["source_seconds"]
    frames = [s["frame"] for s in seen]
    xy = np.asarray([s["xy"] for s in seen], np.float64).reshape(-1, 2)
    return {
        "source": receipt["source_sha256"],
        "settings": {k: receipt.get(k) for k in SETTINGS},
        "fps": fps,
        "size": (receipt["source_width"], receipt["source_height"]),
        "struck": receipt.get("struck") or [],
        "strike_rounds": receipt.get("strike_rounds", 0),
        "strike_settled": receipt.get("strike_settled", True),
        "frames": frames,
        "path": fill(frames, xy, n, round(BRIDGE_S * fps)),
        "camera": camera["frames"],
        "yaw": np.array([c[0] for c in camera["frames"]])
        * 180
        / receipt["source_width"],
        "samples": json.loads((work / "marks.json").read_bytes())["samples"],
        "polygon": json.loads((work / "field_polygon.json").read_bytes())["polygon"],
    }


def marks_in(way: dict, play) -> dict:
    """``{frame: place}`` of the ball marks inside the halves."""
    return {
        m["frame"]: m["source_xy"]
        for m in way["samples"]
        if m["state"] == "ball"
        and m.get("source_xy")
        and any(p <= m["frame"] < q for p, q in play)
    }


def in_play(places: dict, marks: dict, samples, polygon, fps) -> tuple[set, set]:
    """The frames of ``places`` whose ball is in play, and those of them that lie outside the outline all the same.

    Out of play is what a person called so at most ``TRUTH_GAP_S`` away, and a run of marks outside the outline longer
    than ``OUT_S``. A shorter run is a high ball or play along the line. Marks outside belong to one run if they are
    at most ``PASSAGE_GAP_S`` apart with none inside between them."""
    outline = np.asarray(polygon, np.float32)
    runs: list[list[int]] = []
    was_outside = False
    for t in sorted(marks):
        outside = edge_px(outline, marks[t]) < 0
        if outside:
            if was_outside and t - runs[-1][-1] <= PASSAGE_GAP_S * fps:
                runs[-1].append(t)
            else:
                runs.append([t])
        was_outside = outside
    long = [(r[0], r[-1]) for r in runs if r[-1] - r[0] > OUT_S * fps]
    called = np.array([r["frame"] for r in samples if r["state"] == "out_of_play"])
    on = {
        t
        for t in places
        if not any(a <= t <= b for a, b in long)
        and not (len(called) and np.abs(called - t).min() <= TRUTH_GAP_S * fps)
    }
    return on, {t for t in on if edge_px(outline, places[t]) < 0}


def right_against(state: dict, base: dict, frames, fps) -> dict:
    """How many more marks are right than on another path, with the 95% interval over passages of marks."""
    order = np.array(sorted(frames))
    if not len(order):
        return {"marks": 0, "passages": 0, "more_right": 0, "interval": None}
    gain = np.array([(state[t] == "right") - (base[t] == "right") for t in order])
    starts = np.flatnonzero(np.diff(order, prepend=order[0]) > PASSAGE_GAP_S * fps)
    sums = np.array([g.sum() for g in np.split(gain, starts)])
    rng = np.random.default_rng(SEED)
    drawn = sums[rng.integers(0, len(sums), (DRAWS, len(sums)))].sum(axis=1)
    return {
        "marks": len(order),
        "passages": len(sums),
        "more_right": int(gain.sum()),
        "interval": [float(v) for v in np.percentile(drawn, (2.5, 97.5))],
    }


def beside_field(way: dict, state: dict, marks: dict) -> dict:
    """The path's passages of ``LONG_S`` or more beside the field, and those struck from it, with what the marks say.

    ``elsewhere``: at more than half of the marks in the passage the ball is not where the path is."""
    fps = way["fps"]
    path = {
        str(t): [*map(float, way["path"][t]), "chosen"]
        for t in way["frames"]
        if np.isfinite(way["path"][t]).all()
    }
    held = []
    for p in passages_outside(path, way["polygon"], fps):
        first, last = p[0][0], p[-1][0]
        if last - first < LONG_S * fps:
            continue
        told = [state[t] == "right" for t in marks if first <= t <= last]
        held.append(
            {
                "at_s": round(first / fps, 1),
                "seconds": (last - first) / fps,
                "marks": len(told),
                "right": sum(told),
                "elsewhere": bool(told) and 2 * sum(told) < len(told),
            }
        )
    struck = []
    for s in way["struck"]:
        t, x, y = map(np.array, zip(*s["path"], strict=True))
        inside = {m: xy for m, xy in marks.items() if s["first"] <= m <= s["last"]}
        was = np.full((len(way["path"]), 2), np.nan)
        span = np.arange(s["first"], s["last"] + 1)
        was[span] = np.column_stack([np.interp(span, t, x), np.interp(span, t, y)])
        struck.append(
            {
                "at_s": round(s["first"] / fps, 1),
                "seconds": s["seconds"],
                "marks": len(inside),
                "game_ball_was_there": compare(was, inside, way["size"])["rough"],
            }
        )
    return {
        "passages": held,
        "count": len(held),
        "seconds": sum(p["seconds"] for p in held),
        "struck": struck,
        "strike_rounds": way["strike_rounds"],
        "strike_settled": way["strike_settled"],
    }


def column(way: dict, marks: dict, play, contains) -> tuple[dict, dict[int, str]]:
    """Everything the table says of one path, and the judged frames."""
    fps, size = way["fps"], way["size"]
    state = judge(way["path"], marks, size, fps)
    known = known_places(marks, len(way["path"]), fps)
    places = {t: known[t] for t in state}
    on, brief = in_play(places, marks, way["samples"], way["polygon"], fps)
    played = {t: xy for t, xy in marks.items() if t in on}
    waits = [(b - a) / fps for a, b in empty(way["frames"], play)]
    picture = {t: contains(way, t, xy) for t, xy in marks.items()}
    jumps = {}
    for degrees in SWING_DEG:
        found = [
            (a + s, a + e)
            for a, b in play
            for s, e in swings(way["yaw"][a:b], fps, degrees)
        ]
        told = [[state[t] for t in range(s, e + 1) if t in state] for s, e in found]
        jumps[f"{degrees:g}"] = {
            "count": len(found),
            "at_s": [round(s / fps, 1) for s, _ in found],
            "judged": sum(bool(k) for k in told),
            "judged_on_a_wrong_object": sum("wrong" in k for k in told),
        }
    side = {}
    for name, test in SIDES.items():
        part = {t: xy for t, xy in marks.items() if test(xy[1])}
        side[name] = compare(way["path"], part, size) | {
            "in_picture": sum(picture[t] for t in part)
        }
    return {
        "settings": way["settings"],
        "marks": compare(way["path"], marks, size)
        | {"in_picture": sum(picture.values())},
        **side,
        **recovery(state, fps),
        "play_only": {
            "marks": compare(way["path"], played, size)
            | {"in_picture": sum(picture[t] for t in played)},
            **{
                name: compare(
                    way["path"], {t: v for t, v in played.items() if test(v[1])}, size
                )
                for name, test in SIDES.items()
            },
            **recovery({t: s for t, s in state.items() if t in on}, fps),
            "without_brief": compare(
                way["path"], {t: v for t, v in played.items() if t not in brief}, size
            ),
        },
        "beside_the_field": beside_field(way, state, marks),
        "without_a_position": {
            "longest_s": max(waits),
            "longer_than": {str(s): sum(w > s for w in waits) for s in (2, 5, 10)},
        },
        "jumps": jumps,
    }, state


def passages(first: dict, state, cameras, segments, play) -> dict:
    """The three passages by the rule in the head of this file, as ``{name: [first, last + 1]}``."""
    long = round(PASSAGE_S * first["fps"])
    room = []  # the parts of a file that lie in a half
    for s in segments:
        a, b = s["global_offset"], s["global_offset"] + int(s["frames"])
        room += [
            (max(a, p), min(b, q)) for p, q in play if min(b, q) - max(a, p) >= long
        ]
    if not room:
        raise SystemExit("refused: no file holds a whole passage of play")
    lost = losses(state) or empty(first["frames"], play)
    # the longest first; of equal ones the earliest
    a, b = min(lost, key=lambda r: (r[0] - r[1], r[0]))
    middle = (a + b) // 2
    near = min(room, key=lambda r: (max(r[0] - middle, middle - r[1], 0), r[0]))
    start = int(np.clip(middle - long // 2, near[0], near[1] - long))
    chosen = {"loss": (start, start + long)}
    step = max(1, round(first["fps"]))
    starts = [t for p, q in room for t in range(p, q - long + 1, step)]
    pans = [c["yaw"] for c in cameras]
    counts = {
        "turns": lambda t: -sum(turns(y[t : t + long]) for y in pans),
        "quiet": lambda t: float(
            sum(np.abs(np.diff(y[t : t + long])).sum() for y in pans)
        ),
    }
    for name, cost in counts.items():
        free = [
            t
            for t in starts
            if all(t + long <= p or t >= q for p, q in chosen.values())
        ]
        if free:
            t = min(free, key=lambda t: (cost(t), t))
            chosen[name] = (t, t + long)
    return {k: [int(v[0]), int(v[1])] for k, v in chosen.items()}


def around(middle: int, long: int, room) -> list[int]:
    """``[first, last + 1]`` of ``long`` frames around ``middle``, inside the part of ``room`` that is nearest."""
    a, b = min(room, key=lambda r: (max(r[0] - middle, middle - r[1], 0), r[0]))
    start = int(np.clip(middle - long // 2, a, max(a, b - long)))
    return [start, min(b, start + long)]


def showcase_places(marks, gaps, ours, theirs, fps, stretch) -> dict:
    """``{name: (middle, seconds)}`` by the rule in the head of this file; frames of the whole game."""
    groups: list[list[dict]] = []
    for r in sorted((r for r in marks if r["in_play"] == "1"), key=lambda r: int(r["frame"])):  # fmt: skip
        if groups and int(r["frame"]) - int(groups[-1][-1]["frame"]) <= PASSAGE_GAP_S * fps:  # fmt: skip
            groups[-1].append(r)
        else:
            groups.append([r])

    def right(rows, way, side=None):
        return sum(r[f"{way}_state"] == "right" and side in (None, r["side"]) for r in rows)  # fmt: skip

    def middle(rows):
        return (int(rows[0]["frame"]) + int(rows[-1]["frame"])) // 2

    gain = sorted(groups, key=lambda g: right(g, theirs, "near") - right(g, ours, "near"))  # fmt: skip
    both = [g for g in groups if right(g, ours) == right(g, theirs) == len(g)]
    worst = min(groups, key=lambda g: right(g, ours) - right(g, theirs))
    empty_ = max((r for r in gaps if r["path"] == ours), key=lambda r: float(r["seconds"]))  # fmt: skip
    out = {"near-1": (middle(gain[0]), 30), "near-2": (middle(gain[1]), 30)}
    if stretch:
        out["corner"] = (sum(stretch) // 2, 40)
    out["ordinary"] = (middle(max(both, key=len)), 30)
    long = float(empty_["seconds"]) * fps
    out["no-position"] = (round(int(empty_["first_frame"]) + long / 2), 30)
    if right(worst, ours) < right(worst, theirs):
        out["worse"] = (middle(worst), 30)
    return out


def showcase(a) -> None:
    version = run_version.capture(a)
    doc = json.loads(a.table.read_bytes())
    game = json.loads(a.game_json.read_bytes())
    receipt = json.loads((a.out_dirs / a.film[0] / "cpu-receipt.json").read_bytes())
    fps = receipt["frame_count"] / receipt["source_seconds"]
    read = {}
    for name in ("marks", "without_a_position"):
        with (a.rows / f"{name}.csv").open(newline="", encoding="utf-8") as f:
            read[name] = list(csv.DictReader(f))
    stretch = tuple(map(int, a.stretch.split(":"))) if a.stretch else None
    places = showcase_places(read["marks"], read["without_a_position"], *a.film, fps, stretch)  # fmt: skip
    room = []
    for s in game["segments"]:
        p, q = s["global_offset"], s["global_offset"] + int(s["frames"])
        room += [(max(p, x), min(q, y)) for x, y in doc["play"] if min(q, y) > max(p, x)]  # fmt: skip
    chosen = {n: around(m, round(s * fps), room) for n, (m, s) in places.items()}
    if a.require_clean:
        run_version.check_unchanged(version)
    a.out.write_text(json.dumps({"version": version, "film": a.film, "fps": fps, "passages": chosen}))  # fmt: skip
    for name, (first, last) in chosen.items():
        print(f"{name}: {first}:{last}, from {first / fps:.0f} s, {(last - first) / fps:.0f} s")  # fmt: skip


def in_picture(way, t, xy) -> bool:
    """Whether the ball's place is inside the picture that the camera shows at ``t``."""
    from training.cli.cohort_measure import RenderedView, clip_command  # noqa: PLC0415

    if "view" not in way:
        way["view"] = RenderedView(way["polygon"], *way["size"])
    return way["view"].contains(clip_command(way["camera"][t]), xy, t)[0]


def each_look(way: str, pictures: dict) -> dict | None:
    """``{finder: pictures it sees at one look}`` of a path, or None. ``pictures`` has the finders on the whole
    field, and by the name of the path how many tiles Detector B sees where it is sent to some of them."""
    if "-" in way and way in pictures:
        parts = {"b": pictures[way]}
        return parts | ({"hare": pictures["hare"]} if "hare" in way else {})
    finder = way.split("-")[0].replace("release", "b")
    names = ("hare", "b") if finder.startswith("both") else (finder,)
    return {n: pictures[n] for n in names} if set(names) <= pictures.keys() else None


def searched(way: str, column: dict, pictures: dict) -> str:
    """The search of a path in looks, and in pictures if it is known how many its finders see at each."""
    looks = column["settings"].get("looks")
    if looks is None:
        return "-"
    each = each_look(way, pictures)
    return f"{looks:,}" + (f" ({looks * sum(each.values()):,.0f})" if each else "")


def laptop_hours(way: str, column: dict, pictures: dict) -> float | None:
    """Hours the search of 90 minutes would take on a laptop without an NVIDIA card: worked out, not run."""
    each = each_look(way, pictures)
    every = column["settings"].get("every")
    if not each or not every:
        return None
    step = column["settings"].get("players_every")
    look = 0.0 if step == 0 else LAPTOP_PLAYERS_S / (step or 1)
    look += sum(n * LAPTOP_S[finder] for finder, n in each.items())
    return LAPTOP_FRAMES / every * look / 3600


def lines(columns: dict, against: dict | None = None, pictures=None) -> str:
    """The table in Markdown."""

    def share(part, all_):
        return f"{part}/{all_} ({part / all_:.0%})" if all_ else "-"

    def jumps(degrees):
        text = "{count} ({judged}, {judged_on_a_wrong_object})"
        return lambda c: text.format(**c["jumps"][f"{degrees:g}"])

    def percent(v):
        return "-" if v is None else f"{v:.1%}"

    def back(c):
        lost = c["losses"]
        n, m = lost["ended"], lost["ended"] + lost["unfinished"]
        return f"{lost['median_ended_s']:.2f} ({n} of {m})" if n else f"- ({n} of {m})"

    rows = {
        "every how many frames it looks": lambda c: str(c["settings"]["every"]),
        "marks with the position right": lambda c: share(
            c["marks"]["rough"], c["marks"]["marks"]
        ),
        "near marks": lambda c: share(c["near"]["rough"], c["near"]["marks"]),
        "far marks": lambda c: share(c["far"]["rough"], c["far"]["marks"]),
        "marks with the ball in the picture": lambda c: share(
            c["marks"]["in_picture"], c["marks"]["marks"]
        ),
        "judged time, s": lambda c: f"{c['judged_s']:.0f}",
        **{
            f"of it {name}": lambda c, k=k: percent(c["time"][k])
            for k, name in (
                ("right", "right"),
                ("near", "near"),
                ("wrong", "on a wrong object"),
                ("none", "without a position"),
            )
        },
        "middle time back on the ball, s (losses whose end is marked)": back,
        "losses over 5 s in it": lambda c: str(c["losses"]["longer_than"]["5"]),
        "longest losses, s": lambda c: ", ".join(
            f"{v:.1f}" for v in c["losses"]["longest_s"][:3]
        ),
        "whole play: over 5 s without a position": lambda c: str(
            c["without_a_position"]["longer_than"]["5"]
        ),
        **{
            f"whole play: jumps of {d:g} degrees (judged, on a wrong object)": jumps(d)
            for d in SWING_DEG
        },
        "passages of 10 s or more beside the field (the ball elsewhere)": lambda c: (
            f"{len(c['beside_the_field']['passages'])} "
            f"({sum(p['elsewhere'] for p in c['beside_the_field']['passages'])})"
        ),
        "seconds of these passages": lambda c: (
            f"{c['beside_the_field']['seconds']:.0f}"
        ),
        "passages struck in how many rounds (marks in them, game ball there)": lambda c: (
            f"{len(c['beside_the_field']['struck'])} in {c['beside_the_field']['strike_rounds']}"
            f"{'' if c['beside_the_field']['strike_settled'] else ', NOT SETTLED'} "
            f"({sum(p['marks'] for p in c['beside_the_field']['struck'])}, "
            f"{sum(p['game_ball_was_there'] for p in c['beside_the_field']['struck'])})"
        ),
        "play only: marks with the position right": lambda c: share(
            c["play_only"]["marks"]["rough"], c["play_only"]["marks"]["marks"]
        ),
        "play only, without brief moments outside: marks right": lambda c: share(
            c["play_only"]["without_brief"]["rough"],
            c["play_only"]["without_brief"]["marks"],
        ),
        **{
            f"play only: {side} marks": lambda c, side=side: share(
                c["play_only"][side]["rough"], c["play_only"][side]["marks"]
            )
            for side in SIDES
        },
        "play only: ball in the picture": lambda c: share(
            c["play_only"]["marks"]["in_picture"], c["play_only"]["marks"]["marks"]
        ),
        **{
            f"play only: time {name}": lambda c, k=k: percent(c["play_only"]["time"][k])
            for k, name in (("right", "right"), ("wrong", "on a wrong object"))
        },
        "play only: losses over 5 s": lambda c: str(
            c["play_only"]["losses"]["longer_than"]["5"]
        ),
    }
    out = [f"| | {' | '.join(columns)} |", "|---|" + "---:|" * len(columns)]
    out += [
        f"| {name} | {' | '.join(cell(c) for c in columns.values())} |"
        for name, cell in rows.items()
    ]
    cells = [searched(w, c, pictures or {}) for w, c in columns.items()]
    out.append(f"| looks (pictures the model sees) | {' | '.join(cells)} |")
    hours = [laptop_hours(w, c, pictures or {}) for w, c in columns.items()]
    cells = [f"{h:.1f} ({h + LAPTOP_FILM_H:.1f})" if h else "-" for h in hours]
    name = "hours for 90 minutes on an i7-1270P, search (with the film), estimated"
    out.append(f"| {name} | {' | '.join(cells)} |")
    for kind, title in (("all", "all marks"), ("play_only", "play only")):
        if not against:
            break
        cells = []
        for w in columns:
            d = against["ways"].get(w, {}).get(kind)
            cells.append(
                f"{d['more_right']:+d} ({d['interval'][0]:+.0f} to {d['interval'][1]:+.0f})"
                if d and d["interval"]
                else "-"
            )
        name = f"more right marks than {against['base']}, {title} (95%)"
        out.append(f"| {name} | {' | '.join(cells)} |")
    return "\n".join(out)


def table(a) -> None:
    if a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    if bool(a.film) != bool(a.game_json):
        raise SystemExit("refused: --film and --game-json go together")
    if not set(a.film or ()) <= set(a.ways):
        raise SystemExit("refused: --film names paths that --ways does not")
    if a.against and a.against not in a.ways:
        raise SystemExit("refused: --against names a path that --ways does not")
    pictures = {k: float(v) for k, v in (p.split("=") for p in a.pictures)}
    version = run_version.capture(a)
    ways = {w: load(a.out_dirs / w) for w in a.ways}
    head = ways[a.ways[0]]
    if any(
        w["samples"] != head["samples"] or w["source"] != head["source"]
        for w in ways.values()
    ):
        raise SystemExit("refused: the paths are of other marks or another game")
    play = [tuple(map(int, p.split(":"))) for p in a.play.split(",")]
    marks = marks_in(head, play)
    columns, states = {}, {}
    for name, way in ways.items():
        run_version.progress(f"measuring {name}")
        columns[name], states[name] = column(way, marks, play, in_picture)
    on, brief = in_play(marks, marks, head["samples"], head["polygon"], head["fps"])
    against = None
    if a.against:
        base = states[a.against]
        against = {
            "base": a.against,
            "ways": {
                w: {
                    "all": right_against(states[w], base, marks, head["fps"]),
                    "play_only": right_against(states[w], base, on, head["fps"]),
                }
                for w in a.ways
                if w != a.against
            },
        }
    shown = {}
    if a.film:
        shown = passages(
            ways[a.film[0]],
            states[a.film[0]],
            [ways[w] for w in a.film],
            json.loads(a.game_json.read_bytes())["segments"],
            play,
        )
    if a.require_clean:
        run_version.check_unchanged(version)
    doc = {
        "schema": SCHEMA,
        "version": version,
        "play": play,
        "columns": columns,
        "against": against,
        "marks_in_play": {str(t): int(t in on) for t in sorted(marks)},
        "marks_outside_brief": {str(t): int(t in brief) for t in sorted(marks)},
        "pictures": pictures,
        "film": a.film,
        "passages": shown,
    }
    a.out.write_text(json.dumps(doc, indent=1, allow_nan=False))
    print(lines(columns, against, pictures))
    print("passages:", json.dumps(shown))


def spot(xy) -> list:
    """A place in source px, blank where there is none."""
    return [round(float(v), 1) if np.isfinite(v) else "" for v in xy]


def rows(a) -> None:
    """The marks, stretches and jumps behind a table, as CSV files with one line each."""
    if a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    version = run_version.capture(a)
    doc = json.loads(a.table.read_bytes())
    ways = {w: load(a.out_dirs / w) for w in doc["columns"]}
    head = next(iter(ways.values()))
    fps, play = head["fps"], [tuple(p) for p in doc["play"]]
    marks = marks_in(head, play)
    on, brief = in_play(marks, marks, head["samples"], head["polygon"], fps)
    states = {w: judge(v["path"], marks, v["size"], fps) for w, v in ways.items()}
    files: dict[str, tuple[list, list]] = {}
    lines_ = []
    for t, xy in sorted(marks.items()):
        side = next(k for k, test in SIDES.items() if test(xy[1]))
        line = [t, round(t / fps, 2), *(round(v, 1) for v in xy), side]
        line += [int(t in on), int(t in brief)]
        for w, way in ways.items():
            at = way["path"][t]
            line += [states[w][t], *spot(at), int(in_picture(way, t, xy))]
        lines_.append(line)
    each = [f"{w}_{k}" for w in ways for k in ("state", "x", "y", "in_picture")]
    fixed = ["frame", "at_s", "ball_x", "ball_y", "side", "in_play", "outside_brief"]
    files["marks"] = (fixed + each, lines_)
    for name, column_ in doc["columns"].items():
        right = sum(states[name][t] == "right" for t in marks)
        if right != column_["marks"]["rough"]:
            raise SystemExit(f"refused: {name} is not the path the table was made from")
    lost = []
    for given in a.causes:
        way, path = given.split("=", 1)
        for s in json.loads(Path(path).read_bytes())["stretches"]:
            longer = next((f">{v}" for v in (10, 5, 2) if s["seconds"] > v), "")
            lost.append(
                [way, s["first"], s["at_s"], round(s["seconds"], 2), s["cause"]]
                + [s["instead"], "near" if s["near"] else "far"]
                + ["yes" if s["cut_off"] else "no", longer]
            )
    if a.causes:
        names = [
            "path",
            "first_frame",
            "start_s",
            "seconds",
            "cause",
            "on_what_instead",
        ]
        names += ["side", "end_not_marked", "longer_than_s"]
        files["stretches_off_the_ball"] = (names, lost)
    files["without_a_position"] = (
        ["path", "first_frame", "start_s", "seconds", "marks", "marks_in_play"],
        [
            [w, p, round(p / fps, 2), round((q - p) / fps, 2)]
            + [sum(p <= t < q for t in frames) for frames in (marks, on)]
            for w, way in ways.items()
            for p, q in empty(way["frames"], play)
            if (q - p) / fps > 2
        ],
    )
    files["beside_the_field"] = (
        ["path", "start_s", "seconds", "marks", "right", "ball_elsewhere"],
        [
            [w, p["at_s"], round(p["seconds"], 1), p["marks"], p["right"]]
            + [int(p["elsewhere"])]
            for w, way in ways.items()
            for p in beside_field(way, states[w], marks)["passages"]
        ],
    )
    files["picture_jumps"] = (
        ["path", "degrees", "start_s"],
        [
            [w, degrees, s]
            for w, c in doc["columns"].items()
            for degrees, v in c["jumps"].items()
            for s in v["at_s"]
        ],
    )
    own = {w: set(way["frames"]) for w, way in ways.items()}
    files["looks"] = (
        ["frame", "at_s", *(f"{w}_{k}" for w in ways for k in ("x", "y", "own"))],
        [
            [t, round(t / fps, 2)]
            + [
                v
                for w, way in ways.items()
                for v in (*spot(way["path"][t]), int(t in own[w]))
            ]
            for t in sorted(set().union(*own.values()))
        ],
    )
    known = known_places(marks, len(head["path"]), fps)
    off = {w: degrees_off(v["path"], marks, v["size"], fps) for w, v in ways.items()}
    judged = sorted(next(iter(states.values())))
    told = {t: known[t] for t in judged}
    during, _ = in_play(told, marks, head["samples"], head["polygon"], fps)
    files["judged"] = (
        ["frame", "at_s", "known_x", "known_y", "in_play"]
        + [f"{w}_{k}" for w in ways for k in ("degrees_off", "state")],
        [
            [t, round(t / fps, 2), *spot(known[t]), int(t in during)]
            + [
                v
                for w in ways
                for v in (
                    "" if off[w][t] is None else round(off[w][t], 2),
                    states[w][t],
                )
            ]
            for t in judged
        ],
    )
    outline = {
        "polygon": head["polygon"],
        "fps": fps,
        "picture": head["size"],
        "looks": {w: way["settings"] for w, way in ways.items()},
        "play": play,
        "BRIDGE_S": BRIDGE_S,
        "TRUTH_GAP_S": TRUTH_GAP_S,
        "OUTSIDE_GAP_S": OUTSIDE_GAP_S,
        "LONG_S": LONG_S,
        "ROUGH_DEG": ROUGH_DEG,
        "GROSS_DEG": GROSS_DEG,
    }
    if a.require_clean:
        run_version.check_unchanged(version)
    a.out.mkdir(parents=True)
    (a.out / "outline.json").write_text(json.dumps(outline, allow_nan=False))
    for name, (names, lines_) in files.items():
        with (a.out / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([names, *lines_])
        print(f"{name}.csv: {len(lines_)}")
    (a.out / "version.json").write_text(json.dumps(version, allow_nan=False))


def cut(source: Path, out: Path, first: int, last: int) -> tuple[int, int]:
    """Copy the pictures from the key picture at or before ``first`` up to ``last``, without encoding.

    Returns the first picture copied and how many were; pictures are counted from the file's start."""
    import av  # noqa: PLC0415

    with av.open(str(source)) as src:
        video = src.streams.video[0]
        packets = [(p.pts, p.is_keyframe) for p in src.demux(video) if p.size]
    order = sorted(p for p, _ in packets)
    if [p for p, _ in packets] != order:
        raise SystemExit(f"refused: the pictures of {source} are not stored in order")
    start = max(i for i, (_, key) in enumerate(packets) if key and i <= first)
    with av.open(str(source)) as src, av.open(str(out), "w") as dst:
        video = src.streams.video[0]
        to = dst.add_stream_from_template(video)
        shift = order[start]
        for i, packet in enumerate(p for p in src.demux(video) if p.size):
            if i >= last:
                break
            if i >= start:
                packet.pts -= shift
                packet.dts = packet.pts
                packet.stream = to
                dst.mux(packet)
    return start, last - start


def films(a) -> None:
    from training.experiments.hare import clip_film  # noqa: PLC0415

    version = run_version.capture(a)
    doc = json.loads(a.table.read_bytes())
    game = json.loads((a.game_dir / "game.json").read_bytes())
    if game.get("video_rotation"):
        raise SystemExit("refused: films of a rotated game are not checked")
    ours, theirs = doc["film"]
    for name, (first, last) in doc["passages"].items():
        folder = a.out / name
        done = folder / "passage.json"
        if done.exists():
            print(f"kept: {folder}")
            continue
        if folder.exists():
            raise SystemExit(f"refused: {folder} is unfinished; delete it first")
        folder.mkdir(parents=True)
        seg = next(
            s
            for s in game["segments"]
            if s["global_offset"] <= first < s["global_offset"] + int(s["frames"])
        )
        offset = seg["global_offset"]
        clip = folder / "recording.mp4"
        start, count = cut(
            a.game_dir / f"{seg['seg']}.mp4", clip, first - offset, last - offset
        )
        with open(clip, "rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        for way in (theirs, ours):
            run_version.progress(f"drawing {name} for {way}")
            work = folder / f"path-{way}"
            work.mkdir()
            old = a.out_dirs / way
            receipt = json.loads((old / "cpu-receipt.json").read_bytes())
            camera = json.loads((old / "clip-framer-camera-path.json").read_bytes())
            rows = camera["frames"][offset + start : offset + start + count]
            for file, part in (
                ("cpu-receipt.json", receipt | {"source_sha256": sha}),
                ("clip-framer-camera-path.json", camera | {"frames": rows}),
                (
                    "field_polygon.json",
                    json.loads((old / "field_polygon.json").read_bytes()),
                ),
            ):
                (work / file).write_text(json.dumps(part))
            args = ["--clip", clip, "--work", work, "--out", folder / f"{way}.mp4"]
            args += ["--seconds", PASSAGE_S + 5]
            if way == ours:
                args += ["--below", folder / f"{theirs}-whole.mp4"]
                args += ["--names", *(a.names or ("", ""))]
            clip_film.main([str(v) for v in args])
        if a.require_clean:
            run_version.check_unchanged(version)
        done.write_text(
            json.dumps(
                {
                    "version": version,
                    "segment": seg["seg"],
                    "frames": [offset + start, last],
                    "source_sha256": sha,
                }
            )
        )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="what", required=True)
    t = sub.add_parser("table")
    t.add_argument("--ways", nargs="+", required=True)
    t.add_argument("--film", nargs=2, metavar=("OURS", "RELEASED"))
    t.add_argument("--game-json", type=Path, help="with --film, to pick passages")
    t.add_argument("--play", required=True)
    t.add_argument("--against", help="the path the others are compared with")
    t.add_argument(
        "--pictures",
        nargs="*",
        default=[],
        metavar="FINDER=N",
        help="at one look; WAY=N: tiles of Detector B",
    )
    r = sub.add_parser("rows")
    r.add_argument("--table", type=Path, required=True)
    r.add_argument(
        "--causes", nargs="*", default=[], metavar="WAY=FILE", help="loss_causes files"
    )
    f = sub.add_parser("films")
    f.add_argument("--table", type=Path, required=True)
    f.add_argument("--game-dir", type=Path, required=True)
    f.add_argument("--names", nargs=2, metavar=("TOP", "BOTTOM"))
    s = sub.add_parser("showcase")
    s.add_argument("--table", type=Path, required=True)
    s.add_argument("--game-json", type=Path, required=True)
    s.add_argument("--rows", type=Path, required=True)
    s.add_argument("--film", nargs=2, required=True, metavar=("OURS", "RELEASED"))
    s.add_argument("--stretch", help="FIRST:LAST, a stretch named before the run")
    for p in (t, r, f, s):
        p.add_argument("--out-dirs", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--require-clean", action="store_true")
    a = ap.parse_args(argv)
    {"table": table, "rows": rows, "films": films, "showcase": showcase}[a.what](a)


if __name__ == "__main__":
    main()
