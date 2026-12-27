"""Which way is the candidate? The ball in the picture at 95% of the marks, then the fewest hours. Set 2026-12-26 in
training/docs/EXPERIMENTS.md ("third form"), after the first game's tables on the retrained Hare's finds were read, before the second's.

1. Out: ``TOO_LONG_H`` hours or more on either game, unrounded.
2. Qualifies: on each game the ball is in the picture at ``needed`` marks in play or more. The count decides, not a rounded share.
3. Of those: the fewest hours (the higher of a way's games). Ways within ``LEVEL_H`` of the fewest are level: the better share within
   3 widths in the worse game decides, then the fewer hours.
4. If none qualifies: the best share in the picture in the worse game; then the fewer hours.
5. The ways of ``late`` (``-fill``, ``-noplayers`` and those added after the rule) are never named. One that would have been is "second".
6. Beside the name: the ways whose paired difference in marks in the picture has an interval with zero in it on every game, "not told
   apart from the name". The fastest of them is the challenger.

``name_by_widths`` is the rule before it: within 3 widths at ``CLOSE`` and at most ``LOSSES`` losses, else the fewest losses.
A **loss**, in the tables "a stretch of 5 s or more away from the reference", is ``LOSS_LOOKS`` looks or more, one after the other, at which a way has no position or is over 60 px from the strong path
(``strong_path.apart``). Only looks of the halves at which the strong path has a place count; one without is passed over: it neither
counts nor ends the stretch. A look at which the way is with the strong path ends it, and so does half-time.

Reported since the evening of that day, and naming nothing: the times the ball is out of the camera's picture for ``AWAY_S`` or more, the
goal being at most ``TIMES`` a game and none over ``FAR_TOO_LONG_S``. The strong path's place outside the camera's view stands in for the
ball: the strong path is not the ball, so its own camera ("release") and that of ``b`` are printed too. The seconds of a stretch are its
looks times the frames between two looks. ``--stretches`` writes them down one by one, to be looked at in the film.

With ``--reference`` (a reference model's finds) each of these times is "both references agree" if at ``AGREE`` of its looks or more one of its
finds lies within ``AGREE_PX`` of the strong path's place, otherwise "disputed".

With ``--players`` (the files with Detector B's boxes of players) also "right player": of the marks in play whose ball is at a player, at how
many the way's position is at the same one (``at_player``). A way without a position is not. Within 3 widths is printed near and far too,
to be read against ``NEAR_FAR``, lines drawn after these tables were seen.

Usage: python -m training.experiments.hare.name_way --game NAME WAYS ROUND GAME_JSON [--game ...] [--out FILE]

The same NAME twice adds the ways of a second count of that game; a way in both must be the same in both.
WAYS is the folder of ``count_ways``, ROUND the folder in it with the tables (WAYS itself if it was counted in one round).
"""

import argparse
import csv
import json
import math
from pathlib import Path

from training.experiments.hare.strong_path import apart
from training.experiments.hare.two_stage_finds import (
    AIMED,
    FILL,
    FOURTH,
    LOST,
    NO_PLAYERS,
    WARY,
    WARY_CHOICE,
    WARY_FIELD,
    WARY_KEPT,
)

LOSS_LOOKS = 13  # 5 s at every 8th frame
TOO_LONG_H, CLOSE, LOSSES = 8.0, 0.85, 4
LEVEL_H = 0.05
AWAY_S, FAR_TOO_LONG_S, TIMES = 5.0, 8.0, 4
STRONG = "release"
AGREE, AGREE_PX = 0.5, 60.0
KINDS = "both references agree", "disputed"
NEAR_FAR = {"near": 0.85, "far": 0.70}
BOX_FRAMES = 4  # a mark is judged against the boxes of a frame this near
ADDED = {"b-hare2s-prev-keepc", "b-hare1s-prev-keepc-2nd", "b-hare2s-prev-keepc-2nd", "b-hare-mix0-2nd"}  # fmt: skip


def late(way: str) -> bool:
    """Whether a way was added after the rule, is filled, has no search for players, another camera or a wary chooser: it is counted, but not named."""
    return way in ADDED or way.endswith(
        (
            FILL,
            FOURTH,
            LOST,
            NO_PLAYERS,
            WARY,
            WARY_CHOICE,
            WARY_KEPT,
            WARY_FIELD,
            *AIMED,
        )  # fmt: skip
    )


def needed(marks: int) -> int:
    """The fewest marks in the picture that are 95% of ``marks``."""
    return -(-19 * marks // 20)


def runs(bad: dict, play) -> list[list[int]]:
    """The frames of ``bad`` = {frame: whether}, one after the other as far as it holds; half-time ends a run."""
    out: list[list[int]] = []
    for begin, end in play:
        run: list[int] = []
        for t in sorted(t for t in bad if begin <= t < end):
            if bad[t]:
                run.append(t)
                continue
            out.append(run)
            run = []
        out.append(run)
    return [r for r in out if r]


def losses(places: dict, strong: dict, looks, play) -> list[list[int]]:
    """The losses of a path; each is the looks at which it is apart. ``play``: first frame and end of each half."""
    here = [t for t in looks if any(p <= t < q for p, q in play)]
    return [r for r in runs(apart(places, strong, here), play) if len(r) >= LOSS_LOOKS]


def view_edge(view, command):
    """The outline of the picture in the recording, as ``RenderedView.contains`` has it, from the edge of the view alone: every look
    of a game would take minutes with the whole map."""
    import cv2  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    from video_grouper.inference.cylindrical_view import crop_box  # noqa: PLC0415
    from video_grouper.pipeline.steps.render import _frame_view  # noqa: PLC0415

    cfg, pano = view.cfg, view.geometry.leveled_pano
    if cfg.render_projection != "cylindrical" or pano is None or view.motion is not None:  # fmt: skip
        raise SystemExit("refused: the picture is not a cut from one fixed map")
    p, yaw = _frame_view(tuple(map(float, command)), view.geometry, cfg, view.yaw_min, view.yaw_max, view.width, view.height,
                         cfg.render_output_width, cfg.render_output_height)  # fmt: skip
    x0, y0, w, h = crop_box(pano, p, yaw)
    sx, sy = w / p.out_w, h / p.out_h
    left, top = x0 + (sx - 1) / 2, y0 + (sy - 1) / 2

    def line(col: int, row: int, size: tuple[int, int]):
        cut = np.array([[sx, 0.0, left + col * sx], [0.0, sy, top + row * sy]])
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        x, y = (cv2.warpAffine(m, cut, size, flags=flags, borderMode=cv2.BORDER_REPLICATE).ravel() for m in (pano.map_x, pano.map_y))  # fmt: skip
        return np.stack([x, y], 1)

    across, down = (p.out_w, 1), (1, p.out_h)
    parts = [line(0, 0, across), line(p.out_w - 1, 0, down), line(0, p.out_h - 1, across)[::-1], line(0, 0, down)[::-1]]  # fmt: skip
    return np.concatenate(parts).astype(np.float32).reshape(-1, 1, 2)


def shown(view, camera, places: dict) -> dict[int, bool]:
    """{frame: whether the place there is inside the picture}."""
    import cv2  # noqa: PLC0415

    return {
        t: cv2.pointPolygonTest(view_edge(view, camera[t]), (float(xy[0]), float(xy[1])), False) >= 0
        for t, xy in places.items()
    }  # fmt: skip


def at_player(place, boxes, wide: float) -> int | None:
    """Which box the place is at: inside it, widened by ``wide`` on every side; of several the one with the nearest middle of the feet."""
    x, y = place
    inside = [
        (math.dist((x, y), ((b[0] + b[2]) / 2, b[3])), n)
        for n, b in enumerate(boxes)
        if b[0] - wide <= x <= b[2] + wide and b[1] - wide <= y <= b[3] + wide
    ]
    return min(inside)[1] if inside else None


def at_the_ball(marks: list[dict], outline: dict, people: dict[int, list]) -> list[tuple]:  # fmt: skip
    """(mark, boxes, which) for the marks whose ball is at a player."""
    from training.experiments.hare.scoreboard import widths_at  # noqa: PLC0415

    balls = [(float(r["ball_x"]), float(r["ball_y"])) for r in marks]
    wide = widths_at(balls, outline["polygon"], outline["picture"]).tolist()
    out = []
    for r, ball, w in zip(marks, balls, wide, strict=True):
        t = min(people, key=lambda f: abs(f - int(r["frame"])))
        if abs(t - int(r["frame"])) > BOX_FRAMES:
            continue
        who = at_player(ball, people[t], w)
        if who is not None:
            out.append((r, people[t], who))
    return out


def same_player(way: str, held: list[tuple], outline: dict) -> dict[str, int]:
    """Of ``at_the_ball``'s marks, near and far, how many have the way's position at the same player, by the same test."""
    from training.experiments.hare.scoreboard import widths_at  # noqa: PLC0415

    out = {"near": 0, "far": 0}
    for r, boxes, who in held:
        if r[f"{way}_x"]:
            at = float(r[f"{way}_x"]), float(r[f"{way}_y"])
            wide = float(widths_at([at], outline["polygon"], outline["picture"])[0])
            out[r["side"]] += at_player(at, boxes, wide) == who
    return out


def times_away(dark: list[list[int]], step: int, fps: float, strong: dict, camera, segments: list[dict], second: dict | None = None) -> list[dict]:  # fmt: skip
    """The runs of ``dark`` of ``AWAY_S`` or more, each with its frames, its seconds, and where the strong path's place and the middle of the
    camera (and its width in degrees) were at its first, middle and last look. ``second``: {look: the second reference's finds}."""

    def agree(t: int) -> bool:
        return any(math.dist(f[:2], strong[t]) <= AGREE_PX for f in (second or {}).get(t, ()))  # fmt: skip

    def at(t: int) -> dict:
        s = max((s for s in segments if s["global_offset"] <= t), key=lambda s: s["global_offset"])  # fmt: skip
        return {
            "frame": t, "segment": s["seg"], "frame in segment": t - s["global_offset"],
            "strong path": [round(float(v), 1) for v in strong[t]], "camera": [round(float(v), 1) for v in camera[t]],
        }  # fmt: skip

    return [
        {
            "first": r[0], "last": r[-1], "seconds": round(float(len(r) * step / fps), 1), "begins at second": round(r[0] / fps, 1),
            "places": [at(t) for t in (r[0], r[len(r) // 2], r[-1])],
        } | ({} if second is None else {
            "looks where the references agree": round(sum(map(agree, r)) / len(r), 3),
            "kind": "both references agree" if sum(map(agree, r)) >= AGREE * len(r) else "disputed",
        })
        for r in dark if len(r) * step / fps >= AWAY_S
    ]  # fmt: skip


def told(away: list[dict]) -> str:
    """Three cells: how many times, how many too long, and the longest; of all, of those both references agree on, of the disputed."""

    def cell(those: list[dict]) -> str:
        longest = max((r["seconds"] for r in those), default=0.0)
        return f"{len(those)}, {sum(r['seconds'] > FAR_TOO_LONG_S for r in those)}, {longest} s"  # fmt: skip

    known = all("kind" in r for r in away)
    return " | ".join([cell(away), *(cell([r for r in away if r["kind"] == k]) if known else "-" for k in KINDS)])  # fmt: skip


def name(ways: dict[str, dict[str, dict]]) -> dict:
    """``ways``: {way: {game: {"hours", "in the picture", "marks", "close" (a share)}}}. The named way, by which step, and what each fails."""
    fails: dict[str, list[str]] = {}
    for way, games in ways.items():
        fails[way] = [f"{g}: {r['hours']:.2f} h" for g, r in games.items() if r["hours"] >= TOO_LONG_H]  # fmt: skip
        fails[way] += [f"{g}: {r['in the picture']} of {r['marks']} in the picture, {needed(r['marks'])} needed"
                       for g, r in games.items() if r["in the picture"] < needed(r["marks"])]  # fmt: skip
    hours = {w: max(r["hours"] for r in g.values()) for w, g in ways.items()}
    seen = {w: min(r["in the picture"] / r["marks"] for r in g.values()) for w, g in ways.items()}  # fmt: skip
    close = {w: min(r["close"] for r in g.values()) for w, g in ways.items()}
    short = [w for w in ways if hours[w] < TOO_LONG_H]
    good = [w for w in short if not fails[w]]
    least = min((hours[w] for w in good), default=0.0)

    def by_hours(w):
        level = round(hours[w] - least, 6) <= LEVEL_H
        return (0, -close[w], hours[w]) if level else (1, hours[w], -close[w])

    order = sorted(good, key=by_hours) if good else sorted(short, key=lambda w: (-seen[w], hours[w]))  # fmt: skip
    return {"named": order[0] if order else None, "step": 3 if good else 4, "order": order, "fails": fails}  # fmt: skip


def name_by_widths(ways: dict[str, dict[str, dict]]) -> dict:
    """``ways``: {way: {game: {"hours", "close" (a share), "losses" (how many)}}}. The named way, by which step, and what each fails."""
    fails: dict[str, list[str]] = {}
    for way, games in ways.items():
        fails[way] = [f"{g}: {r['hours']:.2f} h" for g, r in games.items() if r["hours"] >= TOO_LONG_H]  # fmt: skip
        fails[way] += [f"{g}: {100 * r['close']:.1f}% within 3 widths" for g, r in games.items() if r["close"] < CLOSE]  # fmt: skip
        fails[way] += [f"{g}: {r['losses']} losses" for g, r in games.items() if r["losses"] > LOSSES]  # fmt: skip

    def worse(way):
        rows = ways[way].values()
        return max(r["losses"] for r in rows), -min(r["close"] for r in rows), max(r["hours"] for r in rows)  # fmt: skip

    short = [w for w in ways if worse(w)[2] < TOO_LONG_H]
    good = [w for w in short if not fails[w]]
    order = sorted(good, key=lambda w: (worse(w)[2], worse(w)[1])) if good else sorted(short, key=worse)  # fmt: skip
    return {"named": order[0] if order else None, "step": 3 if good else 4, "order": order, "fails": fails}  # fmt: skip


def name_all(ways: dict[str, dict[str, dict]]) -> dict:
    """``name`` among the ways that can be named, the late one that would have been named by the same rule, and the name of the rule before."""
    can = {w: g for w, g in ways.items() if not late(w)}
    everyone = name(ways)
    first = everyone["named"]
    return name(can) | {
        "second": first if first and late(first) else None,
        "order with the late ones": everyone["order"],
        "fails": everyone["fails"],
        "by the rule of 3 widths": name_by_widths(can)["named"],
    }


def not_told_apart(named: str, ways: dict[str, dict[str, dict]], marks: dict[str, list[dict]]) -> dict:  # fmt: skip
    """{way: {game: [net marks in the picture against ``named``, its interval]}} for the ways under ``TOO_LONG_H`` whose intervals all
    have zero in them, the fastest first. ``marks``: {game: the rows of its marks in play}."""
    from training.experiments.hare.lakefront_table import (  # noqa: PLC0415
        pair,
        passages,
    )

    out: dict[str, tuple[float, dict]] = {}
    for way, games in ways.items():
        hours = max(r["hours"] for r in games.values())
        if way == named or late(way) or hours >= TOO_LONG_H:
            continue
        nets = {}
        for g, rows in marks.items():
            rows = sorted(rows, key=lambda r: float(r["at_s"]))
            two = [{f"{k}_state": "right" if r[f"{w}_in_picture"] == "1" else "" for k, w in (("a", named), ("b", way))} for r in rows]  # fmt: skip
            got = pair(two, "a", "b", passages(rows))
            nets[g] = [got["net"], *got["interval"]]
        if all(low <= 0 <= high for _, low, high in nets.values()):
            out[way] = hours, nets
    return {w: out[w][1] for w in sorted(out, key=lambda w: out[w][0])}


def halves(game_json: Path) -> list[tuple[int, int]]:
    """First frame and end of each half, counted over the segments."""
    doc = json.loads(game_json.read_bytes())
    at = {s["seg"]: s["global_offset"] for s in doc["segments"]}
    play = [p for p in doc["game_state"] if p["phase"].endswith("_half")]
    return [(at[p["start"][0]] + p["start"][1], at[p["end"][0]] + p["end"][1]) for p in play]  # fmt: skip


def read(work: Path, part: Path, game_json: Path, players=(), reference=None) -> tuple[dict[str, dict], list[dict]]:  # fmt: skip
    """{way: its row} of one game, from the finished tables of ``count_ways``, and the rows of its marks in play."""
    import numpy as np  # noqa: PLC0415

    from training.cli.cohort_measure import RenderedView  # noqa: PLC0415
    from training.experiments.hare.clip_path import (  # noqa: PLC0415
        join,
        reference_finds,
    )
    from training.experiments.hare.game_table import load  # noqa: PLC0415
    from training.experiments.hare.two_stage_finds import (  # noqa: PLC0415  # fmt: skip
        passes_of,
        strong_places,
        within_widths,
    )

    with (part / "tiles-all.csv").open(newline="") as f:
        printed = {r["way"]: float(r["hours_every_8"]) for r in csv.DictReader(f)}
    # the tables round the hours; the rule compares them as reckoned
    margin = json.loads((work / "setting.json").read_bytes())["hare_margin"]
    field = work / "out" / "b" / "field_polygon.json"
    rows = passes_of(work / "finds" / "tiles.csv", work / "out", list(printed), field, margin)  # fmt: skip
    hours = {r["way"]: r["hours_unrounded"] for r in rows}
    if other := [r["way"] for r in rows if r["hours_every_8"] != printed[r["way"]]]:
        raise SystemExit(f"refused: the table has other hours for {', '.join(other)}")
    with (part / "rows" / "marks.csv").open(newline="") as f:
        marks = [r for r in csv.DictReader(f) if r["in_play"] == "1"]
    outline = json.loads((part / "rows" / "outline.json").read_bytes())
    within_widths(marks, outline)
    sides = {s: [r for r in marks if r["side"] == s] for s in NEAR_FAR}
    held = at_the_ball(marks, outline, join([Path(p) for p in players])[1]) if players else []  # fmt: skip
    play = halves(game_json)
    segments = json.loads(game_json.read_bytes())["segments"]
    if f"{STRONG}_in_picture" in marks[0]:
        hours[STRONG] = None
    asked = json.loads((work / "out" / "b" / "looks.json").read_bytes())["frames"]
    looks = sorted(map(int, asked))
    strong, view, second, out = None, None, None, {}
    ball = {int(r["frame"]): (float(r["ball_x"]), float(r["ball_y"])) for r in marks}  # fmt: skip
    step = min(np.diff(looks))
    for way, h in hours.items():
        path = load(work / "out" / way)
        if strong is None:
            strong = strong_places(work / "out" / "release", path["source"], looks)
            here = {t: xy for t, xy in strong.items() if any(p <= t < q for p, q in play)}  # fmt: skip
            view = RenderedView(path["polygon"], *path["size"])
            second = reference_finds(reference, game_json.parent, here) if reference else None  # fmt: skip
        at = path["path"]
        places = {t: tuple(at[t]) for t in looks if not np.isnan(at[t][0])}
        lost = losses(places, strong, looks, play)
        longest = max(lost, key=len, default=[])
        seen = {int(r["frame"]): r[f"{way}_in_picture"] == "1" for r in marks}
        again = shown(view, path["camera"], ball)
        if (differ := sum(again[t] != seen[t] for t in seen)) > len(seen) / 100:
            raise SystemExit(f"refused: {way} has {differ} marks on the other side of the picture's edge than its table")  # fmt: skip
        out_of_it = {t: not v for t, v in shown(view, path["camera"], here).items()}
        dark = runs(out_of_it, play)
        away = times_away(dark, step, path["fps"], here, path["camera"], segments, second)  # fmt: skip
        missed = max(runs({t: not v for t, v in seen.items()}, play), key=lambda r: (len(r), r[-1] - r[0]), default=[])  # fmt: skip
        close = sum(bool(r["close"][way]) for r in marks)
        nowhere = sum(t not in places for r in lost for t in r)
        far = sum(map(len, lost)) - nowhere
        out[way] = {
            "hours": h,
            "within 3 widths": close,
            "marks": len(marks),
            "close": close / len(marks),
            "within 3 widths by side": {s: [sum(bool(r["close"][way]) for r in rows), len(rows)] for s, rows in sides.items()},
            "right player": {s: [n, sum(r["side"] == s for r, *_ in held)] for s, n in same_player(way, held, outline).items()},
            "losses": len(lost),
            "longest loss, looks": len(longest),
            "longest loss, seconds": round((longest[-1] - longest[0]) / path["fps"], 1) if longest else 0.0,
            "seconds in losses without a position": round(float(nowhere * step / path["fps"]), 1),
            "seconds in losses far off": round(float(far * step / path["fps"]), 1),
            "losses begin at second": [round(r[0] / path["fps"], 1) for r in lost],
            "in the picture": sum(seen.values()),
            "marks in a row out of the picture": len(missed),
            "marks in a row out of the picture, seconds": round((missed[-1] - missed[0]) / path["fps"], 1) if missed else 0.0,
            "seconds the strong place is out of view": round(float(sum(map(len, dark)) * step / path["fps"]), 1),
            "longest the strong place is out of view, seconds": round(float(max(map(len, dark), default=0) * step / path["fps"]), 1),
            "times out of view": len(away),
            "times out of view, too long": sum(r["seconds"] > FAR_TOO_LONG_S for r in away),
            "out of view": away,
        }  # fmt: skip
    return out, marks


def sided(counts: dict[str, list[int]]) -> str:
    """The cells of near and far: the count, of how many, and the share."""
    return " | ".join(f"{n} of {m} ({100 * n / m:.0f}%)" if m else "-" for n, m in (counts[s] for s in NEAR_FAR))  # fmt: skip


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("--game", nargs=4, action="append", required=True, metavar=("NAME", "WAYS", "ROUND", "GAME_JSON"))  # fmt: skip
    ap.add_argument("--out", type=Path)
    ap.add_argument("--players", nargs="+", action="append", default=[], metavar=("NAME", "FILE"))  # fmt: skip
    ap.add_argument("--reference", nargs=2, action="append", default=[], metavar=("NAME", "FILE"), help="a reference model's finds")  # fmt: skip
    ap.add_argument("--stretches", nargs="+", metavar=("FILE", "WAY"), help="write the times these ways' cameras are away")  # fmt: skip
    a = ap.parse_args(argv)
    games: dict[str, dict] = {}
    marks: dict[str, list[dict]] = {}
    players = {g: files for g, *files in a.players}
    second = dict(a.reference)
    for given, what in ((players, "--players"), (second, "--reference")):
        if given and given.keys() != {g for g, *_ in a.game}:
            raise SystemExit(f"refused: {what} for every game or for none")
    for g, *rest in a.game:
        ways, rows = read(*map(Path, rest), players.get(g, ()), second.get(g))
        if g in games:
            if other := [w for w in ways if w in games[g] and ways[w] != games[g][w]]:
                raise SystemExit(f"refused: the two counts of {g} differ in {', '.join(other)}")  # fmt: skip
            if [r["frame"] for r in rows] != [r["frame"] for r in marks[g]]:
                raise SystemExit(f"refused: the two counts of {g} have other marks")
            rows = [x | y for x, y in zip(rows, marks[g], strict=True)]
        games[g], marks[g] = games.get(g, {}) | ways, rows
    print("the camera's settings are the same for every way; its view is judged against the strong path, a stand-in for the ball")  # fmt: skip
    print("within 3 widths is read against " + ", ".join(f"{100 * v:.0f}% {s}" for s, v in NEAR_FAR.items()) + ", lines drawn after these tables were seen")  # fmt: skip
    head = (
        f"in the picture | strong place out of view for {AWAY_S:g} s or more: times, over {FAR_TOO_LONG_S:g} s, longest | of them both references agree | disputed | "
        "most marks in a row out of the picture (seconds) | strong place out of view, s in all | "
        "within 3 widths | near | far | right player, near | far | hours | "
        "stretches of 5 s or more away from the reference | seconds in them: without a position + over 60 px off | longest"
    )
    columns = head.count("|") + 1
    print("| way | " + " | ".join(f"{g}: {head}" for g in games) + " |")
    print("|---" * (1 + columns * len(games)) + "|")
    every = list(dict.fromkeys(w for rows in games.values() for w in rows))
    for w in every:
        cells = []
        for rows in games.values():
            r = rows.get(w)
            if not r:
                cells.append(" | ".join("-" * columns))
                continue
            without, far = r["seconds in losses without a position"], r["seconds in losses far off"]  # fmt: skip
            h = r["hours"]
            h = "-" if h is None else f"{h:.{2 if 7.5 <= h <= 8.5 else 1}f}"
            cells.append(
                f"{r['in the picture']} of {r['marks']} ({100 * r['in the picture'] / r['marks']:.1f}%) | "
                f"{told(r['out of view'])} | "
                f"{r['marks in a row out of the picture']} ({r['marks in a row out of the picture, seconds']}) | "
                f"{r['seconds the strong place is out of view']:.0f} | "
                f"{r['within 3 widths']} of {r['marks']} ({100 * r['close']:.1f}%) | "
                f"{sided(r['within 3 widths by side'])} | {sided(r['right player'])} | {h} | {r['losses']} | "
                f"{without + far:.0f}: {without:.0f} + {far:.0f} | {r['longest loss, seconds']} s"
            )
        print(f"| {w} | " + " | ".join(cells) + " |")
    if len(games) == 1:
        print("one game only: this names nothing")
        got = None
    else:
        both = [
            w
            for w in every
            if w != STRONG and all(w in rows for rows in games.values())
        ]
        ways = {w: {g: rows[w] for g, rows in games.items()} for w in both}
        got = name_all(ways)
        named = got["named"]
        fails = got["fails"].get(named)
        print(f"provisional name, by step {got['step']}: {named}; it fails: {fails or 'nothing'}")  # fmt: skip
        print("in the order of that step: " + ", ".join(got["order"]))
        print(f"by the rule of 3 widths and losses the name would have been {got['by the rule of 3 widths']}")  # fmt: skip
        if named:
            got["not told apart"] = near = not_told_apart(named, ways, marks)
            got["challenger"] = next(iter(near), None)
            print(f"not told apart from the name in marks in the picture, the fastest first; the first is the challenger: {near or 'none'}")  # fmt: skip
        if second := got["second"]:
            print(f"second, of the late ways: {second}; it fails: {got['fails'][second] or 'nothing'}")  # fmt: skip
            print("in that order with the late ways: " + ", ".join(got["order with the late ones"]))  # fmt: skip
    if a.stretches:
        file, *those = a.stretches
        if gone := [w for w in those for rows in games.values() if w not in rows]:
            raise SystemExit(f"refused: no row of {', '.join(dict.fromkeys(gone))} on every game")  # fmt: skip
        Path(file).write_text(json.dumps({g: {w: rows[w]["out of view"] for w in those} for g, rows in games.items()}, indent=1))  # fmt: skip
    if a.out:
        a.out.write_text(json.dumps({"games": games, "name": got}, indent=1))


if __name__ == "__main__":
    main()
