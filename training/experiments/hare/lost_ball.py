"""Why is the path off the ball: was it not seen, or seen and not chosen? And does another way of choosing help?

Works on folders of ``clip_path`` made from the same finds, the first being the way it is done now. No video is
decoded and no model runs. Reads marks to score only.

``one``: a clip or a game. For every mark, and every stretch of ``LONG_S`` or more off the ball between close
marks, the ball is at the nearest look
  ``best``       the best find the chooser was given,
  ``given``      among the finds it was given,
  ``left_out``   found with a score of ``SEEN`` or more, but not given (a spare ball by the rule, or not among the best 12),
  ``not_found``  none of these.
A find is the ball within ``TOLERANCE`` px of it. At a look beside a lone mark the ball has moved, so ``MOVED`` px are
added for every frame between them. Also counted: the time on a wrong object that the chooser charges today for being far from
the players, which is what that charge is there to prevent.
For every other folder: the marks regained and lost against the first, near and far apart, and the same by passage.
Marks at most ``PASSAGE_S`` apart are one passage, because neighbouring marks are won or lost together.

``total``: several of those files together, with the rule of EXPERIMENTS.md for every other folder.

Usage: python -m training.experiments.hare.lost_ball one --work DIR [DIR ...] --marks FILE --players FILE [FILE ...]
       [--finds FILE [FILE ...]] [--play FIRST:LAST,FIRST:LAST] --out FILE --require-clean
   or: ... lost_ball total --reports FILE [FILE ...] --out FILE --require-clean
"""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from training.experiments.hare import run_version
from training.experiments.hare.clip_path import join
from training.experiments.hare.path_score import (
    fill,
    judge,
    known_places,
    read_marks,
    recovery,
)

SCHEMA = "hare_lost_ball/1"
TOLERANCE, MOVED, SEEN = 30, 15, 0.2
NEAR_Y = 1000
BRIDGE_S = 1.0  # the gap in a path that is filled in, as in the clip tests
LOOK_AWAY = 4  # frames between a mark and the look it is judged by
LONG_S, PASSAGE_S = 2.0, 10.0
OUTSIDE_PX = 25  # more than this beside the outline is off the field
STATES = ("right", "near", "wrong", "none")
# The rule, fixed before the first run (EXPERIMENTS 2026-12-24).
MIN_BETTER = 3  # passages that must get better, and as many more than get worse
MAX_WRONG = 0.01  # more of the time on a wrong object, over all
MAX_WRONG_ONE = 0.02  # the same in any one clip
CLEARLY = 3  # marks "off" must gain more than "metres", near and far, to be taken in its place


def bands(marks) -> dict[str, list]:
    return {
        "near": [m for m in marks if m["near"]],
        "far": [m for m in marks if not m["near"]],
    }


def seen(t, xy, known, looks, given, found) -> str:
    """How the finder and the chooser's list have the ball that is at ``xy`` in frame ``t``."""
    i = int(np.abs(looks - t).argmin())
    look = int(looks[i])
    if abs(look - t) > LOOK_AWAY:
        return "no_look"
    reach = TOLERANCE
    if np.isfinite(known[look, 0]):
        xy = known[look]
    else:
        reach += MOVED * abs(look - t)
    order = sorted(given[look], key=lambda f: -f[2])
    on = [i for i, f in enumerate(order) if math.dist(f[:2], xy) <= reach]
    if on:
        return "best" if on[0] == 0 else "given"
    if any(f[2] >= SEEN and math.dist(f[:2], xy) <= reach for f in found.get(look, ())):
        return "left_out"
    return "not_found"


def charged(xy, boxes, size, polygon, cfg) -> bool:
    """Does the chooser charge a find at ``xy`` today for being far from the players?"""
    from video_grouper.inference.experiment_framer import (  # noqa: PLC0415
        SRC_HFOV,
        away_from_play,
        infield_player_angles,
        track_angles,
    )
    from video_grouper.inference.field_geometry import (  # noqa: PLC0415
        field_lateral_yaw_extent,
    )

    w, h = size
    rows = np.asarray([b[:4] for b in boxes], float).reshape(-1, 4) / [w, h, w, h]
    players = infield_player_angles([rows], w, h, polygon, cfg)[0]
    low, high = field_lateral_yaw_extent(polygon, w, SRC_HFOV)
    at = np.asarray([xy], float)
    return bool(away_from_play(at, track_angles(at, w, h, cfg), players, None, cfg, high - low)[0])  # fmt: skip


def stretches(state, fps) -> list[tuple[int, int]]:
    """First and last frame of every stretch off the ball of ``LONG_S`` or more, between close marks."""
    out, first, last = [], None, None
    for t in [*sorted(state), None]:
        off = t is not None and state[t] != "right"
        if first is not None and (not off or t != last + 1):
            if last - first + 1 >= LONG_S * fps:
                out.append((first, last))
            first = None
        if off:
            first = t if first is None else first
            last = t
    return out


def chooser_now(work):
    """The settings the path of ``work`` was chosen with."""
    from video_grouper.inference.experiment_framer import TrackConfig  # noqa: PLC0415

    doc = json.loads((Path(work) / "clip-framer-diagnostics.json").read_bytes())
    config = doc["track_config"].items()
    return TrackConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in config})


def read_way(work, marks, play) -> dict:
    """The path of ``work``, what it could choose from, and where the marks say the ball was."""
    work = Path(work)

    def read(name):
        return json.loads((work / name).read_bytes())

    receipt = read("cpu-receipt.json")
    n, size = receipt["frame_count"], (receipt["source_width"], receipt["source_height"])  # fmt: skip
    fps = n / receipt["source_seconds"]
    samples = [
        r
        for r in read_marks(marks, receipt["source_sha256"])["samples"]
        if not play or any(a <= r["frame"] < b for a, b in play)
    ]
    ball = {r["frame"]: r["source_xy"] for r in samples if r["state"] == "ball"}
    track = read("hare-track-evidence.json")["final"]
    path = {int(t): p[:2] for t, p in track.items() if p[2] != "interp"}
    frames = sorted(path)
    xy = np.array([path[t] for t in frames], float).reshape(-1, 2)
    filled = fill(frames, xy, n, round(BRIDGE_S * fps))
    given = {int(t): f for t, f in read("looks.json")["frames"].items()}
    charge = receipt.get("outside_weight")
    return {
        "crowd": receipt["crowd"] + (f"-outside{charge:g}" if charge else ""),
        "n": n,
        "fps": fps,
        "size": size,
        "samples": samples,
        "ball": ball,
        "path": path,
        "frames": frames,
        "filled": filled,
        "state": judge(filled, ball, size, fps),
        "known": known_places(ball, n, fps),
        "given": given,
        "looks": np.array(sorted(given)),
        "polygon": np.asarray(read("field_polygon.json")["polygon"], np.float32),
    }


def outside_long(way, play) -> list[list[float]]:
    """``[first frame, seconds]`` of every stretch of ``PASSAGE_S`` or more that the path stays beside the field.

    Needs no marks. A ball fetched after it went out is back sooner, so a long one is a second ball."""
    from training.experiments.hare.field_score import edge_px  # noqa: PLC0415

    out, first, last = [], None, None
    looks = [t for t in way["frames"] if not play or any(a <= t < b for a, b in play)]
    for t in [*looks, None]:
        if t is not None and edge_px(way["polygon"], way["path"][t]) < -OUTSIDE_PX:
            if first is None or t - last > BRIDGE_S * way["fps"]:
                if first is not None:
                    out.append([first, (last - first) / way["fps"]])
                first = t
            last = t
        elif first is not None:
            out.append([first, (last - first) / way["fps"]])
            first = None
    return [r for r in out if r[1] >= PASSAGE_S]


def folder(work, marks, found, people, play, cfg) -> dict:
    """One way of choosing: every mark, every long loss and the time. ``cfg`` are the settings of today."""
    way = read_way(work, marks, play)
    n, fps, size, ball, path, frames, state, known, given, looks, polygon = (
        way[k]
        for k in ("n", "fps", "size", "ball", "path", "frames", "state", "known")
        + ("given", "looks", "polygon")
    )

    def saw(t):
        return seen(t, known[t], known, looks, given, found)

    rows = [
        {"t": t, "near": ball[t][1] >= NEAR_Y, "path": state[t], "ball": saw(t)}
        for t in sorted(ball)
    ]
    losses = []
    for a, b in stretches(state, fps):
        inside = [int(t) for t in looks if a <= t <= b]
        losses.append(
            {
                "first": a,
                "seconds": (b - a + 1) / fps,
                "near": bool(np.median(known[a : b + 1, 1]) >= NEAR_Y),
                "looks": dict(Counter(saw(t) for t in inside)),
            }
        )
    time = {
        band: dict.fromkeys([*STATES, "wrong_and_charged"], 0.0)
        for band in ("near", "far")
    }
    away: dict[int, bool] = {}
    unknown = 0
    at = np.array(frames)
    for t in range(n) if len(at) else ():
        k = int(at[np.abs(at - t).argmin()])
        if state.get(t) not in (None, "wrong") or abs(k - t) > BRIDGE_S * fps:
            continue
        if k not in away:
            away[k] = k in people and charged(path[k], people[k], size, polygon, cfg)
        if away[k] and t in state:
            band = "near" if known[t, 1] >= NEAR_Y else "far"
            time[band]["wrong_and_charged"] += 1 / fps
        elif away[k]:
            unknown += 1
    for t, s in state.items():
        time["near" if known[t, 1] >= NEAR_Y else "far"][s] += 1 / fps
    return {
        "crowd": way["crowd"],
        "fps": fps,
        "marks": rows,
        "long_losses": losses,
        "seconds": time,
        "charged_where_nothing_is_marked_s": unknown / fps,
        "outside_long": outside_long(way, play),
        **recovery(state, fps),
    }


def passages(marks, fps) -> list[list[dict]]:
    out: list[list[dict]] = []
    for m in marks:
        if out and m["t"] - out[-1][-1]["t"] <= PASSAGE_S * fps:
            out[-1].append(m)
        else:
            out.append([m])
    return out


def against(first, other) -> dict:
    """Marks and passages ``other`` has right and ``first`` has not, and the other way round."""
    out = {}
    before, after = bands(first["marks"]), bands(other["marks"])
    for band in before:
        pairs = list(zip(before[band], after[band], strict=True))
        better = worse = 0
        for part in passages([a | {"after": b["path"]} for a, b in pairs], first["fps"]):  # fmt: skip
            change = sum(m["after"] == "right" for m in part) - sum(m["path"] == "right" for m in part)  # fmt: skip
            better, worse = better + (change > 0), worse + (change < 0)
        out[band] = {
            "marks": len(pairs),
            "right_before": sum(a["path"] == "right" for a, _ in pairs),
            "regained": sum(a["path"] != "right" == b["path"] for a, b in pairs),
            "lost": sum(a["path"] == "right" != b["path"] for a, b in pairs),
            "passages_better": better,
            "passages_worse": worse,
        }
    return out


def summary(way) -> dict:
    """What a way of choosing does, without the single marks."""
    kinds = {}
    for band, marks in bands(way["marks"]).items():
        off = [m for m in marks if m["path"] != "right"]
        kinds[band] = {
            "marks": len(marks),
            "path_right": len(marks) - len(off),
            "off_the_ball_and_the_ball_was": dict(Counter(m["ball"] for m in off)),
        }
    return {
        "marks": kinds,
        **{
            k: way[k]
            for k in (
                "seconds",
                "charged_where_nothing_is_marked_s",
                "outside_long",
                "losses",
                "long_losses",
            )
        },
    }


def add(parts) -> dict:
    """The sums of equal nested dicts of numbers."""
    keys = {k: None for p in parts for k in p}
    return {
        k: add([p.get(k, {}) for p in parts])
        if any(isinstance(p.get(k), dict) for p in parts)
        else sum(p.get(k, 0) for p in parts)
        for k in keys
    }


def wrong_share(seconds) -> float:
    whole = sum(seconds[b][s] for b in seconds for s in STATES)
    return sum(seconds[b]["wrong"] for b in seconds) / whole if whole else 0.0


def verdict(clips, way) -> dict:
    """The rule for one other way of choosing over all clips: ``{clip: report}``."""
    change = add([c["against"][way] for c in clips.values()])
    before = add([c["ways"][c["first"]]["seconds"] for c in clips.values()])
    after = add([c["ways"][way]["seconds"] for c in clips.values()])

    def total(what):
        return sum(change[b][what] for b in change)

    def seconds(of, what):
        return sum(of[b][what] for b in of)

    more_right = seconds(after, "right") - seconds(before, "right")
    more_charged = seconds(after, "wrong_and_charged") - seconds(before, "wrong_and_charged")  # fmt: skip
    worst = max(
        wrong_share(c["ways"][way]["seconds"])
        - wrong_share(c["ways"][c["first"]]["seconds"])
        for c in clips.values()
    )

    def over_five(name):
        return sum(c["ways"][name]["losses"]["longer_than"]["5"] for c in clips.values())  # fmt: skip

    first = next(iter(clips.values()))["first"]
    checks = {
        "more marks regained than lost": total("regained") > total("lost"),
        "enough passages better": total("passages_better") >= MIN_BETTER
        and total("passages_better") - total("passages_worse") >= MIN_BETTER,
        "neither near nor far worse": all(
            c["regained"] >= c["lost"] for c in change.values()
        ),  # fmt: skip
        "wrong object no more": wrong_share(after) - wrong_share(before) <= MAX_WRONG,
        "nor in any clip": worst <= MAX_WRONG_ONE,
        "charged wrong finds at most half of what is regained": more_charged
        <= max(more_right / 2, 0) + 1e-9,  # fmt: skip
        "no more losses over 5 s": over_five(way) <= over_five(first),
    }
    near = change["near"]
    return {
        "passes": all(checks.values()),
        "checks": checks,
        "near_decided": near["passages_better"] + near["passages_worse"] >= MIN_BETTER,
        "change": change,
        "seconds_more_on_the_ball": more_right,
        "seconds_more_on_charged_wrong_finds": more_charged,
        "wrong_share": [wrong_share(before), wrong_share(after)],
        "worst_clip_wrong_share_more": worst,
    }


def chosen(verdicts, first) -> str:
    """The way to take: ``metres`` before ``off``, because only it still guards against a spare ball."""
    metres, off = verdicts["metres"], verdicts["off"]

    def gain(v, band):
        return v["change"][band]["regained"] - v["change"][band]["lost"]

    if off["passes"] and (
        not metres["passes"]
        or all(gain(off, b) - gain(metres, b) >= CLEARLY for b in ("near", "far"))
    ):
        return "off"
    return "metres" if metres["passes"] else first


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="kind", required=True)
    o, t = sub.add_parser("one"), sub.add_parser("total")
    o.add_argument("--work", type=Path, nargs="+", required=True)
    o.add_argument("--marks", type=Path, required=True)
    o.add_argument("--players", type=Path, nargs="+", required=True)
    o.add_argument("--finds", type=Path, nargs="+", help="to tell left out from not found")  # fmt: skip
    o.add_argument("--play", help="first:last frames of each half; default all")
    t.add_argument("--reports", type=Path, nargs="+", required=True)
    for s in (o, t):
        s.add_argument("--out", type=Path, required=True)
        s.add_argument("--require-clean", action="store_true")
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    version = run_version.capture(a)
    if a.kind == "one":
        play = [tuple(map(int, p.split(":"))) for p in a.play.split(",")] if a.play else []  # fmt: skip
        found = join(a.finds)[0] if a.finds else {}
        people = join(a.players)[1]
        now = chooser_now(a.work[0])
        ways = {}
        for work in a.work:
            way = folder(work, a.marks, found, people, play, now)
            if way["crowd"] in ways:
                raise SystemExit(f"refused: two folders choose by {way['crowd']}")
            ways[way["crowd"]] = way
            run_version.progress(f"{work.name} read")
        first = next(iter(ways))
        report = {
            "first": first,
            "ways": {k: summary(w) for k, w in ways.items()},
            "against": {
                k: against(ways[first], w) for k, w in ways.items() if k != first
            },  # fmt: skip
        }
        doc = report | {"marks": {k: w["marks"] for k, w in ways.items()}}
    else:
        clips = {p.stem: json.loads(p.read_bytes()) for p in a.reports}
        others = {tuple(c["against"]) for c in clips.values()}
        if len(others) != 1 or len({c["first"] for c in clips.values()}) != 1:
            raise SystemExit("refused: the reports compare different ways")
        report = {way: verdict(clips, way) for way in others.pop()}
        if report.keys() >= {"metres", "off"}:
            report["take"] = chosen(report, next(iter(clips.values()))["first"])
        doc = report
    if a.require_clean:
        run_version.check_unchanged(version)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    doc = {"schema": SCHEMA, "version": version, **doc}
    a.out.write_text(json.dumps(doc, indent=1, allow_nan=False))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
