"""The charge for what stays alone on the field (``TrackConfig.play_alone_s``): its seconds, the balls that wait for a kick, the verdict.

The rule is in EXPERIMENTS.md, "a charge for what stays alone", and was closed before any of this was counted.

``seconds``  which share of the looks with the right ball does the charge strike, for each number of seconds? The first at or below
             ``MOST`` in play is chosen. Zero seconds stand for the charge in metres at every look on the field.
``kicks``    the stays that the charge strikes and that end with the thing moving off: a ball that waited for a goal kick, a corner or a
             free kick. It moves off if, within ``OFF_S`` of the last look in its place, two looks one after another have no find there but
             one that it can have reached, and the second lies further away. It is a kick if it covers the way to the second look at
             more than ``KICK_M_S``; slower is a person walking off, or a short tap, which this check leaves out and counts.
             At those two looks of a kick the path with the charge must be on it wherever the path without it is.
``verdict``  every point, from the tables of both paths, the table of test cases and the kicks.

``seconds`` and ``kicks`` take the finds and players just as the path chooser gets them: they start it with the arguments
after ``--`` and stop it at the choice. Nothing is searched. Held-out games are refused.

Usage: python -m training.experiments.hare.alone_rule seconds --judged JUDGED.csv --work PATH_DIR --out OUT.json -- <clip_path arguments>
       python -m training.experiments.hare.alone_rule kicks --before PATH_DIR --after PATH_DIR --seconds N --out OUT.json -- <the same>
       python -m training.experiments.hare.alone_rule verdict --game NAME=TABLE=KICKS [...] --cases TABLE.csv --places ID [...] --out OUT.json
"""

import argparse
import csv
import inspect
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from training.experiments.hare import clip_path, run_version
from training.experiments.hare.common import holdout_lists, refuse_role
from training.experiments.hare.game_table import load
from training.experiments.hare.path_score import BALL_M, ball_diameter, reachable
from video_grouper.inference import experiment_framer as framer

SCHEMA = "hare_alone_rule/1"
VALUES = (1.0, 2.0, 3.0, 4.0, 6.0)
MOST = 0.01  # of the looks with the right ball in play
SAME_PX = 24.0  # a find this close to the ball's place is the ball
ON_PX = 30.0  # the path is on a find; the chooser moves it a little when it smooths
OFF_S = 1.0
KICK_M_S = 8.0  # faster than a person starts from standing
NEAR_Y = clip_path.NEAR_Y
PLACES = 3  # of those with the goalkeeper


class Stopped(Exception):
    """The path chooser has been given everything; nothing is chosen."""


def chooser_input(argv: list[str], held) -> dict:
    """The arguments of ``track_ball`` for this call of ``clip_path``."""
    folder = Path(argv[argv.index("--game-dir") + 1])
    game = json.loads((folder / "game.json").read_bytes())["game_id"]
    if game in held:
        raise SystemExit(f"refused: {game} is held out")
    refuse_role(game, "test")
    got: dict = {}
    was = framer.track_ball

    def take(*args, **more):
        bound = inspect.signature(was).bind(*args, **more)
        bound.apply_defaults()
        got.update(bound.arguments)
        raise Stopped

    framer.track_ball = take  # type: ignore[assignment]
    try:
        clip_path.main(argv)
    except Stopped:
        pass
    finally:
        framer.track_ball = was
    if not got:
        raise SystemExit("refused: the path chooser was not reached")
    return got


def alone_in(given: dict) -> list[np.ndarray]:
    """For every look, the finds on the field that are far from the players."""
    cfg, size = given["cfg"], given["image_size"]
    if given["player_feet"] is None:
        raise SystemExit("refused: this way of choosing has no feet on the ground")
    angles = [framer.track_angles(r[:, :2] if len(r) else [], *size, cfg) for r in given["rows"]]  # fmt: skip
    return framer.alone_on_the_field(
        given["rows"],
        angles,
        given["player_angles"],
        given["player_feet"],
        given["geometry"],
        cfg,
        given["outline"],
        given["field_yaw_span_deg"],
    )


def struck_at_the_ball(frames, rows, masks, judged: dict) -> list[dict]:
    """The looks at which the ball's place is known and the ball is among the finds, and whether it is struck."""
    out = []
    for t, r, mask in zip(frames, rows, masks, strict=True):
        if t not in judged or not len(r):
            continue
        x, y, play = judged[t]
        away = np.hypot(r[:, 0] - x, r[:, 1] - y)
        i = int(away.argmin())
        if away[i] <= SAME_PX:
            out.append({"frame": t, "struck": bool(mask[i]), "in_play": play, "near": y >= NEAR_Y})  # fmt: skip
    return out


def shares(looks: list[dict]) -> dict:
    def one(some):
        return {"looks": len(some), "struck": sum(q["struck"] for q in some)}

    play = [q for q in looks if q["in_play"]]
    doc = {"in play": one(play), "all marks": one(looks)}
    doc |= {side: one([q for q in play if q["near"] == near]) for side, near in (("near, in play", True), ("far, in play", False))}  # fmt: skip
    return doc


def choose_seconds(found: dict[float, dict]) -> float | None:
    """The shortest that strikes the right ball in play at no more than ``MOST`` of its looks."""
    for s in sorted(k for k in found if k > 0):
        play = found[s]["in play"]
        if play["looks"] and play["struck"] <= MOST * play["looks"]:
            return s
    return None


def seconds(a) -> dict:
    way = load(a.work)
    with a.judged.open(newline="", encoding="utf-8") as f:
        judged = {int(r["frame"]): (float(r["known_x"]), float(r["known_y"]), r["in_play"] == "1") for r in csv.DictReader(f)}  # fmt: skip
    given = chooser_input(a.chooser, holdout_lists(a.holdout)[1])
    times, rows, alone = given["times"], given["rows"], alone_in(given)
    frames = [int(t) for t in np.rint(np.asarray(times) * way["fps"])]
    found = {0.0: shares(struck_at_the_ball(frames, rows, alone, judged))}
    found[0.0]["finds struck a look"] = float(np.mean([m.sum() for m in alone]))
    for s in VALUES:
        masks = framer.staying_alone(times, rows, alone, replace(given["cfg"], play_alone_s=s))  # fmt: skip
        found[s] = shares(struck_at_the_ball(frames, rows, masks, judged))
        found[s]["finds struck a look"] = float(np.mean([m.sum() for m in masks]))
        run_version.progress(f"{s:g} s: {found[s]['in play']}")
    return {"by_seconds": {f"{k:g}": v for k, v in found.items()}, "most": MOST, "chosen": choose_seconds(found)}  # fmt: skip


def stays(times, rows, alone, cfg) -> list[dict]:
    """The struck stays, each once: place, first and last look."""
    out: list[dict] = []
    for held in framer.lasting_stays(times, rows, alone, cfg):
        first, last = held[0][0], held[-1][0]
        xy = rows[first][held[0][1][0], :2]
        same = next((s for s in reversed(out) if times[first] - times[s["last"]] <= 1.0 and np.hypot(*(s["xy"] - xy)) <= cfg.play_alone_px), None)  # fmt: skip
        if same is None:
            out.append({"xy": xy, "first": first, "last": last})
        else:
            same["last"] = max(same["last"], last)
    return out


def moves_off(times, rows, stay: dict, px: float, diameter) -> list[tuple] | None:
    """``[(look, place)]`` of the first two looks after the thing left its place, or None if it just is not found any more."""
    place, last = stay["xy"], stay["last"]
    after = [j for j in range(last + 1, len(rows)) if times[j] - times[last] <= OFF_S]
    for j, k in zip(after, after[1:], strict=False):
        r, q = rows[j], rows[k]
        if not len(r) or not len(q):
            continue
        away, further = (np.hypot(*(v[:, :2] - place).T) for v in (r, q))
        if (away <= px).any() or (further <= px).any():
            continue
        best = None
        for i in np.flatnonzero([reachable(place, p[:2], times[j] - times[last], diameter) for p in r]):  # fmt: skip
            for m in np.flatnonzero(further > away[i]):
                if reachable(r[i, :2], q[m, :2], times[k] - times[j], diameter):
                    score = r[i, 2] * q[m, 2]
                    if best is None or score > best[0]:
                        best = score, [(j, r[i, :2]), (k, q[m, :2])]
        if best:
            return best[1]
    return None


def speed(times, stay: dict, moved, diameter) -> float:
    """Metres a second from the thing's place to where it is at the second look, by the ball's size there."""
    k, xy = moved[1]
    size = (diameter(stay["xy"]) + diameter(xy)) / 2
    metres = float(np.hypot(*(np.asarray(xy) - stay["xy"]))) / size * BALL_M
    return metres / float(times[k] - times[stay["last"]])


def on(path, t: int, xy) -> bool:
    return bool(np.hypot(*(path[t] - xy)) <= ON_PX)  # False without a position


def kicks(a) -> dict:
    before, after = load(a.before), load(a.after)
    if before["source"] != after["source"]:
        raise SystemExit("refused: the two paths are of different games")
    given = chooser_input(a.chooser, holdout_lists(a.holdout)[1])
    times, rows = given["times"], given["rows"]
    cfg = replace(given["cfg"], play_alone_s=a.seconds)
    diameter = ball_diameter(before["polygon"], before["size"])
    found = stays(times, rows, alone_in(given), cfg)
    out, gone, walked = [], 0, 0
    for s in found:
        moved = moves_off(times, rows, s, cfg.play_alone_px, diameter)
        if moved is None:
            gone += 1
            continue
        fast = speed(times, s, moved, diameter)
        if fast <= KICK_M_S:
            walked += 1
            continue
        looks = [(round(float(times[j] * before["fps"])), xy) for j, xy in moved]
        was, now = ([on(p["path"], t, xy) for t, xy in looks] for p in (before, after))
        out.append(
            {"from_s": round(float(times[s["first"]]), 1), "to_s": round(float(times[s["last"]]), 1)}
            | {"xy": [round(float(v)) for v in s["xy"]], "m_s": round(fast, 1), "without_the_charge": was, "with_it": now}
            | {"lost": any(x and not y for x, y in zip(was, now, strict=True))}
        )  # fmt: skip
    return {
        "seconds": a.seconds,
        "stays_struck": len(found),
        "they_last_s": round(float(sum(times[s["last"]] - times[s["first"]] for s in found)), 1),
        "kicked": len(out),
        "moved_off_slower": walked,
        "not_found_any_more": gone,
        "followed_without_the_charge": sum(any(k["without_the_charge"]) for k in out),
        "lost": sum(k["lost"] for k in out),
        "kicks": out,
    }  # fmt: skip


def points(before: dict, after: dict, kicked: dict) -> dict:
    """Every point of the rule for one game: ``[holds, without the charge, with it]``."""
    a, b = before["play_only"], after["play_only"]
    out = {}

    def not_fewer(name, x, y):
        out[name] = [y >= x, x, y]

    def not_more(name, x, y):
        out[name] = [y <= x, x, y]

    not_fewer("right in play", a["marks"]["rough"], b["marks"]["rough"])
    for side in ("near", "far"):
        not_fewer(f"{side}, in play", a[side]["rough"], b[side]["rough"])
    not_fewer("in the picture, in play", a["marks"]["in_picture"], b["marks"]["in_picture"])  # fmt: skip
    not_more("time on a wrong object, in play", a["time"]["wrong"], b["time"]["wrong"])
    not_more("lost for over 5 s, in play", *(c["losses"]["longer_than"]["5"] for c in (a, b)))  # fmt: skip
    not_more("over 5 s without a position", *(c["without_a_position"]["longer_than"]["5"] for c in (before, after)))  # fmt: skip
    not_more("passages beside the field", *(c["beside_the_field"]["count"] for c in (before, after)))  # fmt: skip
    out["kicks lost"] = [kicked["lost"] == 0, 0, kicked["lost"]]
    return out


def verdict(a) -> dict:
    games = {}
    for text in a.game:
        name, table, kicked = text.split("=")
        columns = json.loads(Path(table).read_bytes())["columns"]
        games[name] = points(columns[a.before], columns[a.after], json.loads(Path(kicked).read_bytes()))  # fmt: skip
    with a.cases.open(newline="", encoding="utf-8") as f:
        cases = {r["id"]: r for r in csv.DictReader(f)}
    missing = set(a.places) - cases.keys()
    if missing or {c["game"] for c in cases.values()} != games.keys():
        raise SystemExit(f"refused: other games, or no case {sorted(missing)}")
    kept, won = f"{a.before} is", f"{a.after} is"
    lost = [i for i, c in cases.items() if c[kept] == "right" and c[won] != "right"]
    stops = [i for i in lost if cases[i]["kind"] != "judged-by-players"]
    right = [i for i in a.places if cases[i][won] == "right"]
    holds = {n: all(p[0] for p in g.values()) for n, g in games.items()}
    return {
        "games": games,
        "holds_on": holds,
        "cases_lost": stops,
        "cases_lost_for_information": [i for i in lost if i not in stops],
        "cases_won": dict(Counter(c["kind"] for c in cases.values() if c[kept] != "right" and c[won] == "right")),
        "places_right": right,
        "places": len(a.places),
        "passes": all(holds.values()) and not stops and len(right) >= PLACES,
    }  # fmt: skip


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="what", required=True)
    s, k, v = (sub.add_parser(w) for w in ("seconds", "kicks", "verdict"))
    s.add_argument("--judged", type=Path, required=True)
    s.add_argument("--work", type=Path, required=True)
    k.add_argument("--before", type=Path, required=True)
    k.add_argument("--after", type=Path, required=True)
    k.add_argument("--seconds", type=float, required=True)
    for p in (s, k):
        p.add_argument("--holdout", type=Path, required=True)
        p.add_argument("chooser", nargs="+", help="after --: the arguments of clip_path")  # fmt: skip
    v.add_argument("--game", nargs="+", required=True, metavar="NAME=TABLE=KICKS")
    v.add_argument("--cases", type=Path, required=True)
    v.add_argument("--places", nargs="+", required=True)
    v.add_argument("--before", default="release-beside")
    v.add_argument("--after", default="release-alone")
    for p in (s, k, v):
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--require-clean", action="store_true")
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    version = run_version.capture(a)
    doc = {"seconds": seconds, "kicks": kicks, "verdict": verdict}[a.what](a)
    if a.require_clean:
        run_version.check_unchanged(version)
    a.out.write_text(json.dumps({"schema": SCHEMA, "version": version} | doc, indent=1, allow_nan=False))  # fmt: skip
    print(json.dumps(doc, indent=1))


if __name__ == "__main__":
    main()
