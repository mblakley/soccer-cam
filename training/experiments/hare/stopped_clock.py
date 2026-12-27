"""The times a ball is out of the camera's picture, counted as before and with the clock stopped while the ball in play cannot be seen.

A time out of the picture does not run while the game ball, the one in play just before and not a spare, is off the field and out of
sight in the recording. The clock stops at the last frame at which the ball is visible and starts again from zero at the first frame at
which it is visible again near the field. "cannot tell" is no exception, and a time nobody has read is counted as before and named.

``--stops`` is a csv with a row for every place that was read, in frames of the whole recording:
    game, place, first, last          the place that was read
    game_ball, out_of_sight           yes, no or cannot tell; the clock stops only with yes in both
    last_visible, visible_again       needed for a stop
    x, y                              where the ball is when it is visible again, in source px; may be empty
    read_by                           "person" or "reader": where a person has read a place, the reader's row of it is not used
    out_of_play, restart, read_to     (columns that may be missing) the frame at which the game ball goes out of play and stays visible, the
                                      frame at which a ball is put back in play, empty if not seen, and the last frame that was read
    restart_ball                      frame:x:y or frame:? with a space between: the places of the ball of the restart; with ? it is
                                      where the two references agree, at the look nearest to the frame
The clock also stops from out_of_play on, but only for a way whose picture has the ball of the restart: at the restart or within 2 s after
it, and then until the restart; or, where no restart was seen, at the last known place, and then until read_to.
At each restart it also says, as no part of the count, whether the ball is in the picture at the first look at or after that frame, and at
any look within 2 s. The place from the file holds for the 2 s; without one it is not known.

Usage: python -m training.experiments.hare.stopped_clock --game NAME game.json REFERENCE STRONG [--game ...]
           --way NAME LABEL FOLDER [--way ...] [--stops stops.csv] --out FILE
"""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from training.experiments.hare.name_way import (
    AGREE_PX,
    AWAY_S,
    FAR_TOO_LONG_S,
    halves,
    runs,
    shown,
    times_away,
    view_edge,
)

ANSWERS = ("yes", "no", "cannot tell")
READERS = ("person", "reader")  # the first stands over the second
RESTART_S = 2.0
KINDS = ("both", "disputed")


def read_places(file: Path, game: str) -> list[dict]:
    """The places of ``game`` that were read, one row each; ``stop`` is None or the last visible frame and the first visible one again."""
    out: dict[str, dict] = {}
    with file.open(newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["game"] == game]
    for r in rows:
        name, by = r["place"], r["read_by"]
        if by not in READERS or not {r["game_ball"], r["out_of_sight"]} <= set(ANSWERS):
            raise SystemExit(f"refused: {game} {name} has another answer or reader than those allowed")  # fmt: skip
        first, last, stop, at = int(r["first"]), int(r["last"]), None, None
        if r["game_ball"] == r["out_of_sight"] == "yes":
            if not (r["last_visible"] and r["visible_again"]):
                raise SystemExit(f"refused: {game} {name} stops the clock without both frames")  # fmt: skip
            stop = int(r["last_visible"]), int(r["visible_again"])
            if stop[0] >= stop[1]:
                raise SystemExit(f"refused: {game} {name} is visible again before it is gone")  # fmt: skip
            at = (float(r["x"]), float(r["y"])) if r["x"] and r["y"] else None
        if first > last:
            raise SystemExit(f"refused: {game} {name} ends before it begins")
        if name in out and out[name]["read_by"] == by:
            raise SystemExit(f"refused: {game} {name} was read twice by a {by}")
        if name in out and READERS.index(out[name]["read_by"]) < READERS.index(by):
            continue
        dead = None
        if r.get("out_of_play"):
            ball = {}
            for word in (r.get("restart_ball") or "").split():
                t, *xy = word.split(":")
                if xy != ["?"] and len(xy) != 2:
                    raise SystemExit(f"refused: {game} {name} has a place that cannot be read: {word}")  # fmt: skip
                ball[int(t)] = None if xy == ["?"] else (float(xy[0]), float(xy[1]))
            back = int(r["restart"]) if r.get("restart") else None
            end = back if back is not None else int(r.get("read_to") or 0)
            if end <= int(r["out_of_play"]):
                raise SystemExit(f"refused: {game} {name} is back in play before it is out of play, or read_to is missing")  # fmt: skip
            dead = {"from": int(r["out_of_play"]), "restart": back, "to": end, "ball": ball}  # fmt: skip
        out[name] = {"dead": dead, "place": name, "first": first, "last": last, "stop": stop, "at": at, "read_by": by,
                     "answers": [r["game_ball"], r["out_of_sight"]]}  # fmt: skip
    return sorted(out.values(), key=lambda p: p["first"])


def split(play, stops) -> list[tuple[int, int]]:
    """``play`` = [(first frame, end)] without the frames between the last visible one and the first visible one again of every stop."""
    out = []
    for begin, end in play:
        at = begin
        for last, again in sorted(stops):
            if again <= at or last >= end:
                continue
            if last >= at:
                out.append((at, last + 1))
            at = again
        if at < end:
            out.append((at, end))
    return out


def tally(away: list[dict]) -> dict:
    """{kind: how many times, how many over 8 s, the longest}"""
    out = {}
    for kind in KINDS:
        s = [x["seconds"] for x in away if x["kind"].startswith(kind)]
        out[kind] = [len(s), sum(v > FAR_TOO_LONG_S for v in s), max(s, default=0.0)]
    return out


def recount(dark: dict[int, bool], play, places: list[dict], step: int, fps: float, *rest) -> dict:  # fmt: skip
    """``dark`` = {look: whether the ball is out of the picture}. ``rest`` goes to ``times_away``. The kind of a time is judged over the
    looks that are left of it."""
    stops = [p["stop"] for p in places if p["stop"]]
    old = times_away(runs(dark, play), step, fps, *rest)
    new = times_away(runs(dark, split(play, stops)), step, fps, *rest)
    unread = [
        x["first"]
        for x in new
        if x["kind"].startswith("both")
        and not any(p["first"] <= x["last"] and x["first"] <= p["last"] for p in places)
    ]
    return {"old": old, "new": new, "old count": tally(old), "new count": tally(new), "agreed times nobody has read": unread}  # fmt: skip


def restarts(places: list[dict], looks, fps: float, seen_at) -> list[dict]:
    """For every stop whether the ball is in the picture when it is visible again. ``seen_at(look, xy)`` says whether a place is."""
    out = []
    for p in places:
        if not p["stop"]:
            continue
        again = p["stop"][1]
        near = [t for t in looks if again <= t <= again + RESTART_S * fps]
        seen = {t: bool(seen_at(t, p["at"])) for t in near} if p["at"] else {}
        out.append({"place": p["place"], "visible again": again, "at once": seen[near[0]] if seen else None,
                    "within 2 s": any(seen.values()) if seen else None})  # fmt: skip
    return out


def followed(places: list[dict], fps: float, seen_at, agreed_at) -> list[dict]:
    """For every place with a visible ball out of play: whether this way's picture has the ball of the restart, and the stop if it has.

    ``seen_at(frame, xy)`` says whether a place is in the picture, ``agreed_at(frame)`` where the references agree, or None."""
    out = []
    for p in places:
        if not (d := p["dead"]):
            continue
        known = {t: xy or agreed_at(t) for t, xy in sorted(d["ball"].items())}
        known = {t: xy for t, xy in known.items() if xy}
        if d["restart"] is not None:
            asked = [t for t in known if d["restart"] <= t <= d["restart"] + RESTART_S * fps]  # fmt: skip
        else:
            asked = [t for t in known if t <= d["to"]][-1:]
        seen = {t: bool(seen_at(t, known[t])) for t in asked}
        holds = any(seen.values()) if seen else None
        out.append({"place": p["place"], "out of play": d["from"], "restart": d["restart"], "to": d["to"],
                    "ball": {t: list(known[t]) for t in asked}, "in the picture": seen, "holds": holds,
                    "stop": (d["from"], d["to"]) if holds else None})  # fmt: skip
    return out


def said(count: list) -> str:
    return f"{count[0]}, {count[1]}, {count[2]} s"


def answered(value) -> str:
    return "not known" if value is None else "yes" if value else "no"


def main(argv=None):
    from training.cli.cohort_measure import RenderedView  # noqa: PLC0415
    from training.experiments.hare.clip_path import reference_finds  # noqa: PLC0415
    from training.experiments.hare.game_table import load  # noqa: PLC0415
    from training.experiments.hare.two_stage_finds import (
        strong_places,  # noqa: PLC0415  # fmt: skip
    )

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("--game", nargs=4, action="append", required=True, metavar=("NAME", "GAME_JSON", "REFERENCE", "STRONG"))  # fmt: skip
    ap.add_argument("--way", nargs=3, action="append", required=True, metavar=("NAME", "LABEL", "FOLDER"))  # fmt: skip
    ap.add_argument("--stops", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if gone := {g for g, *_ in a.way} - {g for g, *_ in a.game}:
        raise SystemExit(f"refused: no --game for {', '.join(sorted(gone))}")
    out: dict[str, dict] = {}
    print(f"times out of the picture of {AWAY_S:g} s or more: how many, over {FAR_TOO_LONG_S:g} s, the longest")  # fmt: skip
    print("| game | way | both agree, as before | clock stopped | disputed, as before | clock stopped | agreed times nobody has read | in the picture when visible again, at once / within 2 s |")  # fmt: skip
    print("|" + "---|" * 8)
    for name, game_json, reference, strong_folder in a.game:
        file = Path(game_json)
        play, segments = halves(file), json.loads(file.read_bytes())["segments"]
        places = read_places(a.stops, name) if a.stops else []
        out[name] = {"places": places, "ways": {}}
        for label, folder in [(w, Path(f)) for g, w, f in a.way if g == name]:
            path = load(folder)
            looks = sorted(map(int, json.loads((folder / "looks.json").read_bytes())["frames"]))  # fmt: skip
            step = int(min(np.diff(looks)))
            strong = strong_places(Path(strong_folder), path["source"], looks)
            here = {t: xy for t, xy in strong.items() if any(b <= t < e for b, e in play)}  # fmt: skip
            second = reference_finds(Path(reference), file.parent, here)
            view, camera = RenderedView(path["polygon"], *path["size"]), path["camera"]
            dark = {t: not v for t, v in shown(view, camera, here).items()}
            r = recount(dark, play, places, step, path["fps"], here, camera, segments, second)  # fmt: skip
            r["restarts"] = restarts(places, looks, path["fps"], lambda t, xy, v=view, c=camera: shown(v, c, {t: xy})[t])  # fmt: skip

            def agreed_at(t, strong=strong, second=second, looks=looks):
                near = min(looks, key=lambda q: abs(q - t))
                close = any(math.dist(f[:2], strong[near]) <= AGREE_PX for f in second.get(near, ())) if near in strong else False  # fmt: skip
                return tuple(map(float, strong[near])) if close else None

            waits = followed(places, path["fps"], lambda t, xy, v=view, c=camera: shown(v, c, {t: xy})[t], agreed_at)  # fmt: skip
            if waits:
                more = places + [{"place": w["place"], "first": w["stop"][0], "last": w["stop"][1], "stop": w["stop"]} for w in waits if w["stop"]]  # fmt: skip
                f = recount(dark, play, more, step, path["fps"], here, camera, segments, second)  # fmt: skip
                r |= {"followed": waits, "new, restart followed": f["new"], "count, restart followed": f["new count"]}  # fmt: skip
            out[name]["ways"][label] = r
            back = "; ".join(f"{x['place']}: {answered(x['at once'])} / {answered(x['within 2 s'])}" for x in r["restarts"])  # fmt: skip
            old, new = r["old count"], r["new count"]
            print(f"| {name} | {label} | {said(old['both'])} | {said(new['both'])} | {said(old['disputed'])} | {said(new['disputed'])} | "
                  f"{', '.join(map(str, r['agreed times nobody has read'])) or 'none'} | {back or '-'} |")  # fmt: skip
            if waits:
                f = r["count, restart followed"]
                print(f"  with a visible ball out of play, where the restart is followed: both agree {said(f['both'])}, disputed {said(f['disputed'])}")  # fmt: skip
            for w in waits:
                edge = view_edge(view, camera[max(w["ball"], default=w["to"])]).reshape(-1, 2)[:, 0]  # fmt: skip
                left, right = float(edge.min()), float(edge.max())
                w["picture, left to right"] = [round(left), round(right)]
                print(f"  {w['place']}: out of play {w['out of play']}, restart {w['restart'] or 'not seen'}, clock stopped to {w['to']}: "
                      f"{ {True: 'holds', False: 'fails', None: 'fails, place not known'}[w['holds']] }; restart ball "
                      f"{ {t: [round(v) for v in xy] for t, xy in w['ball'].items()} }, in the picture {w['in the picture']}, picture {round(left)} to {round(right)}")  # fmt: skip
    a.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
