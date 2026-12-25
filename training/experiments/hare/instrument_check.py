"""Refuse a broken instrument before any path is chosen or scored from saved finds and players.

A path is only as good as what goes into it. On 2026-12-24 a whole game was chosen and scored with the players of
the whole-picture search alone: 5 on the field a look instead of 27, so the chooser's charge for lying far from the
players was off at most looks, and every number of that night was void. Nothing had failed. This check fails:

- **players:** in every file, the median number on the field a look is at least ``--least-players`` (14; an 11v11
  game shows 20 or more, and the chooser charges nothing below 12), and every look at the ball has players;
- **marks:** at least one mark of the ball, all inside the picture, and exactly ``--marks`` of them if that is given;
- **speed:** 10 to 61 frames a second, the same in all segments to 2 in 100 (one camera wanders by 1.2 in a game), and looks every ``--every`` frames;
- **recording:** every file is of this game or clip, with its picture size, outline and one set of models;
- **the fixed minute:** the path chosen from ``fixed_minute.json`` (a minute of a practice game, numbers only) is the
  one stored in it, to 2 px at 99 of 100 looks. If a change moves it on purpose, ``make`` writes it anew and the
  commit says why.

Writes every number to ``--out`` and exits with an error if one check fails, naming all that failed. Processor only.

Usage: python -m training.experiments.hare.instrument_check check --game-dir DIR --field field_polygon.json
       --players ROWS.json ROWS.json --finds ROWS.json ROWS.json --every N --out FILE --require-clean
       (a clip: --case CASE.json --frame-map MAP.json in place of --game-dir)
       python -m training.experiments.hare.instrument_check make --players ROWS.json --finds ROWS.json
       --field field_polygon.json --size W H --fps F --first FRAME --every 8 --out fixed_minute.json
"""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from training.experiments.hare import clip_path, run_version
from training.experiments.hare.release_check import on_field

MINUTE = Path(__file__).with_name("fixed_minute.json")
LEAST_PLAYERS = 14
SAME_PX, SAME_SHARE = 2.0, 0.99


def check_players(files, looks, outline, size, least) -> tuple[dict, list[str]]:
    """Players on the field in each file, and what is wrong with them."""
    out, wrong, seen = {}, [], set()
    for path in files:
        people = clip_path.read_rows(path)[1]
        if not people:
            wrong.append(f"{path} holds no players")
            continue
        seen |= people.keys()
        out[str(path)] = n = on_field(people, outline, size)
        if n["median"] < least:
            wrong.append(
                f"{path}: {n['median']:g} players on the field a look (median), fewer than {least}"
            )
    without = len(looks - seen)
    if without:
        wrong.append(f"{without} of {len(looks)} looks at the ball have no players")
    return {"files": out, "looks_without": without}, wrong


def check_marks(marks: list[dict], size, expected) -> tuple[dict, list[str]]:
    balls = [m["source_xy"] for m in marks if m["state"] == "ball"]
    outside = sum(not (0 <= x < size[0] and 0 <= y < size[1]) for x, y in balls)
    wrong = []
    if not balls:
        wrong.append("no mark of the ball")
    if outside:
        wrong.append(f"{outside} marks lie outside the picture")
    if expected is not None and len(balls) != expected:
        wrong.append(f"{len(balls)} marks of the ball, not {expected}")
    return {"ball": len(balls), "all": len(marks)}, wrong


def search_work(files, looks: int) -> dict:
    """How much the finder searched: ``looks`` and the pictures its model saw at each, which hold on any computer."""
    heads = [json.loads(Path(p).read_bytes()) for p in files]
    each = {h.get("tiles_per_frame") or h.get("crops_per_look") for h in heads}
    n = each.pop() if len(each) == 1 else None
    return {
        "looks": looks,
        "pictures_a_look": n,
        "pictures": n and n * looks,
    }


def check_speed(fps: float, segments: list[float], looks, every) -> list[str]:
    wrong = []
    if not 10 <= fps <= 61:
        wrong.append(f"{fps:g} frames a second")
    if segments and max(segments) > 1.02 * min(segments):
        wrong.append(
            f"segments of {min(segments):g} to {max(segments):g} frames a second"
        )
    steps = np.diff(sorted(t for t in looks if t % every == 0))
    # a game's halves leave a hole, so most steps decide
    if not len(steps) or np.mean(steps == every) < 0.99:
        wrong.append(f"the ball was not looked for every {every} frames")
    return wrong


def check_recording(files, clip: dict, outline) -> list[str]:
    """Every file names this recording, and those that say how they were made agree."""
    wrong, models = [], {}
    for path in files:
        head = json.loads(Path(path).read_bytes())
        made_from = head.get("input_binding", {}).get("video_sha256")  # the product's
        named = head.get("source_sha256") or head.get("game") or made_from
        if named and named not in (clip["source_sha256"], clip["game_id"]):
            wrong.append(f"{path} is of another recording")
        size = head.get("source_size") or [head.get("width"), head.get("height")]
        if size[0] and tuple(size) != tuple(clip["size"]):
            wrong.append(f"{path} is of a picture of {size[0]} x {size[1]}")
        drawn = head.get("polygon_px")
        if drawn is not None and (
            np.shape(drawn) != np.shape(outline)
            or np.abs(np.subtract(drawn, outline)).max() > 1
        ):
            wrong.append(f"{path} was searched with another outline")
        for key, value in head.items():
            if (
                key.endswith("sha256")
                and "model" in key
                or key in ("onnx_sha256", "game_json_sha256")
            ):
                models.setdefault(key, set()).add(value)
    wrong += [f"files with different {k}" for k, v in models.items() if len(v) > 1]
    return wrong


def minute_path(minute: dict) -> dict:
    """The path chosen from the fixed minute with the settings of the hare's film."""
    clip = {k: minute[k] for k in ("size", "n", "fps")}
    with tempfile.TemporaryDirectory() as folder:
        field = Path(folder) / "field_polygon.json"
        field.write_text(json.dumps({"polygon": minute["polygon"]}))
        framing = clip_path.FRAMINGS["middle22"]
        return clip_path.choose(
            clip,
            field,
            minute["finds"],
            minute["people"],
            Path(folder),
            framing=framing,
        )


def check_minute(minute: dict) -> tuple[dict, list[str]]:
    before, now = minute["path"], minute_path(minute)
    looks = before.keys() | now.keys()
    same = [
        t in before
        and t in now
        and np.hypot(before[t][0] - now[t][0], before[t][1] - now[t][1]) <= SAME_PX
        for t in looks
    ]
    share = float(np.mean(same)) if same else 0.0
    wrong = [] if share >= SAME_SHARE else [f"the fixed minute: {share:.1%} as before"]
    return {"looks": len(same), "as_before": share}, wrong


def check(a) -> tuple[dict, list[str]]:
    if bool(a.game_dir) == bool(a.case and a.frame_map):
        raise SystemExit("refused: give --game-dir, or --case and --frame-map")
    segments: list[float] = []
    if a.game_dir:
        clip, marks = clip_path.read_game(a.game_dir, with_marks=not a.no_marks)
        gj = json.loads((a.game_dir / "game.json").read_bytes())
        segments = [float(s["fps"]) for s in gj["segments"]]
    else:
        clip, marks = clip_path.read_case(a.case, a.frame_map)
    outline = json.loads(a.field.read_bytes())["polygon"]
    looks = {t for t in clip_path.join(a.finds)[0] if t % a.every == 0}
    players, wrong = check_players(
        a.players, looks, outline, clip["size"], a.least_players
    )
    out = {
        "game_id": clip["game_id"],
        "fps": clip["fps"],
        "search": search_work(a.finds, len(looks)),
        "players": players,
    }
    if not a.no_marks:
        out["marks"], more = check_marks(marks["samples"], clip["size"], a.marks)
        wrong += more
    wrong += check_speed(clip["fps"], segments, looks, a.every)
    wrong += check_recording([*a.players, *a.finds], clip, outline)
    out["minute"], more = check_minute(json.loads(MINUTE.read_bytes()))
    return out, wrong + more


def make(a) -> dict:
    """A minute of saved finds and of the players on or near the field, frames counted from 0, and its path."""
    n = round(60 * a.fps)
    finds, people = clip_path.join(a.finds)[0], clip_path.join(a.players)[1]
    looks = [t for t in range(0, n, a.every) if a.first + t in finds]
    if len(looks) < 0.99 * n / a.every or any(a.first + t not in people for t in looks):
        raise SystemExit("refused: the minute is not searched whole")
    outline = json.loads(a.field.read_bytes())["polygon"]
    minute = {
        "schema": "hare_fixed_minute/1",
        "size": a.size,
        "n": n,
        "fps": a.fps,
        "polygon": outline,
        "finds": {
            str(t): [
                [round(v, 3) for v in f]
                for f in sorted(finds[a.first + t], key=lambda r: -r[2])[
                    : clip_path.TOP
                ]
            ]
            for t in looks
        },
        "people": {
            str(t): [[round(v) for v in b[:4]] for b in people[a.first + t]]
            for t in looks
        },
    }
    n_field = on_field(minute["people"], outline, a.size)
    if n_field["median"] < LEAST_PLAYERS:
        raise SystemExit(f"refused: {n_field['median']:g} players on the field a look")
    path = minute_path(minute)
    return minute | {"path": {t: [round(v, 1) for v in p[:2]] for t, p in path.items()}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("what", choices=("check", "make"))
    ap.add_argument("--game-dir", type=Path)
    ap.add_argument("--case", type=Path)
    ap.add_argument("--frame-map", type=Path)
    ap.add_argument("--field", type=Path, required=True)
    ap.add_argument("--players", type=Path, nargs="+", required=True)
    ap.add_argument("--finds", type=Path, nargs="+", required=True)
    ap.add_argument("--every", type=int, required=True)
    ap.add_argument("--least-players", type=int, default=LEAST_PLAYERS)
    ap.add_argument("--marks", type=int, help="how many marks of the ball there are")
    ap.add_argument(
        "--no-marks", action="store_true", help="a held-out game: open none"
    )
    ap.add_argument("--size", type=int, nargs=2, help="make: the picture's size")
    ap.add_argument("--fps", type=float, help="make: frames a second")
    ap.add_argument("--first", type=int, help="make: the minute's first frame")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--require-clean", action="store_true")
    a = ap.parse_args(argv)
    if a.what == "make":
        if None in (a.size, a.fps, a.first):
            raise SystemExit("refused: make needs --size, --fps and --first")
        a.out.write_text(json.dumps(make(a), separators=(",", ":")) + "\n")
        print(f"wrote {a.out}")
        return
    version = run_version.capture(a)
    out, wrong = check(a)
    doc = {"schema": "hare_instrument_check/1", "version": version, **out}
    a.out.write_text(json.dumps(doc | {"wrong": wrong}, allow_nan=False, indent=1))
    for path, n in out["players"]["files"].items():
        print(f"{path}: {n['median']:g} players on the field a look")
    print(
        f"marks {out.get('marks')}, {out['fps']:.3f} frames a second, {out['minute']}"
    )
    if wrong:
        raise SystemExit("refused, the instrument is broken: " + "; ".join(wrong))
    print("the instrument is in order")


if __name__ == "__main__":
    main()
