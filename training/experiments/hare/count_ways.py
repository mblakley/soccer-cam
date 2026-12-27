"""Choose and judge the ways for an ordinary PC on one game from saved finds, on any computer. No video, no model.

It is ``run_two_stage.ps1 -Mixed -Watch`` as a Python program, step for step and file for file, for a computer without PowerShell
(2026-12-26: the counts moved to one, so that the graphics cards go on searching). A folder one of them began the other can go on with:
finished paths, tables and rounds are kept. What each way is, and what the files say, stands in ``two_stage_finds.py``.

Before a computer counts anything it has to choose the same paths as the one the earlier counts were made on:

    python -m training.experiments.hare.count_ways same --one <folder of a chosen path> --two <the same path, chosen here>

says at how many looks and camera frames the two differ and by how much, and ends with an error if any does.

    python -m training.experiments.hare.count_ways count --work <folder> --seg <folder with game.json and ball_labels.jsonl> \\
        --field field_polygon.json --b <Detector B's rows with the players> --hare <the hare's rows> --hare-margin 200 \\
        --players-every 4 --strong <folder of the strong PC's path> --rests rests.csv --rests-game NAME \\
        --only b-hare-mix0,b-hare-w1a/b-hare-mix1,b-hare-mix2

``--only`` with slashes counts in rounds; after each one all tables of the ways so far are in ``<work>/round-<n>``.

``--paths-of <the work folder of a finished count>`` takes over its finds and chosen paths, made from the same files with the same options
by another commit, and chooses only what is new. The setting of the new folder names that commit.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from training.experiments.hare import run_version

HARE = "training.experiments.hare."
TESTS = [
    f"tests/test_{name}.py"
    for name in (
        "hare_two_stage hare_narrow_finds hare_watch hare_scoreboard hare_strong_path hare_droughts hare_clip_path "
        "hare_game_table hare_path_score hare_loss_causes hare_instrument_check hare_count_ways clip_framer"
    ).split()
]
CHECKED = ("b-hare-f", "b-follow-g")
POINTED = r"b-(?:hare|prev)(\d+)s?(?:-prev)?(?:-\d+|-keepc?)?(?:-2nd(?:-lost)?|-4th)?"  # Detector B in a few tiles only, and only its finds

FROM_OTHERS = ("-fill", "-line", "-mid")  # made from finished paths


def say(text: str) -> None:
    print(time.strftime("%m-%d %H:%M:%S"), text, flush=True)


def run(*args, log: Path | None = None) -> None:
    """One step; its first failure ends the count."""
    call = [str(a) for a in args]
    say("run: -m " + " ".join(call))
    done = subprocess.run([sys.executable, "-u", "-m", *call], stdout=subprocess.PIPE if log else None, text=True)  # fmt: skip
    if log:
        log.write_text(done.stdout)
        print(done.stdout, flush=True)
    if done.returncode:
        raise SystemExit(f"FAILED: exit code {done.returncode}")


def run_together(calls: list[list], logs: Path, at_once: int) -> None:
    """Steps side by side, the next one as soon as one has ended; one failure fails the count."""
    waiting, going, bad = [[str(a) for a in c] for c in calls], [], 0
    if waiting:
        logs.mkdir(parents=True)
    n = 0
    while waiting or going:
        while waiting and len(going) < at_once:
            call, n = waiting.pop(0), n + 1
            say(f"side by side, step {n}: -m " + " ".join(call))
            out = (logs / f"step{n}.txt").open("w")
            going.append((n, time.time(), out, subprocess.Popen([sys.executable, "-u", "-m", *call], stdout=out, stderr=out)))  # fmt: skip
        time.sleep(1)
        for step in [s for s in going if s[3].poll() is not None]:
            going.remove(step)
            number, began, out, process = step
            out.close()
            bad += process.returncode != 0
            say(f"step {number} took {(time.time() - began) / 60:.1f} minutes, exit code {process.returncode}")  # fmt: skip
            print((logs / f"step{number}.txt").read_text(), flush=True)
    if bad:
        raise SystemExit(f"FAILED: {bad} of {n} steps side by side")


def needed(only: list[str]) -> set[str]:
    """The ways to choose for ``only``: ``b`` always, and the path each is compared with."""
    from training.experiments.hare.two_stage_finds import (  # noqa: PLC0415  # fmt: skip
        BASE,
        FILL,
        filled_from,
    )

    ways = {*only, "b"} | {filled_from(w) for w in only if w.endswith(FILL)}
    while more := {BASE[w] for w in ways if w in BASE} - ways:
        ways |= more
    return ways | {"b-hare-mix0" for w in only if re.fullmatch(r"b-hare-mix[123]m?", w)}  # fmt: skip


def pointed(asked: list[str]) -> list:
    """The options that make the finds of the ways in ``asked`` that look at a few tiles only."""
    several = sorted(
        {
            int(m[1])
            for w in asked
            if (
                m := re.fullmatch(
                    POINTED,
                    w.removesuffix("-wary-field-kept")
                    .removesuffix("-wary-kept")
                    .removesuffix("-wary")
                    .removesuffix("-line")
                    .removesuffix("-mid")
                    .removesuffix("-fill")
                    .removesuffix("-noplayers")
                    .removesuffix("-twice"),
                )
            )
        }
    )
    more = ["--asked"] if any(w.startswith("b-hare-h") for w in asked) else []
    return more + (["--pointed", *several] if several else [])


def choosing(way: str, work: Path, a, margin) -> list:
    """The call of ``clip_path`` that chooses the path of ``way``."""
    if way.endswith("-noplayers"):  # two_stage_finds.NO_PLAYERS
        call = choosing(way.removesuffix("-noplayers"), work, a, margin)
        if "--players-every" in call:
            at = call.index("--players-every")
            del call[at : at + 2]
        call[call.index("--out") + 1] = work / "out" / way
        at = call.index("--every")
        return [*call[:at], "--players-every", 0, *call[at:]]
    if way.endswith(
        ("-wary", "-wary-kept", "-wary-field-kept")
    ):  # two_stage_finds.WARY, WARY_KEPT, WARY_FIELD
        base = way[: way.index("-wary")]
        call = choosing(base, work, a, margin)
        told = [text.split("=", 1)[1].split(",") for text in a.other if text.startswith("s=")]  # fmt: skip
        if not told:
            raise SystemExit(f"refused: {way} needs --other s=...")
        if way.endswith("-kept"):
            call[call.index("--finds") + 1] = work / "finds" / f"{way}.json"
        call[call.index("--out") + 1] = work / "out" / way
        at = call.index("--every")
        outside = ["--wary-field"] if way.endswith("-field-kept") else []
        return [*call[:at], *outside, "--wary", *told[0], *call[at:]]
    if way.endswith("-twice"):  # two_stage_finds.TWICE
        call = choosing(way.removesuffix("-twice"), work, a, margin)
        at = call.index("--out")
        return [*call[:at], "--between", *a.b, "--out", work / "out" / way, *call[at + 2 :]]  # fmt: skip
    if way.endswith(("-line", "-mid")):  # two_stage_finds.AIMED
        base, how = way.rsplit("-", 1)
        call = choosing(base, work, a, margin)
        at = call.index("--out")
        return [*call[:at], "--aim", how, "--of", work / "out" / base, "--out", work / "out" / way, *call[at + 2 :]]  # fmt: skip
    if way.endswith("-fill"):  # two_stage_finds.FILL
        from training.experiments.hare.two_stage_finds import (  # noqa: PLC0415
            filled_from,
        )

        base = way.removesuffix("-fill")
        call = choosing(base, work, a, margin)
        at = call.index("--out")
        both = [work / "out" / w for w in (base, filled_from(way))]
        return [*call[:at], "--fill", *both, "--out", work / "out" / way, *call[at + 2 :]]  # fmt: skip
    finds = work / "finds"
    call = [HARE + "clip_path", "--game-dir", a.seg, "--field", a.field, "--players", *a.b]  # fmt: skip
    asks = re.fullmatch(r"(b-hare-(?:w\d+|mix0))d(3?)", way)
    if way == "b-hare-mix0p":
        call += ["--finds", finds / "b-hare-mix0.json", "--check", finds / "b.json"]
    elif way == "b-hare-mix0v":
        call += ["--finds", *a.hare, "--check", finds / "b.json", "--check-keeps-scores"]  # fmt: skip
    elif asks:
        base = asks[1] if asks[1].endswith("mix0") else asks[1] + "a"
        call += ["--finds", finds / f"{base}.json", "--ask", finds / "b.json", "--ask-run", asks[2] or 1]  # fmt: skip
    else:
        call += ["--finds", finds / f"{way}.json"]
    if re.fullmatch(r"b-hare-w\d+[de]3?", way):
        call += ["--hare-margin", margin, "--repair", *a.hare]
    if re.match(r"b-hare-(mix|crops|w)\d|b-hare-f$|b-hare-h|b-follow-g$", way):
        call += ["--players-every", a.players_every]
    if re.fullmatch(POINTED, way) and a.pointed_players_every != 1:
        call += ["--players-every", a.pointed_players_every]
    if way.endswith("-8c12"):  # two_stage_finds.PRICED
        call += ["--no-floor"]
    if way.endswith("24"):  # two_stage_finds.LONGER
        call += ["--top", 24]
    out = work / "out" / way
    return [*call, "--every", 8, "--crowd", a.crowd, "--framing", "wide45", "--out", out, "--require-clean"]  # fmt: skip


def setting(a, commit: str) -> dict:
    """What a folder's finds and paths depend on: the code, the options, and every input file by its SHA-256."""
    files = {"b": a.b, "hare": a.hare, "field": [a.field], "game": [a.seg / "game.json"], "marks": [a.seg / "ball_labels.jsonl"]}  # fmt: skip
    files |= {"strong": [a.strong / "path.json"], "map": [a.score_map] if a.score_map else []}  # fmt: skip
    files |= {f"other {x}": part.split(",") for x, part in (text.split("=", 1) for text in a.other)}  # fmt: skip
    doc = {k: [hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in v] for k, v in files.items()}  # fmt: skip
    options = ("hare_margin", "players_every", "pointed_players_every", "crowd", "score_map_game")  # fmt: skip
    return doc | {k: getattr(a, k) for k in options} | {"commit": commit}


def keep_setting(work: Path, now: dict) -> None:
    """Writes down what the folder was begun with, or refuses to go on in it with something else."""
    file = work / "setting.json"
    if file.exists():
        was = json.loads(file.read_bytes())
        if other := sorted(k for k in was.keys() | now.keys() if was.get(k) != now.get(k)):  # fmt: skip
            raise SystemExit(f"refused: {work} was begun with another {', '.join(other)}")  # fmt: skip
    elif (work / "finds").exists() or (work / "out").exists():
        raise SystemExit(f"refused: {work} does not say what it was begun with")
    else:
        work.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps(now, indent=1))


def take_over(old: Path, work: Path, now: dict, wanted) -> dict:
    """The finds and the finished paths of ``wanted`` from the count in ``old``, which may differ from ``now`` in its commit alone.
    The files are linked, not copied: a count only adds files. Returns ``now`` with the commit they were made by."""
    was = json.loads((old / "setting.json").read_bytes())
    if other := sorted(k for k in was.keys() | now.keys() if k != "commit" and was.get(k) != now.get(k)):  # fmt: skip
        raise SystemExit(f"refused: {old} was counted with another {', '.join(other)}")
    now = now | {"paths_of": was["commit"]}
    if (work / "setting.json").exists():
        return now  # begun before; keep_setting compares
    parts = [old / "hare", old / "finds", old / "at-marks", *(old / "out" / w for w in sorted(wanted))]  # fmt: skip
    parts += [*old.glob("droughts-*.json"), *(old / f"causes-{w}.json" for w in sorted(wanted))]  # fmt: skip
    if gone := [str(p) for p in parts if not p.exists()]:
        raise SystemExit(f"refused: {old} is not finished, {gone[0]} is missing")
    keep_setting(work, now)
    for part in parts:
        to = work / part.relative_to(old)
        to.parent.mkdir(parents=True, exist_ok=True)
        if part.is_dir():
            shutil.copytree(part, to, copy_function=os.link)
        else:
            os.link(part, to)
    return now


def count(a) -> None:
    from training.experiments.hare.two_stage_finds import BASE  # noqa: PLC0415

    work, margin = a.work, f"{a.hare_margin:g}"
    version = run_version.capture(a)
    if version["code"]["dirty"]:
        raise SystemExit("refused: not a clean Git checkout")
    say(f"code {version['code']['commit']}")
    for f in [a.seg / "game.json", a.seg / "ball_labels.jsonl", a.field, a.strong / "path.json", *a.b, *a.hare]:  # fmt: skip
        if not f.exists():
            raise SystemExit(f"refused: {f} is missing")
    now = setting(a, version["code"]["commit"])
    if a.paths_of:
        every = needed([w for w in re.split("[,/]", a.only) if w])
        now = take_over(a.paths_of, work, now, {w for w in every if not w.endswith(FROM_OTHERS)})  # fmt: skip
    keep_setting(work, now)
    (work / "out").mkdir(parents=True, exist_ok=True)
    run("pytest", "-q", "-p", "no:cacheprovider", "--basetemp", work / "pytest", *TESTS)
    if not (work / "hare").exists():
        run(HARE + "narrow_finds", "--field", a.field, "--margin", margin, "--out", work / "hare", "--finds", *a.hare)  # fmt: skip
    a.hare = [work / "hare" / f.name for f in a.hare]
    # a broken search is refused here, before a path is chosen from it
    for finder, finds, every in (("hare", a.hare, 8), ("b", a.b, 4)):
        run(HARE + "instrument_check", "check", "--game-dir", a.seg, "--field", a.field, "--players", *a.b,
            "--finds", *finds, "--every", every, "--out", work / f"instrument-{finder}.json", "--require-clean")  # fmt: skip
    info = json.loads((a.seg / "game.json").read_bytes())
    offset = {s["seg"]: s["global_offset"] for s in info["segments"]}
    halves = [p for p in info["game_state"] if p["phase"].endswith("_half")]
    play = ",".join(f"{offset[p['start'][0]] + p['start'][1]}:{offset[p['end'][0]] + p['end'][1]}" for p in halves)  # fmt: skip
    fps = sum(float(s["fps"]) for s in info["segments"]) / len(info["segments"])
    finds = [HARE + "two_stage_finds", "--b", *a.b, "--hare", *a.hare, "--field", a.field, "--every", 8, "--hare-margin", margin]  # fmt: skip
    rounds = [[w for w in part.split(",") if w] for part in a.only.split("/")]
    asked = [w for part in rounds for w in part]
    counting = [*finds, "--watch", "--fps", repr(fps), "--mixed", *pointed(asked)]
    if any(w.endswith("24") for w in asked):
        counting += ["--longer"]
    if a.other:
        counting += [
            f"--other={text}" for text in a.other
        ]  # a form may begin with a minus
    if a.score_map:
        counting += ["--score-map", a.score_map, "--score-map-game", a.score_map_game]
    if not (work / "finds" / "tiles.csv").exists():
        run(*counting, "--out", work / "finds")
    for way in ("b-hare-w1a", *(w for w in CHECKED if w in asked)):
        out = work / f"droughts-{way}.json"
        if not out.exists():
            answer = ["--answer", 0.2] if way in CHECKED else []
            run(HARE + "droughts", "--asks", work / "finds" / "watched.json", "--way", way, *answer, "--game-dir", a.seg,
                "--field", a.field, "--b", *a.b, "--hare", *a.hare, "--hare-margin", margin, "--out", out)  # fmt: skip
    with (work / "finds" / "tiles.csv").open(newline="") as f:
        there = [r["way"] for r in csv.DictReader(f)]
    every_way = list(there)
    for w in there:
        if re.fullmatch(r"b-hare-w\d+a", w):
            every_way += [w[:-1] + "d", w[:-1] + "d3"]
    every_way += ["b-hare-mix0d", "b-hare-mix0d3", "b-hare-mix0p", "b-hare-mix0v"]
    every_way += [
        w for w in BASE if w.endswith(("-twice", "-noplayers", "-wary", *FROM_OTHERS))
    ]
    if unknown := [w for w in asked if w not in every_way]:
        raise SystemExit(f"refused: there is no way {unknown}")
    for number in range(1, len(rounds) + 1):
        into = work / f"round-{number}" if len(rounds) > 1 else work
        if (into / "board.json").exists():
            say(f"kept: round {number}")
            continue
        into.mkdir(exist_ok=True)
        wanted = needed([w for part in rounds[:number] for w in part])
        ways = [w for w in every_way if w in wanted]
        calls = []
        # those that choose their path several times start first
        for way in sorted(ways, key=lambda w: not re.search(r"([de]3?|0[pv])$", w)):
            out = work / "out" / way
            if (out / "marks.json").exists():
                continue  # clip_path writes it last
            if out.exists():
                out.rename(out.with_name(f"{way}.unfinished-{time.strftime('%H%M%S')}"))
            calls.append(choosing(way, work, a, margin))
        # a filled path is made from two finished ones, one with another camera from one
        for part in ("", "-from-others"):
            these = [c for c in calls if ("--fill" in c or "--of" in c) == bool(part)]
            run_together(these, work / "logs" / f"{number}{part}-{time.strftime('%H%M%S')}", a.at_once)  # fmt: skip
        tiles = into / "tiles-all.csv"
        run(HARE + "two_stage_finds", "--passes", work / "finds" / "tiles.csv", "--paths", work / "out", "--field", a.field,
            "--hare-margin", margin, "--out", tiles, "--ways", *ways)  # fmt: skip
        if not (work / "out" / "release").exists():
            shutil.copytree(a.strong, work / "out" / "release")
        for name in ("path_score", "loss_causes"):
            calls = []
            for way in [*ways, "release"]:
                o = work / "out" / way
                if name == "path_score" and not (o / "path.json").exists():
                    calls.append([HARE + name, "--work", o, "--marks", o / "marks.json", "--play", play, "--out", o / "path.json",
                                  "--sightings", o / "sightings.json", "--require-clean"])  # fmt: skip
                causes = work / f"causes-{way}.json"
                if name == "loss_causes" and not causes.exists():
                    calls.append([HARE + name, "--work", o, "--marks", o / "marks.json", "--players", *a.b, "--finds", *a.b,
                                  "--play", play, "--out", causes, "--require-clean"])  # fmt: skip
            run_together(calls, work / "logs" / f"{number}-{name}-{time.strftime('%H%M%S')}", a.at_once)  # fmt: skip
        with tiles.open(newline="") as f:
            rows = list(csv.DictReader(f))
        judged = [*ways, "release"]
        table = into / "table.json"
        if not table.exists():
            crops = json.loads((work / "instrument-hare.json").read_bytes())["search"]["pictures_a_look"]  # fmt: skip
            run(HARE + "game_table", "table", "--out-dirs", work / "out", "--play", play, "--against", "b", "--out", table, "--require-clean",
                "--pictures", f"hare={crops}", *(f"{r['way']}={r['tiles_mean']}" for r in rows), "--ways", *judged)  # fmt: skip
        if not (into / "rows").exists():
            run(HARE + "game_table", "rows", "--table", table, "--out-dirs", work / "out", "--out", into / "rows", "--require-clean",
                "--causes", *(f"{w}={work / f'causes-{w}.json'}" for w in judged))  # fmt: skip
        marks = into / "rows" / "marks.csv"
        if not (work / "at-marks" / "at_marks.csv").exists():
            run(*counting, "--marks", marks, "--out", work / "at-marks")
        if "b-hare-mix0" in ways and not (into / "ceiling.json").exists():
            run(*finds, "--ceiling", marks, "--out", into / "ceiling.json")
        run(HARE + "two_stage_finds", "--verdict", marks, into / "rows" / "stretches_off_the_ball.csv", "--tiles", tiles, "--in-play",
            log=into / "verdict.txt")  # fmt: skip
        # a drive letter holds no '=', and neither may a folder
        game = "=".join(map(str, [info["game_id"], work / "out" / "b", table, *a.b]))
        strong = json.loads((work / "out" / "release" / "cpu-receipt.json").read_bytes())  # fmt: skip
        more = ["--strong", work / "out" / "release"] if strong.get("crowd") == "beside" else []  # fmt: skip
        if a.rests:
            more += ["--rests", a.rests, "--rests-game", a.rests_game]
        run(HARE + "two_stage_finds", "--called", work / "finds" / "watched.json", "--paths", work / "out", "--game", game, "--marks", marks,
            "--hare-margin", margin, "--out", into / "called.json", "--ways", *ways, *more)  # fmt: skip
        run(HARE + "scoreboard", "--rows", f"{info['game_id']}={into / 'rows'}", "--out", into / "board.json",
            "--hours", *(f"{r['way']}={r['hours_every_8']}" for r in rows), "--ways", *judged)  # fmt: skip
        say(f"round {number} of {len(rounds)} is counted: {into}")
    say("DONE: every way chosen, scored and judged")


def differences(one: Path, two: Path) -> dict:
    """Where two choosings of one path are not the same: its places, and the camera's."""

    def read(name, folder):
        return json.loads((folder / name).read_bytes())

    first, second = (read("hare-track-evidence.json", f)["final"] for f in (one, two))
    out = {"places": len(first), "places of the other": len(second)}
    both = first.keys() & second.keys()
    away = [math.dist(first[t][:2], second[t][:2]) for t in both]
    out["at one only"] = len(first.keys() ^ second.keys())
    out["not the same"] = sum(first[t] != second[t] for t in both)
    out["farthest, px"] = max(away, default=0.0)
    out["farther than 1 px"] = sum(d > 1 for d in away)
    track = [read("clip-framer-track.json", f) for f in (one, two)]
    out["the ball's track, whole file, the same"] = track[0] == track[1]
    cameras = [read("clip-framer-camera-path.json", f) for f in (one, two)]
    numbers = [list(flat(c)) for c in cameras]
    out["camera numbers"] = len(numbers[0])
    same_shape = len(numbers[0]) == len(numbers[1])
    out["camera numbers not the same"] = sum(p != q for p, q in zip(*numbers, strict=True)) if same_shape else len(numbers[0])  # fmt: skip
    out["largest difference of the camera"] = max((abs(p - q) for p, q in zip(*numbers, strict=True)), default=0.0) if same_shape else None  # fmt: skip
    return out


def flat(doc):
    """Every number of a JSON document, in order."""
    if isinstance(doc, dict):
        for v in doc.values():
            yield from flat(v)
    elif isinstance(doc, list):
        for v in doc:
            yield from flat(v)
    elif isinstance(doc, int | float):
        yield float(doc)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    sub = ap.add_subparsers(dest="step", required=True)
    c = sub.add_parser("count")
    for name in ("--work", "--seg", "--field", "--strong"):
        c.add_argument(name, type=Path, required=True)
    for name in ("--b", "--hare"):
        c.add_argument(name, type=Path, nargs="+", required=True)
    c.add_argument("--only", required=True)
    c.add_argument("--hare-margin", type=float, default=100)
    c.add_argument("--players-every", type=int, default=1)
    c.add_argument("--pointed-players-every", type=int, default=1, help="the same for b-hareK, b-hareK-prev and b-prevK")  # fmt: skip
    c.add_argument("--crowd", default="beside")
    c.add_argument("--other", action="append", default=[], metavar="X=FILE,FILE", help="for b-hare-mix0X and b-hare-hX, and with X = s for b-hareKs-prev: another form of the Hare's finds")  # fmt: skip
    c.add_argument("--score-map", type=Path, help="for b-hare-mix0m to mix3m: the maps of score_map.py")  # fmt: skip
    c.add_argument("--score-map-game", help="the map made for this game")
    c.add_argument("--paths-of", type=Path, help="the work folder of a finished count: take over its finds and paths")  # fmt: skip
    c.add_argument("--rests", type=Path)
    c.add_argument("--rests-game")
    c.add_argument("--at-once", type=int, default=3, help="a whole game's path takes over 2 GB")  # fmt: skip
    c.set_defaults(require_clean=True)  # a count is always a recorded run
    s = sub.add_parser("same")
    s.add_argument("--one", type=Path, required=True)
    s.add_argument("--two", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.step == "count":
        return count(a)
    got = differences(a.one, a.two)
    print(json.dumps(got, indent=1))
    if got["at one only"] or got["not the same"]:
        raise SystemExit("NOT the same path")
    return None


if __name__ == "__main__":
    main()
