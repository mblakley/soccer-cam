"""Do the finds depend on where a frame is in the keyframe cycle, or on a player being at the ball?

Two ways to split marks that people made, from finds and paths that are already saved. No video is
decoded, no model runs, and nothing is written but the report. Reads marks to score only.

``cycle``: the files of ``field_score``, and the folders that hold the games. A video repeats a full picture (a
keyframe) every so many frames and only codes changes in between. Each mark gets its distance from the
last keyframe, read from the recording's index. Reported per ``GROUPS``: is the ball among the finds, is
it the best find, and the score of the find on the ball. Games differ in how hard they are and in where
their marks sit in the cycle, so the comparison is made inside each game, near and far marks apart, and
then averaged; its interval comes from drawing blocks of ``BLOCK`` frames again.

``players``: a folder of ``clip_path`` and the clip's players. Each mark is ``inside`` a player's box,
``close`` to one (``CLOSE_PX``) or ``clear`` of all, at the nearest look. Reported per group: the finds as
above, and the path roughly on the ball or on a wrong object; and the same for the time between marks.

``holders``: the same files. Would the path do better if the ball could not pass from one player to another
unseen? A step of the path from a place at one player to a place at another is ``blocked`` unless the two
are within ``CLOSE_PX`` of each other, or a find of ``SEEN`` or more lies clear of all players in between.
Counted: the stretches on a wrong object, how many began with a blocked step, and the steps that end on
the right ball and would be blocked too.

Usage: python -m training.experiments.hare.mark_groups cycle --scores FILE [FILE ...]
       --teams DIR [DIR ...] --out FILE --require-clean
   or: ... mark_groups clips --clips FILE [FILE ...] --spacing 20     (refuses clips with other keyframes)
   or: ... mark_groups players|holders --work DIR [DIR ...] --marks FILE [FILE ...] --finds FILE [FILE ...]
       --players FILE [FILE ...] --out FILE --require-clean     (one of each for every clip)
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from training.experiments.hare import run_version
from training.experiments.hare.clip_path import read_rows
from training.experiments.hare.path_score import fill, judge, recovery

SCHEMA = "hare_mark_groups/1"
TOLERANCE = 30  # px, as in field_score
NEAR_Y = 1000
GROUPS = {"0-3": (0, 3), "4-9": (4, 9), "10-14": (10, 14), "15-19": (15, 19)}
EARLY, LATE = (0, 3), (10, 19)
BLOCK, DRAWS, SEED = 200, 2000, 20261224
CLOSE_PX = 30
BRIDGE_S = 1.0  # the gap in a path that is filled in, as in the clip tests
SEEN = 0.2  # the score a find between two players needs
LOOK_AWAY = 4  # frames between a mark and the look it is judged by


def keyframes(video) -> tuple[int, list[int]]:
    """How many frames a recording has, and which are keyframes, from its index alone."""
    import av  # noqa: PLC0415

    with av.open(str(video)) as c:
        rows = sorted((e.timestamp, e.is_keyframe) for e in c.streams.video[0].index_entries)  # fmt: skip
    return len(rows), [i for i, (_, key) in enumerate(rows) if key]


def position(frame: int, keys) -> int:
    """Frames since the last keyframe."""
    k = int(np.searchsorted(keys, frame, side="right")) - 1
    if k < 0:
        raise SystemExit(f"refused: no keyframe before frame {frame}")
    return frame - int(keys[k])


def judged(finds, xy) -> dict:
    """Is the ball among ``finds``, is it the best, and what is the score of the find on it?"""
    finds = sorted(finds, key=lambda f: -f[2])
    on = [i for i, f in enumerate(finds) if math.dist(f[:2], xy) <= TOLERANCE]
    return {
        "found": bool(on),
        "first": on[:1] == [0],
        "score": float(finds[on[0]][2]) if on else None,
    }


def rates(rows) -> dict:
    scores = [r["score"] for r in rows if r["score"] is not None]
    return {
        "marks": len(rows),
        "found": sum(r["found"] for r in rows),
        "first": sum(r["first"] for r in rows),
        "mean_score": float(np.mean(scores)) if scores else None,
    }


def difference(rows, what: str) -> float | None:
    """``what`` early in the cycle less late, inside each game and band, weighted by what both have."""
    parts = defaultdict(lambda: ([], []))
    for r in rows:
        side = 0 if EARLY[0] <= r["at"] <= EARLY[1] else 1 if LATE[0] <= r["at"] <= LATE[1] else None  # fmt: skip
        if side is not None and r[what] is not None:
            parts[r["game"], r["near"]][side].append(float(r[what]))
    total = weight = 0.0
    for early, late in parts.values():
        if early and late:
            w = len(early) * len(late) / (len(early) + len(late))
            total += w * (np.mean(early) - np.mean(late))
            weight += w
    return total / weight if weight else None


def compared(rows, what: str) -> dict:
    """The difference and its 95% interval over blocks of neighbouring marks."""
    blocks = defaultdict(list)
    for r in rows:
        blocks[r["game"], r["t"] // BLOCK].append(r)
    names = sorted(blocks)
    rng = np.random.default_rng(SEED)
    drawn = []
    for _ in range(DRAWS):
        pick = rng.integers(len(names), size=len(names))
        d = difference([r for i in pick for r in blocks[names[i]]], what)
        if d is not None:
            drawn.append(d)
    low, high = np.percentile(drawn, [2.5, 97.5]) if drawn else (None, None)
    return {
        "early_less_late": difference(rows, what),
        "low": None if low is None else float(low),
        "high": None if high is None else float(high),
    }


def by_cycle(files, roots) -> dict:
    """Every mark of the scored games by its place in the keyframe cycle, for both finders."""
    from training.data_prep.game_sidecars import seg_offsets  # noqa: PLC0415

    folders = {}
    for root in roots:
        for path in Path(root).glob("*/game.json"):
            folders[json.loads(path.read_bytes())["game_id"]] = path.parent
    rows: dict[str, list] = {"hare": [], "reference": []}
    spacing = {}
    for file in files:
        doc = json.loads(Path(file).read_bytes())
        game = doc["game_id"]
        gj = json.loads((folders[game] / "game.json").read_bytes())
        offsets = seg_offsets(gj["segments"])
        index: dict[str, list[int]] = {}
        for mark in doc["rows"]:
            seg = next(
                s["seg"]
                for s in gj["segments"]
                if 0 <= mark["t"] - offsets[s["seg"]] < int(s["frames"])
            )
            if seg not in index:
                run_version.progress(f"{game}: {len(index)} recordings read")
                n, index[seg] = keyframes(folders[game] / f"{seg}.mp4")
                frames = next(int(s["frames"]) for s in gj["segments"] if s["seg"] == seg)  # fmt: skip
                if n != frames:
                    raise SystemExit(f"refused: {seg} has {n} frames, not {frames}")
            at = position(mark["t"] - offsets[seg], index[seg])
            place = {"game": game, "t": mark["t"], "at": at, "near": mark["xy"][1] >= NEAR_Y}  # fmt: skip
            for who, out in rows.items():
                if mark.get(who) is not None:
                    out.append(place | judged(mark[who], mark["xy"]))
        spacing[game] = sorted({b - a for k in index.values() for a, b in zip(k, k[1:], strict=False)})  # fmt: skip
    report: dict = {"keyframe_spacing": spacing}
    for who, all_rows in rows.items():
        report[who] = {
            "groups": {
                g: rates([r for r in all_rows if a <= r["at"] <= b])
                for g, (a, b) in GROUPS.items()
            },
            "bands": {
                band: {
                    g: rates(
                        [r for r in all_rows if a <= r["at"] <= b and r["near"] == near]
                    )  # fmt: skip
                    for g, (a, b) in GROUPS.items()
                }
                for band, near in (("near", True), ("far", False))
            },
            **{w: compared(all_rows, w) for w in ("first", "found", "score")},
        }
    return report


def apart(a, b) -> float:
    """Pixels between two boxes, or a box and a point given as a box."""
    return math.hypot(max(a[0] - b[2], 0, b[0] - a[2]), max(a[1] - b[3], 0, b[1] - a[3]))  # fmt: skip


def beside(xy, boxes) -> str:
    """``inside`` a player's box, ``close`` to one, or ``clear`` of all."""
    gap = min((apart(b, [*xy, *xy]) for b in boxes), default=math.inf)
    return "inside" if gap == 0 else "close" if gap <= CLOSE_PX else "clear"


def holder(xy, boxes):
    """The box of the player at ``xy``: the nearest within ``CLOSE_PX``, by its feet among several."""
    near = [b for b in boxes if apart(b, [*xy, *xy]) <= CLOSE_PX]
    return min(near, key=lambda b: math.dist(xy, ((b[0] + b[2]) / 2, b[3])), default=None)  # fmt: skip


def carried_on(box, boxes):
    """The same player one look later: the box whose feet are nearest, within one box height."""
    feet = lambda b: ((b[0] + b[2]) / 2, b[3])  # noqa: E731
    best = min(boxes, key=lambda b: math.dist(feet(b), feet(box)), default=None)
    if best is None or math.dist(feet(best), feet(box)) > box[3] - box[1]:
        return None
    return best


def blocked(t, u, path, finds, people) -> bool:
    """Does the path go from one player to another between looks ``t`` and ``u`` with nothing seen?"""
    one, two = holder(path[t], people[t]), holder(path[u], people[u])
    if one is None or two is None:
        return False
    for k in sorted(k for k in people if t < k <= u):
        one = carried_on(one, people[k])
        if one is None:  # lost from sight, so nothing can be said
            return False
    if one == two or apart(one, two) <= CLOSE_PX:
        return False
    return not any(
        f[2] >= SEEN and beside(f[:2], people[k]) == "clear"
        for k in people
        if t < k < u
        for f in finds.get(k, ())
    )


def by_holder(steps) -> dict:
    """``steps``: ``(state before, state after, near, blocked)`` along the path of each clip, in order."""
    out = {}
    for name, part in (("all", steps), ("near", [s for s in steps if s[2]])):
        entries = [s for s in part if s[1] == "wrong" and s[0] != "wrong"]
        right = [s for s in part if s[1] == "right"]
        out[name] = {
            "wrong_stretches": len(entries),
            "wrong_stretches_blocked": sum(s[3] for s in entries),
            "steps_to_the_right_ball": len(right),
            "right_steps_blocked": sum(s[3] for s in right),
            "returns_blocked": sum(s[3] for s in right if s[0] == "wrong"),
        }
    return out


def read_clip(work, marks, finds, players) -> dict:
    """One clip's path, what it is on in each judged frame, its marks, finds and players."""
    work = Path(work)
    receipt = json.loads((work / "cpu-receipt.json").read_bytes())
    report = json.loads(Path(marks).read_bytes())
    if report["provenance"]["source_sha256"] != receipt["source_sha256"]:
        raise SystemExit(f"refused: {marks} is of another video than {work}")
    track = json.loads((work / "hare-track-evidence.json").read_bytes())["final"]
    n, size = receipt["frame_count"], (receipt["source_width"], receipt["source_height"])  # fmt: skip
    fps = n / receipt["source_seconds"]
    seen = {int(t): p for t, p in track.items() if p[2] != "interp"}
    frames = sorted(seen)
    xy = np.array([seen[t][:2] for t in frames], float)
    path = fill(frames, xy, n, round(BRIDGE_S * fps))
    ball = {r["frame"]: r["source_xy"] for r in report["samples"] if r["state"] == "ball"}  # fmt: skip
    state = judge(path, ball, size, fps)
    found, people = read_rows(finds)[0], read_rows(players)[1]
    looks = np.array(sorted(found.keys() & people.keys()))
    if not len(looks):
        raise SystemExit(f"refused: {finds} and {players} have no look in common")
    return {"path": seen, "state": state, "ball": ball, "found": found, "people": people, "looks": looks, "fps": fps}  # fmt: skip


def path_steps(clip) -> list[tuple]:
    """The steps between the path's looks at most ``BRIDGE_S`` apart whose ends can be judged."""
    path, state, people = clip["path"], clip["state"], clip["people"]
    frames = [t for t in sorted(path) if t in people]
    return [
        (
            state[t],
            state[u],
            path[u][1] >= NEAR_Y,
            blocked(t, u, path, clip["found"], people),
        )  # fmt: skip
        for t, u in zip(frames, frames[1:], strict=False)
        if u - t <= BRIDGE_S * clip["fps"] and t in state and u in state
    ]


def by_player(clip) -> tuple[list[dict], dict[int, tuple]]:
    """Every mark with its group, finds and path, and every judged frame with its group."""
    state, ball, found, people, looks, fps = (
        clip[k] for k in ("state", "ball", "found", "people", "looks", "fps")
    )

    def look(t):
        near = int(looks[np.abs(looks - t).argmin()])
        return near if abs(near - t) <= LOOK_AWAY else None

    rows = []
    for t, at in ball.items():
        if (k := look(t)) is not None:
            place = {"t": t, "group": beside(at, people[k]), "near": at[1] >= NEAR_Y}
            exact = judged(found[t], at) if t in found else judged([], at) | {"found": None, "first": None}  # fmt: skip
            rows.append(place | exact | {"path": state[t]})
    order = sorted(ball)
    timed = {}
    for t, s in state.items():
        i = int(np.searchsorted(order, t))
        a, b = order[i if order[i] == t else i - 1], order[i]
        w = 0 if a == b else (t - a) / (b - a)
        spot = [(1 - w) * p + w * q for p, q in zip(ball[a], ball[b], strict=True)]
        if (k := look(t)) is not None:
            timed[t] = (beside(spot, people[k]), s, 1 / fps)
    return rows, timed


def grouped(rows, timed) -> dict:
    out = {}
    for g in ("clear", "close", "inside"):
        part = [r for r in rows if r["group"] == g]
        looked = [r for r in part if r["found"] is not None]
        time = defaultdict(float)
        for group, s, seconds in timed:
            if group == g:
                time[s] += seconds
        whole = sum(time.values())
        out[g] = {
            "marks": len(part),
            "path_right": sum(r["path"] == "right" for r in part),
            "path_wrong": sum(r["path"] == "wrong" for r in part),
            "at_a_look": rates(looked),
            "seconds": whole,
            "time": {s: v / whole for s, v in sorted(time.items())} if whole else {},
        }
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="kind", required=True)
    c = sub.add_parser("cycle")
    c.add_argument("--scores", type=Path, nargs="+", required=True)
    c.add_argument("--teams", type=Path, nargs="+", required=True)
    p, h = sub.add_parser("players"), sub.add_parser("holders")
    for s in (p, h):
        for name in ("--work", "--marks", "--finds", "--players"):
            s.add_argument(name, type=Path, nargs="+", required=True)
    k = sub.add_parser("clips")
    k.add_argument("--clips", type=Path, nargs="+", required=True)
    k.add_argument("--spacing", type=int, required=True)
    for s in (c, p, h):
        s.add_argument("--out", type=Path, required=True)
        s.add_argument("--require-clean", action="store_true")
    a = ap.parse_args(argv)
    if a.kind == "clips":
        for clip in a.clips:
            n, keys = keyframes(clip)
            if keys != list(range(0, n, a.spacing)):
                raise SystemExit(f"refused: the keyframes of {clip} are at {keys[:5]}")
            print(f"{clip}: {n} frames, a keyframe every {a.spacing} from the first")
        return
    if a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    version = run_version.capture(a)
    if a.kind == "cycle":
        report = by_cycle(a.scores, a.teams)
    elif a.kind == "holders":
        steps, report = [], {}
        for files in zip(a.work, a.marks, a.finds, a.players, strict=True):
            clip = read_clip(*files)
            mine = path_steps(clip)
            report[files[0].name] = by_holder(mine) | recovery(clip["state"], clip["fps"])  # fmt: skip
            steps += mine
        report["together"] = by_holder(steps)
    else:
        rows, timed, report = [], [], {}
        for clip in zip(a.work, a.marks, a.finds, a.players, strict=True):
            r, t = by_player(read_clip(*clip))
            report[clip[0].name] = grouped(r, t.values())
            rows, timed = rows + r, timed + list(t.values())
        report["all"] = grouped(rows, timed)
        for band, near in (("near", True), ("far", False)):
            report[band] = grouped([r for r in rows if r["near"] == near], [])
    if a.require_clean:
        run_version.check_unchanged(version)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    doc = {"schema": SCHEMA, "version": version, **report}
    a.out.write_text(json.dumps(doc, indent=1, allow_nan=False))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
