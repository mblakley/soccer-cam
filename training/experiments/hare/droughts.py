"""When does the watch ask the second finder for the whole field, how long does it go on asking, and would the hare have known?

Without a place where the ball should be, the watch asks at every 8th frame until a find of ``watch.START`` or more comes back
(2026-12-26). From saved finds only, for the looks a way asked at (``watched.json`` of ``two_stage_finds.py --watch``, or the finds
files of a live run, ``clip_finds.py --whole-from``):

- a drought: a run of asks with no more than ``GAP_S`` between one and the next, whatever was answered. It is answered if its last ask
  brought a find of ``watch.START`` or more. (The first writing ended a drought at the first such find. A weak answer starts a weak
  candidate, the watch asks again 0.8 s later, and one long drought became many of no length. Changed 2026-12-26 before any number was
  read; the row ``as first written`` still has that split.)
- the first ask of a drought is a ``start of a half`` in its first ``START_S`` seconds, else it comes ``after a give-up``; all further ones are ``repeated``;
- would the hare's own finds over the whole field have done? One candidate starts at its best find of ``watch.START`` or more at an ask and is
  followed as the watch does. It is ``confirmed`` if at the look that ends the drought it lies within 3 ball widths of the second finder's
  best find there. Inside a drought that finder has no answer to compare with; asking for one there would have made the share fall with the
  drought's length, whatever the hare does (the first writing did). Counted for each drought at its first ask, with the asks that saves, and
  for each repeated ask; ``any`` tries each of the hare's finds. A drought that is never answered is ``not judged``. A find that is not
  confirmed would have been followed for nothing, or is a ball the second finder does not see: this count cannot tell.

``--answer 0.2`` is for the ways where the second finder also checks the candidate (``watch.checked``; 2026-12-26): a find that good answers
an ask there. The hare's part is left out, because only the second finder starts a candidate in them. Printed instead: the asks by cause,
and how many fall on looks where the second finder has no find that good on the whole field, so that there was nothing to find.

Marks are not read.

Usage: python -m training.experiments.hare.droughts --asks FILE [FILE ...] [--way b-hare-w1a] --game-dir DIR --field FIELD.json
       [--answer 0.2] --b FILE FILE --hare FILE FILE --hare-margin 200 --out FILE
"""

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np

from training.experiments.hare.watch import CROP, START, Watch, covered

GAP_S, START_S, LONG_S = 2.0, 2.0, 10.0
FIRST_GAP_S = 1.0  # as first written
EVERY = 8


def sure(rows, least=START) -> list:
    return [f for f in rows if f[2] >= least]


def split(asks, b: dict, halves, fps: float, first_written=False, least=START) -> list[dict]:  # fmt: skip
    """The droughts in order: ``{"kind", "asks", "answered"}``."""
    out: list[dict] = []
    gap = round((FIRST_GAP_S if first_written else GAP_S) * fps)
    for lo, hi in halves:
        now = None
        for t in sorted(t for t in asks if lo <= t < hi):
            if now is None or t - now["asks"][-1] > gap or first_written and now["answered"]:  # fmt: skip
                first = now is None and t - lo <= round(START_S * fps)
                now = {"kind": "start of a half" if first else "after a give-up", "asks": []}  # fmt: skip
                out.append(now)
            now["asks"].append(t)
            now["answered"] = bool(sure(b.get(t, []), least))
    return out


def confirmed(t: int, find, end: int, hare: dict, b: dict, grid, fps: float, size) -> bool:  # fmt: skip
    """Is a candidate that starts at the hare's ``find`` at ``t`` where the second finder sees the ball at ``end``?"""
    watch, rows = Watch(grid, fps, 1), [find]
    for u in range(t, end + 1, EVERY):
        chosen = watch.crops(u)
        if u > t:
            if watch.whole:
                return False
            rows = [f for f in hare.get(u, []) if covered(watch.grid[chosen], f[:2])]
        watch.update(u, rows)
    answer = max(b[end], key=lambda f: f[2])
    if not watch.candidates:
        return False
    at = watch.candidates[0]["at"]
    return math.dist(answer[:2], at) <= 3 * max(size(at), 6.0)


def lengths(found: list[dict], fps: float) -> dict:
    seconds = [(d["asks"][-1] - d["asks"][0]) / fps for d in found]
    again = [s for d, s in zip(found, seconds, strict=True) if len(d["asks"]) > 1]
    long = [d for d, s in zip(found, seconds, strict=True) if s > LONG_S]
    total = sum(len(d["asks"]) for d in found)
    return {
        "all": len(found),
        "with more than one ask": len(again),
        "median seconds, all": round(statistics.median(seconds), 1) if seconds else None,
        "median seconds, with more than one ask": round(statistics.median(again), 1) if again else None,
        "longest seconds": round(max(seconds), 1) if seconds else None,
        f"longer than {LONG_S:g} s": len(long),
        f"share of all asks in those longer than {LONG_S:g} s": round(sum(len(d["asks"]) for d in long) / total, 3) if total else None,
        "never answered": sum(not d["answered"] for d in found),
    }  # fmt: skip


def count(asks, b: dict, hare: dict, halves, fps: float, grid, size, tile_s: float, hare_s: float) -> dict:  # fmt: skip
    """``tile_s`` and ``hare_s``: laptop seconds of a look over the whole field, the second finder's and the hare's."""
    looks = sum(lo <= t < hi and t % EVERY == 0 for t in b for lo, hi in halves)

    def kinds(found):
        n = {k: sum(d["kind"] == k for d in found) for k in ("start of a half", "after a give-up")}  # fmt: skip
        return n | {"repeated": sum(len(d["asks"]) - 1 for d in found), "all": sum(len(d["asks"]) for d in found)}  # fmt: skip

    def told(t, end):
        """Has the hare a sure find at ``t``, is its best one confirmed, is any?"""
        starts = sorted(sure(hare.get(t, [])), key=lambda f: -f[2])
        best = bool(starts) and confirmed(t, starts[0], end, hare, b, grid, fps, size)
        some = best or any(confirmed(t, f, end, hare, b, grid, fps, size) for f in starts[1:])  # fmt: skip
        return bool(starts), best, some

    found = split(asks, b, halves, fps)
    judged = [d for d in found if d["answered"]]
    first = [(d, told(d["asks"][0], d["asks"][-1])) for d in judged]
    again = [told(t, d["asks"][-1]) for d in judged for t in d["asks"][1:]]
    ended = [d for d, (_, best, _) in first if best]
    saved = sum(len(d["asks"]) for d in ended)
    n = kinds(found)
    older = split(asks, b, halves, fps, first_written=True)
    names = ("the hare has a find of that score", "its best one is confirmed", "any of them is confirmed")  # fmt: skip
    return {
        "looks in the halves": looks,
        "asks": n,
        "asks for 1,000 looks": {k: round(1000 * v / looks, 1) for k, v in n.items()},
        "laptop hours for 90 minutes": {k: round(13_500 * v / looks * tile_s / 3600, 2) for k, v in n.items()},
        "droughts": lengths(found, fps),
        "the hare at the first ask of a drought": {
            "droughts judged": len(judged),
            "not judged": len(found) - len(judged),
            **{k: sum(r[i] for _, r in first) for i, k in enumerate(names)},
            "asks in the droughts its best one would have ended": saved,
            "laptop seconds of these asks": round(saved * tile_s),
            "laptop seconds of a hare look over the whole field at every first ask": round(len(found) * hare_s),
        },
        "the hare at the repeated asks": {
            "repeated asks judged": len(again),
            "not judged": n["repeated"] - len(again),
            **{k: sum(r[i] for r in again) for i, k in enumerate(names)},
        },
        "as first written": {"asks": kinds(older), "droughts": lengths(older, fps)},
    }  # fmt: skip


def by_cause(asked: dict[int, str], b: dict, halves, fps: float, least: float, tile_s: float) -> dict:  # fmt: skip
    """The asks of a way whose candidate the second finder checks: ``asked`` is ``{look: cause}``."""
    inside = {t: why for t, why in asked.items() if any(lo <= t < hi for lo, hi in halves)}  # fmt: skip
    looks = [t for t in b if t % EVERY == 0 and any(lo <= t < hi for lo, hi in halves)]
    empty = {t for t in looks if not sure(b[t], least)}
    hours = 13_500 / len(looks) * tile_s / 3600

    def row(asks):
        none = len(empty.intersection(asks))
        return {"asks": len(asks), "for 1,000 looks": round(1000 * len(asks) / len(looks), 1), "laptop hours for 90 minutes": round(len(asks) * hours, 2), "nothing to find": none}  # fmt: skip

    causes = {why: row([t for t in inside if inside[t] == why]) for why in sorted(set(inside.values()))}  # fmt: skip
    return {
        "looks in the halves": len(looks),
        f"of them without a find of {least:g} on the whole field": len(empty),
        "asks": causes | {"all": row(list(inside))},
        "droughts": lengths(split(inside, b, halves, fps, least=least), fps),
    }


def main(argv=None):
    from training.experiments.hare.clip_path import join, read_game  # noqa: PLC0415
    from training.experiments.hare.common import active_ranges  # noqa: PLC0415
    from training.experiments.hare.field_score import crops_of  # noqa: PLC0415
    from training.experiments.hare.path_score import ball_diameter  # noqa: PLC0415
    from training.experiments.hare.two_stage_finds import (  # noqa: PLC0415
        CROP_S,
        TILE_S,
        Grid,
        field_band_rect,
    )

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--asks", type=Path, nargs="+", required=True)
    ap.add_argument("--way", help="for --asks watched.json")
    ap.add_argument("--game-dir", type=Path, required=True)
    ap.add_argument("--field", type=Path, required=True)
    ap.add_argument("--b", type=Path, nargs="+", required=True)
    ap.add_argument("--hare", type=Path, nargs="+", required=True)
    ap.add_argument("--hare-margin", type=float, default=100)
    ap.add_argument("--answer", type=float, help="a find of this score answers an ask, for the ways with a checked candidate")  # fmt: skip
    ap.add_argument("--only", help="FIRST:LAST, one half")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    docs = [json.loads(p.read_bytes()) for p in a.asks]
    asks = {t for d in docs for t in (d[a.way] if a.way else d)["whole"]}
    if not asks:
        raise SystemExit("refused: no look over the whole field in these files")
    clip, _ = read_game(a.game_dir, with_marks=False)
    halves = active_ranges(json.loads((a.game_dir / "game.json").read_bytes()))
    if a.only:
        halves = [tuple(map(int, a.only.split(":")))]
    polygon = json.loads(a.field.read_bytes())["polygon"]
    grid = crops_of(clip["size"], CROP, np.asarray(polygon, np.float32), a.hare_margin)
    size = ball_diameter(polygon, tuple(clip["size"]))
    tile_s = TILE_S * len(Grid(field_band_rect(polygon, *clip["size"])))
    b = join(a.b)[0]
    if a.answer:
        asked = {int(t): why for d in docs for t, why in (d[a.way] if a.way else d)["asked"].items()}  # fmt: skip
        got = by_cause(asked, b, halves, clip["fps"], a.answer, tile_s)
    else:
        got = count(asks, b, join(a.hare)[0], halves, clip["fps"], grid, size, tile_s, CROP_S * len(grid))  # fmt: skip
    a.out.write_text(json.dumps(got, indent=1, allow_nan=False))
    print(json.dumps(got, indent=1))


if __name__ == "__main__":
    main()
