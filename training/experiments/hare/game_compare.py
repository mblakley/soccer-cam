"""One table for a whole game: whose ball position is right more often, and is the ball in the picture?

Reads what ``run_game_test.ps1`` left behind, and runs no model. A position is the joined path of
``path_score`` with gaps of up to 1 s filled in. The reference detector is counted twice, by its best
find at the marked frame and by the same path chooser fed with all its finds; the better of the two is the one
to reach. The rules (EXPERIMENTS, "the hare's finds in the shared path chooser"):

- ``detector_b``: within 5 degrees in at least 95% as many marks as Detector B's path, and 10 degrees or more
  off in no more marks than it;
- ``reference``: within 5 degrees in at least as many marks as the better of the reference's two counts;
- ``picture``: the ball is in the hare film's picture in at least 90% of the marks.

Usage: python -m training.experiments.hare.game_compare --game-dir DIR --out-dirs OUT --view VIEW.json
       --reference autocam_detections.jsonl --out FILE --require-clean
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from training.experiments.hare import run_version
from training.experiments.hare.clip_path import reference_finds
from training.experiments.hare.path_score import GROSS_DEG, ROUGH_DEG, fill
from video_grouper.inference.experiment_framer import angle_distance, track_angles

SCHEMA = "hare_game_compare/1"
FILL_S, CLOSE_PX = 1.0, 30.0
FINDERS = ("hare", "b", "reference")


def count(positions: dict, marks: dict, size) -> dict:
    """How many marks a position is right for, by angle and closely, and how many it is far off."""
    out = {"marks": len(marks), "none": 0, "rough": 0, "gross": 0, "close": 0}
    for t, ball in marks.items():
        p = positions.get(t)
        if p is None:
            out["none"] += 1
            continue
        a, b = track_angles([p, ball], *size)
        off = float(angle_distance([a], [b], True)[0, 0])
        out["rough"] += off <= ROUGH_DEG
        out["gross"] += off >= GROSS_DEG
        out["close"] += math.dist(p, ball) <= CLOSE_PX
    return out


def path_positions(work: Path, marks) -> tuple[dict, tuple]:
    """``{marked frame: (x, y)}`` of the joined path, and the size of the recording."""
    receipt = json.loads((work / "cpu-receipt.json").read_bytes())
    used = [s for s in json.loads((work / "sightings.json").read_bytes()) if s["used"]]
    n = receipt["frame_count"]
    xy = np.asarray([s["xy"] for s in used], np.float64).reshape(-1, 2)
    limit = round(FILL_S * n / receipt["source_seconds"])
    path = fill([s["frame"] for s in used], xy, n, limit)
    at = {t: tuple(path[t]) for t in marks if np.isfinite(path[t, 0])}
    return at, (receipt["source_width"], receipt["source_height"])


def verdicts(counts: dict, in_picture: int) -> dict:
    """Each rule with what it needed and what it got."""
    hare, b, n = counts["hare"], counts["b"], counts["hare"]["marks"]
    need = b["rough"] - math.floor(0.05 * n)
    best = max(counts["reference"]["rough"], counts["reference_best_find"]["rough"])
    shown = math.ceil(0.9 * n)
    return {
        "detector_b": {
            "needed": [need, b["gross"]],
            "got": [hare["rough"], hare["gross"]],
            "pass": hare["rough"] >= need and hare["gross"] <= b["gross"],
        },
        "reference": {
            "needed": best,
            "got": hare["rough"],
            "pass": hare["rough"] >= best,
        },
        "picture": {"needed": shown, "got": in_picture, "pass": in_picture >= shown},
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--game-dir", type=Path, required=True)
    ap.add_argument("--out-dirs", type=Path, required=True, help="holds hare, b, ...")
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--view", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--require-clean", action="store_true")
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    version = run_version.capture(a)
    marked = {
        f: json.loads((a.out_dirs / f / "marks.json").read_bytes())["samples"]
        for f in FINDERS
    }
    if any(marked[f] != marked["hare"] for f in FINDERS):
        raise SystemExit("refused: the paths were made with different marks")
    marks = {
        m["frame"]: m["source_xy"]
        for m in marked["hare"]
        if m["state"] == "ball" and m.get("source_xy")
    }
    view = json.loads(a.view.read_bytes())["paths"]
    if len(view) != 1 or view[0]["work"] != "hare" or view[0]["marks"] != len(marks):
        raise SystemExit("refused: --view is not of the hare's path on these marks")
    counts, size = {}, None
    for f in FINDERS:
        at, size = path_positions(a.out_dirs / f, marks)
        counts[f] = count(at, marks, size)
    finds = reference_finds(a.reference, a.game_dir, marks)
    best = {t: tuple(rows[0][:2]) for t, rows in finds.items() if rows}
    counts["reference_best_find"] = count(best, marks, size)
    if a.require_clean:
        run_version.check_unchanged(version)
    rules = verdicts(counts, view[0]["in_picture"])
    doc = {"schema": SCHEMA, "version": version, "counts": counts, "rules": rules}
    a.out.write_text(json.dumps(doc, indent=1))
    print(json.dumps({"counts": counts, "rules": rules}, indent=1))


if __name__ == "__main__":
    main()
