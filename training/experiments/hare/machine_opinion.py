"""What the machines make of the pictures a person was asked about, and how far that is worth anything.

A machine place is where a Detector B find (0.2 or more) and a saved find of a reference model lie within 60 px of
each other; with several such pairs, the one whose Detector B score is higher, at Detector B's position. The first
step sets it, and each model's best find alone, against the pictures a person has answered. The second writes the
machine places of the other pictures into a file of their own, marked as not human, and with ``--hint`` into the
set as the labeler's suggestion. No answer is ever written.

    python -m training.experiments.hare.machine_opinion --set-dir SET --game-dir DIR --b-model B.onnx --out NEW.json
    python -m training.experiments.hare.machine_opinion --set-dir SET --hint OUT.json
"""

import argparse
import json
import math
from pathlib import Path

from training.data_prep.game_sidecars import read_set_answers
from training.experiments.hare.scoreboard import widths_at

NEAR_PX, FLOOR, WIDTHS = 60.0, 0.2, 3.0
PLACED = ("ball", "obscured")  # the answers that say where the ball is
SOURCE = "Detector B and a reference model agreeing"


def machine_place(ours: list, theirs: list, near: float = NEAR_PX):
    """``(x, y, our score, their score)`` or None. A find is ``(x, y, score)``."""
    for x, y, score in sorted(ours, key=lambda f: -f[2]):
        close = [f[2] for f in theirs if math.hypot(f[0] - x, f[1] - y) <= near]
        if close:
            return x, y, score, max(close)
    return None


def best(finds: list):
    return max(finds, key=lambda f: f[2], default=None)


def counts(answers: dict, places: dict, widths: dict) -> dict:
    """Of the answered pictures: where the person gave a position, the place is near it, elsewhere or missing; where
    they gave none, whether there is a place anyway."""
    got = {"near": 0, "elsewhere": 0, "none": 0, "no size": 0}
    got |= {"not_visible": [0, 0], "out_of_play": [0, 0]}
    for t, a in answers.items():
        p = places.get(t)
        if a["action"] in PLACED:
            if p is None:
                got["none"] += 1
            elif not math.isfinite(widths[t]):
                got["no size"] += 1
            else:
                far = math.hypot(p[0] - a["x"], p[1] - a["y"])
                got["near" if far <= WIDTHS * widths[t] else "elsewhere"] += 1
        elif a["action"] in got:
            got[a["action"]][0] += p is not None
            got[a["action"]][1] += 1
    return got


def answered(set_dir: Path) -> dict:
    path = set_dir / "labels.json"
    # every answer, whoever gave it: a picture that has one is not hinted again
    rows = read_set_answers(path, sources=None) if path.is_file() else []
    return {int(a["frame_idx"]): a for a in rows}


def reference(game_dir: Path, segments: list, frames: set) -> dict:
    """``{global frame: finds}`` of the saved reference finds at ``frames``."""
    offsets = {s["seg"]: int(s["global_offset"]) for s in segments}
    got: dict = {t: [] for t in frames}
    with (game_dir / "autocam_detections.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            t = offsets[r["seg"]] + int(r["f"])
            if t in got:
                got[t].append((r["x"], r["y"], r["conf"]))
    return got


def hint(set_dir: Path, opinion: Path) -> int:
    """Put the places of a written opinion into the set as suggestions, for pictures still unanswered."""
    said = {r["frame_idx"]: r for r in json.loads(opinion.read_bytes())["frames"]}
    path = set_dir / "manifest.json"
    manifest = json.loads(path.read_bytes())
    if manifest["set"] != json.loads(opinion.read_bytes())["set"]:
        raise SystemExit("refused: the opinion is of another set")
    before = set_dir / "manifest.before-hints.json"
    if not before.exists():
        before.write_bytes(path.read_bytes())
    done, put = answered(set_dir), 0
    for e in manifest["frames"]:
        r = said.get(e["frame_idx"])
        if r and r["x"] is not None and e["frame_idx"] not in done:
            e |= {"hint_x": r["x"], "hint_y": r["y"], "seeded": True}
            put += 1
    manifest["hint_source"] = SOURCE
    part = set_dir / "manifest.partial.json"
    part.write_text(json.dumps(manifest), encoding="utf-8")
    part.replace(path)
    return put


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--set-dir", type=Path, required=True)
    ap.add_argument("--game-dir", type=Path)
    ap.add_argument("--b-model", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--hint", type=Path, help="a written opinion to put into the set")
    a = ap.parse_args(argv)
    if a.hint:
        print(f"{hint(a.set_dir, a.hint)} pictures of {a.set_dir.name} have a suggestion")  # fmt: skip
        return

    from training.data_prep.segment_decode import (  # noqa: PLC0415
        iter_frames_from_segments,
    )
    from video_grouper.inference.ball_detector import (  # noqa: PLC0415
        DetectorConfig,
        DetectorFrame,
        create_session,
    )
    from video_grouper.inference.detr_detector import DetrBoxDetector  # noqa: PLC0415

    if a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    manifest = json.loads((a.set_dir / "manifest.json").read_bytes())
    gj = json.loads((a.game_dir / "game.json").read_bytes())
    segments = sorted(gj["segments"], key=lambda s: int(s["global_offset"]))
    rotation = int(gj.get("video_rotation", 0) or 0)
    frames = {int(e["frame_idx"]) for e in manifest["frames"]}
    theirs = reference(a.game_dir, segments, frames)
    session = create_session(a.b_model)
    detector, ours = None, {}
    for t, image in iter_frames_from_segments(a.game_dir, segments, frames, rotation, hwaccel=False):  # fmt: skip
        if detector is None:
            height, width = image.shape[:2]
            detector = DetrBoxDetector(session, DetectorConfig(gj["field_polygon"], width, height, stride=1, video_rotation=rotation))  # fmt: skip
        rows = detector.detect(DetectorFrame(image, t, 0.0))
        ours[t] = [(float(r[0]), float(r[1]), float(r[2])) for r in rows if r[2] >= FLOOR]  # fmt: skip
        if len(ours) % 50 == 0:
            print(f"{len(ours)}/{len(frames)}", flush=True)
    detector.close()
    if set(ours) != frames:
        raise SystemExit(f"refused: {len(frames - set(ours))} pictures could not be read")  # fmt: skip

    places = {t: machine_place(ours[t], theirs[t]) for t in frames}
    done = {t: r for t, r in answered(a.set_dir).items() if t in frames}
    table = None
    if done:
        at = [t for t in done if done[t]["action"] in PLACED]
        wide = widths_at([(done[t]["x"], done[t]["y"]) for t in at], gj["field_polygon"], (manifest["src_w"], manifest["src_h"]))  # fmt: skip
        widths = dict(zip(at, map(float, wide), strict=True))
        ways = {
            "machine place": places,
            "Detector B's best alone": {t: best(ours[t]) for t in frames},
            "reference model's best alone": {t: best(theirs[t]) for t in frames},
        }
        table = {name: counts(done, p, widths) for name, p in ways.items()}
    rows = []
    for t in sorted(frames - set(done)):
        p, b, r = places[t], best(ours[t]), best(theirs[t])
        rows.append({"frame_idx": t, "x": p and p[0], "y": p and p[1], "detector_b": p[2] if p else b and b[2], "reference": p[3] if p else r and r[2]})  # fmt: skip
    a.out.write_text(json.dumps({"set": manifest["set"], "note": "machine opinion, not human", "answered": len(done), "table": table, "frames": rows}))  # fmt: skip
    print(json.dumps({"answered": len(done), "asked": len(rows), "with a place": sum(r["x"] is not None for r in rows), "table": table}))  # fmt: skip


if __name__ == "__main__":
    main()
