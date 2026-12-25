"""Score a finished film against human marks: is the ball in the picture, and why not?

Works on the folder a film run leaves behind (``film_cpu``) and the game's own folder. For every
marked frame inside the halves, the view the film showed is rebuilt from the saved camera path and
stabilization, and the marked ball is inside it or not. ``--check`` of those views are compared with
the pictures of the film, so a wrong frame number or camera file cannot pass.

Which marks count (owner's rule, DECISIONS 2026-12-24): the ball on the field (inside the outline in
``game.json``; the film found its own, which only rebuilds its view), and a ball drawn outside it that is
still in play (a high ball is drawn above the far line) or being put back into play. How long it was out
does not matter. A person says which marks those are: ``--returns FILE`` with
``{"<global frame>": true or false}``. An off-field mark without an answer is
``unsure``, and the headline ``counted`` takes those at their worst: out of the picture they count, in it
they do not.

Each miss has a cause. ``wrong_object``: the film had a ball position at least 10 degrees from the
real ball, and the camera points nearer to that position than to the ball. ``no_position``: it had
none, or only a guess between two finds. ``camera``: anything else. Recovery time needs marks close
together: give the report to ``film_review``.

A film of one camera segment is scored with ``--segment NAME``: frames then count from that segment's
start, except in ``--returns``, which always uses the whole game's count. The segment in the game's
folder must be the very file that was filmed.

Reads marks to score only. Usage: python -m training.experiments.hare.film_score --work RUN_DIR
       --game-dir DIR --out FILE [--segment NAME] [--set NAME] [--returns FILE] --require-clean
"""

import argparse
import hashlib
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from training.cli.cohort_measure import RenderedView, output_border
from training.data_prep.game_sidecars import label_verdicts, seg_offsets
from training.data_prep.segment_decode import iter_frames_from_clip
from training.experiments.hare import run_version
from training.experiments.hare.common import (
    active_ranges,
    keep_active,
    verdict_tuples,
    without_doubtful,
)
from training.experiments.hare.field_score import edge_px
from video_grouper.inference.experiment_framer import angle_distance, track_angles
from video_grouper.pipeline.steps.render import _command_for, config_for_camera_path
from video_grouper.pipeline.steps.render_motion import RenderMotion

SCHEMA = "hare_film_score/1"
GROSS_DEG = 10.0
MAX_DIFF = 12.0  # mean 8-bit difference between the rebuilt and the filmed picture


class Steadied:
    """The saved stabilization by frame number; its clock is checked against the film's source."""

    def __init__(self, motion: RenderMotion):
        self.safe_inset, self.frames = motion.safe_inset, motion.frames

    def sampling_for(self, frame: int):
        return self.frames[frame].sampling_affine


def read(path) -> dict:
    return json.loads(Path(path).read_bytes())


def places(rows: list[dict], polygon, answers: dict) -> None:
    """Set ``place`` on every ball mark: field, returning, off or unsure."""
    for row in rows:
        if row["state"] != "ball":
            continue
        row["edge_px"] = edge_px(polygon, row["source_xy"])
        if row["edge_px"] >= 0:
            row["place"] = "field"
        elif row["frame"] in answers:
            row["place"] = "returning" if answers[row["frame"]] else "off"
        else:
            row["place"] = "unsure"


def cause(row, size) -> str:
    claim = row["final"]
    if claim is None or claim[2] == "interp":
        return "no_position"
    if row["final_error_deg"] < GROSS_DEG:
        return "camera"
    aim, found, ball = track_angles(
        [row["camera"][:2], claim[:2], row["source_xy"]], *size
    )
    to_found, to_ball = angle_distance([aim], [found, ball], True)[0]
    return "wrong_object" if to_found < to_ball else "camera"


def share(rows) -> dict:
    hits = sum(r["in_frame"] for r in rows)
    return {
        "marks": len(rows),
        "in_picture": hits,
        "share": hits / len(rows) if rows else None,
    }


def summarize(rows) -> dict:
    ball = [r for r in rows if r["state"] == "ball"]
    by_place = {
        p: [r for r in ball if r["place"] == p]
        for p in ("field", "returning", "off", "unsure")
    }
    counted = by_place["field"] + by_place["returning"]
    counted += [r for r in by_place["unsure"] if not r["in_frame"]]
    return {
        "counted": share(counted),
        "all": share(ball),
        **{p: share(v) for p, v in by_place.items()},
        "states": dict(Counter(r["state"] for r in rows)),
        "misses": dict(Counter(r["cause"] for r in counted if not r["in_frame"])),
        "wrong_position": sum(r.get("final_error_deg", 0) >= GROSS_DEG for r in ball),
    }


def load_marks(game_dir, gj, only=None) -> list[dict]:
    """Every human-judged frame of the halves, in order, on the whole game's frame count."""
    offs, ranges = seg_offsets(gj["segments"]), active_ranges(gj)
    judged = verdict_tuples(label_verdicts(Path(game_dir) / "ball_labels.jsonl"))
    judged = without_doubtful(judged, gj.get("game_id"), offs)
    rows = []
    for (seg, f), (action, xy, row) in keep_active(judged, offs, ranges).items():
        if only and row.get("set") != only:
            continue
        t = offs[seg] + f
        half = next(i for i, (a, b) in enumerate(ranges, 1) if a <= t < b)
        rows.append(
            {
                "frame": t,
                "half": f"h{half}",
                "state": action,
                "source_xy": list(xy) if xy else None,
            }
        )
    if not any(r["state"] == "ball" for r in rows):
        raise SystemExit("refused: no ball marks inside the halves")
    return sorted(rows, key=lambda r: r["frame"])


def cut(rows: list[dict], first: int, count: int) -> list[dict]:
    """The rows of ``count`` frames from global frame ``first``, counted from there."""
    kept = [
        r | {"frame": r["frame"] - first}
        for r in rows
        if 0 <= r["frame"] - first < count
    ]
    if not any(r["state"] == "ball" for r in kept):
        raise SystemExit("refused: no ball marks in this segment")
    return kept


def pick_segment(game_dir, gj, name: str) -> tuple[int, dict]:
    """``(first global frame, the game cut down to this segment)``."""
    found = [s for s in gj["segments"] if s["seg"] == name]
    if len(found) != 1:
        raise SystemExit(f"refused: the game has no segment {name}")
    only = gj | {"segments": found}
    with open(Path(game_dir) / f"{name}.mp4", "rb") as video:
        only["filmed_sha256"] = hashlib.file_digest(video, "sha256").hexdigest()
    return seg_offsets(gj["segments"])[name], only


def compare_pictures(work, rows, view, count) -> list[dict]:
    """Rebuild evenly spread marked frames from the source and compare them with the film."""
    picks = {rows[i]["frame"] for i in np.linspace(0, len(rows) - 1, count, dtype=int)}
    wanted = {t: t for t in sorted(picks)}
    camera = {r["frame"]: r["camera"] for r in rows}
    out = []
    pairs = zip(
        iter_frames_from_clip(work / "input.mp4", wanted, 0),
        iter_frames_from_clip(work / "render.mp4", wanted, 0),
        strict=True,
    )
    for (t, source), (same, film) in pairs:
        if t != same:
            raise SystemExit("refused: film and source frames are out of step")
        _, _, mx, my = view.maps(camera[t], t)
        mine = cv2.remap(source, mx[::6, ::6], my[::6, ::6], cv2.INTER_LINEAR)
        diff = float(cv2.absdiff(mine, film[::6, ::6]).mean())
        if not diff <= MAX_DIFF:
            raise SystemExit(
                f"refused: at frame {t} the film does not show the rebuilt view ({diff:.1f})"
            )
        out.append({"frame": t, "diff": diff})
    if len(out) != len(wanted):
        raise SystemExit("refused: some checked frames could not be read")
    return out


def load_run(work: Path, gj: dict):
    """The film's saved records, refused unless they belong to this game and to each other."""
    receipt, cam = read(work / "cpu-receipt.json"), read(work / "camera_path.json")
    motion = RenderMotion.model_validate(read(work / "render-motion.json"))
    size = (receipt["source_width"], receipt["source_height"])
    used = np.asarray(read(work / "field_polygon.json")["polygon"], np.float32)
    counts = {
        sum(int(s["frames"]) for s in gj["segments"]),
        receipt["frame_count"],
        len(motion.frames),
        len(cam["frames"]),
    }
    stitch = read(work / "render-stitch-receipt.json")
    checks = {
        "rotated games are not supported": not gj.get("video_rotation"),
        "the film and the game have different frame counts": len(counts) == 1,
        "the stabilization is of another video": motion.input_sha256
        == receipt["source_sha256"],
        "the film is of another segment": gj.get(
            "filmed_sha256", receipt["source_sha256"]
        )
        == receipt["source_sha256"],
        "picture sizes differ": size
        == tuple(motion.source_size)
        == (cam["src_w"], cam["src_h"]),
        "the camera path does not start with the video": cam["g_start"] == 0,
        "a stitch-corrected film needs its own source map": stitch.get("applied_frames")
        == 0,
    }
    for why, ok in checks.items():
        if not ok:
            raise SystemExit(f"refused: {why}")
    return receipt, cam, motion, size, used.reshape(-1, 2)


def score(
    work,
    game_dir,
    *,
    only=None,
    segment=None,
    answers=None,
    check=12,
) -> dict:
    work, gj = Path(work), read(Path(game_dir) / "game.json")
    rows, answers = load_marks(game_dir, gj, only), answers or {}
    if segment:
        first, gj = pick_segment(game_dir, gj, segment)
        rows = cut(rows, first, int(gj["segments"][0]["frames"]))
        answers = {t - first: v for t, v in answers.items()}
    receipt, cam, motion, size, used = load_run(work, gj)
    polygon = np.asarray(gj["field_polygon"], np.float32).reshape(-1, 2)
    view = RenderedView(used, *size, motion=Steadied(motion))
    view.cfg = config_for_camera_path(view.cfg, cam)
    tick, start = Fraction(*motion.time_base), motion.frames[0].pts
    track = read(work / "hare-track-evidence.json")
    for row in rows:
        t = row["frame"]
        row["time_s"] = float((motion.frames[t].pts - start) * tick)
        row["camera"] = _command_for(cam["frames"], 0, t)
        for key in ("forward", "final"):
            row[key] = track[key].get(str(t))
            if row[key] and row["state"] == "ball":
                mark, found = track_angles([row["source_xy"], row[key][:2]], *size)
                error = angle_distance([mark], [found], True)[0, 0]
                row[f"{key}_error_deg"] = float(error)
        if row["state"] != "ball":
            continue
        _, _, mx, my = view.maps(row["camera"], t)
        border = output_border(mx, my).reshape(-1, 1, 2)
        row["edge_source_px"] = edge_px(border, row["source_xy"])
        row["in_frame"] = row["edge_source_px"] >= 0
        if not row["in_frame"]:
            row["cause"] = cause(row, size)
    places(rows, polygon, answers)
    halves = dict.fromkeys(r["half"] for r in rows)
    return {
        "game_id": gj["game_id"],
        "segment": segment,
        "outline_source": gj.get("field_polygon_source"),
        "summary": {
            "source_sha256": receipt["source_sha256"],
            "output_sha256": receipt["output_sha256"],
            "hours_per_90min": 1.5
            * receipt["processing_seconds"]
            / receipt["source_seconds"],
            **summarize(rows),
            "halves": {
                h: summarize([r for r in rows if r["half"] == h]) for h in halves
            },
        },
        "pictures": compare_pictures(work, rows, view, check) if check else [],
        "samples": rows,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--game-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--segment", help="the film shows only this camera segment")
    ap.add_argument("--set", help="only marks of this label set")
    ap.add_argument("--returns", type=Path)
    ap.add_argument("--check", type=int, default=12)
    ap.add_argument("--require-clean", action="store_true")
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    version = run_version.capture(a)
    answers = {int(k): v for k, v in read(a.returns).items()} if a.returns else {}
    if not all(type(v) is bool for v in answers.values()):
        raise SystemExit("refused: --returns needs true or false for each frame")
    result = score(
        a.work,
        a.game_dir,
        only=a.set,
        segment=a.segment,
        answers=answers,
        check=a.check,
    )
    if a.require_clean:
        run_version.check_unchanged(version)
    rule = {"set": a.set, "returns": len(answers)}
    doc = {"schema": SCHEMA, "version": version, "rule": rule, **result}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(doc, indent=1, allow_nan=False))
    print(json.dumps(result["summary"], indent=1))


if __name__ == "__main__":
    main()
