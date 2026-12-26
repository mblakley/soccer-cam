"""Pictures of the marks where the finder had nothing, to see what the ball looks like there.

Reads ``marks.csv`` of ``mark_finds`` and takes the marks of one game that were briefly outside, where the finder had no find and the path
``--of`` was not right. A sheet each: the marked place on five frames ``STEP`` apart, ``CLOSE`` source px wide and enlarged, with short lines at the
edges that point at it, and once ``AROUND`` px wide with a ring. Nothing on it says what anybody or any model thought.

The sheets only describe; nothing is trained on them. They show players: keep them out of the repository. Held-out games are refused. Decodes the
recording; runs no model.

Usage: python -m training.experiments.hare.mark_sheet --marks marks.csv --called NAME --of release-beside --game-dir DIR --stage DIR --out DIR
           --holdout training/holdouts/hare.json
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from training.data_prep.holdout_args import add_holdout_args
from training.experiments.hare.common import load_hare_holdout, refuse_role
from training.experiments.hare.field_score import staged_frames

STEP, SHOWN = 4, (-2, -1, 0, 1, 2)
CLOSE, AROUND, BIG = 160, 1280, 480


def wanted(rows: list[dict], called: str, of: str) -> list[dict]:
    return [r for r in rows if r["game"] == called and r["where"] == "briefly outside" and r["rank"] == "" and r[f"{of}_state"] != "right"]  # fmt: skip


def cut(image: np.ndarray, xy, side: int, big: int) -> np.ndarray:
    """``side`` source px around ``xy``, black beyond the picture, enlarged or shrunk to ``big``."""
    half = side // 2
    room = cv2.copyMakeBorder(image, half, half, half, half, cv2.BORDER_CONSTANT)
    x, y = round(xy[0]), round(xy[1])
    how = cv2.INTER_CUBIC if big > side else cv2.INTER_AREA
    return cv2.resize(room[y : y + side, x : x + side], (big, big), interpolation=how)


def pointed(view: np.ndarray) -> np.ndarray:
    n = len(view)
    m, e = n // 2, n // 10
    for a, b in (((m, 0), (m, e)), ((m, n - e), (m, n)), ((0, m), (e, m)), ((n - e, m), (n, m))):  # fmt: skip
        cv2.line(view, a, b, (0, 255, 255), 2)
    return view


def sheet(frames: list[np.ndarray], xy) -> np.ndarray:
    views = [pointed(cut(f, xy, CLOSE, BIG)) for f in frames]
    wide = cut(frames[len(frames) // 2], xy, AROUND, BIG)
    cv2.circle(wide, (BIG // 2, BIG // 2), 22, (0, 255, 255), 2)
    return np.vstack([np.hstack(views[:3]), np.hstack([*views[3:], wide])])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--marks", type=Path, required=True)
    ap.add_argument("--called", required=True, help="the game's name in --marks")
    ap.add_argument("--of", required=True)
    ap.add_argument("--game-dir", type=Path, required=True)
    ap.add_argument("--stage", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    add_holdout_args(ap)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    holdout = load_hare_holdout(a)
    gj = json.loads((a.game_dir / "game.json").read_bytes())
    refuse_role(gj["game_id"], "train", holdout.games)
    with a.marks.open(newline="", encoding="utf-8") as f:
        marks = wanted(list(csv.DictReader(f)), a.called, a.of)
    if not marks:
        raise SystemExit("refused: no such mark in this game")
    want = {int(m["frame"]) + STEP * k: [] for m in marks for k in SHOWN}
    segments = sorted(gj["segments"], key=lambda s: int(s["global_offset"]))
    rotation = int(gj.get("video_rotation", 0) or 0)
    a.stage.mkdir(parents=True, exist_ok=True)
    pictures: dict[tuple, np.ndarray] = {}
    room = (AROUND // 2) + 2
    for t, image in staged_frames(a.game_dir, segments, set(want), rotation, a.stage):
        want.pop(t)
        for m in marks:
            if abs(t - int(m["frame"])) > STEP * max(SHOWN):
                continue
            # the part a sheet needs, so that no whole picture stays in memory
            padded = cv2.copyMakeBorder(image, room, room, room, room, cv2.BORDER_CONSTANT)  # fmt: skip
            x, y = round(float(m["ball_x"])), round(float(m["ball_y"]))
            pictures[m["frame"], t] = padded[y : y + 2 * room, x : x + 2 * room].copy()
    if want:
        raise SystemExit(f"refused: {len(want)} frames could not be decoded")
    a.out.mkdir(parents=True)
    for m in marks:
        frames = [pictures[m["frame"], int(m["frame"]) + STEP * k] for k in SHOWN]
        path = a.out / f"{a.called}-{m['frame']}.jpg"
        if not cv2.imwrite(str(path), sheet(frames, (room, room)), [cv2.IMWRITE_JPEG_QUALITY, 92]):  # fmt: skip
            raise SystemExit(f"refused: {path} could not be written")
        print(f"{path.name}: {m['at_s']} s, x {m['ball_x']} y {m['ball_y']}, {m.get('zone', '')}")  # fmt: skip


if __name__ == "__main__":
    main()
