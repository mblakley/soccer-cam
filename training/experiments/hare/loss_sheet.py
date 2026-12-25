"""Pictures of the costliest stretches off the ball, to see why the ball was lost before changing anything.

Reads a list of ``loss_causes`` and draws the ``--count`` longest stretches of one cause (the costliest one, if ``--cause``
does not name another), a sheet each: ``PANELS`` looks from just before the stretch to just after it. In every picture:

- green: where the marks say the ball is;
- red: the position the path has;
- yellow, with its score: a find the chooser was given;
- grey, with its score: a find of 0.2 or more that was left out before choosing.

The sheets steer what is built next, so a held-out game is refused. They show players: keep them out of the
repository. Decodes the recording; runs no model.

Usage: python -m training.experiments.hare.loss_sheet --causes causes-hare.json --work DIR --marks FILE
           --finds FILE [FILE ...] --game-dir DIR --play FIRST:LAST,FIRST:LAST --stage DIR --out DIR
           [--cause "not seen"] [--count 5] --holdout training/holdouts/hare.json
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from training.data_prep.holdout_args import add_holdout_args
from training.experiments.hare.clip_path import join
from training.experiments.hare.common import load_hare_holdout, refuse_role
from training.experiments.hare.field_score import staged_frames
from training.experiments.hare.loss_causes import SCHEMA
from training.experiments.hare.lost_ball import SEEN, read_way

PANELS, COLUMNS = 6, 2
WIDE, HIGH, HEAD = (
    960,
    400,
    26,
)  # px of one picture on the sheet, and of the line above it
LEAST, ROOM = (
    1200,
    500,
)  # source px: the narrowest view, and the space beside the ball and the path
GREEN, RED, YELLOW, GREY = (60, 230, 60), (50, 50, 255), (0, 235, 255), (190, 190, 190)


def chosen(doc, cause, count) -> list[dict]:
    """The ``count`` longest stretches of ``cause``, or of the cause that costs most."""
    names = [c["what"] for c in doc["by_cause"]]
    if not names:
        raise SystemExit("refused: the list has no stretch")
    if cause and cause not in names:
        raise SystemExit(f"refused: no stretch is {cause!r}; there are {names}")
    return [r for r in doc["stretches"] if r["cause"] == (cause or names[0])][:count]


def looks_of(stretch, looks, fps) -> list[int]:
    """Up to ``PANELS`` looks, evenly from the last one before the stretch to the first one after it."""
    looks = np.asarray(looks)
    first, last = stretch["first"], stretch["first"] + round(stretch["seconds"] * fps)
    before, after = looks[looks < first][-1:], looks[looks >= last][:1]
    inside = looks[(looks >= first) & (looks < last)]
    every = np.concatenate([before, inside, after])
    at = np.linspace(0, len(every) - 1, min(PANELS, len(every)))
    return [int(every[i]) for i in np.unique(at.round().astype(int))]


def view(points, size) -> tuple[int, int, int, int]:
    """``(x, y, width, height)`` in the recording that holds all ``points``, in the shape of a picture."""
    points = np.asarray(points, float)
    low, high = points.min(0), points.max(0)
    wide = max(LEAST, *(high - low + ROOM) * [1, WIDE / HIGH])
    wide = min(wide, size[0], size[1] * WIDE / HIGH)
    shape = np.array([wide, wide * HIGH / WIDE])
    corner = np.clip((low + high) / 2 - shape / 2, 0, np.array(size) - shape)
    x, y, w, h = (int(v) for v in (*corner, *shape))
    return x, y, w, h


def picture(image, marks, box) -> np.ndarray:
    """The part ``box`` of ``image`` with ``[(xy, colour, radius, text)]`` drawn on it."""
    x, y, w, h = box
    out = cv2.resize(image[y : y + h, x : x + w], (WIDE, HIGH), interpolation=cv2.INTER_AREA)  # fmt: skip
    for xy, colour, radius, text in marks:
        at = int((xy[0] - x) * WIDE / w), int((xy[1] - y) * HIGH / h)
        cv2.circle(out, at, radius, colour, 2)
        if text:
            cv2.putText(out, text, (at[0] + radius + 2, at[1] - 4), 0, 0.45, colour, 1)
    return out


def drawn(t, way, found) -> tuple[list, list]:
    """What to draw at look ``t``, and the points that must be in view."""
    given = way["given"].get(t, [])
    marks = [
        (f[:2], GREY, 9, f"{f[2]:.2f}")
        for f in found.get(t, ())
        if f[2] >= SEEN and f[:2] not in [g[:2] for g in given]
    ]
    marks += [(f[:2], YELLOW, 9, f"{f[2]:.2f}") for f in given if f[2] >= SEEN]
    must = []
    for at, colour, radius in ((way["filled"][t], RED, 15), (way["known"][t], GREEN, 21)):  # fmt: skip
        if np.isfinite(at[0]):
            marks.append((at, colour, radius, ""))
            must.append(at)
    return marks, must


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--causes", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--marks", type=Path, required=True)
    ap.add_argument("--finds", type=Path, nargs="+", required=True)
    ap.add_argument("--game-dir", type=Path, required=True)
    ap.add_argument("--play", required=True, help="first:last frames of each half")
    ap.add_argument("--stage", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cause")
    ap.add_argument("--count", type=int, default=5)
    add_holdout_args(ap)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    holdout = load_hare_holdout(a)
    gj = json.loads((a.game_dir / "game.json").read_bytes())
    refuse_role(gj["game_id"], "train", holdout.games)
    doc = json.loads(a.causes.read_bytes())
    if doc.get("schema") != SCHEMA:
        raise SystemExit(f"refused: {a.causes} is not a list of causes")
    play = [tuple(map(int, p.split(":"))) for p in a.play.split(",")]
    way = read_way(a.work, a.marks, play)
    found = join(a.finds)[0]
    stretches = chosen(doc, a.cause, a.count)
    shown = [looks_of(s, way["looks"], way["fps"]) for s in stretches]
    a.stage.mkdir(parents=True, exist_ok=True)
    a.out.mkdir(parents=True)
    pictures: dict[int, np.ndarray] = {}
    segments = sorted(gj["segments"], key=lambda s: int(s["global_offset"]))
    rotation = int(gj.get("video_rotation", 0) or 0)
    wanted = {t for looks in shown for t in looks}
    for t, image in staged_frames(a.game_dir, segments, wanted, rotation, a.stage):
        marks, must = drawn(t, way, found)
        centre = [np.array(way["size"]) / 2]
        pictures[t] = picture(image, marks, view(must or centre, way["size"]))
    if wanted - pictures.keys():
        raise SystemExit("refused: some frames could not be decoded")
    for n, (s, looks) in enumerate(zip(stretches, shown, strict=True), 1):
        rows = -(-len(looks) // COLUMNS)
        sheet = np.zeros((rows * (HIGH + HEAD), COLUMNS * WIDE, 3), np.uint8)
        for i, t in enumerate(looks):
            row, col = divmod(i, COLUMNS)
            top, left = row * (HIGH + HEAD) + HEAD, col * WIDE
            sheet[top : top + HIGH, left : left + WIDE] = pictures[t]
            text = f"{s['cause']} / {s['instead']}, {s['seconds']:.1f} s; {t}: {(t - s['first']) / way['fps']:+.1f} s, {way['state'].get(t, 'not judged')}"
            cv2.putText(sheet, text, (left + 6, top - 8), 0, 0.5, (255, 255, 255), 1)
        path = a.out / f"loss-{n}-{s['first']}.jpg"
        if not cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88]):
            raise SystemExit(f"refused: {path} could not be written")
        print(f"{path.name}: {s['cause']} / {s['instead']}, {s['seconds']:.1f} s, looks {looks}")  # fmt: skip


if __name__ == "__main__":
    main()
