"""Build a human labelling set for scoring player tracks and ball involvement.

Two kinds of question, both tied to detection boxes rather than to one tracking run,
so every later run is scored on the same answers:

``pair``  "Same player?" The end of one piece beside the start of a candidate
          continuation. Pairs are the joins the tracker weighed: each piece end's best
          and second-best candidates, hardest calls first.
``ball``  "Who has the ball?" A close-up around the measured ball, a frame either
          side, and letters on the people nearby.

The set is a folder: ``manifest.json``, ``images/`` and, once answered, ``labels.json``.
The training site serves it at ``player-label.html?set=NAME``.

    uv run --with torch --with torchvision python -m training.player_tracks.label_set \\
        --crops clip-crops.npz --numbers clip-numbers.json --fps 20 --clip clip.mp4 \\
        --offset 17860 --ball-track ball.json --output sets/flash-0321-a
"""

import argparse
import copy
import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from training.player_tracks.run import load_samples
from training.player_tracks.tracking import (
    BLOCKED,
    Settings,
    chained,
    join_candidates,
    join_cost,
    join_pieces,
)

CROP = (120, 240)  # width, height of one player crop on the page
BALL_VIEW = (900, 500)  # native pixels around the ball
LETTERS = "1234567890"  # keys on the page; letters are kept for the other answers


def box_key(frame, box):
    return [int(frame), round(float(box[0]), 1), round(float(box[1]), 1)]


def candidate_pairs(pieces, cfg, looks, limit):
    """``[(hardness, a, b)]``: each end's best and runner-up, each start's best."""
    cost = np.array(
        [
            [BLOCKED if a is b else join_cost(a, b, cfg, looks) for b in pieces]
            for a in pieces
        ]
    )
    chosen = {}
    for i in range(len(pieces)):
        order = [j for j in np.argsort(cost[i]) if cost[i, j] < 1.4]
        for rank, j in enumerate(order[:2]):
            others = [
                cost[i, k]
                for k in order
                if k != j and not chained(pieces[j], pieces[k])
            ]
            margin = (min(others) if others else 2.0) - cost[i, j]
            chosen[i, j] = min(chosen.get((i, j), 9.0), abs(margin) + 0.1 * rank)
    for j in range(len(pieces)):
        order = [i for i in np.argsort(cost[:, j]) if cost[i, j] < 1.4]
        if order:
            chosen.setdefault((order[0], j), 1.0)
    ranked = sorted(chosen.items(), key=lambda item: item[1])[:limit]
    return [(hard, pieces[i], pieces[j]) for (i, j), hard in ranked]


def crop(image, box, size=CROP, pad=0.15):
    x1, y1, x2, y2 = box[:4]
    h, w = y2 - y1, x2 - x1
    x1, x2 = x1 - pad * w, x2 + pad * w
    y1, y2 = y1 - pad * h, y2 + pad * h
    H, W = image.shape[:2]
    a, b = max(0, int(x1)), min(W, int(x2))
    c, d = max(0, int(y1)), min(H, int(y2))
    if b <= a or d <= c:
        return np.zeros((size[1], size[0], 3), np.uint8)
    return cv2.resize(image[c:d, a:b], size, interpolation=cv2.INTER_CUBIC)


def window(image, centre, size):
    """``(view, origin)``: a ``size`` window around ``centre``, kept inside the frame."""
    H, W = image.shape[:2]
    x0 = int(np.clip(centre[0] - size[0] / 2, 0, W - size[0]))
    y0 = int(np.clip(centre[1] - size[1] / 2, 0, H - size[1]))
    return image[y0 : y0 + size[1], x0 : x0 + size[0]].copy(), (x0, y0)


def strip(tiles, label):
    head = np.zeros((22, sum(t.shape[1] for t in tiles), 3), np.uint8)
    cv2.putText(head, label, (4, 16), 0, 0.5, (255, 255, 255), 1)
    return np.vstack([head, np.hstack(tiles)])


def mark_ball(view, frame, marks, candidates, anchor, origin):
    """Ring the ball: the ball track where it has this frame, else the strongest
    detector candidate near the question's ball (dashed), else nothing."""
    x0, y0 = origin
    if frame in marks:
        x, y = marks[frame]
        centre = (int(x - x0), int(y - y0))
        cv2.circle(view, centre, 20, (0, 0, 0), 5)
        cv2.circle(view, centre, 20, (0, 255, 255), 3)
        return
    near = [
        (score, xy)
        for xy, score in candidates.get(frame, [])
        if np.hypot(*(xy - np.asarray(anchor))) < 250
    ]
    if near:
        _, (x, y) = max(near, key=lambda item: item[0])
        centre = (int(x - x0), int(y - y0))
        for start in range(0, 360, 40):
            cv2.ellipse(view, centre, (20, 20), 0, start, start + 20, (0, 255, 255), 3)


def main():
    from training.data_prep.segment_decode import iter_frames_from_clip
    from training.player_tracks.looks import Looks

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crops", type=Path, required=True)
    parser.add_argument("--numbers", type=Path)
    parser.add_argument("--fps", type=float, required=True)
    parser.add_argument("--clip", type=Path, required=True)
    parser.add_argument("--offset", type=int, required=True)
    parser.add_argument("--rotation", type=int, default=0)
    parser.add_argument("--ball-track", type=Path, help="native ball_xy per frame")
    parser.add_argument(
        "--ball-step", type=int, default=12, help="frames between ball questions"
    )
    parser.add_argument(
        "--ball-rows",
        type=Path,
        help="detector rows; their ball candidates mark frames the track skips",
    )
    parser.add_argument("--pairs", type=int, default=70)
    parser.add_argument("--title", default="")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"{args.output} exists; sets are never overwritten")

    cfg = Settings()
    samples, header, _ = load_samples(args.crops, args.fps, args.numbers)
    data = np.load(args.crops)
    looks = Looks(data["rows"], data["crops"])
    looks.load(args.crops.with_suffix(".looks.npz"))
    pieces = join_candidates(samples, header["polygon"], cfg)
    looks.prepare(pieces)
    pairs = candidate_pairs(pieces, cfg, looks, args.pairs)
    joined, _ = join_pieces(copy.deepcopy(pieces), cfg, looks)

    by_frame = {f: boxes for f, _, boxes, *_ in samples}
    balls, marks = {}, {}
    if args.ball_track:
        track = json.loads(args.ball_track.read_text(encoding="utf-8"))
        for f, xy, c in zip(
            track["frames"], track["ball_xy"], track["confidence"], strict=True
        ):
            if c is not None and c >= 0.999 and xy is not None:
                balls[int(f)] = marks[int(f)] = xy
        first = header["start"]
        balls = {
            f: xy
            for f, xy in balls.items()
            if (f - first) % args.ball_step == 0 and f in by_frame
        }
    candidates = {}
    if args.ball_rows:
        rows = json.loads(args.ball_rows.read_text(encoding="utf-8"))
        size = np.array([rows["width"], rows["height"]], dtype=float)
        for f, found in zip(rows["frames"], rows["balls"], strict=True):
            candidates[int(f)] = [
                (np.array(c[:2]) * size, c[2]) for c in found if c[2] > 0.05
            ]
    side = 4  # frames either side of a ball question
    key = {
        (int(r[0]), round(float(r[1]), 1), round(float(r[2]), 1)): i
        for i, r in enumerate(data["rows"])
    }
    small = data["crops"]
    owner = {}
    for n, piece in enumerate(joined):
        for f, b in zip(piece.frames, piece.boxes, strict=True):
            owner[tuple(box_key(f, b))] = n

    # Decode once; keep only the small windows each question needs.
    need = {}
    for n, (_, a, b) in enumerate(pairs):
        need.setdefault(int(a.frames[-1]), []).append(("pair", n))
        need.setdefault(int(b.frames[0]), []).append(("pair_b", n))
    for f in balls:
        for d in (-side, 0, side):
            need.setdefault(f + d, []).append(("ball", f))
    windows = {}
    decode = {g - args.offset: g for g in sorted(need)}
    for g, image in iter_frames_from_clip(args.clip, decode, args.rotation):
        for kind, ref in need.get(g, []):
            if kind in ("pair", "pair_b"):
                _, a, b = pairs[ref]
                both = np.array([a.boxes[-1][:4], b.boxes[0][:4]])
                centre = (both[:, [0, 2]].mean(), both[:, [1, 3]].mean())
                height = max(a.end_height, b.start_height)
                size = (
                    int(min(1600, max(700, 9 * height))),
                    int(min(900, max(380, 4.5 * height))),
                )
                windows[kind, ref] = window(image, centre, size)
            else:
                windows["ball", ref, g] = window(image, balls[ref], BALL_VIEW)

    out = args.output
    (out / "images").mkdir(parents=True)
    items = []
    for n, (hard, a, b) in enumerate(pairs):

        def tiles(piece, end):
            idx = list(range(len(piece.frames)))
            idx = idx[-16::5] if end else idx[:16:5]
            got = []
            for i in idx:
                k = key.get(tuple(box_key(piece.frames[i], piece.boxes[i])))
                tile = (
                    cv2.resize(small[k], CROP)
                    if k is not None
                    else np.zeros((CROP[1], CROP[0], 3), np.uint8)
                )
                got.append(tile)
            return got

        gap = b.times[0] - a.times[-1]
        left, right = tiles(a, True), tiles(b, False)
        top = np.hstack(
            [
                strip(left, "A: last moments"),
                np.zeros((CROP[1] + 22, 16, 3), np.uint8),
                strip(right, f"B: first moments ({gap:+.1f} s)"),
            ]
        )
        panels = []
        for kind, box, colour, text in (
            ("pair", a.boxes[-1], (255, 220, 0), "A ends here"),
            ("pair_b", b.boxes[0], (255, 0, 255), f"B starts here, {gap:+.1f} s later"),
        ):
            view, (x0, y0) = windows[kind, n]
            p1 = (int(box[0] - x0), int(box[1] - y0))
            p2 = (int(box[2] - x0), int(box[3] - y0))
            cv2.rectangle(view, p1, p2, colour, 3)
            cv2.putText(view, text[0], (p1[0], max(16, p1[1] - 5)), 0, 0.8, colour, 2)
            panels.append(strip([view], text))
        tall = max(p.shape[0] for p in panels)
        view = np.hstack(
            [
                np.pad(panels[0], ((0, tall - panels[0].shape[0]), (0, 8), (0, 0))),
                np.pad(panels[1], ((0, tall - panels[1].shape[0]), (0, 0), (0, 0))),
            ]
        )
        name = f"p{n + 1:03d}"
        cv2.imwrite(
            str(out / "images" / f"{name}-crops.jpg"),
            top,
            [cv2.IMWRITE_JPEG_QUALITY, 90],
        )
        cv2.imwrite(
            str(out / "images" / f"{name}-frame.jpg"),
            view,
            [cv2.IMWRITE_JPEG_QUALITY, 88],
        )
        a_key, b_key = (
            box_key(a.frames[-1], a.boxes[-1]),
            box_key(b.frames[0], b.boxes[0]),
        )
        items.append(
            {
                "id": name,
                "kind": "pair",
                "a": a_key,
                "b": b_key,
                "gap_s": round(gap, 2),
                "images": [f"{name}-crops.jpg", f"{name}-frame.jpg"],
                "tracker_joined": owner.get(tuple(a_key)) is not None
                and owner.get(tuple(a_key)) == owner.get(tuple(b_key)),
                "hardness": round(float(hard), 3),
            }
        )
    for n, f in enumerate(sorted(balls)):
        name = f"b{n + 1:03d}"
        letters, pictures = {}, []
        _, origin = windows["ball", f, f]
        nearby = []
        for box in by_frame[f]:
            cx, foot = (box[0] + box[2]) / 2, box[3]
            if origin[0] <= cx <= origin[0] + BALL_VIEW[0] and origin[
                1
            ] <= foot <= origin[1] + BALL_VIEW[1] + 0.5 * (box[3] - box[1]):
                nearby.append((np.hypot(cx - balls[f][0], foot - balls[f][1]), box))
        nearby.sort(key=lambda item: item[0])
        rects = {}
        for letter, (_, box) in zip(LETTERS, nearby, strict=False):
            letters[letter] = box_key(f, box)
            rects[letter] = [
                round(float(box[0] - origin[0])),
                round(float(box[1] - origin[1])),
                round(float(box[2] - origin[0])),
                round(float(box[3] - origin[1])),
            ]
        for d in (-side, 0, side):
            view, (x0, y0) = windows["ball", f, f + d]
            mark_ball(view, f + d, marks, candidates, balls[f], (x0, y0))
            if d == 0:
                for letter, (_, box) in zip(LETTERS, nearby, strict=False):
                    p1 = (int(box[0] - x0), int(box[1] - y0))
                    p2 = (int(box[2] - x0), int(box[3] - y0))
                    cv2.rectangle(view, p1, p2, (0, 255, 0), 1)
                    cv2.putText(
                        view,
                        letter,
                        (p1[0], max(14, p1[1] - 3)),
                        0,
                        0.6,
                        (0, 255, 0),
                        2,
                    )
            pictures.append(
                f"{name}-{'before' if d < 0 else 'after' if d > 0 else 'now'}.jpg"
            )
            cv2.imwrite(
                str(out / "images" / pictures[-1]), view, [cv2.IMWRITE_JPEG_QUALITY, 88]
            )
        items.append(
            {
                "id": name,
                "kind": "ball",
                "frame": f,
                "seconds": round((f - header["start"]) / args.fps, 2),
                "ball": [round(float(v), 1) for v in balls[f]],
                "letters": letters,
                "rects": rects,
                "images": pictures,
                "step_s": round(side / args.fps, 2),
            }
        )
    manifest = {
        "schema": "player_label_set/1",
        "title": args.title or out.name,
        "clip": header["clip"],
        "start": header["start"],
        "end": header["end"],
        "fps": args.fps,
        "settings": asdict(cfg),
        "items": items,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(
        json.dumps(
            {
                "pairs": len(pairs),
                "ball": len(balls),
                "tracker_joined": sum(i.get("tracker_joined", False) for i in items),
            }
        )
    )


if __name__ == "__main__":
    main()
