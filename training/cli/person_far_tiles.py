"""Person boxes on far-side players: the deployed whole-frame pass against tiles over the far band.

The deployed person pass (``phase_detector.persons``) letterboxes the whole panorama into one
1280x1280 input, so a far player 60 source px tall arrives about 10 px tall and is mostly missed.
This tool runs, on chosen global frames of one game:

- ``full``: the deployed pass, as is;
- ``tiles1x``: ``full`` plus the same model on native-scale 1280x1280 tiles over the far band;
- ``tiles05``: ``full`` plus the same model on 2560x2560 tiles over the far band, each resized
  to 1280 (half scale, fewer tiles).

The far band is one row of tiles from ``FAR_ABOVE`` px above the far touchline down, across the
field outline's width (as the ball tiles' ``field_band_rect``). A tile box touching an inner tile
edge is dropped (the neighbouring tile holds that person whole); boxes from all passes are merged by
greedy IoU NMS, most confident first. It writes per-frame boxes and timings as JSON, and per frame a
far-band picture with every arm's boxes for counting by eye. Frames are decoded with the game's
display rotation.

    python -m training.cli.person_far_tiles --game-json game.json --segments-dir <dir> \
        --person-model person.onnx --person-sha256 <hex> --frames 9440,10700 --output <dir>
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np

from training.data_prep.segment_decode import iter_frames_from_segments
from video_grouper.inference.ball_detector import create_session
from video_grouper.inference.detr_detector import field_band_rect
from video_grouper.inference.phase_detector import persons
from video_grouper.inference.world_geometry import build_field_geometry

FAR_ABOVE = 300  # source px above the far touchline: a standing far player's head
EDGE = 4  # px: a box this close to an inner tile edge is cut by it
NMS_IOU = 0.5
ARMS = {
    "tiles1x": 1280,
    "tiles05": 2560,
}  # source px per tile; the model input stays 1280
COLOURS = {"full": (0, 0, 255), "tiles1x": (0, 255, 0), "tiles05": (255, 128, 0)}


def far_tiles(polygon, width, height, tile):
    """Top-left corners of one row of overlapping ``tile``-px squares over the far band."""
    x0, _, x1, _ = field_band_rect(polygon, width, height)
    y0 = max(0, int(np.asarray(polygon, float)[:, 1].min()) - FAR_ABOVE)
    step = tile - tile // 8
    xs = list(range(x0, max(x0 + 1, x1 - tile + 1), step)) or [x0]
    if xs[-1] + tile < x1:
        xs.append(max(x0, x1 - tile))
    return [(x, y0) for x in xs]


def tile_boxes(frame, session, origins, tile):
    """Person boxes from every tile, in source px, without boxes cut by an inner tile edge."""
    h, w = frame.shape[:2]
    out = []
    for x, y in origins:
        crop = frame[y : y + tile, x : x + tile]
        ch, cw = crop.shape[:2]
        for x1, y1, x2, y2, conf in persons(crop, session, scores=True):
            inner = (
                (x1 < EDGE and x > 0)
                or (y1 < EDGE and y > 0)
                or (x2 > cw - EDGE and x + cw < w)
                or (y2 > ch - EDGE and y + ch < h)
            )
            if not inner:
                out.append((x1 + x, y1 + y, x2 + x, y2 + y, conf))
    return out


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def nms(boxes):
    kept = []
    for box in sorted(boxes, key=lambda b: -b[4]):
        if all(iou(box, k) < NMS_IOU for k in kept):
            kept.append(box)
    return kept


def _sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def far_side(geometry, polygon):
    """``count(boxes)``: boxes whose feet stand inside the field outline on its far half (beyond
    the line halfway across, as the field geometry maps it), and that line in source px."""
    half = geometry.field_width_m / 2
    top = polygon[np.argmin(polygon[:, 1])][None]
    sign = np.sign(geometry.image_to_world(top)[0, 1] - half)
    xs = np.linspace(0, geometry.field_length_m, 64)
    line = geometry.world_to_image(np.c_[xs, np.full_like(xs, half)])

    def count(boxes):
        n = 0
        for x1, _, x2, y2, *_ in boxes:
            feet = ((x1 + x2) / 2, y2)
            if (
                cv2.pointPolygonTest(polygon, (float(feet[0]), float(feet[1])), False)
                < 0
            ):
                continue
            world = geometry.image_to_world(np.asarray([feet], float))[0]
            n += int((world[1] - half) * sign > 0)
        return n

    return count, line


def draw(frame, arms, polygon, line, y0, path):
    """The far band with each arm's boxes (red full, green tiles1x, orange tiles05), the field
    outline (white) and the line halfway across the field (yellow)."""
    img = frame.copy()
    cv2.polylines(img, [np.asarray(polygon, np.int32)], True, (255, 255, 255), 1)
    cv2.polylines(img, [np.asarray(line, np.int32)], False, (0, 255, 255), 1)
    for name, offset in (("full", 0), ("tiles05", 2), ("tiles1x", 4)):
        for x1, y1, x2, y2, _ in arms[name]:
            cv2.rectangle(
                img,
                (int(x1) - offset, int(y1) - offset),
                (int(x2) + offset, int(y2) + offset),
                COLOURS[name],
                2,
            )
    y1 = min(img.shape[0], y0 + 1100)
    cv2.imwrite(str(path), img[y0:y1], [cv2.IMWRITE_JPEG_QUALITY, 92])


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--game-json", type=Path, required=True)
    p.add_argument("--segments-dir", type=Path, required=True)
    p.add_argument("--person-model", type=Path, required=True)
    p.add_argument("--person-sha256", required=True)
    p.add_argument("--frames", required=True, help="comma-separated global frames")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--repeats", type=int, default=3, help="timed runs per arm per frame"
    )
    args = p.parse_args()

    if _sha256(args.person_model) != args.person_sha256.lower():
        raise SystemExit("person model sha256 differs from the pin")
    game_bytes = args.game_json.read_bytes()
    game = json.loads(game_bytes)
    vrot = int(game.get("video_rotation") or 0)
    polygon = np.asarray(game["field_polygon"], np.float32).reshape(-1, 2)
    geometry = build_field_geometry(polygon)
    if not geometry.valid:
        raise SystemExit("no field geometry for this outline")
    far_count, half_line = far_side(geometry, polygon)
    session = create_session(args.person_model, use_gpu=True)
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise SystemExit(f"person model not on CUDA: {session.get_providers()}")
    wanted = sorted(int(f) for f in args.frames.split(","))
    args.output.mkdir(parents=True, exist_ok=False)

    rows, seconds = [], {"full": [], "tiles1x": [], "tiles05": []}
    for g, bgr in iter_frames_from_segments(
        args.segments_dir, game["segments"], wanted, vrot, hwaccel=False
    ):
        h, w = bgr.shape[:2]
        origins = {a: far_tiles(polygon, w, h, t) for a, t in ARMS.items()}
        persons(bgr, session, scores=True)  # warm-up outside the timing
        arms, extra = {}, {}
        for _ in range(args.repeats):
            t = time.perf_counter()
            full = persons(bgr, session, scores=True)
            seconds["full"].append(time.perf_counter() - t)
            for a, tile in ARMS.items():
                t = time.perf_counter()
                extra[a] = tile_boxes(bgr, session, origins[a], tile)
                seconds[a].append(time.perf_counter() - t)
        arms["full"] = full
        for a in ARMS:
            arms[a] = nms(full + extra[a])
        rows.append(
            {
                "frame": g,
                "size": [w, h],
                "tiles": {a: [list(o) for o in origins[a]] for a in ARMS},
                "boxes": {a: [[float(v) for v in b] for b in arms[a]] for a in arms},
                "far_boxes": {a: far_count(b) for a, b in arms.items()},
            }
        )
        y0 = max(0, int(polygon[:, 1].min()) - FAR_ABOVE)
        draw(bgr, arms, polygon, half_line, y0, args.output / f"far-{g}.jpg")
        print(json.dumps({"frame": g, "far_boxes": rows[-1]["far_boxes"]}), flush=True)
    if [r["frame"] for r in rows] != wanted:
        raise SystemExit("not every wanted frame decoded")
    result = {
        "schema": "person_far_tiles/1",
        "game": game.get("game_id"),
        "game_json_sha256": hashlib.sha256(game_bytes).hexdigest(),
        "video_rotation": vrot,
        "person_sha256": args.person_sha256.lower(),
        "far_above": FAR_ABOVE,
        "tile_px": ARMS,
        "seconds_per_frame_median": {
            a: float(np.median(v)) for a, v in seconds.items()
        },
        "tiles_per_frame": {a: len(rows[0]["tiles"][a]) for a in ARMS},
        "frames": rows,
    }
    (args.output / "result.json").write_text(json.dumps(result, indent=1))
    print("result", json.dumps(result["seconds_per_frame_median"]), flush=True)


if __name__ == "__main__":
    main()
