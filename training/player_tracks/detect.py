"""Person boxes for a short clip, from several tile sizes, with weak boxes kept.

Large tiles see whole players and the far end; smaller tiles separate players who
overlap. Each tile size is stored on its own, so the mix and the score floor can be
changed later without running the detector again. Output is JSON lines: one header,
then one row per frame, flushed as it is written. An interrupted run resumes.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np

SCHEMA = "player_boxes/1"
SCORE_FLOOR = 0.10
EDGE_PX = 4
FAR_ONLY_BELOW = 1920


def tile_origins(polygon, width, height, tile):
    """Top-left corners of overlapping tiles covering the field and its surroundings."""
    top = max(0, int(polygon[:, 1].min()) - 300)
    bottom = min(height, int(polygon[:, 1].max()) + 100)
    if tile < FAR_ONLY_BELOW:
        # Near players are already large; small tiles only help on the far side.
        bottom = top + 1
    step = tile - tile // 4
    return [
        (x, y)
        for y in range(top, max(top + 1, bottom - tile // 4), step)
        for x in range(0, width - tile // 4, step)
    ]


def detect_tiles(frame, session, origins, tile):
    """Boxes ``[x1, y1, x2, y2, score]``, dropping any cut by an inner tile edge."""
    from video_grouper.inference.phase_detector import persons

    height, width = frame.shape[:2]
    top = min(y for _, y in origins)
    boxes = []
    for x, y in origins:
        crop = frame[y : y + tile, x : x + tile]
        ch, cw = crop.shape[:2]
        for x1, y1, x2, y2, score in persons(
            crop, session, thr=SCORE_FLOOR, scores=True
        ):
            cut = (
                (x1 < EDGE_PX and x > 0)
                or (x2 > cw - EDGE_PX and x + cw < width)
                or (y1 < EDGE_PX and y > top)
                or (y2 > ch - EDGE_PX and y + ch < height)
            )
            if not cut:
                boxes.append([x1 + x, y1 + y, x2 + x, y2 + y, score])
    return boxes


def merge_boxes(boxes, overlap=0.6):
    """Strongest box wins among boxes of the same person."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 5)
    if not len(boxes):
        return boxes
    rects = np.column_stack((boxes[:, :2], boxes[:, 2:4] - boxes[:, :2])).tolist()
    keep = cv2.dnn.NMSBoxes(rects, boxes[:, 4].tolist(), 0.0, overlap)
    return boxes[np.asarray(keep).ravel()]


def load_boxes(path, tiles=None, overlap=0.6):
    """``(header, {frame: merged boxes})``; ``tiles`` limits which tile sizes are used."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    header = json.loads(lines[0])
    if header.get("schema") != SCHEMA:
        raise ValueError(f"expected {SCHEMA}")
    frames = {}
    for line in lines[1:]:
        row = json.loads(line)
        used = [b for t, b in row["tiles"].items() if tiles is None or int(t) in tiles]
        frames[row["frame"]] = merge_boxes(
            [box for boxes in used for box in boxes], overlap
        )
    return header, frames


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    import onnxruntime as ort

    from training.data_prep.segment_decode import iter_frames_from_clip
    from video_grouper.inference.ort_cuda import create_ort_session

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", type=Path, required=True)
    parser.add_argument(
        "--threads",
        type=int,
        default=0,
        help="CPU threads for the detector (0: all); thread env variables do not reach it",
    )
    parser.add_argument(
        "--require-cuda",
        action="store_true",
        help="stop if the detector cannot run on CUDA, rather than fall back to CPU",
    )
    parser.add_argument(
        "--offset",
        type=int,
        required=True,
        help="Global frame of the clip's first picture",
    )
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument(
        "--rotation", type=int, required=True, help="video_rotation from game.json"
    )
    parser.add_argument(
        "--polygon",
        type=Path,
        required=True,
        help="JSON list, or an object with polygon or polygon_px",
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tiles", type=int, nargs="+", default=[2560, 1920])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    polygon = json.loads(args.polygon.read_text(encoding="utf-8"))
    if isinstance(polygon, dict):
        polygon = polygon.get("polygon") or polygon["polygon_px"]
    polygon = np.asarray(polygon, dtype=float)
    header = {
        "schema": SCHEMA,
        "clip": args.clip.name,
        "offset": args.offset,
        "start": args.start,
        "end": args.end,
        "stride": args.stride,
        "rotation": args.rotation,
        "tiles": args.tiles,
        "score_floor": SCORE_FLOOR,
        "far_only_below": FAR_ONLY_BELOW,
        "model_sha256": sha256(args.model),
        "polygon": polygon.tolist(),
    }
    done = set()
    if args.output.exists():
        # A partly written last line from an interrupted run is dropped.
        text = args.output.read_text(encoding="utf-8")
        lines = text[: text.rfind("\n") + 1].splitlines()
        if not lines or json.loads(lines[0]) != header:
            raise SystemExit("output exists with different settings")
        done = {json.loads(line)["frame"] for line in lines[1:]}
        args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    else:
        args.output.write_text(json.dumps(header) + "\n", encoding="utf-8")

    wanted = [g for g in range(args.start, args.end, args.stride) if g not in done]
    # CUDA first: phase_detector's own session asks only for DirectML, which
    # onnxruntime-gpu lacks, so on NVIDIA boxes it silently ran on the CPU.
    options = ort.SessionOptions()
    if args.threads:
        options.intra_op_num_threads = args.threads
        options.inter_op_num_threads = 1
        cv2.setNumThreads(args.threads)
    session = create_ort_session(
        ort,
        str(args.model),
        sess_options=options,
        providers=[
            "CUDAExecutionProvider",
            "DmlExecutionProvider",
            "CPUExecutionProvider",
        ],
    )
    print(f"providers: {session.get_providers()}", flush=True)
    if args.require_cuda and "CUDAExecutionProvider" not in session.get_providers():
        raise SystemExit("CUDA was required but the session runs on the CPU")
    began, count = time.time(), 0
    with args.output.open("a", encoding="utf-8") as stream:
        frames = iter_frames_from_clip(
            args.clip, {g - args.offset: g for g in wanted}, args.rotation
        )
        for g, image in frames:
            height, width = image.shape[:2]
            row = {"frame": g, "size": [width, height], "tiles": {}}
            for tile in args.tiles:
                boxes = detect_tiles(
                    image, session, tile_origins(polygon, width, height, tile), tile
                )
                row["tiles"][str(tile)] = [
                    [round(float(v), 3) for v in b] for b in boxes
                ]
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            count += 1
            if count % 20 == 0 or count == len(wanted):
                rate = (time.time() - began) / count
                print(
                    f"{count}/{len(wanted)} {rate:.2f}s/frame, {rate * (len(wanted) - count) / 60:.0f} min left",
                    flush=True,
                )
    if count != len(wanted):
        raise SystemExit(f"decoded {count} of {len(wanted)} wanted frames")


if __name__ == "__main__":
    main()
