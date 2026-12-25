"""Far-band person boxes added to the stored rows the clip framer reads (EXP-HYB-04's 4-tile arm).

On every stored row's frame the person model runs on the far band in tiles of 2560 source px,
each resized to 1280 (``person_far_tiles`` arm ``tiles05``). Tile boxes are added to the row's
stored full-frame person boxes: a tile box is kept unless it overlaps a stored box or a more
confident tile box at IoU 0.5. Ball rows and the stored boxes are copied unchanged, so only the
far-band additions differ from the input.

Two stored formats:

- ``--dense-half DIR --clip CLIP``: a dense acquisition half (``source.json``, ``result.json``,
  ``blocks/frames-NNNNNN.npz``), decoded from the half clip it was made from (its sha256 must equal
  the receipt's). Writes a copy of DIR whose blocks carry the merged ``people`` and
  ``person_index``, with ``far_person_rows.json`` beside the receipts.
- ``--observations JSON --segments-dir DIR --start S --end E``: an observation json (its first
  window). Rows in ``[S, E)`` are decoded from the game's segments and get the merged boxes; rows
  outside keep their stored boxes. Writes the whole observation json with a ``far_person_rows``
  record naming the range.
- ``--observations`` also takes the rows of ``b_person_rows`` (half a game), for every row in the range; the count
  of players inside the outline is made again.

Frames are decoded with the game's display rotation. Every wanted frame must decode.

    python -m training.cli.far_person_rows --game-json game.json --person-model person.onnx \
        --person-sha256 <hex> --dense-half h1 --clip h1.mp4 --output h1-far-persons
"""

import argparse
import hashlib
import json
import shutil
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

from training.cli.person_far_tiles import NMS_IOU, far_tiles, iou, tile_boxes
from training.data_prep.segment_decode import (
    clip_presentation_pts,
    iter_frames_from_clip,
    iter_frames_from_segments,
)
from video_grouper.inference.ball_detector import create_session
from video_grouper.inference.phase_detector import _count_in

TILE = 2560  # source px per tile, resized to the model's 1280 input
BLOCK_UPDATES = 128  # rows per dense block


def merge(stored, tiles):
    """``stored`` boxes ``[x1, y1, x2, y2]`` as they are, plus each tile box ``(..., conf)``, most
    confident first, that overlaps no box kept so far at IoU ``NMS_IOU`` or more."""
    kept = [list(map(float, b[:4])) for b in stored]
    for box in sorted(tiles, key=lambda b: -b[4]):
        if all(iou(box, k) < NMS_IOU for k in kept):
            kept.append([float(v) for v in box[:4]])
    return kept


def same_frames(clip, stored_pts, stored_time_base):
    """Whether the clip's frames, in the order ``iter_frames_from_clip`` numbers them, are the
    stored rows' frames: the same count and the same presentation times."""
    pts, time_base = clip_presentation_pts(clip)
    if len(pts) != len(stored_pts):
        return False
    scale = Fraction(time_base) / Fraction(stored_time_base)
    return all(p * scale == q for p, q in zip(pts, stored_pts, strict=True))


def _sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Tiler:
    """The 4-tile pass over one game's far band, with its timing."""

    def __init__(self, session, polygon, width, height):
        self.session = session
        self.origins = far_tiles(polygon, width, height, TILE)
        self.size = (height, width)
        self.seconds = 0.0
        self.frames = 0

    def __call__(self, g, frame):
        if frame.shape[:2] != self.size:
            raise SystemExit(f"frame {g} is {frame.shape[:2]}, expected {self.size}")
        t = time.perf_counter()
        boxes = tile_boxes(frame, self.session, self.origins, TILE)
        self.seconds += time.perf_counter() - t
        self.frames += 1
        if self.frames % 500 == 0:
            print(json.dumps({"frame": g, "done": self.frames}), flush=True)
        return boxes


def dense_half(args, polygon, vrot, session, record):
    src = json.loads((args.dense_half / "source.json").read_bytes())
    res = json.loads((args.dense_half / "result.json").read_bytes())
    if (
        src["stride"] != 4
        or res["verified_source_sha"] != src["source_sha_expected"]
        or res["frames"] != src["frames"]
    ):
        raise SystemExit("unexpected dense acquisition receipt")
    if _sha256(args.clip) != src["source_sha_expected"]:
        raise SystemExit("the clip is not the one the rows were made from")
    width, height = src["dimensions"]
    offset, stride, updates = src["global_offset"], src["stride"], res["updates"]
    blocks = sorted((args.dense_half / "blocks").glob("frames-*.npz"))
    if [b.name for b in blocks] != [
        f"frames-{512 * i:06d}.npz" for i in range(len(blocks))
    ]:
        raise SystemExit("blocks are not contiguous")

    stored_pts = []
    for block in blocks:
        with np.load(block) as data:
            stored_pts.extend(int(v) for v in data["pts"])
    if not same_frames(args.clip, stored_pts, src["time_base"]):
        raise SystemExit("the clip's frame order differs from the stored rows' frames")

    tiler = Tiler(session, polygon, width, height)
    wanted = {stride * u: offset + stride * u for u in range(updates)}
    added = {}
    for g, frame in iter_frames_from_clip(args.clip, wanted, vrot):
        added[(g - offset) // stride] = tiler(g, frame)
    if len(added) != updates:
        raise SystemExit(f"{updates - len(added)} rows did not decode")

    out = args.output.with_name(args.output.name + ".partial")
    if out.exists():
        shutil.rmtree(out)
    (out / "blocks").mkdir(parents=True)
    for name in ("source.json", "result.json"):
        shutil.copyfile(args.dense_half / name, out / name)
    u = 0
    new_boxes = 0
    for block in blocks:
        with np.load(block) as data:
            pts, ball = data["pts"], data["ball"]
            index, people = data["person_index"], data["people"]
        if len(ball) != len(index) - 1 or index[-1] != len(people):
            raise SystemExit(f"malformed block {block.name}")
        merged = []
        for k in range(len(ball)):
            stored = people[index[k] : index[k + 1]]
            rows = merge(stored, added[u + k])
            new_boxes += len(rows) - len(stored)
            merged.append(rows)
        u += len(ball)
        counts = np.asarray([0] + [len(m) for m in merged])
        flat = [b for m in merged for b in m]
        np.savez_compressed(
            out / "blocks" / block.name,
            pts=pts,
            ball=ball,
            people=np.asarray(flat, np.float32).reshape(-1, 4),
            person_index=np.cumsum(counts).astype(np.int32),
        )
    if u != updates:
        raise SystemExit(f"blocks hold {u} rows, the receipt {updates}")
    record.update(
        {
            "format": "dense_half",
            "input": str(args.dense_half),
            "clip_sha256": src["source_sha_expected"],
            "frame_order_checked": len(stored_pts),
            "global_offset": offset,
            "rows": updates,
            "tile_boxes_added": new_boxes,
        }
    )
    return tiler, out


def observations(args, game, vrot, session, record):
    data = json.loads(args.observations.read_bytes())
    win = data["windows"][0] if "windows" in data else data
    width, height = data["width"], data["height"]
    frames = win["frames"]
    picked = [k for k, f in enumerate(frames) if args.start <= f < args.end]
    if not picked:
        raise SystemExit("no stored row in the range")
    polygon = np.asarray(game["field_polygon"], np.float32).reshape(-1, 2)
    tiler = Tiler(session, polygon, width, height)
    wanted = [frames[k] for k in picked]
    added = {}
    for g, frame in iter_frames_from_segments(
        args.segments_dir, game["segments"], wanted, vrot, hwaccel=False
    ):
        added[g] = tiler(g, frame)
    missing = sorted(set(wanted) - set(added))
    if missing:
        raise SystemExit(f"{len(missing)} rows did not decode, first {missing[0]}")
    scale = np.asarray([width, height, width, height], float)
    new_boxes = 0
    for k in picked:
        stored = np.asarray(win["player_boxes"][k], float).reshape(-1, 4) * scale
        rows = merge(stored, added[frames[k]])
        new_boxes += len(rows) - len(stored)
        win["player_boxes"][k] = (np.asarray(rows).reshape(-1, 4) / scale).tolist()
        if "players_in_field" in win:
            win["players_in_field"][k] = _count_in(rows, polygon)
    if win is data:
        data["person_tiles"] = len(picked) == len(frames)
    record.update(
        {
            "format": "observations",
            "input": str(args.observations),
            "input_sha256": _sha256(args.observations),
            "start": args.start,
            "end": args.end,
            "rows": len(picked),
            "tile_boxes_added": new_boxes,
        }
    )
    return tiler, data


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--game-json", type=Path, required=True)
    p.add_argument("--person-model", type=Path, required=True)
    p.add_argument("--person-sha256", required=True)
    p.add_argument("--dense-half", type=Path)
    p.add_argument("--clip", type=Path)
    p.add_argument("--observations", type=Path)
    p.add_argument("--segments-dir", type=Path)
    p.add_argument("--start", type=int)
    p.add_argument("--end", type=int)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    dense = args.dense_half is not None
    if dense == (args.observations is not None):
        raise SystemExit("give either --dense-half or --observations")
    if dense and args.clip is None:
        raise SystemExit("--dense-half needs --clip")
    if not dense and None in (args.segments_dir, args.start, args.end):
        raise SystemExit("--observations needs --segments-dir, --start and --end")
    if args.output.exists():
        raise SystemExit(f"{args.output} exists")
    if _sha256(args.person_model) != args.person_sha256.lower():
        raise SystemExit("person model sha256 differs from the pin")

    started = time.monotonic()
    game_bytes = args.game_json.read_bytes()
    game = json.loads(game_bytes)
    vrot = int(game.get("video_rotation") or 0)
    polygon = np.asarray(game["field_polygon"], np.float32).reshape(-1, 2)
    session = create_session(args.person_model, use_gpu=True)
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise SystemExit(f"person model not on CUDA: {session.get_providers()}")
    record = {
        "schema": "far_person_rows/1",
        "game": game["game_id"],
        "game_json_sha256": hashlib.sha256(game_bytes).hexdigest(),
        "video_rotation": vrot,
        "person_sha256": args.person_sha256.lower(),
        "tile_px": TILE,
        "merge_iou": NMS_IOU,
    }
    if dense:
        tiler, result = dense_half(args, polygon, vrot, session, record)
    else:
        tiler, result = observations(args, game, vrot, session, record)
    record.update(
        {
            "tiles_per_frame": len(tiler.origins),
            "tile_seconds_per_frame": tiler.seconds / max(1, tiler.frames),
            "seconds": time.monotonic() - started,
        }
    )
    if dense:
        (result / "far_person_rows.json").write_text(
            json.dumps(record, indent=1), encoding="utf-8"
        )
        result.replace(args.output)
    else:
        result["far_person_rows"] = record
        args.output.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.output.with_name(args.output.name + ".partial")
        tmp.write_text(json.dumps(result), encoding="utf-8")
        tmp.replace(args.output)
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
