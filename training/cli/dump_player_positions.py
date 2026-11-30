"""Per-keyframe player positions for a game (``players/1``).

Decodes only the KEYFRAMES of each segment (PyAV ``skip_frame="NONKEY"``: no
inter-frame decode, so a 90-minute 7680-wide game takes minutes, not an hour),
runs the bundled person detector on overlapping horizontal tiles (a full
7680x2160 panorama letterboxed to 1280 leaves far players a few pixels tall),
merges duplicate boxes across tile overlaps, and writes the boxes keyed by
GLOBAL source frame (``segment global_offset + frame``), in the upright
orientation the field polygon uses.

Orientation: like the phase detector's player curve, the first keyframes are
counted both as decoded and rotated 180 degrees and the orientation with more
persons inside the field polygon wins (the archive's ``video_rotation`` tag is
not reliable).

Output::

    {"schema": "players/1", "game_id": ..., "src_w": W, "src_h": H,
     "tiles": N, "thr": T, "flip": bool,
     "frames": {"<g>": [[x1, y1, x2, y2, conf], ...], ...}}
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

SIDE = 1280


def _fail(msg: str) -> None:
    raise SystemExit(f"dump_player_positions: {msg}")


def detect_tile(img: np.ndarray, session, thr: float) -> list[list[float]]:
    """Person boxes ``[x1, y1, x2, y2, conf]`` in ``img`` pixel coords."""
    import cv2

    h, w = img.shape[:2]
    r = min(SIDE / h, SIDE / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    canvas = np.full((SIDE, SIDE, 3), 114, np.uint8)
    top, left = (SIDE - nh) // 2, (SIDE - nw) // 2
    canvas[top : top + nh, left : left + nw] = cv2.resize(img, (nw, nh))
    blob = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    out = session.run(None, {session.get_inputs()[0].name: blob})[0][0]
    res = []
    for row in out:
        x1, y1, x2, y2, conf, cls = (float(v) for v in row[:6])
        if conf < thr or int(round(cls)) != 0:
            continue
        res.append(
            [(x1 - left) / r, (y1 - top) / r, (x2 - left) / r, (y2 - top) / r, conf]
        )
    return res


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def detect_frame(img: np.ndarray, session, thr: float, tiles: int) -> list:
    """Tile ``img`` horizontally (``tiles`` tiles, 10% overlap), detect, merge
    duplicates in the overlaps (IoU > 0.5 keeps the higher confidence)."""
    w = img.shape[1]
    tw = w / tiles
    pad = 0.1 * tw
    boxes = []
    for k in range(tiles):
        lo = int(max(0, k * tw - pad))
        hi = int(min(w, (k + 1) * tw + pad))
        for b in detect_tile(img[:, lo:hi], session, thr):
            boxes.append([b[0] + lo, b[1], b[2] + lo, b[3], b[4]])
    boxes.sort(key=lambda b: -b[4])
    keep: list = []
    for b in boxes:
        if all(_iou(b, k) <= 0.5 for k in keep):
            keep.append(b)
    return keep


def _in_field(boxes, polyf) -> int:
    import cv2

    return sum(
        cv2.pointPolygonTest(polyf, (float((b[0] + b[2]) / 2), float(b[3])), False) >= 0
        for b in boxes
    )


def iter_keyframes(path: Path):
    """``(frame_index, bgr ndarray)`` for each keyframe of ``path``."""
    import av

    with av.open(str(path)) as c:
        vs = c.streams.video[0]
        vs.codec_context.skip_frame = "NONKEY"
        vs.thread_type = "AUTO"
        rate = float(vs.average_rate) if vs.average_rate else None
        for fr in c.decode(vs):
            if fr.time is None or rate is None:
                continue
            yield int(round(fr.time * rate)), fr.to_ndarray(format="bgr24")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="dump_player_positions", description=__doc__)
    ap.add_argument("--game-dir", required=True, help="dir holding game.json")
    ap.add_argument("--video-dir", default=None, help="override game.json video_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=None, help="person .onnx (default: bundled)")
    ap.add_argument("--tiles", type=int, default=3)
    ap.add_argument("--thr", type=float, default=0.30)
    ap.add_argument("--providers", default="CUDAExecutionProvider,CPUExecutionProvider")
    ap.add_argument("--max-keyframes", type=int, default=0, help="stop early (test)")
    ap.add_argument(
        "--every", type=int, default=1, help="use every Nth keyframe of a segment"
    )
    args = ap.parse_args(argv)

    import onnxruntime as ort

    from video_grouper.inference.phase_detector import resolve_person_model

    gd = Path(args.game_dir)
    gj = json.loads((gd / "game.json").read_text(encoding="utf-8", errors="ignore"))
    vdir = Path(args.video_dir or gj.get("video_dir") or "")
    if not vdir.is_dir():
        _fail(f"video dir {vdir} not found")
    model = args.model or resolve_person_model()
    if not model or not Path(model).exists():
        _fail("no person model (pass --model)")
    session = ort.InferenceSession(model, providers=args.providers.split(","))
    print(f"providers: {session.get_providers()}", flush=True)
    poly = np.asarray(gj["field_polygon"], np.float32)
    polyf = poly.reshape(-1, 1, 2)
    flip: bool | None = None
    vote = [0, 0]
    frames: dict[str, list] = {}
    n = 0
    t0 = time.time()
    for seg in gj["segments"]:
        cands = sorted(vdir.glob(f"{seg['seg']}.*"))
        cands = [p for p in cands if p.suffix.lower() in (".mp4", ".dav", ".mkv")]
        if not cands:
            _fail(f"no video file for segment {seg['seg']} in {vdir}")
        off = int(seg["global_offset"])
        for k, (f, img) in enumerate(iter_keyframes(cands[0])):
            if k % args.every:
                continue
            if flip is None:
                a = detect_frame(img, session, args.thr, args.tiles)
                b = detect_frame(img[::-1, ::-1].copy(), session, args.thr, args.tiles)
                vote[0] += _in_field(a, polyf)
                vote[1] += _in_field(b, polyf)
                if vote[0] + vote[1] >= 300 or n >= 8:
                    flip = vote[1] > vote[0]
                    print(f"orientation votes {vote} -> flip={flip}", flush=True)
                boxes = b if vote[1] > vote[0] else a
            else:
                frame = img[::-1, ::-1].copy() if flip else img
                boxes = detect_frame(frame, session, args.thr, args.tiles)
            frames[str(off + f)] = [
                [round(v, 1) for v in bx[:4]] + [round(bx[4], 3)] for bx in boxes
            ]
            n += 1
            if n % 200 == 0:
                print(
                    f"{n} keyframes, {time.time() - t0:.0f}s, seg {seg['seg'][:20]}",
                    flush=True,
                )
            if args.max_keyframes and n >= args.max_keyframes:
                break
        if args.max_keyframes and n >= args.max_keyframes:
            break
    s0 = gj["segments"][0]
    Path(args.out).write_text(
        json.dumps(
            {
                "schema": "players/1",
                "game_id": gj.get("game_id"),
                "src_w": int(s0["w"]),
                "src_h": int(s0["h"]),
                "tiles": args.tiles,
                "thr": args.thr,
                "flip": bool(flip),
                "frames": frames,
            }
        )
    )
    print(f"done: {n} keyframes in {time.time() - t0:.0f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
