"""Candidate dump for ANY end-to-end box-detector ONNX, in ``eval_detector``'s pkl format.

Lets a third-party / off-the-shelf object detector be scored by the SAME held-out instruments as our
heatmap detector (``audit_ci_table``-style far/near ceiling + argmax at 15 m, ``sweep_tracker``):
the frame list, GT and polygon are COPIED from a reference dump (``--like``) so the comparison is
frame-for-frame and label-for-label identical. Only the candidate source differs.

Model contract: one input ``[1, 3, S, S]`` (RGB, /255) and one output ``[1, N, 6]`` with rows
``x1, y1, x2, y2, conf, class`` in input pixels (the "end-to-end"/NMS-free YOLO export). The ball
class is taken from ``--class-id`` or from the ONNX ``names`` metadata (``sports ball`` / ``ball``).

Input regimes (each written to its own pkl, ``{out_prefix}{model}_{regime}.pkl``):
  * ``halves`` — split the frame into left/right halves and letterbox EACH half whole to S
    (grey 114, centred): how a per-lens app feeds a two-lens rig.
  * ``whole``  — letterbox the entire panoramic frame to S.
  * ``tiles``  — native-resolution S x S tiles (overlapping) across the field band (polygon bbox +
    the same far margin the heatmap band uses); no downscaling: the small-object best case.

Candidates in every regime are restricted to the far-margin polygon (the region the heatmap detector
sees through its band mask), de-duplicated across tiles, and capped at ``--top-k`` by confidence.
Each candidate is ``(x, y, conf, size_px)`` with ``size_px`` = mean box side in source px.

    python -m training.cli.dump_onnx_boxdet --game-dir "F:/.../Spencerport" \
        --like G:/ballresearch/reference_label/cands_spc_ctrl.pkl \
        --model m1280=G:/models/a.onnx --model m640=G:/models/b.onnx \
        --out-prefix G:/out/cands_spc_ --provider dml
"""

from __future__ import annotations

import argparse
import ast
import json
import pickle
import time
from pathlib import Path

import numpy as np

REGIMES = ("halves", "whole", "tiles")


def letterbox(img_rgb: np.ndarray, size: int) -> tuple[np.ndarray, float, float, float]:
    """Scale-to-fit + centred grey(114) pad. Returns (CHW float32 /255, scale, pad_x, pad_y)."""
    import cv2  # noqa: PLC0415

    h, w = img_rgb.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    out = np.full((size, size, 3), 114, np.uint8)
    px, py = (size - nw) // 2, (size - nh) // 2
    out[py : py + nh, px : px + nw] = cv2.resize(
        img_rgb, (nw, nh), interpolation=cv2.INTER_LINEAR
    )
    return out.transpose(2, 0, 1).astype(np.float32) / 255.0, scale, px, py


def tile_origins(lo: int, hi: int, size: int, overlap: int) -> list[int]:
    """Start offsets of ``size`` windows covering [lo, hi) with >= ``overlap`` px overlap."""
    span = hi - lo
    if span <= size:
        return [lo]
    step = size - overlap
    n = int(np.ceil((span - size) / step)) + 1
    return [lo + int(round(i * (span - size) / (n - 1))) for i in range(n)]


def ball_class_from_meta(sess) -> int | None:
    names = sess.get_modelmeta().custom_metadata_map.get("names")
    if not names:
        return None
    d = ast.literal_eval(names)
    for k, v in d.items():
        if str(v).lower() in ("sports ball", "ball"):
            return int(k)
    return None


class BoxDet:
    def __init__(self, path: str, provider: str, class_id: int | None):
        import onnxruntime as ort  # noqa: PLC0415

        prov = {
            "cpu": ["CPUExecutionProvider"],
            "dml": ["DmlExecutionProvider", "CPUExecutionProvider"],
            "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
        }[provider]
        self.sess = ort.InferenceSession(path, providers=prov)
        self.active = self.sess.get_providers()[0]
        inp = self.sess.get_inputs()[0]
        self.iname = inp.name
        self.size = int(inp.shape[-1])
        out = self.sess.get_outputs()[0].shape
        if len(out) != 3 or out[-1] != 6:
            raise SystemExit(
                f"{path}: output {out} is not an end-to-end [1,N,6] export"
            )
        self.cls = class_id if class_id is not None else ball_class_from_meta(self.sess)
        if self.cls is None:
            raise SystemExit(f"{path}: no ball class in metadata; pass --class-id")
        self.infer_s = 0.0
        self.calls = 0

    def run(self, chw: np.ndarray) -> np.ndarray:
        t = time.perf_counter()
        out = self.sess.run(None, {self.iname: chw[None]})[0][0]
        self.infer_s += time.perf_counter() - t
        self.calls += 1
        return out

    def ball_rows(self, out: np.ndarray, conf_min: float) -> np.ndarray:
        keep = (out[:, 5].round().astype(int) == self.cls) & (out[:, 4] >= conf_min)
        return out[keep]


def _dedupe(c: list[tuple], radius: float) -> list[tuple]:
    """Greedy by confidence: drop a candidate within ``radius`` px of a kept one (tile overlaps)."""
    kept: list[tuple] = []
    for x in sorted(c, key=lambda z: -z[2]):
        if all((x[0] - k[0]) ** 2 + (x[1] - k[1]) ** 2 > radius**2 for k in kept):
            kept.append(x)
    return kept


def detect_frame(det: BoxDet, bgr: np.ndarray, regime: str, band, args) -> list[tuple]:
    """All ball-class detections for one frame in source px: (x, y, conf, size, x1, y1, x2, y2)."""
    rgb = bgr[:, :, ::-1]
    h, w = rgb.shape[:2]
    res: list[tuple] = []

    def emit(rows, sx, sy, ox, oy, px=0.0, py=0.0):
        for x1, y1, x2, y2, cf, _ in rows:
            a1, b1 = (x1 - px) / sx + ox, (y1 - py) / sy + oy
            a2, b2 = (x2 - px) / sx + ox, (y2 - py) / sy + oy
            res.append(
                (
                    (a1 + a2) / 2,
                    (b1 + b2) / 2,
                    float(cf),
                    ((a2 - a1) + (b2 - b1)) / 2,
                    a1,
                    b1,
                    a2,
                    b2,
                )
            )

    if regime in ("halves", "whole"):
        parts = [(0, w)] if regime == "whole" else [(0, w // 2), (w // 2, w)]
        for x0, x1 in parts:
            chw, sc, px, py = letterbox(np.ascontiguousarray(rgb[:, x0:x1]), det.size)
            emit(det.ball_rows(det.run(chw), args.conf_min), sc, sc, x0, 0, px, py)
        return res
    # tiles: native resolution, grey pad when the band is shorter than the tile
    bx0, by0, bx1, by1 = band
    s = det.size
    for ty in tile_origins(by0, by1, s, args.overlap):
        for tx in tile_origins(bx0, bx1, s, args.overlap):
            crop = rgb[ty : min(ty + s, h), tx : min(tx + s, w)]
            buf = np.full((s, s, 3), 114, np.uint8)
            buf[: crop.shape[0], : crop.shape[1]] = crop
            chw = buf.transpose(2, 0, 1).astype(np.float32) / 255.0
            emit(det.ball_rows(det.run(chw), args.conf_min), 1.0, 1.0, tx, ty)
    return _dedupe(res, args.dedupe_px)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--game-dir", required=True)
    ap.add_argument(
        "--like",
        required=True,
        help="reference eval_detector dump: ef/GT/polygon copied",
    )
    ap.add_argument(
        "--model", action="append", required=True, help="tag=path.onnx (repeatable)"
    )
    ap.add_argument("--regime", action="append", choices=REGIMES, default=None)
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--provider", choices=("cpu", "dml", "cuda"), default="dml")
    ap.add_argument("--class-id", type=int, default=None)
    ap.add_argument(
        "--conf-min", type=float, default=0.01, help="keep detections >= this"
    )
    ap.add_argument(
        "--top-k", type=int, default=24, help="match eval_detector's candidate cap"
    )
    ap.add_argument("--overlap", type=int, default=128, help="tile overlap px")
    ap.add_argument("--dedupe-px", type=float, default=12.0)
    ap.add_argument("--far-margin", type=float, default=400.0)
    ap.add_argument(
        "--max-frames", type=int, default=None, help="first N ref frames only (timing)"
    )
    ap.add_argument("--no-hwaccel", action="store_true")
    ap.add_argument(
        "--save-frames",
        default=None,
        help="dir: also save these JPEG frames (comma list)",
    )
    ap.add_argument(
        "--save-list", default="", help="comma-separated global frames to save"
    )
    args = ap.parse_args()
    regimes = args.regime or list(REGIMES)

    import cv2  # noqa: PLC0415

    from training.data_prep.heatmap_dataset import _far_margin_polygon  # noqa: PLC0415
    from training.data_prep.segment_decode import (
        iter_frames_from_segments,  # noqa: PLC0415
    )
    from training.data_prep.warped_dataset import (
        resolve_video_rotation,  # noqa: PLC0415
    )

    with open(args.like, "rb") as fh:
        ref = pickle.load(fh)
    if ref.get("stabilize"):
        raise SystemExit("--like dump is wind-stabilized (GT shifted); use a raw dump")
    ef = list(ref["ef"])[: args.max_frames] if args.max_frames else list(ref["ef"])
    vdir = Path(args.game_dir)
    gj = json.loads((vdir / "game.json").read_text(encoding="utf-8", errors="ignore"))
    poly = np.asarray(gj["field_polygon"], float)
    if not np.allclose(poly, np.asarray(ref["polygon"], float)):
        raise SystemExit("game.json polygon differs from the --like dump's polygon")
    video = gj.get("combined_video")
    if not video or not Path(video).exists():
        cands = list(vdir.glob("combined*.mp4")) or list(vdir.glob("*-raw.mp4"))
        if not cands:
            raise SystemExit(f"no video found in {vdir}")
        video = str(cands[0])
    vrot = resolve_video_rotation(video, gj.get("video_rotation"))

    dets = {}
    for spec in args.model:
        tag, path = spec.split("=", 1)
        dets[tag] = BoxDet(path, args.provider, args.class_id)
        print(
            f"{tag}: input {dets[tag].size}, ball class {dets[tag].cls}, "
            f"provider {dets[tag].active}",
            flush=True,
        )
    far_poly = _far_margin_polygon(poly, args.far_margin)
    fp32 = far_poly.astype(np.float32).reshape(-1, 1, 2)

    out = {(t, r): {} for t in dets for r in regimes}
    boxes = {(t, r): {} for t in dets for r in regimes}
    times = {(t, r): 0.0 for t in dets for r in regimes}
    save = {int(x) for x in args.save_list.split(",") if x.strip()}
    band = None
    t0, dec_s, n = time.perf_counter(), 0.0, 0
    it = iter_frames_from_segments(
        Path(video).parent, gj["segments"], set(ef), vrot, hwaccel=not args.no_hwaccel
    )
    while True:
        td = time.perf_counter()
        try:
            f, img = next(it)
        except StopIteration:
            break
        dec_s += time.perf_counter() - td
        if band is None:
            h, w = img.shape[:2]
            x0, y0 = np.floor(far_poly.min(0)).astype(int)
            x1, y1 = np.ceil(far_poly.max(0)).astype(int)
            band = (max(0, x0), max(0, y0), min(w, x1), min(h, y1))
            print(f"frame {w}x{h}; tile band {band}", flush=True)
        if args.save_frames and f in save:
            Path(args.save_frames).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(
                str(Path(args.save_frames) / f"f{f}.jpg"),
                img,
                [cv2.IMWRITE_JPEG_QUALITY, 92],
            )
        for tag, det in dets.items():
            for r in regimes:
                tr = time.perf_counter()
                raw = detect_frame(det, img, r, band, args)
                times[(tag, r)] += time.perf_counter() - tr
                raw = [
                    c
                    for c in raw
                    if cv2.pointPolygonTest(fp32, (float(c[0]), float(c[1])), False)
                    >= 0
                ]
                raw.sort(key=lambda c: -c[2])
                out[(tag, r)][f] = [c[:4] for c in raw[: args.top_k]]
                boxes[(tag, r)][f] = [c[4:] + (c[2],) for c in raw[: args.top_k]]
        n += 1
        if n % 100 == 0:
            el = time.perf_counter() - t0
            print(
                f"  {n}/{len(ef)} frames, {el:.0f}s elapsed, decode {dec_s:.0f}s",
                flush=True,
            )
    missing = [f for f in ef if f not in out[next(iter(out))]]
    if missing:
        raise SystemExit(
            f"{len(missing)} reference frames not decoded (e.g. {missing[:5]})"
        )

    print(
        f"\ndecoded {n} frames in {dec_s:.1f}s ({n / max(dec_s, 1e-9):.2f} fps decode)"
    )
    for (tag, r), d in out.items():
        path = f"{args.out_prefix}{tag}_{r}.pkl"
        dump = {
            k: ref[k]
            for k in ("polygon", "ef", "gaps", "balls", "far_size_px", "stride")
        }
        if args.max_frames:
            dump["ef"] = ef
            dump["gaps"] = list(ref["gaps"])[: len(ef)]
        dump["cands"] = d
        dump["boxes"] = boxes[(tag, r)]
        dump["source"] = {
            "onnx": args.model,
            "regime": r,
            "conf_min": args.conf_min,
            "top_k": args.top_k,
            "like": args.like,
            "provider": dets[tag].active,
        }
        with open(path, "wb") as fh:
            pickle.dump(dump, fh)
        nc = sum(len(v) for v in d.values())
        print(
            f"{tag}/{r}: {nc} cands ({nc / max(len(d), 1):.2f}/frame); "
            f"detector {times[(tag, r)]:.1f}s = {len(d) / max(times[(tag, r)], 1e-9):.2f} fps "
            f"({dets[tag].active}) -> {path}",
            flush=True,
        )


if __name__ == "__main__":
    main()
