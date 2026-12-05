"""EXP-DEV-4: what one frame of B's tiles costs on an integrated-GPU laptop, and what it loses.

B (RF-DETR Small) runs on the field band cut into tiles (``detr_detector``). This tool measures
the runtime side of that (batching, precision, GPU-side pre-processing, tile geometry) through
OpenVINO, and scores each variant on real labelled frames against the fp32 product geometry.

Subcommands::

    # B variants from one checkpoint: static batch, input shape, queries, decoder layers
    python -m training.cli.tile_runtime_bench export --weights ckpt.pth --batch 4 --out b4.onnx

    # frame set: field-band crops of human-labelled frames of one game (run where the video is)
    python -m training.cli.tile_runtime_bench frames --game-dir "F:/.../game" --n 300 --out frames/

    # accuracy of one variant on the frame set (candidates JSON + top-1/top-5 within 10 px)
    python -m training.cli.tile_runtime_bench acc --model b4.onnx --frames frames/ --ppp \
        --geom fit --rows 4 --cols 14 --poly --out acc.json

    # end to end on this machine: PyAV decode of every frame, tiling, inference, post, overlapped
    python -m training.cli.tile_runtime_bench e2e --model b4.onnx --clip clip.mp4 \
        --frame-json frame.json --ppp --stride 4

Geometry: ``product`` is ``detr_detector.tile_origins`` (560 px, overlap 64); ``fit`` spreads
``rows`` x ``cols`` tiles evenly over the band (or as few as keep ``overlap`` px); ``--poly``
drops tiles that miss the field polygon (dilated 40 px, and 160 px upward for airborne balls).
``--ppp`` feeds uint8 tiles at source size and does the resize and normalisation on the device.
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import shutil
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from video_grouper.inference.detr_detector import (
    MERGE_RADIUS,
    SCORE_FLOOR,
    TOP_K,
    decode,
    field_band_rect,
    merge,
    tile_origins,
)

MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255
HIT_PX = 10.0


# --------------------------------------------------------------------------- geometry
def fit_axis(a0: int, a1: int, tile: int, min_ov: int, n: int = 0) -> list[int]:
    length = a1 - a0
    if length <= tile:
        return [a0]
    n = n or math.ceil((length - min_ov) / (tile - min_ov))
    step = (length - tile) / (n - 1)
    return [a0 + round(i * step) for i in range(n)]


def keep_mask(poly, w: int, h: int, above: int = 160, side: int = 40) -> np.ndarray:
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.asarray(poly).astype(np.int32)], 1)
    m = cv2.dilate(m, np.ones((2 * side + 1, 2 * side + 1), np.uint8))
    out = m.copy()
    for s in range(1, above + 1, 8):
        out[:-s] |= m[s:]
    return out


def origins(a, poly, w: int = 7680, h: int = 2160):
    rect = field_band_rect(poly, w, h)
    x0, y0, x1, y1 = rect
    if a.geom == "product":
        o = tile_origins(rect, a.tile, a.overlap)
    else:
        o = [
            (x, y)
            for y in fit_axis(y0, y1, a.tile, a.overlap, a.rows)
            for x in fit_axis(x0, x1, a.tile, a.overlap, a.cols)
        ]
    if a.poly:
        k = keep_mask(poly, w, h)
        o = [(x, y) for x, y in o if k[y : y + a.tile, x : x + a.tile].any()]
    return rect, o


# --------------------------------------------------------------------------- runtime
def compile_b(model: str, device: str, prec: str, tile: int, ppp: bool):
    """(compiled model, batch, input hw, boxes-output index)."""
    import openvino as ov  # noqa: PLC0415

    core = ov.Core()
    m = core.read_model(model)
    batch, _, h, w = list(m.inputs[0].get_shape())
    if ppp:
        from openvino.preprocess import (  # noqa: PLC0415
            PrePostProcessor,
            ResizeAlgorithm,
        )

        p = PrePostProcessor(m)
        p.input().tensor().set_element_type(ov.Type.u8).set_layout(
            ov.Layout("NHWC")
        ).set_shape([batch, tile, tile, 3])
        p.input().model().set_layout(ov.Layout("NCHW"))
        p.input().preprocess().convert_element_type(ov.Type.f32).resize(
            ResizeAlgorithm.RESIZE_LINEAR
        ).mean(MEAN.tolist()).scale(STD.tolist())
        m = p.build()
    cm = core.compile_model(m, device, {"INFERENCE_PRECISION_HINT": prec})
    bo = 0 if cm.outputs[0].get_partial_shape()[-1].get_length() == 4 else 1
    return cm, batch, (h, w), bo


def tile_blobs(rgb, offs, org, tile: int, hw, ppp: bool, batch: int) -> np.ndarray:
    """Tiles of ``rgb`` (whose top-left is at ``offs`` in frame px), padded to the batch."""
    out = []
    for x, y in org:
        t = rgb[y - offs[1] : y - offs[1] + tile, x - offs[0] : x - offs[0] + tile]
        if t.shape[0] < tile or t.shape[1] < tile:
            t = cv2.copyMakeBorder(
                t, 0, tile - t.shape[0], 0, tile - t.shape[1], cv2.BORDER_CONSTANT
            )
        if not ppp:
            t = cv2.resize(t, (hw[1], hw[0]), interpolation=cv2.INTER_LINEAR)
            t = ((t.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1)
        out.append(t)
    b = np.stack(out)
    pad = (-len(b)) % batch
    if pad:
        b = np.concatenate([b, np.zeros((pad, *b.shape[1:]), b.dtype)])
    return b


def rows_from(bx, lg, org, start: int, batch: int, tile: int, limits) -> list:
    rows = []
    for j in range(batch):
        if start + j >= len(org):
            break
        x, y = org[start + j]
        tw, th = limits[start + j] if limits else (tile, tile)
        rows += [
            (x + cx, y + cy, s, d)
            for cx, cy, s, d in decode(bx[j], lg[j], tile, SCORE_FLOOR)
            if cx < tw and cy < th
        ]
    return rows


# --------------------------------------------------------------------------- export
def cmd_export(a) -> None:
    import rfdetr  # noqa: PLC0415

    m = rfdetr.RFDETRSmall(
        resolution=a.res or a.h, device="cpu", pretrain_weights=a.weights, num_classes=1
    )
    net = m.model.model
    if a.queries != 300:
        net.num_queries = net.transformer.num_queries = a.queries
    if a.layers != 3:
        d = net.transformer.decoder
        d.layers = d.layers[: a.layers]
        net.transformer.dec_layers = a.layers
    tmp = Path(a.out).with_suffix(".d")
    got = Path(
        m.export(
            output_dir=str(tmp), shape=(a.h, a.w), batch_size=a.batch, verbose=False
        )
    )
    src = got if got.suffix == ".onnx" else next(tmp.rglob("*.onnx"))
    shutil.move(str(src), a.out)
    shutil.rmtree(tmp, ignore_errors=True)
    print("exported", a.out)


# --------------------------------------------------------------------------- frames
def cmd_frames(a) -> None:
    from training.data_prep.segment_decode import (
        iter_frames_from_segments,  # noqa: PLC0415
    )

    gd, out = Path(a.game_dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    gj = json.loads((gd / "game.json").read_text(encoding="utf-8"))
    offs = {s["seg"]: int(s["global_offset"]) for s in gj["segments"]}
    balls = {}
    for ln in (gd / "ball_labels.jsonl").read_text(encoding="utf-8").splitlines():
        o = json.loads(ln) if ln.strip() else {}
        if o.get("src") == "human" and o.get("seg") in offs and o.get("a") == "ball":
            if o.get("p") is not None:
                balls[offs[o["seg"]] + int(o["f"])] = (
                    float(o["p"][0]),
                    float(o["p"][1]),
                )
    x0, y0, x1, y1 = rect = field_band_rect(gj["field_polygon"], a.w, a.h)
    inb = sorted(g for g, (x, y) in balls.items() if x0 <= x < x1 and y0 <= y < y1)
    pick = inb[:: max(1, len(inb) // a.n)][: a.n]
    meta = {"rect": rect, "polygon": gj["field_polygon"], "game": gd.name, "frames": {}}
    for g, bgr in iter_frames_from_segments(
        gd,
        gj["segments"],
        pick,
        gj.get("video_rotation", 0),
        hwaccel=False,
        strict=True,
    ):
        cv2.imwrite(
            str(out / f"{g}.png"), bgr[y0:y1, x0:x1], [cv2.IMWRITE_PNG_COMPRESSION, 1]
        )
        meta["frames"][g] = balls[g]
    (out / "meta.json").write_text(json.dumps(meta))
    print("frames", len(meta["frames"]), "of", len(inb), "labelled in band")


# --------------------------------------------------------------------------- acc
def score(cands: dict, truth: dict) -> dict:
    t1 = t5 = 0
    for g, c in cands.items():
        gx, gy = truth[g]
        hit = [math.hypot(x - gx, y - gy) <= HIT_PX for x, y, *_ in c]
        t1 += any(hit[:1])
        t5 += any(hit[:5])
    n = len(cands)
    return {"n": n, "top1": round(t1 / n, 4), "top5": round(t5 / n, 4)}


def cmd_acc(a) -> None:
    fd = Path(a.frames)
    meta = json.loads((fd / "meta.json").read_text())
    rect, org = origins(a, meta["polygon"])
    cm, batch, hw, bo = compile_b(a.model, a.device, a.prec, a.tile, a.ppp)
    rq = cm.create_infer_request()
    lim = [(min(a.tile, rect[2] - x), min(a.tile, rect[3] - y)) for x, y in org]
    res, t0 = {}, time.time()
    for g in list(meta["frames"])[: a.n]:
        band = cv2.cvtColor(cv2.imread(str(fd / f"{g}.png")), cv2.COLOR_BGR2RGB)
        blobs = tile_blobs(band, rect[:2], org, a.tile, hw, a.ppp, batch)
        rows = []
        for i in range(0, len(blobs), batch):
            r = rq.infer({0: np.ascontiguousarray(blobs[i : i + batch])})
            rows += rows_from(
                r[cm.outputs[bo]], r[cm.outputs[1 - bo]], org, i, batch, a.tile, lim
            )
        res[g] = merge(rows, MERGE_RADIUS, TOP_K)
    out = {
        "args": vars(a),
        "tiles": len(org),
        "s_per_frame": (time.time() - t0) / len(res),
    }
    Path(a.out).write_text(json.dumps({**out, "cands": res}))
    print(json.dumps({**out, **score(res, meta["frames"])}))


# --------------------------------------------------------------------------- e2e
def cmd_e2e(a) -> None:
    import av  # noqa: PLC0415
    import openvino as ov  # noqa: PLC0415

    poly = json.loads(Path(a.frame_json).read_text())["field_polygon"]
    _, org = origins(a, poly)
    if a.ntiles:  # tracked-tile stand-in: a contiguous block of tiles
        org = org[len(org) // 2 - a.ntiles // 2 :][: a.ntiles]
    cm, batch, hw, bo = compile_b(a.model, "GPU", "f16", a.tile, a.ppp)
    fq, bq = queue.Queue(4), queue.Queue(8)
    total = a.frames + 4  # the first 4 detected frames are warm-up

    def decoder():
        sent = 0
        while sent < total:
            with av.open(a.clip) as c:
                s = c.streams.video[0]
                s.thread_type = "AUTO"
                for i, f in enumerate(c.decode(s)):
                    if i % a.stride == 0:
                        fq.put((sent, f.to_ndarray(format="rgb24")))
                        sent += 1
                        if sent >= total:
                            break
        for _ in range(a.prep_threads):
            fq.put(None)

    def prep():
        while (it := fq.get()) is not None:
            bq.put((it[0], tile_blobs(it[1], (0, 0), org, a.tile, hw, a.ppp, batch)))
        bq.put(None)

    rows, pending, done = {}, {}, {}
    lock = threading.Lock()

    def cb(req, ud):
        k, j0 = ud
        got = rows_from(
            req.get_output_tensor(bo).data,
            req.get_output_tensor(1 - bo).data,
            org,
            j0,
            batch,
            a.tile,
            None,
        )
        with lock:
            rows.setdefault(k, []).extend(got)
            pending[k] -= 1
            if pending[k] == 0:
                merge(rows.pop(k), MERGE_RADIUS, TOP_K)
                done[k] = time.perf_counter()

    ths = [threading.Thread(target=decoder, daemon=True)]
    ths += [threading.Thread(target=prep, daemon=True) for _ in range(a.prep_threads)]
    for t in ths:
        t.start()
    iq = ov.AsyncInferQueue(cm, a.nreq)
    iq.set_callback(cb)
    ended = 0
    while ended < a.prep_threads:
        it = bq.get()
        if it is None:
            ended += 1
            continue
        k, blobs = it
        n = len(blobs) // batch
        with lock:
            pending[k] = n
        for i in range(n):
            iq.start_async(
                {0: np.ascontiguousarray(blobs[i * batch : (i + 1) * batch])},
                (k, i * batch),
            )
    iq.wait_all()
    ts = sorted(done.values())[4:]
    spf = (ts[-1] - ts[0]) / (len(ts) - 1)
    print(
        json.dumps(
            {
                "model": Path(a.model).name,
                "tiles": len(org),
                "stride": a.stride,
                "ppp": a.ppp,
                "s_per_detected_frame": round(spf, 3),
            }
        )
    )


def _geom_args(p) -> None:
    p.add_argument("--geom", default="product", choices=("product", "fit"))
    p.add_argument("--tile", type=int, default=560, help="source px per tile")
    p.add_argument(
        "--overlap", type=int, default=64, help="product overlap / fit minimum"
    )
    p.add_argument("--rows", type=int, default=0)
    p.add_argument("--cols", type=int, default=0)
    p.add_argument("--poly", action="store_true")
    p.add_argument(
        "--ppp", action="store_true", help="resize + normalise on the device"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--weights", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--h", type=int, default=512)
    e.add_argument("--w", type=int, default=512)
    e.add_argument("--res", type=int, default=0, help="model resolution (default: --h)")
    e.add_argument("--batch", type=int, default=1)
    e.add_argument("--queries", type=int, default=300)
    e.add_argument("--layers", type=int, default=3)
    f = sub.add_parser("frames")
    f.add_argument("--game-dir", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--n", type=int, default=300)
    f.add_argument("--w", type=int, default=7680)
    f.add_argument("--h", type=int, default=2160)
    c = sub.add_parser("acc")
    c.add_argument("--model", required=True)
    c.add_argument("--frames", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--device", default="GPU")
    c.add_argument("--prec", default="f16")
    c.add_argument("--n", type=int, default=300)
    _geom_args(c)
    r = sub.add_parser("e2e")
    r.add_argument("--model", required=True)
    r.add_argument("--clip", required=True)
    r.add_argument("--frame-json", required=True, help="JSON with field_polygon")
    r.add_argument("--stride", type=int, default=4)
    r.add_argument("--frames", type=int, default=12)
    r.add_argument("--ntiles", type=int, default=0)
    r.add_argument("--nreq", type=int, default=2)
    r.add_argument("--prep-threads", type=int, default=2)
    _geom_args(r)
    a = ap.parse_args()
    {"export": cmd_export, "frames": cmd_frames, "acc": cmd_acc, "e2e": cmd_e2e}[a.cmd](
        a
    )


if __name__ == "__main__":
    main()
