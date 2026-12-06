"""Per-device inference benchmark for the ball-detector architecture candidates (ONNX).

The product runs ONNX on the camera manager's own machine, so this times each candidate the way
the product would run it: one full 8K frame end to end (pre-processing, every tile, post-
processing) through onnxruntime (CPU / DirectML / CUDA) or OpenVINO (CPU / GPU), plus the pure
per-tile ``run`` latency, peak memory and model size. Speed does not depend on training, so
pretrained weights stand in for the fine-tuned arms (same graph, different values).

Subcommands::

    # ONNX exports (CPU torch is enough). Arms: heatmap (HeatmapNet checkpoint, via
    # export_ball_detector), rfdetr-small, rfdetr-base (rfdetr, 560 px), dfine-small (640 px).
    python -m training.cli.device_bench export --arm rfdetr-small --out models/
    python -m training.cli.device_bench export --arm heatmap --weights hn4_best.pt --out models/

    # one 8K frame (PNG/NPY + a JSON with field_polygon) -> results JSON line per (model, EP)
    python -m training.cli.device_bench run --model models/rfdetr-small.onnx \
        --frame frame.png --frame-json frame.json --ep dml --frames 10

Box arms tile ``clean_label_proposals.field_band_rect`` at 560 px / 64 overlap (the bake-off's
eval settings); D-FINE resizes each tile to 640. The heatmap arm goes through the product's
``HeatmapDetector`` (iso dewarp band, 3-frame stack, ``infer_band`` 2560/256, peaks).

The ``--fixed`` export option writes static-shape copies (heatmap: one band tile shape) for
runtimes that cannot take dynamic H/W (mobile delegates, ``onnxruntime_perf_test``).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import time
from pathlib import Path

import numpy as np

BOX_TILE = 560  # bake-off box-arm tile (detr_arms.TILE)
BOX_OVERLAP = 64
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


# ---------------------------------------------------------------------------
# export
# ---------------------------------------------------------------------------


def _stamp(path: Path, **meta) -> None:
    import onnx  # noqa: PLC0415

    m = onnx.load(str(path))
    for k, v in meta.items():
        p = m.metadata_props.add()
        p.key, p.value = f"bench_{k}", json.dumps(v)
    onnx.save(m, str(path))


def cmd_export(a) -> None:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    # RF-DETR and D-FINE weights come from detr_arms runs: only a published run's (or a
    # pretrained base) load, from a private copy of the checked bytes. Heatmap checkpoints
    # come from train_v4_heatmap, whose store checks guard their training.
    if a.arm.startswith("rfdetr"):
        from training.cli.detr_arms import (  # noqa: PLC0415
            checked_default_weights,
            checked_weights,
        )

        variant = {"rfdetr-small": "Small", "rfdetr-base": "Base"}[a.arm]
        # never an unchecked default: the pinned default bytes, or a published run
        cm = (
            checked_weights(a.weights)
            if a.weights
            else checked_default_weights(variant)
        )
        with cm as (path, _digest):
            _export(
                argparse.Namespace(
                    **{**vars(a), "weights": path, "pretrained_default": not a.weights}
                ),
                out,
            )
        return
    _export(a, out)  # D-FINE checks its source in _export; heatmap: see above


def _export(a, out: Path) -> None:
    if a.arm == "heatmap":
        import subprocess  # noqa: PLC0415
        import sys  # noqa: PLC0415

        dst = out / "heatmap.onnx"
        subprocess.run(
            [sys.executable, "-m", "training.cli.export_ball_detector"]
            + ["--ckpt", a.weights, "--out", str(dst)],
            check=True,
        )
        _stamp(dst, arm="heatmap")
        if a.fixed:
            _fix_shape(dst, out / "heatmap_fixed.onnx", a.fixed)
        return
    if a.arm.startswith("rfdetr"):
        import rfdetr  # noqa: PLC0415
        from rfdetr.assets.coco_classes import COCO_CLASSES  # noqa: PLC0415

        variant = {"rfdetr-small": "Small", "rfdetr-base": "Base"}[a.arm]
        cls = getattr(rfdetr, f"RFDETR{variant}")
        kw = {"pretrain_weights": a.weights}  # the checked private copy (cmd_export)
        # RF-DETR Small (patch 16 x 2 windows) only exports at multiples of 32, so 560 is refused;
        # --size 576 is the nearest exportable input (the tile is resized to it).
        size = a.size or BOX_TILE
        model = cls(resolution=size, device="cpu", **kw)
        tmp = out / f"_{a.arm}"
        got = Path(model.export(output_dir=str(tmp), shape=(size, size)))
        onnx_path = got if got.suffix == ".onnx" else next(tmp.rglob("*.onnx"))
        dst = out / f"{a.arm}.onnx"
        onnx_path.replace(dst)
        shutil.rmtree(tmp, ignore_errors=True)
        ball = (
            [k for k, v in COCO_CLASSES.items() if v == "sports ball"]
            if getattr(a, "pretrained_default", False)
            else None
        )
        _stamp(
            dst,
            arm=a.arm,
            input=size,
            norm="imagenet",
            boxes="cxcywh_norm",
            ball_classes=ball,
        )
        return
    if a.arm == "dfine-small":
        import torch  # noqa: PLC0415
        from transformers import (  # noqa: PLC0415
            AutoImageProcessor,
            AutoModelForObjectDetection,
        )

        from training.cli.detr_arms import (  # noqa: PLC0415
            DFINE_HUB_BASE,
            checked_model_source,
        )

        # the pinned hub base or a published run, as a private copy of checked bytes
        with checked_model_source(a.weights or DFINE_HUB_BASE) as src:
            proc = AutoImageProcessor.from_pretrained(src)
            model = AutoModelForObjectDetection.from_pretrained(src).eval()

        class _Wrap(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, x):
                o = self.m(pixel_values=x)
                return o.logits, o.pred_boxes

        size = proc.size.get("height", 640)
        # The encoder's sine position embedding is built at run time in float64, and ORT has no
        # double Cos kernel; the input size is fixed, so bake each layer's embedding in as a
        # float32 constant (identical values, no trig ops in the graph).
        from transformers.models.d_fine import modeling_d_fine as mdf  # noqa: PLC0415

        cache: dict = {}

        def _const_pe(self, width, height, device, dtype):
            key = (int(width), int(height))
            if key not in cache:
                cache[key] = mdf.build_2d_sinusoidal_position_embedding(
                    height=key[1],
                    width=key[0],
                    embed_dim=self.embed_dim,
                    temperature=self.temperature,
                    device=device,
                    dtype=torch.float32,
                ).unsqueeze(0)
            return cache[key].to(dtype)

        mdf.DFineSinePositionEmbedding.forward = _const_pe
        with torch.no_grad():
            model(pixel_values=torch.zeros(1, 3, size, size))
        dst = out / "dfine-small.onnx"
        torch.onnx.export(
            _Wrap(model),
            (torch.zeros(1, 3, size, size),),
            str(dst),
            input_names=["images"],
            output_names=["logits", "boxes"],
            opset_version=17,
            dynamo=False,
        )
        id2 = model.config.id2label
        ball = (
            None
            if a.weights
            else [int(k) for k, v in id2.items() if v == "sports ball"]
        )
        do_norm = bool(getattr(proc, "do_normalize", False))
        norm = "imagenet" if do_norm else "unit"
        _stamp(
            dst,
            arm="dfine-small",
            input=size,
            norm=norm,
            boxes="cxcywh_norm",
            ball_classes=ball,
            # the product's box-query detector reads means/stds from the metadata; D-FINE only
            # rescales to [0, 1], so without this it would apply ImageNet normalisation
            normalisation={
                "means": list(map(float, proc.image_mean)) if do_norm else [0.0] * 3,
                "stds": list(map(float, proc.image_std)) if do_norm else [1.0] * 3,
            },
        )
        return
    raise SystemExit(f"unknown arm {a.arm}")


def _fix_shape(src: Path, dst: Path, hw: list[int]) -> None:
    """Static ``1 x C x H x W`` copy of a dynamic-H/W model (for mobile runtimes)."""
    import onnx  # noqa: PLC0415
    from onnx import shape_inference  # noqa: PLC0415

    m = onnx.load(str(src))
    for vi in list(m.graph.input) + list(m.graph.output):
        dims = vi.type.tensor_type.shape.dim
        dims[2].dim_value, dims[3].dim_value = hw
    onnx.save(shape_inference.infer_shapes(m), str(dst))


# ---------------------------------------------------------------------------
# runtimes: an onnxruntime-session-shaped adapter so the product HeatmapDetector runs on any
# ---------------------------------------------------------------------------


class _Arg:
    def __init__(self, name, shape, type_="tensor(float)"):
        self.name, self.shape, self.type = name, shape, type_


class Runner:
    """``get_inputs() / get_outputs() / run(None, feed)`` over ORT or OpenVINO, timing each run."""

    def __init__(self, model: str, ep: str, threads: int = 0):
        self.ep, self.run_ms = ep, []
        if ep.startswith("ov-"):
            import openvino as ov  # noqa: PLC0415

            core = ov.Core()
            dev = ep[3:].upper()
            cfg = {"PERFORMANCE_HINT": "LATENCY"}
            if threads and dev == "CPU":
                cfg["INFERENCE_NUM_THREADS"] = threads
            m = core.read_model(model)
            self._ins = [
                _Arg(
                    p.get_any_name(),
                    [d if d.is_static else "d" for d in p.get_partial_shape()],
                )
                for p in m.inputs
            ]
            self._outs = [
                _Arg(
                    p.get_any_name(),
                    [d if d.is_static else "d" for d in p.get_partial_shape()],
                )
                for p in m.outputs
            ]
            for a in self._ins + self._outs:
                a.shape = [int(str(d)) if str(d).isdigit() else "d" for d in a.shape]
            self.req = core.compile_model(m, dev, cfg).create_infer_request()
            self.providers = [f"OpenVINO:{dev}"]
        else:
            import onnxruntime as ort  # noqa: PLC0415

            prov = {
                "cpu": ["CPUExecutionProvider"],
                "dml": ["DmlExecutionProvider", "CPUExecutionProvider"],
                "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
            }[ep]
            so = ort.SessionOptions()
            if threads:
                so.intra_op_num_threads = threads
            if ep == "dml":
                so.enable_mem_pattern = False
                so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            self.sess = ort.InferenceSession(model, so, providers=prov)
            self.providers = self.sess.get_providers()
            if self.providers[0] != prov[0]:
                raise SystemExit(f"{prov[0]} unavailable (got {self.providers})")
            self._ins, self._outs = self.sess.get_inputs(), self.sess.get_outputs()

    def assert_provider(self) -> None:
        """Call after a warm-up run. onnxruntime retries a session on CPU when the GPU EP fails
        at run time (e.g. a cuDNN build without the GPU's architecture) and only logs it, so
        a GPU number may silently be a CPU number."""
        if self.ep.startswith("ov-"):
            return
        now = self.sess.get_providers()
        if now[0] != self.providers[0]:
            raise SystemExit(f"{self.providers[0]} fell back to {now} at run time")

    def get_inputs(self):
        return self._ins

    def get_outputs(self):
        return self._outs

    def run(self, _names, feed):
        t = time.perf_counter()
        if self.ep.startswith("ov-"):
            res = self.req.infer(feed)
            out = [res[o] for o in self.req.model_outputs]
        else:
            out = self.sess.run(None, feed)
        self.run_ms.append(1000 * (time.perf_counter() - t))
        return out


def _meta(model: str) -> dict:
    import onnx  # noqa: PLC0415

    m = onnx.load(model, load_external_data=False)
    return {
        p.key[6:]: json.loads(p.value)
        for p in m.metadata_props
        if p.key.startswith("bench_")
    }


# ---------------------------------------------------------------------------
# per-frame pipelines
# ---------------------------------------------------------------------------


def _box_pipeline(runner: Runner, meta: dict, polygon, w: int, h: int):
    import cv2  # noqa: PLC0415

    from training.cli.clean_label_proposals import (  # noqa: PLC0415
        field_band_rect,
        tiles,
    )

    size = int(meta["input"])
    rect = field_band_rect(polygon, w, h)
    tl = tiles(rect, BOX_TILE, BOX_OVERLAP)
    name = runner.get_inputs()[0].name
    ball = meta.get("ball_classes")
    imagenet = meta.get("norm") == "imagenet"

    def run(bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rows = []
        for x, y in tl:
            crop = rgb[y : y + BOX_TILE, x : x + BOX_TILE]
            if size != BOX_TILE:
                crop = cv2.resize(crop, (size, size), interpolation=cv2.INTER_LINEAR)
            t = crop.astype(np.float32) / 255.0
            if imagenet:
                t = (t - IMAGENET_MEAN) / IMAGENET_STD
            boxes, logits = _split(runner.run(None, {name: t.transpose(2, 0, 1)[None]}))
            lg = logits[0] if ball is None else logits[0][:, ball]
            score = 1.0 / (1.0 + np.exp(-lg.max(axis=1)))
            keep = np.flatnonzero(score >= 0.05)
            for i in keep[np.argsort(-score[keep])][:24]:
                cx, cy, bw, bh = boxes[0, i] * BOX_TILE
                rows.append((x + cx, y + cy, float(score[i]), float(max(bw, bh))))
        return rows

    return run, len(tl)


def _split(outs):
    """(boxes [1,N,4], logits [1,N,C]) whatever order the export emitted them in."""
    a, b = outs[0], outs[1]
    return (a, b) if a.shape[-1] == 4 else (b, a)


def _heatmap_pipeline(
    runner: Runner, polygon, w: int, h: int, tile_w: int | None = None
):
    from video_grouper.inference.ball_detector import (  # noqa: PLC0415
        TILE_OVERLAP,
        TILE_W,
        DetectorConfig,
        DetectorFrame,
        HeatmapDetector,
    )

    tile_w = tile_w or TILE_W
    cfg = DetectorConfig(
        polygon=np.asarray(polygon, float), src_w=w, src_h=h, tile_w=tile_w
    )
    det = HeatmapDetector(runner, cfg)
    band_w = det.mask.shape[1]
    n_tiles = 1 + max(0, int(np.ceil((band_w - tile_w) / (tile_w - TILE_OVERLAP))))
    state = {"i": 0}

    def run(bgr):
        state["i"] += 1
        return det.detect(DetectorFrame(bgr, state["i"], state["i"] / 30.0))

    return run, n_tiles, det.mask.shape


def _peak_mb() -> tuple[float, float]:
    import psutil  # noqa: PLC0415

    mi = psutil.Process().memory_info()
    peak = getattr(mi, "peak_wset", None) or mi.rss
    return round(mi.rss / 1e6), round(peak / 1e6)


def cmd_run(a) -> None:
    import cv2  # noqa: PLC0415

    fj = json.loads(Path(a.frame_json).read_text())
    polygon = fj["field_polygon"]
    bgr = np.load(a.frame) if a.frame.endswith(".npy") else cv2.imread(a.frame)
    h, w = bgr.shape[:2]
    base_rss, _ = _peak_mb()
    meta = _meta(a.model)
    t0 = time.perf_counter()
    runner = Runner(a.model, a.ep, a.threads)
    load_s = time.perf_counter() - t0
    arm = meta.get("arm")
    if arm is None:
        # an unstamped model (e.g. a product heatmap export): tell the family from its outputs
        shapes = [list(o.shape or []) for o in runner.get_outputs()]
        box = len(shapes) == 2 and any(len(s) == 3 and s[-1] == 4 for s in shapes)
        arm = Path(a.model).stem if box else "heatmap"
    extra = {}
    if arm == "heatmap":
        fn, n_tiles, band = _heatmap_pipeline(runner, polygon, w, h, a.tile_w)
        extra["tile_w"] = a.tile_w or "product"
        extra["band_hw"] = list(band)
    else:
        fn, n_tiles = _box_pipeline(runner, meta, polygon, w, h)
    for _ in range(max(1, a.warmup)):
        fn(bgr)
    runner.assert_provider()
    runner.run_ms.clear()
    frame_ms = []
    for _ in range(a.frames):
        t = time.perf_counter()
        n_det = len(fn(bgr))
        frame_ms.append(1000 * (time.perf_counter() - t))
    rss, peak = _peak_mb()
    run_ms = np.asarray(runner.run_ms)
    res = {
        "host": platform.node(),
        "arm": arm,
        "model": Path(a.model).name,
        "model_mb": round(os.path.getsize(a.model) / 1e6, 1),
        "ep": a.ep,
        "providers": runner.providers[:1],
        "threads": a.threads or "default",
        "tiles_per_frame": n_tiles,
        "frames": a.frames,
        "frame_ms_median": round(float(np.median(frame_ms)), 1),
        "frame_ms_min": round(float(np.min(frame_ms)), 1),
        "tile_ms_median": round(float(np.median(run_ms)), 2),
        "infer_share": round(float(run_ms.sum() / np.sum(frame_ms)), 3),
        "fps": round(1000.0 / float(np.median(frame_ms)), 2),
        "session_load_s": round(load_s, 1),
        "rss_mb_base": base_rss,
        "peak_mb": peak,
        "n_det_last": n_det,
        **extra,
    }
    print(json.dumps(res), flush=True)
    if a.out:
        with open(a.out, "a") as f:
            f.write(json.dumps(res) + "\n")


def cmd_tile(a) -> None:
    """Pure per-tile ``run`` latency on a zero input (no frame, no pre/post) -- quick EP/thread
    sweeps and the same number ``onnxruntime_perf_test`` / ``benchmark_model`` give on a phone."""
    runner = Runner(a.model, a.ep, a.threads)
    inp = runner.get_inputs()[0]
    shape = [
        1,
        *(
            d if isinstance(d, int) else v
            for d, v in zip(inp.shape[1:], (0, *a.hw), strict=False)
        ),
    ]
    x = np.zeros(shape, np.float32)
    for _ in range(max(1, a.warmup)):
        runner.run(None, {inp.name: x})
    runner.assert_provider()
    runner.run_ms.clear()
    for _ in range(a.iters):
        runner.run(None, {inp.name: x})
    _, peak = _peak_mb()
    res = {
        "host": platform.node(),
        "model": Path(a.model).name,
        "ep": a.ep,
        "threads": a.threads or "default",
        "input": shape,
        "tile_ms_median": round(float(np.median(runner.run_ms)), 2),
        "tile_ms_min": round(float(np.min(runner.run_ms)), 2),
        "peak_mb": peak,
    }
    print(json.dumps(res), flush=True)
    if a.out:
        with open(a.out, "a") as f:
            f.write(json.dumps(res) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument(
        "--arm",
        required=True,
        choices=("heatmap", "rfdetr-small", "rfdetr-base", "dfine-small"),
    )
    e.add_argument("--weights", default=None)
    e.add_argument("--out", required=True)
    e.add_argument(
        "--size", type=int, default=None, help="RF-DETR input px (default 560)"
    )
    e.add_argument("--fixed", type=int, nargs=2, default=None, metavar=("H", "W"))
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--frame", required=True, help="8K BGR frame (.png or .npy)")
    r.add_argument("--frame-json", required=True, help="JSON with field_polygon")
    r.add_argument(
        "--ep", default="cpu", choices=("cpu", "dml", "cuda", "ov-cpu", "ov-gpu")
    )
    r.add_argument("--threads", type=int, default=0)
    r.add_argument("--warmup", type=int, default=2)
    r.add_argument("--frames", type=int, default=5)
    r.add_argument("--out", default=None, help="append the result line to this JSONL")
    r.add_argument(
        "--tile-w",
        type=int,
        default=None,
        help="heatmap band tile width (default: the product's TILE_W); smaller = less memory",
    )
    t = sub.add_parser("tile")
    t.add_argument("--model", required=True)
    t.add_argument(
        "--ep", default="cpu", choices=("cpu", "dml", "cuda", "ov-cpu", "ov-gpu")
    )
    t.add_argument("--threads", type=int, default=0)
    t.add_argument(
        "--hw", type=int, nargs=2, default=[1552, 2560], help="dynamic H W (heatmap)"
    )
    t.add_argument("--warmup", type=int, default=2)
    t.add_argument("--iters", type=int, default=10)
    t.add_argument("--out", default=None)
    a = ap.parse_args()
    {"export": cmd_export, "run": cmd_run, "tile": cmd_tile}[a.cmd](a)


if __name__ == "__main__":
    main()
