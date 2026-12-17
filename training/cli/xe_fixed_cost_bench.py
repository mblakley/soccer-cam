"""Fixed per-frame costs of ball_detect on a laptop GPU (2026-12-17): motion, decode, fp16 models.

Each command writes one JSON stamped with the code commit and model digests (see
detect_speed_bench.provenance). Medians drop the first ``--warmup`` calls.

``motion``  the shipped Y-plane estimator against cheaper variants on one clip: ``half`` (patches
            at half resolution, standard limits), ``skip2`` (every 2nd frame measured, the delta
            split evenly over the skipped frame) and ``half_skip2``. Reports consume ms per frame
            (total consume time over all frames) and each variant's sampling_affine error
            against ``full``.
``decode``  software decode against PyAV hardware decode (``--hwaccel``, e.g. d3d11va): ms per
            frame, bgr24 conversion per sample, and the luma difference per frame.
``models``  fp32 against fp16 sessions of B, Near and person on the clip's sampled frames,
            interleaved per frame: ms per call and candidate parity on the TOLERANCE.md rule
            (S:/perf-dml-20261216/TOLERANCE.md; person boxes: edges within 2 px, conf within 0.02).
``fp16``    writes an fp16 copy of an ONNX model (fp32 inputs and outputs), optionally keeping
            the first and last ``--keep-fp32`` nodes in fp32.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from training.cli.detect_speed_bench import (
    match,
    near_rows,
    open_session,
    provenance,
    sha256,
)
from video_grouper.utils.video_rotation import refuse_rotated


def stats(values, warmup: int) -> dict:
    a = np.asarray(values, float)
    w = a[warmup:] if len(a) > warmup + 50 else a
    if not len(w):
        return {"n": 0}
    return {
        "n_all": int(len(a)),
        "n": int(len(w)),
        "median_ms": round(1000 * float(np.median(w)), 2),
        "mean_ms": round(1000 * float(w.mean()), 2),
        "p10_ms": round(1000 * float(np.percentile(w, 10)), 2),
        "p90_ms": round(1000 * float(np.percentile(w, 90)), 2),
    }


def load_polygon(path) -> np.ndarray:
    return np.asarray(
        json.loads(Path(path).read_bytes())["polygon"], np.float32
    ).reshape(-1, 2)


def write(out, res) -> None:
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1, default=str))
    print(
        json.dumps({k: v for k, v in res.items() if k != "provenance"}, default=str),
        flush=True,
    )


# --------------------------------------------------------------------------- motion


def cmd_motion(a) -> None:
    import av  # noqa: PLC0415

    from video_grouper.pipeline.steps import motion_analysis as M  # noqa: PLC0415

    polygon = load_polygon(a.polygon)
    results, affines = {}, {}
    for name in a.variants.split(","):
        est = M.MotionEstimator(
            polygon, M.MotionAnalysisConfig(), a.video, phase_workers=a.phase_workers
        )
        if name.startswith("half"):
            est.scale = 0.5  # patches at half resolution; limits stay "standard"
        skip = 2 if name.endswith("skip2") else 1
        pending = 0  # frames since the last measured one, still waiting for a delta
        times = []
        with av.open(a.video) as c:
            st = c.streams.video[0]
            st.thread_type, st.thread_count = "AUTO", a.decode_threads
            for i, frame in enumerate(c.decode(st)):
                t = time.perf_counter()
                if i % skip == 0:
                    est.consume(frame, i)
                    if pending:
                        # Split the measured delta evenly over the skipped frames and this one.
                        d = np.asarray(est.deltas[-1]) / (pending + 1)
                        for k in range(pending + 1):
                            est.deltas[-1 - k] = tuple(float(v) for v in d)
                    pending = 0
                else:
                    if est.time_base is None:
                        est._set_geometry(frame.width, frame.height, frame.time_base)
                    est.points.append(frame.pts)
                    est.deltas.append((0.0, 0.0, 0.0, 0.0))
                    pending += 1
                times.append(time.perf_counter() - t)
        motion = est.finish("bench")
        est.close()
        affines[name] = np.asarray([f.sampling_affine for f in motion.frames], float)
        results[name] = {
            "consume_all_frames": stats(times, a.warmup),
            "ms_per_frame_total": round(1000 * float(np.sum(times)) / len(times), 2),
            "frames": len(times),
        }
    ref = affines[a.variants.split(",")[0]]
    for name, aff in affines.items():
        d = np.abs(aff - ref)
        t = np.hypot(d[:, 0, 2], d[:, 1, 2])
        results[name]["error_vs_ref"] = {
            "translation_px_max": round(float(t.max()), 3),
            "translation_px_p99": round(float(np.percentile(t, 99)), 3),
            "translation_px_median": round(float(np.median(t)), 3),
            "linear_max": float(d[:, :, :2].max()),
        }
    write(
        a.output,
        {
            "video": a.video,
            "video_sha256": sha256(a.video),
            "reference": a.variants.split(",")[0],
            "phase_workers": a.phase_workers,
            "variants": results,
            "provenance": provenance({}),
        },
    )


# --------------------------------------------------------------------------- decode


def _luma(frame) -> np.ndarray:
    plane = frame.planes[0]
    y = np.frombuffer(plane, np.uint8).reshape(plane.height, plane.line_size)
    return y[:, : frame.width]


def cmd_decode(a) -> None:
    import av  # noqa: PLC0415

    def run(hw: str | None):
        acc = (
            av.codec.hwaccel.HWAccel(hw, allow_software_fallback=False) if hw else None
        )
        lumas, times, conv, fmt = [], [], [], None
        with av.open(a.video, hwaccel=acc) if acc else av.open(a.video) as c:
            st = c.streams.video[0]
            if acc is None:
                st.thread_type, st.thread_count = "AUTO", a.decode_threads
            t = time.perf_counter()
            for i, f in enumerate(c.decode(st)):
                times.append(time.perf_counter() - t)
                if i == 0:
                    refuse_rotated(f, a.video)
                fmt = f.format.name
                if i % 4 == 0:
                    t1 = time.perf_counter()
                    f.to_ndarray(format="bgr24")
                    conv.append(time.perf_counter() - t1)
                lumas.append(_luma(f).copy() if a.compare else None)
                t = time.perf_counter()
        return lumas, times, conv, fmt

    sw = run(None)
    hw = run(a.hwaccel)
    res = {
        "video": a.video,
        "video_sha256": sha256(a.video),
        "software": {
            "format": sw[3],
            "frames": len(sw[1]),
            "threads": a.decode_threads,
            "decode_per_frame": stats(sw[1], a.warmup),
            "ms_per_frame_total": round(1000 * sum(sw[1]) / len(sw[1]), 2),
            "bgr24_per_sample": stats(sw[2], 10),
        },
        "hardware": {
            "hwaccel": a.hwaccel,
            "format": hw[3],
            "frames": len(hw[1]),
            "decode_per_frame": stats(hw[1], a.warmup),
            "ms_per_frame_total": round(1000 * sum(hw[1]) / len(hw[1]), 2),
            "bgr24_per_sample": stats(hw[2], 10),
        },
    }
    if a.compare and len(sw[0]) == len(hw[0]):
        diffs = [
            np.abs(x.astype(np.int16) - y.astype(np.int16))
            for x, y in zip(sw[0], hw[0], strict=False)
        ]
        mse = np.asarray([float((d.astype(np.float64) ** 2).mean()) for d in diffs])
        res["luma_compare"] = {
            "frames_identical": int(sum(int(d.max()) == 0 for d in diffs)),
            "max_abs": int(max(int(d.max()) for d in diffs)),
            "mean_abs": round(float(np.mean([d.mean() for d in diffs])), 4),
            "psnr_db_min": None
            if mse.max() == 0
            else round(float(10 * np.log10(255**2 / mse.max())), 2),
        }
    elif a.compare:
        res["luma_compare"] = {"error": "frame counts differ"}
    res["provenance"] = provenance({})
    write(a.output, res)


# --------------------------------------------------------------------------- models


def person_match(ref, new, px=2.0, dc=0.02, band=(0.28, 0.32)):
    """Person boxes [x1, y1, x2, y2, conf, ...]: every reference box outside the threshold band
    has a partner with each edge within px and conf within dc; same for boxes only in ``new``."""
    used, miss = set(), 0
    for r in ref:
        cand = [
            j
            for j, s in enumerate(new)
            if j not in used
            and max(abs(r[k] - s[k]) for k in range(4)) <= px
            and abs(r[4] - s[4]) <= dc
        ]
        if cand:
            used.add(cand[0])
        elif not band[0] <= r[4] <= band[1]:
            miss += 1
    extra = sum(
        1 for j, s in enumerate(new) if j not in used and not band[0] <= s[4] <= band[1]
    )
    return miss, extra


def cmd_models(a) -> None:
    import av  # noqa: PLC0415

    from video_grouper.inference import detr_detector as D  # noqa: PLC0415
    from video_grouper.inference import near_detector as N  # noqa: PLC0415
    from video_grouper.inference.ball_detector import (  # noqa: PLC0415
        DetectorConfig,
        DetectorFrame,
    )
    from video_grouper.inference.near_detector import NearBallDetector  # noqa: PLC0415
    from video_grouper.inference.person_tiles import (
        TiledPersonDetector,  # noqa: PLC0415
    )

    polygon = load_polygon(a.polygon)
    frames = []
    with av.open(a.video) as c:
        st = c.streams.video[0]
        st.thread_type = "AUTO"
        for i, f in enumerate(c.decode(st)):
            if i == 0:
                refuse_rotated(f, a.video)
            if i % 4 == 0:
                frames.append(f.to_ndarray(format="bgr24"))
    H, W = frames[0].shape[:2]
    res = {
        "video": a.video,
        "video_sha256": sha256(a.video),
        "samples": len(frames),
        "parts": {},
    }
    pairs = [p.split("=") for p in a.pairs.split(",")]
    for kind, paths in pairs:
        f32, f16 = paths.split("|")
        dets = {}
        for tag, path in (("fp32", f32), ("fp16", f16)):
            s = open_session(Path(path), a.provider)
            if kind == "B":
                d = D.DetrBoxDetector(s, DetectorConfig(polygon, W, H, stride=1))
                dets[tag] = lambda bgr, d=d: [
                    list(r) for r in d.detect(DetectorFrame(bgr, 0, 0.0))
                ]
            elif kind == "near":
                d = NearBallDetector(s, (W, H), polygon)
                dets[tag] = lambda bgr, d=d: near_rows(d, bgr, N)
            else:
                d = TiledPersonDetector(s, polygon, W, H)
                dets[tag] = lambda bgr, d=d: [
                    list(map(float, b)) for b in d.detect(bgr)
                ]
        n = min(len(frames), a.max_samples.get(kind, len(frames)))
        times = {"fp32": [], "fp16": []}
        parity = {"frames": 0, "miss": 0, "extra": 0, "top_diff": 0}
        worst = 0.0
        for i in range(n):
            out = {}
            for tag in ("fp32", "fp16") if i % 2 == 0 else ("fp16", "fp32"):
                t = time.perf_counter()
                out[tag] = dets[tag](frames[i])
                times[tag].append(time.perf_counter() - t)
            parity["frames"] += 1
            if kind == "person":
                m, e = person_match(out["fp32"], out["fp16"])
                ok = True
            else:
                m, e, ok = match(out["fp32"], out["fp16"], dsize=2.0)
            parity["miss"] += m
            parity["extra"] += e
            parity["top_diff"] += not ok
            for r in out["fp32"]:
                best = min(
                    (np.hypot(r[0] - s[0], r[1] - s[1]) for s in out["fp16"]),
                    default=np.inf,
                )
                if r[2 if kind != "person" else 4] >= 0.07 and np.isfinite(best):
                    worst = max(worst, float(best))
        res["parts"][kind] = {
            "fp32_model": {"path": f32, "sha256": sha256(f32)},
            "fp16_model": {"path": f16, "sha256": sha256(f16)},
            "fp32_per_call": stats(times["fp32"], a.warmup),
            "fp16_per_call": stats(times["fp16"], a.warmup),
            "parity": parity
            | {
                "passes": parity["miss"] == 0
                and parity["extra"] == 0
                and parity["top_diff"] == 0,
                "worst_nearest_px": round(worst, 3),
            },
        }
        print(json.dumps({kind: res["parts"][kind]}), flush=True)
    res["provenance"] = provenance({})
    write(a.output, res)


# --------------------------------------------------------------------------- fp16


def cmd_fp16(a) -> None:
    import onnx  # noqa: PLC0415
    from onnxconverter_common import float16  # noqa: PLC0415

    model = onnx.load(str(a.model))
    nodes = [n.name for n in model.graph.node]
    block = nodes[: a.keep_fp32] + nodes[-a.keep_fp32 :] if a.keep_fp32 else []
    out = float16.convert_float_to_float16(
        model, keep_io_types=True, node_block_list=block
    )
    onnx.save(out, str(a.output))
    print(
        json.dumps(
            {
                "output": str(a.output),
                "sha256": sha256(a.output),
                "kept_fp32_nodes": len(block),
            }
        )
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True)
    q = sub.add_parser("motion")
    q.add_argument("--video", required=True)
    q.add_argument("--polygon", required=True)
    q.add_argument("--variants", default="full,half,skip2,half_skip2")
    q.add_argument("--phase-workers", type=int, default=3)
    q.add_argument("--decode-threads", type=int, default=8)
    q.add_argument("--warmup", type=int, default=10)
    q.add_argument("--output", required=True)
    q.set_defaults(func=cmd_motion)
    q = sub.add_parser("decode")
    q.add_argument("--video", required=True)
    q.add_argument("--hwaccel", default="d3d11va")
    q.add_argument("--decode-threads", type=int, default=8)
    q.add_argument("--compare", action="store_true")
    q.add_argument("--warmup", type=int, default=10)
    q.add_argument("--output", required=True)
    q.set_defaults(func=cmd_decode)
    q = sub.add_parser("models")
    q.add_argument("--video", required=True)
    q.add_argument("--polygon", required=True)
    q.add_argument("--provider", choices=("cuda", "dml", "cpu"), default="dml")
    q.add_argument(
        "--pairs",
        required=True,
        help="kind=fp32.onnx|fp16.onnx,... kind: B, near, person",
    )
    q.add_argument(
        "--max-samples",
        type=json.loads,
        default={},
        help='per kind, e.g. {"B": 12}',
    )
    q.add_argument("--warmup", type=int, default=3)
    q.add_argument("--output", required=True)
    q.set_defaults(func=cmd_models)
    q = sub.add_parser("fp16")
    q.add_argument("--model", type=Path, required=True)
    q.add_argument("--keep-fp32", type=int, default=0)
    q.add_argument("--output", type=Path, required=True)
    q.set_defaults(func=cmd_fp16)
    a = p.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
