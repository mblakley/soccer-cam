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


def cmd_motion_game(a) -> None:
    """A whole game through one motion variant, written as render_motion/1 for a replay. The
    reference track (the production render-motion.json) supplies input_sha256 and is checked
    for the same source size, time base and frame clock; the summary gives the variant's
    sampling_affine error against it over the whole game."""
    import av  # noqa: PLC0415

    from video_grouper.pipeline.steps import motion_analysis as M  # noqa: PLC0415
    from video_grouper.pipeline.steps.render_motion import RenderMotion  # noqa: PLC0415

    ref = RenderMotion.model_validate_json(Path(a.reference).read_bytes())
    est = M.MotionEstimator(
        load_polygon(a.polygon), M.MotionAnalysisConfig(), str(a.video), phase_workers=3
    )
    est.scale = 0.5 if a.variant.startswith("half") else 1.0
    skip = 2 if a.variant.endswith("skip2") else 1
    pending, times = 0, []
    t0 = last = time.perf_counter()
    with av.open(str(a.video)) as media:
        st = media.streams.video[0]
        st.thread_type, st.thread_count = "AUTO", 3
        for i, frame in enumerate(media.decode(st)):
            t = time.perf_counter()
            if i % skip == 0:
                est.consume(frame, i)
                if pending:
                    d = np.asarray(est.deltas[-1]) / (pending + 1)
                    for k in range(pending + 1):
                        est.deltas[-1 - k] = tuple(float(v) for v in d)
                pending = 0
            else:
                est.points.append(frame.pts)
                est.deltas.append((0.0, 0.0, 0.0, 0.0))
                pending += 1
            times.append(time.perf_counter() - t)
            if i and i % 5000 == 0:
                now = time.perf_counter()
                print(
                    f"frame {i} {5000 / (now - last):.1f} fps elapsed {(now - t0) / 60:.1f} min",
                    flush=True,
                )
                last = now
    est.close()
    motion = est.finish(ref.input_sha256)
    if (
        tuple(motion.source_size) != tuple(ref.source_size)
        or tuple(motion.time_base) != tuple(ref.time_base)
        or [f.pts for f in motion.frames] != [f.pts for f in ref.frames]
    ):
        raise SystemExit(
            "variant track does not share the reference's size, time base and pts"
        )
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text(motion.model_dump_json(), encoding="utf-8")
    new = np.asarray([f.sampling_affine for f in motion.frames], float)
    old = np.asarray([f.sampling_affine for f in ref.frames], float)
    d = np.abs(new - old)
    tr = np.hypot(d[:, 0, 2], d[:, 1, 2])
    out = {
        "video": str(a.video),
        "variant": a.variant,
        "reference": str(a.reference),
        "input_sha256": ref.input_sha256,
        "frames": len(motion.frames),
        "wall_min": round((time.perf_counter() - t0) / 60, 1),
        "consume_ms_per_frame_total": round(
            1000 * float(np.sum(times)) / len(times), 2
        ),
        "error_vs_reference": {
            "translation_px_max": round(float(tr.max()), 3),
            "translation_px_p99": round(float(np.percentile(tr, 99)), 3),
            "translation_px_median": round(float(np.median(tr)), 3),
            "linear_max": float(d[:, :, :2].max()),
        },
        "output_sha256": sha256(a.output),
        "provenance": provenance({}),
    }
    Path(str(a.output) + ".summary.json").write_text(
        json.dumps(out, indent=1, default=str)
    )
    print(json.dumps(out, default=str), flush=True)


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
        times, conv, fmt = [], [], None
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
                t = time.perf_counter()
        return None, times, conv, fmt

    def compare():
        # Both decodes in lockstep, one frame pair in memory at a time (8K frames are 16 MB each).
        acc = av.codec.hwaccel.HWAccel(a.hwaccel, allow_software_fallback=False)
        same, worst, mean_abs, worst_mse, n_sw, n_hw = 0, 0, [], 0.0, 0, 0
        with av.open(a.video) as cs, av.open(a.video, hwaccel=acc) as ch:
            ss, sh = cs.streams.video[0], ch.streams.video[0]
            ss.thread_type, ss.thread_count = "AUTO", a.decode_threads
            gs, gh = cs.decode(ss), ch.decode(sh)
            while True:
                fs, fh = next(gs, None), next(gh, None)
                n_sw += fs is not None
                n_hw += fh is not None
                if fs is None or fh is None:
                    break
                d = np.abs(_luma(fs).astype(np.int16) - _luma(fh).astype(np.int16))
                m = int(d.max())
                same += m == 0
                worst = max(worst, m)
                mean_abs.append(float(d.mean()))
                worst_mse = max(worst_mse, float((d.astype(np.float32) ** 2).mean()))
        return {
            "frames_software": n_sw,
            "frames_hardware": n_hw,
            "frames_identical": same,
            "max_abs": worst,
            "mean_abs": round(float(np.mean(mean_abs)), 4),
            "psnr_db_min": None
            if worst_mse == 0
            else round(float(10 * np.log10(255**2 / worst_mse)), 2),
        }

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
    if a.compare:
        res["luma_compare"] = compare()
    res["provenance"] = provenance({})
    write(a.output, res)


def _yuv_bgr(frame, buf=None) -> np.ndarray:
    """BGR from a yuv420p or nv12 frame with cv2 on the plane arrays (no PyAV reformat)."""
    import cv2  # noqa: PLC0415

    w, h = frame.width, frame.height
    if buf is None or buf.shape != (h * 3 // 2, w):
        buf = np.empty((h * 3 // 2, w), np.uint8)
    p = frame.planes
    buf[:h] = np.frombuffer(p[0], np.uint8).reshape(p[0].height, p[0].line_size)[:, :w]
    if frame.format.name == "nv12":
        uv = np.frombuffer(p[1], np.uint8).reshape(p[1].height, p[1].line_size)
        buf[h:] = uv[:, :w]
        return cv2.cvtColor(buf, cv2.COLOR_YUV2BGR_NV12)
    # yuv420p: U then V, each w/2 x h/2, packed row-major after Y (I420 layout).
    flat = buf[h:].reshape(-1)
    q = (w // 2) * (h // 2)
    for k, plane in enumerate((p[1], p[2])):
        a = np.frombuffer(plane, np.uint8).reshape(plane.height, plane.line_size)
        flat[k * q : (k + 1) * q] = a[:, : w // 2].reshape(-1)
    return cv2.cvtColor(buf, cv2.COLOR_YUV2BGR_I420)


class _Sws420:
    """BGR from an NV12 frame, bit-identical to software decode + PyAV bgr24: the NV12 planes
    are repacked into one reused yuv420p frame (Y copied, UV de-interleaved) carrying the
    stream's colorspace and range, then converted by the same swscale yuv420p->bgr24 path."""

    def __init__(self, width, height, colorspace, color_range):
        import av  # noqa: PLC0415

        self.w = width
        self.vf = av.VideoFrame(width, height, "yuv420p")
        self.vf.colorspace, self.vf.color_range = colorspace, color_range
        self.dst = [
            np.ndarray((p.height, p.line_size), np.uint8, buffer=p)
            for p in self.vf.planes
        ]

    def __call__(self, frame) -> np.ndarray:
        w, p = self.w, frame.planes
        y = np.frombuffer(p[0], np.uint8).reshape(p[0].height, p[0].line_size)
        uv = np.frombuffer(p[1], np.uint8).reshape(p[1].height, p[1].line_size)
        self.dst[0][:, :w] = y[:, :w]
        self.dst[1][:, : w // 2] = uv[:, 0:w:2]
        self.dst[2][:, : w // 2] = uv[:, 1:w:2]
        return self.vf.to_ndarray(format="bgr24")


def cmd_frontend(a) -> None:
    """Decode + half_skip2 motion + BGR on sampled frames, end to end, per path:
    ``sw`` software decode, PyAV bgr24 (today's path); ``sw_cv2`` software decode, cv2 I420->BGR
    on the planes; ``hw_nv12`` --hwaccel decode to NV12, Y plane straight to motion, NV12
    repacked to yuv420p and converted by swscale (``_Sws420``); ``hw_nv12_cv2`` the same decode
    with cv2 NV12->BGR on the planes. Per sample = stride x (decode + motion per frame) + one
    BGR. A path may repeat (results keyed ``path#n``) to show order effects. ``--parity``
    decodes sw and hardware in lockstep and compares the BGR detector inputs (``--parity-conv``
    sws or cv2) on every 4th frame (max/mean abs) and B candidates on the first
    ``--b-samples`` of them."""
    import av  # noqa: PLC0415

    from video_grouper.pipeline.steps import motion_analysis as M  # noqa: PLC0415

    polygon = load_polygon(a.polygon)
    with av.open(a.video) as c:
        f0 = next(c.decode(video=0))
        refuse_rotated(f0, a.video)
        color = (f0.width, f0.height, f0.colorspace, f0.color_range)

    def run(path):
        hw = path.startswith("hw")
        acc = (
            av.codec.hwaccel.HWAccel(a.hwaccel, allow_software_fallback=False)
            if hw
            else None
        )
        est = M.MotionEstimator(
            polygon, M.MotionAnalysisConfig(), a.video, phase_workers=a.phase_workers
        )
        est.scale = 0.5
        dec, mot, conv, fmt, pending, buf = [], [], [], None, 0, None
        sws = _Sws420(*color)
        with av.open(a.video, hwaccel=acc) if acc else av.open(a.video) as c:
            st = c.streams.video[0]
            if not hw:
                st.thread_type, st.thread_count = "AUTO", a.decode_threads
            t = time.perf_counter()
            for i, f in enumerate(c.decode(st)):
                dec.append(time.perf_counter() - t)
                if i == 0:
                    refuse_rotated(f, a.video)
                fmt = f.format.name
                t = time.perf_counter()
                if i % 2 == 0:
                    est.consume(f, i)
                    if pending:
                        d = np.asarray(est.deltas[-1]) / (pending + 1)
                        for k in range(pending + 1):
                            est.deltas[-1 - k] = tuple(float(v) for v in d)
                    pending = 0
                else:
                    est.points.append(f.pts)
                    est.deltas.append((0.0, 0.0, 0.0, 0.0))
                    pending += 1
                mot.append(time.perf_counter() - t)
                if i % 4 == 0:
                    t = time.perf_counter()
                    if path == "sw":
                        f.to_ndarray(format="bgr24")
                    elif path == "hw_nv12":
                        sws(f)
                    else:
                        if buf is None:
                            buf = np.empty((f.height * 3 // 2, f.width), np.uint8)
                        _yuv_bgr(f, buf)
                    conv.append(time.perf_counter() - t)
                t = time.perf_counter()
        est.finish("bench")
        est.close()
        d_ms = 1000 * float(np.sum(dec)) / len(dec)
        m_ms = 1000 * float(np.sum(mot)) / len(mot)
        c_ms = 1000 * float(np.sum(conv[3:])) / max(1, len(conv) - 3)
        return {
            "format": fmt,
            "frames": len(dec),
            "decode_ms_per_frame": round(d_ms, 2),
            "motion_ms_per_frame": round(m_ms, 2),
            "bgr_ms_per_conversion": round(c_ms, 2),
            "bgr_per_conversion": stats(conv, 3),
            "per_sample_ms": {
                str(s): round(s * (d_ms + m_ms) + c_ms, 1) for s in (4, 8)
            },
        }

    def parity():
        from video_grouper.inference import detr_detector as D  # noqa: PLC0415
        from video_grouper.inference.ball_detector import (  # noqa: PLC0415
            DetectorConfig,
            DetectorFrame,
        )

        acc = av.codec.hwaccel.HWAccel(a.hwaccel, allow_software_fallback=False)
        det = None
        conv = _Sws420(*color) if a.parity_conv == "sws" else _yuv_bgr
        out = {"samples": 0, "max_abs": 0, "mean_abs": [], "px_over_2": 0}
        b = {"frames": 0, "miss": 0, "extra": 0, "top_diff": 0}
        with av.open(a.video) as cs, av.open(a.video, hwaccel=acc) as ch:
            ss, sh = cs.streams.video[0], ch.streams.video[0]
            ss.thread_type, ss.thread_count = "AUTO", a.decode_threads
            if a.b_model:
                det = D.DetrBoxDetector(
                    open_session(Path(a.b_model), a.provider),
                    DetectorConfig(polygon, ss.width, ss.height, stride=1),
                )
            for i, (fs, fh) in enumerate(
                zip(cs.decode(ss), ch.decode(sh), strict=True)
            ):
                if i % 4:
                    continue
                ref = fs.to_ndarray(format="bgr24")
                new = conv(fh)
                d = np.abs(ref.astype(np.int16) - new.astype(np.int16))
                out["samples"] += 1
                out["max_abs"] = max(out["max_abs"], int(d.max()))
                out["mean_abs"].append(float(d.mean()))
                out["px_over_2"] += int((d.max(axis=2) > 2).sum())
                if det is not None and b["frames"] < a.b_samples:
                    r = [list(x) for x in det.detect(DetectorFrame(ref, 0, 0.0))]
                    n = [list(x) for x in det.detect(DetectorFrame(new, 0, 0.0))]
                    m, e, ok = match(r, n, dsize=2.0)
                    b["frames"] += 1
                    b["miss"] += m
                    b["extra"] += e
                    b["top_diff"] += not ok
        out["mean_abs"] = round(float(np.mean(out["mean_abs"])), 4)
        out["px_over_2_share"] = out["px_over_2"] / (
            out["samples"] * ss.width * ss.height
        )
        if det is not None:
            out["b_candidates"] = b | {
                "passes": b["miss"] == 0 and b["extra"] == 0 and b["top_diff"] == 0,
                "model_sha256": sha256(a.b_model),
            }
        return out

    res = {"video": a.video, "video_sha256": sha256(a.video), "hwaccel": a.hwaccel}
    res["paths"] = {}
    for n, p in enumerate(a.paths.split(",")):
        res["paths"][f"{p}#{n}"] = run(p)
    if a.parity:
        res[f"parity_sw_bgr24_vs_hw_{a.parity_conv}"] = parity()
    res["provenance"] = provenance({})
    write(a.output, res)


# --------------------------------------------------------------------------- models


def person_match(ref, new, px=2.0, dc=0.02, band=(0.28, 0.32)):
    """Person boxes [x1, y1, x2, y2(, conf)]: every reference box has a partner with each edge
    within px (and conf within dc when boxes carry one; then boxes inside the threshold band may
    go unmatched); same for boxes only in ``new``. The shipped tiled detector returns no conf."""
    used, miss = set(), 0
    for r in ref:
        cand = [
            j
            for j, s in enumerate(new)
            if j not in used
            and max(abs(r[k] - s[k]) for k in range(4)) <= px
            and (len(r) < 5 or abs(r[4] - s[4]) <= dc)
        ]
        if cand:
            used.add(cand[0])
        elif len(r) < 5 or not band[0] <= r[4] <= band[1]:
            miss += 1
    extra = sum(
        1
        for j, s in enumerate(new)
        if j not in used and (len(s) < 5 or not band[0] <= s[4] <= band[1])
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

    def sampled(limit):
        # Decode on the fly: one 8K BGR sample (50 MB) in memory at a time.
        with av.open(a.video) as c:
            st = c.streams.video[0]
            st.thread_type = "AUTO"
            k = 0
            for i, f in enumerate(c.decode(st)):
                if i == 0:
                    refuse_rotated(f, a.video)
                if i % 4 == 0:
                    if k >= limit:
                        return
                    k += 1
                    yield f.to_ndarray(format="bgr24")

    with av.open(a.video) as c:
        W, H = c.streams.video[0].width, c.streams.video[0].height
    res = {
        "video": a.video,
        "video_sha256": sha256(a.video),
        "parts": {},
    }
    pairs = [p.split("=") for p in a.pairs.split(",")]
    for label, paths in pairs:
        kind = label.split(":")[0]  # "near:keep20" labels a second Near pair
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
        n = a.max_samples.get(label, a.max_samples.get(kind, 10**9))
        times = {"fp32": [], "fp16": []}
        parity = {"frames": 0, "miss": 0, "extra": 0, "top_diff": 0}
        worst = 0.0
        for i, frame in enumerate(sampled(n)):
            out = {}
            for tag in ("fp32", "fp16") if i % 2 == 0 else ("fp16", "fp32"):
                t = time.perf_counter()
                out[tag] = dets[tag](frame)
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
                strong = kind == "person" or r[2] >= 0.07
                if strong and np.isfinite(best):
                    worst = max(worst, float(best))
        res["parts"][label] = {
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
        print(json.dumps({label: res["parts"][label]}), flush=True)
    res["provenance"] = provenance({})
    write(a.output, res)


# --------------------------------------------------------------------------- fp16


def cmd_fp16(a) -> None:
    import onnx  # noqa: PLC0415
    from onnxruntime.transformers.float16 import (  # noqa: PLC0415
        convert_float_to_float16,
    )

    model = onnx.load(str(a.model))
    nodes = [n.name for n in model.graph.node]
    block = nodes[: a.keep_fp32] + nodes[-a.keep_fp32 :] if a.keep_fp32 else []
    out = convert_float_to_float16(
        onnx.shape_inference.infer_shapes(model),
        keep_io_types=True,
        node_block_list=block or None,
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
    q = sub.add_parser("motion-game")
    q.add_argument("--video", type=Path, required=True)
    q.add_argument("--polygon", required=True)
    q.add_argument("--reference", type=Path, required=True)
    q.add_argument("--variant", default="half_skip2")
    q.add_argument("--output", type=Path, required=True)
    q.set_defaults(func=cmd_motion_game)
    q = sub.add_parser("decode")
    q.add_argument("--video", required=True)
    q.add_argument("--hwaccel", default="d3d11va")
    q.add_argument("--decode-threads", type=int, default=8)
    q.add_argument("--compare", action="store_true")
    q.add_argument("--warmup", type=int, default=10)
    q.add_argument("--output", required=True)
    q.set_defaults(func=cmd_decode)
    q = sub.add_parser("frontend")
    q.add_argument("--video", required=True)
    q.add_argument("--polygon", required=True)
    q.add_argument("--hwaccel", default="d3d11va")
    q.add_argument("--paths", default="sw,hw_nv12,sw,hw_nv12,hw_nv12_cv2")
    q.add_argument("--parity-conv", choices=("sws", "cv2"), default="sws")
    q.add_argument("--decode-threads", type=int, default=8)
    q.add_argument("--phase-workers", type=int, default=3)
    q.add_argument("--parity", action="store_true")
    q.add_argument("--b-model")
    q.add_argument("--b-samples", type=int, default=20)
    q.add_argument("--provider", choices=("cuda", "dml", "cpu"), default="dml")
    q.add_argument("--output", required=True)
    q.set_defaults(func=cmd_frontend)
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
