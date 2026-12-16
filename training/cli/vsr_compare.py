r"""Feasibility check: does a GPU video super-resolution / clean-up filter improve game video?

Subcommands (each prints one JSON line per result and writes a ``.json`` receipt beside its output):

``extract``   decode frames ``[start, end)`` of a game (raw segments, display rotation applied) or of a
              finished clip, and write near-lossless H.264 intermediates: native-resolution crop
              windows (``--crop name:x,y,w,h``) or the whole frame.
``encode``    decode an intermediate, optionally resize it (``cv2.INTER_LINEAR``, the interpolation the
              render's remap uses) and encode it the way ``video_grouper/pipeline/steps/render.py`` does:
              H.264, ``bit_rate`` = ``maxrate`` = the bitrate, ``bufsize`` = 2x, default preset.
``vfx``       run an nvidia-vfx ``VideoSuperRes`` clean-up mode (DENOISE_* / DEBLUR_*) at scale 1 over an
              intermediate and write a near-lossless intermediate (needs the filter's own environment).
``b-clean``   for experiment B: decode wanted panorama frames from the raw segments, run the clean-up
              modes over them (one effect per mode; the filter is stateless) and write one lossless
              PNG per frame and variant (raw included) plus a frame index.
``b-detect``  run detector B over each variant's PNGs and score it against human-set ball rows.

``b-clean`` and ``b-detect`` share GPU boxes with production jobs: both hold one frame at a time, check
their own memory every frame, stop non-zero past ``--max-ram-gb`` or below ``--min-free-vram-gb``,
and record peak RAM and GPU memory.
``stack``     stack several same-size videos top to bottom (first on top) with captions.
``crops``     zoomed PNG crops of the same regions and frames from several videos, plus sharpness
              (Laplacian variance) and 8x8 blockiness per video.
"""

import argparse
import hashlib
import json
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

NEAR_LOSSLESS = {"crf": "6", "preset": "medium", "profile": "high", "g": "20"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _rate(value) -> Fraction:
    return Fraction(round(float(value) * 1000), 1000)


def _receipt(path: Path, payload: dict) -> None:
    payload = {"output": path.name, **payload}
    if path.exists():
        payload["sha256"] = _sha256(path)
        payload["bytes"] = path.stat().st_size
    path.with_suffix(".json").write_text(json.dumps(payload, indent=1), "utf-8")
    print(json.dumps(payload), flush=True)


def _bitrate(text: str) -> int:
    text = str(text).strip().upper()
    scale = {"K": 1_000, "M": 1_000_000}.get(text[-1:], 1)
    return int(float(text.rstrip("KM")) * scale)


class Writer:
    """H.264 writer, CFR at ``rate`` with pts = frame count. ``bitrate`` set: the render's settings.
    Otherwise near-lossless x264 (``pix_fmt`` yuv420p keeps it NVDEC-readable)."""

    def __init__(self, path, width, height, rate, bitrate=None, pix_fmt="yuv420p"):
        import av  # noqa: PLC0415

        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.tmp = self.path.with_suffix(".partial.mp4")
        self.rate = rate
        self.out = av.open(str(self.tmp), mode="w")
        st = self.out.add_stream("h264", rate=rate)
        st.width, st.height, st.pix_fmt = width, height, pix_fmt
        st.codec_context.time_base = 1 / rate
        if bitrate:
            br = _bitrate(bitrate)
            st.codec_context.bit_rate = br
            st.options = {"maxrate": str(bitrate), "bufsize": str(br * 2)}
        else:
            opts = dict(NEAR_LOSSLESS)
            if pix_fmt == "yuv444p":
                # 8K 4:4:4 frames are ~50 MB: no lookahead or B-frame buffers, or three
                # writers hold gigabytes on a 16 GB worker that is running other jobs
                opts.update(profile="high444", preset="veryfast", tune="zerolatency")
            st.options = opts
        self.stream = st
        self.count = 0

    def write(self, bgr: np.ndarray) -> None:
        import av  # noqa: PLC0415

        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(bgr), format="bgr24")
        frame.pts = self.count
        frame.time_base = 1 / self.rate
        for packet in self.stream.encode(frame):
            self.out.mux(packet)
        self.count += 1

    def close(self) -> int:
        for packet in self.stream.encode():
            self.out.mux(packet)
        self.out.close()
        self.tmp.replace(self.path)
        return self.count


def read_video(path):
    """``(rate, frames)``: the clip's average rate and an iterator of upright BGR frames. A frame
    carrying a display rotation is turned upright (``apply_display_rotation``)."""
    import av  # noqa: PLC0415

    from video_grouper.utils.video_rotation import (  # noqa: PLC0415
        apply_display_rotation,
        frame_rotation,
    )

    container = av.open(str(path))
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"
    rate = stream.average_rate

    def frames():
        try:
            for fr in container.decode(stream):
                yield apply_display_rotation(
                    fr.to_ndarray(format="bgr24"), frame_rotation(fr)
                )
        finally:
            container.close()

    return rate, frames()


def probe(path) -> dict:
    """Frame count (decoded), duration (stream), size and bitrate of a video file."""
    import av  # noqa: PLC0415

    with av.open(str(path)) as c:
        s = c.streams.video[0]
        n = sum(1 for p in c.demux(s) if p.size)
        dur = (
            float(s.duration * s.time_base)
            if s.duration
            else float(c.duration or 0) / 1e6
        )
        rate = float(s.average_rate) if s.average_rate else 0.0
        w, h = s.codec_context.width, s.codec_context.height
    size = Path(path).stat().st_size
    return {
        "frames": n,
        "duration_s": round(dur, 3),
        "fps": round(rate, 3),
        "size": f"{w}x{h}",
        "mbps": round(size * 8 / dur / 1e6, 2) if dur else None,
    }


# ---------------------------------------------------------------- extract


def cmd_extract(a) -> None:
    import cv2  # noqa: F401, PLC0415

    crops = []
    for spec in a.crop or []:
        name, rect = spec.split(":")
        x, y, w, h = (int(v) for v in rect.split(","))
        crops.append((name, x, y, w, h))
    a.out_dir.mkdir(parents=True, exist_ok=True)
    source: dict
    if a.game_json:
        from training.data_prep.segment_decode import (  # noqa: PLC0415
            iter_frames_from_segments,
        )

        game = json.loads(a.game_json.read_bytes())
        vrot = int(game.get("video_rotation") or 0)
        seg = next(
            s
            for s in game["segments"]
            if int(s["global_offset"])
            <= a.start
            < int(s["global_offset"]) + int(s["frames"])
        )
        rate = _rate(seg["fps"])
        wanted = list(range(a.start, a.end))
        frames = (
            bgr
            for _, bgr in iter_frames_from_segments(
                a.segments_dir, game["segments"], wanted, vrot, hwaccel=False
            )
        )
        source = {
            "game_id": game["game_id"],
            "game_json_sha256": _sha256(a.game_json),
            "video_rotation": vrot,
            "segment": seg["seg"],
            "segment_sha256": _sha256(Path(a.segments_dir) / f"{seg['seg']}.mp4"),
            "global_frames": [a.start, a.end],
        }
    else:
        rate, all_frames = read_video(a.clip)

        def frames_gen():
            for i, bgr in enumerate(all_frames):
                if i >= a.end:
                    break
                if i >= a.start:
                    yield bgr

        frames = frames_gen()
        source = {
            "clip": str(a.clip),
            "clip_sha256": _sha256(a.clip),
            "frames": [a.start, a.end],
        }
    writers = {}
    count = 0
    for bgr in frames:
        h, w = bgr.shape[:2]
        if not writers:
            if crops:
                for name, x, y, cw, ch in crops:
                    if x < 0 or y < 0 or x + cw > w or y + ch > h:
                        raise SystemExit(f"crop {name} falls outside the {w}x{h} frame")
                    writers[name] = Writer(
                        a.out_dir / f"{a.name}_{name}.mp4", cw, ch, rate
                    )
            else:
                writers["full"] = Writer(a.out_dir / f"{a.name}_full.mp4", w, h, rate)
        for name, wr in writers.items():
            if name == "full":
                wr.write(bgr)
            else:
                _, x, y, cw, ch = next(c for c in crops if c[0] == name)
                wr.write(bgr[y : y + ch, x : x + cw])
        count += 1
    if count != a.end - a.start:
        raise SystemExit(f"decoded {count} of {a.end - a.start} frames")
    for name, wr in writers.items():
        wr.close()
        rect = next((c[1:] for c in crops if c[0] == name), None)
        _receipt(
            wr.path,
            {"source": source, "crop_xywh": rect, "rate": str(rate), **probe(wr.path)},
        )


# ---------------------------------------------------------------- encode


def cmd_encode(a) -> None:
    import cv2  # noqa: PLC0415

    rate, frames = read_video(a.input)
    size = tuple(int(v) for v in a.size.split("x")) if a.size else None
    wr = None
    started = time.monotonic()
    for bgr in frames:
        if size and (bgr.shape[1], bgr.shape[0]) != size:
            bgr = cv2.resize(bgr, size, interpolation=cv2.INTER_LINEAR)
        if wr is None:
            wr = Writer(a.output, bgr.shape[1], bgr.shape[0], rate, bitrate=a.bitrate)
        wr.write(bgr)
    assert wr is not None
    n = wr.close()
    _receipt(
        a.output,
        {
            "input": str(a.input),
            "input_sha256": _sha256(a.input),
            "resize": a.size,
            "interpolation": "INTER_LINEAR" if a.size else None,
            "bitrate": a.bitrate,
            "frames_written": n,
            "seconds": round(time.monotonic() - started, 2),
            **probe(a.output),
        },
    )


# ---------------------------------------------------------------- vfx


class Vfx:
    """One nvidia-vfx VideoSuperRes instance for frames of ``width`` x ``height``: at scale 1
    (clean-up modes), optionally in ``tile`` x ``tile`` pieces (with ``pad`` px of overlap) when the
    frame is larger than the filter accepts, or upscaling to ``out_size`` (the VSR modes, whole
    frame). ``__call__`` takes and returns uint8 BGR."""

    def __init__(
        self,
        mode: str,
        width: int,
        height: int,
        tile: int = 0,
        pad: int = 32,
        out_size: tuple[int, int] | None = None,
    ):
        import nvvfx  # noqa: PLC0415
        import torch  # noqa: PLC0415

        self.torch = torch
        self.mode = mode
        self.width, self.height = width, height
        self.tile, self.pad = tile, pad
        self.out_size = out_size
        if out_size and tile:
            raise ValueError("tiling is for scale-1 modes only")
        self.quality = getattr(nvvfx.effects.QualityLevel, mode)
        self.effects = {}
        for tw, th in self._tile_sizes():
            sr = nvvfx.VideoSuperRes(quality=self.quality, device=0)
            sr.__enter__()
            sr.output_width, sr.output_height = out_size or (tw, th)
            sr.load()
            self.effects[(tw, th)] = sr
        self.stream_ptr = torch.cuda.current_stream().cuda_stream
        self.model_s = 0.0
        self.frames = 0

    def _rects(self):
        if self.out_size:
            return []
        if not self.tile:
            return [(0, 0, self.width, self.height, 0, 0, self.width, self.height)]
        rects = []
        for y0 in range(0, self.height, self.tile):
            for x0 in range(0, self.width, self.tile):
                x1, y1 = (
                    min(x0 + self.tile, self.width),
                    min(y0 + self.tile, self.height),
                )
                px0, py0 = max(0, x0 - self.pad), max(0, y0 - self.pad)
                px1, py1 = (
                    min(self.width, x1 + self.pad),
                    min(self.height, y1 + self.pad),
                )
                rects.append((px0, py0, px1, py1, x0, y0, x1, y1))
        return rects

    def _tile_sizes(self):
        if self.out_size:
            return [(self.width, self.height)]
        return sorted({(r[2] - r[0], r[3] - r[1]) for r in self._rects()})

    def __call__(self, bgr: np.ndarray) -> np.ndarray:
        torch = self.torch
        rgb = torch.from_numpy(np.ascontiguousarray(bgr[:, :, ::-1])).cuda()
        rgb = rgb.permute(2, 0, 1).float().div_(255.0).contiguous()
        torch.cuda.synchronize()
        t = time.monotonic()
        if self.out_size:
            sr = next(iter(self.effects.values()))
            out = torch.from_dlpack(sr.run(rgb, stream_ptr=self.stream_ptr).image)
        else:
            out = torch.empty_like(rgb)
        for px0, py0, px1, py1, x0, y0, x1, y1 in self._rects():
            piece = rgb[:, py0:py1, px0:px1].contiguous()
            sr = self.effects[(px1 - px0, py1 - py0)]
            res = torch.from_dlpack(sr.run(piece, stream_ptr=self.stream_ptr).image)
            out[:, y0:y1, x0:x1] = res[:, y0 - py0 : y1 - py0, x0 - px0 : x1 - px0]
        torch.cuda.synchronize()
        self.model_s += time.monotonic() - t
        self.frames += 1
        img = (
            out.clamp_(0.0, 1.0)
            .mul_(255.0)
            .round_()
            .byte()
            .permute(1, 2, 0)
            .cpu()
            .numpy()
        )
        return np.ascontiguousarray(img[:, :, ::-1])

    def stats(self) -> dict:
        return {
            "mode": self.mode,
            "tile": self.tile,
            "tiles_per_frame": len(self._rects()) or 1,
            "out_size": self.out_size,
            "frames": self.frames,
            "model_seconds": round(self.model_s, 3),
            "model_fps": round(self.frames / self.model_s, 2) if self.model_s else None,
        }

    def close(self):
        for sr in self.effects.values():
            sr.__exit__(None, None, None)
        self.effects.clear()


def vfx_versions() -> dict:
    from importlib.metadata import version  # noqa: PLC0415

    import torch  # noqa: PLC0415

    out = {"torch": torch.__version__, "device": torch.cuda.get_device_name(0)}
    for pkg in ("nvidia-vfx", "PyNvVideoCodec", "av"):
        try:
            out[pkg] = version(pkg)
        except Exception:  # noqa: BLE001
            out[pkg] = None
    return out


def cmd_vfx(a) -> None:
    rate, frames = read_video(a.input)
    wr = vfx = None
    started = time.monotonic()
    for bgr in frames:
        if vfx is None:
            size = tuple(int(v) for v in a.size.split("x")) if a.size else None
            vfx = Vfx(a.mode, bgr.shape[1], bgr.shape[0], tile=a.tile, out_size=size)
            ow, oh = size or (bgr.shape[1], bgr.shape[0])
            wr = Writer(a.output, ow, oh, rate)
        wr.write(vfx(bgr))
    assert wr is not None and vfx is not None
    wr.close()
    vfx.close()
    _receipt(
        a.output,
        {
            "input": str(a.input),
            "input_sha256": _sha256(a.input),
            **vfx.stats(),
            "wall_seconds": round(time.monotonic() - started, 2),
            "versions": vfx_versions(),
            **probe(a.output),
        },
    )


# ---------------------------------------------------------------- experiment B


class MemoryGuard:
    """Per-frame resource check for runs on a shared GPU box. ``check()`` raises ``SystemExit`` (non-zero)
    when this process's private memory exceeds ``max_ram_gb`` or the device's free memory drops below
    ``min_free_vram_gb``; ``stats()`` reports the peaks."""

    def __init__(self, max_ram_gb: float, min_free_vram_gb: float):
        self.max_ram_gb, self.min_free_vram_gb = max_ram_gb, min_free_vram_gb
        self.peak_ram_gb = 0.0
        self.free_vram_start_gb = self._free_vram_gb()
        self.min_free_seen_gb = self.free_vram_start_gb

    @staticmethod
    def _ram_gb() -> float:
        import os  # noqa: PLC0415

        if os.name == "nt":
            import ctypes  # noqa: PLC0415
            from ctypes import wintypes  # noqa: PLC0415

            class Counters(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    *[
                        (n, ctypes.c_size_t)
                        for n in (
                            "PeakWorkingSetSize",
                            "WorkingSetSize",
                            "QuotaPeakPagedPoolUsage",
                            "QuotaPagedPoolUsage",
                            "QuotaPeakNonPagedPoolUsage",
                            "QuotaNonPagedPoolUsage",
                            "PagefileUsage",
                            "PeakPagefileUsage",
                            "PrivateUsage",
                        )
                    ],
                ]

            c = Counters()
            c.cb = ctypes.sizeof(c)
            k32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.c_void_p,
                wintypes.DWORD,
            ]
            if not psapi.GetProcessMemoryInfo(
                k32.GetCurrentProcess(), ctypes.byref(c), c.cb
            ):
                raise SystemExit("GetProcessMemoryInfo failed")
            return c.PrivateUsage / 2**30
        import psutil  # noqa: PLC0415

        return psutil.Process().memory_info().rss / 2**30

    @staticmethod
    def _free_vram_gb() -> float:
        import torch  # noqa: PLC0415

        return torch.cuda.mem_get_info()[0] / 2**30

    def check(self, where: str) -> None:
        ram, free = self._ram_gb(), self._free_vram_gb()
        self.peak_ram_gb = max(self.peak_ram_gb, ram)
        self.min_free_seen_gb = min(self.min_free_seen_gb, free)
        if ram > self.max_ram_gb:
            raise SystemExit(
                f"memory guard at {where}: private memory {ram:.2f} GB > {self.max_ram_gb} GB"
            )
        if free < self.min_free_vram_gb:
            raise SystemExit(
                f"memory guard at {where}: free GPU memory {free:.2f} GB < {self.min_free_vram_gb} GB"
            )

    def stats(self) -> dict:
        return {
            "peak_private_ram_gb": round(self.peak_ram_gb, 3),
            "free_vram_start_gb": round(self.free_vram_start_gb, 3),
            "min_free_vram_gb": round(self.min_free_seen_gb, 3),
            "peak_device_vram_drop_gb": round(
                self.free_vram_start_gb - self.min_free_seen_gb, 3
            ),
            "max_ram_gb": self.max_ram_gb,
            "min_free_vram_guard_gb": self.min_free_vram_gb,
        }


def _write_png(path: Path, bgr: np.ndarray) -> None:
    import cv2  # noqa: PLC0415

    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), bgr, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
        raise SystemExit(f"could not write {path}")


def cmd_b_clean(a) -> None:
    from training.data_prep.segment_decode import (  # noqa: PLC0415
        iter_frames_from_segments,
    )

    guard = MemoryGuard(a.max_ram_gb, a.min_free_vram_gb)
    guard.check("start")
    game = json.loads(a.game_json.read_bytes())
    vrot = int(game.get("video_rotation") or 0)
    targets = sorted({int(v) for v in a.frames.split(",")})
    a.out_dir.mkdir(parents=True, exist_ok=True)
    modes = a.modes.split(",")
    cleaners = {}
    written = []
    started = time.monotonic()
    # One effect per mode for the whole run: the filter is stateless (a frame's output is
    # bit-identical fresh or after other frames), and rebuilding an effect at full panorama
    # size leaks about 0.5 GB of GPU memory per rebuild.
    for g, bgr in iter_frames_from_segments(
        a.segments_dir, game["segments"], targets, vrot, hwaccel=False
    ):
        h, w = bgr.shape[:2]
        if not cleaners:
            for m in modes:
                cleaners[m] = Vfx(m, w, h, tile=a.tile)
            guard.check("effects loaded")
        _write_png(a.out_dir / "raw" / f"{g}.png", bgr)
        for m in modes:
            _write_png(a.out_dir / m / f"{g}.png", cleaners[m](bgr))
        del bgr
        written.append(g)
        guard.check(f"frame {g}")
        print(
            json.dumps(
                {
                    "frame": g,
                    "done": len(written),
                    "of": len(targets),
                    "ram_gb": round(guard.peak_ram_gb, 2),
                    "min_free_vram_gb": round(guard.min_free_seen_gb, 2),
                }
            ),
            flush=True,
        )
    if written != targets:
        raise SystemExit(f"wrote {len(written)} of {len(targets)} target frames")
    stats = {m: cleaners[m].stats() for m in modes}
    for c in cleaners.values():
        c.close()
    index = {
        "game_id": game["game_id"],
        "game_json_sha256": _sha256(a.game_json),
        "video_rotation": vrot,
        "frames": written,
        "modes": modes,
        "layout": "<variant>/<global frame>.png, variant in raw + modes",
        "vfx": stats,
        "memory": guard.stats(),
        "wall_seconds": round(time.monotonic() - started, 2),
        "versions": vfx_versions(),
    }
    (a.out_dir / "index.json").write_text(json.dumps(index, indent=1), "utf-8")
    print(json.dumps(index), flush=True)


def cmd_b_detect(a) -> None:
    import onnxruntime as ort  # noqa: PLC0415

    from video_grouper.inference.ball_detector import (  # noqa: PLC0415
        DetectorConfig,
        DetectorFrame,
        create_session,
    )
    from video_grouper.inference.detr_detector import DetrBoxDetector  # noqa: PLC0415

    if _sha256(a.b_model) != a.b_sha256.lower():
        raise SystemExit("B model digest differs")
    index = json.loads((a.in_dir / "index.json").read_text("utf-8"))
    game = json.loads(a.game_json.read_bytes())
    polygon = np.asarray(game["field_polygon"], np.float32).reshape(-1, 2)
    offsets = {s["seg"]: int(s["global_offset"]) for s in game["segments"]}
    labels = {}
    for line in a.labels.read_text("utf-8").splitlines():
        row = json.loads(line)
        if row.get("a") == "ball" and row.get("seg") in offsets:
            labels[offsets[row["seg"]] + int(row["f"])] = row["p"]
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    session = create_session(a.b_model, use_gpu=True, sess_options=opts)
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise SystemExit(f"B did not open on CUDA: {session.get_providers()}")
    result = {"frames": index["frames"], "labels": {}, "variants": {}}
    import cv2  # noqa: PLC0415

    guard = MemoryGuard(a.max_ram_gb, a.min_free_vram_gb)
    guard.check("session open")
    for variant in ["raw", *index["modes"]]:
        det = None
        rows_out, t0 = [], time.monotonic()
        for g in index["frames"]:
            bgr = cv2.imread(str(a.in_dir / variant / f"{g}.png"), cv2.IMREAD_COLOR)
            if bgr is None:
                raise SystemExit(f"missing {variant}/{g}.png")
            if det is None:
                det = DetrBoxDetector(
                    session,
                    DetectorConfig(polygon, bgr.shape[1], bgr.shape[0], stride=1),
                )
            rows = det.detect(DetectorFrame(bgr, g, 0.0))
            rows_out.append(
                [[float(v) if v is not None else None for v in r] for r in rows]
            )
            del bgr
            guard.check(f"{variant} frame {g}")
        result["variants"][variant] = {
            "rows": rows_out,
            "seconds": round(time.monotonic() - t0, 2),
        }
    for g in index["frames"]:
        if g in labels:
            result["labels"][str(g)] = labels[g]
    summary = {}
    for variant, data in result["variants"].items():
        hits = dict.fromkeys((0.1, 0.3, 0.5), 0)
        top1 = 0
        label_scores = []
        alarms = []
        for g, rows in zip(index["frames"], data["rows"], strict=True):
            strong = [r for r in rows if r[2] >= 0.3]
            if g in labels:
                lx, ly = labels[g]
                near = [r for r in rows if np.hypot(r[0] - lx, r[1] - ly) <= a.radius]
                best = max((r[2] for r in near), default=0.0)
                label_scores.append(round(best, 3))
                for t in hits:
                    hits[t] += best >= t
                if rows:
                    top = max(rows, key=lambda r: r[2])
                    top1 += bool(np.hypot(top[0] - lx, top[1] - ly) <= a.radius)
                far_strong = [
                    r for r in strong if np.hypot(r[0] - lx, r[1] - ly) > a.radius
                ]
                alarms.append(len(far_strong))
            else:
                alarms.append(max(0, len(strong) - 1))
        summary[variant] = {
            "labelled_frames": len(label_scores),
            "hit_at": {str(k): v for k, v in hits.items()},
            "top1_is_ball": top1,
            "ball_score_per_label": label_scores,
            "mean_ball_score": round(float(np.mean(label_scores)), 3)
            if label_scores
            else None,
            "mean_candidates_ge_0.3": round(
                float(
                    np.mean([sum(r[2] >= 0.3 for r in rows) for rows in data["rows"]])
                ),
                2,
            ),
            "mean_other_strong_rows": round(float(np.mean(alarms)), 2),
            "seconds": data["seconds"],
        }
    out = {
        "game_id": index["game_id"],
        "b_sha256": a.b_sha256.lower(),
        "providers": session.get_providers(),
        "radius_px": a.radius,
        "index": index,
        "summary": summary,
        "memory": guard.stats(),
        "raw_rows": result,
    }
    a.output.write_text(json.dumps(out, indent=1), "utf-8")
    print(json.dumps({"summary": summary}, indent=1), flush=True)


# ---------------------------------------------------------------- stack / crops


def _caption(image, text, scale=0.8):
    import cv2  # noqa: PLC0415

    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    cv2.rectangle(image, (0, 0), (tw + 16, th + 16), (0, 0, 0), -1)
    cv2.putText(
        image,
        text,
        (8, th + 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return image


def _inputs(specs):
    out = []
    for spec in specs:
        label, path = spec.split("=", 1)
        out.append((label, Path(path)))
    return out


def cmd_stack(a) -> None:
    import cv2  # noqa: PLC0415

    inputs = _inputs(a.input)
    readers = [read_video(p) for _, p in inputs]
    rate = readers[0][0]
    pw, ph = (int(v) for v in a.panel.split("x"))
    wr = Writer(a.output, pw, ph * len(inputs), rate)
    wr.stream.options = {"crf": "14", "preset": "medium"}
    counts = 0
    iters = [r[1] for r in readers]
    while True:
        frames = [next(it, None) for it in iters]
        if all(f is None for f in frames):
            break
        if any(f is None for f in frames):
            raise SystemExit(f"inputs differ in length after {counts} frames")
        panels = [
            _caption(cv2.resize(f, (pw, ph), interpolation=cv2.INTER_AREA), label)
            for f, (label, _) in zip(frames, inputs, strict=True)
        ]
        wr.write(np.vstack(panels))
        counts += 1
    wr.close()
    _receipt(a.output, {"inputs": [[lb, str(p)] for lb, p in inputs], "frames": counts})


def sharpness(gray: np.ndarray) -> float:
    import cv2  # noqa: PLC0415

    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def blockiness(gray: np.ndarray) -> float:
    """Mean |step| across 8-px block boundaries over the mean |step| elsewhere (1.0 = no grid)."""
    g = gray.astype(np.float32)
    dx = np.abs(np.diff(g, axis=1))
    dy = np.abs(np.diff(g, axis=0))
    bx = (np.arange(dx.shape[1]) % 8) == 7
    by = (np.arange(dy.shape[0]) % 8) == 7
    on = dx[:, bx].mean() + dy[by, :].mean()
    off = dx[:, ~bx].mean() + dy[~by, :].mean()
    return float(on / off) if off else 1.0


def cmd_crops(a) -> None:
    import cv2  # noqa: PLC0415

    inputs = _inputs(a.input)
    rois = []
    for spec in a.roi or []:
        name, rect = spec.split(":")
        rois.append((name, *(int(v) for v in rect.split(","))))
    want = [int(v) for v in a.frames.split(",")] if a.frames else []
    a.out_dir.mkdir(parents=True, exist_ok=True)
    grabbed = {f: [] for f in want}
    metrics = {}
    for label, path in inputs:
        _, frames = read_video(path)
        sh, bl, n = [], [], 0
        for i, bgr in enumerate(frames):
            if i % a.metric_every == 0:
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                sh.append(sharpness(gray))
                bl.append(blockiness(gray))
            if i in grabbed:
                grabbed[i].append((label, bgr))
            n += 1
        metrics[label] = {
            "path": str(path),
            "frames": n,
            "laplacian_var": round(float(np.mean(sh)), 2),
            "blockiness_8x8": round(float(np.mean(bl)), 4),
            **probe(path),
        }
    for f, items in grabbed.items():
        if len(items) != len(inputs):
            raise SystemExit(f"frame {f} missing from some inputs")
        if a.preview:
            prev = items[0][1].copy()
            for name, x, y, w, h in rois:
                cv2.rectangle(prev, (x, y), (x + w, y + h), (0, 255, 255), 2)
                cv2.putText(prev, name, (x, max(20, y - 6)), 0, 0.8, (0, 255, 255), 2)
            cv2.imwrite(str(a.out_dir / f"{a.name}_f{f:04d}_preview.png"), prev)
        for name, x, y, w, h in rois:
            tiles = []
            for label, bgr in items:
                piece = bgr[y : y + h, x : x + w]
                piece = cv2.resize(
                    piece, (w * a.zoom, h * a.zoom), interpolation=cv2.INTER_NEAREST
                )
                tiles.append(_caption(piece, label, 0.7))
            cols = a.cols
            while len(tiles) % cols:
                tiles.append(np.zeros_like(tiles[0]))
            rows = [np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)]
            cv2.imwrite(
                str(a.out_dir / f"{a.name}_f{f:04d}_{name}.png"), np.vstack(rows)
            )
    out = a.out_dir / f"{a.name}_metrics.json"
    out.write_text(
        json.dumps({"rois": rois, "frames": want, "metrics": metrics}, indent=1)
    )
    print(json.dumps(metrics), flush=True)


def cmd_align(a) -> None:
    """For each frame of ``--test``, the index of the best-matching ``--ref`` frame (both shrunk
    to 160 px wide grey) within +-``window`` frames: shows dropped or reordered frames."""
    import cv2  # noqa: PLC0415

    def small(path):
        _, frames = read_video(path)
        out = []
        for bgr in frames:
            g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
            out.append(
                cv2.resize(
                    g,
                    (160, round(160 * g.shape[0] / g.shape[1])),
                    interpolation=cv2.INTER_AREA,
                )
            )
        return out

    ref, test = small(a.ref), small(a.test)
    best = []
    for i, t in enumerate(test):
        lo, hi = max(0, i - a.window), min(len(ref), i + a.window + 1)
        errs = [float(np.mean((ref[j] - t) ** 2)) for j in range(lo, hi)]
        best.append(lo + int(np.argmin(errs)))
    offsets = [b - i for i, b in enumerate(best)]
    out = {
        "ref": str(a.ref),
        "test": str(a.test),
        "ref_frames": len(ref),
        "test_frames": len(test),
        "aligned_same_index": sum(o == 0 for o in offsets),
        "offset_counts": {str(k): offsets.count(k) for k in sorted(set(offsets))},
        "first_20_best_ref_index": best[:20],
        "last_5_best_ref_index": best[-5:],
        "non_monotonic_steps": sum(
            b <= p for p, b in zip(best, best[1:], strict=False)
        ),
    }
    print(json.dumps(out), flush=True)
    if a.output:
        a.output.write_text(json.dumps(out, indent=1), "utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("extract")
    e.add_argument("--game-json", type=Path)
    e.add_argument("--segments-dir", type=Path)
    e.add_argument("--clip", type=Path)
    e.add_argument("--start", type=int, required=True)
    e.add_argument("--end", type=int, required=True)
    e.add_argument("--crop", action="append", help="name:x,y,w,h (native px)")
    e.add_argument("--name", required=True)
    e.add_argument("--out-dir", type=Path, required=True)

    en = sub.add_parser("encode")
    en.add_argument("--input", type=Path, required=True)
    en.add_argument("--size", help="WxH; omit to keep the input size")
    en.add_argument("--bitrate", default="8M")
    en.add_argument("--output", type=Path, required=True)

    v = sub.add_parser("vfx")
    v.add_argument("--input", type=Path, required=True)
    v.add_argument("--mode", required=True, help="e.g. DENOISE_HIGH, DEBLUR_HIGH")
    v.add_argument("--tile", type=int, default=0)
    v.add_argument(
        "--size", help="WxH: upscale (VSR modes LOW..ULTRA) instead of scale 1"
    )
    v.add_argument("--output", type=Path, required=True)

    bc = sub.add_parser("b-clean")
    bc.add_argument("--game-json", type=Path, required=True)
    bc.add_argument("--segments-dir", type=Path, required=True)
    bc.add_argument("--frames", required=True, help="comma-separated global frames")
    bc.add_argument("--modes", default="DENOISE_HIGH,DEBLUR_HIGH")
    bc.add_argument("--tile", type=int, default=0)
    bc.add_argument("--out-dir", type=Path, required=True)
    bc.add_argument("--max-ram-gb", type=float, default=3.0)
    bc.add_argument("--min-free-vram-gb", type=float, default=1.5)

    bd = sub.add_parser("b-detect")
    bd.add_argument("--in-dir", type=Path, required=True)
    bd.add_argument("--game-json", type=Path, required=True)
    bd.add_argument("--labels", type=Path, required=True)
    bd.add_argument("--b-model", type=Path, required=True)
    bd.add_argument("--b-sha256", required=True)
    bd.add_argument("--radius", type=float, default=40.0)
    bd.add_argument("--output", type=Path, required=True)
    bd.add_argument("--max-ram-gb", type=float, default=3.0)
    bd.add_argument("--min-free-vram-gb", type=float, default=1.5)

    s = sub.add_parser("stack")
    s.add_argument(
        "--input", action="append", required=True, help="label=path, top first"
    )
    s.add_argument("--panel", default="1280x720")
    s.add_argument("--output", type=Path, required=True)

    c = sub.add_parser("crops")
    c.add_argument("--input", action="append", required=True, help="label=path")
    c.add_argument("--roi", action="append", help="name:x,y,w,h")
    c.add_argument("--frames", default="")
    c.add_argument("--zoom", type=int, default=3)
    c.add_argument("--cols", type=int, default=1)
    c.add_argument("--metric-every", type=int, default=5)
    c.add_argument("--preview", action="store_true")
    c.add_argument("--name", required=True)
    c.add_argument("--out-dir", type=Path, required=True)

    al = sub.add_parser("align")
    al.add_argument("--ref", type=Path, required=True)
    al.add_argument("--test", type=Path, required=True)
    al.add_argument("--window", type=int, default=4)
    al.add_argument("--output", type=Path)

    a = p.parse_args()
    {
        "extract": cmd_extract,
        "encode": cmd_encode,
        "vfx": cmd_vfx,
        "b-clean": cmd_b_clean,
        "b-detect": cmd_b_detect,
        "stack": cmd_stack,
        "crops": cmd_crops,
        "align": cmd_align,
    }[a.cmd](a)


if __name__ == "__main__":
    main()
