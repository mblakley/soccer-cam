"""Where a GPU job's time goes, and what load it puts on the machine.

Measurement only: it changes no detection code and writes no training data.

``detect``
    Runs the product's ``detect_video_candidates`` unchanged on one clip, with
    whatever detection code the checkout has (before or after #278), and splits
    each detected frame's time into inference, the rest of ``detect``, and the
    loop outside it (decoding), as ``run_detect_bench`` describes. It samples the load profile every second, writes a report and, with
    ``--cands-out``, the candidates, so ``compare`` can check a variant.
    ``--cuda-option key=value`` opens the session with CUDA provider options
    (a variant); without it the session is the product's ``create_session``.

``profile -- <command>``
    Runs any command (a trainer, a dump) under the same load sampler.

``compare A B``
    The drop-in bar for a faster setting (gate steward, 2026-12-06). In every
    frame, rows at or above ``--floor`` must pair one to one, within
    ``--pos-tol`` px and ``--max-score-diff``, and the top-scored rows must
    pair. Exits 1 on any difference.

Run from a checkout with ``python -m training.tools.gpu_stage_bench ...``, or run
this file by path with ``PYTHONPATH`` set to another checkout, to measure that
checkout's detection code. ``detect`` also needs the guard over the games kept for testing: if that
checkout has none, put ``training/data_prep/game_use.py`` beside this file.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np

SAMPLE_SECONDS = 1.0
_NVSMI_FIELDS = (
    "utilization.gpu",
    "memory.used",
    "memory.total",
    "clocks.sm",
    "power.draw",
    "temperature.gpu",
)


# --- load profile ------------------------------------------------------------


def parse_nvsmi_line(line: str) -> dict | None:
    """One ``nvidia-smi --query-gpu=... --format=csv,noheader,nounits`` line.

    Returns None for a line that isn't a full sample. A field nvidia-smi reports
    as ``[N/A]`` is None.
    """
    parts = [p.strip() for p in line.split(",")]
    if len(parts) != len(_NVSMI_FIELDS):
        return None
    out: dict = {}
    for name, raw in zip(_NVSMI_FIELDS, parts, strict=True):
        try:
            out[name] = float(raw)
        except ValueError:
            out[name] = None
    return out


def summarize(values: list[float | None]) -> dict | None:
    """median, p90 and max of the non-missing values."""
    v = np.asarray([x for x in values if x is not None], float)
    if v.size == 0:
        return None
    return {
        "median": round(float(np.median(v)), 3),
        "p90": round(float(np.percentile(v, 90)), 3),
        "max": round(float(v.max()), 3),
        "n": int(v.size),
    }


class LoadSampler:
    """Samples the GPU (nvidia-smi) and a process tree's CPU and RAM every second.

    ``pid`` is the process whose tree is measured (this one by default). CPU is
    reported as cores used (CPU seconds per wall second, summed over the tree),
    so 1.0 is one core busy. Without nvidia-smi the GPU fields are missing,
    which the report shows; it is never an error, because the CPU-only run is a
    valid measurement too.
    """

    def __init__(self, pid: int | None = None, gpu_index: int = 0) -> None:
        try:
            import psutil  # noqa: PLC0415
        except ImportError as e:
            raise SystemExit(
                "the load profile needs psutil (pip install psutil); refusing to "
                "measure without it"
            ) from e

        self._psutil = psutil
        self.pid = pid or os.getpid()
        self.gpu_index = gpu_index
        self.samples: list[dict] = []
        self.gpu_samples: list[dict] = []
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._smi: subprocess.Popen | None = None

    def _tree_cpu_rss(self) -> tuple[float, int]:
        ps = self._psutil
        cpu, rss = 0.0, 0
        try:
            root = ps.Process(self.pid)
            procs = [root, *root.children(recursive=True)]
        except ps.NoSuchProcess:
            return cpu, rss
        for p in procs:
            try:
                t = p.cpu_times()
                cpu += t.user + t.system
                rss += p.memory_info().rss
            except (ps.NoSuchProcess, ps.AccessDenied):
                continue
        return cpu, rss

    def _cpu_loop(self) -> None:
        ps = self._psutil
        ps.cpu_percent(None)
        last_cpu, _ = self._tree_cpu_rss()
        last_t = time.monotonic()
        while not self._stop.wait(SAMPLE_SECONDS):
            cpu, rss = self._tree_cpu_rss()
            now = time.monotonic()
            dt = now - last_t
            self.samples.append(
                {
                    "t": now,
                    "cores": (cpu - last_cpu) / dt if dt > 0 else None,
                    "rss_gb": rss / 2**30,
                    "system_cpu_pct": ps.cpu_percent(None),
                    "ram_available_gb": ps.virtual_memory().available / 2**30,
                }
            )
            last_cpu, last_t = cpu, now

    def _gpu_loop(self) -> None:
        assert self._smi is not None and self._smi.stdout is not None
        for line in self._smi.stdout:
            sample = parse_nvsmi_line(line)
            if sample is not None:
                sample["t"] = time.monotonic()
                self.gpu_samples.append(sample)

    def __enter__(self) -> LoadSampler:
        exe = shutil.which("nvidia-smi")
        if exe:
            self._smi = subprocess.Popen(
                [
                    exe,
                    f"--id={self.gpu_index}",
                    f"--query-gpu={','.join(_NVSMI_FIELDS)}",
                    "--format=csv,noheader,nounits",
                    f"-lms={int(SAMPLE_SECONDS * 1000)}",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            self._threads.append(threading.Thread(target=self._gpu_loop, daemon=True))
        self._threads.append(threading.Thread(target=self._cpu_loop, daemon=True))
        for t in self._threads:
            t.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._smi is not None:
            self._smi.terminate()
            with contextlib.suppress(subprocess.TimeoutExpired):
                self._smi.wait(5)
        for t in self._threads:
            t.join(5)

    def report(self) -> dict:
        def col(rows: list[dict], key: str) -> list:
            return [r.get(key) for r in rows]

        return {
            "sample_seconds": SAMPLE_SECONDS,
            "cores_used": summarize(col(self.samples, "cores")),
            "process_rss_gb": summarize(col(self.samples, "rss_gb")),
            "system_cpu_pct": summarize(col(self.samples, "system_cpu_pct")),
            "ram_available_gb": summarize(col(self.samples, "ram_available_gb")),
            "gpu_util_pct": summarize(col(self.gpu_samples, "utilization.gpu")),
            "vram_used_mib": summarize(col(self.gpu_samples, "memory.used")),
            "vram_total_mib": summarize(col(self.gpu_samples, "memory.total")),
            "sm_clock_mhz": summarize(col(self.gpu_samples, "clocks.sm")),
            "power_w": summarize(col(self.gpu_samples, "power.draw")),
            "temperature_c": summarize(col(self.gpu_samples, "temperature.gpu")),
        }


def environment() -> dict:
    env: dict = {
        "host": platform.node(),
        "python": sys.version.split()[0],
        "cpu": platform.processor(),
        "logical_cpus": os.cpu_count(),
    }
    exe = shutil.which("nvidia-smi")
    if exe:
        out = subprocess.run(
            [exe, "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        ).stdout.strip()
        env["gpu"] = out or None
    try:
        import psutil  # noqa: PLC0415

        env["ram_total_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
    except ImportError:
        pass
    return env


# --- detect: the product loop, timed ------------------------------------------

_GPU_PROVIDERS = ("CUDAExecutionProvider", "DmlExecutionProvider")
# ``ball_detector.DecodeAhead`` names its thread this.
DECODE_THREAD_NAME = "ball-detect-decode"


class TimedSession:
    """An ONNX Runtime session whose ``run`` calls are timed; everything else is
    the session's own."""

    def __init__(self, inner) -> None:
        self._inner = inner
        self.run_seconds: list[float] = []

    def run(self, *args, **kwargs):
        t = time.perf_counter()
        try:
            return self._inner.run(*args, **kwargs)
        finally:
            self.run_seconds.append(time.perf_counter() - t)

    def __getattr__(self, name):
        return getattr(self._inner, name)


class TimedDetector:
    """The detector ``detect_video_candidates`` built, with its ``detect`` calls
    timed (sampled and unsampled frames apart); everything else is its own."""

    def __init__(self, inner, sampled) -> None:
        self._inner = inner
        self._sampled = sampled
        self.sampled_seconds: list[float] = []
        self.unsampled_seconds = 0.0
        self.frames = 0

    def detect(self, frame):
        t = time.perf_counter()
        try:
            return self._inner.detect(frame)
        finally:
            dt = time.perf_counter() - t
            self.frames += 1
            if self._sampled(frame.index):
                self.sampled_seconds.append(dt)
            else:
                self.unsampled_seconds += dt

    def __getattr__(self, name):
        return getattr(self._inner, name)


class TimedFrames(Iterator):
    """A frame source, with the time spent getting each frame from it.

    Stops after ``max_frames`` frames (None = all). ``close`` reaches the
    wrapped source, so the product's cleanup runs unchanged.
    """

    def __init__(self, inner, max_frames: int | None) -> None:
        self._inner = inner
        self.max_frames = max_frames
        self.wait_seconds: list[float] = []
        self.frames = 0

    def __next__(self):
        if self.max_frames is not None and self.frames >= self.max_frames:
            raise StopIteration
        t = time.perf_counter()
        item = next(self._inner)
        self.wait_seconds.append(time.perf_counter() - t)
        self.frames += 1
        return item

    def close(self) -> None:
        close = getattr(self._inner, "close", None)
        if close is not None:
            close()


@contextlib.contextmanager
def instrumented(max_frames: int | None):
    """Times the detector ``detect_video_candidates`` builds and, where the code
    has them (#278 on), its frame sources. Restores everything on exit.

    Yields ``(detectors, loop, thread)``: the timed detectors, the frame sources
    the detection loop reads, and the serial decoders the decode thread runs
    inside itself (its time there is decoding plus colour conversion, done
    beside inference). Older code decodes inside the loop and has no frame
    sources to wrap: ``loop`` stays empty and ``max_frames`` is refused.
    """
    from video_grouper.inference import ball_detector as bd  # noqa: PLC0415

    has_sources = hasattr(bd, "decoded_frames") and hasattr(bd, "inline_frames")
    if max_frames is not None and not has_sources:
        raise SystemExit(
            "this checkout's detection loop has no frame source to stop: "
            "give a clip of the length to measure instead of --seconds"
        )
    detectors: list[TimedDetector] = []
    loop: list[TimedFrames] = []
    thread: list[TimedFrames] = []
    saved = {"create_detector": bd.create_detector}

    def build_detector(session, config):
        d = TimedDetector(saved["create_detector"](session, config), config.sampled)
        detectors.append(d)
        return d

    def wrap(factory):
        def build(*args, **kwargs):
            on_thread = threading.current_thread().name == DECODE_THREAD_NAME
            # The loop's limit stops the decode thread too, when it closes it.
            src = TimedFrames(
                factory(*args, **kwargs), None if on_thread else max_frames
            )
            (thread if on_thread else loop).append(src)
            return src

        return build

    bd.create_detector = build_detector
    if has_sources:
        saved["decoded_frames"] = bd.decoded_frames
        saved["inline_frames"] = bd.inline_frames
        bd.decoded_frames = wrap(saved["decoded_frames"])
        bd.inline_frames = wrap(saved["inline_frames"])
    try:
        yield detectors, loop, thread
    finally:
        for name, value in saved.items():
            setattr(bd, name, value)


def candidates_sha256(cands: dict) -> str:
    """The digest ``ball_detect``'s identity checks use: sorted-key JSON."""
    return hashlib.sha256(json.dumps(cands, sort_keys=True).encode()).hexdigest()


def _per_frame(total: float | None, n: int) -> float | None:
    return round(total / n, 4) if n and total is not None else None


def _share(part: float | None, wall: float) -> float | None:
    return round(part / wall, 3) if wall and part is not None else None


def run_detect_bench(
    video: Path,
    session,
    polygon: np.ndarray,
    *,
    max_frames: int | None = None,
    sampler: LoadSampler | None = None,
    **detect_kw,
) -> tuple[dict, dict]:
    """Run the product detection loop on ``video`` and time its stages.

    Returns ``(cands, report)``; ``cands`` is what ``detect_video_candidates``
    returned. Per detected frame:
    - ``inference``: ``session.run`` (with its host-device copies);
    - ``detect_other``: the rest of ``detect`` (tile resize and normalisation,
      decoding the rows, NMS; for the heatmap model, the band warp of every
      frame it reads);
    - ``outside_detect``: the loop's time outside ``detect``: decoding and
      colour conversion in a serial loop, waiting for the decode thread in a
      threaded one;
    - ``decode_thread_work`` (threaded only): the decode thread's own decoding
      and conversion, beside inference.
    """
    from video_grouper.inference import ball_detector as bd  # noqa: PLC0415

    timed = TimedSession(session)
    with (
        instrumented(max_frames) as (detectors, loop, thread),
        sampler or contextlib.nullcontext(),
    ):
        t0 = time.perf_counter()
        cands, info = bd.detect_video_candidates(video, timed, polygon, **detect_kw)
        wall = time.perf_counter() - t0
    if len(detectors) != 1 or len(loop) > 1 or len(thread) > 1:
        raise RuntimeError(
            f"expected one detector and frame source, saw {len(detectors)}, "
            f"{len(loop)} (and {len(thread)} on the thread)"
        )
    det = detectors[0]
    n_det = len(cands)
    infer = float(sum(timed.run_seconds))
    in_detect = float(sum(det.sampled_seconds)) + det.unsampled_seconds
    thread_work = float(sum(thread[0].wait_seconds)) if thread else None
    runs = np.asarray(timed.run_seconds, float)
    stages = {
        "inference": infer,
        "detect_other": in_detect - infer,
        "outside_detect": wall - in_detect,
        "decode_thread_work": thread_work,
    }
    report = {
        "frames_read": det.frames,
        "detected_frames": n_det,
        "candidates": sum(len(r) for r in cands.values()),
        "candidates_sha256": candidates_sha256(cands),
        "decode": "threaded" if thread else "inline",
        "wall_s": round(wall, 2),
        "per_detected_frame_s": {
            "total": _per_frame(wall, n_det),
            **{k: _per_frame(v, n_det) for k, v in stages.items()},
        },
        # decode_thread_work near 1.0: the decode thread never rests, so
        # decoding sets the pace.
        "share": {k: _share(v, wall) for k, v in stages.items()},
        "session_runs": {
            "count": int(runs.size),
            "per_detected_frame": round(runs.size / n_det, 2) if n_det else None,
            "p50_ms": round(float(np.median(runs)) * 1000, 2) if runs.size else None,
            "p90_ms": round(float(np.percentile(runs, 90)) * 1000, 2)
            if runs.size
            else None,
            "first_ms": round(float(runs[0]) * 1000, 1) if runs.size else None,
        },
        "info": info,
    }
    if sampler is not None:
        report["load"] = sampler.report()
    return cands, report


def _parse_options(pairs: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in pairs:
        key, sep, value = p.partition("=")
        if not sep or not key:
            raise SystemExit(f"--cuda-option needs key=value, got {p!r}")
        out[key] = value
    return out


def open_session(model: Path, *, cpu: bool, cuda_options: dict[str, str]):
    """The product's session, or (with CUDA options) a variant of it.

    Refuses a GPU run whose session did not get a GPU provider: a silent CPU
    fallback would make the measurement meaningless.
    """
    import onnxruntime as ort  # noqa: PLC0415

    from video_grouper.inference import ball_detector as bd  # noqa: PLC0415

    if cuda_options:
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise SystemExit(
                "--cuda-option given but this onnxruntime has no CUDA provider"
            )
        requested = [("CUDAExecutionProvider", cuda_options), "CPUExecutionProvider"]
        create_ort_session = getattr(bd, "create_ort_session", None)
        if create_ort_session is None:  # the benchmark also runs against older archives
            sess = ort.InferenceSession(str(model), providers=requested)
        else:
            sess = create_ort_session(ort, str(model), providers=requested)
    else:
        sess = bd.create_session(model, use_gpu=not cpu)
    providers = list(sess.get_providers())
    if not cpu and providers[0] not in getattr(bd, "GPU_PROVIDERS", _GPU_PROVIDERS):
        raise SystemExit(
            f"asked for a GPU but the session runs on {providers}; refusing"
        )
    return sess, providers


def cmd_detect(a) -> None:
    try:
        from training.data_prep import game_use  # noqa: PLC0415
    except ImportError:  # the measured checkout is from before the guard
        import game_use  # noqa: PLC0415
    game_use.require(a.video)
    import onnxruntime as ort  # noqa: PLC0415

    payload = json.loads(Path(a.polygon or a.game_json).read_text(encoding="utf-8"))
    polygon = np.asarray(payload["polygon" if a.polygon else "field_polygon"], float)
    cuda_options = _parse_options(a.cuda_option)
    sess, providers = open_session(Path(a.model), cpu=a.cpu, cuda_options=cuda_options)
    kw: dict = {
        "stride": a.stride,
        "threshold": a.threshold,
        "top_k": a.top_k,
        "tile_w": a.tile_w,
        "overlap": a.overlap,
    }
    # Only when set: code from before #278 has no decode_threads.
    for name in ("box_format", "ball_class", "target_width", "decode_threads"):
        if getattr(a, name) is not None:
            kw[name] = getattr(a, name)
    max_frames = round(a.seconds * a.fps_hint) if a.seconds else None
    sampler = LoadSampler(gpu_index=a.gpu_index)
    cands, report = run_detect_bench(
        Path(a.video), sess, polygon, max_frames=max_frames, sampler=sampler, **kw
    )
    report = {
        "tool": "gpu_stage_bench detect",
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "label": a.label,
        "video": str(a.video),
        "model": str(a.model),
        "model_sha256": hashlib.sha256(Path(a.model).read_bytes()).hexdigest(),
        "onnxruntime": ort.__version__,
        "providers": providers,
        "cuda_options": cuda_options,
        "detect_args": kw,
        "max_frames": max_frames,
        "environment": environment(),
        **report,
    }
    _write_json(Path(a.out), report)
    if a.cands_out:
        _write_json(Path(a.cands_out), {str(k): v for k, v in cands.items()})
    print(
        json.dumps(
            {
                k: report[k]
                for k in ("detected_frames", "wall_s", "per_detected_frame_s", "share")
            }
        )
    )


# --- profile: any command under the sampler ------------------------------------


def cmd_profile(a) -> None:
    if not a.command:
        raise SystemExit("profile needs a command after --")
    cmd = a.command[1:] if a.command[0] == "--" else a.command
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd)
    with LoadSampler(pid=proc.pid, gpu_index=a.gpu_index) as sampler:
        code = proc.wait()
    report = {
        "tool": "gpu_stage_bench profile",
        "label": a.label,
        "command": cmd,
        "exit_code": code,
        "wall_s": round(time.perf_counter() - t0, 2),
        "environment": environment(),
        "load": sampler.report(),
    }
    _write_json(Path(a.out), report)
    print(json.dumps({"exit_code": code, "wall_s": report["wall_s"]}))
    if code:
        raise SystemExit(code)


# --- compare: the drop-in bar ------------------------------------------------------


def _pair_rows(
    a_rows: list, b_rows: list, pos_tol: float, max_score_diff: float
) -> list[str]:
    """Pair rows one to one (closest position first). Returns the problems."""
    problems: list[str] = []
    free = list(range(len(b_rows)))
    for ra in sorted(a_rows, key=lambda r: -r[2]):
        best, best_d = None, None
        for j in free:
            rb = b_rows[j]
            d = max(abs(ra[0] - rb[0]), abs(ra[1] - rb[1]))
            if d <= pos_tol and (best_d is None or d < best_d):
                best, best_d = j, d
        if best is None:
            problems.append(f"row {ra[:3]} has no partner")
            continue
        free.remove(best)
        diff = abs(ra[2] - b_rows[best][2])
        if diff > max_score_diff:
            problems.append(f"row {ra[:3]} score differs by {diff:.2g}")
    problems.extend(f"row {b_rows[j][:3]} has no partner" for j in free)
    return problems


def compare_candidates(
    a: dict, b: dict, *, floor: float, pos_tol: float, max_score_diff: float
) -> dict:
    """The drop-in bar between two candidate sets (frame index -> rows)."""
    frames = sorted(set(a) | set(b), key=int)
    bad: dict[str, list[str]] = {}
    max_diff = 0.0
    for f in frames:
        if f not in a or f not in b:
            bad[str(f)] = ["frame missing on one side"]
            continue
        ra = [r for r in a[f] if r[2] >= floor]
        rb = [r for r in b[f] if r[2] >= floor]
        problems = _pair_rows(ra, rb, pos_tol, max_score_diff)
        if ra and rb:
            ta, tb = max(ra, key=lambda r: r[2]), max(rb, key=lambda r: r[2])
            if max(abs(ta[0] - tb[0]), abs(ta[1] - tb[1])) > pos_tol:
                problems.append(f"top-1 differs: {ta[:3]} vs {tb[:3]}")
        for r1 in ra:
            for r2 in rb:
                if max(abs(r1[0] - r2[0]), abs(r1[1] - r2[1])) <= pos_tol:
                    max_diff = max(max_diff, abs(r1[2] - r2[2]))
        if problems:
            bad[str(f)] = problems
    return {
        "frames": len(frames),
        "frames_differing": len(bad),
        "max_paired_score_diff": max_diff,
        "pass": not bad,
        "bar": {
            "floor": floor,
            "pos_tol_px": pos_tol,
            "max_score_diff": max_score_diff,
        },
        "differences": dict(list(bad.items())[:50]),
    }


def cmd_compare(a) -> None:
    left = json.loads(Path(a.a).read_text(encoding="utf-8"))
    right = json.loads(Path(a.b).read_text(encoding="utf-8"))
    result = compare_candidates(
        left, right, floor=a.floor, pos_tol=a.pos_tol, max_score_diff=a.max_score_diff
    )
    if a.out:
        _write_json(Path(a.out), result)
    print(
        json.dumps(
            {
                k: result[k]
                for k in ("frames", "frames_differing", "max_paired_score_diff", "pass")
            }
        )
    )
    if not result["pass"]:
        raise SystemExit(1)


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("detect", help="time the product ball_detect loop on a clip")
    d.add_argument("--video", required=True)
    d.add_argument("--model", required=True)
    poly = d.add_mutually_exclusive_group(required=True)
    poly.add_argument("--polygon", help='JSON file with a "polygon" key')
    poly.add_argument(
        "--game-json",
        help="game.json: its field_polygon, as run_pipeline_chain reads it",
    )
    d.add_argument("--out", required=True, help="report JSON")
    d.add_argument("--cands-out", help="candidates JSON, for compare")
    d.add_argument("--label", default="")
    d.add_argument(
        "--seconds", type=float, default=0, help="stop after this much video (0 = all)"
    )
    d.add_argument(
        "--fps-hint",
        type=float,
        default=20.0,
        help="source fps, to turn --seconds into frames",
    )
    d.add_argument("--stride", type=int, default=4)
    d.add_argument("--threshold", type=float, default=0.1)
    d.add_argument("--top-k", type=int, default=24)
    d.add_argument("--tile-w", type=int, default=2560)
    d.add_argument("--overlap", type=int, default=256)
    d.add_argument("--target-width", type=int)
    d.add_argument("--box-format", choices=["xyxy_conf_cls", "cxcywh_aux_conf"])
    d.add_argument("--ball-class", type=int)
    d.add_argument("--decode-threads", type=int, help="the step's setting (#278 on)")
    d.add_argument("--cpu", action="store_true", help="CPU provider only")
    d.add_argument("--cuda-option", action="append", default=[], metavar="KEY=VALUE")
    d.add_argument("--gpu-index", type=int, default=0)
    d.set_defaults(func=cmd_detect)

    p = sub.add_parser("profile", help="run a command under the load sampler")
    p.add_argument("--out", required=True)
    p.add_argument("--label", default="")
    p.add_argument("--gpu-index", type=int, default=0)
    p.add_argument("command", nargs=argparse.REMAINDER)
    p.set_defaults(func=cmd_profile)

    c = sub.add_parser("compare", help="the drop-in bar between two candidate files")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--floor", type=float, default=0.05)
    c.add_argument("--pos-tol", type=float, default=0.5)
    c.add_argument("--max-score-diff", type=float, default=1e-3)
    c.add_argument("--out")
    c.set_defaults(func=cmd_compare)

    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
