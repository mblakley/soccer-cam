"""Benchmark the ball + player tracking pipeline across configurations.

Sweeps player_detection_interval, ball_detection_interval, and
player_track_scale in full cartesian product, collecting per-stage
timing and accuracy metrics for each combination.
"""

import itertools
import logging
import math
import os
import platform
import statistics
from dataclasses import dataclass, field
from pathlib import Path

from video_grouper.ball_tracking.perf_timer import PerfTimer
from video_grouper.ball_tracking.pipeline import FrameRecord, process_video

logger = logging.getLogger(__name__)


@dataclass
class BenchmarkConfig:
    """Configuration for a benchmark sweep."""

    video_path: Path
    model_path: Path
    device: str = "cpu"
    player_intervals: list[int] = field(default_factory=lambda: [1, 3, 5, 10, 15, 30])
    ball_intervals: list[int | None] = field(
        default_factory=lambda: [None, 1, 2, 5, 10]
    )
    player_track_scales: list[float] = field(default_factory=lambda: [0.25, 0.5, 1.0])
    max_frames: int | None = None
    warmup_frames: int = 30
    confidence: float = 0.25
    player_confidence: float = 0.15
    fov_min: float = 25.0
    fov_max: float = 60.0
    fov_padding: float = 1.2
    target_fps: float = 30.0  # target for inference budget calculation


def compute_accuracy_metrics(records: list[FrameRecord]) -> dict:
    """Compute tracking accuracy metrics from pipeline output.

    Returns dict with jitter, source_distribution, avg_confidence,
    fov_stability, and player_count_stats.
    """
    if len(records) < 2:
        return {
            "jitter_mean_rad": 0.0,
            "jitter_p95_rad": 0.0,
            "source_distribution": {},
            "avg_confidence": 0.0,
            "fov_stability_deg": 0.0,
            "player_count_mean": 0.0,
            "player_count_min": 0,
            "player_count_max": 0,
        }

    # Jitter: frame-to-frame angular distance
    jitters = []
    for i in range(1, len(records)):
        dy = records[i].yaw - records[i - 1].yaw
        dp = records[i].pitch - records[i - 1].pitch
        jitters.append(math.sqrt(dy * dy + dp * dp))

    sorted_jitters = sorted(jitters)
    p95_idx = min(int(len(sorted_jitters) * 0.95), len(sorted_jitters) - 1)

    # Source distribution
    source_counts: dict[str, int] = {}
    for r in records:
        source_counts[r.source] = source_counts.get(r.source, 0) + 1
    total = len(records)
    source_pct = {k: round(v / total * 100, 1) for k, v in source_counts.items()}

    # FOV stability
    fovs = [r.fov for r in records]
    fov_std = statistics.stdev(fovs) if len(fovs) > 1 else 0.0

    # Player count stats
    player_counts = [r.player_count for r in records]

    return {
        "jitter_mean_rad": round(statistics.mean(jitters), 6),
        "jitter_p95_rad": round(sorted_jitters[p95_idx], 6),
        "source_distribution": source_pct,
        "avg_confidence": round(statistics.mean(r.confidence for r in records), 4),
        "fov_stability_deg": round(fov_std, 2),
        "player_count_mean": round(statistics.mean(player_counts), 1),
        "player_count_min": min(player_counts),
        "player_count_max": max(player_counts),
    }


def compute_inference_budget(
    timings: dict, video_fps: float, target_fps: float
) -> dict:
    """Compute inference time budget from timing data.

    Shows how much time is available for model inference given a target fps,
    and what the fixed (non-inference) costs are per frame.
    """
    stages = timings.get("stages", {})
    frame_stats = timings.get("frame", {})

    # Fixed costs: stages that run every frame regardless of detection
    fixed_stages = ["frame_read", "motion", "kalman", "fov", "blend"]
    fixed_cost_ms = sum(stages.get(s, {}).get("mean_ms", 0.0) for s in fixed_stages)

    # Inference costs: only on detection frames
    ball_detect_mean = stages.get("ball_detect", {}).get("mean_ms", 0.0)
    ball_detect_count = stages.get("ball_detect", {}).get("count", 0)
    player_track_mean = stages.get("player_track", {}).get("mean_ms", 0.0)
    player_track_count = stages.get("player_track", {}).get("count", 0)

    frames_timed = timings.get("frames_timed", 0)
    if frames_timed == 0:
        frames_timed = frame_stats.get("count", 1) or 1

    # Amortized inference cost per frame
    ball_amortized = (
        (ball_detect_mean * ball_detect_count / frames_timed)
        if frames_timed > 0
        else 0.0
    )
    player_amortized = (
        (player_track_mean * player_track_count / frames_timed)
        if frames_timed > 0
        else 0.0
    )

    total_amortized = ball_amortized + player_amortized
    total_per_frame = fixed_cost_ms + total_amortized

    # Budget at target fps
    budget_ms = 1000.0 / target_fps if target_fps > 0 else float("inf")
    headroom_ms = budget_ms - total_per_frame

    # Actual throughput
    actual_fps = (
        1000.0 / frame_stats.get("mean_ms", 1.0)
        if frame_stats.get("mean_ms", 0) > 0
        else 0.0
    )

    return {
        "target_fps": target_fps,
        "budget_ms_per_frame": round(budget_ms, 2),
        "fixed_cost_ms": round(fixed_cost_ms, 3),
        "ball_detect_per_call_ms": round(ball_detect_mean, 3),
        "ball_detect_amortized_ms": round(ball_amortized, 3),
        "ball_detect_calls": ball_detect_count,
        "player_track_per_call_ms": round(player_track_mean, 3),
        "player_track_amortized_ms": round(player_amortized, 3),
        "player_track_calls": player_track_count,
        "total_inference_amortized_ms": round(total_amortized, 3),
        "total_per_frame_ms": round(total_per_frame, 3),
        "headroom_ms": round(headroom_ms, 3),
        "actual_fps": round(actual_fps, 2),
        "meets_target": headroom_ms >= 0,
    }


def collect_hardware_info() -> dict:
    """Collect hardware information for the benchmark report."""
    info = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "python_version": platform.python_version(),
    }

    # Try to get GPU info
    try:
        import torch

        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["cuda_version"] = torch.version.cuda
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            info["gpu"] = "Apple MPS"
        else:
            info["gpu"] = "N/A (CPU only)"
    except (ImportError, OSError):
        info["gpu"] = "N/A (torch not available)"

    # Try to get RAM
    try:
        import psutil

        info["ram_gb"] = round(psutil.virtual_memory().total / (1024**3), 1)
    except ImportError:
        info["ram_gb"] = "N/A"

    return info


def _config_label(
    player_interval: int,
    ball_interval: int | None,
    player_scale: float,
) -> str:
    """Generate a short label for a benchmark configuration."""
    ball_str = "adaptive" if ball_interval is None else f"b{ball_interval}"
    return f"p{player_interval}_{ball_str}_s{player_scale}"


def benchmark_video(config: BenchmarkConfig) -> dict:
    """Run the full benchmark sweep.

    Iterates over the cartesian product of player_intervals x ball_intervals
    x player_track_scales, running process_video() for each combination with
    timing enabled.

    Returns a dict with hardware info, video info, and per-run results.
    """
    import cv2

    # Get video info
    cap = cv2.VideoCapture(str(config.video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {config.video_path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    effective_frames = (
        min(total_frames, config.max_frames) if config.max_frames else total_frames
    )

    # Generate all configurations
    configs = list(
        itertools.product(
            config.player_intervals,
            config.ball_intervals,
            config.player_track_scales,
        )
    )
    total_runs = len(configs)

    logger.info(
        "Benchmark: %d configurations x %d frames = ~%d total frames to process",
        total_runs,
        effective_frames,
        total_runs * effective_frames,
    )

    hardware = collect_hardware_info()
    runs = []

    for run_idx, (player_interval, ball_interval, player_scale) in enumerate(configs):
        label = _config_label(player_interval, ball_interval, player_scale)
        logger.info(
            "Run %d/%d: %s",
            run_idx + 1,
            total_runs,
            label,
        )

        timer = PerfTimer(enabled=True)
        timer.set_warmup(config.warmup_frames)
        timer.start()

        # Create a frame-limited video path wrapper if needed
        records = _run_pipeline(
            config=config,
            player_interval=player_interval,
            ball_interval=ball_interval,
            player_scale=player_scale,
            perf_timer=timer,
        )

        timer.stop()

        timings = timer.summary()
        accuracy = compute_accuracy_metrics(records)
        budget = compute_inference_budget(timings, video_fps, config.target_fps)

        runs.append(
            {
                "label": label,
                "player_interval": player_interval,
                "ball_interval": ball_interval,
                "player_track_scale": player_scale,
                "timings": timings,
                "accuracy": accuracy,
                "inference_budget": budget,
            }
        )

    return {
        "hardware": hardware,
        "video": {
            "path": str(config.video_path),
            "fps": video_fps,
            "resolution": [width, height],
            "total_frames": total_frames,
            "frames_processed": effective_frames,
        },
        "target_fps": config.target_fps,
        "total_runs": total_runs,
        "runs": runs,
    }


def _run_pipeline(
    config: BenchmarkConfig,
    player_interval: int,
    ball_interval: int | None,
    player_scale: float,
    perf_timer: PerfTimer,
) -> list[FrameRecord]:
    """Run process_video with a specific configuration."""
    import tempfile

    # We use a temporary output path for each run
    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "track.json"

        records = process_video(
            video_path=config.video_path,
            model_path=config.model_path,
            output_path=output_path,
            device=config.device,
            confidence=config.confidence,
            player_detection_interval=player_interval,
            player_track_scale=player_scale,
            player_confidence=config.player_confidence,
            fov_min=config.fov_min,
            fov_max=config.fov_max,
            fov_padding=config.fov_padding,
            perf_timer=perf_timer,
            ball_detection_override=ball_interval,
            max_frames=config.max_frames,
        )

    return records


def format_report(results: dict) -> str:
    """Format benchmark results as a human-readable report."""
    lines = []
    lines.append("=" * 100)
    lines.append("TRACKING PIPELINE BENCHMARK REPORT")
    lines.append("=" * 100)

    # Hardware
    hw = results["hardware"]
    lines.append("")
    lines.append("Hardware:")
    lines.append(f"  CPU: {hw.get('processor', 'unknown')}")
    lines.append(f"  Cores: {hw.get('cpu_count', '?')}")
    lines.append(f"  GPU: {hw.get('gpu', 'N/A')}")
    lines.append(f"  RAM: {hw.get('ram_gb', '?')} GB")
    lines.append(f"  Python: {hw.get('python_version', '?')}")

    # Video
    vid = results["video"]
    lines.append("")
    lines.append("Video:")
    lines.append(f"  File: {vid['path']}")
    lines.append(f"  Resolution: {vid['resolution'][0]}x{vid['resolution'][1]}")
    lines.append(f"  FPS: {vid['fps']}")
    lines.append(f"  Frames processed: {vid['frames_processed']}")

    lines.append("")
    lines.append(f"Target FPS: {results['target_fps']}")
    lines.append(f"Total configurations: {results['total_runs']}")

    # Results table
    lines.append("")
    lines.append("-" * 100)
    header = (
        f"{'Config':<22} {'FPS':>6} {'Frame':>7} "
        f"{'Motion':>7} {'Ball':>7} {'Player':>7} {'Kalman':>7} {'FOV':>6} "
        f"{'Jitter':>8} {'Headroom':>9} {'Target':>6}"
    )
    lines.append(header)
    lines.append("-" * 100)

    for run in results["runs"]:
        t = run["timings"]
        stages = t.get("stages", {})
        frame_mean = t.get("frame", {}).get("mean_ms", 0)
        budget = run["inference_budget"]
        accuracy = run["accuracy"]

        fps_str = f"{budget['actual_fps']:.1f}"
        frame_str = f"{frame_mean:.1f}"
        motion_str = f"{stages.get('motion', {}).get('mean_ms', 0):.1f}"
        ball_str = f"{stages.get('ball_detect', {}).get('mean_ms', 0):.1f}"
        player_str = f"{stages.get('player_track', {}).get('mean_ms', 0):.1f}"
        kalman_str = f"{stages.get('kalman', {}).get('mean_ms', 0):.2f}"
        fov_str = f"{stages.get('fov', {}).get('mean_ms', 0):.2f}"
        jitter_str = f"{accuracy['jitter_mean_rad']:.5f}"
        headroom_str = f"{budget['headroom_ms']:.1f}ms"
        target_str = "OK" if budget["meets_target"] else "OVER"

        line = (
            f"{run['label']:<22} {fps_str:>6} {frame_str:>7} "
            f"{motion_str:>7} {ball_str:>7} {player_str:>7} {kalman_str:>7} {fov_str:>6} "
            f"{jitter_str:>8} {headroom_str:>9} {target_str:>6}"
        )
        lines.append(line)

    lines.append("-" * 100)

    # Inference budget summary
    lines.append("")
    lines.append("INFERENCE BUDGET SUMMARY")
    lines.append("-" * 60)
    lines.append(
        f"{'Config':<22} {'Fixed':>8} {'Ball/call':>10} {'Plyr/call':>10} {'Amortized':>10}"
    )
    lines.append("-" * 60)

    for run in results["runs"]:
        b = run["inference_budget"]
        line = (
            f"{run['label']:<22} "
            f"{b['fixed_cost_ms']:>7.1f}ms "
            f"{b['ball_detect_per_call_ms']:>9.1f}ms "
            f"{b['player_track_per_call_ms']:>9.1f}ms "
            f"{b['total_inference_amortized_ms']:>9.1f}ms"
        )
        lines.append(line)

    lines.append("-" * 60)

    # Source distribution for each run
    lines.append("")
    lines.append("SOURCE DISTRIBUTION (%)")
    lines.append("-" * 80)
    sources = set()
    for run in results["runs"]:
        sources.update(run["accuracy"]["source_distribution"].keys())
    sources_sorted = sorted(sources)

    src_header = f"{'Config':<22}"
    for s in sources_sorted:
        src_header += f" {s:>8}"
    lines.append(src_header)
    lines.append("-" * 80)

    for run in results["runs"]:
        dist = run["accuracy"]["source_distribution"]
        line = f"{run['label']:<22}"
        for s in sources_sorted:
            line += f" {dist.get(s, 0):>7.1f}%"
        lines.append(line)

    lines.append("-" * 80)
    lines.append("")

    return "\n".join(lines)
