"""Benchmark the ball + player tracking pipeline.

Runs the pipeline with different configurations (player detection interval,
ball detection interval, player tracking scale) and produces a performance
report with per-stage timing, accuracy metrics, and inference budget analysis.

Usage:
    uv run python scripts/benchmark_tracking.py VIDEO_PATH
    uv run python scripts/benchmark_tracking.py VIDEO_PATH --quick
    uv run python scripts/benchmark_tracking.py VIDEO_PATH --device cuda --output report.json
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Add project root to path so we can import video_grouper
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from video_grouper.ball_tracking.benchmark import (  # noqa: E402
    BenchmarkConfig,
    benchmark_video,
    format_report,
)


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark the tracking pipeline across configurations",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Quick benchmark (300 frames, fewer configs)
  uv run python scripts/benchmark_tracking.py video.mp4 --quick

  # Full sweep on GPU
  uv run python scripts/benchmark_tracking.py video.mp4 --device cuda

  # Custom intervals
  uv run python scripts/benchmark_tracking.py video.mp4 --player-intervals 1 5 15 --ball-intervals 1 5

  # Limit frames for testing
  uv run python scripts/benchmark_tracking.py video.mp4 --max-frames 500
        """,
    )

    parser.add_argument("video", type=Path, help="Input video file")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("best.pt"),
        help="Ball detection model weights (default: best.pt)",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        choices=["cpu", "cuda", "mps"],
        help="Inference device (default: cpu)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Limit number of frames per run",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmark_report.json"),
        help="Output JSON report path (default: benchmark_report.json)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick mode: 300 frames, fewer configurations",
    )
    parser.add_argument(
        "--target-fps",
        type=float,
        default=30.0,
        help="Target FPS for inference budget (default: 30)",
    )
    parser.add_argument(
        "--player-intervals",
        type=int,
        nargs="+",
        default=None,
        help="Custom player detection intervals (e.g. 1 3 5 10)",
    )
    parser.add_argument(
        "--ball-intervals",
        type=int,
        nargs="+",
        default=None,
        help="Custom ball detection intervals (e.g. 1 2 5 10). 0 means adaptive.",
    )
    parser.add_argument(
        "--scales",
        type=float,
        nargs="+",
        default=None,
        help="Custom player track scales (e.g. 0.25 0.5 1.0)",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=30,
        help="Warmup frames to discard from timing (default: 30)",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Verbose logging",
    )

    args = parser.parse_args()

    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    if not args.video.exists():
        print(f"Error: video file not found: {args.video}", file=sys.stderr)
        sys.exit(1)

    # Build config
    if args.quick:
        config = BenchmarkConfig(
            video_path=args.video,
            model_path=args.model,
            device=args.device,
            player_intervals=args.player_intervals or [1, 5, 15],
            ball_intervals=_parse_ball_intervals(args.ball_intervals) or [None, 1, 5],
            player_track_scales=args.scales or [0.5],
            max_frames=args.max_frames or 300,
            warmup_frames=args.warmup,
            target_fps=args.target_fps,
        )
    else:
        config = BenchmarkConfig(
            video_path=args.video,
            model_path=args.model,
            device=args.device,
            max_frames=args.max_frames,
            warmup_frames=args.warmup,
            target_fps=args.target_fps,
        )
        if args.player_intervals:
            config.player_intervals = args.player_intervals
        if args.ball_intervals is not None:
            config.ball_intervals = _parse_ball_intervals(args.ball_intervals)
        if args.scales:
            config.player_track_scales = args.scales

    total_configs = (
        len(config.player_intervals)
        * len(config.ball_intervals)
        * len(config.player_track_scales)
    )
    print(f"Benchmark: {total_configs} configurations")
    print(f"Video: {args.video}")
    print(f"Device: {args.device}")
    if config.max_frames:
        print(f"Max frames per run: {config.max_frames}")
    print()

    # Run benchmark
    results = benchmark_video(config)

    # Write JSON report
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)

    # Print human-readable summary
    print(format_report(results))
    print(f"\nFull report written to {args.output}")


def _parse_ball_intervals(intervals: list[int] | None) -> list[int | None]:
    """Convert CLI ball intervals (0=adaptive) to internal format (None=adaptive)."""
    if intervals is None:
        return [None, 1, 2, 5, 10]
    return [None if x == 0 else x for x in intervals]


if __name__ == "__main__":
    main()
