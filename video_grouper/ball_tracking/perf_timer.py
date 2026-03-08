"""Lightweight per-stage performance timer for the tracking pipeline.

Usage:
    timer = PerfTimer(enabled=True)
    for frame in frames:
        timer.frame_start()
        with timer.stage("motion"):
            ...
        with timer.stage("ball_detect"):
            ...
        timer.frame_end()

    print(timer.summary())
"""

import statistics
import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass


@dataclass
class StageSummary:
    """Statistics for a single pipeline stage."""

    count: int
    total_ms: float
    mean_ms: float
    median_ms: float
    p95_ms: float
    p99_ms: float
    min_ms: float
    max_ms: float


class PerfTimer:
    """Accumulates per-stage timing data with minimal overhead when disabled."""

    def __init__(self, enabled: bool = True):
        self._enabled = enabled
        self._stage_durations: dict[str, list[float]] = defaultdict(list)
        self._frame_durations: list[float] = []
        self._frame_start_ns: int = 0
        self._warmup_frames: int = 0
        self._frame_count: int = 0
        self._wall_start_ns: int = 0
        self._wall_end_ns: int = 0

    @property
    def enabled(self) -> bool:
        return self._enabled

    def set_warmup(self, frames: int) -> None:
        """Set number of warmup frames to discard from statistics."""
        self._warmup_frames = frames

    def start(self) -> None:
        """Mark the start of the overall benchmark run."""
        if self._enabled:
            self._wall_start_ns = time.perf_counter_ns()

    def stop(self) -> None:
        """Mark the end of the overall benchmark run."""
        if self._enabled:
            self._wall_end_ns = time.perf_counter_ns()

    def frame_start(self) -> None:
        """Mark the start of a frame."""
        if self._enabled:
            self._frame_start_ns = time.perf_counter_ns()

    def frame_end(self) -> None:
        """Mark the end of a frame and record its duration."""
        if self._enabled:
            elapsed_ns = time.perf_counter_ns() - self._frame_start_ns
            self._frame_count += 1
            if self._frame_count > self._warmup_frames:
                self._frame_durations.append(elapsed_ns / 1_000_000)

    @contextmanager
    def stage(self, name: str):
        """Context manager to time a named pipeline stage."""
        if not self._enabled:
            yield
            return
        start = time.perf_counter_ns()
        try:
            yield
        finally:
            elapsed_ns = time.perf_counter_ns() - start
            if self._frame_count >= self._warmup_frames:
                self._stage_durations[name].append(elapsed_ns / 1_000_000)

    def _compute_stats(self, durations_ms: list[float]) -> StageSummary:
        """Compute summary statistics for a list of durations in ms."""
        if not durations_ms:
            return StageSummary(
                count=0,
                total_ms=0.0,
                mean_ms=0.0,
                median_ms=0.0,
                p95_ms=0.0,
                p99_ms=0.0,
                min_ms=0.0,
                max_ms=0.0,
            )
        sorted_d = sorted(durations_ms)
        n = len(sorted_d)
        p95_idx = min(int(n * 0.95), n - 1)
        p99_idx = min(int(n * 0.99), n - 1)
        return StageSummary(
            count=n,
            total_ms=sum(sorted_d),
            mean_ms=statistics.mean(sorted_d),
            median_ms=statistics.median(sorted_d),
            p95_ms=sorted_d[p95_idx],
            p99_ms=sorted_d[p99_idx],
            min_ms=sorted_d[0],
            max_ms=sorted_d[-1],
        )

    def summary(self) -> dict:
        """Return a JSON-serializable summary of all collected timings.

        Returns dict with:
            stages: {stage_name: StageSummary as dict}
            frame: StageSummary for total per-frame time
            wall_time_s: total wall clock time
            frames_timed: number of frames after warmup
        """
        if not self._enabled:
            return {}

        stages = {}
        for name, durations in sorted(self._stage_durations.items()):
            stats = self._compute_stats(durations)
            stages[name] = {
                "count": stats.count,
                "total_ms": round(stats.total_ms, 2),
                "mean_ms": round(stats.mean_ms, 3),
                "median_ms": round(stats.median_ms, 3),
                "p95_ms": round(stats.p95_ms, 3),
                "p99_ms": round(stats.p99_ms, 3),
                "min_ms": round(stats.min_ms, 3),
                "max_ms": round(stats.max_ms, 3),
            }

        frame_stats = self._compute_stats(self._frame_durations)
        wall_s = (self._wall_end_ns - self._wall_start_ns) / 1_000_000_000

        return {
            "stages": stages,
            "frame": {
                "count": frame_stats.count,
                "total_ms": round(frame_stats.total_ms, 2),
                "mean_ms": round(frame_stats.mean_ms, 3),
                "median_ms": round(frame_stats.median_ms, 3),
                "p95_ms": round(frame_stats.p95_ms, 3),
                "p99_ms": round(frame_stats.p99_ms, 3),
                "min_ms": round(frame_stats.min_ms, 3),
                "max_ms": round(frame_stats.max_ms, 3),
            },
            "wall_time_s": round(wall_s, 2),
            "frames_timed": len(self._frame_durations),
        }
