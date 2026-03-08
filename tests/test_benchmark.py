"""Tests for the performance benchmarking infrastructure."""

import time

import pytest

from video_grouper.ball_tracking.perf_timer import PerfTimer
from video_grouper.ball_tracking.pipeline import FrameRecord
from video_grouper.ball_tracking.benchmark import (
    BenchmarkConfig,
    compute_accuracy_metrics,
    compute_inference_budget,
    collect_hardware_info,
    format_report,
    _config_label,
)


# -- PerfTimer tests --


class TestPerfTimerEnabled:
    def test_stage_collects_timings(self):
        timer = PerfTimer(enabled=True)
        timer.start()
        timer.frame_start()
        with timer.stage("test_stage"):
            time.sleep(0.001)  # 1ms
        timer.frame_end()
        timer.stop()

        summary = timer.summary()
        assert "stages" in summary
        assert "test_stage" in summary["stages"]
        assert summary["stages"]["test_stage"]["count"] == 1
        assert summary["stages"]["test_stage"]["mean_ms"] > 0

    def test_multiple_stages_per_frame(self):
        timer = PerfTimer(enabled=True)
        timer.start()

        for _ in range(5):
            timer.frame_start()
            with timer.stage("a"):
                pass
            with timer.stage("b"):
                pass
            timer.frame_end()

        timer.stop()
        summary = timer.summary()
        assert summary["stages"]["a"]["count"] == 5
        assert summary["stages"]["b"]["count"] == 5
        assert summary["frames_timed"] == 5

    def test_wall_time_recorded(self):
        timer = PerfTimer(enabled=True)
        timer.start()
        time.sleep(0.01)
        timer.stop()

        summary = timer.summary()
        assert summary["wall_time_s"] >= 0.01

    def test_warmup_frames_excluded(self):
        timer = PerfTimer(enabled=True)
        timer.set_warmup(3)
        timer.start()

        for i in range(5):
            timer.frame_start()
            with timer.stage("work"):
                pass
            timer.frame_end()

        timer.stop()
        summary = timer.summary()
        # Only frames 3 and 4 should be counted (after warmup of 3)
        assert summary["frames_timed"] == 2
        assert summary["stages"]["work"]["count"] == 2


class TestPerfTimerDisabled:
    def test_disabled_returns_empty_summary(self):
        timer = PerfTimer(enabled=False)
        timer.start()
        timer.frame_start()
        with timer.stage("test_stage"):
            pass
        timer.frame_end()
        timer.stop()

        summary = timer.summary()
        assert summary == {}

    def test_disabled_context_manager_works(self):
        timer = PerfTimer(enabled=False)
        result = 0
        with timer.stage("test"):
            result = 42
        assert result == 42


class TestPerfTimerSummaryStats:
    def test_statistics_with_known_data(self):
        timer = PerfTimer(enabled=True)
        timer.start()

        # Manually inject known durations (bypass context manager)
        timer._stage_durations["test"] = [
            1.0,
            2.0,
            3.0,
            4.0,
            5.0,
            6.0,
            7.0,
            8.0,
            9.0,
            10.0,
        ]

        timer.stop()
        summary = timer.summary()
        stats = summary["stages"]["test"]

        assert stats["count"] == 10
        assert stats["mean_ms"] == 5.5
        assert stats["median_ms"] == 5.5
        assert stats["min_ms"] == 1.0
        assert stats["max_ms"] == 10.0
        assert stats["total_ms"] == 55.0
        # p95 index = int(10 * 0.95) = 9 -> value 10.0
        assert stats["p95_ms"] == 10.0

    def test_empty_stage_returns_zeros(self):
        timer = PerfTimer(enabled=True)
        timer._stage_durations["empty"] = []
        timer.start()
        timer.stop()

        summary = timer.summary()
        stats = summary["stages"]["empty"]
        assert stats["count"] == 0
        assert stats["mean_ms"] == 0.0


# -- Accuracy metrics tests --


def _make_record(
    frame, yaw=0.0, pitch=0.0, confidence=0.5, source="ball", fov=40.0, player_count=5
):
    return FrameRecord(
        frame=frame,
        yaw=yaw,
        pitch=pitch,
        confidence=confidence,
        source=source,
        vyaw=0.0,
        vpitch=0.0,
        fov=fov,
        player_count=player_count,
    )


class TestComputeAccuracyMetrics:
    def test_jitter_calculation(self):
        records = [
            _make_record(0, yaw=0.0, pitch=0.0),
            _make_record(1, yaw=0.1, pitch=0.0),
            _make_record(2, yaw=0.2, pitch=0.0),
        ]
        metrics = compute_accuracy_metrics(records)
        # Each step is 0.1 rad in yaw, 0 pitch -> jitter = 0.1
        assert abs(metrics["jitter_mean_rad"] - 0.1) < 0.001

    def test_jitter_with_diagonal_movement(self):
        records = [
            _make_record(0, yaw=0.0, pitch=0.0),
            _make_record(1, yaw=0.3, pitch=0.4),
        ]
        metrics = compute_accuracy_metrics(records)
        # sqrt(0.3^2 + 0.4^2) = 0.5
        assert abs(metrics["jitter_mean_rad"] - 0.5) < 0.001

    def test_source_distribution(self):
        records = [
            _make_record(0, source="ball"),
            _make_record(1, source="ball"),
            _make_record(2, source="players"),
            _make_record(3, source="hold"),
        ]
        metrics = compute_accuracy_metrics(records)
        dist = metrics["source_distribution"]
        assert dist["ball"] == 50.0
        assert dist["players"] == 25.0
        assert dist["hold"] == 25.0

    def test_avg_confidence(self):
        records = [
            _make_record(0, confidence=0.8),
            _make_record(1, confidence=0.6),
        ]
        metrics = compute_accuracy_metrics(records)
        assert abs(metrics["avg_confidence"] - 0.7) < 0.001

    def test_fov_stability(self):
        records = [
            _make_record(0, fov=40.0),
            _make_record(1, fov=40.0),
            _make_record(2, fov=40.0),
        ]
        metrics = compute_accuracy_metrics(records)
        assert metrics["fov_stability_deg"] == 0.0

    def test_player_count_stats(self):
        records = [
            _make_record(0, player_count=3),
            _make_record(1, player_count=5),
            _make_record(2, player_count=7),
        ]
        metrics = compute_accuracy_metrics(records)
        assert metrics["player_count_mean"] == 5.0
        assert metrics["player_count_min"] == 3
        assert metrics["player_count_max"] == 7

    def test_single_record_returns_zeros(self):
        records = [_make_record(0)]
        metrics = compute_accuracy_metrics(records)
        assert metrics["jitter_mean_rad"] == 0.0

    def test_empty_records_returns_zeros(self):
        metrics = compute_accuracy_metrics([])
        assert metrics["jitter_mean_rad"] == 0.0


# -- Inference budget tests --


class TestComputeInferenceBudget:
    def test_basic_budget(self):
        timings = {
            "stages": {
                "frame_read": {"mean_ms": 1.0, "count": 100},
                "motion": {"mean_ms": 2.0, "count": 100},
                "ball_detect": {"mean_ms": 50.0, "count": 20},
                "player_track": {"mean_ms": 80.0, "count": 33},
                "kalman": {"mean_ms": 0.1, "count": 100},
                "fov": {"mean_ms": 0.05, "count": 100},
                "blend": {"mean_ms": 0.01, "count": 100},
            },
            "frame": {"mean_ms": 30.0, "count": 100},
            "frames_timed": 100,
        }
        budget = compute_inference_budget(timings, video_fps=30.0, target_fps=30.0)

        # Fixed cost = 1.0 + 2.0 + 0.1 + 0.05 + 0.01 = 3.16
        assert abs(budget["fixed_cost_ms"] - 3.16) < 0.01

        # Ball amortized = 50.0 * 20 / 100 = 10.0
        assert abs(budget["ball_detect_amortized_ms"] - 10.0) < 0.01

        # Player amortized = 80.0 * 33 / 100 = 26.4
        assert abs(budget["player_track_amortized_ms"] - 26.4) < 0.01

        assert budget["target_fps"] == 30.0
        assert budget["budget_ms_per_frame"] == pytest.approx(33.33, abs=0.01)

    def test_meets_target(self):
        timings = {
            "stages": {
                "frame_read": {"mean_ms": 1.0, "count": 100},
                "motion": {"mean_ms": 1.0, "count": 100},
                "kalman": {"mean_ms": 0.1, "count": 100},
                "fov": {"mean_ms": 0.05, "count": 100},
                "blend": {"mean_ms": 0.01, "count": 100},
            },
            "frame": {"mean_ms": 5.0, "count": 100},
            "frames_timed": 100,
        }
        budget = compute_inference_budget(timings, video_fps=30.0, target_fps=30.0)
        assert budget["meets_target"] is True
        assert budget["headroom_ms"] > 0

    def test_over_budget(self):
        timings = {
            "stages": {
                "frame_read": {"mean_ms": 20.0, "count": 100},
                "motion": {"mean_ms": 20.0, "count": 100},
                "ball_detect": {"mean_ms": 100.0, "count": 100},
                "player_track": {"mean_ms": 100.0, "count": 100},
                "kalman": {"mean_ms": 1.0, "count": 100},
                "fov": {"mean_ms": 1.0, "count": 100},
                "blend": {"mean_ms": 1.0, "count": 100},
            },
            "frame": {"mean_ms": 243.0, "count": 100},
            "frames_timed": 100,
        }
        budget = compute_inference_budget(timings, video_fps=30.0, target_fps=30.0)
        assert budget["meets_target"] is False


# -- Config and formatting tests --


class TestConfigLabel:
    def test_adaptive_ball(self):
        assert _config_label(3, None, 0.5) == "p3_adaptive_s0.5"

    def test_fixed_ball(self):
        assert _config_label(5, 2, 1.0) == "p5_b2_s1.0"


class TestBenchmarkConfigDefaults:
    def test_defaults(self):
        config = BenchmarkConfig(
            video_path="test.mp4",
            model_path="best.pt",
        )
        assert config.player_intervals == [1, 3, 5, 10, 15, 30]
        assert config.ball_intervals == [None, 1, 2, 5, 10]
        assert config.player_track_scales == [0.25, 0.5, 1.0]
        assert config.warmup_frames == 30
        assert config.target_fps == 30.0


class TestCollectHardwareInfo:
    def test_returns_expected_keys(self):
        info = collect_hardware_info()
        assert "platform" in info
        assert "processor" in info
        assert "cpu_count" in info
        assert "python_version" in info
        assert "gpu" in info


class TestFormatReport:
    def test_produces_readable_output(self):
        results = {
            "hardware": {
                "processor": "Test CPU",
                "cpu_count": 4,
                "gpu": "N/A",
                "ram_gb": 16.0,
                "python_version": "3.13.0",
            },
            "video": {
                "path": "test.mp4",
                "fps": 30.0,
                "resolution": [4096, 1800],
                "total_frames": 900,
                "frames_processed": 300,
            },
            "target_fps": 30.0,
            "total_runs": 1,
            "runs": [
                {
                    "label": "p3_adaptive_s0.5",
                    "player_interval": 3,
                    "ball_interval": None,
                    "player_track_scale": 0.5,
                    "timings": {
                        "stages": {
                            "motion": {"mean_ms": 2.0, "count": 300},
                            "ball_detect": {"mean_ms": 50.0, "count": 60},
                            "player_track": {"mean_ms": 80.0, "count": 100},
                            "kalman": {"mean_ms": 0.1, "count": 300},
                            "fov": {"mean_ms": 0.05, "count": 300},
                        },
                        "frame": {"mean_ms": 15.0, "count": 300},
                    },
                    "accuracy": {
                        "jitter_mean_rad": 0.005,
                        "jitter_p95_rad": 0.012,
                        "source_distribution": {
                            "players": 60.0,
                            "ball": 30.0,
                            "hold": 10.0,
                        },
                        "avg_confidence": 0.45,
                        "fov_stability_deg": 3.2,
                        "player_count_mean": 8.0,
                        "player_count_min": 2,
                        "player_count_max": 14,
                    },
                    "inference_budget": {
                        "target_fps": 30.0,
                        "budget_ms_per_frame": 33.33,
                        "fixed_cost_ms": 2.15,
                        "ball_detect_per_call_ms": 50.0,
                        "ball_detect_amortized_ms": 10.0,
                        "player_track_per_call_ms": 80.0,
                        "player_track_amortized_ms": 26.67,
                        "ball_detect_calls": 60,
                        "player_track_calls": 100,
                        "total_inference_amortized_ms": 36.67,
                        "total_per_frame_ms": 38.82,
                        "headroom_ms": -5.49,
                        "actual_fps": 66.67,
                        "meets_target": False,
                    },
                },
            ],
        }

        report = format_report(results)
        assert "TRACKING PIPELINE BENCHMARK REPORT" in report
        assert "Test CPU" in report
        assert "p3_adaptive_s0.5" in report
        assert "INFERENCE BUDGET" in report
        assert "SOURCE DISTRIBUTION" in report
