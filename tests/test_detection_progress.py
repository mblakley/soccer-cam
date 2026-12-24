"""Percent done and time left for ball detection, on the status page."""

import json

import pytest

from video_grouper.inference import detection_progress
from video_grouper.inference.detection_progress import DetectionProgress


class _Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def _run(clock, samples, seconds, *, stride=4, total=4000, replayed=0):
    """A run that has taken ``samples`` samples at ``seconds`` each."""
    run = DetectionProgress("g", clock)
    for i in range(samples):
        run.update(i * stride + 1, total, min(i, replayed))
        clock.now += seconds
    clock.now -= seconds
    return run


def test_time_left_matches_the_real_finish():
    """The first sample is slow (the model warms up); it must not count."""
    clock = _Clock()
    run = DetectionProgress("g", clock)
    clock.now += 90
    for i in range(1000):
        run.update(i * 4 + 1, 4000)
        if i == 300:
            predicted = clock.now + run.snapshot().seconds_left
            assert run.snapshot().percent == 30
        clock.now += 3
    assert predicted == pytest.approx(clock.now, rel=0.01)
    assert run.snapshot().percent == 99  # never "100%" while it still runs


def test_time_left_follows_a_change_of_speed():
    """A computer that was busy for an hour does not skew the rest of the game."""
    clock = _Clock()
    run = DetectionProgress("g", clock)
    for i in range(400):
        run.update(i * 4 + 1, 4000)
        clock.now += 9
    for i in range(400, 550):
        run.update(i * 4 + 1, 4000)
        clock.now += 3
    assert run.snapshot().seconds_left == pytest.approx(450 * 3, rel=0.02)


def test_no_time_left_before_there_is_enough_data():
    clock = _Clock()
    assert DetectionProgress("g", clock).snapshot() is None
    # 15 samples in 5 min, then 40 samples in 40 s: neither is enough.
    assert _run(clock, 15, 20.0).snapshot().seconds_left is None
    assert _run(clock, 40, 1.0).snapshot().seconds_left is None
    assert _run(clock, 40, 2.0).snapshot().seconds_left is not None


def test_samples_from_a_checkpoint_do_not_count_as_speed():
    clock = _Clock()
    run = _run(clock, 500, 0.01, replayed=499)
    for i in range(500, 540):
        clock.now += 10
        run.update(i * 4 + 1, 4000, 499)
    assert run.snapshot().seconds_left == pytest.approx(460 * 10, rel=0.02)


def test_nothing_is_shown_when_it_would_mislead():
    clock = _Clock()
    run = _run(clock, 40, 2.0)
    clock.now += detection_progress.STALE_SECONDS + 1
    assert run.snapshot() is None, "no update for a long time"
    assert _run(clock, 40, 2.0, total=0).snapshot() is None, "unknown length"
    past_the_end = _run(clock, 40, 2.0, total=100).snapshot()
    assert (past_the_end.percent, past_the_end.seconds_left) == (99, None)


@pytest.mark.parametrize(
    ("seconds", "text"),
    [
        (20, "about a minute left"),
        (12.4 * 60, "about 12 min left"),
        (59.8 * 60, "about 1 h left"),
        (142 * 60, "about 2 h 20 min left"),
    ],
)
def test_time_left_in_words(seconds, text):
    from video_grouper.web.auth_server import _time_left

    assert _time_left(seconds) == text


def test_the_status_page_shows_it_on_every_load_and_only_while_it_runs(tmp_path):
    from fastapi.testclient import TestClient

    from video_grouper.utils.config import TTTConfig
    from video_grouper.web.auth_server import create_app

    name = "2026.07.11-10.56.44"
    group = tmp_path / name
    group.mkdir()
    (group / "state.json").write_text(json.dumps({"status": "trimmed"}))
    clock = _Clock()
    app = create_app(TTTConfig(), str(tmp_path))
    with TestClient(app, base_url="http://localhost:8765") as client:
        run = _run(clock, 100, 6.0)
        run._recording = name
        assert "Finding the ball" not in client.get("/").text
        with run:
            for _ in range(2):  # a reload finds it again
                page = client.get("/").text
                assert "Finding the ball: 9% done, about 1 h 30 min left" in page
        assert "Finding the ball" not in client.get("/").text


def test_a_failed_run_disappears():
    with pytest.raises(RuntimeError), DetectionProgress("g") as run:
        run.update(1, 100)
        assert detection_progress.read("g") is not None
        raise RuntimeError
    assert detection_progress.read("g") is None


@pytest.mark.asyncio
async def test_the_step_reports_its_recording_while_it_detects(tmp_path, monkeypatch):
    from tests.test_ball_detector_inference import _run_step, _step_setup
    from video_grouper.pipeline.steps import ball_detect

    seen = []

    def fake_run(*args, on_position, **kwargs):
        on_position(50, 200, 0)
        seen.append(detection_progress.read("2026.07.11-10.56.44"))
        return 1

    poly = _step_setup(tmp_path, monkeypatch, ball_detect, fake_run)
    assert await _run_step(ball_detect, tmp_path, poly, "2026.07.11-10.56.44", None)
    assert [p.percent for p in seen] == [25]
    assert detection_progress.read("2026.07.11-10.56.44") is None
