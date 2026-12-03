"""Ball-restart signal for phase detection: which ball inputs it reads.

A restart is the tracked point still for ~1.5 s and then moving off. Single-video games
read the app's ``<video>.mp4.jsonl`` {t, xy} camera-framing sidecar, a proxy for the
ball's position; per-segment games (a ``game.json`` with
segments) fall back to the game's ``ball_track.jsonl`` {seg, f, x, y, conf} when the sidecar
has fewer than 100 points.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from video_grouper.inference.phase_detector import ball_restarts

FPS = 10
W, H = 4000, 2000


@pytest.fixture
def mock_file_system():
    """These tests read real files; override the global filesystem mock."""
    yield None


def _path(n_still: int = 50, n_move: int = 60, x0: float = 1000.0, y0: float = 500.0):
    """Ball still at (x0, y0) for ``n_still`` frames, then moving right 50 px/frame."""
    pts = [(x0, y0)] * n_still
    pts += [(x0 + 50.0 * (k + 1), y0) for k in range(n_move)]
    return pts


def _gj(segments=("s1",)):
    return {
        "segments": [
            {"seg": s, "global_offset": 0, "fps": FPS, "w": W, "h": H} for s in segments
        ]
    }


def _write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_reads_the_app_sidecar_for_single_video_games(tmp_path):
    rows = [{"t": i / FPS, "xy": [x, y]} for i, (x, y) in enumerate(_path())]
    _write_jsonl(tmp_path / "game.mp4.jsonl", rows)

    events, center = ball_restarts(str(tmp_path))

    assert events, "a still-then-moving ball is a restart"
    assert center is not None
    assert abs(center[0] - 1000) < 1 and abs(center[1] - 500) < 1


def test_reads_ball_track_for_per_segment_games(tmp_path):
    rows = [
        {"seg": "s1", "f": i, "x": x, "y": y, "conf": 0.9}
        for i, (x, y) in enumerate(_path())
    ]
    _write_jsonl(tmp_path / "ball_track.jsonl", rows)

    events, center = ball_restarts(str(tmp_path), _gj())

    assert events
    # The ball starts moving at 5.0 s; the restart fires once that move falls
    # inside the 1.5 s look-ahead window, during the still phase.
    assert 3.0 < events[0][0] < 5.0
    assert abs(center[0] - 1000) < 1 and abs(center[1] - 500) < 1


def test_per_segment_track_is_flipped_upright_when_that_fits_the_field(tmp_path):
    # Raw (inverted) points sit top-left; the upright field covers the bottom-right.
    rows = [
        {"seg": "s1", "f": i, "x": x, "y": y, "conf": 0.9}
        for i, (x, y) in enumerate(_path(x0=300.0, y0=300.0))
    ]
    _write_jsonl(tmp_path / "ball_track.jsonl", rows)
    field = np.array([[2000, 1000], [3999, 1000], [3999, 1999], [2000, 1999]], float)

    events, center = ball_restarts(str(tmp_path), _gj(), field)

    assert events
    assert abs(center[0] - (W - 1 - 300)) < 1 and abs(center[1] - (H - 1 - 300)) < 1


def test_low_confidence_track_points_are_ignored(tmp_path):
    rows = [
        {"seg": "s1", "f": i, "x": x, "y": y, "conf": 0.1}
        for i, (x, y) in enumerate(_path())
    ]
    _write_jsonl(tmp_path / "ball_track.jsonl", rows)

    assert ball_restarts(str(tmp_path), _gj()) == (None, None)


def test_other_per_frame_files_are_not_read(tmp_path):
    rows = [
        {"seg": "s1", "f": i, "x": x, "y": y, "conf": 0.9}
        for i, (x, y) in enumerate(_path())
    ]
    _write_jsonl(tmp_path / "autocam_detections.jsonl", rows)

    assert ball_restarts(str(tmp_path), _gj()) == (None, None)


def test_without_game_json_the_track_is_not_used(tmp_path):
    rows = [
        {"seg": "s1", "f": i, "x": x, "y": y, "conf": 0.9}
        for i, (x, y) in enumerate(_path())
    ]
    _write_jsonl(tmp_path / "ball_track.jsonl", rows)

    assert ball_restarts(str(tmp_path)) == (None, None)


def test_per_segment_frames_map_to_the_game_timeline(tmp_path):
    """Segment 2 starts 600 frames (60 s at 10 fps) into the game."""
    gj = {
        "segments": [
            {"seg": "s1", "global_offset": 0, "fps": FPS, "w": W, "h": H},
            {"seg": "s2", "global_offset": 600, "fps": FPS, "w": W, "h": H},
        ]
    }
    # Segment 1: the ball keeps moving (no restart). Segment 2: still, then moving off.
    rows = [
        {"seg": "s1", "f": i, "x": 500.0 + 30.0 * i, "y": 900.0, "conf": 0.9}
        for i in range(60)
    ]
    rows += [
        {"seg": "s2", "f": i, "x": x, "y": y, "conf": 0.9}
        for i, (x, y) in enumerate(_path())
    ]
    _write_jsonl(tmp_path / "ball_track.jsonl", rows)

    events, center = ball_restarts(str(tmp_path), gj)

    assert events
    # Segment 2's ball moves off at its frame 50 = game time 65 s.
    assert all(60.0 < t < 65.0 for t, _x, _y in events)
    assert abs(center[0] - 1000) < 1 and abs(center[1] - 500) < 1


def test_app_sidecar_takes_precedence_over_the_ball_track(tmp_path):
    """With both inputs present, a sidecar of >= 100 points is used and the track is not read."""
    _write_jsonl(
        tmp_path / "game.mp4.jsonl",
        [{"t": i / FPS, "xy": [x, y]} for i, (x, y) in enumerate(_path())],
    )
    # A ball track whose restart would land at a very different time (segment offset 6000 = 600 s).
    gj = {
        "segments": [{"seg": "s1", "global_offset": 6000, "fps": FPS, "w": W, "h": H}]
    }
    _write_jsonl(
        tmp_path / "ball_track.jsonl",
        [
            {"seg": "s1", "f": i, "x": x, "y": y, "conf": 0.9}
            for i, (x, y) in enumerate(_path())
        ],
    )

    events, _center = ball_restarts(str(tmp_path), gj)

    assert events
    assert all(t < 60.0 for t, _x, _y in events)


def test_short_app_sidecar_falls_back_to_the_ball_track(tmp_path):
    """A sidecar with fewer than 100 points is not enough; the ball track is read."""
    _write_jsonl(
        tmp_path / "game.mp4.jsonl",
        [{"t": i / FPS, "xy": [1000.0, 500.0]} for i in range(20)],
    )
    gj = {
        "segments": [{"seg": "s1", "global_offset": 6000, "fps": FPS, "w": W, "h": H}]
    }
    _write_jsonl(
        tmp_path / "ball_track.jsonl",
        [
            {"seg": "s1", "f": i, "x": x, "y": y, "conf": 0.9}
            for i, (x, y) in enumerate(_path())
        ],
    )

    with_short_sidecar = ball_restarts(str(tmp_path), gj)
    (tmp_path / "game.mp4.jsonl").unlink()
    track_only = ball_restarts(str(tmp_path), gj)

    events, _center = with_short_sidecar
    assert events
    # The short sidecar is discarded: the result is exactly the track-only result.
    assert with_short_sidecar == track_only
    # Restart comes from the track: segment offset 6000 frames = 600 s.
    assert all(t > 600.0 for t, _x, _y in events)
