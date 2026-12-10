"""The clip framer: one ball track over all rows, then smooth L1 camera axes."""

from pathlib import Path

import numpy as np
import pytest

# the framer's L1 solves use scipy, which is in the training-only `ml` extra
pytest.importorskip("scipy")

from training.cli.clip_framer import (  # noqa: E402
    TrackConfig,
    ball_series,
    l1_path,
    route,
    track_ball,
)


class FlatField:
    """A field seen straight down: 100 source px per metre, ball size by row."""

    def image_to_world(self, pts):
        return np.asarray(pts, dtype=float) / 100.0

    def world_to_image(self, pts):
        return np.asarray(pts, dtype=float) * 100.0

    def expected_ball_diameter_px(self, pts):
        return np.where(np.asarray(pts)[:, 1] > 1000, 20.0, 8.0)


def test_the_track_follows_the_moving_ball_not_a_stronger_jumping_decoy():
    times = np.arange(50) * 0.2
    rows = []
    rng = np.random.default_rng(0)
    for k, t in enumerate(times):
        ball = [500 + 300 * t, 600, 0.4]  # 3 m/s
        decoy = [
            rng.uniform(0, 4000),
            rng.uniform(0, 200),
            0.8,
        ]  # strong, jumps, never beside the ball
        frame = [decoy, ball] if k % 7 else [decoy]  # the ball is missed now and then
        rows.append(np.asarray(frame, dtype=float))
    choice, is_link = track_ball(times, rows, FlatField(), None, TrackConfig())
    # The last frame has no future to rule a nearby decoy out; plan_clip tracks over a
    # padded range for that reason, so it is left out here.
    picked = [rows[k][c] for k, c in enumerate(choice[:-1]) if c >= 0]
    assert len(picked) >= 40
    assert all(abs(p[1] - 600) < 1 for p in picked)
    xy, conf = ball_series(times, rows, choice, is_link, FlatField())
    missed = [k for k in range(1, 49) if k % 7 == 0]
    assert all(0 < conf[k] < 1 for k in missed)  # bridged, not lost
    assert np.allclose(xy[missed, 0], [500 + 300 * times[k] for k in missed], atol=1)


def test_a_far_jump_is_a_restart_and_is_not_bridged():
    times = np.arange(20) * 0.2
    rows = [
        np.asarray([[1000, 500, 0.9]]) if k < 10 else np.asarray([[6000, 500, 0.9]])
        for k in range(20)
    ]
    rows[10] = np.zeros((0, 3))
    choice, is_link = track_ball(times, rows, FlatField(), None, TrackConfig())
    assert (choice == np.r_[np.zeros(10), -1, np.zeros(9)]).all()
    assert not is_link[11]
    _, conf = ball_series(times, rows, choice, is_link, FlatField())
    assert conf[10] == 0


def test_route_keeps_each_detector_in_its_own_size_band():
    b = [np.asarray([[100, 500, 0.5], [100, 1500, 0.5]])]
    near = [np.asarray([[200, 500, 0.5], [200, 1500, 0.5], [300, 1600, 0.01]])]
    rows, src = route(b, near, FlatField(), hybrid=True)
    assert rows[0][:, :2].tolist() == [[100, 500], [200, 1500]]
    assert src[0].tolist() == [0, 1]
    rows, _ = route(b, near, FlatField(), hybrid=False)
    assert rows[0][:, :2].tolist() == [[100, 500], [100, 1500]]


def test_a_wobbling_ball_inside_the_dead_zone_leaves_the_camera_still():
    n = 400
    ball = 10 + 3 * np.sin(np.arange(n) / 7)
    y = l1_path(
        [(ball, 5.0, 1.0, 0)],
        np.full(n, -90.0),
        np.full(n, 90.0),
        (2.0, 60.0, 600.0),
        1.5,
        0.1,
    )
    assert np.ptp(y) < 1e-6


def test_a_ball_that_moves_away_is_followed_at_capped_speed_without_reversals():
    n = 600
    ball = np.where(np.arange(n) < 200, 0.0, 40.0)
    y = l1_path(
        [(ball, 5.0, 1.0, 0), (ball, 20.0, 10.0, 0)],
        np.full(n, -90.0),
        np.full(n, 90.0),
        (2.0, 60.0, 600.0),
        1.5,
        0.1,
    )
    step = np.diff(y)
    assert np.all(step >= -1e-6)  # never turns back
    assert np.max(np.abs(step)) <= 1.5 + 1e-6
    assert np.max(np.abs(np.diff(step))) <= 0.1 + 1e-6
    assert abs(y[-1] - 40) <= 5 + 1e-6


def _within_caps(y, lo, hi, speed, accel, head=None):
    tol = 1e-6
    assert np.all(np.isfinite(y))
    assert np.all(y >= lo - tol) and np.all(y <= hi + tol)
    assert np.max(np.abs(np.diff(y))) <= speed + tol
    assert np.max(np.abs(np.diff(y, 2))) <= accel + tol
    if head is not None:
        assert np.allclose(y[: len(head)], head)


def test_a_solver_error_on_a_feasible_pan_chunk_is_retried_not_fatal():
    # A real pan chunk (Fairport 05.30 H2, 3-min dev window at 61400, lens 30-56 deg)
    # on which HiGHS' default dual simplex stopped with "Solve error" (status 4) and
    # aborted the whole plan, although the problem is feasible.
    z = np.load(
        Path(__file__).parent / "fixtures" / "clip_framer" / "pan_solve_error.npz"
    )
    tiers = [
        (z[f"t{k}_0"], z[f"t{k}_1"], z[f"t{k}_2"], int(z[f"t{k}_side"]))
        for k in range(5)
    ]
    speed, accel = float(z["speed"]), float(z["accel"])
    log = []
    y = l1_path(
        tiers, z["lo"], z["hi"], tuple(z["smooth"]), speed, accel, z["head"], log, "pan"
    )
    _within_caps(y, z["lo"], z["hi"], speed, accel, z["head"])
    # the same problem, so only the algorithm may change; another scipy may not fail
    for entry in log:
        assert entry["axis"] == "pan"
        assert entry["solved_with"]["cap_scale"] == 1.0
        assert entry["solved_with"]["fixed_head"]


def test_an_infeasible_chunk_head_relaxes_step_by_step_and_is_recorded():
    # The head arrives at the upper bound still moving up; with this acceleration cap
    # it cannot stop in time, so every solve with the head fixed is infeasible.
    n = 40
    lo, hi = np.zeros(n), np.full(n, 10.0)
    head = np.array([8.0, 9.0, 10.0])
    log = []
    y = l1_path(
        [(np.full(n, 5.0), 1.0, 1.0, 0)],
        lo,
        hi,
        (2.0, 60.0, 600.0),
        1.5,
        0.01,
        head,
        log,
        "tilt",
    )
    assert np.all(y >= -1e-6) and np.all(y <= 10 + 1e-6)
    (entry,) = log
    assert entry["axis"] == "tilt"
    assert [f["cap_scale"] for f in entry["failed"]] == [1.0, 1.0, 1.0, 2.0, 4.0]
    assert all(f["status"] == 2 for f in entry["failed"])  # infeasible
    assert entry["solved_with"] == {
        "method": "highs-ipm",
        "presolve": True,
        "cap_scale": None,
        "fixed_head": False,
    }


def test_a_solve_that_works_first_time_records_nothing():
    n = 100
    log = []
    l1_path(
        [(np.full(n, 5.0), 1.0, 1.0, 0)],
        np.zeros(n),
        np.full(n, 10.0),
        (2.0, 60.0, 600.0),
        1.5,
        0.1,
        log=log,
    )
    assert log == []


def test_config_overrides_set_fields_and_refuse_unknown_names():
    from training.cli.clip_framer import PathConfig, config_from_overrides

    track, path = config_from_overrides(
        {"track": {"miss_cost": 3.2}, "path": {"lens_deg": [34, 40, 48, 56]}}
    )
    assert track.miss_cost == 3.2 and track.restart_cost == TrackConfig().restart_cost
    assert path.lens_deg == (34, 40, 48, 56)
    assert config_from_overrides({}) == (TrackConfig(), PathConfig())
    for bad in ({"track": {"miss_cots": 1.0}}, {"camera": {}}):
        try:
            config_from_overrides(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")
