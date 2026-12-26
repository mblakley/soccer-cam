"""The clip framer: one ball track over all rows, then smooth L1 camera axes."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

# the framer's L1 solves use scipy, which is in the training-only `ml` extra
pytest.importorskip("scipy")

from scipy.optimize import linprog  # noqa: E402

from training.cli.clip_framer import (  # noqa: E402
    TrackConfig,
    _l1_problem,
    ball_series,
    l1_path,
    l1_path_chunked,
    route,
    track_ball,
)
from video_grouper.inference.experiment_framer import (  # noqa: E402
    away_from_play,
    track_angles,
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
    lo, hi, smooth, head = z["lo"], z["hi"], tuple(z["smooth"]), z["head"]
    speed, accel = float(z["speed"]), float(z["accel"])
    c, a, b, bounds, _ = _l1_problem(tiers, lo, hi, smooth, speed, accel, head)
    default_fails = (
        linprog(c, A_ub=a, b_ub=b, bounds=bounds, method="highs").status != 0
    )
    log = []
    y = l1_path(tiers, lo, hi, smooth, speed, accel, head, log, "pan")
    _within_caps(y, lo, hi, speed, accel, head)
    # the same problem is solved by another algorithm: caps untouched, no flag needed
    assert len(log) == int(default_fails)
    for entry in log:
        assert entry["axis"] == "pan" and entry["failed"][0]["status"] == 4
        assert entry["solved_with"]["cap_scale"] == 1.0


def _falling_bound(relax):
    # The upper bound drops from 10 to 1 at update 30, faster than the caps allow from
    # 9.5; the second chunk (updates 17-47) starts from the first chunk's head.
    n = 60
    lo, hi = np.zeros(n), np.where(np.arange(n) < 30, 10.0, 1.0)
    log = []
    y = l1_path_chunked(
        [(np.full(n, 9.5), 0.0, 1.0, 0)],
        lo,
        hi,
        (2.0, 60.0, 600.0),
        1.5,
        0.1,
        30,
        10,
        log=log,
        label="tilt",
        relax_caps=relax,
    )
    return y, lo, hi, log


def test_caps_that_cannot_be_met_fail_unless_relaxing_is_allowed():
    with pytest.raises(RuntimeError, match="relax_caps_on_failure"):
        _falling_bound(relax=False)


def test_allowed_relaxation_doubles_the_caps_keeps_the_seam_and_is_recorded():
    y, lo, hi, log = _falling_bound(relax=True)
    assert np.all(y >= lo - 1e-6) and np.all(y <= hi + 1e-6)
    assert np.allclose(y[:20], 9.5)  # the head the second chunk started from is kept
    assert np.max(np.abs(np.diff(y))) <= 2 * 1.5 + 1e-6
    (entry,) = log
    assert entry["axis"] == "tilt updates 17-47"
    assert [f["status"] for f in entry["failed"]] == [2, 2, 2]  # infeasible as given
    assert entry["solved_with"]["cap_scale"] == 2.0


def test_the_last_relaxation_drops_the_caps_but_keeps_the_head():
    # the head reaches the upper bound still moving up; no finite cap here can stop it
    n = 40
    head = np.array([8.0, 9.0, 10.0])
    log = []
    y = l1_path(
        [(np.full(n, 5.0), 1.0, 1.0, 0)],
        np.zeros(n),
        np.full(n, 10.0),
        (2.0, 60.0, 600.0),
        1.5,
        0.001,
        head,
        log,
        "tilt",
        relax_caps=True,
    )
    assert np.allclose(y[:3], head) and np.all(y <= 10 + 1e-6) and np.all(y >= -1e-6)
    (entry,) = log
    assert [f["cap_scale"] for f in entry["failed"]] == [1.0, 1.0, 1.0, 2.0, 4.0]
    assert entry["solved_with"]["cap_scale"] is None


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


def test_angular_link_tracks_when_the_ground_projection_is_undefined():
    class NoGroundProjection:
        def image_to_world(self, points):
            return np.full((len(points), 2), np.nan)

    times = np.arange(10) * 0.2
    rows = [np.array([[3000.0 + frame * 40.0, 150.0, 0.7]]) for frame in range(10)]
    flat, _ = track_ball(times, rows, NoGroundProjection())
    angular, linked = track_ball(
        times,
        rows,
        NoGroundProjection(),
        cfg=TrackConfig(angular_link=True, great_circle=True),
        image_size=(7680, 2160),
    )

    assert (flat == -1).all()
    assert (angular == 0).all()
    assert linked[1:].all()


@pytest.mark.parametrize("player_count, expected_choice", [(11, 1), (12, 0)])
def test_play_zone_requires_infield_player_coverage(player_count, expected_choice):
    times = np.arange(8) * 0.2
    rows = [np.array([[2700.0, 300.0, 0.35], [6500.0, 900.0, 0.85]]) for _ in times]
    players = np.column_stack(
        ((-26.0 + np.arange(player_count) * 0.4), np.full(player_count, 5.0))
    )
    choice, _ = track_ball(
        times,
        rows,
        FlatField(),
        cfg=TrackConfig(
            angular_link=True, great_circle=True, play_zone_cost=2.5, play_zone_kth=4
        ),
        image_size=(7680, 2160),
        player_angles=[players] * len(times),
    )

    assert (choice == expected_choice).all()


class MetreField(FlatField):
    """100 px a metre, so what is far on the ground is known; a high row is far beyond the field."""

    field_length_m, field_width_m = 76.8, 21.6

    def image_to_world(self, xy):
        xy = np.asarray(xy, dtype=float) / 100
        return np.where(xy[:, 1:] < 1, [0.0, 500.0], xy)


def test_far_from_the_players_can_be_measured_on_the_ground():
    size = (7680, 2160)
    feet = [(1000.0 + 20 * i, 1500.0) for i in range(12)]
    players = track_angles(feet, *size)
    finds = np.array([[1100.0, 1500.0], [3400.0, 1500.0], [7000.0, 1500.0], [7000.0, 50.0]])  # fmt: skip
    degrees = TrackConfig(great_circle=True, play_zone_kth=4)
    metres = replace(degrees, play_lonely_m=15.0, play_center_m=35.0)

    def far(cfg, count=12):
        at = track_angles(finds, *size)
        return away_from_play(finds, at, players[:count], MetreField(), cfg, None, feet[:count]).tolist()  # fmt: skip

    assert far(degrees) == [False, True, True, True]
    assert far(metres) == [
        False,
        False,
        True,
        True,
    ]  # the last has no place on the ground
    assert not any(far(metres, 11))  # too few players to say


def test_only_a_find_beside_the_field_can_be_far_from_the_players():
    size, field = (7680, 2160), [[500, 600], [7200, 600], [7200, 1700], [500, 1700]]
    players = track_angles([(1000.0 + 20 * i, 1500.0) for i in range(12)], *size)
    # near the players; far off on the field; on its line; beside it far off; beside it near the players
    finds = np.array([[1100.0, 1500.0], [6500.0, 1500.0], [7200.0, 1500.0], [7300.0, 1650.0], [1100.0, 1750.0]])  # fmt: skip
    cfg = TrackConfig(great_circle=True, play_zone_kth=4)
    beside = replace(cfg, play_only_beside=True)

    def far(cfg, count=12, outline=field):
        at = track_angles(finds, *size)
        return away_from_play(finds, at, players[:count], None, cfg, outline=outline).tolist()  # fmt: skip

    assert far(cfg) == [False, True, True, True, False]
    assert far(beside) == [False, False, False, True, False]
    assert not any(far(beside, 11))
    with pytest.raises(ValueError, match="outline"):
        far(beside, outline=None)


def test_the_path_leaves_a_second_ball_beside_the_field_but_follows_the_ball_far_from_the_players():
    field = [[500, 600], [7200, 600], [7200, 1700], [500, 1700]]
    size, times = (7680, 2160), np.arange(8) * 0.2
    players = track_angles([(1000.0 + 20 * i, 900.0) for i in range(12)], *size)

    def follow(other, **more):
        cfg = TrackConfig(angular_link=True, great_circle=True, play_zone_cost=2.5, play_zone_kth=4, **more)  # fmt: skip
        rows = [np.array([[1100.0, 900.0, 0.35], [*other, 0.85]]) for _ in times]
        choice, _ = track_ball(
            times,
            rows,
            FlatField(),
            cfg=cfg,
            image_size=size,
            player_angles=[players] * len(times),
            outline=field,
        )
        return set(choice.tolist())

    on_the_field, beside_it = (6500.0, 1500.0), (7300.0, 1650.0)
    assert follow(on_the_field) == follow(beside_it) == {0}  # as in the product
    assert follow(on_the_field, play_only_beside=True) == {1}
    assert follow(beside_it, play_only_beside=True) == {0}


def test_only_what_stays_alone_in_one_place_is_far_from_the_players_on_the_field():
    size, field = (7680, 2160), [[500, 600], [7200, 600], [7200, 1700], [500, 1700]]
    times = np.arange(24) * 0.2
    crowd = [(1000.0 + 20 * i, 900.0) for i in range(12)]
    cfg = TrackConfig(angular_link=True, great_circle=True, play_zone_cost=2.5, play_zone_kth=4, play_only_beside=True)  # fmt: skip

    def follow(places, seconds, feet=None):
        """Which find the path takes at each look: 0 beside the players, 1 the stronger one at ``places``."""
        rows = [np.array([[1100.0, 900.0, 0.35], [*at, 0.85]]) for at in places]
        feet = feet or [crowd] * len(times)
        choice, _ = track_ball(
            times,
            rows,
            MetreField(),
            cfg=replace(cfg, play_alone_s=seconds),
            image_size=size,
            player_angles=[track_angles(f, *size) for f in feet],
            player_feet=feet,
            outline=field,
        )
        return set(choice.tolist())

    still = [(6500.0, 1500.0)] * len(times)
    moving = [(5000.0 + 40 * i, 1500.0) for i in range(len(times))]
    assert follow(still, 0.0) == {1}  # as without it
    assert follow(still, 2.0) == {0}
    assert follow(moving, 2.0) == {1}  # a run along the wing, a long ball
    assert follow(still, 6.0) == {1}  # not there for that long
    # players come near in the middle of it: neither part lasts three seconds
    near = [(x + 5500.0, 1500.0) for x, _ in crowd]
    visited = [crowd] * 11 + [near] * 2 + [crowd] * 11
    assert follow(still, 3.0, visited) == {1}
    assert follow([(7300.0, 1650.0)] * len(times), 2.0) == {0}  # beside the field


def test_the_charge_for_staying_alone_needs_the_charge_beside_the_field():
    rows = [np.array([[1100.0, 900.0, 0.5]])] * 3
    cfg = TrackConfig(angular_link=True, play_zone_cost=2.5, play_alone_s=2.0)
    with pytest.raises(ValueError, match="play_only_beside"):
        track_ball(np.arange(3) * 0.2, rows, MetreField(), cfg=cfg, image_size=(7680, 2160))  # fmt: skip
