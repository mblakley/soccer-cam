"""The clip framer: one ball track over all rows, then smooth L1 camera axes."""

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
    corroborated_near_rows,
    l1_path,
    l1_path_chunked,
    remove_fixed,
    route,
    track_ball,
)
from training.cli.near_band_detect import NearCanvas, band_canvas, collect  # noqa: E402


class FlatField:
    """A field seen straight down: 100 source px per metre, ball size by row."""

    def image_to_world(self, pts):
        return np.asarray(pts, dtype=float) / 100.0

    def world_to_image(self, pts):
        return np.asarray(pts, dtype=float) * 100.0

    def expected_ball_diameter_px(self, pts):
        return np.where(np.asarray(pts)[:, 1] > 1000, 20.0, 8.0)


def test_near_canvas_uses_display_pixel_outline_and_rejects_padding():
    outline = np.array(
        [
            [196, 954],
            [1206, 1002],
            [2049, 1002],
            [2786, 974],
            [3867, 892],
            [2744, 289],
            [2404, 223],
            [2014, 205],
            [1745, 236],
            [1295, 306],
        ]
    )
    canvas = NearCanvas.for_game((4096, 1800), outline)
    assert canvas.band_rows == (85, 1122)
    assert canvas.content_size == (3840, 972)
    assert canvas.size == (3840, 992)
    assert canvas.routing_diameter == pytest.approx(7.47, abs=0.01)
    image = np.full((1800, 4096, 3), 110, dtype=np.uint8)
    image[:85] = 20
    image[1122:] = 70
    prepared = band_canvas(image, canvas)
    assert prepared.shape == (992, 3840, 3)
    assert np.all(prepared[:972] == 110)
    assert np.all(prepared[972:] == 114)
    xy = [2049.0, 1002.0]
    inner = (np.array(xy) - [0, 85]) * canvas.scale
    raw = np.array([[*inner, 8, 8, 0.8, 0.5], [300, 975, 8, 8, 1, 1]])
    assert np.asarray(collect(raw, canvas)) == pytest.approx(np.array([[*xy, 0.4]]))
    # A different placement on the same camera must change the crop.
    moved = NearCanvas.for_game((4096, 1800), outline + [0, 120])
    assert moved.band_rows == (205, 1242)


def test_calibrated_route_keeps_b_outside_the_crop_and_without_local_near_support():
    canvas = NearCanvas((4096, 1800), (250, 1150), (3840, 844))
    b = [[500, 200, 0.7], [1000, 600, 0.7], [2000, 1060, 0.7], [3100, 600, 0.2]]
    near = [[1002, 602, 0.6]]
    rows, sources = route([b], [near], FlatField(), True, canvas)
    assert rows[0] == pytest.approx(
        np.array([[500, 200, 0.7], [2000, 1060, 0.49], [1002, 602, 0.6]])
    )
    assert sources[0].tolist() == [0, 0, 1]


def test_calibrated_route_preserves_b_when_near_has_no_reliable_candidate():
    canvas = NearCanvas((4096, 1800), (250, 1150), (3840, 844))
    b = [[500, 200, 0.7], [2000, 1060, 0.45]]
    weak_near = [[2001, 1060, 0.14]]
    rows, sources = route([b], [weak_near], FlatField(), True, canvas)
    assert rows[0] == pytest.approx(np.array([*b, *weak_near]))
    assert sources[0].tolist() == [0, 0, 1]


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


@pytest.mark.parametrize(("destination_diameter", "chosen_row"), [(4.0, 0), (20.0, 1)])
def test_skipped_angular_link_respects_ball_size_at_both_ends(
    destination_diameter, chosen_row
):
    class BallSize(FlatField):
        def expected_ball_diameter_px(self, pts):
            return np.where(pts[:, 0] < 3000, 4.0, destination_diameter)

    times = np.arange(10) * 0.2
    rows = (
        [np.array([[2000.0, 400.0, 0.94]]) for _ in range(3)]
        + [np.empty((0, 3)) for _ in range(2)]
        + [
            np.array([[2000.0 + k, 400.0, 0.37], [3330.0 + k, 400.0, 0.91]])
            for k in range(5)
        ]
    )
    settings = {"angular_link": True, "great_circle": True, "restart_deg_cost": 0.25}
    baseline, _ = track_ball(
        times, rows, BallSize(), cfg=TrackConfig(**settings), image_size=(7680, 2160)
    )
    choice, links = track_ball(
        times,
        rows,
        BallSize(),
        cfg=TrackConfig(**settings, angular_scale_gaps_by_size=True),
        image_size=(7680, 2160),
    )

    assert np.all(baseline[5:] == 1)
    assert choice.tolist() == [0, 0, 0, -1, -1] + [chosen_row] * 5
    assert links[5]


def test_tracker_keeps_observed_continuation_until_a_distant_restart():
    class FarField(FlatField):
        def expected_ball_diameter_px(self, pts):
            return np.full(len(pts), 4.0)

    rows = (
        [np.array([[2000.0, 400.0, 0.9]]) for _ in range(4)]
        + [np.array([[2000.0, 400.0, 0.5]]) for _ in range(3)]
        + [np.empty((0, 3)) for _ in range(2)]
        + [np.array([[3330.0, 405.0, 0.92]]) for _ in range(7)]
    )
    times = np.arange(len(rows)) * 0.2
    field = FarField()
    cfg = TrackConfig(
        angular_link=True,
        great_circle=True,
        restart_deg_cost=0.25,
        angular_scale_gaps_by_size=True,
    )
    choice, links = track_ball(times, rows, field, cfg=cfg, image_size=(7680, 2160))
    xy, _ = ball_series(times, rows, choice, links, field, cfg)

    assert choice.tolist() == [0] * 7 + [-1, -1] + [0] * 7
    assert not links[9]
    assert np.isnan(xy[7:9]).all()


@pytest.mark.parametrize("height", [1080, 2160, 4320])
def test_tight_filter_keeps_a_ball_crossing_between_fixed_responses(height):
    times = np.arange(400) * 0.2
    scale = height / 2160
    rows = []
    for t in times:
        detections = [[300, 500, 0.6], [300, 520, 0.7]]
        if 39 < t < 41:
            detections.append([300 + 12 * (t - 40), 510, 0.9])
        rows.append(np.array(detections) * [scale, scale, 1])

    config = {"tight_radius": 0.004, "tight_max_gap_s": 45.0}
    baseline, _ = remove_fixed(times, rows, height, **config)
    tight, _ = remove_fixed(times, rows, height, wide_pass=False, **config)

    expected_ball = sum(np.sum(rows_at_t[:, 2] == 0.9) for rows_at_t in rows)
    assert sum(len(rows_at_t) for rows_at_t in baseline) < expected_ball
    assert sum(len(rows_at_t) for rows_at_t in tight) == expected_ball
    assert all(np.all(rows_at_t[:, 2] == 0.9) for rows_at_t in tight)


def test_route_keeps_each_detector_in_its_own_size_band():
    b = [np.asarray([[100, 500, 0.5], [100, 1500, 0.5]])]
    near = [np.asarray([[200, 500, 0.5], [200, 1500, 0.5], [300, 1600, 0.01]])]
    rows, src = route(b, near, FlatField(), hybrid=True)
    assert rows[0][:, :2].tolist() == [[100, 500], [200, 1500]]
    assert src[0].tolist() == [0, 1]
    rows, _ = route(b, near, FlatField(), hybrid=False)
    assert rows[0][:, :2].tolist() == [[100, 500], [100, 1500]]


def test_only_strong_near_rows_with_a_close_b_detection_are_corroborated():
    b = [
        np.array([[90, 500, 0.6], [90, 1500, 0.5], [300, 1500, 0.2], [500, 1500, 0.6]])
    ]
    near = [
        np.array(
            [[100, 1500, 0.8], [300, 1500, 0.8], [500, 1500, 0.4], [700, 1500, 0.8]]
        )
    ]
    rows, sources = route(b, near, FlatField(), hybrid=True)

    support = corroborated_near_rows(b, rows, sources, FlatField())

    assert rows[0][:, 0].tolist() == [90, 100, 300, 500, 700]
    assert support[0].tolist() == [False, True, False, False, False]


def test_detector_agreement_rejects_distant_matches_with_extrapolated_size():
    class ExtrapolatedSize(FlatField):
        def expected_ball_diameter_px(self, pts):
            return np.full(len(pts), 1000.0)

    b = [np.array([[80, 1500, 0.8]])]
    near = [np.array([[100, 1500, 0.8], [190, 1500, 0.8]])]
    support = corroborated_near_rows(
        b, near, [np.ones(2, dtype=int)], ExtrapolatedSize()
    )

    assert support[0].tolist() == [True, False]


def test_detector_agreement_can_recover_a_ball_away_from_the_player_cluster():
    times = np.arange(8) * 0.2
    rows = [np.array([[2000, 1000, 0.4], [6000, 1000, 0.7]]) for _ in times]
    players = [np.tile([-45.0, 0.0], (12, 1)) for _ in times]
    cfg = TrackConfig(angular_link=True, play_zone_cost=2.5, play_zone_kth=4)
    kwargs = {"image_size": (8000, 2000), "player_angles": players}

    baseline, _ = track_ball(times, rows, FlatField(), cfg=cfg, **kwargs)
    supported, _ = track_ball(
        times,
        rows,
        FlatField(),
        cfg=cfg,
        play_zone_support=[np.array([False, True]) for _ in times],
        **kwargs,
    )

    assert np.all(baseline == 0)
    assert np.all(supported == 1)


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


def test_angular_link_tracks_above_horizon_without_homography_nan():
    """angular_link=True links smooth panorama trajectories even where flat homography fails."""

    class _BadGeo:
        def image_to_world(self, xy):
            return np.full((len(xy), 2), np.nan, dtype=np.float64)

    times = np.arange(10, dtype=float) * 0.2
    rows = [
        np.array([[3000.0 + k * 40.0, 150.0, 0.7]], dtype=np.float64) for k in range(10)
    ]
    c_flat, _ = track_ball(times, rows, _BadGeo(), cfg=TrackConfig(angular_link=False))
    assert np.all(c_flat == -1)

    c_ang, linked = track_ball(
        times,
        rows,
        _BadGeo(),
        cfg=TrackConfig(angular_link=True),
        image_size=(7680, 2160),
    )
    assert np.all(c_ang == 0)
    assert np.all(linked[1:])


def test_play_zone_cost_rejects_empty_corner_decoy_far_from_infield_players():
    """Play-zone penalty suppresses a strong decoy far from all in-field players."""

    class _DummyGeo:
        def image_to_world(self, xy):
            return np.zeros((len(xy), 2), dtype=np.float64)

    times = np.arange(8, dtype=float) * 0.2
    # Candidate 0 = real ball near players (x=2700); Candidate 1 = stronger decoy in empty right corner (x=6500)
    rows = [
        np.array([[2700.0, 300.0, 0.35], [6500.0, 900.0, 0.85]], dtype=np.float64)
        for _ in range(8)
    ]
    # 12 in-field players clustered near yaw ~ -26 deg (x ~ 2700)
    pa = [
        np.array([[-26.0 + i * 0.4, 5.0] for i in range(12)], dtype=np.float64)
        for _ in range(8)
    ]
    c_no_pz, _ = track_ball(
        times,
        rows,
        _DummyGeo(),
        cfg=TrackConfig(angular_link=True, play_zone_cost=0.0),
        image_size=(7680, 2160),
        player_angles=pa,
    )
    assert np.all(c_no_pz == 1)

    c_pz, _ = track_ball(
        times,
        rows,
        _DummyGeo(),
        cfg=TrackConfig(angular_link=True, play_zone_cost=2.5),
        image_size=(7680, 2160),
        player_angles=pa,
    )
    assert np.all(c_pz == 0)


def test_named_framer_configs_load_and_name_only_known_settings():
    import json

    from training.cli.clip_framer import PathConfig, config_from_overrides

    root = Path(__file__).resolve().parents[1] / "training" / "configs" / "framer"
    pz2_t, pz2_p = config_from_overrides(
        json.loads((root / "play_zone_anchor_pz2.json").read_bytes())
    )
    assert pz2_t.angular_link and pz2_t.play_zone_kth == 4
    assert pz2_t.play_zone_cost == 2.5 and pz2_t.restart_deg_cost == 0.25
    assert pz2_p == PathConfig()
    opt_t, opt_p = config_from_overrides(
        json.loads((root / "play_zone_anchor_optics.json").read_bytes())
    )
    assert opt_t == pz2_t
    assert opt_p.view_width_m == 30.0 and opt_p.lens_min_deg == 24.0
    assert opt_p.relax_caps_on_failure


def test_the_ideal_lens_gives_the_same_angles_and_track_as_the_default():
    """With the adopted (ideal) lens, angle_lens changes nothing: same angles, same track."""
    from training.cli.clip_framer import track_angles
    from video_grouper.inference.camera_model import Lens
    from video_grouper.inference.cylindrical_view import pixel_to_yaw_pitch

    ideal = tuple(float(v) for v in Lens().to_vector())
    rng = np.random.default_rng(3)
    xy = np.c_[rng.uniform(0, 7680, 50), rng.uniform(0, 2160, 50)]
    want = np.array([pixel_to_yaw_pitch(x, y, 7680, 2160, 180.0) for x, y in xy])
    got = track_angles(xy, 7680, 2160, TrackConfig(angle_lens=ideal))
    assert np.allclose(got, want, atol=1e-9)

    class _Geo:
        def image_to_world(self, xy):
            return np.zeros((len(xy), 2))

    times = np.arange(30) * 0.2
    rows = [
        np.array([[2000.0 + 30 * k, 1200.0, 0.6], [6000.0 - 200 * (k % 3), 400.0, 0.5]])
        for k in range(30)
    ]
    base = track_ball(
        times, rows, _Geo(), cfg=TrackConfig(angular_link=True), image_size=(7680, 2160)
    )
    lens = track_ball(
        times,
        rows,
        _Geo(),
        cfg=TrackConfig(angular_link=True, angle_lens=ideal),
        image_size=(7680, 2160),
    )
    assert np.array_equal(base[0], lens[0]) and np.array_equal(base[1], lens[1])


def test_a_distorting_lens_moves_edge_angles_and_a_short_lens_vector_is_refused():
    from training.cli.clip_framer import track_angles
    from video_grouper.inference.camera_model import Lens

    bent = Lens(k=((0.05, 0.0), (0.05, 0.0)))
    cfg = TrackConfig(angle_lens=tuple(float(v) for v in bent.to_vector()))
    centre = track_angles([[1920.0, 1080.0]], 7680, 2160, cfg)
    ideal_c = track_angles([[1920.0, 1080.0]], 7680, 2160)
    edge = track_angles([[100.0, 200.0]], 7680, 2160, cfg)
    ideal_e = track_angles([[100.0, 200.0]], 7680, 2160)
    assert np.allclose(
        centre, ideal_c, atol=1e-6
    )  # the distortion centre does not move
    assert np.abs(edge - ideal_e).max() > 0.5
    with pytest.raises(ValueError):
        track_angles([[1.0, 1.0]], 7680, 2160, TrackConfig(angle_lens=(1.0, 2.0)))


def test_great_circle_distance_shrinks_yaw_steps_away_from_the_horizon():
    from training.cli.clip_framer import angle_distance

    a = np.array([[0.0, 0.0], [0.0, 40.0]])
    b = np.array([[10.0, 0.0], [10.0, 40.0]])
    flat = np.diag(angle_distance(a, b))
    sphere = np.diag(angle_distance(a, b, great_circle=True))
    assert np.allclose(flat, [10.0, 10.0])
    assert np.isclose(sphere[0], 10.0) and sphere[1] < 8.0


def test_the_ground_track_with_player_feet_still_runs_and_keeps_the_lonely_cost():
    """Default (flat) linking with feet: a lonely weak row is avoided, a near-player row kept."""
    times = np.arange(10) * 0.2
    rows = [
        np.array([[1000.0 + 20 * k, 500.0, 0.4], [5000.0, 500.0, 0.45]])
        for k in range(10)
    ]
    feet = [np.array([[10.0 + 0.2 * k, 5.0]]) for k in range(10)]
    choice, _ = track_ball(times, rows, FlatField(), feet, TrackConfig())
    assert np.all(choice == 0)


def test_ball_series_angular_link_bridges_without_flat_homography():
    """With angular_link=True, bridged gaps interpolate in panorama pixels even if flat
    homography returns NaN (airborne ball above horizon)."""

    class _NanGeo:
        def image_to_world(self, pts):
            return np.full((len(pts), 2), np.nan)

        def world_to_image(self, pts):
            return np.full((len(pts), 2), np.nan)

    times = np.array([0.0, 0.2, 0.4])
    rows = [
        np.array([[2000.0, 100.0, 0.8]]),
        np.zeros((0, 3)),
        np.array([[2400.0, 140.0, 0.8]]),
    ]
    choice = np.array([0, -1, 0])
    is_link = np.array([False, False, True])
    xy, conf = ball_series(
        times, rows, choice, is_link, _NanGeo(), TrackConfig(angular_link=True)
    )
    assert np.allclose(xy[1], [2200.0, 120.0])
    assert 0.3 <= conf[1] < 1.0


def test_camera_model_ball_size_shrinks_with_distance_and_is_nan_above_the_horizon():
    from training.cli.clip_framer import camera_model_diameter
    from video_grouper.inference.camera_model import CameraModel, Lens, Pose

    cam = CameraModel(Lens(), Pose(centre=(47.5, -5.0, 4.5)), 7680, 2160)
    near = cam.project(np.array([[47.5, 5.0]]))
    far = cam.project(np.array([[47.5, 55.0]]))
    d = camera_model_diameter(cam, np.r_[near, far, [[3840.0, 100.0]]], 0.22)
    assert d[0] > 3 * d[1] > 0 and np.isnan(d[2])


def test_camera_model_zoom_needs_a_camera_model_and_a_known_source():
    from training.cli.clip_framer import PathConfig, plan_clip

    obs = {"width": 10, "height": 10, "field": [0] * 20}
    with pytest.raises(ValueError, match="needs a camera_model"):
        plan_clip(obs, None, 0, 1, path_cfg=PathConfig(zoom_size_source="camera_model"))
    with pytest.raises(ValueError, match="unknown zoom_size_source"):
        plan_clip(obs, None, 0, 1, path_cfg=PathConfig(zoom_size_source="ray"))


def test_remove_fixed_tight_pass_strips_occluded_static_spot_and_keeps_live_play():
    from training.cli.clip_framer import remove_fixed

    rng = np.random.default_rng(7)
    times = np.arange(900) * 0.2  # 180 s
    rows = []
    for t in times:
        # Static decoy at (3163, 322) occluded for 25 s in the middle (t=40..65, 110..135)
        # so no single contiguous run reaches 60 s under default max_gap_s=10 s.
        decoy_vis = not ((40.0 <= t < 65.0) or (110.0 <= t < 135.0))
        frame_rows = []
        if decoy_vis:
            frame_rows.append(
                [3163.0 + rng.normal(0, 0.5), 322.0 + rng.normal(0, 0.5), 0.7]
            )
        # Live ball returning to a 24 px region around (2820, 200) twice, 30 s apart
        if (10.0 <= t < 25.0) or (55.0 <= t < 70.0):
            frame_rows.append(
                [2820.0 + rng.uniform(-14, 14), 200.0 + rng.uniform(-10, 10), 0.6]
            )
        rows.append(np.asarray(frame_rows, dtype=np.float64).reshape(-1, 3))

    kept_default, rm_default = remove_fixed(times, rows, 2160)
    assert rm_default == 0

    kept_tight, rm_tight = remove_fixed(
        times, rows, 2160, tight_radius=0.004, tight_max_gap_s=45.0
    )
    assert rm_tight >= 550  # occluded static decoy stripped
    live_kept = sum(
        1 for r in kept_tight if len(r) and np.any(np.abs(r[:, 0] - 2820.0) <= 20.0)
    )
    assert live_kept >= 140  # live play in the 28 px region preserved
