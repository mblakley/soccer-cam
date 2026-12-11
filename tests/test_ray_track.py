import numpy as np
import pytest

# the clip framer's solves use scipy, which is in the training-only `ml` extra
pytest.importorskip("scipy")

from training.cli.clip_framer import TrackConfig  # noqa: E402
from training.world_model import ray_track as rt  # noqa: E402
from video_grouper.inference.camera_model import CameraModel, Lens, Pose  # noqa: E402

POSE = Pose((-0.4, 0.0, 0.0), (50.0, -6.0, 4.0), 100.0, 60.0)
GEO = rt.RayGround(CameraModel(Lens(), POSE, 7680, 2160))


def _px(world):
    return GEO.model.project(np.asarray(world, float))


def test_segment_distances_match_a_dense_sample():
    rng = np.random.default_rng(0)
    a1, b1, a2, b2 = (rng.normal(size=(5, 3)) * 10 for _ in range(4))
    b1[0] = a1[0]  # a point
    got = rt.segment_distances(a1, b1, a2, b2)
    s = np.linspace(0, 1, 401)
    for i in range(5):
        p = a1[i] + s[:, None] * (b1[i] - a1[i])
        for j in range(5):
            q = a2[j] + s[:, None] * (b2[j] - a2[j])
            brute = np.linalg.norm(p[:, None] - q[None], axis=-1).min()
            assert got[i, j] == pytest.approx(brute, abs=0.05)


def test_cuts_ground_inside_and_off_plane_in_the_dome():
    on = _px([[30.0, 20.0]])
    a, b, ground = GEO.cuts(on)
    assert (
        ground[0]
        and np.allclose(a, b)
        and a[0, :2] == pytest.approx([30.0, 20.0], abs=1e-3)
    )
    air = _px(
        [[40.0, 30.0, 12.0]]
    )  # 12 m up over the field: its ground point is far beyond
    a, b, ground = GEO.cuts(air)
    assert not ground[0] and np.all(np.isfinite(a))
    assert (
        rt.segment_distances(
            a, b, np.array([[40.0, 30.0, 12.0]]), np.array([[40.0, 30.0, 12.0]])
        )[0, 0]
        < 0.01
    )


def test_tracker_follows_a_lob_that_the_ground_cap_forbids():
    # a ball rolls, then is lobbed: its ground projection jumps far beyond the 40 m/s cap
    times = np.arange(10) * 0.2
    world = [[30 + 2 * k, 20.0, 0.11] for k in range(5)] + [
        [40 + 3 * k, 20.0 + 2 * k, 3.0 + 2.5 * k] for k in range(5)
    ]
    rows = [np.c_[_px([w]), [[0.3]]] for w in world]
    choice, _ = rt.track_ball_ray(times, rows, GEO, None, TrackConfig())
    assert (choice >= 0).all()


def test_touchline_restart_is_cheaper():
    near = _px([[50.0, 59.0]])
    mid = _px([[50.0, 30.0]])
    assert GEO.near_touchline(near)[0] and not GEO.near_touchline(mid)[0]


def test_field_cut_keeps_off_plane_cuts_over_the_field():
    air = _px([[40.0, 30.0, 12.0]])
    a, b, _ = GEO.cuts(air)
    fa, fb, _ = GEO.cuts(air, 0.0)
    assert a[0, 1] == pytest.approx(-rt.APRON_M, abs=1e-6)  # the apron's near edge
    ends = np.r_[fa, fb]
    assert ends[:, 1].min() == pytest.approx(0.0, abs=1e-6)
    assert ends[:, 1].max() <= 60.0 + 1e-6 and ends[:, 0].min() >= -1e-6
    # the narrower cut separates two high balls over opposite far corners
    corners = _px([[3.0, 57.0, 8.0], [97.0, 57.0, 8.0]])
    wa, wb, _ = GEO.cuts(corners)
    na, nb, _ = GEO.cuts(corners, 0.0)
    wide = rt.segment_distances(wa[:1], wb[:1], wa[1:], wb[1:])[0, 0]
    narrow = rt.segment_distances(na[:1], nb[:1], na[1:], nb[1:])[0, 0]
    assert narrow > wide


def test_touchline_within_length_drops_points_behind_a_goal():
    behind = _px([[-3.0, 58.0]])  # behind a goal line, within 4 m of the far touchline
    assert GEO.near_touchline(behind)[0]
    assert not GEO.near_touchline(behind, within_length=True)[0]
    assert GEO.near_touchline(_px([[50.0, 59.0]]), within_length=True)[0]


def test_variants():
    from training.cli import b_arm_score
    from training.cli.clip_framer import track_ball

    assert tuple(rt.VARIANTS) == b_arm_score.RAY_VARIANTS
    assert rt.VARIANTS["slice"] == rt.SliceConfig()
    assert rt.VARIANTS["dome"].touchline_restart == 1.0
    times = np.arange(6) * 0.2
    world = [[30 + 2 * k, 20.0] for k in range(6)]
    rows = [np.c_[_px([w]), [[0.3]]] for w in world]
    got = rt.track("ground", times, rows, GEO, None, TrackConfig())
    want = track_ball(times, rows, GEO, None, TrackConfig())
    assert all(np.array_equal(g, w) for g, w in zip(got, want, strict=True))
    for name in ("dome", "slice", "field-cut"):
        choice, _ = rt.track(name, times, rows, GEO, None, TrackConfig())
        assert (choice >= 0).all()


def test_slice_variant_is_the_default_slice():
    times = np.arange(10) * 0.2
    world = [[30 + 2 * k, 59.0, 0.11] for k in range(5)] + [
        [40 + 3 * k, 30.0, 3.0 + 2.5 * k] for k in range(5)
    ]
    rows = [np.c_[_px([w, [80.0, 10.0, 0.11]]), [[0.3], [0.2]]] for w in world]
    a = rt.track("slice", times, rows, GEO, None, TrackConfig())
    b = rt.track_ball_ray(times, rows, GEO, None, TrackConfig())
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))


def test_dome_equals_ground_when_every_candidate_is_on_the_ground():
    # (b) adds only the off-plane cuts: with every candidate in the field, it is (a)
    rng = np.random.default_rng(1)
    times = np.arange(12) * 0.2
    rows, feet = [], []
    for k in range(12):
        world = np.c_[rng.uniform(5, 95, 3), rng.uniform(5, 55, 3), np.zeros(3)]
        world[0] = [30 + 1.5 * k, 25.0, 0.0]
        rows.append(np.c_[_px(world), rng.uniform(0.1, 0.9, 3)])
        feet.append(np.c_[rng.uniform(0, 100, 4), rng.uniform(0, 60, 4)])
    a = rt.track("ground", times, rows, GEO, feet, TrackConfig())
    b = rt.track("dome", times, rows, GEO, feet, TrackConfig())
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
