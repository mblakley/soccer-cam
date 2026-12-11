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
