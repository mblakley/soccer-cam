import numpy as np
import pytest

from training.player_tracks.ball_height import (
    RADIUS,
    Projector,
    chains,
    fit_air,
    fit_ground,
    is_lofted,
    landing,
    roll,
    simulate,
    split,
    top_height,
)
from training.player_tracks.camera import FieldCamera


@pytest.fixture(scope="module")
def proj():
    camera = FieldCamera(
        length_m=80.0,
        width_m=58.0,
        position=(40.0, -6.0, 3.9),
        angles=(-0.025, 0.41, 0.039),
        focal=2665.0,
        vertical_scale=1.067,
        centre=(3840.0, 1075.0),
        lens=(-0.027, -0.73, -0.067),
    )
    return Projector(camera, 85.0)


def _noisy(proj, points, noise, seed=0):
    rng = np.random.default_rng(seed)
    return proj.project(points) + rng.normal(0, noise, (len(points), 2))


def test_recovers_the_height_of_a_known_flight(proj):
    truth = np.array([30.0, 25.0, RADIUS, 9.0, 4.0, 10.0])
    times = np.arange(10) * 0.2
    pixels = _noisy(proj, simulate(truth[:3], truth[3:], times), 1.5)
    air = fit_air(proj, times, pixels)
    ground = fit_ground(proj, times, pixels)
    assert air.rms < 4
    assert top_height(air.params, times[-1]) == pytest.approx(
        top_height(truth, times[-1]), abs=0.8
    )
    assert is_lofted(air, ground, times[-1])
    assert landing(air.params)[0] == pytest.approx(landing(truth)[0], abs=0.25)


def test_a_rolling_ball_is_not_lofted(proj):
    truth = [20.0, 20.0, 9.0, 3.0, 1.5]
    times = np.arange(8) * 0.2
    pixels = _noisy(proj, roll(truth, times), 1.5)
    air = fit_air(proj, times, pixels)
    ground = fit_ground(proj, times, pixels)
    assert ground.rms < 4
    assert not is_lofted(air, ground, times[-1])


def test_a_bounce_time_and_ball_size_anchor_the_height(proj):
    truth = np.array([40.0, 12.0, RADIUS, 3.0, 5.0, 7.0])
    times = np.arange(1, 7) * 0.2
    points = simulate(truth[:3], truth[3:], np.r_[0, times])[1:]
    pixels = _noisy(proj, points, 1.5, seed=2)
    start = times - times[0]
    held = fit_air(
        proj,
        start,
        pixels,
        ground_at=[-times[0]],
        diameters=proj.diameter_px(points),
    )
    best = top_height(held.params, start[-1])
    assert best == pytest.approx(points[:, 2].max(), abs=0.5)


def test_chains_follow_an_arc_and_split_at_a_touch(proj):
    times = np.arange(16) * 0.2
    first = simulate([20.0, 30.0, RADIUS], [8.0, 0.0, 9.0], times[:8])
    second = simulate(first[-1], [-2.0, -9.0, 6.0], times[1:9])
    pixels = proj.project(np.vstack([first, second]))
    samples = [(4 * i, np.array([[x, y, 0.6]])) for i, (x, y) in enumerate(pixels)]
    found = chains(samples)
    assert found and len(found[0]) >= 7
    segments = split(proj, 4 * np.arange(16), times, pixels)
    assert len(segments) >= 2
    assert all(min(s.air.rms, s.ground.rms) <= 5 for s in segments)
