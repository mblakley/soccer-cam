import json
from types import SimpleNamespace

import av
import numpy as np
import pytest

from training.player_tracks.ball_height import (
    RADIUS,
    Projector,
    _decode,
    _plain,
    chains,
    fit_air,
    fit_ground,
    is_lofted,
    landing,
    out_of_field_check,
    roll,
    simulate,
    split,
    strip,
    top_height,
    view,
)
from training.player_tracks.camera import FieldCamera

REAL_AV_OPEN = av.open  # conftest mocks av.open for every test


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


def test_strip_decode_keeps_crops_not_frames(tmp_path, monkeypatch):
    monkeypatch.setattr(av, "open", REAL_AV_OPEN)
    with av.open(str(tmp_path / "a.mp4"), "w") as container:
        stream = container.add_stream("mpeg4", rate=20)
        stream.width, stream.height, stream.pix_fmt = 640, 480, "yuv420p"
        for i in range(24):
            frame = av.VideoFrame.from_ndarray(np.full((480, 640, 3), 255, np.uint8))
            frame.pts = i
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    game = {"segments": [{"seg": "a", "global_offset": 100, "frames": 24}]}
    record = {
        "id": 7,
        "start": 100,
        "end": 116,
        "frames": [100, 116],
        "observations": [[20.0, 20.0], [60.0, 30.0]],  # by the corner
    }
    frames, _, boxes, _ = view(record)
    wanted = {f: [(7, box), (8, box)] for f, box in zip(frames, boxes, strict=True)}

    crops = _decode(game, tmp_path, wanted)

    assert set(crops) == {(flight, f) for flight in (7, 8) for f in frames}
    side = boxes[0][2] - boxes[0][0]
    assert {c.size for c in crops.values()} == {(side, side)}  # not 640 x 480
    first = crops[7, frames[0]]
    assert first.getpixel((0, 0)) == (0, 0, 0)  # past the edge
    assert min(first.getpixel((side // 2, side // 2))) > 240
    assert strip(record, crops).size == (1200, 600)


def test_out_of_field_counts_can_be_saved_as_json():
    class Field:
        length, width = 80.0, 55.0

        def ground(self, pixels):
            return np.asarray(pixels, float)

    flight = SimpleNamespace(
        pixels=np.array([[10.0, 10.0], [10.0, 70.0]]),
        frames=np.array([4, 8]),
        times=np.array([0.0, 0.2]),
    )
    found = out_of_field_check(Field(), [flight], [np.True_], [(0, 100)])
    assert json.loads(json.dumps(found))["any_sighting_beyond"]["fitted_airborne"] == 1


def test_numpy_numbers_from_the_checks_can_be_written():
    found = {"passed": np.int64(2), "lofted": np.True_, "share": np.float32(0.5)}
    assert json.loads(json.dumps(found, default=_plain)) == {
        "passed": 2,
        "lofted": True,
        "share": 0.5,
    }
