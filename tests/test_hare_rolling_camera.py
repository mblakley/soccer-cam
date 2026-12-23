"""Synthetic checks for the bounded Hare camera. No recording or learned model is needed."""

import json

import numpy as np
import pytest

pytest.importorskip("scipy")

from training.experiments.hare.rolling_camera import (  # noqa: E402
    RollingCamera,
    rounded,
)


class Rows(dict):
    """Observation stores support direct lookups without scanning an entire recording."""

    def __iter__(self):
        raise AssertionError("rolling camera scanned the recording")


def observations(camera):
    frames, people = Rows(), Rows()
    for i in reversed(range(camera.history_start, camera.next_end, 4)):
        frames[i] = [[255 + 4 * i, 155, 0.95, 4.0]]
        people[str(i)] = []
    return {
        "src_w": 960,
        "src_h": 270,
        "n_frames": camera.n_frames,
        "fps": camera.fps,
        "frames": frames,
        "people": people,
        "observation_profile": "production",
    }


@pytest.mark.parametrize(
    "n, fps, opts",
    [
        (4, 20, {}),
        (10, 0, {}),
        (10, float("nan"), {}),
        (10, 20, {"commit": 0}),
        (10, 20, {"commit": 7}),
        (10, 20, {"lookahead": 3}),
        (10, 20, {"history_s": 0.1}),
        (10, 20, {"history_s": float("inf")}),
    ],
)
def test_invalid_window(n, fps, opts):
    with pytest.raises(ValueError):
        RollingCamera({}, n, fps, **opts)


def test_long_recording_schedule_needs_only_the_recent_grid():
    # Walk just the window boundaries. The tiny solve below exercises actual commits.
    planner = RollingCamera({}, 115_500, 20)
    assert (planner.start, planner.history_start, planner.next_end) == (0, 0, 180)
    for start in range(0, 115_360, 80):
        assert planner.history_start == max(start - 1_200, 0)
        assert planner.next_end == start + 180 < planner.n_frames
        planner.start += planner.commit
    assert (planner.start, planner.history_start, planner.next_end) == (
        115_360,
        114_160,
        115_500,
    )
    assert planner.next_end - planner.start == 140
    assert max(observations(planner)["frames"].keys()) == 115_496
    fractional = RollingCamera({}, 1600, 19.83)
    fractional.start = 1280
    assert fractional.history_start == 92


def test_rejected_windows_do_not_commit():
    planner = RollingCamera({}, 191, 20)
    art = observations(planner)
    for end in [179, 192]:
        with pytest.raises(ValueError, match="Window needs"):
            planner.advance(art, end)
    for change in [
        {"fps": 19},
        {"n_frames": 123},
        {"raw_candidate_frames": {}},
        {"observation_profile": "legacy_reference"},
    ]:
        with pytest.raises(ValueError, match="production Hare"):
            planner.advance(art | change, 180)
    for name in ["people", "frames"]:
        with pytest.raises(ValueError, match="Missing observation key 0"):
            planner.advance(art | {name: {}}, 180)
    assert planner.start == 0 and not planner.commands and not planner.diagnostics
    with pytest.raises(ValueError, match="not complete"):
        planner.camera()


def test_fixed_axes_rounded_output_and_short_tail(tmp_path):
    # Equal-spaced toy touchlines. The perspective and all tracks are synthetic.
    field = tmp_path / "field.json"
    polygon = [[x, 235] for x in range(60, 901, 210)]
    polygon += [[x, 75] for x in range(800, 159, -160)]
    field.write_text(json.dumps({"polygon": polygon}), encoding="utf-8")
    camera = RollingCamera(field, 33, 20.0, commit=8, lookahead=8, history_s=0.6)
    published = []
    for end, length in [(16, 8), (24, 8), (32, 8), (33, 9)]:
        assert camera.next_end == end
        art = observations(camera)
        # Unavailable measurements at and beyond this boundary must be ignored.
        art["frames"][end] = art["people"][str(end)] = None
        if camera.start:
            with pytest.raises(ValueError, match="Source changed"):
                camera.advance(art | {"src_w": 961}, end)
        block = camera.advance(art, end)
        assert len(block) == length and block == rounded(block)
        published.extend(row.copy() for row in block)
        assert published == camera.commands
        assert len(published) == camera.start
        diag = camera.diagnostics[-1]
        assert diag["known_end"] == end and diag["stop"] == camera.start
        assert diag["overlap"] == (4 if diag["start"] else 0)
        assert not diag["fallbacks"]
        for caps in diag["axes"].values():
            assert (caps["seam_peak"] is not None) == bool(diag["start"])
            assert caps["raw_peak"][0] <= caps["speed"] + 1e-6
            assert caps["raw_peak"][1] <= caps["accel"] + 1e-6
    assert camera.track["frames"] == list(range(0, 33, 4))
    assert all(len(v) == 9 for v in camera.track.values())
    assert camera.camera() == {
        "schema": "camera_path/1",
        "g_start": 0,
        "src_w": 960,
        "src_h": 270,
        "fps": 20.0,
        "frames": published,
        "experiment_projection": False,
    }
    for i, axis in enumerate(("pan", "tilt", "lens")):
        values = np.asarray(published)[:, i] * (1.0 if i == 2 else 180.0 / 960)
        caps = camera.diagnostics[0]["axes"][axis]
        for order, key in ((1, "speed"), (2, "accel")):
            assert (
                np.abs(np.diff(values, n=order)).max()
                <= caps[key] + order * caps["quantum"] + 1e-6
            )
    with pytest.raises(ValueError, match="Window needs"):
        camera.advance(art, 33)
