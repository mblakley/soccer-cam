"""Render synthetic Hare camera commands without decoding any pictures."""

import numpy as np
import pytest

pytest.importorskip("scipy")

from training.experiments.hare.pitch_table import PitchTable  # noqa: E402
from video_grouper.inference import experiment_framer as framer  # noqa: E402
from video_grouper.inference.cylindrical_view import yaw_pitch_to_pixel  # noqa: E402
from video_grouper.pipeline.steps.render import (  # noqa: E402
    RenderStepConfig,
    _frame_view,
    _project_maps,
)

W, H = 960, 270
LIMIT = 90 * H / W
POLYGON = np.array(
    [
        [40, 140],
        [315, 180],
        [480, 185],
        [650, 180],
        [920, 145],
        [680, 50],
        [550, 30],
        [480, 25],
        [400, 30],
        [290, 45],
    ],
    dtype=np.float32,
)


def bounds(solver, pan, **changes):
    kwargs = {
        "polygon": POLYGON,
        "width": W,
        "height": H,
        "pan": pan,
        "lens": np.full(len(pan), 66.0),
        "lo": -LIMIT,
        "hi": LIMIT,
        "max_blank": 0.004,
        "reference_projection": False,
    }
    return solver(**(kwargs | changes))


def test_rounded_pitch_limits_in_leveled_output_maps():
    cache = {}
    table = PitchTable()
    # Include fractional pans between knots and both ends of the feasible field.
    yaw = np.array([-45.25, -42.5, -23.75, 0.0, 13.5, 39.25, 43.75])
    pairs = np.repeat(yaw, 2)
    low, high = np.array(bounds(table, pairs, step=1, geometry_cache=cache))[:, ::2]
    exact = bounds(framer.blank_bounds, pairs, step=1, geometry_cache=cache)
    assert np.all(low >= exact[0][::2])
    assert np.all(low - exact[0][::2] < 0.3)
    assert np.all(high <= exact[1][::2])
    assert np.all(high > low)
    assert 6.5 < high.max() <= 6.75

    (geometry,) = cache.values()
    assert geometry.leveled_pano is not None
    cfg = RenderStepConfig(render_experiment_projection=False)
    for pan, lower, upper in zip(yaw, low, high, strict=True):
        for pitch in (lower, upper):
            x, y = yaw_pitch_to_pixel(pan, pitch, W, H, 180.0)
            command = (round(float(x), 1), round(float(y), 1), 66.0)
            params, angle = _frame_view(
                command, geometry, cfg, -90, 90, W, H, 1920, 1080
            )
            mx, my = _project_maps(geometry, cfg, params, angle)
            valid = (mx >= 0) & (mx <= W - 1) & (my >= 0) & (my <= H - 1)
            assert np.count_nonzero(~valid) / valid.size <= 0.004

    # There is no feasible interval at this extreme pan.
    assert np.array_equal(bounds(table, [52.0], geometry_cache=cache), [[0], [0]])


def test_instance_reuses_only_matching_geometry_and_tightens_short_tail(monkeypatch):
    calls = []

    def measure(polygon, width, height, pan, lens, *args, **kwargs):
        calls.append(pan.copy())
        assert kwargs["step"] == 1
        assert np.array_equal(pan[::2], pan[1::2])
        return pan / 20 - 3, 4 - pan / 20

    monkeypatch.setattr(framer, "blank_bounds", measure)
    a, b = PitchTable(), PitchTable()
    pan = [-20, -10, 0, 10, 20, 0, -20]
    for _ in range(2):
        low, high = bounds(a, pan)
        np.testing.assert_allclose(low, [-1.88] * 6 + [-3.88])
        np.testing.assert_allclose(high, [2.88] * 6 + [4.88])
    assert len(calls) == 1
    bounds(b, pan)
    bounds(a, pan, polygon=POLYGON + 1)
    assert len(calls) == 3


def test_no_interpolation_across_collapsed_interval(monkeypatch):
    def measure(polygon, width, height, pan, lens, *args, **kwargs):
        ok = pan < 42
        return np.where(ok, 1.0, 0.0), np.where(ok, 3.0, 0.0)

    monkeypatch.setattr(framer, "blank_bounds", measure)
    yaw = np.repeat([41.5, 42.5, 44.0], 2)
    low, high = bounds(PitchTable(), yaw, step=1)
    np.testing.assert_allclose(low[::2], [1.12, 0, 0])
    np.testing.assert_allclose(high[::2], [2.88, 0, 0])


def test_other_settings_delegate_unchanged(monkeypatch):
    cache = {}
    sentinel = object()
    calls = []

    def original(*args, **kwargs):
        calls.append((args, kwargs))
        return sentinel

    monkeypatch.setattr(framer, "blank_bounds", original)
    for changes in (
        {"lens": [66, 65]},
        {"reference_projection": True},
        {"max_blank": 0.04},
        {"polygon": POLYGON[:3]},
        {"lo": -5.0},
        {"pan": [55.1, -30]},
    ):
        pan = changes.pop("pan", [5, 10])
        result = bounds(PitchTable(), pan, step=2, geometry_cache=cache, **changes)
        assert result is sentinel
        args, kwargs = calls[-1]
        assert args[3] is pan and args[-1] == 2
        assert kwargs["geometry_cache"] is cache
        assert kwargs["reference_projection"] == changes.get(
            "reference_projection", False
        )
