"""A find is followed for a few frames and scored again along the way."""

import json

import cv2
import numpy as np
import pytest

from training.experiments.hare import tubes
from training.experiments.hare.follow import FrameStore

T, WIDE, HIGH = 20, 700, 500


class Brightness:
    """Stands in for the model: the heat is how bright each 4 x 4 cell of the middle frame is."""

    def run(self, _names, feed):
        red = feed["crops"][0, 0] / 4 + 0.5
        heat = cv2.resize(red, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        return heat[None, None], np.zeros((1, 2, *heat.shape), np.float32)


@pytest.fixture
def model(tmp_path, mock_file_system):
    spec = {"offsets": [-2, 0, 2], "crop": 256, "diff": True, "colour_all": False, "pos": False}  # fmt: skip
    (tmp_path / "manifest.json").write_text(json.dumps({"input": spec}))
    m = tubes.Averaged(tmp_path, Brightness(), 13)
    m.frames = FrameStore(13, raw=13)
    return m


def add(model, spots, noise=0):
    """Frames around ``T`` with an 8 px square at each ``spots(frame) -> [(x, y, level)]``."""
    rng = np.random.default_rng(0)
    for t in range(T - 6, T + 7):
        img = np.full((HIGH, WIDE, 3), 40, np.int16)
        for x, y, level in spots(t):
            img[y - 4 : y + 4, x - 4 : x + 4] = level
        img += rng.integers(-noise, noise + 1, img.shape, dtype=np.int16)
        model.add(t, np.clip(img, 0, 255).astype(np.uint8))


def size(_):
    return 8.0


def test_a_moving_ball_is_followed_both_ways(model):
    add(model, lambda t: [(300 + 12 * (t - T), 300, 240)])
    path, score = tubes.follow(model, T, (300, 300, 0.9), size)
    assert sorted(path) == list(range(T - 4, T + 5))
    for t, (x, y) in path.items():
        assert (x, y) == pytest.approx((300 + 12 * (t - T), 300), abs=4)
    assert min(score.values()) > 0.8


def test_a_find_that_is_gone_in_the_other_frames_has_a_low_average(model):
    add(model, lambda t: [(300, 300, 240)] if t == T else [])
    got = tubes.tube(model, T, (300, 300, 0.9), size)
    assert got["hare"] == 0.9 and got["mean"] < 0.3
    assert len(got["path"]) == 9


def test_the_averaged_picture_keeps_what_is_followed_and_blurs_the_rest(model):
    add(model, lambda t: [(300 + 12 * (t - T), 300, 240), (360, 300, 240)], noise=30)
    model.path = {t: (300 + 12 * (t - T), 300) for t in range(T - 4, T + 5)}
    view = model._view(T, 0, 200, 200, 256, 256).astype(float)
    assert view[97:103, 97:103].mean() == pytest.approx(240, abs=12)
    assert view[97:103, 157:163].mean() < 140  # 240 in the plain picture
    model.path = None
    plain = model._view(T, 0, 200, 200, 256, 256).astype(float)
    assert view[:50, :50].std() < 0.6 * plain[:50, :50].std()


def test_a_strong_peak_far_from_the_expected_place_is_not_taken():
    peaks = [(100, 100, 0.95), (12, 0, 0.4)]
    assert tubes.nearest(peaks, (0, 0), 20) == (12, 0, 0.4)
    assert tubes.nearest(peaks[:1], (0, 0), 20) is None


def test_won_and_lost_are_counted_against_the_first_score():
    def find(x, **scores):
        return {"path": [[x, 1500, 0.5]] * 9, **scores}

    ball = find(0, hare=0.5, mean=0.8, average=0.1)
    shoe = find(500, hare=0.9, mean=0.2, average=0.9)
    won = {"xy": [0, 1500], "tubes": [ball, shoe]}
    lost = {"xy": [500, 1500], "tubes": [ball, shoe]}
    empty = {"xy": [0, 100], "tubes": []}
    got = tubes.count([won, lost, empty])
    assert got["all"]["marks"] == 3 and got["all"]["hare"] == 1
    assert got["near"]["mean"] == {"first": 1, "won": 1, "lost": 1}
    assert got["near"]["average"] == {"first": 1, "won": 0, "lost": 0}
    assert got["far"] == {
        "marks": 1,
        "hare": 0,
        "mean": {"first": 0, "won": 0, "lost": 0},
        "average": {"first": 0, "won": 0, "lost": 0},
    }
