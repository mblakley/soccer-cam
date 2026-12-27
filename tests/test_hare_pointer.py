"""The Hare pointer: tile choice, the second scoring, and the two readings."""

import json
from hashlib import sha256

import numpy as np
import pytest

from video_grouper.inference import hare_pointer, hare_search
from video_grouper.inference.hare_scorer import edge_px, rescore
from video_grouper.pipeline.steps.clip_framer import empty_places

SQUARE = np.array([[0, 0], [2000, 0], [2000, 1000], [0, 1000]], np.float32)
ORIGINS = [(0, 0), (496, 0), (992, 0)]
WEIGHTS = {
    "constants": {
        "pers_px": 15,
        "far_s": 10,
        "sure": 0.3,
        "pers_eps": 0.001,
        "score_clip": [1e-4, 1 - 1e-4],
        "edge_clip_px": [-300, 300],
        "line_px": 20,
    },
    "features": ["logit_score", "log_pers3"],
    "forms": {
        "whole game": {
            "mean": [0, 0],
            "scale": [1, 1],
            "coef": [1.0, -1.0],
            "intercept": 0.0,
        }
    },
}


def test_holding_takes_the_tile_whose_centre_is_nearest():
    assert hare_pointer.holding(ORIGINS, 100, 100) == 0
    # in both of the first two tiles
    assert hare_pointer.holding(ORIGINS, 500, 100) == 0
    assert hare_pointer.holding(ORIGINS, 555, 100) == 1
    assert hare_pointer.holding(ORIGINS, 5000, 100) is None


def test_tiles_hold_the_best_finds_and_the_find_of_the_look_before():
    hare = [[1100, 10, 0.9], [100, 10, 0.1]]
    assert hare_pointer.tiles_of_look(ORIGINS, hare, [], 1) == [(992, 0)]
    previous = [[600, 10, 0.2]]
    assert hare_pointer.tiles_of_look(ORIGINS, hare, previous, 1) == [
        (496, 0),
        (992, 0),
    ]
    assert hare_pointer.tiles_of_look(ORIGINS, hare, [[600, 10, 0.19]], 2) == [
        (0, 0),
        (992, 0),
    ]


def test_edge_px_is_positive_inside():
    assert edge_px(SQUARE, np.array([[1000, 500], [1000, -50]])).tolist() == [500, -50]


def test_rescore_ranks_a_thing_that_stays_below_one_that_does_not():
    finds = {t: [[100.0, 100.0, 0.8]] for t in range(0, 800, 8)}
    finds[400].append([900.0, 500.0, 0.8])
    scored = rescore(finds, SQUARE, WEIGHTS, fps=20.0)
    stays, moves = scored[400]
    assert moves[2] > stays[2]
    assert [f[:2] for f in scored[400]] == [f[:2] for f in finds[400]]


def test_rescore_takes_looks_without_finds():
    scored = rescore({0: [], 8: []}, SQUARE, WEIGHTS, fps=20.0)
    assert scored == {0: [], 8: []}


class _Search:
    offsets = [-2, 0, 2]
    polygon = SQUARE

    def __init__(self):
        self.seen = []

    def search(self, pictures):
        self.seen.append(sorted(int(p[0, 0, 0]) for p in pictures.values()))
        return [[100.0, 100.0, 0.9]]


class _Detector:
    origins = ORIGINS

    def __init__(self):
        self.asked = []

    def detect_tiles(self, bgr, origins):
        self.asked.append(origins)
        return [(600.0, 100.0, 0.5, 8.0)] if origins else []


def _video(count):
    def frames(wanted):
        for i in range(count):
            if wanted(i):
                yield i, np.full((2, 2, 3), i, np.uint8)

    return frames


def test_two_readings_give_the_finds_and_players_of_every_look():
    search, detector, searched = _Search(), _Detector(), []

    def persons(bgr):
        searched.append(int(bgr[0, 0, 0]))
        return [(1, 2, 3, 4)]

    found = hare_pointer.run(
        _video(40), search, persons, detector, WEIGHTS, 20.0, "b-hare1s-prev-fill"
    )
    assert sorted(found["frames"]) == [0, 8, 16, 24, 32]
    assert found["people"].keys() == found["frames"].keys()
    assert found["alone"].keys() == found["frames"].keys()
    assert found["alone"][8] == [[100.0, 100.0, 0.9]]
    # the players at every 4th look, the latest counting at the looks between
    assert searched == [0, 32]
    assert found["people"][24] == [[1.0, 2.0, 3.0, 4.0]]
    # no search where a picture before the first frame would be needed
    assert search.seen == [[6, 8, 10], [14, 16, 18], [22, 24, 26], [30, 32, 34]]
    # the first look has no finds; from the second, the look before adds its tile
    assert (
        detector.asked == [[], [(0, 0)], [(0, 0), (496, 0)]] + [[(0, 0), (496, 0)]] * 2
    )


def test_search_grid_leaves_out_what_is_far_from_the_field():
    grid = hare_search.search_grid(4000, 2000, 256, SQUARE)
    assert (128, 128) in grid
    assert max(x for x, _ in grid) < 2000 + 200 + 256


def test_ranked_keeps_one_find_an_object_near_the_field():
    found = [(100, 100, 0.5), (110, 100, 0.9), (100, -500, 0.99)]
    assert hare_search.ranked(found, SQUARE) == [[110.0, 100.0, 0.9]]


def test_the_clock_band_is_only_that_of_the_wide_panorama():
    assert hare_search.timestamp_region(7680, 2160) is not None
    assert hare_search.timestamp_region(1920, 1080) is None


def test_read_manifest_refuses_a_changed_model(tmp_path):
    (tmp_path / "hare.onnx").write_bytes(b"model")
    spec = {"offsets": [-2, 0, 2], "crop": 256, "diff": True, "colour_all": False}
    manifest = {"input": spec, "onnx_sha256": sha256(b"model").hexdigest()}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    assert hare_search.read_manifest(tmp_path)[0] == spec
    (tmp_path / "hare.onnx").write_bytes(b"other")
    with pytest.raises(ValueError, match="does not match"):
        hare_search.read_manifest(tmp_path)


def test_a_fill_way_stands_in_only_where_the_track_has_no_place():
    looks = list(range(0, 320, 8))
    finds = {str(t): [[100.0, 100.0, 0.9]] for t in looks}
    other = {str(t): [[900.0, 500.0, 0.9]] for t in looks}
    # no place in the first track from look 80 to 160, longer than a bridged hole
    track = {
        "frames": looks,
        "ball_xy": [None if 80 <= t <= 160 else [100.0, 100.0] for t in looks],
    }
    alone = {"frames": looks, "ball_xy": [[900.0, 500.0] for _ in looks]}
    places = empty_places(track, finds, alone, other, 0, 20.0)
    assert sorted(places) == list(range(80, 168, 8))
    assert places[80] == (900.0, 500.0)
    # a short hole is bridged by the track itself
    track["ball_xy"] = [None if t == 80 else [100.0, 100.0] for t in looks]
    assert empty_places(track, finds, alone, other, 0, 20.0) == {}
