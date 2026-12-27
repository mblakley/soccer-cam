"""The live pointer chooses its tiles as the replay does, from what Detector B really listed."""

import json

import numpy as np

from training.experiments.hare import live_pointer as lp
from training.experiments.hare import two_stage_finds as two

GRID = two.Grid((0, 0, 2000, 560))
SIZE = (2000, 1000)


def _seen(listed: dict, asked: dict):
    def seen(t, origins):
        asked[t] = origins
        return listed.get(t, [])

    return seen


def test_the_tiles_of_the_hares_best_finds_and_of_the_find_before():
    asked: dict = {}
    hare = {0: [[100, 100, 0.9, 9], [1900, 100, 0.2, 9]], 8: []}
    listed = {0: [[1900, 100, 0.8, 9]], 8: [[100, 100, 0.1, 9]], 16: []}
    lp.pointed([0, 8, 16], hare, GRID, _seen(listed, asked), 1, "none", SIZE)
    assert asked[0] == lp.origins_of(GRID, hare[0], [], None, "none", 1, SIZE)
    assert len(asked[0]) == 1 and asked[0][0][0] == 0
    assert asked[8] and asked[8][0][0] > 1000  # the tile of Detector B's find
    assert asked[16] == []  # a find under the floor expects nothing


def test_a_kept_place_outlasts_a_look_without_a_find_and_ends_with_the_half():
    asked: dict = {}
    listed = {0: [[1000, 200, 0.8, 9]]}
    lp.pointed([0, 8, 16, 1000, 1008], {}, GRID, _seen(listed, asked), 1, "keep", SIZE)
    assert asked[8] == asked[16] != []
    assert asked[1000] == []
    lp.pointed([0, 8, 16], {}, GRID, _seen(listed, asked), 1, "keepc", SIZE)
    assert asked[16] == [(720, 0)]


def test_between_two_looks_the_tile_is_where_the_path_is():
    path = {"0": [100.0, 200.0, "chosen"], "8": [180.0, 200.0, "chosen"]}
    places = lp.between_places(path, [0, 8, 1000], 20.0)
    assert list(places) == [4]
    assert places[4] == (140.0, 200.0)
    assert lp.centred(places[4], SIZE) == (0, 0)
    assert lp.centred((1990, 900), SIZE) == (1440, 440)


def test_the_wary_way_run_live_keeps_what_the_replay_keeps():
    looks = [0, 8, 16, 24, 32, 40]
    hare = {t: [[100 if t == 0 else 1700, 100, 0.9, 9]] for t in looks}
    # a sure find, then a weak one far off that is seen again and near the Hare's find
    b = {0: [[100, 100, 0.9, 9]], 8: [[1700, 100, 0.25, 9]], 16: [[1700, 100, 0.25, 9]], 24: [[1700, 100, 0.25, 9]]}  # fmt: skip
    polygon = [[0, 0], [2000, 0], [2000, 1000], [0, 1000]]
    replay = two.run_wary(GRID, b, hare, looks, 1, "nearest", lp.FLOOR, None, (polygon, SIZE))[0]  # fmt: skip

    def seen(t, origins):
        inside = lambda f: any(x <= f[0] < x + two.TILE and y <= f[1] < y + two.TILE for x, y in origins)  # fmt: skip  # noqa: E731
        return [f for f in b.get(t, []) if inside(f)]

    finds, tiles, did = lp.pointed_wary(looks, hare, GRID, seen, 1, SIZE, polygon)
    assert finds == replay
    assert did["waits"] and did["confirmed"] and len(tiles[16]) > 1


def test_each_tile_is_listed_by_itself_beside_the_answer(tmp_path):
    class _Detector:
        def _detect_tiles(self, frame, rect, origins):
            return [(float(x), float(y), 0.5, 9.0) for x, y in origins][:1]

    tiles = object.__new__(lp.Tiles)
    tiles.log, tiles.detector = tmp_path / "t.jsonl", _Detector()
    tiles.pictures = iter([(8, np.zeros((600, 2000, 3), np.uint8))])
    tiles.seconds, tiles.lowest_free_gb = {"decode": 0.0, "ball": 0.0}, 99.0
    rows = tiles(8, [(0, 0), (720, 0)])
    assert rows == [[0.0, 0.0, 0.5, 9.0]]  # the answer is the merged one, as before
    line = json.loads(tiles.log.read_text())
    assert line["merged"] == rows and line["per_tile"][1] == [[720.0, 0.0, 0.5, 9.0]]
