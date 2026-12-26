"""The live pointer chooses its tiles as the replay does, from what Detector B really listed."""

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
