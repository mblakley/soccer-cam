"""A path beside the strong PC's path (training/experiments/hare/strong_path.py), on made-up places."""

import json

import pytest

from training.experiments.hare import strong_path as sp

BALL, NEAR, AWAY = (1000.0, 900.0), (1060.0, 900.0), (1061.0, 900.0)
LOOKS = list(range(0, 800, 8))


@pytest.fixture(autouse=True)
def mock_file_system():
    """These tests need the real file system."""


def game(play=((0, 800),)):
    return {"looks": LOOKS, "play": play, "fps": 20.0}


def path(*away, last=800):
    """With the strong path at 60 px, except in the given spans; None is no position."""
    out = dict.fromkeys(LOOKS, NEAR)
    for a, b, xy in away:
        out |= {t: xy for t in LOOKS if a <= t <= b}
    return {t: xy for t, xy in out.items() if xy and t < last}


STRONG = dict.fromkeys(LOOKS, BALL)


def test_sixty_pixels_are_not_apart_and_a_missing_place_is():
    got = sp.against(game(), STRONG, path((80, 120, AWAY), (400, 416, None)))
    assert (got["looks of the halves"], got["far"], got["no position"]) == (100, 6, 3)
    assert got["seconds a look"] == 0.4 and "stretches" not in got


def test_a_look_without_a_strong_place_counts_nowhere_and_ends_a_stretch():
    strong = {t: xy for t, xy in STRONG.items() if t != 120}
    first = path((80, 160, AWAY))  # 40 frames on both sides of the hole
    got = sp.against(game(), strong, first, first)
    assert got["without a strong place"] == 1 and got["far"] == 10
    assert got["stretches"] == 0  # each side is 32 frames long
    assert sp.against(game(), STRONG, first, first)["stretches"] == 1


def test_two_seconds_are_a_stretch_and_the_half_ends_one():
    for last, n in ((120, 1), (112, 0)):
        first = path((80, last, AWAY))
        assert sp.against(game(), STRONG, first, first)["stretches"] == n
    first = path((80, 160, AWAY))
    halves = game([(0, 120), (240, 800)])
    assert sp.against(halves, STRONG, first, first)["stretches"] == 0
    assert sp.against(halves, STRONG, first)["looks of the halves"] == 85


def test_found_out_corrected_mended_and_harm():
    first = path((80, 160, AWAY))  # 11 looks

    def got(added, *away):
        return sp.against(game(), STRONG, path(*away), first, added)

    whole = got({80})  # its first look took the wrong thing
    assert (whole["found out"], whole["corrected"], whole["mended"]) == (0, 0, 11)
    assert (
        got({88})["corrected"] == got({136})["corrected"] == 1
    )  # 1.2 s before the end
    # the first path comes back by itself after 160: a look there finds nothing out
    for t in (144, 160):
        assert (got({t})["found out"], got({t})["too late"], got({t})["corrected"]) == (0, 1, 0)  # fmt: skip
    assert got({168})["too late"] == 0 and got({120, 160})["too late"] == 0
    assert got({168})["found out"] == 0
    # apart until 120: right only from the second added look on
    late = got({96, 160}, (80, 120, AWAY))
    assert (late["found out"], late["corrected"], late["mended"]) == (1, 0, 5)
    assert got({128, 160}, (80, 120, AWAY))["corrected"] == 1
    nowhere = path((80, 160, None))  # a first path without a position is a stretch too
    lost = sp.against(game(), STRONG, path(), nowhere, {88})
    assert (lost["stretches"], lost["corrected"], lost["mended"]) == (1, 1, 11)
    harm = got({88}, (400, 408, AWAY), (480, 480, None))
    assert harm["harm"] == 3 and harm["mended"] == 11


def test_a_look_with_the_strong_path_and_the_half_time_end_a_stretch():
    # 80 to 112 and 128 to 160, with one look between that is not apart: neither lasts 2 s
    first = path((80, 112, AWAY), (128, 160, AWAY))
    assert sp.against(game(), STRONG, first, first)["stretches"] == 0
    both = path((80, 128, AWAY), (144, 192, AWAY))
    assert sp.against(game(), STRONG, both, both)["stretches"] == 2
    # apart to the end of one half and from the start of the next: two stretches, or none if each is short
    first = path((280, 520, AWAY))
    halves = game([(0, 336), (480, 800)])
    assert sp.against(halves, STRONG, first, first)["stretches"] == 2
    assert sp.against(game([(0, 312), (496, 800)]), STRONG, first, first)["stretches"] == 0  # fmt: skip


def counts(**more):
    base = {"stretches": 20, "found out": 18, "corrected": 16, "mended": 100, "harm": 10}  # fmt: skip
    return base | more


def test_the_marks_of_a_game():
    assert sp.comes_back(counts()) == "yes"
    for less in ({"found out": 17}, {"corrected": 15}, {"harm": 11}):
        assert sp.comes_back(counts(**less)) == "no"
    assert sp.comes_back(counts(stretches=19)) == "too few to judge (19)"


def test_each_game_has_its_own_word_and_lost_positions_are_seconds_apart():
    good = {"seconds a look": 0.4, "looks of the halves": 100, "without a strong place": 0}  # fmt: skip
    good |= counts() | {"far": 10, "no position": 5, "looks in them": 200, "too late": 0}  # fmt: skip
    poor = good | {"found out": 5, "too late": 3}
    got = sp.pool({g: {"d": {"against the strong path": r}} for g, r in (("one", good), ("two", poor))})  # fmt: skip
    table = got["d"]["against the strong path"]
    assert (table["one"]["comes back"], table["two"]["comes back"]) == ("yes", "no")
    assert table["one"]["seconds apart"] == 6 and table["one"]["of them without a position"] == 2  # fmt: skip
    assert table["together"]["too late"] == 3 and "comes back" not in table["together"]


def test_the_games_together(tmp_path, capsys):
    def write(name, stretches, strong=True, ways=("d",)):
        found = dict.fromkeys(sp.MARKS.values(), 0)
        found |= {sp.MARKS["stretches"]: stretches, sp.MARKS["found out"]: stretches, sp.MARKS["corrected"]: stretches}  # fmt: skip
        first = path((80, 160, AWAY))
        way = {"corrected": {"found out": found}}
        if strong:
            way["against the strong path"] = sp.against(game(), STRONG, path((80, 88, AWAY)), first, {96})  # fmt: skip
        file = tmp_path / f"{name}.json"
        file.write_text(json.dumps({"ways": dict.fromkeys(ways, way)}))
        return f"{name}={file}"

    def run(out, *called):
        sp.main(["--called", *called, "--out", str(tmp_path / out)])
        return json.loads((tmp_path / out).read_text())["d"]

    got = run("out-few.json", write("one", 9), write("two", 10))
    assert got["by the marks"]["word"] == "too few to judge (19)"
    both = got["against the strong path"]["together"]
    assert (both["seconds of the halves"], both["seconds apart"]) == (80, 2)
    assert (both["stretches"], both["corrected"], both["mended"]) == (2, 2, 7)
    assert got["against the strong path"]["one"]["comes back"] == "too few to judge (1)"  # fmt: skip
    assert "not the truth" in capsys.readouterr().out
    enough = run("out-enough.json", write("one", 9), write("two", 11))
    assert enough["by the marks"]["word"] == "passed"
    with pytest.raises(SystemExit, match="not compared"):
        run("out-bare.json", write("one", 9), write("bare", 9, strong=False))
    with pytest.raises(SystemExit, match="same ways"):
        run("out-other.json", write("one", 9), write("other", 9, ways=("d", "e")))
