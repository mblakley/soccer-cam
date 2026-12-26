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
    assert got({88})["corrected"] == got({160})["corrected"] == 1
    assert got({168})["found out"] == 0
    # apart until 120: right only from the second added look on
    late = got({96, 160}, (80, 120, AWAY))
    assert (late["found out"], late["corrected"], late["mended"]) == (1, 0, 5)
    assert got({128, 160}, (80, 120, AWAY))["corrected"] == 1
    harm = got({88}, (400, 408, AWAY), (480, 480, None))
    assert harm["harm"] == 3 and harm["mended"] == 11


def counts(**more):
    base = {"stretches": 10, "found out": 9, "corrected": 8, "mended": 100, "harm": 10}
    return base | more


def test_the_marks_of_a_game():
    assert sp.comes_back(counts())
    for less in ({"found out": 8}, {"corrected": 7}, {"harm": 11}):
        assert not sp.comes_back(counts(**less))
    assert sp.comes_back(counts(stretches=0)) is None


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
    assert got["against the strong path"]["one"]["comes back"]
    assert "not the truth" in capsys.readouterr().out
    enough = run("out-enough.json", write("one", 9), write("two", 11))
    assert enough["by the marks"]["word"] == "passed"
    with pytest.raises(SystemExit, match="not compared"):
        run("out-bare.json", write("one", 9), write("bare", 9, strong=False))
    with pytest.raises(SystemExit, match="same ways"):
        run("out-other.json", write("one", 9), write("other", 9, ways=("d", "e")))
