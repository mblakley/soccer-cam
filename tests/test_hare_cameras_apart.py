"""The questions about places where two cameras differ: which places, and what the judges get to see."""

import argparse
import json
import random

import numpy as np
import pytest

from training.experiments.hare import apart_answers as aa
from training.experiments.hare import cameras_apart as ca


@pytest.fixture(autouse=True)
def mock_ffmpeg():
    """No video tools are used here."""


@pytest.fixture(autouse=True)
def mock_file_system():
    """These tests write to a real temporary folder."""


def flags(n, *spans):
    out = np.zeros(n, bool)
    for a, b in spans:
        out[a:b] = True
    return out


def mark(frame, ours, theirs, in_play="1", way="new"):
    return {"frame": str(frame), "side": "far", "in_play": in_play, "release_in_picture": str(theirs), f"{way}_in_picture": str(ours), "clear": {"new": True, "off": True}}  # fmt: skip


def test_short_gaps_are_closed_before_short_stretches_are_dropped():
    apart = flags(1000, (100, 115), (130, 150), (300, 315), (500, 540))
    # 10 frames a second: 1.5 s, a gap of 1.5 s, 2 s make one; 1.5 s alone is too short
    assert ca.runs(apart, 10, [(0, 1000)]) == [(100, 150), (500, 540)]


def test_a_stretch_ends_where_play_ends():
    apart = flags(1000, (90, 160))
    assert ca.runs(apart, 10, [(0, 120), (120, 1000)]) == [(90, 120), (120, 160)]


def test_a_stretch_is_cut_into_equal_parts_without_a_gap():
    assert ca.parts(100, 200, 10) == [(100, 133), (133, 167), (167, 200)]
    assert ca.parts(100, 121, 10) == [(100, 121)]


def test_a_part_with_marks_is_known_and_the_others_are_asked():
    apart = {"new": flags(1000, (100, 190)), "off": flags(1000, (150, 210), (600, 640))}
    marks = [mark(105, 1, 0), mark(110, 1, 0), mark(128, 0, 1), mark(620, 0, 1)]
    marks = [m | {"off_in_picture": "0"} for m in marks]
    marked, unmarked, known = ca.questions(apart, marks, 10, [(0, 1000)], "new", "release", ["off"])  # fmt: skip
    # the place of the other version that overlaps is not asked twice
    assert [(q["ours"], q["at"], q["truth"]) for q in marked] == [("new", 128, "release"), ("off", 620, "release")]  # fmt: skip
    assert [q["at"] for q in unmarked] == [145, 175]
    assert [(q["truth"], q["marks"]) for q in known] == [("new", 3)]


def test_a_stoppage_is_on_the_list_like_any_other_place():
    """Fairport 05.30, minute 14: a second ball by the corner flag, the match ball out on the far side."""
    marks = [mark(320, 0, 1, in_play="0"), mark(340, 0, 1, in_play="0")]
    marked, unmarked, known = ca.questions({"new": flags(1000, (300, 390))}, marks, 10, [(0, 1000)], "new", "release", [])  # fmt: skip
    assert [(q["truth"], q["in_play"]) for q in marked] == [("release", "0")]
    assert len(unmarked) + len(known) == 3


def test_a_mark_at_a_frames_edge_does_not_test_the_judges():
    marks = [mark(140, 1, 0) | {"clear": {"new": False}}, mark(105, 0, 1)]
    marked, _, known = ca.questions({"new": flags(1000, (100, 190))}, marks, 10, [(0, 1000)], "new", "release", [])  # fmt: skip
    assert [q["at"] for q in marked] == [105]
    assert len(known) == 2


def test_the_edge_counts_from_both_sides():
    class Flat:
        def maps(self, command, frame):
            x, y, half = command
            xs = np.linspace(x - half, x + half, 32, dtype=np.float32)
            ys = np.linspace(y - half / 2, y + half / 2, 18, dtype=np.float32)
            return None, None, *np.meshgrid(xs, ys)

    # 1000 px wide from 500 to 1500: 5% is 50 px
    for x, clear in ((1000, True), (1440, True), (1460, False), (1540, False), (1560, True)):  # fmt: skip
        assert ca.clear_of_edges(Flat(), [(1000, 1000, 500)], (float(x), 1000.0), 0) is clear  # fmt: skip


def game_of(n, a, marks=()):
    spans = [(k, k + 90) for k in range(100, 100 + 300 * n, 300)]
    size = spans[-1][1] + 100
    return {"name": "g", "fps": 10, "play": [(0, size)], "marks": list(marks), "apart": {"new": flags(size, *spans)}}  # fmt: skip


def test_the_letters_stay_the_same_within_a_stretch_and_names_say_nothing():
    a = argparse.Namespace(ours="new", theirs="release", also=[])
    game = game_of(13, a, [mark(105, 1, 0), mark(405, 0, 1), mark(705, 1, 0)])
    some, _ = ca.asked([game], a)
    letters = {}
    for q in some:
        assert {q["A"], q["B"]} == {"new", "release"}
        assert letters.setdefault(q["first"], q["A"]) == q["A"]
    assert set(letters.values()) == {"new", "release"}
    assert len({q["id"] for q in some}) == len(some) == 3 + 13 * 3 - 3
    assert ca.asked([game], a)[0] == some


def test_the_test_comes_first_and_no_batch_has_two_of_one_stretch():
    a = argparse.Namespace(ours="new", theirs="release", also=[])
    marks = [mark(105 + 300 * k, k % 2, 1 - k % 2) for k in range(12)]
    some, _ = ca.asked([game_of(20, a, marks)], a)
    held = {}
    for q in some:
        held.setdefault(q["batch"], []).append(q)
    assert sorted(held) == list(range(1, len(held) + 1))
    for b in held.values():
        assert len(b) <= aa.BATCH and len({q["first"] for q in b}) == len(b)
    first = [n for n, b in held.items() if any(q["set"] == "marked" for q in b)]
    assert first == list(range(1, len(first) + 1))
    inside = [q["set"] for n in first for q in held[n]]
    assert inside.count("marked") == 12 and inside.count("unmarked") == 6


def test_more_test_places_come_evenly_from_what_marks_say():
    some = [{"side": "near", "ours": "off", "truth": "off", "n": k} for k in range(20)]
    some += [{"side": "far", "ours": "off", "truth": "release", "n": 30 + k} for k in range(2)]  # fmt: skip
    got = ca.evenly(some, 6, random.Random(1))
    assert [q["side"] for q in got].count("far") == 2 and len(got) == 6


def test_the_middle_of_a_picture_outside_the_other():
    class Cfg:
        def model_copy(self, update):
            return self

    class Flat:
        cfg = Cfg()

        def maps(self, command, frame):
            x, y, half = command
            xs = np.linspace(x - half, x + half, 32, dtype=np.float32)
            ys = np.linspace(y - half / 2, y + half / 2, 18, dtype=np.float32)
            return None, None, *np.meshgrid(xs, ys)

    ours = [(1000, 500, 400)] * 12
    theirs = [(1000, 500, 400)] * 4 + [(1300, 500, 400)] * 4 + [(1000, 900, 400)] * 4
    got = ca.middle_outside(Flat(), ours, theirs, 0, 12)
    # beside it but still inside, then below it: up and down reaches only half as far
    assert got.tolist() == [False] * 8 + [True] * 4


def test_the_pieces_cover_the_field_at_half_size():
    img = np.zeros((2160, 7680, 3), np.uint8)
    square = np.array([[100, 300], [900, 300], [900, 700], [100, 700]], np.float32)
    rows = ca.field_rows([(0, 400), (7000, 1500)], 2160)
    assert rows == (200, 1600)
    half = ca.field(img, {"A": square, "B": square + (3000, 0)}, rows, ca.HALF)
    assert half.shape == (700, 3840, 3)
    got = ca.pieces(half)
    assert [p.shape for p in got.values()] == [(700, 1400, 3)] * 3
    assert (got["left"][50, 200:400] == ca.FRAME["A"][0]).all()


def test_a_view_is_never_below_half_size():
    img = np.zeros((2160, 7680, 3), np.uint8)
    for across in (1500, 2100, 3000):
        xs = np.linspace(500, 500 + across, 1920, dtype=np.float32)
        ys = np.linspace(200, 1200, 1080, dtype=np.float32)
        image, shrunk = ca.view(img, *np.meshgrid(xs, ys))
        assert shrunk >= 0.5 and image.shape[1] == max(1200, across // 2)


def test_judged_places_become_cases_and_marked_ones_do_not(tmp_path, monkeypatch):
    class View:
        def __init__(self, *_):
            pass

        def maps(self, command, t):
            xs, ys = np.meshgrid(np.linspace(command[0], command[0] + 1000, 32), np.linspace(400, 900, 18))  # fmt: skip
            return None, None, xs, ys

    monkeypatch.setattr("training.cli.cohort_measure.RenderedView", View)
    monkeypatch.setattr(
        "training.experiments.hare.game_table.load",
        lambda folder: {"polygon": [], "size": (7680, 2160), "fps": 20.0, "camera": [(5000 if folder.name == "new" else 1000, 0, 40)] * 500},
    )  # fmt: skip
    head = {"game": "g", "last": 260, "at": 220, "stopped": "no", "why": "a pass"}
    rows = [
        head | {"first": 200, "by": "judge", "answer": "new", "ball seen": "yes"},
        head | {"first": 210, "by": "judge", "answer": "release", "ball seen": "no"},
        head | {"first": 220, "by": "mark", "answer": "release", "ball seen": "mark"},
        head | {"first": 230, "by": "judge", "answer": "both", "ball seen": "yes"},
    ]
    aa.write_csv(tmp_path / "places.csv", rows)
    ca.cases(argparse.Namespace(places=tmp_path / "places.csv", paths=[f"g={tmp_path}"], called=["g=lake"], ours="new", theirs="release", out=tmp_path / "cases.csv"))  # fmt: skip
    got = aa.read_csv(tmp_path / "cases.csv")
    assert [r["id"] for r in got] == [
        "lake-judged-00010.0",
        "lake-judged-by-players-00010.5",
    ]
    assert json.loads(got[0]["picture"]) == [[5000, 400], [6000, 400], [6000, 900], [5000, 900]]  # fmt: skip
    assert got[1]["had the ball"] == "release"
