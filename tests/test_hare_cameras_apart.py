"""The questions about places where two cameras differ: which places, and what the judges get to see."""

import argparse
import csv
import json

import numpy as np
import pytest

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
    return {"frame": str(frame), "side": "far", "in_play": in_play, "release_in_picture": str(theirs), f"{way}_in_picture": str(ours)}  # fmt: skip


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


def test_the_letters_stay_the_same_within_a_stretch_and_names_say_nothing():
    game = {"name": "g", "fps": 10, "play": [(0, 4000)], "marks": [mark(105, 1, 0)]}
    game["apart"] = {"new": flags(4000, *((k, k + 90) for k in range(100, 4000, 300)))}
    a = argparse.Namespace(ours="new", theirs="release", also=[])
    some, _ = ca.asked([game], a)
    letters = {}
    for q in some:
        assert {q["A"], q["B"]} == {"new", "release"}
        assert letters.setdefault(q["first"], q["A"]) == q["A"]
    assert set(letters.values()) == {"new", "release"}
    assert len({q["id"] for q in some}) == len(some) == ca.asked([game], a)[0].__len__()
    assert {q["set"] for q in some} == {"marked", "unmarked"}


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


def test_answers_are_read_strictly():
    got = ca.read_answers("a1, A, no, a pass, then a shot\na2, can\u2019t tell, yes, dark", {"a1", "a2"})  # fmt: skip
    assert got["a1"] == ("A", "no", "a pass, then a shot")
    assert got["a2"][0] == "can't tell"
    for bad in ("a1, A, no, x", "a1, C, no, x\na2, A, no, x", "a1, A, no, x\na1, A, no, x\na2, A, no, x"):  # fmt: skip
        with pytest.raises(SystemExit):
            ca.read_answers(bad, {"a1", "a2"})


def test_score_counts_an_open_question_as_not_right(tmp_path):
    private = tmp_path / "panel" / "private"
    private.mkdir(parents=True)
    listed = [
        {"id": f"q{k}", "set": "marked" if k < 2 else "unmarked", "game": "g", "batch": 1, "at": k, "seconds": 3, "A": "new", "B": "release"}
        for k in range(4)
    ]  # fmt: skip
    ca.write_csv(private / "list.csv", listed)
    ca.write_csv(private / "key.csv", [{"id": "q0", "truth": "new"}, {"id": "q1", "truth": "release"}])  # fmt: skip
    said = {
        "opus": "q0, A, no, x\nq1, B, no, x\nq2, A, no, x\nq3, A, yes, x",
        "sonnet": "q0, A, no, x\nq1, A, no, x\nq2, A, no, x\nq3, B, yes, x",
    }
    for judge, text in said.items():
        (tmp_path / "answers" / judge).mkdir(parents=True)
        (tmp_path / "answers" / judge / "batch01.txt").write_text(text)
    out = tmp_path / "out"
    out.mkdir()
    ca.score(argparse.Namespace(panel=tmp_path / "panel", answers=tmp_path / "answers", out=out))  # fmt: skip
    doc = json.loads((out / "score.json").read_bytes())
    assert doc["marked"]["both judges right"] == 1 and doc["marked"]["open"] == 1
    assert not doc["marked"]["passed"]
    assert doc["seconds without marks, by 'is play stopped' and answer"] == {"no": {"new": 3.0}, "yes": {"open": 3.0}}  # fmt: skip
    with (out / "answers.csv").open(newline="") as f:
        assert len(list(csv.DictReader(f))) == 4
