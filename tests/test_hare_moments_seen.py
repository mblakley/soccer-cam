import numpy as np
import pytest

from training.experiments.hare import moments_seen as ms

FPS = 20.0


def label(t, action="ball", x=100.0, y=100.0, size=10.0):
    return {"frame_idx": t, "action": action, "x": x, "y": y, "d_px": size}


def test_the_answers_are_places_or_the_reason_there_is_none():
    given, slips = ms.answers([label(0), label(20, "obscured", size=None), label(40, "not_visible", None, None), label(60, "out_of_play", None, None), label(80, size=2415.3)])  # fmt: skip
    assert given == {0: (100.0, 100.0), 20: (100.0, 100.0), 40: "not_visible", 60: "out_of_play"}  # fmt: skip
    assert slips == [80]
    with pytest.raises(SystemExit, match="two answers"):
        ms.answers([label(0), label(0, "not_visible")])
    with pytest.raises(SystemExit, match="not known"):
        ms.answers([label(0, "maybe")])


def test_what_ends_a_run_of_pictures_and_what_does_not():
    def run(text, frames=None):
        """o: out of view, i: in view, n: not visible, s: play stopped."""
        frames = frames or [20 * k for k in range(len(text))]
        what = {"o": (1.0, 1.0), "i": (1.0, 1.0), "n": ms.UNSEEN, "s": ms.STOPPED}
        given = {t: what[c] for t, c in zip(frames, text, strict=True)}
        inside = {t: c == "i" for t, c in zip(frames, text, strict=True) if c in "oi"}
        return len(ms.longest_run(inside, given, FPS))

    assert run("ooooo") == 5 and run("ooiooo") == 3 and run("") == 0
    assert run("oonnooo") == 5  # not visible: neither ends the run nor adds to it
    assert run("oosooo") == 3
    # a picture without an answer leaves a step of two seconds
    assert run("ooooo", [0, 20, 60, 80, 100]) == 3
    assert run("ooooo", [0, 20, 44, 64, 84]) == 5


def test_what_the_answers_say_of_a_moment():
    said = [ms.said(list(range(n)), places) for n, places in ((6, 6), (10, 12), (5, 8), (4, 8), (0, 6), (5, 5), (0, 0))]  # fmt: skip
    yes, nearly, no, not_yet = ms.SAID
    assert said == [yes, yes, nearly, no, no, not_yet, not_yet]


def test_a_way_is_set_against_the_stand_in_in_the_same_moments():
    rows = [{"game": "g", "moment": "1", "first": "100", "last": "300"}, {"game": "g", "moment": "1", "first": "60", "last": "200"}, {"game": "h", "moment": "2", "first": "0", "last": "9"}]  # fmt: skip
    rows += [{"game": "g", "moment": "3", "first": "1000", "last": "1200"}, {"game": "g", "moment": "4", "first": "5000", "last": "5200"}]  # fmt: skip
    spans = ms.moments(rows, "g")
    assert spans == {1: (60, 300), 3: (1000, 1200), 4: (5000, 5200)}
    frames = {1: range(60, 300, 20), 3: range(1000, 1200, 20), 4: []}
    given = {n: dict.fromkeys(f, (1.0, 1.0)) for n, f in frames.items()}
    seen = {n: dict.fromkeys(f, n == 3) for n, f in frames.items()}
    agree, disputed = ms.KINDS
    times = [{"first": 80, "last": 280, "seconds": 10.4, "kind": disputed}, {"first": 1000, "last": 1100, "seconds": 5.4, "kind": agree},
             {"first": 5000, "last": 5100, "seconds": 5.4, "kind": agree}, {"first": 9000, "last": 9100, "seconds": 5.4, "kind": agree}]  # fmt: skip
    got = ms.judge(seen, given, times, spans, FPS)
    assert (got["confirmed"], got["confirmed over 8 s"], got["longest, pictures in a row"]) == (1, 1, 12)  # fmt: skip
    assert (got["by the stand-in"], got["by the stand-in, over 8 s"], got["by the stand-in, outside the list"]) == (3, 1, 1)  # fmt: skip
    assert got["labels"][disputed] == dict(zip(ms.SAID, (1, 0, 0, 0), strict=True))
    assert got["labels"][agree] == dict(zip(ms.SAID, (0, 0, 1, 1), strict=True))
    assert "labels" not in ms.judge(seen, given, None, spans, FPS)


def test_the_distance_is_counted_in_widths_of_the_ball():
    path = np.array([[0.0, 0.0], [9.0, 0.0], [30.0, 0.0], [99.0, 0.0], [101.0, 0.0], [np.nan, np.nan]])  # fmt: skip
    path = np.concatenate([path, path[:1]])
    places = dict.fromkeys(range(7), (0.0, 0.0))
    got = ms.distances(path, places, dict.fromkeys(places, 10.0) | {6: float("nan")})  # fmt: skip
    assert got == {"within 1": 2, "1 to 3": 1, "3 to 10": 1, "over 10": 1, "no position": 1, "no ball size there": 1}  # fmt: skip
