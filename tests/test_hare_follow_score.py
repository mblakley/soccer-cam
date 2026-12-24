"""Where a film's tracker lost the ball: outcomes, causes, and what is refused."""

import json

import pytest

from training.experiments.hare import follow_score as fs

SIZE = (7680, 2160)


def scan(frame, mode="field", *finds):
    return {"frame": frame, "search_mode": mode, "candidates": [list(f) for f in finds]}


def why(scans, forward=None, t=100, marks=None):
    ball = fs.Ball(marks or {90: [1000, 500], 100: [1100, 500]}, 30)
    return fs.cause(ball, forward or {}, scans, t)["cause"]


def test_the_ball_between_two_close_marks_is_on_the_line_between_them():
    ball = fs.Ball({90: [1000, 500], 100: [1100, 500], 200: [0, 0]}, 30)
    assert ball.at(100) == ([1100, 500], 30)
    assert ball.at(95) == ([1050, 500], 60)
    assert ball.at(150) is None and ball.at(80) is None and ball.at(201) is None


@pytest.mark.parametrize(
    ("position", "expected"),
    [
        (None, "none"),
        ([1000, 500, "interp"], "none"),
        ([1020, 500, "hare"], "right"),
        ([1100, 500, "hare"], "near"),
        ([5000, 500, "hare"], "wrong"),
    ],
)
def test_outcomes(position, expected):
    assert fs.outcome(position, [1000, 500], SIZE, 30) == expected


def test_no_search_is_let_go_only_when_it_was_just_on_the_ball():
    assert why([]) == "not_asked"
    assert why([], {"92": [1020, 500, "hare"]}) == "let_go"
    # on something else just before the mark
    assert why([], {"92": [3000, 500, "hare"]}) == "not_asked"
    # searches from before it was on the ball again do not count
    assert why([scan(91)], {"92": [1020, 500, "hare"]}) == "let_go"


def test_what_the_last_search_showed_decides():
    on, off = (1050, 500, 0.5), (4000, 500, 0.9)
    assert why([scan(95, "field", off)]) == "not_found"
    assert why([scan(95, "local", off)]) == "looked_elsewhere"
    assert why([scan(95, "field", off, on)]) == "not_kept"
    assert why([scan(95, "field", off, (1050, 500, 0.25))]) == "too_weak"
    assert why([scan(60, "field", off)]) == "cannot_tell"


def test_a_refused_request_counts_unless_a_search_was_answered_just_before():
    off = (4000, 500, 0.9)
    assert why([scan(98, "deferred")]) == "refused"
    assert why([scan(60, "field", off), scan(98, "deferred")]) == "refused"
    assert why([scan(95, "field", off), scan(98, "deferred")]) == "not_found"


@pytest.fixture
def film(tmp_path):
    game, work = tmp_path / "game", tmp_path / "work"
    game.mkdir()
    work.mkdir()
    gj = {
        "game_id": "g",
        "segments": [{"seg": "a", "frames": 200}],
        "field_polygon": [[0, 100], [7000, 100], [7000, 2000], [0, 2000]],
    }
    receipt = {
        "source_sha256": "x",
        "frame_count": 200,
        "source_width": SIZE[0],
        "source_height": SIZE[1],
        "global_search_policy": "field_when_lost/1",
        "field_pass_seconds": 20.0,
        "b_full_seconds": 6.0,
        "b_local_seconds": 4.0,
        "processing_seconds": 400.0,
    }
    track = {
        "variant": "v",
        "final": {
            "90": [1000, 500, "hare"],
            "100": [5000, 500, "hare"],
            "160": [5000, 500, "hare"],
            "170": [5000, 500, "interp"],
        },
        "forward": {"90": [1000, 500, "hare"], "100": [5000, 500, "hare"]},
        "scans": [scan(95, "field", (5000, 500, 0.9), (1050, 500, 0.5))],
    }

    def save(**change):
        (game / "game.json").write_text(json.dumps(gj))
        (work / "cpu-receipt.json").write_text(json.dumps(receipt | change))
        (work / "hare-track-evidence.json").write_text(
            json.dumps(track | {k: v for k, v in change.items() if k in track})
        )
        return work, game

    return save


@pytest.fixture
def marks(monkeypatch):
    rows = [(90, [1000, 500]), (100, [1100, 500]), (150, [1100, 2100])]
    monkeypatch.setattr(
        fs,
        "load_marks",
        lambda *_: (
            [
                {"frame": t, "half": "h1", "state": "ball", "source_xy": xy}
                for t, xy in rows
            ]
            + [
                {"frame": t, "half": "h1", "state": "obscured", "source_xy": None}
                for t in (160, 170, 180)
            ]
        ),
    )


def test_a_film_is_counted_mark_by_mark(film, marks):
    got = fs.score(*film())["summary"]
    assert got["all"] == {
        "marks": 3,
        "right": 1,
        "near": 0,
        "wrong": 1,
        "none": 1,
        "right_less_wrong": 0,
        "causes": {"not_kept": 1, "cannot_tell": 1},
    }
    assert got["field"]["marks"] == 2
    assert got["searches"] == {"field": 1} and got["frames_with_position"] == 3
    # a position where a person saw no ball is false; a guess between two finds is not a claim
    assert got["no_ball_seen"] == {
        "frames": 3,
        "with_position": 1,
        "states": {"obscured": 3},
    }
    assert got["search_seconds_per_frame"] == {"field": 0.1, "detector_b": 0.05}
    assert got["processing_seconds_per_frame"] == 2


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"frame_count": 199}, "frame counts"),
        ({"variant": "players_only"}, "did not follow"),
    ],
)
def test_a_film_that_does_not_fit_is_refused(film, marks, change, message):
    with pytest.raises(SystemExit, match=message):
        fs.score(*film(**change))
