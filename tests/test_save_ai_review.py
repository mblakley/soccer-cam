"""Answers an AI read from the pictures are saved as such and never replace a person's."""

import json

import pytest

from training.cli import save_ai_review as review

OUTLINE = [[10.0 * i, 20.0] for i in range(10)]


@pytest.fixture
def game(tmp_path, mock_file_system):
    record = {
        "game_id": "heat__2026.07.11_vs_X_away",
        "segments": [
            {"seg": "a", "global_offset": 0, "frames": 100, "w": 7680, "h": 2160},
            {"seg": "b", "global_offset": 100, "frames": 100, "w": 7680, "h": 2160},
        ],
        "game_state": [],
        "field_polygon": [[0, 0]] * 10,
        "field_polygon_source": "given_unverified",
        "field_polygon_verified": False,
        "exclude": True,
    }
    (tmp_path / "game.json").write_text(json.dumps(record))
    return record


def answers(**changes):
    return {
        "game_id": "heat__2026.07.11_vs_X_away",
        "note": "two readers agreed",
        "evidence_frames": {"kickoff": [9, 11]},
        "times": {"kickoff": 10, "half_start": 90, "half_end": 100, "end": 190},
        "outline": OUTLINE,
    } | changes


def run(folder, doc):
    path = folder / "answers.json"
    path.write_text(json.dumps(doc))
    review.main(["--dir", str(folder), "--answers", str(path)])
    return json.loads((folder / "game.json").read_text())


def test_times_and_outline_are_saved_as_the_ais(game, tmp_path):
    got = run(tmp_path, answers())
    assert [(p["phase"], p["start"], p["end"]) for p in got["game_state"]] == [
        ("pre_game", ["a", 0], ["a", 10]),
        ("first_half", ["a", 10], ["a", 90]),
        ("halftime", ["a", 90], ["b", 0]),
        ("second_half", ["b", 0], ["b", 90]),
        ("post_game", ["b", 90], ["b", 99]),
    ]
    assert {p["source"] for p in got["game_state"]} == {"ai_review"}
    assert got["field_polygon"] == OUTLINE
    assert got["field_polygon_source"] == "ai_review"
    assert got["field_polygon_verified"] is False and got["exclude"] is True
    assert got["ai_review"]["note"] == "two readers agreed"
    (backup,) = tmp_path.glob("game.json.bak_ai_review_*")
    assert json.loads(backup.read_text()) == game


@pytest.mark.parametrize(
    "change, message",
    [
        ({"game_state": [{"phase": "pre_game", "source": "human"}]}, "person set"),
        ({"field_polygon_source": "human_field_edit"}, "person checked"),
        ({"field_polygon_verified": True}, "person checked"),
    ],
)
def test_a_persons_answer_is_never_replaced(game, tmp_path, change, message):
    before = json.dumps(game | change)
    (tmp_path / "game.json").write_text(before)
    with pytest.raises(SystemExit, match=message):
        run(tmp_path, answers())
    assert (tmp_path / "game.json").read_text() == before


@pytest.mark.parametrize(
    "change, message",
    [
        ({"game_id": "heat__other"}, "another game"),
        ({"note": ""}, "why"),
        ({"evidence_frames": {}}, "why"),
        ({"times": {"kickoff": 10}}, "whole frames"),
        (
            {"times": {"kickoff": 90, "half_start": 10, "half_end": 100, "end": 190}},
            "not in order",
        ),
        (
            {"times": {"kickoff": 10, "half_start": 90, "half_end": 100, "end": 200}},
            "not in order",
        ),
        ({"outline": OUTLINE[:4]}, "ten"),
        ({"outline": [[9000, 1]] * 10}, "leaves the picture"),
    ],
)
def test_answers_that_cannot_be_right_are_refused(game, tmp_path, change, message):
    with pytest.raises(SystemExit, match=message):
        run(tmp_path, answers(**change))
    assert json.loads((tmp_path / "game.json").read_text()) == game
    assert not list(tmp_path.glob("*.bak_*"))
