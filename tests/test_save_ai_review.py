"""Answers an AI read from the pictures are saved as such and never replace a person's."""

import json

import pytest

from training import field_edit_v2
from training.cli import save_ai_review as review

NEAR = [[10.0 * i, 200.0] for i in range(5)]
FAR = [[40.0 - 10 * i, 20.0] for i in range(5)]
OUTLINE = NEAR + FAR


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
    assert got["ai_review"]["times"]["note"] == "two readers agreed"
    (backup,) = tmp_path.glob("game.json.bak_ai_review_*")
    assert json.loads(backup.read_text()) == game


def test_a_later_save_keeps_the_basis_of_the_first(game, tmp_path):
    first = answers()
    del first["outline"]
    run(tmp_path, first)
    second = answers(note="flags seen")
    del second["times"]
    got = run(tmp_path, second)
    assert got["ai_review"]["times"]["note"] == "two readers agreed"
    assert got["ai_review"]["outline"]["note"] == "flags seen"
    assert len(list(tmp_path.glob("game.json.bak_ai_review_*"))) == 2


@pytest.mark.parametrize(
    "change, message",
    [
        ({"game_state": [{"phase": "pre_game", "source": "human"}]}, "has times"),
        ({"game_state": [{"phase": "pre_game", "source": "whistle"}]}, "has times"),
        ({"game_state": [{"phase": "pre_game"}]}, "has times"),
        ({"field_polygon_source": "human_field_edit"}, "has an outline"),
        ({"field_polygon_source": "v4_fields"}, "has an outline"),
        ({"field_polygon_source": None}, "has an outline"),
        ({"field_polygon_verified": True}, "has an outline"),
        ({"field_polygon_verified": None}, "has an outline"),
    ],
)
def test_what_may_be_a_persons_is_never_replaced(game, tmp_path, change, message):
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
        ({"outline": FAR + NEAR}, "near side"),
        ({"outline": NEAR[::-1] + FAR}, "near side"),
    ],
)
def test_answers_that_cannot_be_right_are_refused(game, tmp_path, change, message):
    with pytest.raises(SystemExit, match=message):
        run(tmp_path, answers(**change))
    assert json.loads((tmp_path / "game.json").read_text()) == game
    assert not list(tmp_path.glob("*.bak_*"))


def test_a_persons_save_waits_for_the_lock(game, tmp_path, monkeypatch):
    seen = []
    replace = field_edit_v2.os.replace

    def watched(src, dst):
        seen.append((tmp_path / "game.json.lock").exists())
        replace(src, dst)

    monkeypatch.setattr(field_edit_v2.os, "replace", watched)
    target = str(tmp_path / "game.json")
    field_edit_v2._change(target, lambda gj: gj.update(field_polygon_verified=True))
    assert seen == [True]
    assert json.loads((tmp_path / "game.json").read_text()) == game | {
        "field_polygon_verified": True
    }
