"""Answered spots kept for judging: what an answer says of each spot, and what the summary counts."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from training.experiments.hare import common
from training.experiments.hare import judged_spots as js

HOLDOUT = Path(__file__).resolve().parents[1] / "training" / "holdouts" / "hare.json"
ONE = {"id": "k1", "a": {}}
TWO = {"id": "k1", "a": {}, "b": {}}


def test_an_answer_says_something_of_every_spot():
    assert js.verdicts({"answer": "ball"}, ONE) == {"a": "ball"}
    assert js.verdicts({"answer": "skip"}, ONE) == {"a": "unclear"}
    assert js.verdicts({"answer": "b"}, TWO) == {"a": "not_ball", "b": "ball"}
    spare = js.verdicts({"answer": "a", "other_is_ball": True}, TWO)
    assert spare == {"a": "ball", "b": "spare"}
    assert js.verdicts({"answer": "neither"}, TWO) == {"a": "not_ball", "b": "not_ball"}
    assert js.verdicts({"answer": "skip"}, TWO) == {"a": "unclear", "b": "unclear"}
    for item in (ONE, TWO):
        with pytest.raises(SystemExit, match="unknown answer"):
            js.verdicts({"answer": "perhaps"}, item)


def test_a_set_is_kept_only_when_every_picture_is_answered(mock_file_system, tmp_path):
    folder = tmp_path / "feet"
    folder.mkdir()
    where = {"game_id": "g", "seg": "s", "f": 4}
    spot = {"xy": [10.0, 1200.0], "origin": "hare", "score": 0.7, "at": [0.5, 0.5]}
    item = {"id": "k1", "why": "weak", "a": spot, "images": ["k1.jpg"]} | where
    answer = {"item": "k1", "answer": "not_ball", "another_ball": True} | where
    (folder / "manifest.json").write_text(json.dumps({"items": [item]}))
    (folder / "labels.json").write_text(json.dumps([answer]))
    out = tmp_path / "judged.json"
    js.keep(SimpleNamespace(set=folder, out=out))
    doc = json.loads(out.read_text())
    assert doc["set"] == "feet"
    told = {"xy": [10.0, 1200.0], "find_of": "hare", "score": 0.7, "is": "not_ball"}
    want = where | {"why": "weak", "spots": [told], "another_ball": True}
    assert doc["frames"] == [want]
    (folder / "labels.json").write_text("[]")
    with pytest.raises(SystemExit, match="not every picture"):
        js.keep(SimpleNamespace(set=folder, out=out))


def test_the_summary_tells_the_ball_from_the_rest():
    def row(kind, best, charged):
        spot = {"xy": [100.0, 1200.0], "is": kind, "charged": charged}
        return {
            "spots": [spot],
            "b_best": best,
            "b_best_near": None,
            "players_on_the_field": 14,
        }

    out = js.summary(
        [
            row("ball", [105.0, 1200.0, 0.9], True),
            row("ball", [900.0, 1200.0, 0.9], False),
            row("not_ball", [100.0, 1200.0, 0.9], False),
        ]
    )
    assert out["detector_b_best_there"] == {"ball": 1, "elsewhere": 1}
    assert out["detector_b_best_near_there"] == {"none": 2}
    assert out["detector_b_best_where_the_spots_are_no_ball"] == {"not_ball": 1}
    assert out["spots"]["ball"] == {"charged": 1, "not charged": 1}
    assert out["frames_with_twelve_players"] == 3


def test_the_committed_file_is_of_practice_games_only():
    doc = json.loads(common.JUDGED.read_text())
    held = set(json.loads(HOLDOUT.read_text())["games"]) | common.NOT_FOR_HARE_TRAINING
    assert not {r["game_id"] for r in doc["frames"]} & held
    assert len(doc["frames"]) == 58
    # the folder's name on the labelling server: swipe_answers leaves the set out by it
    assert doc["set"] == "ball-near-feet-20261224"
