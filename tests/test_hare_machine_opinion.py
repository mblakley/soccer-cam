"""The machine place, its count against a person's answers, and the suggestion written into a set."""

import json

from training.experiments.hare import machine_opinion as mo


def test_the_place_is_the_surest_of_our_finds_that_theirs_agrees_with():
    ours = [(0.0, 0.0, 0.9), (500.0, 0.0, 0.5), (900.0, 0.0, 0.3)]
    theirs = [(530.0, 0.0, 0.4), (900.0, 10.0, 0.8)]
    assert mo.machine_place(ours, theirs) == (500.0, 0.0, 0.5, 0.4)
    assert mo.machine_place(ours, [(200.0, 0.0, 1.0)]) is None


def test_a_place_is_near_elsewhere_or_missing():
    answers = {
        1: {"action": "ball", "x": 0, "y": 0},
        2: {"action": "obscured", "x": 0, "y": 0},
        3: {"action": "ball", "x": 0, "y": 0},
        4: {"action": "not_visible"},
    }
    places = {1: (29.0, 0.0), 2: (31.0, 0.0), 3: None, 4: (1.0, 1.0)}
    got = mo.counts(answers, places, {1: 10.0, 2: 10.0, 3: 10.0})
    assert (got["near"], got["elsewhere"], got["none"]) == (1, 1, 1)
    assert got["not_visible"] == [1, 1] and got["out_of_play"] == [0, 0]


def test_a_suggestion_goes_only_to_pictures_still_unanswered(tmp_path):
    frames = [{"frame_idx": t, "hint_x": None, "seeded": False} for t in (4, 8, 12)]
    (tmp_path / "manifest.json").write_text(json.dumps({"set": "s", "frames": frames}))
    labels = json.dumps([{"frame_idx": 4, "action": "not_visible"}])
    (tmp_path / "labels.json").write_text(labels)
    rows = [{"frame_idx": 4, "x": 1, "y": 1}, {"frame_idx": 8, "x": 2, "y": 3}, {"frame_idx": 12, "x": None, "y": None}]  # fmt: skip
    (tmp_path / "opinion.json").write_text(json.dumps({"set": "s", "frames": rows}))
    assert mo.hint(tmp_path, tmp_path / "opinion.json") == 1
    got = json.loads((tmp_path / "manifest.json").read_bytes())["frames"]
    assert [e["seeded"] for e in got] == [False, True, False]
    assert (tmp_path / "labels.json").read_text() == labels
