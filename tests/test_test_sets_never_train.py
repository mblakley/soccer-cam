"""Answered test sets are test marks: no loader of labelling sets may hand them to training."""

import json
from pathlib import Path

import pytest

from training.cli import merge_label_sets
from training.data_prep.game_sidecars import (
    HoldOut,
    append_label_rows,
    held_set_frames,
)

NAMES = ["some_game__test_20260101", "some_game__oldcam_20240101"]


def answered_set(root: Path, name: str) -> Path:
    where = root / name
    where.mkdir(parents=True)
    (where / "manifest.json").write_text(json.dumps({"set": name, "clip": "x.mp4"}))
    row = {"frame_idx": 1, "action": "ball", "x": 2.0, "y": 3.0, "source": "human"}
    (where / "labels.json").write_text(json.dumps([row]))
    return where


@pytest.mark.parametrize("name", NAMES)
def test_left_out_even_with_nothing_held_out(tmp_path, name):
    assert held_set_frames(answered_set(tmp_path, name), HoldOut()) is None


@pytest.mark.parametrize("name", NAMES)
def test_far_ball_trainer_does_not_load_it(tmp_path, name):
    trainer = pytest.importorskip("training.train_v4_heatmap")
    answered_set(tmp_path, name)
    assert trainer.assemble_games(str(tmp_path), holdout=HoldOut()) == []


@pytest.mark.parametrize("name", NAMES)
def test_never_merged_into_a_games_labels(tmp_path, capsys, name):
    answered_set(tmp_path, name)
    assert merge_label_sets.main(["--far-label-dir", str(tmp_path), "--status"]) == 0
    out = capsys.readouterr().out
    assert f"NEVER MERGED {name}" in out
    assert "0 set(s) not fully merged" in out


def test_locked_test_games_are_held_out_of_the_far_ball_trainers():
    path = Path(__file__).parents[1] / "training" / "holdouts" / "far_heatmap.json"
    held = set(json.loads(path.read_text())["games"])
    assert {
        "heat__2026.05.07_vs_Pittsford_Mustangs_away_18.28",
        "heat__2026.05.31_vs_West_Seneca_Sc_away_14.40",
        "heat__2026.06.06_vs_Fairport_away",
        "heat__2026.07.08_vs_Lakefront_SC_Sullivan_away",
        "heat__2024.06.07_Heat_Tournament",
        "guest__2024.06.22_06.23.2024_-_GUFC_Tournament",
    } <= held


def test_an_answer_copied_from_a_test_set_is_left_out(tmp_path):
    copy = answered_set(tmp_path, "an_ordinary_set")
    row = json.loads((copy / "labels.json").read_text())[0]
    (copy / "labels.json").write_text(json.dumps([{**row, "copied_from": NAMES[0]}]))
    assert held_set_frames(copy, HoldOut()) == {1}


@pytest.mark.parametrize("key", ["set", "added_by"])
def test_a_games_label_file_refuses_it(tmp_path, key):
    row = {"seg": "s", "f": 1, "a": "not_visible", "src": "human", key: NAMES[0]}
    with pytest.raises(ValueError, match="test set"):
        append_label_rows(tmp_path / "ball_labels.jsonl", [row], game_id="g")
