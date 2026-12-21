"""Holding labels out of training (``training/docs/LABELS.md``)."""

import argparse
import json

import pytest

from training.data_prep.game_sidecars import (
    HoldOut,
    held_set_frames,
    load_holdout,
    load_human_labels,
)
from training.data_prep.holdout_args import add_holdout_args
from training.train_v4_heatmap import assemble_games

SEGMENTS = [{"seg": "RecA", "global_offset": 0, "frames": 100}]
OFFSETS = {"RecA": 0}


def row(f, name, a="ball", src="human"):
    out = {"seg": "RecA", "f": f, "a": a, "src": src, "set": name}
    if a == "ball":
        out["p"] = [1.0, 2.0]
    return out


class World:
    def __init__(self, root):
        self.root = root
        self.game = root / "Team" / "game one"
        self.game.mkdir(parents=True)
        (self.game / "game.json").write_text(
            json.dumps({"game_id": "g1", "segments": SEGMENTS})
        )
        self.file = self.game / "ball_labels.jsonl"
        self.far = root / "far_label"
        self.far.mkdir()
        self.registry = root / "registry.json"
        self.registry.write_text(
            json.dumps([{"game_id": "g1", "path": str(self.game)}])
        )

    def rows(self, *rows):
        self.file.write_text("".join(json.dumps(r) + "\n" for r in rows))

    def set(self, name, frames, clip="F:/Team/game one/combined.mp4"):
        d = self.far / name
        d.mkdir()
        (d / "manifest.json").write_text(json.dumps({"clip": clip}))
        answers = [
            {"frame_idx": f, "action": "ball", "x": 1.0, "y": 2.0, "source": "human"}
            for f in frames
        ]
        (d / "labels.json").write_text(json.dumps(answers))
        return d

    def holdout(self, sets=(), games=()):
        path = self.root / "holdout.json"
        path.write_text(json.dumps({"sets": list(sets), "games": list(games)}))
        return load_holdout(path, registry_path=self.registry, far_label_dir=self.far)

    def balls(self, holdout):
        return set(load_human_labels(self.file, OFFSETS, holdout=holdout)[0])


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


def test_any_row_of_a_held_set_keeps_the_frame_out(world):
    world.rows(
        row(1, "held"),
        row(1, "later"),  # a relabel does not let it back in
        row(2, "held", src="model"),
        row(2, "later"),
        row(3, "later"),
    )
    assert world.balls(world.holdout(sets=["held"])) == {3}
    assert world.balls(world.holdout()) == {1, 2, 3}


def test_a_frame_the_held_set_judged_stays_out_without_a_row_of_its_own(world):
    world.rows(row(1, "other"), row(2, "other"))
    world.set("held", [1])
    assert world.balls(world.holdout(sets=["held"])) == {2}


def test_a_whole_game_can_be_held_out(world):
    world.rows(row(1, "s"))
    assert world.balls(world.holdout(games=["g1"])) == set()


def test_unknown_names_and_missing_lists_fail(world):
    world.rows(row(1, "s"))
    with pytest.raises(ValueError, match="unknown sets"):
        world.holdout(sets=["nope"])
    with pytest.raises(ValueError, match="unknown games"):
        world.holdout(games=["nope"])
    path = world.root / "short.json"
    path.write_text('{"sets": []}')
    with pytest.raises(ValueError, match="games"):
        load_holdout(path)


def test_a_held_set_whose_frames_are_unknown_stops_a_game_file_read(world):
    world.rows(row(1, "s"))
    world.set("unmerged", [5], clip="D:/elsewhere/raw.mp4")
    with pytest.raises(ValueError, match="cannot be placed"):
        world.balls(world.holdout(sets=["unmerged"]))


def test_set_trainers_drop_the_set_and_its_frames(world, monkeypatch):
    monkeypatch.setattr("training.train_v4_heatmap._set_polygon", lambda name: [[0, 0]])
    world.rows()
    held = world.set("held", [1, 2])
    other = world.set("other", [2, 3])
    holdout = world.holdout(sets=["held"])
    assert held_set_frames(held, holdout, registry_path=world.registry) is None
    assert held_set_frames(other, holdout, registry_path=world.registry) == {2}
    applied = {"sets_skipped": [], "frames_dropped": {}}
    [game] = assemble_games(
        str(world.far), holdout=holdout, registry_path=world.registry, applied=applied
    )
    assert set(game["labels"]) == {3}
    assert applied == {"sets_skipped": ["held"], "frames_dropped": {"other": 1}}


def test_an_entry_point_refuses_to_run_without_a_holdout_file():
    parser = argparse.ArgumentParser()
    add_holdout_args(parser)
    with pytest.raises(SystemExit):
        parser.parse_args([])


def test_an_empty_holdout_reads_nothing_else(tmp_path):
    path = tmp_path / "h.json"
    path.write_text('{"sets": [], "games": []}')
    holdout = load_holdout(path, registry_path=tmp_path / "missing.json")
    assert not holdout and holdout == HoldOut(file=str(path), sha256=holdout.sha256)
