"""Merging labelling sets into game files: append only, back up, receipt, refuse what is unsure."""

import json

import pytest

from training.cli import merge_label_sets as mls
from training.data_prep.game_sidecars import load_human_labels

SEGMENTS = [
    {"seg": "RecA", "global_offset": 0, "frames": 100},
    {"seg": "RecB", "global_offset": 100, "frames": 100},
]
OFFSETS = {"RecA": 0, "RecB": 100}


def answer(frame, action="ball", x=1.0, source="human", **more):
    out = {
        "frame_idx": frame,
        "action": action,
        "x": x if action == "ball" else None,
        "y": 2.0 if action == "ball" else None,
        "submitted_at": "2026-01-02T03:04:05+00:00",
        **more,
    }
    if source is not None:
        out["source"] = source
    return out


class World:
    def __init__(self, root):
        self.game = root / "Team" / "game one"
        self.game.mkdir(parents=True)
        (self.game / "game.json").write_text(json.dumps({"segments": SEGMENTS}))
        self.file = self.game / "ball_labels.jsonl"
        self.far = root / "far_label"
        self.far.mkdir()
        self.registry = root / "registry.json"
        self.registry.write_text(
            json.dumps([{"game_id": "g1", "path": str(self.game)}])
        )
        self.backups = root / "backups"

    def set(self, name, answers, **manifest):
        d = self.far / name
        d.mkdir(exist_ok=True)
        manifest.setdefault("clip", "F:\\Team\\game one\\combined.mp4")
        (d / "manifest.json").write_text(json.dumps(manifest))
        (d / "labels.json").write_text(json.dumps(answers))
        return d

    def run(self, *args):
        return mls.main(
            [
                *(args or ["--all"]),
                "--far-label-dir",
                str(self.far),
                "--registry",
                str(self.registry),
                "--backup-dir",
                str(self.backups),
            ]
        )

    def receipt(self, name):
        return json.loads((self.far / name / "MERGED.json").read_text())


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


def test_dry_run_writes_nothing(world):
    world.set("s", [answer(5)])
    assert world.run() == 0
    assert not world.file.exists()
    assert not (world.far / "s" / "MERGED.json").exists()


def test_write_appends_backs_up_and_is_repeatable(world):
    original = json.dumps(
        {"seg": "RecA", "f": 1, "a": "ball", "p": [1.0, 2.0], "src": "human"}
    )
    world.file.write_text(original + "\n")
    before = world.file.read_bytes()
    world.set("s", [answer(1), answer(105), answer(7, source="model", x=3.0)])

    assert world.run("--all", "--write") == 0

    assert world.file.read_bytes().startswith(before)
    assert load_human_labels(world.file, OFFSETS)[0] == {
        1: (1.0, 2.0),
        105: (1.0, 2.0),
    }
    [backup] = world.backups.rglob("ball_labels.jsonl")
    assert backup.read_bytes() == before
    receipt = world.receipt("s")
    assert (receipt["appended"], receipt["already_present"]) == (2, 1)
    assert receipt["sha256_before"] != receipt["sha256_after"]
    assert receipt["sha256_after"] == mls.sha256_of(world.file)

    after = world.file.read_bytes()
    assert world.run("--all", "--write") == 0
    assert world.file.read_bytes() == after
    assert world.receipt("s")["appended"] == 0
    assert len(world.receipt("s")["previous"]) == 1


def test_a_disagreement_is_listed_and_never_written(world, capsys):
    world.file.write_text(
        json.dumps({"seg": "RecA", "f": 1, "a": "not_visible", "src": "human"}) + "\n"
    )
    world.set("s", [answer(1), answer(2)])
    assert world.run("--all", "--write") == 3
    assert "CONFLICT" in capsys.readouterr().out
    balls, gone = load_human_labels(world.file, OFFSETS)
    assert set(balls) == {2} and gone == {1}
    assert len(world.receipt("s")["conflicts"]) == 1


def test_two_sets_that_disagree_write_neither(world):
    world.set("one", [answer(3, x=10.0)])
    world.set("two", [answer(3, x=50.0)])
    assert world.run("--all", "--write") == 3
    assert not world.file.exists()
    assert world.receipt("one")["conflicts"] and world.receipt("two")["conflicts"]


def test_a_drawn_size_the_file_lacks_is_appended(world):
    world.file.write_text(
        json.dumps(
            {"seg": "RecA", "f": 1, "a": "ball", "p": [1.0, 2.0], "src": "human"}
        )
        + "\n"
    )
    world.set("s", [answer(1, d_px=11.0, size_source="human")])
    assert world.run("--all", "--write") == 0
    assert world.receipt("s")["upgraded"] == 1
    last = json.loads(world.file.read_text().splitlines()[-1])
    assert last["d_px"] == 11.0


@pytest.mark.parametrize(
    ("answers", "manifest", "why"),
    [
        ([answer(5)], {"clip": "F:\\Team\\game one\\trimmed-raw.mp4"}, "other"),
        ([answer(5)], {"clip": "D:\\elsewhere\\x.mp4"}, "cannot tell its game"),
        ([answer(5, source=None)], {}, "no source"),
        ([answer(5, submitted_at=None)], {}, "submitted_at"),
        ([answer(5000)], {}, "outside"),
    ],
)
def test_refused_sets(world, capsys, answers, manifest, why):
    world.set("s", answers, **manifest)
    assert world.run("--all", "--write") == 3
    out = capsys.readouterr().out
    assert "REFUSED s" in out and why in out
    assert not world.file.exists()


def test_rows_of_the_set_at_other_frames_refuse_it(world, capsys):
    world.file.write_text(
        json.dumps(
            {
                "seg": "RecA",
                "f": 6,
                "a": "ball",
                "p": [1.0, 2.0],
                "src": "human",
                "set": "s",
            }
        )
        + "\n"
    )
    world.set("s", [answer(5)])
    assert world.run("--all", "--write") == 3
    assert "does not map to" in capsys.readouterr().out


def test_a_banned_set_is_never_written(world, capsys, monkeypatch):
    banned = world.far.parent / "never.json"
    entry = {"date": "2026-01-01", "reason": "wrong"}
    banned.write_text(json.dumps({"sets": {"bad": entry}, "rows": []}))
    monkeypatch.setattr(mls, "NEVER_MERGE", banned)
    world.set("bad", [answer(1)])
    assert world.run("--all", "--write") == 0
    assert world.run("--set", "bad", "--write") == 3
    assert world.run("--status") == 0
    assert capsys.readouterr().out.count("NEVER MERGED bad (2026-01-01): wrong") == 3
    assert not world.file.exists()
    assert not (world.far / "bad" / "MERGED.json").exists()


def test_the_committed_list_gives_every_set_a_date_and_reason():
    holds = mls.never_merged()
    assert "heat_0615_masked_near" in holds["sets"]
    assert all(v["date"] and v["reason"] for v in holds["sets"].values())
    assert all(e["date"] and e["reason"] and e["f"] for e in holds["rows"])


def test_status_lists_unmerged_and_changed_sets(world, capsys):
    world.set("done", [answer(1)])
    world.set("changed", [answer(2)])
    assert world.run("--all", "--write") == 0
    world.set("changed", [answer(2), answer(3)])
    world.set("new", [answer(4)])
    capsys.readouterr()
    assert world.run("--status") == 0
    out = capsys.readouterr().out
    assert "changed: answers changed" in out and "new: no receipt" in out
    assert "done:" not in out


def _segment_set_and_copy(world, copy_frame, **manifest):
    """An original numbered per segment (RecB) and a copy of its answer in another set."""
    original = answer(8)
    world.set("seg_b", [original], clip="F:\\Team\\game one\\RecB.mp4")
    world.set(
        "combined",
        [{**original, "frame_idx": copy_frame, "copied_from": "seg_b"}],
        **manifest,
    )


def test_a_copy_is_placed_by_the_originals_numbering(world):
    # segment-local frame 8 read on the game axis would be RecA f=8
    _segment_set_and_copy(world, 8)
    assert world.run("--set", "combined", "--write") == 0
    [row] = [json.loads(x) for x in world.file.read_text().splitlines()[1:]]
    assert (row["seg"], row["f"], row["copied_from"]) == ("RecB", 8, "seg_b")


def test_a_copy_from_another_games_set_is_refused(world, capsys):
    other = world.game.parent / "game two"
    other.mkdir()
    (other / "game.json").write_text(json.dumps({"segments": SEGMENTS}))
    world.registry.write_text(
        json.dumps(
            [
                {"game_id": "g1", "path": str(world.game)},
                {"game_id": "g2", "path": str(other)},
            ]
        )
    )
    original = answer(9, action="not_visible")
    world.set("away", [original], clip="F:\\Team\\game two\\combined.mp4")
    world.set("home", [{**original, "copied_from": "away"}, answer(1)])
    assert world.run("--set", "home", "--write") == 3
    assert "another game" in capsys.readouterr().out
    assert load_human_labels(world.file, OFFSETS) == ({1: (1.0, 2.0)}, set())
    assert world.receipt("home")["refused_copies"][0]["copied_from"] == "away"


@pytest.mark.parametrize(
    "original",
    [None, answer(8, x=50.0)],  # no such set; the set says something else
)
def test_a_copy_without_a_verifiable_original_is_refused(world, original):
    if original:
        world.set("src", [original])
    world.set("s", [{**answer(8), "copied_from": "src"}])
    assert world.run("--set", "s", "--write") == 3
    assert not world.file.exists()


def test_hand_made_positions_sizes_and_look_alikes_are_stored(world):
    world.set(
        "s",
        [
            answer(1, action="obscured", d_px=9.0, size_source="human")
            | {"x": 4.0, "y": 5.0},
            answer(2, action="not_visible", distractors=[[7.0, 8.0]]),
        ],
    )
    assert world.run("--all", "--write") == 0
    hidden, gone = [json.loads(x) for x in world.file.read_text().splitlines()[1:]]
    assert (hidden["p"], hidden["d_px"]) == ([4.0, 5.0], 9.0)
    assert gone["distractors"] == [[7.0, 8.0]]
    assert load_human_labels(world.file, OFFSETS) == ({}, {2})


def test_a_drawn_size_upgrades_an_unsized_diameter_and_keeps_the_rows_history(world):
    old = {"seg": "RecA", "f": 1, "a": "ball", "p": [1.0, 2.0], "src": "human"}
    old |= {"d_px": 11.0, "frame_fix": {"offset": -1}, "set": "first", "ts": "t0"}
    world.file.write_text(json.dumps(old) + "\n")
    world.set("s", [answer(1, d_px=11.0, size_source="human")])
    assert world.run("--all", "--write") == 0
    last = json.loads(world.file.read_text().splitlines()[-1])
    assert last == old | {"size_source": "human", "added_by": "s"}
    assert world.run("--all", "--write") == 0
    assert world.receipt("s")["upgraded"] == 0


def test_answers_that_change_after_the_read_stop_the_write(world):
    world.set("s", [answer(1)])
    inputs: dict = {}
    registry = json.loads(world.registry.read_text())
    sets, games, _ = mls.plan([world.far / "s"], registry, inputs)
    world.set("s", [answer(1), answer(2)])
    with pytest.raises(SystemExit, match="changed since"):
        mls.write(sets, games, world.backups, inputs)
    assert not world.file.exists()
    assert not (world.far / "s" / "MERGED.json").exists()


def test_a_held_frame_is_printed_and_not_written(world, capsys, monkeypatch):
    held = world.far.parent / "holds.json"
    entry = {"game_id": "g1", "seg": "RecA", "f": [1], "date": "d", "reason": "doubt"}
    held.write_text(json.dumps({"sets": {}, "rows": [entry]}))
    monkeypatch.setattr(mls, "NEVER_MERGE", held)
    world.set("s", [answer(1), answer(2)])
    assert world.run("--all", "--write") == 0
    assert "HELD 1 frame(s) of g1 RecA f=[1] (d): doubt" in capsys.readouterr().out
    assert set(load_human_labels(world.file, OFFSETS)[0]) == {2}
    assert world.receipt("s")["held_rows"] == [{"seg": "RecA", "f": 1}]


def test_a_copy_brings_the_originals_payload(world):
    original = answer(9, size_source="human", d_px=7.0)
    original["distractors"] = [[3.0, 4.0]]
    world.set("first", [original])
    stripped = {
        k: v for k, v in original.items() if k not in ("size_source", "distractors")
    }
    world.set("second", [{**stripped, "copied_from": "first"}])
    assert world.run("--set", "second", "--write") == 0
    [row] = [json.loads(x) for x in world.file.read_text().splitlines()[1:]]
    assert (row["set"], row["d_px"], row["distractors"]) == (
        "second",
        7.0,
        [[3.0, 4.0]],
    )


def test_a_write_that_fails_does_not_look_like_one_with_leftovers(world, monkeypatch):
    world.set("s", [answer(1)])
    monkeypatch.setattr(mls, "changed_inputs", lambda inputs: ["x"])
    with pytest.raises(SystemExit) as stop:
        world.run("--all", "--write")
    assert stop.value.code != mls.WRITTEN_WITH_LEFTOVERS
