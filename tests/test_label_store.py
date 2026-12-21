"""The one reader and writer of ball labels (``training/docs/LABELS.md``)."""

import json

import pytest

from training.data_prep import game_sidecars
from training.data_prep.game_sidecars import (
    append_label_rows,
    label_verdicts,
    load_human_ball_sizes,
    load_human_labels,
    read_label_rows,
    read_set_answers,
    review_set_frame_basis,
)

OFFSETS = {"a": 0, "b": 1000}


def row(f, a="ball", seg="a", src="human", **more):
    out = {"seg": seg, "f": f, "a": a, **more}
    if src is not None:
        out["src"] = src
    if a == "ball":
        out.setdefault("p", [float(f), 1.0])
    return out


def game_file(tmp_path, rows):
    path = tmp_path / "ball_labels.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def test_only_human_rows_count_unless_another_source_is_named(tmp_path):
    path = game_file(tmp_path, [row(1), row(2, src="model"), row(3, src=None)])
    assert load_human_labels(path, OFFSETS)[0] == {1: (1.0, 1.0)}
    assert set(label_verdicts(path, sources=("model",))) == {("a", 2)}
    assert set(label_verdicts(path, sources=("human", "model"))) == {("a", 1), ("a", 2)}
    with pytest.raises(ValueError):
        label_verdicts(path, sources="human")


def test_the_last_row_of_a_frame_wins(tmp_path):
    path = game_file(
        tmp_path,
        [
            row(1),
            row(1, "not_visible"),
            row(2, "out_of_play"),
            row(2),
            row(3),
            row(3, "obscured"),
            row(4),
            row(4, "not_visible", src="model"),
        ],
    )
    balls, gone = load_human_labels(path, OFFSETS)
    assert balls == {2: (2.0, 1.0), 4: (4.0, 1.0)}
    assert gone == {1}


def test_a_later_verdict_removes_the_drawn_size(tmp_path):
    sized = {"d_px": 9.0, "size_source": "human"}
    path = game_file(
        tmp_path, [row(1, **sized), row(2, **sized), row(2, "not_visible")]
    )
    assert load_human_ball_sizes(path, OFFSETS) == {1: 9.0}


def test_active_play_ranges_filter(tmp_path):
    path = game_file(tmp_path, [row(1), row(5, seg="b"), row(9, "not_visible")])
    assert load_human_labels(path, OFFSETS, ranges=[(1000, 2000)]) == (
        {1005: (5.0, 1.0)},
        set(),
    )


def test_an_unfinished_last_line_is_skipped_and_a_broken_middle_line_raises(tmp_path):
    path = tmp_path / "ball_labels.jsonl"
    path.write_text(json.dumps(row(1)) + '\n{"seg": "a", "f"')
    assert len(read_label_rows(path)) == 1
    path.write_text("{broken\n" + json.dumps(row(1)) + "\n")
    with pytest.raises(ValueError, match="line 1"):
        read_label_rows(path)


@pytest.mark.parametrize("src", [None, "", "  "])
def test_a_row_without_src_is_never_written(tmp_path, src):
    path = tmp_path / "ball_labels.jsonl"
    with pytest.raises(ValueError, match="without src"):
        append_label_rows(path, [row(1), row(2, src=src)], game_id="g")
    assert not path.exists()


def test_appending_keeps_the_existing_bytes(tmp_path):
    path = tmp_path / "ball_labels.jsonl"
    append_label_rows(path, [row(1)], game_id="g")
    first = path.read_bytes()
    assert first.startswith(b'{"_meta"')
    append_label_rows(path, [row(2)], game_id="g")
    assert path.read_bytes().startswith(first)
    assert [r["f"] for r in read_label_rows(path)] == [1, 2]
    path.write_bytes(path.read_bytes() + b'{"seg"')
    with pytest.raises(ValueError, match="unfinished"):
        append_label_rows(path, [row(3)], game_id="g")


def test_set_answers_are_human_only_by_default(tmp_path):
    path = tmp_path / "labels.json"
    path.write_text(
        json.dumps(
            [
                {"frame_idx": 1, "source": "human"},
                {"frame_idx": 2, "source": "model"},
                {"frame_idx": 3},
            ]
        )
    )
    assert [a["frame_idx"] for a in read_set_answers(path)] == [1]
    assert len(read_set_answers(path, sources=None)) == 3


def test_a_stated_game_axis_beats_a_segment_named_as_the_clip():
    manifest = {"clip": "RecB", "frame_basis": "game.json segments global_offset + f"}
    assert review_set_frame_basis(manifest, [{"seg": "RecB"}]) == "game"


def test_a_stamped_unsourced_answer_counts_only_for_a_proven_set(tmp_path):
    answers = [
        {"frame_idx": 1, "submitted_at": "2026-06-15T18:30:00+00:00"},
        {"frame_idx": 2},  # no stamp: not saved through the server
        {"frame_idx": 3, "submitted_at": "2026-07-01T00:00:00+00:00"},  # too late
        {
            "frame_idx": 4,
            "source": "model",
            "submitted_at": "2026-06-15T18:30:00+00:00",
        },
    ]
    for name in ("irondequoit", "another_set"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "labels.json").write_text(json.dumps(answers))
    proven = read_set_answers(tmp_path / "irondequoit" / "labels.json")
    assert [a["frame_idx"] for a in proven] == [1]
    assert read_set_answers(tmp_path / "another_set" / "labels.json") == []


def test_machine_pre_seeds_stay_excluded(tmp_path):
    path = tmp_path / "irondequoit" / "labels.json"
    path.parent.mkdir()
    path.write_text(
        json.dumps(
            [{"frame_idx": 1, "source": "model"}, {"frame_idx": 2, "source": ""}]
        )
    )
    assert read_set_answers(path) == []


def test_known_wrong_rows_are_left_out_unless_asked_for(tmp_path, monkeypatch):
    listed = tmp_path / "wrong.json"
    wrong = {"game_id": "g", "seg": "RecA", "f": 1, "ts": "t2", "a": "ball"}
    listed.write_text(json.dumps({"copies": {"rows": [wrong]}}))
    monkeypatch.setattr(game_sidecars, "KNOWN_WRONG", listed)
    path = tmp_path / "ball_labels.jsonl"
    base = {"seg": "RecA", "f": 1, "a": "ball", "src": "human"}
    earlier, bad = (
        base | {"p": [1.0, 1.0], "ts": "t1"},
        base | {"p": [9.0, 9.0], "ts": "t2"},
    )
    path.write_text("".join(json.dumps(r) + "\n" for r in (earlier, bad)))
    at = ("RecA", 1)
    assert label_verdicts(path)[at]["ts"] == "t1"
    assert label_verdicts(path, include_known_wrong=("copies",))[at]["ts"] == "t2"
    with pytest.raises(ValueError, match="names"):
        label_verdicts(path, include_known_wrong=("typo",))
    path.write_text(json.dumps(bad | {"label_fix": {"on": "d"}}) + "\n")
    assert at in label_verdicts(path)


def test_the_committed_wrong_rows_are_named_dated_and_complete():
    for group in game_sidecars.known_wrong_rows().values():
        assert group["date"] and group["reason"]
        assert all({"game_id", "seg", "f", "ts", "a"} <= set(r) for r in group["rows"])
