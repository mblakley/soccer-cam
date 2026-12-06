"""Excluded training targets (DECISIONS 2026-12-05, EXP-PROV-1): builders hard-fail on them."""

import json

import pytest

from training.data_prep import reference_label_dataset as dd


def _first():
    rows, match_px = dd.load_excluded_targets()
    return rows[0], match_px


def test_committed_list_holds_the_22_untraceable_targets():
    rows, match_px = dd.load_excluded_targets()
    assert len(rows) == 22
    assert match_px == 1.0
    keys = {(r["game_id"], r["seg"], r["f"]) for r in rows}
    assert len(keys) == 22
    assert {r["set"].rsplit("__", 1)[1] for r in rows} <= {"diverge", "disagree"}
    for r in rows:
        assert r["set"].startswith(r["game_id"] + "__")


def test_excluded_target_hard_fails():
    r, _ = _first()
    offs = {r["seg"]: 1000}
    with pytest.raises(dd.ExcludedTargetError) as e:
        dd.assert_no_excluded_targets(
            r["game_id"], offs, {1000 + r["f"]: (r["x"] + 0.5, r["y"])}, where="t"
        )
    assert e.value.code != 0
    assert r["seg"] in str(e.value)


def test_other_point_other_frame_other_game_pass():
    r, match_px = _first()
    offs = {r["seg"]: 0}
    g = r["f"]
    far = (r["x"] + match_px + 5, r["y"])
    dd.assert_no_excluded_targets(r["game_id"], offs, {g: far}, where="t")
    dd.assert_no_excluded_targets(
        r["game_id"], offs, {g + 1: (r["x"], r["y"])}, where="t"
    )
    dd.assert_no_excluded_targets("other_game", offs, {g: (r["x"], r["y"])}, where="t")
    dd.assert_no_excluded_targets(r["game_id"], {}, {g: (r["x"], r["y"])}, where="t")


def test_builder_refuses_an_excluded_human_label(tmp_path):
    r, _ = _first()
    dets = tmp_path / "dets.jsonl"
    dets.write_text("")
    labels = tmp_path / "ball_labels.jsonl"
    row = {
        "seg": r["seg"],
        "f": r["f"],
        "a": "ball",
        "p": [r["x"], r["y"]],
        "src": "human",
    }
    labels.write_text(json.dumps(row) + "\n")
    cfg = {
        "game_id": r["game_id"],
        "video": str(tmp_path / "v.mp4"),
        "segments": [{"seg": r["seg"], "global_offset": 0}],
        "polygon": [[0, 0], [10, 0], [10, 10], [0, 10]],
        "detections": str(dets),
        "human_labels": str(labels),
        "human_src": "human",
    }
    with pytest.raises(dd.ExcludedTargetError):
        dd.build_reference_label_games([cfg], report=False, direct=True)
    # the same game with the label elsewhere on that frame builds
    row["p"] = [r["x"] + 50, r["y"]]
    labels.write_text(json.dumps(row) + "\n")
    games = dd.build_reference_label_games([cfg], report=False, direct=True)
    assert games[0]["labels"] == {r["f"]: (r["x"] + 50, r["y"])}
