"""Windowed detector scoring around human-set rows (EXP-HYB-07)."""

import json
import sys

import numpy as np
import pytest

# the framer's L1 solves use scipy, which is in the training-only `ml` extra
pytest.importorskip("scipy")

from training.cli import b_arm_score as bas  # noqa: E402

W, H = 7680, 2160
# a real game's human-set outline (far side at the top)
POLY = [
    [184.6, 1198.8],
    [2534.0, 1378.3],
    [3726.2, 1360.4],
    [5361.6, 1318.7],
    [7452.4, 1235.1],
    [5804.9, 453.5],
    [4427.1, 244.6],
    [3714.2, 202.9],
    [3252.9, 226.7],
    [2318.4, 322.2],
]


def _rows_doc(frames, ball_at, decoy=None, game="g"):
    balls = []
    for f in frames:
        r = np.zeros((12, 5), np.float32)
        x, y = ball_at(f)
        r[0] = (x / W, y / H, 0.6, 12 / H, 0)
        if decoy is not None:
            r[1] = (decoy[0] / W, decoy[1] / H, 0.4, 12 / H, 0)
        balls.append(r.tolist())
    return {
        "game": game,
        "width": W,
        "height": H,
        "polygon_px": POLY,
        "frames": list(frames),
        "balls": balls,
        "player_boxes": [[] for _ in frames],
    }


def _windows(targets, fps=20.0, stride=4, k=10):
    frames = sorted({f for t in targets for f in bas.window(t["frame"], stride, k)})
    return {
        "game": "g",
        "fps": fps,
        "stride": stride,
        "k": k,
        "targets": targets,
        "frames": frames,
    }


def test_ball_found_and_tracked_decoy_counted():
    t = {"frame": 1000, "xy": [3700.0, 800.0], "kind": "human", "set": "hard"}
    win = _windows([t])
    doc = _rows_doc(
        win["frames"], lambda f: (3700 + (f - 1000) * 2.0, 800.0), decoy=(6000, 900)
    )
    res = bas.score_detector(doc, win, subset={1000})
    r = res["targets"][0]
    assert (
        r["det"]
        and r["trk"]
        and r["top_is_ball"]
        and r["false_rows"] == 1
        and r["in_subset"]
    )
    assert (
        res["summary"]["human"]["trk"] == 1
        and res["summary"]["human_subset"]["rows"] == 1
    )


def test_ball_absent_at_target_is_not_found():
    t = {"frame": 1000, "xy": [3700.0, 800.0], "kind": "extra", "set": "flight"}
    win = _windows([t])
    doc = _rows_doc(win["frames"], lambda f: (5000.0, 1000.0))
    r = bas.score_detector(doc, win, subset=set())["targets"][0]
    assert not r["det"] and not r["trk"] and not r["top_is_ball"]


def test_missing_window_frames_stop_the_score():
    t = {"frame": 1000, "xy": [3700.0, 800.0], "kind": "human", "set": "hard"}
    win = _windows([t])
    doc = _rows_doc(win["frames"][1:], lambda f: (3700.0, 800.0))
    with pytest.raises(SystemExit):
        bas.score_detector(doc, win, subset=set())


def test_frames_lists_each_target_window_outside_the_excluded_range(
    tmp_path, monkeypatch
):
    game = {
        "game_id": "heat__2026.05.30_vs_Fairport_away",
        "segments": [
            {"seg": "a", "global_offset": 0},
            {"seg": "b", "global_offset": 5000},
        ],
    }
    labels = [
        {"_meta": 1},
        {
            "seg": "a",
            "f": 100,
            "a": "ball",
            "p": [10, 20],
            "set": "x__hard",
            "src": "human",
        },
        {
            "seg": "a",
            "f": 300,
            "a": "ball",
            "p": [10, 20],
            "set": "x__hard",
            "src": "human",
        },  # excluded
        {
            "seg": "b",
            "f": 7,
            "a": "ball",
            "p": [30, 40],
            "set": "x__near",
            "src": "human",
        },
        {"seg": "b", "f": 9, "a": "none", "set": "x__near", "src": "human"},
        {
            "seg": "b",
            "f": 50,
            "a": "ball",
            "p": [5, 5],
            "set": "x__near",
            "src": "human",
        },
        {
            "seg": "b",
            "f": 50,
            "a": "not_visible",
            "set": "x__near",
            "src": "human",
        },  # last wins
        {"seg": "b", "f": 60, "a": "ball", "p": [5, 5], "src": "model"},
    ]
    (tmp_path / "game.json").write_text(json.dumps(game))
    (tmp_path / "l.jsonl").write_text("\n".join(json.dumps(r) for r in labels))
    (tmp_path / "x.json").write_text(json.dumps([{"frame": 9001, "x": 1, "y": 2}]))
    argv = [
        "x",
        "frames",
        "--game-json",
        str(tmp_path / "game.json"),
        "--labels",
        str(tmp_path / "l.jsonl"),
        "--exclude",
        "200:400",
        "--extra",
        str(tmp_path / "x.json"),
        "--fps",
        "20",
        "--out",
        str(tmp_path / "w.json"),
        "--frames-out",
        str(tmp_path / "f.json"),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    bas.main()
    w = json.loads((tmp_path / "w.json").read_bytes())
    assert [t["frame"] for t in w["targets"]] == [100, 5007, 9001]
    assert [t["set"] for t in w["targets"]] == ["hard", "near", "extra"]
    assert w["k"] == 10
    frames = json.loads((tmp_path / "f.json").read_bytes())
    assert (
        100 in frames
        and 60 in frames
        and 140 in frames
        and 5007 in frames
        and 300 not in frames
    )


def _frames_argv(tmp_path, game_id):
    (tmp_path / "game.json").write_text(
        json.dumps({"game_id": game_id, "segments": [{"seg": "a", "global_offset": 0}]})
    )
    (tmp_path / "l.jsonl").write_text(
        json.dumps({"seg": "a", "f": 100, "a": "ball", "p": [1, 2], "set": "x__hard"})
    )
    return [
        "x",
        "frames",
        "--game-json",
        str(tmp_path / "game.json"),
        "--labels",
        str(tmp_path / "l.jsonl"),
        "--fps",
        "20",
        "--out",
        str(tmp_path / "w.json"),
        "--frames-out",
        str(tmp_path / "f.json"),
    ]


def test_frozen_validation_and_holdout_games_are_refused(tmp_path, monkeypatch):
    for gid in (
        "heat__2026.06.08_vs_Hilton_Heat_Flaitz_away",
        "heat__2026.06.01_vs_Pittsford_Mustangs_away",
        "heat__2026.06.15_vs_Irondequoit_away",
        "heat__2026.07.06_vs_Chili_Vortex_away",  # in no exclusion list: still refused
    ):
        monkeypatch.setattr(sys, "argv", _frames_argv(tmp_path, gid))
        with pytest.raises(SystemExit, match="never scored"):
            bas.main()


def test_detectors_must_share_person_boxes_and_game_file(tmp_path, monkeypatch):
    t = {"frame": 1000, "xy": [3700.0, 800.0], "kind": "human", "set": "hard"}
    win = {**_windows([t]), "game_json_sha256": "g1"}
    (tmp_path / "w.json").write_text(json.dumps(win))

    def doc(**kw):
        d = _rows_doc(win["frames"], lambda f: (3700.0, 800.0))
        d.update(game_json_sha256="g1", person_sha256="p", video_rotation=0)
        d.update(kw)
        return d

    other = doc()
    other["player_boxes"] = [[[0.1, 0.1, 0.2, 0.3]]] + other["player_boxes"][1:]
    cases = [
        (doc(), None),
        (other, "player_boxes"),
        (doc(person_sha256="q"), "person_sha256"),
        (doc(game_json_sha256="g2"), "another game.json"),
    ]
    for second, needle in cases:
        (tmp_path / "a.json").write_text(json.dumps(doc()))
        (tmp_path / "b.json").write_text(json.dumps(second))
        argv = [
            "x",
            "score",
            "--windows",
            str(tmp_path / "w.json"),
            "--rows",
            f"A={tmp_path / 'a.json'}",
            f"B={tmp_path / 'b.json'}",
            "--out",
            str(tmp_path / "s.json"),
        ]
        monkeypatch.setattr(sys, "argv", argv)
        if needle is None:
            bas.main()
            assert set(json.loads((tmp_path / "s.json").read_bytes())["detectors"]) == {
                "A",
                "B",
            }
        else:
            with pytest.raises(SystemExit, match=needle):
                bas.main()


def test_row_chunks_merge_and_must_agree():
    t = {"frame": 1000, "xy": [3700.0, 800.0], "kind": "human", "set": "hard"}
    win = _windows([t])
    whole = _rows_doc(win["frames"], lambda f: (3700.0, 800.0))
    whole.update(
        game_json_sha256="g1", person_sha256="p", video_rotation=0, b_sha256="b"
    )
    half = len(win["frames"]) // 2
    a = {**whole, **{k: whole[k][:half] for k in ("frames", "balls", "player_boxes")}}
    b = {**whole, **{k: whole[k][half:] for k in ("frames", "balls", "player_boxes")}}
    merged = bas.merge_rows([a, b])
    assert merged["frames"] == whole["frames"] and merged["balls"] == whole["balls"]
    assert bas.score_detector(merged, win, set())["targets"][0]["det"]
    with pytest.raises(SystemExit, match="b_sha256"):
        bas.merge_rows([a, {**b, "b_sha256": "other"}])
    with pytest.raises(SystemExit, match="overlap"):
        bas.merge_rows([a, a])
