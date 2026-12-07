"""Guards on the YOLOX experiment's inputs and outputs (EXP-BALL-81, REVIEW-CHECKLIST)."""

import hashlib
import io
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from training.cli import clean_label_proposals as clp
from training.cli import detr_arms as da

# imported before any test patches clean_label_proposals.in_play_ranges: render_gate binds that
# name when first imported (tile_policy_sim imports it lazily), so a first import inside such a
# test kept the fake for every later test in the process
from training.cli import render_gate as _render_gate  # noqa: F401
from training.cli import tile_policy_sim as tps
from training.data_prep import label_sets as dd

# the real functions, taken before conftest's autouse mock_file_system patches them
_REAL_MAKEDIRS, _REAL_EXISTS = os.makedirs, os.path.exists

GAMES = ["heat__2026.05.07_vs_Pittsford_Mustangs_away_18.28"]
VAL = ["flash__2026.05.09_vs_Cleveland_Force_SC_White_home"]


def _applied():
    ex = dd.TargetExclusions()
    ex.start_game({})  # a build that loaded no listed game
    ex.finish_game()
    return da._exclusion_record(ex)


def _tiles(tmp_path, record=None, holdout=da.GATE_GAMES, image_game=None):
    m = {
        "tile": da.TILE,
        "args": {"games": GAMES, "val": VAL, "holdout": list(holdout)},
        "excluded_targets": record or _applied(),
        "provenance": dd.CLEAN,
        "tile_lineage": da.TILE_LINEAGE,
        "held_out_games_sha256": dd.held_out_digest(),
        # one training game's linked file, with the record of the finished link run
        "label_sources_sha256": {GAMES[0]: {"detections": "d" * 64}},
        "link_records": {
            GAMES[0]: {
                "out_sha256": "d" * 64,
                "props_sha256": "p",
                "review_set_sha256": {"s": "x"},
            }
        },
        "annotations_sha256": {},
        "images_sha256": {},
    }
    for s, gid in (("train", GAMES[0]), ("valid", VAL[0])):
        (tmp_path / s).mkdir()
        (tmp_path / s / "a.jpg").write_bytes(b"jpeg")
        d = {
            "images": [{"id": 0, "file_name": "a.jpg", "game_id": image_game or gid}],
            "annotations": [{"image_id": 0, "bbox": [1, 1, 8, 8]}],
        }
        (tmp_path / s / "_annotations.coco.json").write_text(json.dumps(d))
        m["annotations_sha256"][s] = da._sha256(tmp_path / s / "_annotations.coco.json")
        m["images_sha256"][s] = da._images_digest(tmp_path, s, d["images"])
    (tmp_path / da.MANIFEST).write_text(json.dumps(m))
    return tmp_path


def test_current_exclusion_list_passes(tmp_path):
    m, data = da.verify_tile_manifest(_tiles(tmp_path))
    assert m["excluded_targets"]["n_targets"] == 42
    assert set(data) == {"train", "valid"}


def test_missing_manifest_refused(tmp_path):
    with pytest.raises(SystemExit, match="no build_manifest"):
        da.verify_tile_manifest(tmp_path)


def test_stale_exclusion_list_refused(tmp_path):
    rec = _applied() | {"sha256": "0" * 64}
    with pytest.raises(SystemExit, match="Rebuild it"):
        da.verify_tile_manifest(_tiles(tmp_path, rec))


def test_unapplied_record_refused(tmp_path):
    # the list was loaded but no data went through it (code-review finding)
    with pytest.raises(SystemExit, match="no data went"):
        da.verify_tile_manifest(_tiles(tmp_path, _applied() | {"applied": False}))


def test_edited_annotations_refused(tmp_path):
    t = _tiles(tmp_path)
    (t / "train" / "_annotations.coco.json").write_text("{}")
    with pytest.raises(SystemExit, match="annotations changed"):
        da.verify_tile_manifest(t)


def test_replaced_image_refused(tmp_path):
    t = _tiles(tmp_path)
    (t / "train" / "a.jpg").write_bytes(b"other")
    with pytest.raises(SystemExit, match="images changed"):
        da.verify_tile_manifest(t)


def test_missing_split_refused(tmp_path):
    t = _tiles(tmp_path)
    m = json.loads((t / da.MANIFEST).read_text())
    del m["annotations_sha256"]["train"]
    (t / da.MANIFEST).write_text(json.dumps(m))
    with pytest.raises(SystemExit, match="exactly train and valid"):
        da.verify_tile_manifest(t)


def test_gate_game_image_refused(tmp_path):
    with pytest.raises(SystemExit, match="held-out game"):
        da.verify_tile_manifest(_tiles(tmp_path, image_game=da.GATE_GAMES[0]))


def test_gate_game_missing_from_holdout_refused(tmp_path):
    with pytest.raises(SystemExit, match="exactly once"):
        da.verify_tile_manifest(_tiles(tmp_path, holdout=da.GATE_GAMES[:2]))


@pytest.mark.parametrize(
    "games,holdout",
    [
        ([da.GATE_GAMES[1]], da.GATE_GAMES),
        ([], da.GATE_GAMES + (da.GATE_GAMES[0],)),
    ],
)
def test_gate_holdout_exact(games, holdout):
    with pytest.raises(SystemExit):
        da._check_gate_holdout(games, [], holdout)


def _loadable(monkeypatch):
    """Publication loads every weights file (require_loadable_weights); here any non-empty
    file stands for one tensor, since torch and safetensors are not in the dev env."""
    real = da.require_loadable_weights
    # the product loaders (rfdetr, transformers, yolox) are not in the dev env either
    monkeypatch.setattr(da, "require_product_loads", lambda a, run, cks: None)
    monkeypatch.setattr(
        da,
        "require_loadable_weights",
        lambda p: real(
            p, loader=lambda f: {"w": np.zeros(1)} if Path(f).read_bytes() else {}
        ),
    )


def _publish(run):
    """Publish ``run`` as ``train_on_unchanged_tiles`` does: its checkpoints' digests."""
    rec = {
        "out": str(run),
        "checkpoints": da.checkpoint_digests(run),
        "excluded_targets": _applied(),
        "held_out_games_sha256": dd.held_out_digest(),
    }
    (run / "published.json").write_text(json.dumps(rec))


def test_yolox_checkpoint_needs_completion_record(tmp_path):
    w = tmp_path / "best.pth"
    w.write_bytes(b"weights")
    _publish(tmp_path)  # only a published run's checkpoints load
    with pytest.raises(SystemExit, match="no train_log"):
        clp.yolox_checkpoint(str(w))
    log = {"complete": True, "best_sha256": "0" * 64, "partial": False}
    (tmp_path / "train_log.json").write_text(json.dumps(log))
    with pytest.raises(SystemExit, match="not the checkpoint"):
        clp.yolox_checkpoint(str(w))
    log["best_sha256"] = da._sha256(w)
    (tmp_path / "train_log.json").write_text(json.dumps(log))
    assert clp.yolox_checkpoint(str(w))[1] == log["best_sha256"]


def test_partial_checkpoint_refused_unless_allowed(tmp_path):
    w = tmp_path / "best.pth"
    w.write_bytes(b"weights")
    _publish(tmp_path)  # only a published run's checkpoints load
    log = {"complete": True, "best_sha256": da._sha256(w), "partial": True}
    (tmp_path / "train_log.json").write_text(json.dumps(log))
    with pytest.raises(SystemExit, match="partial"):
        clp.yolox_checkpoint(str(w))
    assert clp.yolox_checkpoint(str(w), allow_partial=True)[2] is True
    del log["partial"]
    (tmp_path / "train_log.json").write_text(json.dumps(log))
    with pytest.raises(SystemExit, match="whether it is partial"):
        clp.yolox_checkpoint(str(w), allow_partial=True)


def test_unfinished_proposals_get_no_completion_record(tmp_path):
    out = tmp_path / "p.jsonl"
    out.write_text(json.dumps({"_frame": 10, "n": 0}) + "\n")
    meta = tmp_path / "p.jsonl.meta.json"
    with pytest.raises(SystemExit, match="missing 1"):
        clp._finish_proposals(out, meta, {"complete": False}, [10, 14], {"s": 0})
    assert not meta.exists()
    clp._finish_proposals(out, meta, {"complete": False}, [10], {"s": 0})
    assert json.loads(meta.read_text())["complete"] is True


def test_props_frame_cut_off_mid_write_is_not_detected(tmp_path):
    p = tmp_path / "p.jsonl"
    rows = [
        {"seg": "s", "f": 0, "x": 1, "y": 2, "conf": 0.9},
        {"_frame": 100, "n": 1},
        {"seg": "s", "f": 4, "x": 1, "y": 2, "conf": 0.9},  # frame 104: no marker
    ]
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out, _ = tps.load_source(f"props:{p}", {"s": 100})
    assert set(out) == {100}


def test_replay_refuses_existing_out(tmp_path, monkeypatch):
    old = tmp_path / "grid.jsonl"
    old.write_text("{}\n")
    argv = ["x", "--game-dir", "g", "--cands", "props:c", "--out", str(old)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match="exist"):
        tps.main()


def test_replay_refuses_proposal_flags_without_modes(monkeypatch):
    monkeypatch.setattr(
        sys, "argv", ["x", "--game-dir", "g", "--cands", "props:c", "--lr-cost", "16"]
    )
    with pytest.raises(SystemExit, match="need --lr-modes"):
        tps.main()


def test_truth_can_be_human_rows_only():
    rows = [
        {"seg": "s", "f": 1, "a": "ball", "p": [5, 5], "src": "human"},
        {"seg": "s", "f": 2, "a": "ball", "p": [6, 6], "src": "autocam"},
    ]
    text = io.StringIO("".join(json.dumps(r) + "\n" for r in rows))
    balls, _ = dd.load_human_labels(text, {"s": 0}, src="human")
    assert balls == {1: (5.0, 5.0)}


def _dump(path, lines):
    path.write_text("".join(ln + chr(10) for ln in lines), encoding="utf-8")


def test_resume_survives_final_line_cut_mid_json(tmp_path):
    out = tmp_path / "p.jsonl"
    row = json.dumps({"seg": "s", "f": 0, "x": 1, "y": 2, "conf": 0.9})
    _dump(out, [row, json.dumps({"_frame": 7, "n": 1}), row, '{"seg": "s", "f'])
    assert clp._resume_whole_frames(out) == {7}
    assert out.read_text(encoding="utf-8").count(chr(10)) == 2


def test_resume_refuses_corrupt_line_among_finished_frames(tmp_path):
    out = tmp_path / "p.jsonl"
    _dump(out, ["{bad", json.dumps({"_frame": 7, "n": 0})])
    with pytest.raises(SystemExit, match="unreadable"):
        clp._resume_whole_frames(out)


def test_resume_key_ignores_completion_fields():
    m = {"labeler": "yolox", "args": {"tile": 560}, "complete": False}
    done = m | {"complete": True, "jsonl_sha256": "ab"}
    assert clp._resume_key(m) == clp._resume_key(done)
    assert clp._resume_key(m) != clp._resume_key(m | {"labeler": "rfdetr"})


def test_budget_recall_penalises_firing_everywhere():
    pos = [0.9, 0.8, 0.7, 0.2]
    quiet_neg = [0.05] * 17 + [0.3, 0.5, 0.95]  # 2 of 20 may fire: t just above 0.3
    loud_neg = [0.99] * 20  # fires on every negative tile
    rec_q, t_q = da.val_recall_at_budget(pos, quiet_neg)
    rec_l, t_l = da.val_recall_at_budget(pos, loud_neg)
    assert 0.3 < t_q < 0.5 and rec_q == 0.75
    assert t_l > 0.99 and rec_l == 0.0


def test_budget_recall_needs_negatives():
    with pytest.raises(SystemExit, match="no negative"):
        da.val_recall_at_budget([0.9], [])


def test_replay_refuses_stale_completion_record(tmp_path, monkeypatch):
    out = tmp_path / "grid.jsonl"
    (tmp_path / "grid.jsonl.complete.json").write_text("{}")
    argv = ["x", "--game-dir", "g", "--cands", "props:c", "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match="exist"):
        tps.main()


def test_replay_lowres_needs_expected_checkpoint(monkeypatch):
    argv = ["x", "--game-dir", "g", "--cands", "props:c", "--lowres", "props:l"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match="expect-lowres-weights-sha"):
        tps.main()


def test_fresh_dump_can_be_resumed():
    # a fresh run's record (no legacy_resumed key), as written to <out>.meta.json
    fresh = {"labeler": "yolox", "args": {"tile": 560}, "complete": False}
    assert clp.resume_matches(fresh, dict(fresh))
    assert clp.resume_matches(fresh | {"complete": True, "jsonl_sha256": "ab"}, fresh)
    legacy = fresh | {"legacy_resumed": True, "producer": None}
    assert clp.resume_matches(legacy, fresh | {"producer": None})
    assert not clp.resume_matches(fresh, fresh | {"labeler": "rfdetr"})
    assert not clp.resume_matches(fresh, fresh | {"args": {"tile": 640}})


def _rows(*objs):
    return "".join(json.dumps(o) + chr(10) for o in objs).encode()


ROW = {"seg": "s", "f": 4, "x": 1, "y": 2, "conf": 0.9}


@pytest.mark.parametrize(
    "blob,match",
    [
        (_rows({"_frame": 104, "n": 0}, {"_frame": 104, "n": 0}), "marked twice"),
        (_rows(ROW, {"_frame": 104, "n": 0}), "says 0 rows, 1 precede"),
        (_rows(ROW, {"_frame": 108, "n": 1}), "another frame"),
        (_rows({"_frame": 104, "n": 0}, ROW), "trailing"),
        (_rows(ROW | {"seg": "z"}, {"_frame": 104, "n": 1}), "not in this game"),
        (_rows({"_frame": 104, "n": 0}, {"_frame": 108, "n": 0}), "extra 1"),
    ],
)
def test_proposal_rows_must_be_exact(blob, match):
    with pytest.raises(SystemExit, match=match):
        clp.check_proposal_rows(blob, [104], {"s": 100})


def test_proposal_rows_exact_pass():
    clp.check_proposal_rows(_rows(ROW, {"_frame": 104, "n": 1}), [104], {"s": 100})


@pytest.mark.parametrize(
    "extra,match",
    [
        (["--lowres", "props:l", "--expect-lowres-weights-sha", "ab"], "expect-grid"),
        (["--expect-grid", "4"], "expect-cands-sha"),
        (
            ["--expect-grid", "4", "--expect-cands-sha", "a", "--range", "1", "2"],
            "no --range",
        ),
        (["--lr-modes", "every_frame"], "explicit --lr-cost"),
        (["--inframe-policies", "p.jsonl"], "--selector"),
    ],
)
def test_replay_decision_flags_refused(monkeypatch, extra, match):
    monkeypatch.setattr(
        sys, "argv", ["x", "--game-dir", "g", "--cands", "props:c", *extra]
    )
    with pytest.raises(SystemExit, match=match):
        tps.main()


def test_grid_check_det_source_must_cover_the_declared_grid(monkeypatch):
    a = type("A", (), {"expect_grid": 4, "ko_guard_s": 1.0, "grid_anchor": "kickoff"})()
    gj = {"game_id": "g", "segments": [
        {"seg": "s0", "global_offset": 0, "frames": 200},
        {"seg": "s1", "global_offset": 200, "frames": 200}]}  # fmt: skip
    halves = [(120, 140), (320, 340)]
    monkeypatch.setattr(clp, "in_play_ranges", lambda g, k: halves)
    grid = clp.active_grid(gj, 4, 1.0)
    assert grid[:2] == [120, 124] and grid[-1] == 340
    good = {"x": {"offset": 0, "n_frames": 200, "stride": 4},
            "y": {"offset": 200, "n_frames": 200, "stride": 4}}  # fmt: skip
    monkeypatch.setattr(tps, "DET_META", dict(good))
    spec = "det:x@0,y@200"
    raw = {f: [] for f in [0, 4, *grid]}  # warm-up frames are dropped
    assert set(tps.grid_check(spec, raw, gj, {"s0": 0}, a)) == set(grid)
    with pytest.raises(SystemExit, match="missing 1"):
        tps.grid_check(spec, {f: [] for f in grid[1:]}, gj, {"s0": 0}, a)
    tps.INPUT_SHA256.update(x="aa", y="cc")
    with pytest.raises(SystemExit, match="not the expected"):
        tps.grid_check(spec, raw, gj, {"s0": 0}, a, "bb,cc")
    del tps.INPUT_SHA256["x"], tps.INPUT_SHA256["y"]
    # a part at the wrong offset, or decoded short, or at another stride, is refused
    for bad in ({"offset": 4}, {"n_frames": 199}, {"stride": 2}):
        monkeypatch.setattr(tps, "DET_META", {"x": good["x"] | bad, "y": good["y"]})
        with pytest.raises(SystemExit, match="half 1's clip"):
            tps.grid_check(spec, raw, gj, {"s0": 0}, a)


def test_proposal_rows_outside_their_segment_are_refused():
    rows = [{"seg": "s0", "f": 200, "x": 1, "y": 1, "conf": 0.5}]  # = s1's frame 0
    blob = (chr(10).join(json.dumps(r) for r in rows) + chr(10)
            + json.dumps({"_frame": 200, "n": 1}) + chr(10)).encode()  # fmt: skip
    offs = {"s0": 0, "s1": 200}
    clp.check_proposal_rows(blob, [200], offs)  # no lengths: the old behaviour
    with pytest.raises(SystemExit, match="outside segment"):
        clp.check_proposal_rows(blob, [200], offs, {"s0": 200, "s1": 200})


def test_tie_break_is_the_setting_not_the_results():
    full = _grid_row("full", 90, 95)
    # same cost; a sorts first by setting, though its measured counts sort later
    a_ = _grid_row("tracked", 90, 95, iris=0.5, conf=0.1, all_x=9)
    b_ = _grid_row("tracked", 90, 95, iris=0.5, conf=0.2, all_x=1)
    _, ok = tps.tracker_qualifying([full, b_, a_], 10)
    assert ok == [a_, b_]


def _grid_row(policy, h10, h15, n=100, far=(80, 90, 100), iris=1.0, **kw):
    r = {"game": "g", "policy": policy, "iris_s_raw": iris, "tiles_raw": iris}
    r |= {"all_track_h10": h10, "all_track_h15": h15, "all_track_n": n}
    r |= {"far_track_h10": far[0], "far_track_h15": far[1], "far_track_n": far[2]}
    return r | kw


def test_tracker_step_uses_integer_counts_inclusive():
    full = _grid_row("full", 90, 95)
    at = _grid_row("tracked", 87, 92, far=(77, 87, 100), iris=0.5, conf=0.1)  # 3 pts
    below = _grid_row("tracked", 86, 92, iris=0.2, conf=0.2)  # 4 pts down on R10
    f, ok = tps.tracker_qualifying([full, below, at, dict(full)], 10)
    assert f == full and ok == [at]
    with pytest.raises(SystemExit, match="empty band"):
        tps.tracker_qualifying([full, _grid_row("tracked", 0, 0, n=0)], 10)
    with pytest.raises(SystemExit, match="full-frame rows"):
        tps.tracker_qualifying([full, _grid_row("full", 1, 1)], 10)


def test_policy_rows_need_a_finished_run_of_this_game(tmp_path):
    import hashlib

    p = tmp_path / "grid.jsonl"
    p.write_text(json.dumps({"game": "g", "policy": "full"}) + chr(10))
    with pytest.raises(FileNotFoundError):
        tps.read_policy_rows([str(p)], "g")
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    (tmp_path / "grid.jsonl.complete.json").write_text(
        json.dumps({"complete": True, "out_sha256": sha, "schema": tps.SCHEMA})
    )
    assert len(tps.read_policy_rows([str(p)], "g")) == 1
    with pytest.raises(SystemExit, match="not g2"):
        tps.read_policy_rows([str(p)], "g2")
    p.write_text(p.read_text() + chr(10))
    with pytest.raises(SystemExit, match="not a finished"):
        tps.read_policy_rows([str(p)], "g")


def test_every_frame_proposal_pass_is_paid_on_full_sweeps():
    import numpy as np

    from video_grouper.inference.world_geometry import build_field_geometry

    poly = np.asarray([[400, 600], [3600, 600], [4400, 1700], [-400, 1700]], float)
    geom = build_field_geometry(poly)
    tiles = tps.Tiles(poly, 4096, 1800, geom)
    pol = {
        "conf": 0.25, "r0": 3, "v": 10, "t_sweep": 1, "p_sweep": 5, "backoff": 2,
        "k": 1, "switch_margin": 0, "lr_mode": "every_frame", "lr_P": 3,
        "lr_conf": 0.1, "lr_pfull": 10.0, "lr_cost": 16, "lr_propose_only": True,
    }  # fmt: skip
    ef = [0, 4, 8, 1000, 1004]  # 1000: after a gap, a full sweep again
    cost = tps.run_policy(
        ef, {f: [] for f in ef}, {}, tiles, geom, 19.47, pol=pol, route=None, lowres={}
    )[1]
    assert list(cost) == [tiles.n + 16, 16, 16, tiles.n + 16, 16]


def _pins(t, **kw):
    m = json.loads((t / da.MANIFEST).read_text())
    return {
        "train_sha": m["annotations_sha256"]["train"],
        "valid_sha": m["annotations_sha256"]["valid"],
        "train_games": GAMES,
        "val_games": VAL,
    } | kw


def test_pinned_shas_and_exact_game_sets(tmp_path):
    t = _tiles(tmp_path)
    images: dict = {}
    da.verify_tile_manifest(t, _pins(t), images)
    assert images["train"] == {"a.jpg": b"jpeg"}  # the bytes hashed, kept for training
    with pytest.raises(SystemExit, match="not the pinned"):
        da.verify_tile_manifest(t, _pins(t, valid_sha="0" * 64))
    with pytest.raises(SystemExit, match="differ from the declared"):
        da.verify_tile_manifest(t, _pins(t, train_games=[*GAMES, "heat__x"]))


def test_training_decodes_the_verified_bytes_not_the_file(tmp_path):
    import cv2
    import numpy as np

    ok, enc = cv2.imencode(".jpg", np.zeros((da.TILE, da.TILE, 3), np.uint8))
    im = {"id": 0, "file_name": "a.jpg", "width": da.TILE, "height": da.TILE}
    x, _ = da._yolox_batch({"a.jpg": enc.tobytes()}, [im], {}, 640, None, False)
    assert x.shape == (1, 3, 640, 640)
    ok, small = cv2.imencode(".jpg", np.zeros((100, 100, 3), np.uint8))
    with pytest.raises(SystemExit, match="not a decodable"):
        da._yolox_batch({"a.jpg": small.tobytes()}, [im], {}, 640, None, False)


def test_cpu_fallback_in_assignment_refused():
    class Head:
        def get_assignments(self, *args, mode="gpu"):
            return mode

    h = Head()
    da._forbid_cpu_assignment(h)
    assert h.get_assignments(1, 2) == "gpu"
    with pytest.raises(SystemExit, match="fell back to the CPU"):
        h.get_assignments(1, 2, "cpu")  # how YOLOX 0.3.0 retries after an OOM
    with pytest.raises(SystemExit, match="fell back to the CPU"):
        h.get_assignments(1, 2, mode="cpu")


@pytest.mark.parametrize(
    "extra,match",
    [
        ([], "production run needs"),
        (
            ["--expect-train-sha", "ab", "--expect-valid-sha", "ab"]
            + ["--expect-train-games", "g", "--expect-val-games", "v"],
            "full sha256",
        ),
    ],
)
def test_train_yolox_needs_full_pins(extra, match):
    keys = (
        "expect_train_sha",
        "expect_valid_sha",
        "expect_train_games",
        "expect_val_games",
    )
    a = type("A", (), dict.fromkeys(keys) | {"max_images": 0})()
    for flag, v in zip(extra[::2], extra[1::2], strict=True):
        setattr(a, flag[2:].replace("-", "_"), v)
    with pytest.raises(SystemExit, match=match):
        da._yolox_pins(a)


def _fake_rfdetr(monkeypatch):
    """The rfdetr package with its model class stubbed as rfdetr 1.12.1 behaves: the network
    is built on the CPU and moved to the requested device only by the first predict(); a
    checkpoint that loads partly is reported as a warning on the "rf-detr" logger."""
    import logging
    import types

    class _Net:
        def __init__(self):
            self.dev = "cpu"

        def parameters(self):
            return iter([types.SimpleNamespace(device=self.dev)])

    class RFDETRSmall:
        predicted: list = []

        def __init__(self, pretrain_weights=None, device=None):
            self.model = types.SimpleNamespace(model=_Net(), device=device or "cpu")
            if pretrain_weights and pretrain_weights.endswith("partial.pth"):
                logging.getLogger("rf-detr").warning(
                    "Pretrained weights at %r loaded only partially -- 3 missing",
                    pretrain_weights,
                )

        def predict(self, imgs, threshold):
            d = self.model.device
            self.model.model.dev = "cuda:0" if d == "cuda" else d
            RFDETRSmall.predicted.append(len(imgs))
            return []

    # the load check reads the checkpoint with torch; it has its own test
    monkeypatch.setattr(clp, "check_loaded_state", lambda model, checked, weights: None)
    mod = types.ModuleType("rfdetr")
    mod.RFDETRSmall = RFDETRSmall
    assets = types.ModuleType("rfdetr.assets")
    coco = types.ModuleType("rfdetr.assets.coco_classes")
    coco.COCO_CLASSES = {37: "sports ball"}
    # rfdetr's cache, holding the default Small weights (pinned by digest for the test)
    cache = Path(tempfile.mkdtemp())
    (cache / "rf-detr-small.pth").write_bytes(b"default small")
    monkeypatch.setitem(
        da.RFDETR_DEFAULT_WEIGHTS,
        "Small",
        ("rf-detr-small.pth", hashlib.sha256(b"default small").hexdigest()),
    )
    mw = types.ModuleType("rfdetr.assets.model_weights")
    mw.get_model_cache_dir = lambda: str(cache)
    for name, m in (
        ("rfdetr", mod),
        ("rfdetr.assets", assets),
        ("rfdetr.assets.coco_classes", coco),
        ("rfdetr.assets.model_weights", mw),
    ):
        monkeypatch.setitem(sys.modules, name, m)


def test_rfdetr_labeler_records_its_producer(tmp_path, monkeypatch):
    import hashlib

    _fake_rfdetr(monkeypatch)
    w = tmp_path / "checkpoint_best_ema.pth"
    w.write_bytes(b"weights")
    _publish(tmp_path)  # only a published run's checkpoints load
    lab = clp.RFDETRLabeler(0.05, str(w), "Small")
    p = lab.provenance
    assert p["labeler"] == "rfdetr" and p["variant"] == "Small" and p["floor"] == 0.05
    assert p["weights_sha256"] == hashlib.sha256(b"weights").hexdigest()
    assert p["weights"] == str(w) and p["device_requested"] is None
    d = clp.RFDETRLabeler(0.05, None, "Small").provenance
    assert d["pretrained_default"]  # the default, loaded from its checked cache file
    assert d["weights_sha256"] == hashlib.sha256(b"default small").hexdigest()


def test_library_weights_changed_during_load_refused(tmp_path):
    w = tmp_path / "w.pth"
    w.write_bytes(b"a")
    _publish(tmp_path)  # only a published run's checkpoints load
    sha = clp.weights_sha256(str(w))
    w.write_bytes(b"b")
    with pytest.raises(
        SystemExit, match="changed while the model loaded|not the checkpoint"
    ):
        clp.library_weights_record(str(w), sha, "rfdetr")


def test_a_half_on_an_unknown_segment_is_refused():
    gj = {
        "game_id": "g",
        "fps": 20.0,
        "segments": [{"seg": "s", "global_offset": 0}],
        "game_state": [
            {
                "phase": "first_half",
                "source": "human",
                "start": ["s", 0],
                "end": ["s", 9],
            },
            {
                "phase": "second_half",
                "source": "human",
                "start": ["x", 0],
                "end": ["x", 9],
            },
        ],
    }
    with pytest.raises(SystemExit, match="1 of the 2"):
        clp.in_play_ranges(gj, 0.0)


def test_a_finished_dump_whose_bytes_changed_is_not_resumed(tmp_path):
    import hashlib

    out = tmp_path / "B_g.jsonl"
    out.write_text(json.dumps({"_frame": 4, "n": 0}) + chr(10))
    rec = {"labeler": "rfdetr", "args": {"tile": 560}, "complete": False}
    done = rec | {
        "complete": True,
        "jsonl_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
    }
    clp.check_resumable(out, done, rec)  # unchanged: resumable (a no-op re-finish)
    out.write_text(out.read_text() + json.dumps({"_frame": 8, "n": 0}) + chr(10))
    with pytest.raises(SystemExit, match="changed since its completion record"):
        clp.check_resumable(out, done, rec)
    with pytest.raises(SystemExit, match="changed since"):
        clp.check_resumable(out, rec | {"complete": True}, rec)  # complete, no hash
    clp.check_resumable(out, rec, rec)  # an unfinished dump records no hash yet


def test_training_publishes_only_a_verified_run(tmp_path, monkeypatch):
    # trainers read a private verified copy; the requested --out appears only after the final
    # check, and any failure (a changed copy, a missing file, an error) publishes nothing
    _loadable(monkeypatch)  # torch/safetensors are not in the dev env
    from types import SimpleNamespace

    monkeypatch.setattr(os, "makedirs", _REAL_MAKEDIRS)  # copytree needs the real ones
    monkeypatch.setattr(os.path, "exists", _REAL_EXISTS)
    (tmp_path / "tiles").mkdir()
    tiles = _tiles(tmp_path / "tiles")
    seen = []

    def train(b):
        seen.append(b.tiles)
        assert ".staging-" in Path(b.out).name
        assert not any(Path(b.out).iterdir())  # YOLOX refuses a non-empty --out
        (Path(b.out) / "checkpoint.pth").write_bytes(b"w")

    out = tmp_path / "run"
    a = SimpleNamespace(tiles=str(tiles), out=str(out))
    da.train_on_unchanged_tiles(train, a)
    assert (out / "checkpoint.pth").exists() and not (out / "_tiles").exists()
    pub = json.loads((out / "published.json").read_text())
    assert (
        pub["checkpoints"]
        == da.checkpoint_digests(out)
        == {"checkpoint.pth": da.file_sha256(out / "checkpoint.pth")}
    )
    da.require_published_run(out / "checkpoint.pth")
    out0 = tmp_path / "run0"
    with pytest.raises(SystemExit, match="wrote no checkpoint"):
        da.train_on_unchanged_tiles(
            lambda b: None, SimpleNamespace(tiles=str(tiles), out=str(out0))
        )
    assert not out0.exists() and list(tmp_path.glob("run0.REJECTED-*"))
    assert seen[0] != str(tiles) and a.out == str(
        out
    )  # a copy; caller's args unchanged
    with pytest.raises(SystemExit, match="exists"):
        da.train_on_unchanged_tiles(train, a)

    def tamper(b):
        (Path(b.out) / "checkpoint.pth").write_bytes(b"w")
        (Path(b.tiles) / "train" / "a.jpg").unlink()  # even a missing file rejects

    out2 = tmp_path / "run2"
    with pytest.raises(SystemExit, match="rejected"):
        da.train_on_unchanged_tiles(
            tamper, SimpleNamespace(tiles=str(tiles), out=str(out2))
        )
    assert not out2.exists()
    (rej,) = tmp_path.glob("run2.REJECTED-*")
    assert (rej / "REJECTED.txt").exists()
    assert not list(tmp_path.glob("run2.tiles-*"))  # the private copy is gone
    assert (tiles / "train" / "a.jpg").exists()  # the original was never touched

    def boom(b):
        raise RuntimeError("cuda died")

    out3 = tmp_path / "run3"
    with pytest.raises(SystemExit, match="RuntimeError"):
        da.train_on_unchanged_tiles(
            boom, SimpleNamespace(tiles=str(tiles), out=str(out3))
        )
    assert not out3.exists()

    # Codex round 5: the final rename failed outside the rejection handler, leaving staging
    # with published.json and a loadable checkpoint. Now it is a rejection like any other.
    real_replace = Path.replace

    def failing_replace(self, target):
        if Path(target).name == "run4":
            raise OSError("rename refused")
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", failing_replace)
    out4 = tmp_path / "run4"
    with pytest.raises(SystemExit, match="publication failed"):
        da.train_on_unchanged_tiles(
            train, SimpleNamespace(tiles=str(tiles), out=str(out4))
        )
    monkeypatch.setattr(Path, "replace", real_replace)
    assert not out4.exists()
    (rej4,) = tmp_path.glob("run4.REJECTED-*")
    assert (rej4 / "REJECTED.txt").exists() and not (rej4 / "published.json").exists()
    assert not list(tmp_path.glob("run4.staging-*")) and not list(
        tmp_path.glob("run4.tiles-*")
    )


def test_checkpoints_load_only_from_a_published_run(tmp_path, monkeypatch):
    # Codex round 5: the YOLOX loader took a hash-matching checkpoint from REJECTED-*, and
    # RF-DETR opened any weights path. Round 6: an ordinary directory passed like B, an inner
    # published.json hid a rejected outer run, and three RF-DETR entry points had no guard.
    import hashlib

    from training.cli import clean_label_proposals as clp

    def ck(d, data=b"w"):
        d.mkdir(parents=True, exist_ok=True)
        (d / "best.pth").write_bytes(data)
        return d / "best.pth"

    def publish(d, out=None, **extra):
        rec = {
            "out": out or str(d),
            "checkpoints": da.checkpoint_digests(d),
            "excluded_targets": _applied(),
            "held_out_games_sha256": dd.held_out_digest(),
            **extra,
        }
        (d / "published.json").write_text(json.dumps(rec))

    for d in ("run.REJECTED-12", "run.REJECTED", "run.staging-12", "run.tiles-12"):
        with pytest.raises(SystemExit, match="never published"):
            clp.weights_sha256(str(ck(tmp_path / d)))
        with pytest.raises(SystemExit, match="never published"):
            clp.yolox_checkpoint(str(ck(tmp_path / d)))
    marked = ck(tmp_path / "marked")
    (tmp_path / "marked" / "REJECTED.txt").write_text("x")
    with pytest.raises(SystemExit, match="never published"):
        clp.weights_sha256(str(marked))
    # a published.json naming another directory: the publication never finished
    moved = ck(tmp_path / "elsewhere")
    (tmp_path / "elsewhere" / "published.json").write_text(
        json.dumps({"out": str(tmp_path / "run")})
    )
    with pytest.raises(SystemExit, match="unfinished publication"):
        clp.weights_sha256(str(moved))
    good = ck(tmp_path / "run")
    # published as F:\\...\\run, read through another mapping: matched by name
    publish(tmp_path / "run", out="F:/arms/run")
    assert clp.weights_sha256(str(good))
    # a checkpoint the run did not publish (changed, or added later) never loads
    (tmp_path / "run" / "extra.pth").write_bytes(b"x")
    with pytest.raises(SystemExit, match="not the checkpoint"):
        clp.weights_sha256(str(tmp_path / "run" / "extra.pth"))
    with pytest.raises(SystemExit, match="not the checkpoint"):
        clp.weights_sha256(str(tmp_path / "run"))  # a directory: every checkpoint in it
    good.write_bytes(b"retrained")
    with pytest.raises(SystemExit, match="not the checkpoint"):
        clp.weights_sha256(str(good))
    # a publication record without checkpoint digests (written before they existed)
    nock = ck(tmp_path / "nock")
    (tmp_path / "nock" / "published.json").write_text(json.dumps({"out": "nock"}))
    with pytest.raises(SystemExit, match="records no checkpoints"):
        clp.weights_sha256(str(nock))
    # a published run inside a rejected one: the outer rejection still refuses
    inner = ck(tmp_path / "outer.REJECTED-3" / "run")
    publish(inner.parent)
    with pytest.raises(SystemExit, match="never published"):
        clp.weights_sha256(str(inner))
    # a checkpoint copied out of staging into an ordinary directory: no record, no load
    with pytest.raises(SystemExit, match="no published.json"):
        clp.weights_sha256(str(ck(tmp_path / "copied", b"staged")))
    # only the digests named in PRE_PUBLICATION_WEIGHTS load without a record (B, the bases)
    b_sha = hashlib.sha256(b"B").hexdigest()
    monkeypatch.setitem(da.PRE_PUBLICATION_WEIGHTS, b_sha, "B (test)")
    assert clp.weights_sha256(str(ck(tmp_path / "B_conv", b"B")))
    with pytest.raises(SystemExit, match="no published.json"):
        clp.weights_sha256(str(ck(tmp_path / "B_copy", b"B but changed")))
    # the other RF-DETR entry points take weights through the same guard
    for mod, needle in (
        ("training/cli/detr_arms.py", "checked_weights(a.init_weights)"),
        ("training/cli/tile_runtime_bench.py", "checked_weights(a.weights)"),
        ("training/cli/device_bench.py", "checked_weights(a.weights)"),
    ):
        assert needle in Path(mod).read_text(encoding="utf-8"), mod


def test_the_test_split_images_must_be_the_validation_images(tmp_path):
    t = _tiles(tmp_path)
    (t / "test").mkdir()
    (t / "test" / "a.jpg").write_bytes(b"jpeg")
    (t / "test" / "_annotations.coco.json").write_bytes(
        (t / "valid" / "_annotations.coco.json").read_bytes()
    )
    da.verify_tile_manifest(t)
    (t / "test" / "a.jpg").write_bytes(b"other")
    with pytest.raises(SystemExit, match="images are not the validation"):
        da.verify_tile_manifest(t)
    # Codex round 6: without its annotation file, test/ used to be skipped, unverified
    (t / "test" / "_annotations.coco.json").unlink()
    with pytest.raises(SystemExit, match="unverified split"):
        da.verify_tile_manifest(t)


def test_policy_rows_from_an_older_grid_refused(tmp_path):
    import hashlib

    p = tmp_path / "grid.jsonl"
    p.write_text(json.dumps({"game": "g", "policy": "full"}) + chr(10))
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    (tmp_path / "grid.jsonl.complete.json").write_text(
        json.dumps({"complete": True, "out_sha256": sha})
    )
    with pytest.raises(SystemExit, match="re-run the grid"):
        tps.read_policy_rows([str(p)], "g")


def test_tracker_shortlist_has_one_entry_per_setting():
    full = _grid_row("full", 90, 95)
    a = _grid_row("tracked", 90, 95, iris=0.5, conf=0.1)
    f, ok = tps.tracker_qualifying([full, a, dict(a), a | {"conf": 0.2}], 10)
    assert [r["conf"] for r in ok] == [0.1, 0.2]


@pytest.mark.parametrize(
    "kw,match",
    [
        ({"expect_set_sha": ["abc123"]}, "SET=<64 hex>"),
        ({"verdicts": None}, "without --verdicts"),
    ],
)
def test_link_pin_arguments_checked(kw, match, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(clp, "load_game", lambda d: {"game_id": "g", "segments": [],
                        "field_polygon": [[0, 0], [1, 0], [1, 1], [0, 1]]})  # fmt: skip
    monkeypatch.setattr(
        "training.world_model.geometry.build_field_geometry",
        lambda p: SimpleNamespace(valid=True),
    )
    a = SimpleNamespace(
        game_dir="g", props="p", verdicts=["d"], expect_props_sha="0" * 64,
        expect_set_sha=["s=" + "0" * 64],
    )  # fmt: skip
    for k, v in kw.items():
        setattr(a, k, v)
    with pytest.raises(SystemExit, match=match):
        clp.cmd_link(a)


def test_segment_anchored_grid_is_the_gate_chain_grid():
    # Spencerport's layout: half 1's guarded kickoff (3685) is 1 frame off the clip's stride-4
    # phase (clip from frame 0); ball_detect samples clip frame % 4 == 0
    gj = {
        "game_id": "g",
        "fps": 20.0,
        "segments": [
            {"seg": "s0", "global_offset": 0, "frames": 40900},
            {"seg": "s1", "global_offset": 40900, "frames": 40000},
        ],
        "game_state": [
            {"phase": "first_half", "source": "human", "start": ["s0", 3385],
             "end": ["s0", 38398]},
            {"phase": "second_half", "source": "human", "start": ["s1", 4012],
             "end": ["s1", 38789]},
        ],
    }  # fmt: skip
    kick = clp.active_grid(gj, 4, 15.0)
    seg = clp.active_grid(gj, 4, 15.0, "segment")
    assert kick[0] == 3685 and seg[0] == 3688
    h1 = [g for g in seg if g < 40900]
    h2 = [g for g in seg if g >= 40900]
    assert all(g % 4 == 0 for g in h1) and all((g - 40900) % 4 == 0 for g in h2)
    assert h2[0] == 45212 and seg[-1] <= 40900 + 38789


def test_tiles_from_before_the_current_lineage_are_refused(tmp_path):
    # a tile set built before prov5 (plain "CLEAN", or no link records) never trains
    t = _tiles(tmp_path)
    m = json.loads((t / da.MANIFEST).read_text())
    for bad, match in (
        ({**m, "provenance": "CLEAN"}, "before lineage"),
        ({**m, "provenance": "CLEAN:prov5"}, "before lineage"),
        ({k: v for k, v in m.items() if k != "link_records"}, "no link_records"),
        ({**m, "link_records": {}}, "no matching link record"),
        ({**m, "link_records": {GAMES[0]: {"empty": True}}}, "no matching link record"),
    ):
        (t / da.MANIFEST).write_text(json.dumps(bad))
        with pytest.raises((SystemExit, dd.ProvenanceError), match=match):
            da.verify_tile_manifest(t)


class _Lab:
    def __init__(self, dev="cpu", sha="ab" * 32):
        from types import SimpleNamespace

        p = SimpleNamespace(device=dev)
        self.model = SimpleNamespace(
            model=SimpleNamespace(parameters=lambda: iter([p]))
        )
        self.provenance = {"labeler": "rfdetr", "weights_sha256": sha}


def _propose(tmp_path, monkeypatch, lab, *extra):
    gd = tmp_path / "game"
    gd.mkdir(exist_ok=True)
    gj = {"game_id": "g", "segments": [{"seg": "s", "global_offset": 0, "w": 64, "h": 64,
                                        "frames": 12}],
          "field_polygon": [[0, 0], [60, 0], [60, 60], [0, 60]]}  # fmt: skip
    (gd / "game.json").write_text(json.dumps(gj))
    monkeypatch.setattr(clp, "active_grid", lambda *a, **k: [4, 8])
    monkeypatch.setattr(clp, "in_play_ranges", lambda *a, **k: [(4, 8)])
    monkeypatch.setitem(clp.LABELERS, "rfdetr", lambda *a, **k: lab)
    out = tmp_path / "B.jsonl"
    argv = ["x", "propose", "--labeler", "rfdetr", "--game-dir", str(gd), "--frames",
            "active", "--stride", "4", "--out", str(out), *extra]  # fmt: skip
    monkeypatch.setattr(sys, "argv", argv)
    clp.main()


def test_propose_device_must_be_the_models_device(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="the model is on cpu"):
        _propose(tmp_path, monkeypatch, _Lab("cpu"), "--device", "cuda")
    assert clp.model_device(_Lab("cuda:0").model) == "cuda:0"


def test_propose_weights_must_match_the_pin(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="not the expected weights"):
        _propose(tmp_path, monkeypatch, _Lab(), "--expect-weights-sha", "cd" * 32)


def test_a_dump_without_producer_record_is_not_resumed_by_default(
    tmp_path, monkeypatch
):
    (tmp_path / "B.jsonl").write_text(json.dumps({"_frame": 4, "n": 0}) + chr(10))
    with pytest.raises(SystemExit, match="refusing to resume"):
        _propose(tmp_path, monkeypatch, _Lab())


def test_inframe_shortlist_keeps_b_only_settings_beside_proposal_settings():
    # proposal settings are all cheaper; with one shared list B-only settings would drop out
    rows = [_grid_row("full", 90, 95)]
    rows += [_grid_row("tracked", 90, 95, iris=0.1 + i / 100, conf=i, lr_mode="every_frame")
             for i in range(5)]  # fmt: skip
    rows += [_grid_row("tracked", 90, 95, iris=0.5 + i / 100, conf=i) for i in range(5)]
    b_only = tps.tracker_qualifying([r for r in rows if not r.get("lr_mode")], 2)[1]
    lr = tps.tracker_qualifying(
        [r for r in rows if r.get("lr_mode") or r["policy"] == "full"], 2
    )[1]
    assert [r.get("lr_mode") for r in b_only] == [None, None]
    assert [r["lr_mode"] for r in lr] == ["every_frame"] * 2


def test_link_record_must_be_the_pinned_recipe(tmp_path):
    tsv = tmp_path / "pins.tsv"
    head = "game_id\tprops_sha256\tplay_set_sha256\tnearmid_set_sha256"
    tsv.write_text(
        "# c\n" + head + "\ng\t" + "a" * 64 + "\t" + "b" * 64 + "\t" + "c" * 64 + "\n"
    )
    pins = da.read_link_pins(str(tsv))
    recipe = da.parse_link_recipe(
        "min_k=1,min_backed=6,static_px=15,min_moving_frac=0.7,ko_guard_s=15"
    )
    args = {"min_k": 1, "min_backed": 6, "static_px": 15.0, "min_moving_frac": 0.7,
            "ko_guard_s": 15.0}  # fmt: skip
    rec = {"props_sha256": "a" * 64, "args": args,
           "review_set_sha256": {"g__cleanlink_play": "b" * 64,
                                 "g__cleanlink_nearmid": "c" * 64}}  # fmt: skip
    da.check_link_record(rec, "g", pins, recipe)
    for bad, msg in (
        ({"args": args | {"min_backed": 5}}, "not the recipe"),
        ({"props_sha256": "d" * 64}, "other proposals"),
        ({"review_set_sha256": {"g__cleanlink_play": "b" * 64}}, "other review sets"),
    ):
        with pytest.raises(SystemExit, match=msg):
            da.check_link_record(rec | bad, "g", pins, recipe)
    with pytest.raises(SystemExit, match="exactly"):
        da.parse_link_recipe("min_k=1")


def test_clip_records_must_be_game_jsons(tmp_path, monkeypatch):
    from training.cli import render_gate as rg

    gj = {"game_id": "g", "segments": [
        {"seg": "a", "global_offset": 0, "frames": 100},
        {"seg": "b", "global_offset": 100, "frames": 100},
        {"seg": "c", "global_offset": 200, "frames": 100}]}  # fmt: skip
    monkeypatch.setattr(rg, "in_play_ranges", lambda g, k: [(30, 150), (210, 290)])
    h1, h2 = rg.half_clip_metas(gj)
    assert (h1["g_offset"], h1["n_frames"], h1["segments"]) == (0, 200, ["a", "b"])
    assert (h2["g_offset"], h2["n_frames"], h2["segments"]) == (200, 100, ["c"])
    tps.check_clip_records([h1, h2], gj)
    with pytest.raises(SystemExit, match="not game.json"):
        tps.check_clip_records([h1 | {"n_frames": 199}, h2], gj)
    with pytest.raises(SystemExit, match="not game.json"):
        tps.check_clip_records([h1, h2 | {"g_offset": 100}], gj)


def test_rfdetr_device_is_checked_and_recorded_after_placement(tmp_path, monkeypatch):
    _fake_rfdetr(monkeypatch)
    w = tmp_path / "B.pth"
    w.write_bytes(b"weights")
    _publish(tmp_path)  # only a published run's checkpoints load
    lab = clp.RFDETRLabeler(0.05, str(w), "Small", "cuda")
    # the warm-up prediction placed it: the record and the check see the real device
    assert (
        lab.provenance["device"] == "cuda:0"
        and lab.provenance["device_requested"] == "cuda"
    )
    clp.require_device(lab, "cuda")  # by device type: cuda:0 is cuda
    cpu = clp.RFDETRLabeler(0.05, str(w), "Small", "cpu")
    assert cpu.provenance["device"] == "cpu"
    with pytest.raises(SystemExit, match="the model is on cpu"):
        clp.require_device(cpu, "cuda")


def test_rfdetr_partial_checkpoint_is_refused(tmp_path, monkeypatch):
    _fake_rfdetr(monkeypatch)
    w = tmp_path / "partial.pth"
    w.write_bytes(b"weights")
    _publish(tmp_path)  # only a published run's checkpoints load
    with pytest.raises(SystemExit, match="loaded only partially"):
        clp.RFDETRLabeler(0.05, str(w), "Small")
    # rfdetr's LOG_LEVEL=ERROR, or a global logging.disable, does not hide it
    import logging

    rlog = logging.getLogger("rf-detr")
    old = rlog.level
    rlog.setLevel(logging.ERROR)
    logging.disable(logging.WARNING)
    try:
        with pytest.raises(SystemExit, match="loaded only partially"):
            clp.RFDETRLabeler(0.05, str(w), "Small")
        assert rlog.level == logging.ERROR
        assert logging.root.manager.disable == logging.WARNING
    finally:
        rlog.setLevel(old)
        logging.disable(logging.NOTSET)


def test_a_half_with_no_frame_past_the_guard_is_refused(monkeypatch):
    monkeypatch.setattr(
        clp,
        "in_play_ranges",
        lambda g, k: [(100, 200), (300, 310)] if k else [(0, 200), (290, 310)],
    )
    gj = {"segments": [{"seg": "s", "global_offset": 0}]}
    assert clp.active_grid(gj, 4, 1.0)[0] == 100
    monkeypatch.setattr(
        clp,
        "in_play_ranges",
        lambda g, k: [(100, 200), (320, 310)] if k else [(0, 200), (290, 310)],
    )
    with pytest.raises(SystemExit, match="no frame past the kickoff guard"):
        clp.active_grid(gj, 4, 1.0)


def test_two_first_halves_are_refused():
    seg = [{"seg": "s", "global_offset": 0, "frames": 1000}]
    h = {"source": "human", "start": ["s", 10], "end": ["s", 400]}
    gj = {"game_id": "g", "fps": 20.0, "segments": seg,
          "game_state": [h | {"phase": "first_half"},
                         h | {"phase": "first_half", "start": ["s", 500], "end": ["s", 900]}]}  # fmt: skip
    with pytest.raises(SystemExit, match="halves not human-set"):
        clp.in_play_ranges(gj, 0.0)


def test_loaded_state_must_be_the_checkpoints(tmp_path):
    torch = pytest.importorskip("torch")

    net = torch.nn.Linear(3, 2)
    w = tmp_path / "ck.pth"
    torch.save({"model": net.state_dict()}, w)
    wrapper = type("W", (), {"model": type("C", (), {"model": net})()})()
    checked = w.read_bytes()
    clp.check_loaded_state(wrapper, checked, str(w))  # found under wrapper.model.model
    # round-7 review (6): compared with the checked bytes in memory, never the path again
    torch.save({"model": {"weight": net.weight.detach().clone()}}, w)
    clp.check_loaded_state(wrapper, checked, str(w))
    torch.save({"model": {"weight": net.weight.detach().clone()}}, w)  # no bias
    with pytest.raises(SystemExit, match="loaded only partly"):
        clp.check_loaded_state(wrapper, w.read_bytes(), str(w))
    other = {k: v.detach().clone() + 1 for k, v in net.state_dict().items()}
    torch.save({"model": other}, w)  # a parameter left at another value
    with pytest.raises(SystemExit, match="2 tensors differ"):
        clp.check_loaded_state(wrapper, w.read_bytes(), str(w))


def _frames(monkeypatch, shape):
    from training.data_prep import segment_decode

    def fake(game_dir, segs, todo, rot, **k):
        import numpy as np

        for g in sorted(todo):
            yield g, np.zeros(shape, np.uint8)

    monkeypatch.setattr(segment_decode, "iter_frames_from_segments", fake)


def test_propose_refuses_a_frame_of_another_size(tmp_path, monkeypatch):
    _frames(monkeypatch, (32, 64, 3))  # game.json says 64x64
    lab = _Lab()
    lab.detect = lambda imgs: [[] for _ in imgs]
    with pytest.raises(SystemExit, match="decoded 64x32, the tiles are for 64x64"):
        _propose(tmp_path, monkeypatch, lab, "--tile", "32", "--overlap", "0")
    assert not (tmp_path / "B.jsonl.meta.json").read_text().count('"complete": true')


def test_propose_refuses_a_missing_tile_result(tmp_path, monkeypatch):
    _frames(monkeypatch, (64, 64, 3))
    lab = _Lab()
    lab.detect = lambda imgs: [[] for _ in imgs][:-1]  # one tile's result missing
    with pytest.raises(ValueError, match="zip"):
        _propose(tmp_path, monkeypatch, lab, "--tile", "32", "--overlap", "0")


def test_gate_chain_halves_in_the_wrong_order_are_refused(monkeypatch):
    # equal-length halves: as a set the offsets match, but part 1 must be half 1's clip, or
    # each half's candidates would be scored against the other half's labels
    a = type("A", (), {"expect_grid": 4, "ko_guard_s": 1.0, "grid_anchor": "kickoff"})()
    gj = {"game_id": "g", "segments": [
        {"seg": "s0", "global_offset": 0, "frames": 200},
        {"seg": "s1", "global_offset": 200, "frames": 200}]}  # fmt: skip
    monkeypatch.setattr(clp, "in_play_ranges", lambda g, k: [(120, 140), (320, 340)])
    raw = {f: [] for f in clp.active_grid(gj, 4, 1.0)}
    monkeypatch.setattr(tps, "DET_META", {
        "h1": {"offset": 200, "n_frames": 200, "stride": 4},
        "h2": {"offset": 0, "n_frames": 200, "stride": 4}})  # fmt: skip
    with pytest.raises(SystemExit):
        tps.grid_check("det:h1@200,h2@0", raw, gj, {"s0": 0}, a)


def _finished_file(path, rows, args, sel_sha=None):
    import hashlib

    blob = "".join(json.dumps(r) + "\n" for r in rows).encode()
    path.write_bytes(blob)
    ins = {"game_id": "g", "args": args, "inputs_sha256": {}}
    if sel_sha:
        ins["inputs_sha256"][args["selector"]] = sel_sha
    (path.parent / (path.name + ".inputs.json")).write_text(json.dumps(ins))
    rec = {"complete": True, "schema": tps.SCHEMA,
           "out_sha256": hashlib.sha256(blob).hexdigest()}  # fmt: skip
    (path.parent / (path.name + ".complete.json")).write_text(json.dumps(rec))
    return str(path)


def _inf_row(policy, h, iris, **kw):
    r = {"game": "g", "policy": policy, "iris_s_raw": iris, "tiles_raw": iris}
    for b in ("", "_near", "_mid", "_far"):
        r[f"h_human{b}"], r[f"n_human{b}"] = h, 100
    return r | kw


def _decision_inputs(tmp_path, y_far=85, prop_far=82, b_only_h=96, prop_h=97, y_n=100):
    args = {"expect_cands_sha": "c", "expect_lowres_weights_sha": "w", "expect_grid": 4,
            "ko_guard_s": 15.0, "selector": "sel.npz"}  # fmt: skip
    ceil = [
        {"measure": "recall_by_input_size", "source": s, "tile_px": 560.0, "band": "far",
         "input_px": "all", "n": n, "h_ceil_R5": h}
        for s, h, n in (("B", 90, 100), ("yolox", y_far, y_n))
    ]  # fmt: skip
    props = [{"game": "g", "policy": "tracked", "lr_mode": "every_frame", "conf": 0.1,
              "prop_h_far": prop_far, "prop_n_far": 100}]  # fmt: skip
    inf = [
        _inf_row("full", 98, 9.0),
        _inf_row("tracked", b_only_h, 3.0, conf=0.25),
        _inf_row(
            "tracked",
            prop_h,
            2.0,
            conf=0.1,
            lr_mode="every_frame",
            lr_propose_only=True,
            lr_cost=16,
        ),  # fmt: skip
    ]
    return (
        _finished_file(tmp_path / "ceil.jsonl", ceil, args),
        _finished_file(tmp_path / "props.jsonl", props, args),
        _finished_file(tmp_path / "inf.jsonl", inf, args, "aa" * 32),
    )


def test_decide_applies_the_frozen_rules(tmp_path):
    c, p, i = _decision_inputs(tmp_path)
    d = tps.decide(c, p, i, "aa" * 32)
    assert (
        d["adopted"]["lr_mode"] == "every_frame"
        and d["K3"]["reference"]["conf"] == 0.25
    )
    assert [s["policy"] for s in d["settings"]] == ["full", "tracked"]
    with pytest.raises(SystemExit, match="selector"):
        tps.decide(c, p, i, "bb" * 32)
    for kw, stop in (({"y_far": 79}, "K1"), ({"prop_far": 79}, "K2"),
                     ({"b_only_h": 95}, "K3")):  # fmt: skip
        sub = tmp_path / stop
        sub.mkdir()
        assert tps.decide(*_decision_inputs(sub, **kw), "aa" * 32)["stopped_by"] == stop


def test_decide_refuses_missing_k1_rows_and_mismatched_stages(tmp_path):
    c, p, i = _decision_inputs(tmp_path)
    Path(c).write_text("")  # the completion record no longer names these bytes
    with pytest.raises(SystemExit, match="not a finished"):
        tps.decide(c, p, i, "aa" * 32)
    sub = tmp_path / "x"
    sub.mkdir()
    c, p, i = _decision_inputs(sub)
    ins = json.loads(Path(p + ".inputs.json").read_text())
    ins["args"]["expect_cands_sha"] = "other"
    Path(p + ".inputs.json").write_text(json.dumps(ins))
    with pytest.raises(SystemExit, match="differ in"):
        tps.decide(c, p, i, "aa" * 32)
    # K1 compares the two sources on the same labels
    sub = tmp_path / "n"
    sub.mkdir()
    with pytest.raises(SystemExit, match="label counts differ"):
        tps.decide(*_decision_inputs(sub, y_n=99), "aa" * 32)


def test_confirm_replays_exactly_the_adopted_setting(tmp_path):
    import hashlib

    c, p, i = _decision_inputs(tmp_path)
    d = tps.decide(c, p, i, "aa" * 32)
    dec = tmp_path / "decision.json"
    dec.write_text(json.dumps(d))
    sha = hashlib.sha256(dec.read_bytes()).hexdigest()
    args = {"inframe_settings": str(dec)}

    def run(name, h):
        rows = [_inf_row("full", 98, 9.0),
                _inf_row("tracked", h, 2.0, **{k: v for k, v in d["adopted"].items() if k != "policy"})]  # fmt: skip
        f = _finished_file(tmp_path / name, rows, args)
        ins = json.loads(Path(f + ".inputs.json").read_text())
        ins["inputs_sha256"] = {str(dec): sha}
        Path(f + ".inputs.json").write_text(json.dumps(ins))
        return f

    assert tps.confirm(str(dec), run("ok.jsonl", 96))["confirmed"]
    assert not tps.confirm(str(dec), run("bad.jsonl", 95))["confirmed"]

    # the chain branches on the exit code: 0 confirmed, 3 not confirmed, 1 a refusal
    def cli(*argv):
        try:
            tps._cmd_decide(list(argv))
        except SystemExit as e:
            return e.code
        return 0

    rows = ("--inframe-rows",)
    assert cli("confirm", "--decision", str(dec), *rows, run("ok2.jsonl", 96)) == 0
    assert cli("confirm", "--decision", str(dec), *rows, run("bad2.jsonl", 95)) == 3
    sub = tmp_path / "k1"
    sub.mkdir()
    c, p, i = _decision_inputs(sub, y_far=79)
    assert cli("decide", "--ceilings", c, "--proposals", p, "--inframe-rows", i,
               "--expect-selector-sha", "aa" * 32, "--decision", str(sub / "d.json")) == 3  # fmt: skip
    assert (
        json.loads((sub / "d.json").read_text())["stopped_by"] == "K1"
    )  # record first
    sub = tmp_path / "adopt"
    sub.mkdir()
    c, p, i = _decision_inputs(sub)
    assert cli("decide", "--ceilings", c, "--proposals", p, "--inframe-rows", i,
               "--expect-selector-sha", "aa" * 32, "--decision", str(sub / "d.json")) == 0  # fmt: skip


def test_a_save_pretrained_run_publishes_and_loads_by_every_file(tmp_path, monkeypatch):
    # self-review round 7: D-FINE saves model.safetensors + configs; counting only .pth/.pt
    # rejected every D-FINE run and refused its directory at load
    _loadable(monkeypatch)  # torch/safetensors are not in the dev env
    from types import SimpleNamespace

    from training.cli import clean_label_proposals as clp

    monkeypatch.setattr(os, "makedirs", _REAL_MAKEDIRS)
    monkeypatch.setattr(os.path, "exists", _REAL_EXISTS)
    (tmp_path / "tiles").mkdir()
    tiles = _tiles(tmp_path / "tiles")

    def train_dfine(b):
        best = Path(b.out) / "best"
        best.mkdir()
        (best / "model.safetensors").write_bytes(b"tensors")
        (best / "config.json").write_text('{"num_labels": 1}')

    out = tmp_path / "dfine"
    da.train_on_unchanged_tiles(
        train_dfine, SimpleNamespace(tiles=str(tiles), out=str(out))
    )
    pub = json.loads((out / "published.json").read_text())
    assert set(pub["checkpoints"]) == {"best/model.safetensors", "best/config.json"}
    sha = clp.weights_sha256(str(out / "best"))
    assert sha == da.weights_digest(out / "best")
    # what the loader reads beside the weights is bound too
    (out / "best" / "config.json").write_text('{"num_labels": 91}')
    with pytest.raises(SystemExit, match="not the checkpoint"):
        clp.weights_sha256(str(out / "best"))
    # a library that read changed bytes is caught after its load
    (out / "best" / "config.json").write_text('{"num_labels": 1}')
    checked = da.require_published_run(out / "best")
    (out / "best" / "model.safetensors").write_bytes(b"swapped")
    with pytest.raises(SystemExit, match="changed while the model loaded"):
        da.require_unchanged(out / "best", checked)


def test_yolox_factory_forwards_the_device(monkeypatch):
    # propose --device cuda reaches YOLOXLabeler, so require_device checks a real placement
    from training.cli import clean_label_proposals as clp

    seen = {}

    def fake(floor, w, device=None, allow_partial=False):
        seen.update(device=device, allow_partial=allow_partial)

    monkeypatch.setattr(clp, "YOLOXLabeler", fake)
    clp.LABELERS["yolox"](0.05, "w.pth", None, device="cuda")
    assert seen == {"device": "cuda", "allow_partial": False}


def test_a_crashed_resume_of_a_finished_dump_keeps_its_digest(tmp_path, monkeypatch):
    # resuming a finished dump re-finalizes it; a crash before that must not leave a record
    # without the digest, or a same-length edit would be resumed and certified next time
    _frames(monkeypatch, (64, 64, 3))
    lab = _Lab()
    lab.detect = lambda imgs: [[] for _ in imgs]
    _propose(tmp_path, monkeypatch, lab, "--tile", "32", "--overlap", "0")
    meta = tmp_path / "B.jsonl.meta.json"
    assert json.loads(meta.read_text())["complete"]

    def crash(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(clp, "_finish_proposals", crash)
    with pytest.raises(KeyboardInterrupt):
        _propose(tmp_path, monkeypatch, lab, "--tile", "32", "--overlap", "0")
    m = json.loads(meta.read_text())
    assert m["complete"] and m["jsonl_sha256"]
    out = tmp_path / "B.jsonl"
    out.write_text(
        out.read_text().replace('"n": 0', '"n": 7')
    )  # same length, other bytes
    with pytest.raises(SystemExit, match="changed since its completion record"):
        _propose(tmp_path, monkeypatch, lab, "--tile", "32", "--overlap", "0")


def test_rfdetr_loads_exactly_the_checked_bytes(tmp_path, monkeypatch):
    # Codex round 7: a bare file name was hashed in the working directory but opened under
    # RF_HOME, and train() re-read the weights after the last check. The library now gets a
    # private absolute copy of the checked bytes, alive through train().
    import sys
    from types import SimpleNamespace

    _fake_rfdetr(monkeypatch)
    mod = sys.modules["rfdetr"]
    seen = []
    swap = [True]
    run = tmp_path / "run"
    run.mkdir()
    w = run / "checkpoint_best_ema.pth"
    w.write_bytes(b"weights")
    _publish(run)

    class Recording(mod.RFDETRSmall):
        def __init__(self, pretrain_weights=None, device=None, **kw):
            super().__init__(pretrain_weights=pretrain_weights, device=device)
            self.path = pretrain_weights
            seen.append((pretrain_weights, Path(pretrain_weights).read_bytes()))
            if swap[0]:
                w.write_bytes(
                    b"swapped after the check"
                )  # the original changes under it

        def train(self, **kw):  # rfdetr re-reads its initial weights here
            seen.append((self.path, Path(self.path).read_bytes()))

    monkeypatch.setattr(mod, "RFDETRSmall", Recording)
    monkeypatch.chdir(run)
    with pytest.raises(SystemExit, match="bare file name"):
        clp.RFDETRLabeler(0.05, "checkpoint_best_ema.pth", "Small")
    # the publication changed during the load: refused, though the checked copy loaded
    with pytest.raises(SystemExit, match="not the checkpoint"):
        clp.RFDETRLabeler(0.05, str(w), "Small")
    w.write_bytes(b"weights")
    swap[0] = False
    compared = []
    monkeypatch.setattr(
        clp, "check_loaded_state", lambda m, checked, wt: compared.append(checked)
    )
    clp.RFDETRLabeler(0.05, str(w), "Small")
    assert compared == [b"weights"]  # the load is checked against the bytes checked
    path, got = seen[-1]
    assert got == b"weights" and Path(path).is_absolute() and Path(path) != w
    assert not Path(path).exists()  # the private copy is gone after the load
    swap[0] = True
    monkeypatch.setattr(da, "verify_tile_manifest", lambda t: None)
    a = SimpleNamespace(
        tiles="t",
        init_weights=str(w),
        resolution=None,
        variant="Small",
        device="cpu",
        lr_encoder=None,
        epochs=1,
        batch=1,
        accum=1,
        lr=1e-4,
        out=str(tmp_path / "o"),
        patience=1,
        min_delta=0.0,
    )
    da.cmd_train_rfdetr(a)
    assert [b for _p, b in seen[-2:]] == [
        b"weights",
        b"weights",
    ]  # construct and train()
    assert not list(tmp_path.glob("*.checked-*"))


def test_a_published_run_loads_only_under_the_current_exclusion_list(tmp_path):
    # review round 8: published.json carries the exclusion record its tiles were built under;
    # every loader re-checks it, and an empty weights file neither publishes nor loads
    run = tmp_path / "run"
    run.mkdir()
    (run / "best.pth").write_bytes(b"w")
    _publish(run)
    assert da.require_published_run(run / "best.pth")
    rec = json.loads((run / "published.json").read_text())
    for bad in (None, {**rec["excluded_targets"], "sha256": "0" * 64}):
        (run / "published.json").write_text(
            json.dumps({**rec, "excluded_targets": bad})
        )
        with pytest.raises(dd.ExcludedTargetError):
            da.require_published_run(run / "best.pth")
    # round 11: a run published under an older held-out list (before Irondequoit 06.15 was
    # held out, so it may have trained on it), or recording none, is no seed and no labeler
    import hashlib as _h

    old_list = _h.sha256(json.dumps(sorted(dd.GATE_GAMES)).encode()).hexdigest()
    for bad in (None, old_list):
        (run / "published.json").write_text(
            json.dumps({**rec, "held_out_games_sha256": bad})
        )
        with pytest.raises(dd.ExcludedTargetError, match="held-out list"):
            da.require_published_run(run / "best.pth")
    (run / "best.pth").write_bytes(b"")
    _publish(run)
    with pytest.raises(SystemExit, match="empty weights"):
        da.require_published_run(run / "best.pth")
    src = Path("training/cli/detr_arms.py").read_text(encoding="utf-8")
    assert '"excluded_targets": before.get("excluded_targets")' in src
    assert "st_size > 0" in src  # the writer: a zero-byte checkpoint is no checkpoint


def test_dfine_base_models_load_only_a_hub_base_or_checked_bytes(tmp_path, monkeypatch):
    # review round 8: train-dfine --base-model and the D-FINE labeler go through the same
    # guard as RF-DETR: a pretrained hub id, or a private copy of a published run
    # (round 9: the hub base is pinned too; see test_default_initializers_are_pinned)
    with pytest.raises(SystemExit, match="not a known pretrained"):
        with da.checked_model_source("someone/other-model"):
            pass
    run = tmp_path / "run"
    (run / "model").mkdir(parents=True)
    (run / "model" / "model.safetensors").write_bytes(b"w")
    (run / "model" / "config.json").write_text("{}")
    with pytest.raises(SystemExit, match="no published.json"):
        with da.checked_model_source(str(run / "model")):
            pass
    _publish(run)
    with da.checked_model_source(str(run / "model")) as got:
        assert Path(got) != run / "model"
        assert (Path(got) / "model.safetensors").read_bytes() == b"w"
    assert not Path(got).exists()  # the private copy is removed
    for f in ("training/cli/detr_arms.py", "training/cli/clean_label_proposals.py"):
        assert "with checked_model_source(" in Path(f).read_text(encoding="utf-8")


def test_the_gate_checkpoints_still_load_without_a_publication(tmp_path, monkeypatch):
    # Orchestrator, round 8: the gate deploys B (dd4b2c01, via clean_label_proposals propose
    # --labeler rfdetr --weights <abs path>, items 008b/008c) and A (9fdedd30, via
    # eval_detector --ckpt, item 051a); neither has a published.json.
    from training.cli import clean_label_proposals as clp

    b_digest = next(d for d in da.PRE_PUBLICATION_WEIGHTS if d.startswith("dd4b2c01"))
    gate = tmp_path / "pipeline_work" / "test" / "gate" / "B_final"
    gate.mkdir(parents=True)
    ck = gate / "checkpoint_best_ema.pth"
    ck.write_bytes(b"B")

    # the exclusion-record check (round 8) applies to published runs only: B loads by
    # digest before it is reached, whatever the current list is
    def no_record(*a, **k):
        raise AssertionError("B never reaches the published-run exclusion check")

    monkeypatch.setattr(dd, "require_exclusion_record", no_record)
    assert da.require_published_run(ck, shas={ck.resolve(): b_digest}) == b_digest
    # the whole loader path, with these test bytes standing in for B's digest
    fake = hashlib.sha256(b"B").hexdigest()
    monkeypatch.setitem(da.PRE_PUBLICATION_WEIGHTS, fake, "B stand-in")
    with da.checked_weights(str(ck)) as (path, digest):
        assert digest == fake and Path(path).read_bytes() == b"B"
        assert Path(path).parent.parent == gate.parent  # a private copy beside B_final
    assert clp.weights_sha256(str(ck)) == fake  # the provenance re-check after loading
    # A's checkpoint is loaded by eval_detector through load_detector_checkpoint, and the
    # chain's ONNX inference by onnxruntime: neither goes through the published-run guards
    guards = (
        "require_published_run",
        "checked_weights",
        "weights_sha256",
        "published.json",
    )
    hm = Path("training/models/heatmap_net.py").read_text(encoding="utf-8")
    db = Path("training/cli/device_bench.py").read_text(encoding="utf-8")
    run = db[db.index("def cmd_run(") : db.index("def cmd_tile(")]
    for src in (
        hm,
        Path("training/cli/eval_detector.py").read_text(encoding="utf-8"),
        run,
    ):
        assert not any(g in src for g in guards)


def test_checked_weights_refuse_a_python_without_private_temp_dirs(
    tmp_path, monkeypatch
):
    """Round-6 review (6): the checked copy beside the run inherited the folder's ACL, so another
    account could swap it before RF-DETR read it. mkdtemp's 0o700 is a private ACL on Windows
    only from Python 3.13 (measured on the server: SYSTEM, Administrators, OWNER RIGHTS only),
    so an older Python on Windows is refused before any copy is made."""
    import sys

    from training.cli import detr_arms

    w = tmp_path / "weights.pth"
    w.write_bytes(b"w")
    monkeypatch.setattr(detr_arms, "require_published_run", lambda *a, **k: "d")
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sys, "version_info", (3, 12, 9))
    with pytest.raises(SystemExit, match="Python 3.13"):
        with detr_arms.checked_weights(w):
            pass
    assert not list(tmp_path.glob("*.checked-*"))
    monkeypatch.setattr(sys, "version_info", (3, 13, 12))
    with detr_arms.checked_weights(w) as (path, digest):
        assert open(path, "rb").read() == b"w" and digest == "d"
    assert not list(tmp_path.glob("*.checked-*"))  # removed after


def test_default_initializers_are_pinned_by_digest(tmp_path, monkeypatch):
    # Codex round 8 #6: a local directory named like the D-FINE hub id shadowed it, the hub
    # revision floated, and RF-DETR built without weights opened its cache unchecked
    import types

    hub = da.DFINE_HUB_BASE
    pin = da.PRETRAINED_HUB_MODELS[hub]
    assert len(pin["revision"]) == 40 and "model.safetensors" in pin["sha256"]
    snap = tmp_path / "snap" / pin["revision"]
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}")
    (snap / "model.safetensors").write_bytes(b"dfine")
    asked = []

    def fake_snapshot(src):
        asked.append(src)
        return snap

    monkeypatch.setattr(da, "_hub_snapshot", fake_snapshot)
    with pytest.raises(SystemExit, match="not the pinned bytes"):
        with da.checked_model_source(hub):
            pass
    for name, data in (
        ("model.safetensors", b"dfine"),
        ("config.json", b"{}"),
        ("preprocessor_config.json", None),
    ):
        if data is None:  # a pinned file the snapshot lacks is refused
            with pytest.raises(
                SystemExit, match="preprocessor_config.json is not the pinned"
            ):
                with da.checked_model_source(hub):
                    pass
            data = b"{}"
            (snap / name).write_bytes(data)
        monkeypatch.setitem(pin["sha256"], name, hashlib.sha256(data).hexdigest())
    assert set(pin["sha256"]) == {
        "model.safetensors",
        "config.json",
        "preprocessor_config.json",
    }
    with da.checked_model_source(hub) as got:
        assert (
            Path(got) != snap
            and (Path(got) / "model.safetensors").read_bytes() == b"dfine"
        )
        (snap / "model.safetensors").write_bytes(b"swapped")  # after the check
        assert (Path(got) / "model.safetensors").read_bytes() == b"dfine"
    assert not Path(got).exists() and asked == [hub, hub, hub]
    # a local directory with the hub id's name is refused, never loaded in its place
    monkeypatch.chdir(tmp_path)
    (tmp_path / hub).mkdir(parents=True)
    with pytest.raises(SystemExit, match="loaded in its place"):
        with da.checked_model_source(hub):
            pass

    # RF-DETR's default weights come from rfdetr's own cache dir, through checked_weights
    cache = tmp_path / "rfcache"
    cache.mkdir()
    mw = types.ModuleType("rfdetr.assets.model_weights")
    mw.get_model_cache_dir = lambda: str(cache)
    for name, mod in (
        ("rfdetr", types.ModuleType("rfdetr")),
        ("rfdetr.assets", types.ModuleType("rfdetr.assets")),
        ("rfdetr.assets.model_weights", mw),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    with pytest.raises(SystemExit, match="not in its cache"):
        da.rfdetr_default_weights("Small")
    with pytest.raises(SystemExit, match="no pinned default"):
        da.rfdetr_default_weights("Nano")
    (cache / "rf-detr-small.pth").write_bytes(b"not the pinned small")
    path = da.rfdetr_default_weights("Small")
    assert path == str(cache / "rf-detr-small.pth")
    with pytest.raises(SystemExit, match="not RF-DETR Small's pinned default"):
        with da.checked_default_weights("Small"):
            pass
    # Codex round 9 #4: a PUBLISHED checkpoint copied into the cache under the default's name
    # passed the publication rule; the default path takes only the pinned bytes
    run = tmp_path / "pubrun"
    run.mkdir()
    (run / "rf-detr-small.pth").write_bytes(b"published, not the default")
    (cache / "rf-detr-small.pth").write_bytes(b"published, not the default")
    with pytest.raises(SystemExit, match="pinned default"):
        with da.checked_default_weights("Small"):
            pass
    monkeypatch.setitem(
        da.RFDETR_DEFAULT_WEIGHTS,
        "Small",
        (
            "rf-detr-small.pth",
            hashlib.sha256(b"published, not the default").hexdigest(),
        ),
    )
    with da.checked_default_weights("Small") as (p, digest):
        assert Path(p).read_bytes() == b"published, not the default"
        assert Path(p) != cache / "rf-detr-small.pth"  # a private copy
    assert not Path(p).exists()
    for f, needle in (
        (
            "training/cli/detr_arms.py",
            "else checked_default_weights(a.variant)",
        ),
        (
            "training/cli/clean_label_proposals.py",
            "path, sha = stack.enter_context(checked_default_weights(variant))",
        ),
        (
            "training/cli/device_bench.py",
            "else checked_default_weights(variant)\n        )\n        with cm as",
        ),
        (
            "training/cli/device_bench.py",
            "checked_model_source(a.weights or DFINE_HUB_BASE)",
        ),
    ):
        assert needle in (Path(__file__).parent.parent / f).read_text(encoding="utf-8")


def test_a_checkpoint_that_holds_no_tensors_is_never_published(tmp_path):
    # Codex round 8 #8: empty weights were refused, but non-empty bytes that are no
    # checkpoint still published. Publication now loads every weights file first.
    f = tmp_path / "best.pth"
    f.write_bytes(b"x")
    ok = {"model": {"a": np.zeros(2), "b": np.zeros(1)}, "args": object()}
    assert da.require_loadable_weights(f, loader=lambda p: ok) == 2
    for bad in ({}, {"model": {}}, {"model": {"a": "not a tensor"}}, ["junk"], None):
        with pytest.raises(ValueError, match="holds no tensors"):
            da.require_loadable_weights(f, loader=lambda p, b=bad: b)

    def unreadable(p):
        raise RuntimeError("invalid load key")

    with pytest.raises(RuntimeError):
        da.require_loadable_weights(f, loader=unreadable)
    src = Path("training/cli/detr_arms.py").read_text(encoding="utf-8")
    assert "require_loadable_weights(staging / k)" in src
    assert 'why, err = f"a checkpoint does not load: {e}", e' in src


def test_tiles_of_older_lineage_and_a_non_coco_init_are_refused(tmp_path):
    # round 12 (Codex r11 #4): a tile set built before round 12's guarded resolver, or under
    # an older held-out list, is refused; train-yolox starts only from the COCO weights
    t = _tiles(tmp_path)
    m = json.loads((t / da.MANIFEST).read_text())
    for bad, msg in (
        (
            {k: v for k, v in m.items() if k != "tile_lineage"},
            "built under lineage None",
        ),
        ({**m, "held_out_games_sha256": "0" * 64}, "held-out list"),
    ):
        (t / da.MANIFEST).write_text(json.dumps(bad))
        with pytest.raises((SystemExit, dd.ExcludedTargetError), match=msg):
            da.verify_tile_manifest(t)
    src = Path("training/cli/detr_arms.py").read_text(encoding="utf-8")
    assert "if a.expect_init_sha != COCO_INIT_SHA256:" in src
    assert '"tile_lineage": TILE_LINEAGE,' in src


def test_lowres_dump_must_be_full_fp32_on_the_gate_grid():
    a = type(
        "A", (), {"expect_grid": 4, "ko_guard_s": 15.0, "grid_anchor": "segment"}
    )()
    good = {"frames": "active", "stride": 4, "burst": 1, "max_frames": None,
            "grid_anchor": "segment", "no_tf32": True, "ko_guard_s": 15.0}  # fmt: skip
    assert tps.lowres_args_problem(good, a) is None
    # a dump made with TF32 allowed is not the fp32 tile-picker the experiment measures
    assert "no_tf32" in tps.lowres_args_problem({**good, "no_tf32": False}, a)
    no_flag = {k: v for k, v in good.items() if k != "no_tf32"}
    assert "no_tf32" in tps.lowres_args_problem(no_flag, a)
    assert tps.lowres_args_problem({**good, "grid_anchor": "kickoff"}, a)
    assert tps.lowres_args_problem({**good, "ko_guard_s": 10.0}, a)


def test_train_precision_sets_and_records_the_float_modes():
    torch = pytest.importorskip("torch")

    saved = (torch.get_float32_matmul_precision(),
             torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)  # fmt: skip
    try:
        torch.backends.cudnn.allow_tf32 = True  # torch's default
        rec = da.train_precision("fp32", "cpu")
        assert (
            rec["mode"] == "fp32" and rec["autocast"] is None and rec["tf32"] is False
        )
        assert torch.get_float32_matmul_precision() == "highest"
        assert not torch.backends.cuda.matmul.allow_tf32
        assert not torch.backends.cudnn.allow_tf32
        # bf16 only on a CUDA GPU that supports it, never a silent CPU or fp16 fallback
        with pytest.raises(SystemExit, match="bf16"):
            da.train_precision("bf16", "cpu")
        with pytest.raises(SystemExit, match="one of"):
            da.train_precision("fp16", "cpu")
    finally:
        torch.set_float32_matmul_precision(saved[0])
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved[
            1:
        ]


def test_a_later_replay_stage_reads_only_rows_from_this_input_set(tmp_path):
    a = type("A", (), {"expect_cands_sha": "c1,c2", "expect_grid": 4, "ko_guard_s": 15.0,
                       "grid_anchor": "segment", "expect_lowres_weights_sha": "w"})()  # fmt: skip
    tracked = {"args": {"expect_cands_sha": "c1,c2", "expect_grid": 4, "ko_guard_s": 15.0,
                        "grid_anchor": "segment", "expect_lowres_weights_sha": None},
               "inputs_sha256": {"g/game.json": "gj"}}  # fmt: skip
    assert tps.prior_inputs_problem(tracked, a, "gj") is None  # 5a read no low-res dump
    assert "game.json" in tps.prior_inputs_problem(tracked, a, "other")
    for k, v in (("expect_cands_sha", "c1,c3"), ("expect_grid", 8), ("ko_guard_s", 10.0),
                 ("grid_anchor", "kickoff"), ("expect_lowres_weights_sha", "w2")):  # fmt: skip
        prior = {**tracked, "args": {**tracked["args"], k: v}}
        assert k in tps.prior_inputs_problem(prior, a, "gj"), k
    # end to end: a finished file whose inputs record is of another candidate set is refused
    p = tmp_path / "tracked.jsonl"
    _finished_file(p, [{"game": "g", "policy": "full"}], tracked["args"])
    ins = json.loads(Path(str(p) + ".inputs.json").read_text())
    ins["inputs_sha256"] = {"g/game.json": "gj"}
    Path(str(p) + ".inputs.json").write_text(json.dumps(ins))
    assert len(tps.read_policy_rows([str(p)], "g", a, "gj")) == 1
    ins["args"]["expect_cands_sha"] = "c9,c9"
    Path(str(p) + ".inputs.json").write_text(json.dumps(ins))
    with pytest.raises(SystemExit, match="other inputs"):
        tps.read_policy_rows([str(p)], "g", a, "gj")


def _short_run(mode, recall, loss, **over):
    args = {
        "tiles": f"o_{mode}.tiles-{len(mode)}",  # each run's own private copy
        "epochs": 5,
        "batch": 16,
        "precision": mode,
        "out": f"o_{mode}",
    }
    manifest = {"annotations_sha256": {"train": "a", "valid": "v"},
                "images_sha256": {"train": "i", "valid": "j"}}  # fmt: skip
    meta = {"precision": {"mode": mode}, "train_ann_sha256": "a", "valid_ann_sha256": "v",
            "coco_init_sha256": "c", "input": 640, "args": args,
            "tiles": f"o_{mode}.tiles-{len(mode)}", "tile_manifest": manifest}  # fmt: skip
    eps = [{"epoch": e, "loss": round(loss, 3), "loss_exact": loss,
            "val_recall_exact": recall} for e in range(1, 6)]  # fmt: skip
    return {"complete": True, "partial": False, "stopped_by_time_cap": False,
            "epochs": eps, "meta": meta} | over  # fmt: skip


def test_precision_check_applies_the_declared_tolerance():
    f32 = _short_run("fp32", 0.80, 2.00)
    assert (
        da.precision_check(f32, _short_run("bf16", 0.775, 2.09))["use"] == "bf16"
    )  # edges
    assert da.precision_check(f32, _short_run("bf16", 0.769, 2.0))["use"] == "fp32"
    assert da.precision_check(f32, _short_run("bf16", 0.80, 2.11))["use"] == "fp32"
    assert da.precision_check(f32, _short_run("bf16", 0.80, 1.89))["use"] == "fp32"
    # anything that cannot be evaluated refuses, never a silent choice
    with pytest.raises(SystemExit, match="precision"):
        da.precision_check(f32, _short_run("fp32", 0.8, 2.0))
    with pytest.raises(SystemExit, match="partial"):
        da.precision_check(f32, _short_run("bf16", 0.8, 2.0, partial=True))
    bad = _short_run("bf16", 0.8, 2.0)
    bad["meta"]["args"]["batch"] = 8
    with pytest.raises(SystemExit, match="batch"):
        da.precision_check(f32, bad)
    bad = _short_run("bf16", 0.8, 2.0)
    bad["epochs"] = bad["epochs"][:4]
    with pytest.raises(SystemExit, match="epoch 5"):
        da.precision_check(f32, bad)


def test_validation_is_full_fp32_in_bf16_mode():
    torch = pytest.importorskip("torch")

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    with da._fp32_math():
        assert torch.get_float32_matmul_precision() == "highest"
        assert not torch.backends.cuda.matmul.allow_tf32
        assert not torch.backends.cudnn.allow_tf32
    assert torch.backends.cudnn.allow_tf32 and torch.backends.cuda.matmul.allow_tf32
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    src = Path("training/cli/detr_arms.py").read_text(encoding="utf-8")
    assert "with _fp32_math():  # validation is full fp32" in src


def test_precision_check_at_the_real_boundaries():
    """Review round 5a: the declared pair (same source tiles, two private copies) is evaluated,
    never refused for its copy paths; other tile pixels are refused; the 5% limit is applied
    to the stored values exactly (1.61 vs 1.6905000000000001 is just over it)."""
    f32 = _short_run("fp32", 0.80, 1.61)
    assert (
        f32["meta"]["args"]["tiles"]
        != _short_run("bf16", 0.8, 1.61)["meta"]["args"]["tiles"]
    )
    res = da.precision_check(f32, _short_run("bf16", 0.80, 1.6905000000000001))
    assert res["loss_ok"] is False and res["use"] == "fp32"
    assert da.precision_check(f32, _short_run("bf16", 0.80, 1.69))["use"] == "bf16"
    assert da.precision_check(f32, _short_run("bf16", 0.80, 1.61))["use"] == "bf16"
    other = _short_run("bf16", 0.80, 1.61)
    other["meta"]["tile_manifest"] = {**other["meta"]["tile_manifest"],
                                      "images_sha256": {"train": "X", "valid": "j"}}  # fmt: skip
    with pytest.raises(SystemExit, match="other tiles"):
        da.precision_check(f32, other)


def test_precision_check_cli_exits_0_or_3_on_the_declared_pair(tmp_path):
    import subprocess

    for loss16, want in ((1.62, 0), (1.70, 3)):
        p32, p16 = tmp_path / f"a{want}.json", tmp_path / f"b{want}.json"
        p32.write_text(json.dumps(_short_run("fp32", 0.8, 1.61)))
        p16.write_text(json.dumps(_short_run("bf16", 0.8, loss16)))
        r = subprocess.run(
            [sys.executable, "-m", "training.cli.detr_arms", "precision-check",
             "--fp32-log", str(p32), "--bf16-log", str(p16),
             "--out", str(tmp_path / f"r{want}.json")],
            capture_output=True, text=True,
        )  # fmt: skip
        assert r.returncode == want, r.stderr


def test_expect_gpu_is_checked_on_the_run_device_before_any_tile_is_read(
    tmp_path, monkeypatch
):
    torch = pytest.importorskip("torch")
    seen = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "get_device_name", lambda d=None: seen.append(d) or "Other GPU"
    )
    a = SimpleNamespace(out=str(tmp_path / "run"), tiles=str(tmp_path / "t"),
                        device="cuda:1", expect_gpu="NVIDIA GeForce RTX 4070 Laptop GPU")  # fmt: skip
    monkeypatch.setattr(
        da,
        "verify_tile_manifest",
        lambda p: pytest.fail("tiles read before the GPU check"),
    )
    with pytest.raises(SystemExit, match="Other GPU"):
        da.train_on_unchanged_tiles(lambda a: None, a)
    assert seen == [torch.device("cuda:1")]
    assert not list(tmp_path.iterdir())  # no copy, no staging
