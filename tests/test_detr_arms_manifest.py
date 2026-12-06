"""Guards on the YOLOX experiment's inputs and outputs (EXP-BALL-81, REVIEW-CHECKLIST)."""

import io
import json
import sys

import pytest

from training.cli import clean_label_proposals as clp
from training.cli import detr_arms as da
from training.cli import tile_policy_sim as tps
from training.data_prep import reference_label_dataset as dd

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
        "provenance": "CLEAN",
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
    with pytest.raises(SystemExit, match="gate game"):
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


def test_yolox_checkpoint_needs_completion_record(tmp_path):
    w = tmp_path / "best.pth"
    w.write_bytes(b"weights")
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
    with pytest.raises(SystemExit, match="no marker"):
        clp._finish_proposals(out, meta, {"complete": False}, [10, 14])
    assert not meta.exists()
    clp._finish_proposals(out, meta, {"complete": False}, [10])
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


def _fake_rfdetr(monkeypatch):
    """The rfdetr package with its model class stubbed (no weights load, no inference)."""
    import types

    class RFDETRSmall:
        def __init__(self, pretrain_weights=None, device=None):
            self.device = device or "cpu"

        def predict(self, imgs, threshold):
            return []

    mod = types.ModuleType("rfdetr")
    mod.RFDETRSmall = RFDETRSmall
    assets = types.ModuleType("rfdetr.assets")
    coco = types.ModuleType("rfdetr.assets.coco_classes")
    coco.COCO_CLASSES = {37: "sports ball"}
    for name, m in (
        ("rfdetr", mod),
        ("rfdetr.assets", assets),
        ("rfdetr.assets.coco_classes", coco),
    ):
        monkeypatch.setitem(sys.modules, name, m)


def test_rfdetr_labeler_records_its_producer(tmp_path, monkeypatch):
    import hashlib

    _fake_rfdetr(monkeypatch)
    w = tmp_path / "checkpoint_best_ema.pth"
    w.write_bytes(b"weights")
    lab = clp.RFDETRLabeler(0.05, str(w), "Small")
    p = lab.provenance
    assert p["labeler"] == "rfdetr" and p["variant"] == "Small" and p["floor"] == 0.05
    assert p["weights_sha256"] == hashlib.sha256(b"weights").hexdigest()
    assert p["weights"] == str(w) and p["device"] == "cpu"
    assert clp.RFDETRLabeler(0.05, None, "Small").provenance["pretrained_default"]


def test_library_weights_changed_during_load_refused(tmp_path):
    w = tmp_path / "w.pth"
    w.write_bytes(b"a")
    sha = clp.weights_sha256(str(w))
    w.write_bytes(b"b")
    with pytest.raises(SystemExit, match="changed while the model loaded"):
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


def test_tiles_changed_during_training_fail_the_run(tmp_path, monkeypatch):
    from types import SimpleNamespace

    states = iter([({"m": 1}, {}), ({"m": 2}, {})])
    monkeypatch.setattr(da, "verify_tile_manifest", lambda p: next(states))
    ran = []
    a = SimpleNamespace(tiles=str(tmp_path), out=str(tmp_path / "run"))
    with pytest.raises(SystemExit, match="changed during training"):
        da.train_on_unchanged_tiles(lambda a: ran.append(1), a)
    assert ran == [1]
    states = iter([({"m": 1}, {}), ({"m": 1}, {})])
    da.train_on_unchanged_tiles(lambda a: ran.append(2), a)
