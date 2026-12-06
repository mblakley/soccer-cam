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


def _tiles(tmp_path, record=None, holdout=da.GATE_GAMES, image_game=None):
    m = {
        "tile": da.TILE,
        "args": {"games": GAMES, "val": VAL, "holdout": list(holdout)},
        "excluded_targets": record or da._exclusion_record(),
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
    assert m["excluded_targets"]["n_targets"] == 22
    assert set(data) == {"train", "valid"}


def test_missing_manifest_refused(tmp_path):
    with pytest.raises(SystemExit, match="no build_manifest"):
        da.verify_tile_manifest(tmp_path)


def test_stale_exclusion_list_refused(tmp_path):
    rec = da._exclusion_record() | {"sha256": "0" * 64}
    with pytest.raises(SystemExit, match="rebuild the tiles"):
        da.verify_tile_manifest(_tiles(tmp_path, rec))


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
    log = {"complete": True, "best_sha256": "0" * 64}
    (tmp_path / "train_log.json").write_text(json.dumps(log))
    with pytest.raises(SystemExit, match="not the checkpoint"):
        clp.yolox_checkpoint(str(w))
    log["best_sha256"] = da._sha256(w)
    (tmp_path / "train_log.json").write_text(json.dumps(log))
    assert clp.yolox_checkpoint(str(w))[1] == log["best_sha256"]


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
    with pytest.raises(SystemExit, match="exists"):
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
