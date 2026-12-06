"""The YOLOX trainer refuses tile sets not built against the current exclusion list."""

import json

import pytest

from training.cli import detr_arms as da
from training.data_prep import reference_label_dataset as dd


def _applied():
    ex = dd.TargetExclusions()
    ex.start_game({})  # a build that loaded no listed game
    ex.finish_game()
    return da._exclusion_record(ex)


def _tiles(tmp_path, record):
    for s in ("train", "valid"):
        (tmp_path / s).mkdir()
        (tmp_path / s / "_annotations.coco.json").write_text(json.dumps({"s": s}))
    m = {
        "excluded_targets": record,
        "annotations_sha256": {
            s: da._sha256(tmp_path / s / "_annotations.coco.json")
            for s in ("train", "valid")
        },
    }
    (tmp_path / da.MANIFEST).write_text(json.dumps(m))
    return tmp_path


def test_current_exclusion_list_passes(tmp_path):
    t = _tiles(tmp_path, _applied())
    assert da.verify_tile_manifest(t)["excluded_targets"]["n_targets"] == 42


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
    t = _tiles(tmp_path, _applied())
    (t / "train" / "_annotations.coco.json").write_text("{}")
    with pytest.raises(SystemExit, match="annotations changed"):
        da.verify_tile_manifest(t)
