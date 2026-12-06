"""The YOLOX trainer refuses tile sets not built against the current exclusion list."""

import json

import pytest

from training.cli import detr_arms as da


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
    t = _tiles(tmp_path, da._exclusion_record())
    assert da.verify_tile_manifest(t)["excluded_targets"]["n_targets"] == 42


def test_missing_manifest_refused(tmp_path):
    with pytest.raises(SystemExit, match="no build_manifest"):
        da.verify_tile_manifest(tmp_path)


def test_stale_exclusion_list_refused(tmp_path):
    rec = da._exclusion_record() | {"sha256": "0" * 64}
    with pytest.raises(SystemExit, match="rebuild the tiles"):
        da.verify_tile_manifest(_tiles(tmp_path, rec))


def test_edited_annotations_refused(tmp_path):
    t = _tiles(tmp_path, da._exclusion_record())
    (t / "train" / "_annotations.coco.json").write_text("{}")
    with pytest.raises(SystemExit, match="annotations changed"):
        da.verify_tile_manifest(t)
