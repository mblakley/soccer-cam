"""A selection can remove previously admitted rows but cannot insert examples."""

import json
from hashlib import sha256

import pytest

from training.experiments.hare.train import reviewed_crops, select_training_items


def test_selection_retains_native_indices_and_fails_closed(tmp_path):
    gid = "training_fixture"
    folder = tmp_path / gid
    folder.mkdir()
    items = [{"game": gid, "role": "train", "i": i} for i in (0, 1, 3)]
    rows = folder / "samples.jsonl"
    rows.write_bytes(b"".join(json.dumps(row).encode() + b"\n" for row in items))
    info = {
        "role": "train",
        "samples": 3,
        "samples_jsonl_sha256": sha256(rows.read_bytes()).hexdigest(),
    }
    man = {
        "games": {gid: info, "elsewhere": {"role": "test"}},
        "holdout": {"games": ["elsewhere"]},
    }
    manifest = tmp_path / "manifest.json"
    manifest.write_bytes(json.dumps(man).encode())
    path = tmp_path / "subset.json"

    def select(keep, pin=None, **more):
        path.write_bytes(
            json.dumps(
                {
                    "schema": "hare_training_selection/1",
                    "dataset_manifest_sha256": pin
                    or sha256(manifest.read_bytes()).hexdigest(),
                    "keep": keep,
                    **more,
                }
            ).encode()
        )
        return select_training_items(tmp_path, man, items, path)

    subset, digest = select({gid: [0, 3]})
    assert subset == [items[0], items[2]]
    assert digest == sha256(path.read_bytes()).hexdigest()
    more, _ = select({gid: [0, 3]}, again={gid: {"3": 2}})
    assert more == [items[0], items[2], items[2], items[2]]
    for wrong in ({"1": 1}, {"3": 0}, {"3": 1.5}):  # not kept, or no number of times
        with pytest.raises(SystemExit, match="more often"):
            select({gid: [0, 3]}, again={gid: wrong})
    for bad in ([], [True], [-1], [1, 1], [3, 0], [2], [0, 5]):
        with pytest.raises(SystemExit):
            select({gid: bad})
    with pytest.raises(SystemExit):
        select({gid: [1], "elsewhere": [1]})
    with pytest.raises(SystemExit):
        select({gid: [1]}, "wrong")
    rows.write_bytes(rows.read_bytes() + b"\n")
    with pytest.raises(SystemExit):
        select({gid: [1]})


def test_reviewed_views_keep_the_ball_and_reject_ambiguous_negatives():
    truth = {
        "game": "match",
        "i": 3,
        "seg": "a",
        "f": 1,
        "t": 401,
        "kind": "ball",
        "label": "human",
        "role": "train",
        "ball_store": [256, 256],
        "window": [0, 0],
    }
    empty = truth | {
        "i": 4,
        "kind": "empty",
        "label": None,
        "window": [700, 0],
        "ball_store": None,
    }
    spec = {"store": 512}
    neg = {
        "game": "match",
        "t": 401,
        "seg": "a",
        "f": 1,
        "sample": 4,
        "human_sample": 3,
        "kind": "empty",
        "origin": [0, 0],
        "size": 256,
        "target_source_xy": [820, 120],
    }
    rival = neg | {
        "kind": "rival",
        "sample": 3,
        "origin": [128, 128],
        "target_source_xy": [200, 256],
    }
    rows = [truth, empty]
    assert reviewed_crops(rows, [neg], spec)[1]["reviewed_view"] == (256, (0, 0))
    result = reviewed_crops(rows, [rival], spec)
    assert result[0]["ball_store"] == truth["ball_store"]
    assert len(result) == 2 and all("reviewed_view" not in r for r in rows)
    for reviews in (
        [rival, neg],
        [neg | {"t": 10}],
        [neg | {"origin": [-4, 0]}],
        [neg | {"human_sample": 4}],
        [rival | {"kind": "empty"}],
        [rival | {"origin": [0, 0]}],
        [rival | {"target_source_xy": [255, 255]}],
    ):
        with pytest.raises(SystemExit):
            reviewed_crops(rows, reviews, spec)
    with pytest.raises(SystemExit):
        reviewed_crops([truth | {"label": "reference"}, empty], [neg], spec)
