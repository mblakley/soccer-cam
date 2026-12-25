"""Far-band person rows: merging tile boxes into stored rows, and the dense-half rewrite the clip
framer reads back."""

import json
from argparse import Namespace
from fractions import Fraction

import numpy as np
import pytest

from training.cli import far_person_rows as fpr

POLYGON = np.asarray([[100, 1000], [3700, 1000], [2900, 400], [1100, 300]], np.float32)


def test_merge_keeps_stored_boxes_and_adds_only_new_people():
    stored = [
        [100, 100, 140, 200],
        [102, 105, 141, 198],
    ]  # overlapping stored boxes both stay
    tiles = [
        (101, 101, 140, 201, 0.9),  # the same person as a stored box
        (500, 100, 530, 160, 0.5),
        (501, 101, 531, 161, 0.8),  # the same new person, more confident
    ]
    out = fpr.merge(stored, tiles)
    assert out[:2] == [[100, 100, 140, 200], [102, 105, 141, 198]]
    assert out[2:] == [[501.0, 101.0, 531.0, 161.0]]


def _dense(tmp_path, updates):
    half = tmp_path / "h1"
    (half / "blocks").mkdir(parents=True)
    src = {
        "source_sha_expected": "ab" * 32,
        "global_offset": 1000,
        "frames": 4 * updates,
        "stride": 4,
        "time_base": "1/150000",
        "dimensions": [3840, 1080],
        "field": POLYGON.tolist(),
    }
    res = {
        "frames": 4 * updates,
        "updates": updates,
        "verified_source_sha": "ab" * 32,
    }
    (half / "source.json").write_text(json.dumps(src))
    (half / "result.json").write_text(json.dumps(res))
    people = [[[10 * u, 500, 10 * u + 40, 600]] for u in range(updates)]
    np.savez_compressed(
        half / "blocks" / "frames-000000.npz",
        pts=np.arange(4 * updates, dtype=np.int64) * 7500 + 1,
        ball=np.random.default_rng(0).random((updates, 12, 5)).astype(np.float32),
        people=np.asarray([b for p in people for b in p], np.float32),
        person_index=np.arange(updates + 1, dtype=np.int32),
    )
    return half


def test_dense_half_rewrite_loads_in_the_clip_framer(tmp_path, monkeypatch):
    clip_framer = pytest.importorskip("training.cli.clip_framer")  # needs scipy
    updates = 3
    half = _dense(tmp_path, updates)
    frame = np.zeros((1080, 3840, 3), np.uint8)
    seen = []

    def fake_clip(clip, wanted, vrot):
        assert vrot == 0
        for local in sorted(wanted):
            yield wanted[local], frame

    def fake_tiles(img, session, origins, tile):
        seen.append(tile)
        return [(2000, 350, 2020, 400, 0.7), (5, 500, 45, 600, 0.9)]

    monkeypatch.setattr(fpr, "iter_frames_from_clip", fake_clip)
    monkeypatch.setattr(fpr, "tile_boxes", fake_tiles)
    monkeypatch.setattr(fpr, "_sha256", lambda path: "ab" * 32)
    stored = (np.arange(4 * updates) * 7500 + 1).tolist()
    monkeypatch.setattr(
        fpr, "clip_presentation_pts", lambda clip: (stored, Fraction(1, 150000))
    )
    out = tmp_path / "h1-far"
    args = Namespace(dense_half=half, clip=tmp_path / "h1.mp4", output=out)
    record = {}
    tiler, result = fpr.dense_half(args, POLYGON, 0, object(), record)
    result.replace(out)

    assert seen == [fpr.TILE] * updates
    assert record["rows"] == updates
    before = clip_framer.load_dense_half(half, "g")
    after = clip_framer.load_dense_half(out, "g")
    assert after["balls"] == before["balls"]
    assert list(after["frames"]) == [1000, 1004, 1008]
    far = [2000 / 3840, 350 / 1080, 2020 / 3840, 400 / 1080]
    # the tile box near the stored player overlaps it at IoU 0.78 on rows 0 and 1, 0.45 on row 2
    for u, n_added in enumerate((1, 1, 2)):
        assert after["player_boxes"][u][0] == before["player_boxes"][u][0]
        added = after["player_boxes"][u][1:]
        assert len(added) == n_added
        assert any(np.allclose(b, far, atol=1e-6) for b in added)


def test_same_frames_needs_the_same_count_and_times(monkeypatch):
    clip = (
        [0, 25, 50, 75],
        Fraction(1, 6000),
    )  # stored at 1/150000: 0, 625, 1250, 1875
    monkeypatch.setattr(fpr, "clip_presentation_pts", lambda path: clip)
    assert fpr.same_frames("c", [0, 625, 1250, 1875], "1/150000")
    assert not fpr.same_frames("c", [0, 625, 1250], "1/150000")
    assert not fpr.same_frames("c", [0, 625, 1875, 2500], "1/150000")


def test_half_game_rows_get_the_far_players_and_a_new_count(tmp_path, monkeypatch):
    size = [3840, 1080, 3840, 1080]
    near = [2000, 500, 2040, 600]
    rows = {
        "width": 3840,
        "height": 1080,
        "frames": [8, 12],
        "balls": [[[0.5, 0.5, 0.9, 0.01, 0]]] * 2,
        "player_boxes": [[(np.asarray(near) / size).tolist()], []],
        "players_in_field": [1, 0],
    }
    path = tmp_path / "seen.json"
    path.write_text(json.dumps(rows))

    def fake_segments(folder, segments, wanted, vrot, hwaccel):
        for g in wanted:
            yield g, np.zeros((1080, 3840, 3), np.uint8)

    # one player on the far side of the field and one beside it
    monkeypatch.setattr(
        fpr,
        "tile_boxes",
        lambda *a: [(2000, 350, 2020, 420, 0.7), (5, 500, 45, 600, 0.9)],
    )
    monkeypatch.setattr(fpr, "iter_frames_from_segments", fake_segments)
    game = {"field_polygon": POLYGON.tolist(), "segments": []}
    args = Namespace(observations=path, segments_dir=tmp_path, start=8, end=16)
    record = {}
    _, out = fpr.observations(args, game, 0, object(), record)
    assert [len(b) for b in out["player_boxes"]] == [3, 2]
    assert np.allclose(np.asarray(out["player_boxes"][0][0]) * size, near)
    assert out["players_in_field"] == [2, 1]
    assert out["person_tiles"] and out["balls"] == rows["balls"]
    assert record["tile_boxes_added"] == 4

    args.end = 12
    assert not fpr.observations(args, game, 0, object(), {})[1]["person_tiles"]
