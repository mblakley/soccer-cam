import json

import numpy as np
import pytest

from training.cli import build_label_review_set as b

SEGS = [
    {"seg": "a", "frames": 100, "global_offset": 0},
    {"seg": "b", "frames": 100, "global_offset": 100},
]


def test_plan_frames_maps_segments_and_clips_neighbours():
    wanted, where = b.plan_frames([105, 2], SEGS, 3)
    assert where == {2: ("a", 2), 105: ("b", 5)}
    assert wanted == [0, 1, 2, 3, 4, 5, 102, 103, 104, 105, 106, 107, 108]
    with pytest.raises(SystemExit):
        b.plan_frames([500], SEGS, 3)


def test_build_writes_set_without_hints(tmp_path):
    game = tmp_path / "game"
    game.mkdir()
    (game / "game.json").write_text(
        json.dumps({"segments": SEGS, "field_polygon": [[0, 0], [9, 0], [9, 9]]})
    )

    def fake(_dir, _segs, wanted, rot, hwaccel):
        assert rot == 0 and not hwaccel
        for g in wanted:
            yield g, np.full((20, 30, 3), g % 250, np.uint8)

    m = b.build(
        "g",
        game,
        "s",
        [50, 120],
        tmp_path / "sets",
        tmp_path / "ctx",
        tmp_path / "scratch",
        radius=2,
        frame_iter=fake,
    )
    assert m["n_frames"] == 2 and m["priority"] == 1 and m["review_all"]
    assert all(f["hint_x"] is None and not f["seeded"] for f in m["frames"])
    assert (m["src_w"], m["src_h"]) == (30, 20)
    assert json.loads((tmp_path / "sets/s/manifest.json").read_text()) == m
    assert (tmp_path / "sets/s/strips/f000120.jpg").exists()
    idx = json.loads((tmp_path / "ctx/s/index.json").read_text())
    assert idx["frames"] == [48, 49, 51, 52, 118, 119, 121, 122]
    assert not (tmp_path / "scratch/label_review_s").exists()
