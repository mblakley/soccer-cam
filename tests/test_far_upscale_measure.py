"""Far-upscale measures: arm rows, far recall and false rows, and splicing rows into a dense half."""

import json

import numpy as np

from training.cli import far_upscale_measure as fum

POLYGON = np.asarray([[100, 1000], [3700, 1000], [2900, 300], [1100, 300]], np.float32)


class FlatGeometry:
    """Every point expects a ball ``d`` px across."""

    def __init__(self, d):
        self.d = d

    def expected_ball_diameter_px(self, xy):
        return np.full(len(np.asarray(xy).reshape(-1, 2)), self.d, float)


ENTRY = {
    "native": [[1005, 400, 0.2, 6], [3000, 500, 0.6, 6]],
    "far": [[1002, 401, 0.7, 6], [1006, 402, 0.4, 6]],
}


def test_far2x_merges_native_and_far_rows_as_b_merges_tiles():
    assert fum.arm_rows(ENTRY, "native") == [(1005, 400, 0.2, 6), (3000, 500, 0.6, 6)]
    rows = fum.arm_rows(ENTRY, "far2x")
    # the three rows near (1004, 401) are one place within 12 px: the most confident stays
    assert rows == [(1002, 401, 0.7, 6), (3000, 500, 0.6, 6)]


def test_measure_counts_far_hits_and_false_rows():
    doc = {"rows": {"100": ENTRY, "104": {"native": [], "far": []}}}
    labels = {100: (1000.0, 400.0), 104: (2000.0, 600.0), 108: (5.0, 5.0)}
    out = fum.measure(doc, labels, FlatGeometry(6.0), POLYGON, 8.0)
    native, far2x = out["native"], out["far2x"]
    # frame 108 has no entry in the rows file
    assert native["far_rows"] == far2x["far_rows"] == 2
    assert (native["far_hits_0.3"], far2x["far_hits_0.3"]) == (0, 1)
    assert (native["hits_0.3"], far2x["hits_0.3"]) == (0, 1)
    assert (native["far_hits_0.5"], far2x["far_hits_0.5"]) == (0, 1)
    assert native["far_best_median"] == 0.1  # median of 0.2 and 0.0
    assert (far2x["under_14px_rows"], far2x["under_14px_hits_0.3"]) == (2, 1)
    # the 0.6 row at (3000, 500) is inside the outline and far from frame 100's label
    assert native["false_rows_per_frame"] == far2x["false_rows_per_frame"] == 0.5


def test_measure_leaves_near_balls_out_of_far_recall():
    doc = {"rows": {"100": ENTRY}}
    out = fum.measure(doc, {100: (1000.0, 400.0)}, FlatGeometry(20.0), POLYGON, 8.0)
    assert out["native"]["far_rows"] == 0
    assert out["native"]["under_14px_rows"] == 0  # 20 px is not under 14
    assert out["native"]["false_rows_per_frame"] == 0.0  # no point is in the far band


def test_splice_replaces_only_the_rows_file_frames(tmp_path):
    dense = tmp_path / "h1"
    (dense / "blocks").mkdir(parents=True)
    (dense / "source.json").write_text(
        json.dumps({"dimensions": [3840, 1080], "global_offset": 100, "stride": 4})
    )
    (dense / "result.json").write_text("{}")
    ball = np.zeros((3, 12, 5), np.float32)
    ball[:, 0, 2] = 0.9
    np.savez_compressed(
        dense / "blocks" / "frames-000000.npz",
        pts=np.arange(12),
        ball=ball,
        people=np.zeros((0, 4), np.float32),
        person_index=np.zeros(4, np.int32),
    )
    doc = {"rows": {"104": ENTRY}}
    written = fum.splice(doc, dense, tmp_path / "out", POLYGON)
    assert written == {"native": 1, "far2x": 1}
    with np.load(tmp_path / "out" / "far2x" / "blocks" / "frames-000000.npz") as data:
        out = data["ball"]
    assert np.array_equal(out[0], ball[0]) and np.array_equal(out[2], ball[2])
    assert np.allclose(out[1, 0, :3], [1002 / 3840, 401 / 1080, 0.7])
    assert np.allclose(out[1, 1, :3], [3000 / 3840, 500 / 1080, 0.6])


def test_far_set_balls_are_the_ones_a_person_placed(tmp_path):
    path = tmp_path / "labels.json"
    labels = [
        {"frame_idx": 100, "action": "ball", "x": 10.0, "y": 20.0, "source": "human"},
        {"frame_idx": 102, "action": "ball", "x": 1.0, "y": 2.0, "source": "model"},
        {"frame_idx": 104, "action": "not_visible", "x": None, "y": None},
        {"frame_idx": 108, "action": "obscured", "x": 5.0, "y": 6.0, "source": "human"},
    ]
    path.write_text(json.dumps({"labels": labels}))
    assert fum.set_ball_positions(path) == {100: (10.0, 20.0)}


def test_human_rows_maps_segment_frames_to_global_and_keeps_the_last_row(tmp_path):
    game = {
        "segments": [
            {"seg": "a", "global_offset": 0},
            {"seg": "b", "global_offset": 500},
        ]
    }
    lines = [
        {"_meta": {"schema": "ball_labels/1"}},
        {"seg": "b", "f": 7, "a": "ball", "p": [1, 2], "src": "human"},
        {"seg": "b", "f": 7, "a": "ball", "p": [3, 4], "src": "human"},
        {"seg": "b", "f": 7, "a": "ball", "p": [8, 9], "src": "model"},
        {"seg": "a", "f": 9, "a": "not_visible", "src": "human"},
        {"seg": "a", "f": 3, "a": "ball", "p": [5, 6], "src": "human"},
    ]
    path = tmp_path / "ball_labels.jsonl"
    path.write_text("".join(json.dumps(x) + "\n" for x in lines))
    assert fum.human_rows(path, game) == {507: (3.0, 4.0), 3: (5.0, 6.0)}
