"""Film scoring: which marks count, why a ball was missed, and what is refused."""

import json

import numpy as np
import pytest

from training.experiments.hare import film_score as fs

FIELD = np.array([[0, 100], [1000, 100], [1000, 500], [0, 500]], np.float32)
ON, OFF = [500, 300], [500, 700]


def mark(t, xy, half="h1", seen=True, state="ball"):
    row = {"frame": int(t * 20), "time_s": t, "half": half, "state": state}
    return row | {"source_xy": xy, "in_frame": seen, "cause": "camera"}


def placed(*rows, answers=None):
    fs.places(list(rows), FIELD, answers or {})
    return [r.get("place") for r in rows]


def test_a_person_says_whether_a_ball_off_the_field_is_being_put_back():
    # however soon or late it is back, time does not decide
    rows = [mark(0, OFF), mark(1, ON), mark(60, OFF), mark(180, ON)]
    assert placed(*rows) == ["unsure", "field", "unsure", "field"]
    assert placed(*rows, answers={0: False, 1200: True}) == [
        "off",
        "field",
        "returning",
        "field",
    ]
    assert placed(mark(0, None, state="obscured")) == [None]


def test_unsure_marks_are_taken_at_their_worst():
    rows = [
        mark(0, ON),
        mark(30, OFF, seen=False),
        mark(60, OFF, seen=True),
        mark(90, ON),
    ]
    placed(*rows)
    got = fs.summarize(rows)
    assert got["counted"] == {"marks": 3, "in_picture": 2, "share": 2 / 3}
    assert got["all"]["marks"] == 4 and got["unsure"]["marks"] == 2
    assert got["misses"] == {"camera": 1}


@pytest.mark.parametrize(
    ("final", "error", "aim", "why"),
    [
        (None, None, 1000, "no_position"),
        ([1000, 1000, "interp"], 60, 1000, "no_position"),
        ([5900, 1000, "hare"], 2, 1000, "camera"),
        ([1000, 1000, "hare"], 115, 1200, "wrong_object"),
        ([1000, 1000, "hare"], 115, 5000, "camera"),
    ],
)
def test_the_cause_of_a_miss(final, error, aim, why):
    row = {"final": final, "final_error_deg": error, "source_xy": [6000, 1000]}
    assert fs.cause(row | {"camera": (aim, 1000, 66)}, (7680, 2160)) == why


def run_dir(tmp_path, frames=3, **receipt):
    game = {
        "game_id": "g",
        "segments": [{"seg": "a", "frames": 3}],
        "field_polygon": FIELD.tolist(),
    }
    still = [[1, 0, 0], [0, 1, 0]]
    files = {
        "cpu-receipt.json": {
            "source_width": 1000,
            "source_height": 800,
            "frame_count": 3,
            "source_sha256": "s",
        }
        | receipt,
        "camera_path.json": {
            "g_start": 0,
            "src_w": 1000,
            "src_h": 800,
            "frames": [[500, 400, 66]] * frames,
        },
        "render-motion.json": {
            "format": "render_motion/1",
            "input_sha256": "s",
            "source_size": [1000, 800],
            "time_base": [1, 20],
            "safe_inset": [0, 0],
            "frames": [{"pts": i, "sampling_affine": still} for i in range(3)],
        },
        "field_polygon.json": {"polygon": FIELD.tolist()},
        "render-stitch-receipt.json": {"applied_frames": 0},
    }
    for name, doc in files.items():
        (tmp_path / name).write_text(json.dumps(doc))
    return game


def test_one_segment_is_cut_out_and_must_be_the_filmed_file(tmp_path):
    rows = [mark(1, ON) | {"frame": f} for f in (2, 3, 5, 6)]
    assert [r["frame"] for r in fs.cut(rows, 3, 3)] == [0, 2]
    with pytest.raises(SystemExit, match="no ball marks"):
        fs.cut(rows, 7, 3)
    segments = [
        {"seg": "a", "frames": 3, "global_offset": 0},
        {"seg": "b", "frames": 3, "global_offset": 3},
    ]
    (tmp_path / "b.mp4").write_bytes(b"video")
    first, only = fs.pick_segment(tmp_path, {"segments": segments}, "b")
    assert first == 3 and only["segments"] == segments[1:]
    game = run_dir(tmp_path) | only
    with pytest.raises(SystemExit, match="another segment"):
        fs.load_run(tmp_path, game)
    with pytest.raises(SystemExit, match="no segment"):
        fs.pick_segment(tmp_path, {"segments": segments}, "c")


def test_records_that_do_not_belong_together_are_refused(tmp_path):
    game = run_dir(tmp_path)
    assert fs.load_run(tmp_path, game)[3] == (1000, 800)
    with pytest.raises(SystemExit, match="rotated"):
        fs.load_run(tmp_path, game | {"video_rotation": -180})
    # the view is rebuilt from the outline the film found, not from the game's own
    moved = (FIELD + 5).tolist()
    used = fs.load_run(tmp_path, game | {"field_polygon": moved})[4]
    assert np.array_equal(used, FIELD)
    with pytest.raises(SystemExit, match="another video"):
        fs.load_run(tmp_path, run_dir(tmp_path, source_sha256="other"))
    with pytest.raises(SystemExit, match="frame counts"):
        fs.load_run(tmp_path, run_dir(tmp_path, frames=2))
