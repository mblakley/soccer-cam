import numpy as np
import pytest

import training.cli.render_gate as rg
from training.cli.render_gate import sample_frames


@pytest.fixture(autouse=True)
def mock_ffmpeg():
    """This module encodes and decodes real tiny videos: opt out of the suite's av mock."""
    yield None


def test_sample_frames_distinct_and_inside_ranges():
    ranges = [(3385, 38398), (44912, 79689)]
    frames = sample_frames(ranges, 200, 0)
    assert len(frames) == len(set(frames)) == 200
    assert frames == sorted(frames)
    assert all(any(lo <= g <= hi for lo, hi in ranges) for g in frames)


def test_sample_frames_is_reproducible_and_seeded():
    ranges = [(0, 999), (2000, 2999)]
    assert sample_frames(ranges, 50, 7) == sample_frames(ranges, 50, 7)
    assert sample_frames(ranges, 50, 7) != sample_frames(ranges, 50, 8)


def test_sample_frames_covers_inclusive_ends():
    assert sample_frames([(0, 4), (10, 14)], 10, 1) == [
        0,
        1,
        2,
        3,
        4,
        10,
        11,
        12,
        13,
        14,
    ]


def test_sample_frames_refuses_more_than_active_play():
    with pytest.raises(SystemExit):
        sample_frames([(0, 9)], 11, 0)


def test_wilson_interval_brackets_the_rate():
    lo, hi = rg.wilson(180, 200)
    assert lo < 0.9 < hi
    assert rg.wilson(0, 0) == (0.0, 1.0)


def _grid_maps(x0, y0, w=40, h=20, step=2.0):
    xs = x0 + step * np.arange(w, dtype=np.float32)
    ys = y0 + step * np.arange(h, dtype=np.float32)
    return np.meshgrid(xs, ys)


def test_point_in_output_uses_the_mapped_border():
    mx, my = _grid_maps(100.0, 50.0)  # output covers source x 100..178, y 50..88
    assert rg.point_in_output(mx, my, 140.0, 70.0)
    assert not rg.point_in_output(mx, my, 90.0, 70.0)
    assert not rg.point_in_output(mx, my, 140.0, 95.0)


def test_score_rows_scores_ball_and_obscured_only():
    mx, my = _grid_maps(100.0, 50.0)
    rows = [
        {"frame_idx": 1, "action": "ball", "x": 140.0, "y": 70.0},
        {"frame_idx": 2, "action": "obscured", "x": 10.0, "y": 10.0},
        {"frame_idx": 3, "action": "not_visible", "x": None, "y": None},
        {"frame_idx": 4, "action": "out_of_play", "x": None, "y": None},
        {"frame_idx": 5, "action": "none", "x": None, "y": None},
    ]
    res = rg.score_rows(rows, lambda g: (mx, my))
    assert res["counts"] == {
        "in": 1,
        "out": 1,
        "not_visible": 1,
        "out_of_play": 1,
        "unjudged": 1,
    }
    assert res["scored"] == 2 and res["in_frame"] == 0.5


def test_render_view_contains_its_command_point():
    """Through the render step's own geometry, the commanded aim point is in frame and a
    point on the far side of the panorama is not."""
    from video_grouper.inference.field_geometry import field_lateral_yaw_extent
    from video_grouper.pipeline.steps.render import (
        RenderStepConfig,
        _frame_view,
        _project_maps,
        _resolve_geometry,
    )

    src_w, src_h = 7680, 2160
    poly = np.asarray(
        [
            [400, 1250],
            [2300, 1450],
            [3840, 1500],
            [5400, 1450],
            [7300, 1250],
            [5600, 450],
            [4700, 380],
            [3840, 360],
            [3000, 380],
            [2100, 450],
        ],
        dtype=np.float32,
    )
    cfg = RenderStepConfig()
    geom = _resolve_geometry(src_w, src_h, cfg, poly)
    ymin, ymax = field_lateral_yaw_extent(poly, src_w, geom.src_hfov_deg)
    params, yaw = _frame_view(
        (2500.0, 900.0, 60.0), geom, cfg, ymin - 8, ymax + 8, src_w, src_h, 1920, 1080
    )
    mx, my = _project_maps(geom, cfg, params, yaw)
    assert rg.point_in_output(mx, my, 2500.0, 900.0)
    assert not rg.point_in_output(mx, my, 6500.0, 900.0)


def test_segments_for_picks_overlapping_segments_in_order():
    segs = [
        {"seg": "b", "global_offset": 100, "frames": 100},
        {"seg": "a", "global_offset": 0, "frames": 100},
        {"seg": "c", "global_offset": 200, "frames": 100},
    ]
    assert [s["seg"] for s in rg.segments_for(segs, 150, 210)] == ["b", "c"]
    assert [s["seg"] for s in rg.segments_for(segs, 99, 100)] == ["a", "b"]
    assert [s["seg"] for s in rg.segments_for(segs, 0, 0)] == ["a"]


def _tiny_video(path, n, shade):
    import av

    with av.open(str(path), "w") as oc:
        st = oc.add_stream("libx264", rate=20)
        st.width, st.height, st.pix_fmt = 64, 32, "yuv420p"
        for i in range(n):
            img = np.full((32, 64, 3), (shade + i) % 255, np.uint8)
            for pkt in st.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                oc.mux(pkt)
        for pkt in st.encode():
            oc.mux(pkt)


def test_remux_concat_decodes_every_frame_in_order(tmp_path):
    import av

    a, b, out = tmp_path / "a.mp4", tmp_path / "b.mp4", tmp_path / "ab.mp4"
    _tiny_video(a, 23, 0)
    _tiny_video(b, 17, 100)
    assert rg.remux_concat([a, b], out) == 40
    with av.open(str(out)) as c:
        frames = [f.to_ndarray(format="rgb24")[0, 0, 0] for f in c.decode(video=0)]
    assert len(frames) == 40
    assert int(frames[22]) == 22 and abs(int(frames[23]) - 100) <= 2


def _manifest(frames):
    return {"frames": [{"frame_idx": g} for g in frames]}


def _r(g, action="ball", x=10.0, y=20.0, **kw):
    return {"frame_idx": g, "action": action, "x": x, "y": y, **kw}


def test_truth_rows_a_repeated_row_counts_once():
    """Codex reproduced it: a row repeated in labels.json was scored twice (old code)."""
    rows, s = rg.validate_truth_rows(
        [_r(1), _r(1), _r(2, "not_visible", None, None)], _manifest([1, 2, 3])
    )
    assert [r["frame_idx"] for r in rows] == [1, 2]
    assert s == {"rows_read": 3, "frames": 2, "repeats_dropped": 1}
    mx, my = np.meshgrid(np.arange(100.0), np.arange(100.0))
    assert rg.score_rows(rows, lambda g: (mx, my))["scored"] == 1


@pytest.mark.parametrize(
    "rows, why",
    [
        ([_r(1), _r(1, x=11.0)], "two different verdicts"),
        ([_r(1), _r(1, "not_visible", None, None)], "two different verdicts"),
        ([_r(9)], "not one of the manifest"),
        ([_r(1, "maybe")], "unknown label class"),
        ([_r(1, "ball", None, None)], "with no point"),
        ([_r(1, source="model")], "not a person"),
        ([{"action": "ball"}], "no frame_idx"),
    ],
)
def test_truth_rows_refused(rows, why):
    with pytest.raises(SystemExit, match=why):
        rg.validate_truth_rows(rows, _manifest([1, 2]))


def test_truth_rows_every_known_class_is_accepted():
    rows = [_r(1), _r(2, "obscured"), _r(3, "not_visible", None, None),
            _r(4, "out_of_play", None, None), _r(5, "none", None, None)]  # fmt: skip
    out, _s = rg.validate_truth_rows(rows, _manifest([1, 2, 3, 4, 5]))
    assert len(out) == 5


def test_labelled_frames_counts_frames_not_rows(tmp_path):
    """gate_score waits for 200 labels (n_labels -> labelled_frames): old code counted
    labels.json rows, so a repeated row counted twice and a refused set was scored."""
    import json

    d = tmp_path / "g__render_gate_truth"
    d.mkdir()
    assert rg.labelled_frames(d) == 0
    (d / "manifest.json").write_text(json.dumps(_manifest([1, 2])))
    (d / "labels.json").write_text(json.dumps([_r(1), _r(1), _r(2)]))
    assert rg.labelled_frames(d) == 2
    (d / "labels.json").write_text(json.dumps([_r(1), _r(1, x=99.0)]))
    with pytest.raises(SystemExit, match="two different verdicts"):
        rg.labelled_frames(d)
