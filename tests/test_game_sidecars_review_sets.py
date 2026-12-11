"""Review-set verdicts land on the frame the person judged (DECISIONS 2026-12-09)."""

import pytest

from training.data_prep.game_sidecars import (
    load_human_labels,
    locate_frame,
    review_set_frame_basis,
    review_set_rows,
    seg_offsets,
)

SEGMENTS = [
    {"seg": "RecA", "global_offset": 0, "frames": 5920},
    {"seg": "RecB", "global_offset": 5920, "frames": 5900},
    {"seg": "RecC", "global_offset": 11820, "frames": 5920},
]
COMBINED = {"clip": "F:\\Heat\\2026.05.27 - vs X (away)\\combined.mp4"}


def ball(frame, x=100.0, y=200.0):
    return {"frame_idx": frame, "action": "ball", "x": x, "y": y, "submitted_at": "t"}


def test_locate_frame_at_segment_edges():
    assert locate_frame(SEGMENTS, 0) == ("RecA", 0)
    assert locate_frame(SEGMENTS, 5919) == ("RecA", 5919)
    assert locate_frame(SEGMENTS, 5920) == ("RecB", 0)
    assert locate_frame(SEGMENTS, 17739) == ("RecC", 5919)
    with pytest.raises(ValueError):
        locate_frame(SEGMENTS, 17740)
    with pytest.raises(ValueError):
        locate_frame(SEGMENTS, -1)


def test_basis_comes_from_the_manifest():
    assert review_set_frame_basis(COMBINED, SEGMENTS) == "game"
    assert (
        review_set_frame_basis({"clip": "F:/Heat/game/RecB.mp4"}, SEGMENTS) == "segment"
    )
    assert (
        review_set_frame_basis(
            {
                "clip": "F:\\Heat\\game",
                "frame_basis": "game.json segments global_offset + f",
            },
            SEGMENTS,
        )
        == "game"
    )
    assert (
        review_set_frame_basis({"clip": "D:\\storage\\game-raw.mp4"}, SEGMENTS)
        == "other"
    )
    assert review_set_frame_basis({}, SEGMENTS) == "other"


def test_a_set_on_the_combined_video_keeps_its_frame_numbers():
    """The first consolidation wrote these one frame late: frame N must come back as frame N."""
    labels = [
        ball(11428),
        ball(5920, 5.0, 6.0),
        {"frame_idx": 5919, "action": "not_visible"},
    ]
    rows = review_set_rows(labels, COMBINED, SEGMENTS, set_name="g__hard")
    assert [(r["seg"], r["f"]) for r in rows] == [
        ("RecB", 5508),
        ("RecB", 0),
        ("RecA", 5919),
    ]
    assert rows[0] == {
        "seg": "RecB",
        "f": 5508,
        "a": "ball",
        "src": "human",
        "set": "g__hard",
        "ts": "t",
        "p": [100.0, 200.0],
    }
    assert "p" not in rows[2] and rows[2]["ts"] is None


def test_rows_read_back_at_the_same_global_frame(tmp_path):
    import json

    labels = [ball(n, float(n), 1.0) for n in (0, 5919, 5920, 11819, 11820, 17739)]
    rows = review_set_rows(labels, COMBINED, SEGMENTS, set_name="g__near")
    path = tmp_path / "ball_labels.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    balls, _ = load_human_labels(path, seg_offsets(SEGMENTS))
    assert balls == {n: (float(n), 1.0) for n in (0, 5919, 5920, 11819, 11820, 17739)}


def test_a_segment_clip_numbers_frames_inside_the_segment():
    manifest = {"clip": "F:/Heat/game/RecB.mp4"}
    rows = review_set_rows([ball(48)], manifest, SEGMENTS, set_name="segB")
    assert (rows[0]["seg"], rows[0]["f"]) == ("RecB", 48)
    with pytest.raises(ValueError):
        review_set_rows([ball(5900)], manifest, SEGMENTS, set_name="segB")


def test_another_recording_needs_a_measured_offset():
    manifest = {"clip": "D:\\storage\\game-raw.mp4"}
    with pytest.raises(ValueError, match="offset"):
        review_set_rows([ball(10)], manifest, SEGMENTS, set_name="trimmed")
    rows = review_set_rows(
        [ball(4760)], manifest, SEGMENTS, set_name="trimmed", offset=1160
    )
    assert (rows[0]["seg"], rows[0]["f"]) == ("RecB", 0)
    with pytest.raises(ValueError, match="no offset"):
        review_set_rows([ball(10)], COMBINED, SEGMENTS, set_name="g__hard", offset=1)


def test_a_manifest_that_names_seg_and_f_must_agree():
    manifest = {
        "clip": "F:\\Heat\\game",
        "frame_basis": "game.json segments global_offset + f",
        "frames": [{"frame_idx": 9008, "seg": "RecB", "f": 3088}],
    }
    assert (
        review_set_rows([ball(9008)], manifest, SEGMENTS, set_name="g__mined")[0]["f"]
        == 3088
    )
    manifest["frames"][0]["f"] = 3089
    with pytest.raises(ValueError, match="manifest names"):
        review_set_rows([ball(9008)], manifest, SEGMENTS, set_name="g__mined")


def test_a_ball_verdict_without_a_position_is_refused():
    with pytest.raises(ValueError, match="no position"):
        review_set_rows(
            [{"frame_idx": 5, "action": "ball", "x": None, "y": None}],
            COMBINED,
            SEGMENTS,
            set_name="g__hard",
        )


def test_a_human_drawn_ball_size_passes_through_and_reads_back(tmp_path):
    import json

    from training.data_prep.game_sidecars import load_human_ball_sizes

    sized = {**ball(5920, 5.0, 6.0), "d_px": 14.5, "size_source": "human"}
    plain = {**ball(5919, 7.0, 8.0), "size_source": "none"}
    rows = review_set_rows(
        [sized, plain, ball(0)], COMBINED, SEGMENTS, set_name="g__sz"
    )
    assert rows[0]["d_px"] == 14.5 and rows[0]["size_source"] == "human"
    assert "d_px" not in rows[1] and "size_source" not in rows[1]
    assert "d_px" not in rows[2]
    path = tmp_path / "ball_labels.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert load_human_ball_sizes(path, seg_offsets(SEGMENTS)) == {5920: 14.5}
