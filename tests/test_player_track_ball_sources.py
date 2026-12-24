import json

import numpy as np

from training.player_tracks import ball_sources


def _box(x, y, width=80):
    return [x - width / 2, y - width / 2, x + width / 2, y + width / 2]


class _Camera:
    """100 px to the metre, 60 m wide."""

    width_m = 60.0

    def image_to_world(self, pixels):
        return np.asarray(pixels, float) / 100


def test_big_and_parked_boxes_are_not_measured():
    boxes = np.array(
        [_box(100 + i, 50) for i in range(3)]
        + [_box(500, 60)] * 5
        + [_box(3840, 1080, width=4000)]
    )

    track = ball_sources.from_autocam(boxes, aim={8: (7.0, 8.0)})

    assert [track[f]["measured"] for f in range(9)] == [True] * 3 + [False] * 6
    assert (track[0]["x"], track[0]["source"]) == (100.0, "autocam_gui:box")
    assert (track[8]["x"], track[8]["source"]) == (7.0, "autocam_gui:aim")


def test_aim_counts_frames_from_one_and_skips_log_lines(tmp_path):
    path = tmp_path / "aim.jsonl"
    path.write_text('{"lines": ["x"]}\n{"xy": [1, 2], "f": 1, "t": 0.0}\n', "utf-8")

    assert ball_sources.read_aim(path) == {0: (1, 2)}


def test_detections_keep_the_most_confident_candidate(tmp_path):
    path = tmp_path / "detections.jsonl"
    rows = [("a", 0, 1, 0.2), ("a", 0, 2, 0.9), ("b", 0, 3, 0.1)]
    path.write_text(
        "\n".join(
            json.dumps({"seg": s, "f": f, "x": x, "y": x, "conf": c})
            for s, f, x, c in rows
        ),
        "utf-8",
    )
    game = {
        "segments": [
            {"seg": "a", "global_offset": 0},
            {"seg": "b", "global_offset": 8},
        ]
    }

    track = ball_sources.from_detections(path, game)

    assert [(f, e["x"], e["measured"]) for f, e in track.items()] == [
        (0, 2.0, True),
        (8, 3.0, False),
    ]


def test_segment_track_keeps_filled_positions_unmeasured(tmp_path):
    path = tmp_path / "ball-track.json"
    path.write_text(
        json.dumps(
            {
                "frames": [0, 4, 8],
                "ball_xy": [[1, 2], [3, 4], None],
                "confidence": [1.0, 0.5, 0.0],
            }
        ),
        "utf-8",
    )

    track = ball_sources.from_segment_tracks([path])

    assert [(f, e["measured"]) for f, e in track.items()] == [(0, True), (4, False)]
    assert ball_sources.payload(track, 4, 8, {})["frames"].keys() == {"4"}


def test_score_splits_halves_and_counts_claims():
    entry = {"measured": True, "source": "s"}
    track = {
        0: {"x": 1050.0, "y": 1000.0, **entry},  # 0.5 m off, near half
        1: {"x": 1200.0, "y": 5000.0, **entry},  # 2 m off, far half
        3: {"x": 0.0, "y": 0.0, **entry},  # a ball where there is none
    }
    labels = {
        0: ("ball", [1000, 1000]),
        1: ("ball", [1000, 5000]),
        2: ("ball", [1000, 1000]),  # nothing from the provider
        3: ("not_visible", None),
    }

    result = ball_sources.score(track, labels, {0, 1, 2, 3}, _Camera(), 1.0)

    assert result["coverage"] == 0.75
    assert result["all"]["measured_share"] == round(2 / 3, 4)
    assert result["all"]["median_error_m"] == 1.25
    assert result["near_half"]["within_1m_of_measured"] == 1.0
    assert result["far_half"]["within_1m_of_measured"] == 0.0
    assert result["far_half"]["within_3m_of_all"] == 1.0
    assert result["not_visible_claims"] == 1
