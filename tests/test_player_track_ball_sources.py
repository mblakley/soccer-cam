import json

import numpy as np

from training.player_tracks import ball_sources
from training.player_tracks.camera import FieldCamera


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

    track = ball_sources.from_detections(ball_sources.read_detections(path, game))

    assert [(f, e["x"], e["measured"]) for f, e in track.items()] == [
        (0, 2.0, True),
        (8, 3.0, False),
    ]


def test_a_trimmed_render_log_is_shifted_to_global_frames(tmp_path):
    path = tmp_path / "render.jsonl"
    path.write_text('{"xy": [1, 2], "f": 1, "t": 0.0}\n', "utf-8")

    track = ball_sources.from_target(ball_sources.read_aim(path, offset=1160))

    assert list(track) == [1160]
    assert (track[1160]["x"], track[1160]["measured"]) == (1.0, True)


def test_a_spot_that_always_has_a_candidate_is_dropped():
    spare = {"x": 500.0, "y": 100.0, "conf": 0.9}
    # A look-alike that jitters across a cell boundary is still one spot.
    frames = {
        f: [
            dict(spare, x=500.0 + 7 * (f % 2)),
            {"x": 40.0 * f, "y": 900.0, "conf": 0.5},
        ]
        for f in range(100)
    }
    frames[100] = [spare]

    kept = ball_sources.drop_static(frames, share=0.5)

    assert 100 not in kept
    assert [kept[f][0]["x"] for f in range(100)] == [40.0 * f for f in range(100)]


def test_fill_gaps_takes_the_second_source_only_where_it_saw_a_ball():
    def entry(x, measured):
        return {"x": x, "y": 0.0, "measured": measured, "source": "s"}

    first = {0: entry(1, True), 1: entry(2, False), 2: entry(3, False)}
    second = {
        0: entry(9, True),
        1: entry(8, True),
        2: entry(7, False),
        3: entry(6, True),
    }

    track = ball_sources.fill_gaps(first, second)

    assert [track[f]["x"] for f in range(4)] == [1, 8, 3, 6]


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


def test_a_game_without_the_other_renderer_scores_our_track_alone(tmp_path):
    camera = FieldCamera(
        80, 55, (40, -6, 3.9), (0, 0.4, 0), 2665, 1.07, (3840, 1075), (0, 0, 0)
    )
    camera.save(tmp_path / "camera.json", {})
    game = {
        "total_frames": 8,
        "segments": [{"seg": "a", "frames": 8, "global_offset": 0}],
    }
    (tmp_path / "game.json").write_text(json.dumps(game))
    (tmp_path / "seg00").mkdir()
    (tmp_path / "seg00" / "ball-track.json").write_text(
        json.dumps({"frames": [4], "ball_xy": [[3840, 1500]], "confidence": [1.0]})
    )
    (tmp_path / "labels.jsonl").write_text(
        json.dumps({"seg": "a", "f": 4, "a": "ball", "p": [3840, 1500], "src": "human"})
    )
    ball_sources.main(
        ["score", "--game", str(tmp_path / "game.json"), "--stats", str(tmp_path)]
        + ["--labels", str(tmp_path / "labels.jsonl"), "--play", "0:7"]
        + ["--camera", str(tmp_path / "camera.json")]
        + ["--output", str(tmp_path / "out.json")]
    )
    scores = json.loads((tmp_path / "out.json").read_text())["scores"]
    assert list(scores) == ["segment_track"]
    assert (
        scores["segment_track"]["like_for_like_stride4"]["all"]["measured_share"] == 1
    )


def test_a_code_export_names_its_commit(tmp_path):
    (tmp_path / "COMMIT").write_text("abc123\n")
    package = tmp_path / "training"
    package.mkdir()
    assert ball_sources.code_commit(package) == "abc123"


def test_a_code_export_names_its_commit_without_git(tmp_path, monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(ball_sources.subprocess, "run", missing)
    (tmp_path / "COMMIT").write_text("abc123\n")
    assert ball_sources.code_commit(tmp_path) == "abc123"


def test_read_labels_orders_mixed_timestamps(tmp_path):
    """Epoch-second and ISO timestamps in one file: the latest label wins."""
    from training.player_tracks.ball_sources import read_labels

    game = {"segments": [{"seg": "s0", "global_offset": 100}]}
    path = tmp_path / "ball_labels.jsonl"
    rows = [
        {
            "seg": "s0",
            "f": 4,
            "a": "ball",
            "p": [1, 2],
            "src": "human",
            "ts": 1783737468,
        },
        {
            "seg": "s0",
            "f": 4,
            "a": "not_visible",
            "src": "human",
            "ts": "2026-07-06T15:22:37+00:00",
        },
        {"seg": "s0", "f": 8, "a": "ball", "p": [3, 4], "src": "human"},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows))
    labels = read_labels(path, game)
    assert labels[104] == ("ball", [1, 2])
    assert labels[108] == ("ball", [3, 4])
