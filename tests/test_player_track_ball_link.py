import json

import numpy as np

from training.player_tracks import ball_link
from video_grouper.inference.field_size import FieldSize

SIZE = (7680, 2160)
# A plausible panoramic field outline: near touchline low and wide, far one high.
FIELD = [
    (271, 1072),
    (2675, 1461),
    (3750, 1530),
    (5469, 1481),
    (7340, 1215),
    (5337, 327),
    (4398, 205),
    (3803, 172),
    (3278, 176),
    (2228, 262),
]


def _link(candidates):
    rows = [ball_link.top_rows(c, *SIZE) for c in candidates]
    times = np.arange(len(rows)) / 5.0
    boxes = [[] for _ in rows]
    return ball_link.link(times, rows, boxes, FIELD, SIZE, FieldSize(100, 64, 0.22))


def test_the_linker_keeps_the_moving_ball_over_a_stronger_jumping_look_alike():
    ball = [(3000 + 15 * i, 800.0, 0.6) for i in range(12)]
    # Stronger, but at the two far ends of the field on alternate frames.
    other = [(1200.0 if i % 2 else 6500.0, 1000.0, 0.7) for i in range(12)]

    xy, confidence = _link([[a, b] for a, b in zip(ball, other, strict=True)])

    assert np.allclose(xy, [c[:2] for c in ball])
    assert (confidence == 1).all()


def test_a_bridged_frame_has_a_position_that_is_not_measured():
    candidates = [[(3000 + 15 * i, 800.0, 0.9)] for i in range(8)]
    candidates[4] = []

    xy, confidence = _link(candidates)
    track = ball_link.entries(range(0, 32, 4), xy, confidence, "fused_linked")

    assert [track[f]["measured"] for f in (12, 16, 20)] == [True, False, True]


def test_top_rows_keeps_the_most_confident_candidates():
    rows = ball_link.top_rows([(1, 1, 0.2), (2, 2, 0.9), (3, 3, 0.5)], *SIZE, top=2)

    assert np.allclose(rows[:, 2], [0.9, 0.5])
    assert ball_link.top_rows([], *SIZE).shape == (0, 3)


def test_reproduction_reports_offsets_and_disagreements():
    stored = {0: {"x": 0, "y": 0, "measured": True}, 4: {"x": 0, "y": 0, "measured": 0}}
    ours = {0: {"x": 3, "y": 4, "measured": True}, 4: {"x": 0, "y": 0, "measured": 1}}

    got = ball_link.reproduction(ours, stored)

    assert (got["max_offset_px"], got["measured_disagreements"]) == (5.0, 1)
    assert json.dumps(got)
