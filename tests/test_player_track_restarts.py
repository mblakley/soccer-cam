"""Synthetic checks of the stoppage and restart detector (field metres throughout)."""

import numpy as np

from training.player_tracks import restart_strips
from training.player_tracks.observations import Observations
from training.player_tracks.restarts import (
    Heights,
    Players,
    Rules,
    ball_track_ground,
    detect,
    find_kickoffs,
    rest_type,
    segment_kits,
    sighted_stretches,
    sightings,
    start_kickoffs,
)

FPS = 20.0
LENGTH, WIDTH = 85.0, 61.9
FIELD = np.array([[0, 0], [LENGTH, 0], [LENGTH, WIDTH], [0, WIDTH]], float)


def ball(*legs):
    """``legs`` of ``(seconds, from, to)`` as one ball path."""
    parts = []
    for seconds, a, b in legs:
        share = np.linspace(0, 1, int(seconds * FPS))[:, None]
        parts.append(np.asarray(a, float) + share * (np.subtract(b, a, dtype=float)))
    xy = np.vstack(parts)
    return xy, np.full(len(xy), 0.5)


def players(frames, running, extra=()):
    """Ten players who run, or stand where ``running`` is False."""
    rows, run = {}, 0.0
    for frame in range(0, frames, 4):
        run += 0.6 if running(frame) else 0.0
        rows[frame] = [
            (5.0 + 3 * i + run % 40, 10.0, "light" if i % 2 else "dark", i)
            for i in range(10)
        ] + [(x, y, team, 100 + i) for i, (x, y, team) in enumerate(extra)]
    return Players(rows, FPS)


def one_stop(xy, radius, stopped, extra=()):
    moving = lambda f: not stopped[0] * FPS <= f <= stopped[1] * FPS  # noqa: E731
    found, dropped = detect(xy, radius, players(len(xy), moving, extra), FIELD, FPS)
    return found, dropped


def test_rest_places():
    assert rest_type((42.5, 31), -1, LENGTH, WIDTH) == "kickoff"
    assert rest_type((11, 31), -1, LENGTH, WIDTH) == "penalty"
    assert rest_type((1, 61), -1, LENGTH, WIDTH) == "corner"
    assert rest_type((81, 27), -1, LENGTH, WIDTH) == "goal_kick"
    assert rest_type((30, 0.5), -1, LENGTH, WIDTH) == "throw_in"
    assert rest_type((30, 20), -1, LENGTH, WIDTH) is None


def test_corner_from_a_resting_ball():
    xy, radius = ball(
        (4, (50, 30), (83, 3)), (5, (84, 1), (84, 1)), (3, (84, 1), (60, 30))
    )
    found, _ = one_stop(xy, radius, (4, 9))
    assert [r["type"] for r in found] == ["corner"]
    assert abs(found[0]["frame_restart"] - 9 * FPS) <= 0.5 * FPS


def test_ball_rolling_past_is_not_a_stop():
    xy, radius = ball((10, (10, 30), (70, 30)))
    assert detect(xy, radius, players(len(xy), lambda f: True), FIELD, FPS)[0] == []


def test_throw_in_from_leaving_over_the_touchline():
    xy, radius = ball(
        (3, (40, 10), (44, -4)), (3, (44, -4), (50, -3)), (3, (50, -3), (50, 20))
    )
    found, _ = one_stop(xy, radius, (3, 6))
    assert [r["type"] for r in found] == ["throw_in"]


def test_free_kick_needs_the_opponents_back():
    xy, radius = ball(
        (3, (10, 40), (30, 40)), (5, (30, 40), (30, 40)), (3, (30, 40), (60, 40))
    )
    back = [(29.0, 40.0, "light"), (39.0, 40.0, "dark")]
    found, _ = one_stop(xy, radius, (3, 8), back)
    assert [(r["type"], r["team_taking"]) for r in found] == [("free_kick", "light")]
    close = [(29.0, 40.0, "light"), (32.0, 40.0, "dark")]
    found, dropped = one_stop(xy, radius, (3, 8), close)
    assert found == [] and dropped == {"opponents_close": 1}


def test_rest_counts_only_where_a_detection_sees_the_ball():
    xy, radius = ball(
        (3, (10, 40), (30, 40)), (5, (30, 40), (30, 40)), (3, (30, 40), (60, 40))
    )
    who = players(len(xy), lambda f: not 3 * FPS <= f <= 8 * FPS)
    unseen = np.zeros(len(xy), bool)
    assert detect(xy, radius, who, FIELD, FPS, seen=unseen)[0] == []


def lined_up(seconds, start, end):
    """Teams mixed, except in their own halves from ``start`` to ``end`` seconds."""
    rows = {}
    for frame in range(0, int(seconds * FPS), 4):
        kick = start * FPS <= frame <= end * FPS
        rows[frame] = [
            (
                (10.0 + 4 * i)
                if kick and i < 6
                else 20.0 + 8 * i
                if not kick
                else 45.0 + 4 * (i - 6),
                10.0 + i,
                "light" if i < 6 else "dark",
                i,
            )
            for i in range(12)
        ]
    return Players(rows, FPS)


def test_kickoff_from_the_two_teams_in_their_halves():
    xy, _ = ball((8, (42.5, 31), (42.5, 31)), (4, (42.5, 31), (60, 40)))
    found = find_kickoffs(xy, lined_up(12, 1, 9), FPS, [])
    assert [k["type"] for k in found] == ["kickoff"]
    assert abs(found[0]["frame_restart"] - 8 * FPS) <= FPS


def test_no_kickoff_from_mixed_teams():
    xy, _ = ball((12, (42.5, 31), (42.5, 31)))
    assert find_kickoffs(xy, lined_up(12, 20, 30), FPS, [40, 44, 48, 52]) == []


def test_sparse_sightings_are_not_a_resting_ball():
    assert sighted_stretches(range(0, 100, 4), FPS, 1.0) == [(0, 96)]
    assert sighted_stretches([0, 36, 72, 108], FPS, 1.0) == []


def test_sightings_need_a_detection_in_the_box():
    boxes = np.tile([100.0, 100.0, 190.0, 190.0], (8, 1))
    seen, centre = sightings(
        {0: [(150, 150, 0.5)], 4: [(900, 900, 0.9)]}, boxes, (900, 900), Rules()
    )
    assert np.flatnonzero(seen).tolist() == [0] and centre == [4]


class FlatCamera:
    """Ten pixels to the metre, straight down."""

    length_m, width_m = LENGTH, WIDTH

    def image_to_world(self, points):
        return np.asarray(points, float) / 10


def samples(*rows):
    return {f: {"x": x, "y": y, "measured": m} for f, x, y, m in rows}


def test_ball_track_is_interpolated_only_between_neighbouring_samples():
    track = samples((0, 100, 100, True), (4, 140, 100, False), (16, 200, 100, True))
    xy, radius, boxes, seen, _ = ball_track_ground(
        track, 20, FlatCamera(), Rules(field_width=WIDTH)
    )
    assert np.isfinite(xy[:5, 0]).all() and not np.isfinite(xy[5:16, 0]).any()
    assert np.flatnonzero(seen).tolist() == [0, 16]
    assert np.flatnonzero(np.isfinite(boxes[:, 0])).tolist() == [0, 16]
    assert boxes[16].tolist() == [155, 55, 245, 145]
    assert len(radius) == 20


def test_centre_sightings_are_measured_samples_near_the_spot():
    spot = (LENGTH * 5, WIDTH * 5)
    track = samples(
        (0, *spot, True),
        (4, spot[0] + 35, spot[1], True),
        (8, spot[0] + 45, spot[1], True),
        (12, *spot, False),
    )
    centre = ball_track_ground(track, 16, FlatCamera(), Rules(field_width=WIDTH))[4]
    assert centre == [0, 4]


def test_corner_from_a_resting_ball_track():
    xy, _ = ball((4, (50, 30), (83, 3)), (5, (84, 1), (84, 1)), (3, (84, 1), (60, 30)))
    track = samples(*[(f, *(xy[f] * 10), True) for f in range(0, len(xy), 4)])
    ground, radius, _, seen, centre = ball_track_ground(
        track, len(xy), FlatCamera(), Rules(field_width=WIDTH)
    )
    who = players(len(xy), lambda f: not 4 * FPS <= f <= 9 * FPS)
    found, _ = detect(ground, radius, who, FIELD, FPS, seen=seen, centre_seen=centre)
    assert [r["type"] for r in found] == ["corner"]
    assert abs(found[0]["frame_restart"] - 9 * FPS) <= 0.5 * FPS


def test_kit_names_come_from_beside_the_ball_track(tmp_path):
    (tmp_path / "seg03").mkdir()
    (tmp_path / "seg03" / "done.json").write_text('{"kit": {"A": "white"}}')
    assert segment_kits(tmp_path, 3) == {"A": "white"}
    assert segment_kits(tmp_path, 4) == {} and segment_kits(None, 3) == {}


def over_the_touchline():
    """Seen beyond the near line for three seconds, then back in mid field."""
    return ball(
        (3, (40, 10), (44, -4)), (3, (44, -4), (50, -3)), (3, (50, 30), (50, 40))
    )


def flight(xy, start, end, height, velocity=(0.0, 0.0, 0.0), at=None):
    """A ``ball_height`` record whose sightings are the track's (ten pixels a metre)."""
    frames = list(range(start, end + 1, 4))
    return {
        "start": frames[0],
        "end": frames[-1],
        "frames": frames,
        "observations": [(xy[f] * 10).tolist() for f in frames],
        "lofted": height is not None,
        "start_pos_m": [*(xy[start] if at is None else at), height or 0.11],
        "start_vel_mps": list(velocity),
    }


def judged(xy, records):
    track = samples(*[(f, *(xy[f] * 10), True) for f in range(0, len(xy), 4)])
    heights = Heights(records, track, FIELD, 1 / FPS)
    who = players(len(xy), lambda f: not 3 * FPS <= f <= 6 * FPS)
    found, dropped = detect(xy, np.full(len(xy), 0.5), who, FIELD, FPS, heights=heights)
    return [(r["type"], r["evidence"]["height"]) for r in found], dropped


def test_without_a_flight_the_ground_position_is_trusted():
    xy, _ = over_the_touchline()
    assert judged(xy, [])[0] == [("throw_in", "unknown")]


def test_a_ball_rolling_over_the_line_is_out():
    xy, _ = over_the_touchline()
    assert judged(xy, [flight(xy, 36, 56, None)])[0] == [("throw_in", "ground")]


def test_a_flight_that_stays_inside_is_not_out():
    xy, _ = over_the_touchline()
    # Seen "beyond" the line only because it is high above a spot inside the field.
    lofted = flight(xy, 36, 176, 30.0, at=(45.0, 20.0))
    assert judged(xy, [lofted]) == ([], {"ball_stayed_inside": 1})


def test_a_high_crossing_needs_the_restart_to_be_seen():
    xy, _ = over_the_touchline()
    high = flight(xy, 36, 56, 20.0, at=(45.0, -2.0))
    assert judged(xy, [high]) == ([], {"airborne_not_confirmed": 1})


def test_end_line_exit_is_a_goal_kick_only_from_the_goal_area():
    for back, expected in (((80, 30), ["goal_kick"]), ((45, 30), [])):
        xy, radius = ball(
            (3, (70, 30), (90, 20)),
            (3, (90, 20), (92, 40)),
            (3, back, (back[0] - 20, 30)),
        )
        found, _ = one_stop(xy, radius, (3, 6))
        assert [r["type"] for r in found] == expected


def observed(balls):
    """``balls``: ``{frame: (x, y)}`` candidates, sampled every 4th frame to 600."""
    frames = list(range(0, 600, 4))
    rows = [[[*balls[f], 0.6]] if f in balls else [] for f in frames]
    return Observations.build(frames, rows, [[] for _ in frames], FPS)


def test_half_start_kickoff_from_a_ball_leaving_the_spot():
    spot = np.array([1000.0, 500.0])
    on = {f: tuple(spot) for f in range(100, 300, 4)}
    away = {f: (1000.0 + 20 * (f - 296), 500.0) for f in range(300, 400, 4)}
    nobody = Players({}, FPS)
    found = start_kickoffs(observed(on | away), spot, [300], nobody, FPS)
    assert [k["frame_restart"] for k in found] == [300]
    # A painted mark never leaves, and a ball that was never there is no kickoff.
    painted = {f: tuple(spot) for f in range(0, 600, 4)}
    assert start_kickoffs(observed(painted), spot, [300], nobody, FPS) == []
    assert start_kickoffs(observed(away), spot, [300], nobody, FPS) == []


def test_strip_window_is_fixed_on_the_ball_and_stays_on_the_picture():
    boxes = np.full((200, 4), np.nan)
    boxes[100] = 955, 455, 1045, 545
    assert restart_strips._crop(boxes, 104, (0, 0)) == (520, 230, 1480, 770)
    assert restart_strips._crop(boxes, 190, (10, 2150)) == (0, 1620, 960, 2160)
