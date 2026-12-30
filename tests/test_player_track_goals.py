"""Goals from restarts and goal-mouth sightings, on a made-up game."""

import numpy as np
import pytest

from training.player_tracks.camera import FieldCamera
from training.player_tracks.flights import all_flights
from training.player_tracks.goals import centre_spot, find_goals, groups
from training.player_tracks.observations import Observations, goal_mouths, halves

FPS = 20.0
CAMERA = FieldCamera(
    length_m=78.0,
    width_m=55.0,
    position=(39.0, -6.0, 3.7),
    angles=(0.0, 0.41, 0.0),
    focal=2740.0,
    vertical_scale=1.03,
    centre=(3840.0, 1090.0),
    lens=(-0.03, -0.66, -0.10),
)
MOUTHS = goal_mouths(CAMERA)
PERIODS = [("first_half", 400, 8000), ("second_half", 9000, 16000)]
SPOT = [39.0, 27.5]


def game(*spells, crowd=()):
    """Ball at ``point`` (field metres, or a pixel) from ``start`` to ``end``."""
    frames = np.arange(0, 16000, 4)
    balls = [[] for _ in frames]
    for start, end, point, pixel in spells:
        for i in np.flatnonzero((frames >= start) & (frames < end)):
            where = point(frames[i]) if callable(point) else point
            x, y = where if pixel else CAMERA.world_to_image(where)[0]
            balls[i].append([x, y, 0.6])
    feet = CAMERA.world_to_image(list(crowd)) if crowd else []
    people = [[[x - 10, y - 60, x + 10, y] for x, y in feet] for _ in frames]
    return Observations.build(frames, balls, people, FPS)


def kick(start, metres_per_second):
    return lambda g: [SPOT[0] + metres_per_second * (g - start) / FPS, SPOT[1]]


def openings():
    return [(340, 400, SPOT, False), (8900, 9000, SPOT, False)]


def into(side, end):
    """A ball struck 25 pixels a frame into the middle of a mouth, there at ``end``."""
    sign = -1 if side == "left" else 1
    return (
        end - 20,
        end + 4,
        lambda g: MOUTHS[side].centre + [sign * 25 * (g - end), 0],
        True,
    )


def goals_in(obs, **options):
    flights = all_flights(obs, CAMERA, MOUTHS, PERIODS)
    return find_goals(obs, CAMERA, MOUTHS, PERIODS, flights, **options)


def scored(side, restart, toward):
    """Ball struck into a mouth, then waiting on the spot, then played off it."""
    speed = -8 if toward == "left" else 8
    return [
        into(side, restart - 560),
        (restart - 40, restart, SPOT, False),
        (restart, restart + 60, kick(restart - 4, speed), False),
    ]


def test_a_restart_after_the_ball_was_in_the_mouth_is_a_goal():
    obs = game(*openings(), *scored("left", 4000, "left"))
    goals, spot, source = goals_in(obs, defends_left=("white", "black"))
    assert source == "2 opening kick-offs"
    assert spot == pytest.approx(CAMERA.world_to_image(SPOT)[0], abs=1)
    (goal,) = goals
    assert (goal["goal_side"], goal["team"]) == ("left", "black")
    assert goal["confidence"] == "high"
    assert goal["goal_frame"] == 3440


def test_ends_swap_at_half_time():
    obs = game(*openings(), *scored("left", 12000, "left"))
    goals, _, _ = goals_in(obs, defends_left=("white", "black"))
    assert [g["team"] for g in goals] == ["white"]


def test_signals_that_disagree_leave_the_side_unknown():
    obs = game(*openings(), *scored("left", 4000, "right"))
    (goal,), _, _ = goals_in(obs)
    assert goal["goal_side"] == "unknown"
    assert goal["confidence"] == "low"


def test_ball_in_the_mouth_without_a_restart_is_not_a_goal():
    obs = game(*openings(), (3000, 3100, MOUTHS["right"].centre, True))
    assert goals_in(obs)[0] == []


def test_ball_crossing_the_spot_in_play_is_not_a_restart():
    obs = game(*openings(), (3900, 4100, kick(4000, 10), False))
    assert goals_in(obs)[0] == []


def test_still_ball_in_a_crowd_at_the_centre_is_not_a_restart():
    crowd = [[39 + dx, 27.5 + dy] for dx in (-3, 0, 3) for dy in (-3, 3)]
    obs = game(*openings(), *scored("left", 4000, "left"), crowd=crowd)
    assert goals_in(obs)[0] == []


def test_without_opening_sightings_the_spot_comes_from_the_camera():
    spot, source = centre_spot(game(), CAMERA, PERIODS)
    assert source == "camera"
    assert spot == pytest.approx(CAMERA.world_to_image(SPOT)[0])


def test_groups_split_where_the_gap_is_too_long():
    assert [g.tolist() for g in groups(np.array([1, 2, 9, 10]), 3)] == [[0, 1], [2, 3]]
    assert groups(np.array([]), 3) == []


def test_halves_use_segment_offsets():
    record = {
        "segments": [
            {"seg": "a", "global_offset": 0},
            {"seg": "b", "global_offset": 100},
        ],
        "game_state": [
            {"phase": "second_half", "start": ["b", 5], "end": ["b", 50]},
            {"phase": "halftime", "start": ["a", 90], "end": ["b", 5]},
            {"phase": "first_half", "start": ["a", 10], "end": ["a", 90]},
        ],
    }
    assert halves(record) == [("first_half", 10, 90), ("second_half", 105, 150)]


def test_the_outline_follows_the_curved_goal_lines():
    """A player just inside the middle of a goal line is inside the outline."""
    import cv2

    length, width = CAMERA.length_m, CAMERA.width_m
    spots = [[1, width / 2], [length - 1, width / 2], [length / 2, 1]]
    feet = CAMERA.world_to_image(np.array(spots, float))
    outside = CAMERA.world_to_image(
        np.array([[-1, width / 2], [length + 1, width / 2]], float)
    )

    outline = CAMERA.outline().astype(np.float32).reshape(-1, 1, 2)

    def distance(point):
        return cv2.pointPolygonTest(outline, tuple(map(float, point)), True)

    assert all(distance(p) > 0 for p in feet)
    assert all(distance(p) < 0 for p in outside)
