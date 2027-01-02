"""A field measured from the people on it, on made-up cameras where the size is known."""

import numpy as np
import pytest

from training.cli.field_size_from_people import (
    PERSON_BOX_M,
    axes,
    camera_by_marks,
    points_of_outline,
    size_of,
    tilt_from_people,
    why_decline,
    width_from_length,
)
from video_grouper.inference.world_geometry import PanoramaProjection

VIEW = PanoramaProjection(7680, 2160)
PITCH, ROLL = np.radians([22.0, -1.5])


def _scene(length, width, camera, *, person=PERSON_BOX_M, people=4000):
    """An outline, boxes of people of different heights, and a function that sees a point of the field."""
    rng = np.random.default_rng(0)
    down, right, ahead = axes(PITCH, ROLL)

    def see(points, up):
        q = np.asarray(points, float) - [length / 2, -5]
        below = camera - np.asarray(up, float)
        return VIEW.rays_to_pixels(
            q[:, :1] * right + q[:, 1:] * ahead + below[:, None] * down
        )

    along = np.linspace(0, length, 5)
    near = np.column_stack([along, np.zeros(5)])
    far = np.column_stack([along[::-1], np.full(5, width)])
    outline = see(np.concatenate([near, far]), np.zeros(10))
    at = rng.uniform([1, 1], [length - 1, width - 1], (people, 2))
    feet = see(at, np.zeros(people))
    heads = see(at, person * rng.normal(1, 0.1, people))
    wide = (feet[:, 1] - heads[:, 1]) * 0.2
    left = np.minimum(feet[:, 0], heads[:, 0]) - wide  # towards the sides people lean
    right_edge = np.maximum(feet[:, 0], heads[:, 0]) + wide
    boxes = np.column_stack([left, heads[:, 1], right_edge, feet[:, 1]])
    return outline, boxes + rng.normal(0, 1.5, boxes.shape), see


@pytest.mark.parametrize(
    ("length", "width", "camera"), [(95, 60, 4.2), (68, 46, 4.9), (40, 24, 3.7)]
)
def test_people_give_the_tilt_and_the_size(length, width, camera):
    outline, boxes, _ = _scene(length, width, camera)
    tilt = tilt_from_people(boxes, outline, VIEW)
    assert tilt is not None
    pitch, roll, person = tilt
    assert np.degrees([pitch, roll]) == pytest.approx([22.0, -1.5], abs=0.2)
    assert PERSON_BOX_M / person == pytest.approx(camera, rel=0.03)
    size = size_of(points_of_outline(outline), VIEW, pitch, roll)
    assert size["near_line"] * camera == pytest.approx(length, rel=0.02)
    assert size["width"] * camera == pytest.approx(width, rel=0.06)


def test_a_wrong_tilt_spoils_the_width_and_not_the_near_line():
    outline, _, _ = _scene(95, 60, 4.2)
    points = points_of_outline(outline)
    right = size_of(points, VIEW, PITCH, ROLL)
    wrong = size_of(points, VIEW, PITCH + np.radians(0.5), ROLL)
    assert wrong["near_line"] == pytest.approx(right["near_line"], rel=0.02)
    assert wrong["width"] < 0.9 * right["width"]


def test_the_circle_and_the_goals_give_the_camera_height():
    _, _, see = _scene(95, 60, 4.2)
    goals = [
        see([[x, 26.34]] * 2 + [[x, 33.66]] * 2, [0, 2.44, 0, 2.44]) for x in (0, 95)
    ]
    circle = see([[47.5 - 9.15, 30], [47.5 + 9.15, 30]], [0, 0])
    got = camera_by_marks({"circle": circle, "goals": goals}, VIEW, PITCH, ROLL)
    assert got["circle"] == pytest.approx(4.2, rel=0.001)
    assert got["goal_height"] == pytest.approx(4.2, rel=0.001)
    assert got["goal_widths"] == pytest.approx([4.2, 4.2], rel=0.001)


def test_a_few_people_say_nothing():
    outline, boxes, _ = _scene(95, 60, 4.2)
    assert tilt_from_people(boxes[:200], outline, VIEW) is None
    assert tilt_from_people([], outline, VIEW) is None


def test_the_near_line_needs_good_corners_and_a_known_lens():
    """One degree at both corners, or one percent of the lens angle, is most of a 10% error."""
    outline, _, _ = _scene(95, 60, 4.2)
    points = points_of_outline(outline)
    right = size_of(points, VIEW, PITCH, ROLL)["near_line"]
    degree = VIEW.src_w / VIEW.hfov_deg
    (u, v), (w, z) = points["near_left"], points["near_right"]
    lower = points | {"near_left": [u, v + degree], "near_right": [w, z + degree]}
    assert size_of(lower, VIEW, PITCH, ROLL)["near_line"] < 0.9 * right
    lens = PanoramaProjection(VIEW.src_w, VIEW.src_h, 180 * 1.01)
    assert size_of(points, lens, PITCH, ROLL)["near_line"] > 1.04 * right


def test_the_usual_width():
    assert width_from_length(95) == pytest.approx(57, abs=1)
    assert width_from_length(68) == pytest.approx(42.5, abs=1)
    assert width_from_length(30) == pytest.approx(20, abs=1)


@pytest.mark.parametrize(
    ("length", "person", "seen", "goals", "why"),
    [
        (50, 1.55, True, None, ""),
        (50, 1.55, True, 54, ""),
        (50, 1.55, False, None, "a near corner was not seen"),
        (140, 1.55, True, None, "no field is this long"),
        (50, 2.3, True, None, "players would not be this tall"),
        (50, 1.55, True, 65, "the touchline and the goals disagree"),
        (90, 1.55, True, None, "it can't be told from full size"),
    ],
)
def test_when_to_keep_the_full_size(length, person, seen, goals, why):
    got = why_decline(length, person, corners_seen=seen, goal_to_goal_m=goals)
    assert got == why
