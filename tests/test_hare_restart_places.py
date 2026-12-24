"""Where a ball that went out comes back: near a sideline exit, or one of the end-line restarts."""

import math

import numpy as np
import pytest

from training.experiments.hare.restart_places import restart_places
from video_grouper.inference.world_geometry import build_field_geometry

OUTLINE = np.array(
    [
        [185, 1199], [2534, 1378], [3726, 1360], [5362, 1319], [7452, 1235],
        [5805, 454], [4427, 245], [3714, 203], [3253, 227], [2318, 322],
    ],
    np.float32,
)  # fmt: skip


@pytest.fixture(scope="module")
def field():
    return build_field_geometry(OUTLINE, image_size=(7680, 2160))


def kinds(places):
    return sorted(p.kind for p in places)


@pytest.mark.parametrize("xy", [(3000, 1500), (3700, 180)])
def test_over_a_sideline_it_is_thrown_in_close_by(field, xy):
    (only,) = restart_places(field, xy)
    assert only.kind == "throw_in"
    assert math.dist(only.xy, xy) < 150
    assert only.holds(field, only.xy)
    assert not only.holds(field, (5500, 900))


@pytest.mark.parametrize(
    ("xy", "corners"), [((6900, 800), (4, 5)), ((900, 700), (9, 0))]
)
def test_over_an_end_line_it_is_a_corner_a_goal_kick_or_a_goal(field, xy, corners):
    places = restart_places(field, xy)
    assert kinds(places) == ["corner", "corner", "goal_kick", "kick_off"]
    drawn = sorted(p.xy for p in places if p.kind == "corner")
    assert np.allclose(drawn, sorted(OUTLINE[list(corners)].tolist()), atol=2)
    (centre,) = [p for p in places if p.kind == "kick_off"]
    assert 3000 < centre.xy[0] < 4600 and 250 < centre.xy[1] < 1300


def test_next_to_a_corner_either_line_may_have_been_crossed(field):
    places = restart_places(field, (7440, 1270))
    assert set(kinds(places)) == {"throw_in", "corner", "goal_kick", "kick_off"}


def test_a_field_without_a_ground_fit_is_refused():
    with pytest.raises(ValueError, match="outline"):
        restart_places(build_field_geometry(None), (1, 1))
