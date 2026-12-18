"""Goalkeepers found by position on a made-up pitch."""

from tests.test_player_track_goals import CAMERA
from training.player_tracks.keepers import find_keepers

MIDDLE = CAMERA.width_m / 2
LENGTH = CAMERA.length_m


def track(number, x, y=MIDDLE, team=None, frames=range(0, 400, 4)):
    u, v = CAMERA.world_to_image([[x, y]])[0]
    box = [u - 10, v - 60, u + 10, v]
    return {
        "id": number,
        "team": team,
        "frames": list(frames),
        "boxes": [box] * len(frames),
    }


def outfield():
    return [track(10, 25, team="A"), track(11, LENGTH - 25, team="B")]


def keepers(*tracks):
    return {k["track"]: k["end"] for k in find_keepers([*outfield(), *tracks], CAMERA)}


def test_the_deepest_person_at_each_end_is_the_keeper():
    assert keepers(track(1, 8), track(2, LENGTH - 6)) == {1: "left", 2: "right"}


def test_a_deep_defender_in_team_kit_is_not_a_keeper():
    assert keepers(track(3, 8, team="A")) == {}


def test_someone_by_the_corner_flag_does_not_hide_the_keeper():
    assert keepers(track(1, 8), track(4, 1, y=2)) == {1: "left"}


def test_a_referee_in_midfield_or_a_short_track_is_not_a_keeper():
    assert keepers(track(5, LENGTH / 2), track(6, 8, frames=range(0, 40, 4))) == {}


def test_a_player_deepest_only_briefly_is_not_a_keeper():
    late = track(1, 5, frames=range(40, 400, 4))
    assert keepers(late, track(7, 9)) == {1: "left"}


def test_someone_standing_behind_the_goal_is_not_a_keeper():
    assert keepers(track(8, -2.3)) == {}
