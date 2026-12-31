"""The ways the camera waits for the ball (training/experiments/hare/camera_policies.py)"""

from types import SimpleNamespace

import numpy as np
import pytest

from training.experiments.hare import camera_policies as cp
from video_grouper.inference import camera_model

PER_PX = 180 / 7680


def flat(length=100.0, width=50.0, px_per_m=60.0):
    """A field seen straight from above: metres times ``px_per_m``."""
    return SimpleNamespace(field_length_m=length, field_width_m=width,
                           image_to_world=lambda p: np.asarray(p, float) / px_per_m,
                           world_to_image=lambda p: np.asarray(p, float) * px_per_m)  # fmt: skip


def exit_at(place, back, held=(1, 2, 3), ahead=(4,)):
    return {"from": 0, "place": place, "held": list(held), "ahead": list(ahead), "back": back}  # fmt: skip


def test_the_field_is_found_from_an_outline_whose_points_are_not_evenly_spaced():
    pose = camera_model.Pose((-0.3, 0.02, 0.01), (48.0, -6.0, 4.3), 100.0, 60.0)
    camera = camera_model.CameraModel(camera_model.Lens(), pose, 7680, 2160)
    on_the_lines = [(0, 0), (44, 0), (48, 0), (53, 0), (100, 0), (100, 60), (70, 60), (49, 60), (33, 60), (0, 60)]  # fmt: skip
    field = cp.Field(camera_model, camera.project(np.array(on_the_lines, float)), (7680, 2160))  # fmt: skip
    spots = np.array([(0.0, 30.0), (100.0, 30.0), (50.0, 30.0)])
    assert field.image_to_world(camera.project(spots)) == pytest.approx(spots, abs=3.0)
    goal = field.world_to_image(np.array([(0.0, field.field_width_m / 2)]))
    assert np.abs(goal - camera.project(spots[:1])).max() * PER_PX < 2.0


@pytest.mark.parametrize(
    ("place", "side", "end"),
    [
        ((50, 1), "touchline", 100.0),
        ((1, 20), "goal line", 0.0),
        ((99, 20), "goal line", 100.0),
        ((-3, 25), "goal line", 0.0),
        ((40, 53), "touchline", 0.0),
    ],
)
def test_the_nearer_line_is_the_one_the_ball_crossed(place, side, end):
    assert cp.field_side(place, 100.0, 50.0) == (side, end)


def test_the_aim_reaches_the_goal_only_if_the_place_stays_in_view():
    assert cp.towards((1000, 800), (1300, 850), 54, PER_PX) == pytest.approx((1300, 850))  # fmt: skip
    x, y = cp.towards((1000, 800), (4000, 800), 54, PER_PX)
    assert ((x - 1000) * PER_PX, y) == pytest.approx((0.8 * 27, 800))
    x, y = cp.towards((1000, 800), (1000, 2100), 54, PER_PX)
    assert (x, (y - 800) * PER_PX) == pytest.approx((1000, 0.8 * 27 * 9 / 16))


def test_a_hold_is_kept_only_when_the_ball_is_next_found_in_the_picture_held():
    frames = np.arange(0, 48, 8)
    for back_x, kept in ((3300.0, True), (4500.0, False)):
        positions = np.full((6, 2), np.nan)
        positions[5] = back_x, 60.0
        (h,) = cp.holds([exit_at((3000.0, 30.0), 5)], frames, positions, flat(), lambda p: 24.0, 54.0, PER_PX)  # fmt: skip
        assert (h["side"], h["lens"], h["aim"], h["kept"]) == ("touchline", 36.0, [3000.0, 30.0], kept)  # fmt: skip
        assert (h["from_frame"], h["back_frame"]) == (0, 40)
    (h,) = cp.holds([exit_at((3000.0, 30.0), None)], frames, positions, flat(), lambda p: 24.0, 54.0, PER_PX)  # fmt: skip
    assert not h["kept"]


def test_a_goal_line_hold_is_as_wide_as_it_goes_and_turned_to_the_goal():
    frames, positions = np.arange(0, 48, 8), np.full((6, 2), 1500.0)
    (h,) = cp.holds([exit_at((20.0, 2400.0), 5)], frames, positions, flat(), lambda p: 24.0, 54.0, PER_PX)  # fmt: skip
    assert (h["side"], h["lens"]) == ("goal line", 54.0)
    assert h["aim"][0] < 20.0 and 1500.0 <= h["aim"][1] < 2400.0
    assert (2400.0 - h["aim"][1]) * PER_PX <= 0.8 * 27 * 9 / 16 + 1e-9


def test_only_kept_holds_change_what_the_camera_is_given():
    positions = np.arange(12, dtype=float).reshape(6, 2)
    xy, sure = np.zeros((6, 2)), np.ones(6)
    kept = exit_at((5.0, 5.0), 5) | {"kept": True, "aim": [7.0, 8.0], "side": "touchline", "lens": 30.0}  # fmt: skip
    a, s = cp.given([kept], positions, xy, sure)
    assert a[1:5].tolist() == [[7, 8]] * 3 + [[10, 11]]
    assert s.tolist() == [1, 0.35, 0.35, 0.35, 0.35, 1]
    a, s = cp.given([kept | {"kept": False}], positions, xy, sure)
    assert not a.any() and s.all()
    assert not xy.any() and sure.all()


def test_the_view_is_widened_only_while_a_kept_goal_line_hold_lasts():
    frames = np.arange(100, 148, 8)
    goal = exit_at((0.0, 0.0), 5) | {"kept": True, "side": "goal line", "lens": 54.0}
    lens = cp.widened(np.full(60, 30.0), 100, [goal], frames)
    assert np.flatnonzero(lens == 54.0).tolist() == list(range(8, 25))
    for other in ({"kept": False}, {"side": "touchline"}):
        assert (cp.widened(np.full(60, 30.0), 100, [goal | other], frames) == 30.0).all()  # fmt: skip


def guarded():
    """Twelve looks: a hold that leaves from x = 100, one from x = 900 with a loss of the ball after it, and what the guard says of them."""
    frames = np.arange(0, 96, 8)
    xy = np.column_stack((np.full(12, 500.0), np.zeros(12)))
    xy[1], xy[6] = (100.0, 0.0), (900.0, 0.0)
    held, sure = xy.copy(), np.ones(12)
    held[2:5], held[7:9], held[9:11] = (100.0, 5.0), (900.0, 5.0), np.nan
    after = sure.copy()
    after[2:5], after[7:9], after[9:11] = 0.35, 0.35, 0.0
    events = {"held_transfers": [{"departure_frame": 8, "guarded_until_exclusive": 40}],
              "chained_transfers": [{"start": 48, "held_until": 64, "crowd_fallback_through": 80}, {"start": 0}]}  # fmt: skip
    return frames, (xy, sure), (held, after), events


@pytest.mark.parametrize(
    ("near", "back"),
    [
        (lambda p: False, []),
        (lambda p: True, [2, 3, 4, 7, 8, 9, 10]),
        (lambda p: p[0] < 200, [2, 3, 4]),
        (lambda p: p[0] > 800, [7, 8, 9, 10]),
    ],
)
def test_the_guard_is_taken_back_only_where_it_left_near_a_line(near, back):
    frames, (xy, sure), (held, after), events = guarded()
    a, s, log = cp.away_only(frames, (xy, sure), (held, after), events, near)
    want, want_s = held.copy(), after.copy()
    want[back], want_s[back] = xy[back], sure[back]
    np.testing.assert_array_equal(a, want)
    np.testing.assert_array_equal(s, want_s)
    assert [(q["kind"], q["from_frame"], q["looks"]) for q in log] == [("jump", 8, 3), ("chain", 48, 4)]  # fmt: skip
    assert sum(q["looks"] for q in log if q["taken_back"]) == len(back)
    assert (
        held[2, 0] == 100 and after[2] == 0.35
    )  # the guard's own track is not touched


def test_a_look_the_guard_changed_without_saying_so_is_refused():
    frames, before, (held, after), events = guarded()
    held[11] = 1.0, 1.0
    with pytest.raises(SystemExit, match="exactly one"):
        cp.away_only(frames, before, (held, after), events, lambda p: True)
    with pytest.raises(SystemExit, match="no find"):
        cp.away_only(frames, (before[0], np.zeros(12)), (held, after), events, lambda p: True)  # fmt: skip
