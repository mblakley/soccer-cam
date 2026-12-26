"""The graded cost of a ball find: runs, signs, and what the tracker does with it."""

import numpy as np
import pytest

from video_grouper.inference import experiment_framer as framer
from video_grouper.inference import find_cost as fc

TIMES = np.arange(30) * 0.2
PX = 45.0  # a metre


def signs(places, inside, scores=None, away=0.0):
    rows = [np.array([[x, y, 0.6 if scores is None else s] for (x, y), s in zip(p, scores or [0.6] * len(p), strict=True)]) for p in places]  # fmt: skip
    out = [np.array([-1.0 if ok else 2.0 for ok in i]) for i in inside]
    many = [np.full(len(p), away) for p in places]
    got = fc.find_signs(TIMES[: len(rows)], rows, [np.full(len(p), PX) for p in places], out, many, 30.0)  # fmt: skip
    return [{name: s[:, i] for i, name in enumerate(fc.SIGNS)} for s in got]


def crossing():
    """A ball rolls over the line at look 10 and back at look 20; a bag lies outside all the time."""
    places = [[(1000.0 + 20 * k, 700.0), (1300.0, 900.0)] for k in range(30)]
    return places, [[k < 10 or k >= 20, False] for k in range(30)]


def test_a_ball_that_went_out_came_from_the_field_and_a_bag_did_not():
    got = signs(*crossing())
    assert got[15]["came"].tolist() == [1, 0] and got[15]["returns"].tolist() == [1, 0]
    assert got[5]["came"].tolist() == [0, 0]  # on the field it is not asked
    assert got[15]["outside"].tolist() == [1, 1]
    assert got[15]["still_outside"][1] > 0.6 > got[15]["still_outside"][0]
    assert got[15]["still_inside"].tolist() == [0, 0]
    assert got[15]["moves"][0] > 0.5 and got[15]["moves"][1] == 0


def test_a_ball_that_does_not_come_back_only_came():
    places, inside = crossing()
    got = signs(places[:20], inside[:20])
    assert got[15]["came"][0] == 1 and got[15]["returns"][0] == 0


def test_a_run_ends_at_a_long_gap_or_a_jump():
    places = [[(1000.0, 700.0)] for _ in range(12)]
    for k in (4, 5, 6):
        places[k] = []
    px = [np.full(len(p), PX) for p in places]
    names = fc.link_runs(TIMES[:12], [np.array(p).reshape(-1, 2) for p in places], px, 30.0)  # fmt: skip
    assert names[3][0] != names[7][0]  # 0.8 s
    jump = [np.array([[1000.0, 700.0]]), np.array([[1000.0 + 8 * PX, 700.0]])]
    ones = [np.array([PX])] * 2
    assert fc.link_runs(TIMES[:2], jump, ones, 10.0)[1][0] == 1
    assert fc.link_runs(TIMES[:2], jump, ones, 40.0)[1][0] == 0


def test_distance_from_the_players_counts_on_its_side_of_the_line_and_is_capped():
    got = signs([[(0.0, 0.0), (900.0, 0.0)]], [[True, False]], away=7.0)[0]
    assert got["away_inside"].tolist() == [2, 0] and got["away_outside"].tolist() == [0, 2]  # fmt: skip


def test_costs_are_a_clipped_sum():
    s = [np.zeros((2, len(fc.SIGNS)))]
    s[0][0, 0] = 1.5
    s[0][1, 1] = 1.0
    w = [1.0, 40.0] + [0.0] * (len(fc.SIGNS) - 2)
    assert fc.find_costs(s, w)[0].tolist() == [1.5, fc.MOST]
    w[0] = -3.0
    assert fc.find_costs(s, w)[0][0] == 0
    with pytest.raises(ValueError, match="numbers"):
        fc.find_costs(s, [1.0])
    with pytest.raises(ValueError, match="numbers"):
        fc.find_costs(s, [float("nan")] * len(fc.SIGNS))


class Ground:
    field_length_m, field_width_m = 100.0, 60.0

    def expected_ball_diameter_px(self, xy):
        return np.full(len(np.atleast_2d(xy)), 10.0)

    def image_to_world(self, xy):
        return np.asarray(xy, float).reshape(-1, 2) / 77.0


FIELD = [[500, 400], [7000, 400], [7000, 1800], [500, 1800]]


def track(weights=(), outline=FIELD, **more):
    """One sure find beside the field for four seconds, far from fourteen players."""
    rows = [np.array([[7400.0, 1000.0, 0.95]]) for _ in range(20)]
    feet = [np.column_stack([np.linspace(1500, 2600, 14), np.full(14, 1000.0)])] * 20
    cfg = framer.TrackConfig(angular_link=True, great_circle=True, play_zone_cost=2.5, play_lonely_deg=12.0, play_center_deg=30.0, play_zone_kth=4, find_weights=weights, **more)  # fmt: skip
    size = (7680, 2160)
    people = [framer.track_angles(f, *size, cfg) for f in feet]
    choice, _ = framer.track_ball(TIMES[:20], rows, Ground(), None, cfg, size, people, 120.0, None, framer.NEAR_PX, feet, outline)  # fmt: skip
    return choice


def test_the_charge_is_a_ban_and_the_graded_cost_is_not():
    n = len(fc.SIGNS)
    assert (np.asarray(track()) == -1).all()
    plain = (1.0,) + (0.0,) * (n - 1)
    assert (np.asarray(track(plain)) == 0).all()
    some = list(plain)
    some[fc.SIGNS.index("away_outside")] = 0.5  # twice the limit: costs 1 a look
    assert (np.asarray(track(tuple(some))) == 0).all()
    some[fc.SIGNS.index("away_outside")] = 3.0
    assert (np.asarray(track(tuple(some))) == -1).all()


def test_it_needs_the_outline():
    with pytest.raises(ValueError, match="outline"):
        track((1.0,) + (0.0,) * (len(fc.SIGNS) - 1), outline=None)


def test_settings_from_a_list():
    track_cfg, _ = framer.config_from_overrides({"track": {"find_weights": [1.0, 0.5]}})
    assert track_cfg.find_weights == (1.0, 0.5)
