"""The filled-in ball path: what is joined, what is thrown out, and how it is compared."""

import numpy as np
import pytest

from training.experiments.hare import path_score as ps

FPS, SIZE = 20.0, (7680, 2160)


def ball_px(_):
    return 11.0  # 2 cm a pixel


def track(start, x0, step, count=5):
    return {start + i: [x0 + step * i, 900.0, "hare"] for i in range(count)}


def test_a_gap_is_filled_from_both_ends_only_up_to_the_limit():
    path = ps.fill([0, 10, 50], np.array([[0, 0], [100, 50], [0, 0]], float), 60, 20)
    assert path[5] == pytest.approx([50, 25])
    assert np.isnan(path[11:50]).all() and np.isnan(path[51:]).all()


def test_a_jump_the_ball_cannot_make_is_thrown_out():
    good = track(0, 1000, 10) | track(30, 1300, 10) | track(60, 1600, 10)
    wrong = track(15, 6000, 0, count=4)
    frames = sorted(good | wrong)
    xy = np.array([(good | wrong)[t][:2] for t in frames])
    assert [frames[i] for i in ps.joined(frames, xy, FPS, ball_px)] == sorted(good)


def test_a_kick_across_the_field_is_kept():
    # 50 m in 2 s
    seen = track(0, 1000, 0) | track(45, 3500, 0)
    frames = sorted(seen)
    xy = np.array([seen[t][:2] for t in frames])
    assert len(ps.joined(frames, xy, FPS, ball_px)) == len(frames)


def test_no_sightings_at_all():
    report, raw = ps.measure({}, {5: [0, 0]}, 40, FPS, SIZE, ball_px, [(0, 40)])
    assert raw == [] and report["joined"]["limits"]["1.0"]["covered"] == 0
    assert report["found"]["gaps"]["share_of_play_in_gaps_longer_than"]["1.0"] == 1


def test_measure_counts_play_marks_and_keeps_every_raw_sighting():
    final = track(0, 1000, 10) | track(24, 1240, 10) | track(12, 6000, 0, count=2)
    final[20] = [0, 0, "interp"]
    marks = {14: [1140.0, 900.0], 39: [1390.0, 900.0]}
    report, raw = ps.measure(final, marks, 40, FPS, SIZE, ball_px, [(0, 40)])
    assert len(raw) == 12 and sum(r["used"] for r in raw) == 10
    found, joined = report["found"]["limits"]["1.0"], report["joined"]["limits"]["1.0"]
    assert (found["covered"], found["gross"]) == (1, 1)
    assert (joined["covered"], joined["rough"], joined["gross"]) == (1, 1, 0)
    assert joined["median_deg"] == pytest.approx(0, abs=1e-6)
    assert joined["play_covered"] == pytest.approx(29 / 40)
    assert report["joined"]["limits"]["0.5"]["covered"] == 0
    assert joined["right_sighting_near"] == 2


def test_every_frame_between_close_marks_is_judged():
    path = np.full((60, 2), np.nan)
    path[:20], path[20:25], path[25:30] = [1000, 900], [1300, 900], [5000, 900]
    marks = {5: [1000, 900], 30: [1000, 900], 59: [1000, 900]}
    state = ps.judge(path, marks, SIZE, FPS)
    assert sorted(state) == [
        *range(5, 31),
        59,
    ]  # the last mark is too far from the others
    assert [state[t] for t in (5, 22, 27, 30, 59)] == [
        "right",
        "near",
        "wrong",
        "none",
        "none",
    ]


def test_losses_are_timed_and_the_unfinished_kept_apart():
    kinds = ["right"] * 10 + ["none"] * 40 + ["right"] * 5 + ["wrong"] * 5
    kinds += ["right"] * 10 + ["wrong"] * 30
    state = dict(enumerate(kinds)) | {200 + i: "none" for i in range(100)}
    got = ps.recovery(state, FPS)
    # 5 frames are too short to count; two losses run into the end of the marks
    assert got["losses"] == {
        "ended": 1,
        "unfinished": 2,
        "median_ended_s": 2.0,
        "longest_s": [5.0, 2.0, 1.5],
        "longer_than": {"2": 1, "5": 0, "10": 0},
    }
    assert got["time"]["wrong_or_none"] == pytest.approx(175 / 200)
    assert got["time"]["wrong"] == pytest.approx(35 / 200)
    assert ps.recovery({}, FPS)["losses"]["longest_s"] == []


def test_waits_are_counted_inside_the_play():
    got = ps.gaps([10, 11, 51], [(10, 60)], FPS)
    assert got["count"] == 2 and got["longest_s"] == 2.0
    assert got["share_of_play_in_gaps_longer_than"]["1.0"] == pytest.approx(0.8)
