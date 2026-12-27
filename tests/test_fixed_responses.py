"""Fixed detector responses are found by run length; resting and passing balls are kept."""

import numpy as np

from video_grouper.inference.fixed_responses import fixed_response_rows

HEIGHT = 2160


def test_a_long_run_at_one_spot_is_marked_and_the_moving_ball_is_kept():
    rng = np.random.default_rng(0)
    times = np.arange(900) * 0.2
    frames = []
    for t in times:
        fixed = [1650 + rng.normal(0, 0.7), 250 + rng.normal(0, 5), 0.70]
        ball = [2000 + 40 * t, 400 + 20 * np.sin(t), 0.40]
        frames.append([fixed, ball])
    marks = fixed_response_rows(times, frames, HEIGHT)
    # The spot's tolerance is three robust deviations, so a rare tail row stays.
    assert np.mean([m[0] for m in marks]) > 0.99
    assert not any(m[1] for m in marks)


def test_a_response_seen_in_a_third_of_the_frames_is_still_fixed():
    rng = np.random.default_rng(1)
    times = np.arange(1500) * 0.2
    frames = [
        [[3000 + rng.normal(0, 1), 230 + rng.normal(0, 1), 0.11]]
        if rng.random() < 0.35
        else []
        for _ in times
    ]
    marks = fixed_response_rows(times, frames, HEIGHT)
    seen = sum(len(m) for m in marks)
    assert seen > 400 and sum(int(m.sum()) for m in marks) >= 0.95 * seen


def test_a_ball_resting_for_set_pieces_at_the_same_spot_is_kept():
    times = np.arange(3000) * 0.2
    frames = []
    for t in times:
        # Three kick-offs from the centre spot, each a 25 s wait, minutes apart.
        resting = any(start <= t < start + 25 for start in (0, 200, 420))
        frames.append(
            [[3840.0, 900.0, 0.8]] if resting else [[3840 + 3 * t, 700.0, 0.6]]
        )
    marks = fixed_response_rows(times, frames, HEIGHT)
    assert not any(m.any() for m in marks)


def test_a_ball_crossing_a_fixed_spot_loses_only_the_rows_on_it():
    times = np.arange(900) * 0.2
    frames = []
    crossing = []
    for i in range(len(times)):
        rows = [[1650.0, 250.0, 0.7]]
        if 400 <= i < 440:
            # A dribble along the line through the spot, 12 px per detected frame.
            rows.append([1650 + 12.0 * (i - 420), 252.0, 0.5])
            crossing.append(i)
        frames.append(rows)
    marks = fixed_response_rows(times, frames, HEIGHT)
    assert all(m[0] for m in marks)
    assert sum(bool(marks[i][1]) for i in crossing) <= 1


def test_short_sequences_change_nothing():
    times = np.arange(80) * 0.2
    frames = [[[1650.0, 250.0, 0.7]] for _ in times]
    assert not any(m.any() for m in fixed_response_rows(times, frames, HEIGHT))


def test_a_fixed_response_split_across_cell_edges_keeps_its_original_row_mask():
    times = np.arange(81, dtype=float)
    frames = []
    for index in range(len(times)):
        offset = 0.25 if index % 2 else -0.25
        frames.append(
            [
                [offset, 100 + offset, 0.7],
                [-offset, 100 - offset, 0.049],
                [35 + index, 100, 0.6],
            ]
        )
    marks = fixed_response_rows(times, frames, height=250, radius=0.04)
    assert all(mark.tolist() == [True, False, False] for mark in marks)


def test_the_index_keeps_points_that_round_to_the_inclusive_tolerance():
    times = np.arange(81, dtype=float)
    frames = [[[4.0, 100.0, 0.7]] for _ in times]
    frames[40].extend([[-1e-16, 100.0, 0.7], [-1e-14, 100.0, 0.7]])
    marks = fixed_response_rows(times, frames, height=250, radius=0.04)
    assert marks[40].tolist() == [True, True, False]


def test_a_ball_that_arrives_rests_and_leaves_beside_a_fixed_response_is_kept():
    times = np.arange(1500) * 0.2
    frames = []
    for i in range(len(times)):
        rows = [[1650.0, 250.0, 0.7]]
        if 500 <= i < 560:  # arrives along the line, stopping 40 px from the spot
            rows.append([2410 - 12.0 * (i - 500), 252.0, 0.5])
        elif 560 <= i < 660:  # rests for 20 s
            rows.append([1690.0, 252.0, 0.5])
        elif 660 <= i < 720:  # leaves
            rows.append([1690 + 15.0 * (i - 660), 260.0, 0.5])
        frames.append(rows)
    marks = fixed_response_rows(times, frames, HEIGHT)
    assert all(m[0] for m in marks)
    assert not any(m[1] for m in marks if len(m) > 1)


def test_a_ball_that_rests_on_a_fixed_spot_keeps_its_arrival_and_departure():
    times = np.arange(1500) * 0.2
    frames = []
    moving = []
    for i in range(len(times)):
        rows = [[1650.0, 250.0, 0.7]]
        if 500 <= i < 560:  # arrives onto the spot itself
            rows.append([2370 - 12.0 * (i - 500), 251.0, 0.5])
            moving.append(i)
        elif (
            560 <= i < 660
        ):  # rests on it for 20 s: not separable from the fixed response
            rows.append([1651.0, 251.0, 0.5])
        elif 660 <= i < 720:  # leaves
            rows.append([1651 + 15.0 * (i - 660), 256.0, 0.5])
            moving.append(i)
        frames.append(rows)
    marks = fixed_response_rows(times, frames, HEIGHT)
    kept = sum(not marks[i][1] for i in moving)
    assert kept >= len(moving) - 3
    assert all(marks[i][1] for i in range(560, 660))


def test_equal_cells_are_taken_in_one_order_on_every_machine(monkeypatch):
    # Three still things in neighbouring cells, each in every frame. Which two are
    # one spot depends on which cell is taken first.
    times = np.arange(400) * 0.2
    frames = [[[x, 300.0, 0.7] for x in (1000.0, 1020.0, 1045.0)] for _ in times]
    real = np.argsort

    def ties_reversed(a, *args, **kwargs):
        """An unstable sort as another machine might run it."""
        if kwargs.get("kind") == "stable":
            return real(a, *args, **kwargs)
        a = np.asarray(a)
        return np.lexsort((-np.arange(len(a)), a))

    monkeypatch.setattr(np, "argsort", ties_reversed)
    marks = fixed_response_rows(times, frames, HEIGHT)
    assert all(m.tolist() == [True, True, False] for m in marks)
