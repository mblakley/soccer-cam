"""Playing time: which numbers were on the field, solved for a whole team."""

import numpy as np

from training.player_tracks.playing_time import (
    agreed_numbers,
    intervals,
    moment_times,
    play_bins,
    score_moments,
    seen_bins,
    solve,
)

BINS = 240  # 20 minutes of 5 s


def seen_rows(rows):
    out = np.zeros((len(rows), BINS))
    for i, spans in enumerate(rows):
        for a, b in spans:
            out[i, a:b] = 1
    return out


def test_a_gap_is_playing_time_when_nobody_else_took_the_place():
    seen = seen_rows([[(0, 60), (150, 240)], [(0, 240)]])
    on = solve(seen, [0], places=2)
    assert on.all()


def test_a_gap_is_time_off_when_another_player_fills_the_place():
    seen = seen_rows([[(0, 60), (170, 240)], [(0, 240)], [(65, 165)]])
    on = solve(seen, [0], places=2)
    assert on.sum(0).max() <= 2
    assert not on[0, 80:160].any()
    assert on[0, :55].all() and on[0, 175:].all()
    assert on[2, 70:160].all()


def test_a_short_misread_does_not_put_a_player_on():
    seen = seen_rows([[(0, 240)], [(0, 240)], [(100, 102)]])
    assert not solve(seen, [0], places=2)[2].any()


def test_changing_at_half_time_is_free():
    seen = seen_rows([[(0, 120)], [(120, 240)]])
    on = solve(seen, [0, 120], places=1)
    assert on[0].tolist() == [True] * 120 + [False] * 120
    assert (on.sum(0) == 1).all()


def test_seen_time_counts_only_frames_in_play():
    times, breaks = play_bins([(0, 1000), (3000, 4000)], 20.0)
    assert breaks == [0, 10] and len(times) == 20
    piece = ({"frames": list(range(900, 3104, 4))}, None, "7")
    seen = seen_bins([piece], ["7"], times, 20.0, 4)
    assert np.flatnonzero(seen[0] > 0).tolist() == [9, 10, 11]


def test_intervals_end_at_half_time():
    times = np.array([0.0, 5.0, 10.0, 100.0, 105.0])
    assert intervals([1, 1, 0, 1, 1], times, 5.0) == [[0.0, 10.0], [100.0, 110.0]]
    assert intervals([1, 1, 1, 1, 0], times, 5.0) == [[0.0, 15.0], [100.0, 105.0]]


def test_moments_are_the_same_every_time_and_inside_play():
    play = [(0, 20000), (30000, 50000)]
    times = moment_times(play, 20.0)
    assert times == moment_times(play, 20.0)
    assert all(any(a <= t * 20 <= b for a, b in play) for t in times)


def test_only_numbers_both_readers_saw_count():
    views = [{"moment": 0, "t": 50, "row": r} for r in range(4)]

    def reader(*rows):
        return [
            {"moment": 0, "row": r, "kind": k, "number": n}
            for r, (k, n) in enumerate(rows)
        ]

    a = reader(("team", "7"), ("team", "3"), ("other", "9"), ("team", None))
    b = reader(("team", "7"), ("team", "8"), ("other", "9"), ("team", "12"))
    assert agreed_numbers(views, a, b) == [
        {"t": 50, "numbers": ["7"], "disputed": ["12", "3", "8"]}
    ]


def test_wrong_on_counts_only_what_open_places_cannot_explain():
    spans = {n: [[0, 100]] for n in ("7", "9", "4")}
    got = score_moments(spans, [{"t": 50, "numbers": ["7", "12"]}], places=3)
    assert got["read_on_field"] == 2 and got["said_on_of_those"] == 1
    assert got["missed"] == [{"minute": 0.8, "number": "12"}]
    assert got["surely_wrong_on"] == 1
