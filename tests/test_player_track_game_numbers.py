import numpy as np

from training.player_tracks.game_chains import Track
from training.player_tracks.game_numbers import evidence, solve


def track(id, first, last, x, raw):
    frames = np.arange(first, last, 4)
    feet = np.tile([x, 10.0], (len(frames), 1))
    return Track(0, id, "white", None, frames, feet, raw=raw)


def test_weak_reads_add_up_and_half_a_number_is_no_rival():
    assert evidence([("24", 0.3), ("24", 0.3), ("2", 0.4)])[0] == "24"
    assert evidence([("1", 0.9)]) is None


def test_the_stronger_piece_takes_the_number():
    tracks = [
        track(1, 0, 200, 10.0, [("21", 0.9)] * 4),
        track(2, 100, 300, 40.0, [("21", 0.4)] * 2),  # at the same time
        track(3, 204, 400, 90.0, [("21", 0.4)] * 2),  # too far to run
        track(4, 300, 500, 12.0, [("21", 0.4)] * 2),
        track(5, 600, 700, 12.0, [("88", 0.9)] * 4),  # not on the roster
    ]
    got = solve(tracks, 20.0, {"21"}, "white")
    assert sorted(got) == [0, 3]
