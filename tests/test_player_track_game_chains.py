import numpy as np

from training.player_tracks.game_chains import (
    Track,
    chains_of,
    cut_joins,
    measure,
)

CLIPS = {0: (0, 400, 20.0), 1: (400, 800, 20.0)}


def track(seg, id, first, last, x, number=None, reads=0, team="white"):
    frames = np.arange(first, last, 4)
    feet = np.tile([float(x), 10.0], (len(frames), 1))
    return Track(seg, id, team, number, frames, feet, [("21", 0.9, False, 0.9)] * reads)


def test_a_number_read_before_the_cut_names_the_track_after_it():
    tracks = [
        track(0, 1, 200, 400, x=20, number="21", reads=4),
        track(1, 1, 400, 600, x=21),
        track(1, 2, 400, 600, x=22, team="black"),
        track(1, 3, 500, 600, x=20),  # starts too long after the cut
    ]
    joins = cut_joins(tracks, CLIPS)
    assert joins == [(0, 1)]
    assert sorted(map(len, chains_of(len(tracks), joins))) == [1, 1, 2]
    result = measure(tracks, joins, CLIPS, {"21"}, "white")
    assert result["named_share"]["before"] < result["named_share"]["after"]
    assert result["off_roster"] == {}
    assert result["same_number_at_once"]["chains"] == 0


def test_no_join_over_a_break_in_the_recording():
    clips = {0: (0, 400, 20.0), 1: (4000, 4400, 20.0)}
    tracks = [track(0, 1, 200, 400, x=20), track(1, 1, 4000, 4200, x=20)]
    assert cut_joins(tracks, clips) == []
