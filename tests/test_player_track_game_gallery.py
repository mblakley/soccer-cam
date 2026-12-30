import numpy as np

from training.player_tracks.game_chains import Track
from training.player_tracks.game_gallery import Player, assign, why_unnamed

RED, BLUE = np.array([1.0, 0.0]), np.array([0.0, 1.0])


def track(id, first, last, x):
    frames = np.arange(first, last, 4)
    return Track(0, id, "white", None, frames, np.tile([x, 10.0], (len(frames), 1)))


def test_assigns_by_look_only_where_the_player_could_be():
    tracks = [
        track(1, 0, 200, 10.0),  # number 7, red
        track(2, 0, 200, 50.0),  # number 9, blue
        track(3, 300, 500, 12.0),  # red, near where 7 left off
        track(4, 100, 300, 12.0),  # red, but 7 is on the field already
        track(5, 204, 400, 90.0),  # red, too far to have run there
    ]
    players = {("white", "7"): Player(), ("white", "9"): Player()}
    players["white", "7"].add(0, tracks[0], [RED])
    players["white", "9"].add(1, tracks[1], [BLUE])
    looks = {2: RED, 3: RED, 4: RED}
    chosen = assign(players, tracks, [2, 3, 4], looks, fps=20.0)
    assert {i: got[0] for i, got in chosen.items()} == {2: "7"}


def test_why_a_piece_stays_unnamed():
    assert why_unnamed([]) == "no_reads"
    assert why_unnamed([("21", 0.9)]) == "below_threshold"
    assert why_unnamed([("21", 3.0), ("11", 2.0)]) == "conflicting"
