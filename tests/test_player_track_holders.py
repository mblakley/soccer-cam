"""One shirt number is on one track of a team at a time."""

from collections import Counter

from training.player_tracks.holders import one_holder, stretches
from training.player_tracks.run import track_entry
from training.player_tracks.tracking import Piece


def piece(start, end, x=0.0, reads=(), known=None, team="A"):
    """Samples 0.2 s apart; ``reads`` maps a sample's frame to its read."""
    frames = list(range(start, end))
    reads = dict(reads)
    out = Piece(
        frames=frames,
        times=[f * 0.2 for f in frames],
        boxes=[(x, 0.0, x + 1, 2.0)] * len(frames),
        teams=[team] * len(frames),
        inside=[1.0] * len(frames),
        colours=[None] * len(frames),
        reads=[reads.get(f) for f in frames],
        spots=[(x, 0.0)] * len(frames),
        keys=[(x, 0.0)] * len(frames),
        kits=[None] * len(frames),
    )
    if known:
        out.known = known
    return out


def shows(number, frames):
    return dict.fromkeys(frames, (number, 0.9, False, 0.9))


def assert_one_holder(pieces):
    worn = Counter((p.side, p.held, f) for p in pieces if p.held for f in p.frames)
    assert max(worn.values(), default=0) <= 1


def test_better_shown_track_keeps_the_number():
    strong = piece(0, 100, reads=shows("7", range(0, 100, 5)), known="7")
    weak = piece(0, 100, x=20, reads=shows("7", range(0, 100, 20)), known="7")
    out = one_holder([weak, strong])
    assert [p.held for p in out] == [None, "7"]
    assert_one_holder(out)


def test_only_the_shared_time_is_lost():
    strong = piece(0, 100, reads=shows("7", range(0, 100, 5)), known="7")
    weak = piece(50, 200, x=20, reads=shows("7", [150, 160, 170, 180]), known="7")
    out = one_holder([strong, weak])
    assert [(p.frames[0], p.frames[-1], p.held) for p in out] == [
        (0, 99, "7"),
        (50, 99, None),
        (100, 199, "7"),
    ]
    assert track_entry(1, out[1])["number"] is None


def test_stretch_that_shows_another_number_takes_it():
    first = piece(0, 50, reads=shows("7", range(0, 50, 5)), known="7")
    # The same track after a gap, on somebody who wears 9.
    later = shows("9", range(100, 150, 10))
    for name in ("frames", "times", "boxes", "teams", "reads", "spots", "keys"):
        getattr(first, name).extend(getattr(piece(100, 150, reads=later), name))
    for name in ("inside", "colours", "kits"):
        getattr(first, name).extend(getattr(piece(100, 150), name))
    nine = piece(200, 250, x=5, reads=shows("9", range(200, 250, 5)), known="9")
    out = one_holder([first, nine])
    assert [p.held for p in out] == ["7", "9", "9"]


def test_other_team_may_wear_the_same_number():
    ours = piece(0, 50, reads=shows("7", range(0, 50, 5)), known="7")
    theirs = piece(0, 50, x=9, reads=shows("7", range(0, 50, 5)), known="7", team="B")
    assert [p.held for p in one_holder([ours, theirs])] == ["7", "7"]


def test_jump_and_gap_cut_a_track():
    one = piece(0, 20)
    one.spots[10:] = [(30.0, 0.0)] * 10
    one.times[15:] = [t + 5 for t in one.times[15:]]
    assert stretches(one) == [(0, 10), (10, 15), (15, 20)]
