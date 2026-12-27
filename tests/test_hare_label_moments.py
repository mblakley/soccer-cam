"""Which frames are asked about when a way may have lost the ball."""

from training.experiments.hare import label_sets as ls


def _row(way, first, last, seconds, kind, game="g"):
    return {"way": way, "game": game, "first": first, "last": last, "seconds": seconds, "kind": kind}  # fmt: skip


def test_the_named_ways_come_first_then_the_disputed():
    rows = [
        _row("other", 1000, 1100, 5.0, "disputed"),
        _row("named", 0, 100, 5.0, "both references agree"),
        _row("named", 500, 540, 2.0, "disputed"),
    ]
    assert ls.moment_frames(rows, {"named"}, cap=5) == {"g": [0, 20, 500, 520, 540]}


def test_overlapping_times_are_asked_once():
    rows = [_row("named", 0, 40, 2.0, "disputed"), _row("other", 5, 65, 3.0, "disputed")]  # fmt: skip
    assert ls.moment_frames(rows, {"named"}, cap=400) == {"g": [0, 20, 40, 65]}
