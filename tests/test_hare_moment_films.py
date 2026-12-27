"""Which moments are filmed first, and from where to where."""

from training.experiments.hare import moment_films as mf


def _row(moment, way, seconds, kind):
    return {"moment": moment, "way": way, "seconds": seconds, "kind": kind}


def test_agreed_moments_come_first_then_the_longest():
    rows = [
        _row(1, "w", 6.0, "disputed"),
        _row(2, "w", 23.0, "disputed"),
        _row(3, "w", 7.0, "both references agree"),
        _row(4, "other", 30.0, "disputed"),
    ]
    assert [r["moment"] for r in mf.ordered(rows, "w")] == [3, 2, 1]


def test_four_seconds_either_side_inside_one_segment():
    segments = [{"global_offset": 0, "frames": 1000}, {"global_offset": 1000, "frames": 1000}]  # fmt: skip
    seg, first, last = mf.window(segments, 1500, 1600, 20.0)
    assert (seg["global_offset"], first, last) == (1000, 420, 680)
    assert mf.window(segments, 20, 990, 20.0)[1:] == (0, 1000)
