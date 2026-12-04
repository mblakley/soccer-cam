import pytest

from training.cli.render_gate import sample_frames


def test_sample_frames_distinct_and_inside_ranges():
    ranges = [(3385, 38398), (44912, 79689)]
    frames = sample_frames(ranges, 200, 0)
    assert len(frames) == len(set(frames)) == 200
    assert frames == sorted(frames)
    assert all(any(lo <= g <= hi for lo, hi in ranges) for g in frames)


def test_sample_frames_is_reproducible_and_seeded():
    ranges = [(0, 999), (2000, 2999)]
    assert sample_frames(ranges, 50, 7) == sample_frames(ranges, 50, 7)
    assert sample_frames(ranges, 50, 7) != sample_frames(ranges, 50, 8)


def test_sample_frames_covers_inclusive_ends():
    assert sample_frames([(0, 4), (10, 14)], 10, 1) == [
        0,
        1,
        2,
        3,
        4,
        10,
        11,
        12,
        13,
        14,
    ]


def test_sample_frames_refuses_more_than_active_play():
    with pytest.raises(SystemExit):
        sample_frames([(0, 9)], 11, 0)
