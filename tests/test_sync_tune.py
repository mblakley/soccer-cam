"""Finding the phones' short tunes in sound. All of the sound here is made up."""

from itertools import permutations

import numpy as np
import pytest

from video_grouper.utils.sync_tune import (
    HOP,
    RATE,
    Press,
    find_tunes,
    parse_tune,
    tone_levels,
    tune_sound,
)

CAMERA_START = 1_000_000.0  # the camera's clock at the start of the sound
CAMERA_ERROR = 40.0  # how far the phones' clocks are ahead of it
FAINT = 32.0  # so quiet that its score lies between the two thresholds
TUNES = [(4, 3, 1, 0, 2), (2, 0, 1, 5, 4), (0, 5, 2, 3, 4), (0, 5, 4, 2, 3)]


def field(seconds: float, seed: int = 0) -> np.ndarray:
    """Something like a field's sound: rumble, hiss and a referee's whistle."""
    rng = np.random.default_rng(seed)
    count = round(seconds * RATE)
    hiss = rng.normal(0, 1, count)
    rumble = np.convolve(hiss, np.ones(64) / 8, "same")
    t = np.arange(round(0.6 * RATE)) / RATE
    whistle = np.sin(2 * np.pi * 2900 * t + 12 * np.sin(2 * np.pi * 30 * t))
    sound = 120 * hiss + 300 * rumble
    at = round(1.0 * RATE)
    sound[at : at + len(whistle)] += 3000 * whistle
    return sound


def play(sound: np.ndarray, tune, at: float, loud: float = 2000.0) -> None:
    start = round(at * RATE)
    played = tune_sound(tune)
    sound[start : start + len(played)] += loud * played


def listen(sound: np.ndarray, presses, window: float = 360.0):
    recorded = np.clip(sound, -32768, 32767).astype(np.int16)
    # In uneven pieces, the way a file is read.
    pieces = np.split(recorded, [700, 1724, 9001, len(recorded) // 2])
    return find_tunes(tone_levels(pieces), presses, lambda s: CAMERA_START + s, window)


def press(tune, at: float, clock: float = 0.0) -> Press:
    return Press(tune, CAMERA_START + at + CAMERA_ERROR + clock)


def test_a_tune_is_found_where_it_was_played():
    sound = field(20)
    play(sound, TUNES[0], 9.37)
    assert listen(sound, [press(TUNES[0], 9.37)]) == [pytest.approx(9.37, abs=0.1)]


def test_a_quiet_tune_is_found_across_a_piece_of_a_long_recording():
    sound = field(130)
    play(sound, TUNES[1], 59.6, loud=250)  # over the seam at 60 s
    assert listen(sound, [press(TUNES[1], 59.6)]) == [pytest.approx(59.6, abs=0.1)]


def test_nothing_is_found_when_nothing_was_played():
    sound = field(60)
    assert listen(sound, [press(t, 20 + i) for i, t in enumerate(TUNES)]) == [None] * 4


def test_somebody_elses_tune_is_not_taken():
    sound = field(20)
    play(sound, TUNES[0], 8)
    assert listen(sound, [press(TUNES[1], 8)]) == [None]


def test_four_people_pressing_within_a_second_each_get_their_own():
    sound = field(25)
    at = [10.0, 10.31, 10.52, 11.0]
    for tune, when, loud in zip(TUNES, at, (6000, 3000, 2000, 4000), strict=True):
        play(sound, tune, when, loud)
    clocks = (0.3, -0.4, 0.1, -0.2)
    found = listen(
        sound, [press(t, a, c) for t, a, c in zip(TUNES, at, clocks, strict=True)]
    )
    assert found == [pytest.approx(a, abs=0.15) for a in at]


def test_a_phone_that_was_not_heard_is_not_given_a_place():
    sound = field(25)
    play(sound, TUNES[0], 10)
    play(sound, TUNES[1], 10.4)
    found = listen(sound, [press(t, 10.2) for t in TUNES[:3]])
    assert found[:2] == [pytest.approx(10, abs=0.1), pytest.approx(10.4, abs=0.1)]
    assert found[2] is None


def test_the_same_tune_twice_within_the_clocks_error_is_left_open():
    sound = field(25)
    play(sound, TUNES[0], 10)
    play(sound, TUNES[0], 10.7)
    assert listen(sound, [press(TUNES[0], 10), press(TUNES[0], 10.7)]) == [None, None]


def test_the_same_tune_minutes_apart_is_told_apart_by_the_clock():
    sound = field(100)
    play(sound, TUNES[0], 10)
    play(sound, TUNES[0], 80)
    found = listen(sound, [press(TUNES[0], 10), press(TUNES[0], 80)])
    assert found == [pytest.approx(10, abs=0.1), pytest.approx(80, abs=0.1)]


@pytest.mark.parametrize("gap", [5, 50, 90])
def test_a_second_press_heard_alone_is_not_taken_for_the_first(gap):
    """One tune, two presses it could belong to: either would give another clock."""
    sound = field(110)
    play(sound, TUNES[0], 8 + gap)
    presses = [press(TUNES[0], 8), press(TUNES[0], 8 + gap)]
    assert listen(sound, presses) == [None, None]
    # Somebody else who was heard settles it.
    play(sound, TUNES[1], 9.4 + gap)
    found = listen(sound, [*presses, press(TUNES[1], 9.4 + gap)])
    assert found == [
        None,
        pytest.approx(8 + gap, abs=0.1),
        pytest.approx(9.4 + gap, abs=0.1),
    ]


def test_a_tune_further_from_the_phones_time_than_the_window_is_not_used():
    sound = field(40)
    play(sound, TUNES[0], 30)
    assert listen(sound, [press(TUNES[0], 30)], window=CAMERA_ERROR - 5) == [None]


def test_a_find_that_moves_the_tags_by_minutes_must_be_surer():
    """A tune at 9 to 12 dB counts when the clocks nearly agree, not when they are far off."""
    sound = field(20)
    play(sound, TUNES[0], 9, loud=FAINT)
    near, far = CAMERA_START + 9 + 50, CAMERA_START + 9 + 180
    assert listen(sound, [Press(TUNES[0], near)]) == [pytest.approx(9, abs=0.1)]
    assert listen(sound, [Press(TUNES[0], far)]) == [None]
    play(sound, TUNES[0], 9, loud=2000)
    assert listen(sound, [Press(TUNES[0], far)]) == [pytest.approx(9, abs=0.1)]


def test_sound_shorter_than_a_tune_is_fine():
    assert listen(field(2)[: RATE // 2], [press(TUNES[0], 0)]) == [None]
    assert find_tunes(tone_levels([]), [press(TUNES[0], 0)], lambda s: s, 1) == [None]


def test_levels_are_the_same_in_one_piece_and_in_many():
    sound = field(7).astype(np.int16)
    whole = tone_levels([sound], seconds=60)
    parts = tone_levels(np.array_split(sound, 13), seconds=2)
    assert abs(len(whole.power) - 7 / HOP) < 20
    np.testing.assert_allclose(parts.power, whole.power[: len(parts.power)], rtol=0.02)


def test_only_the_five_note_pattern_is_a_tune():
    assert parse_tune("v2-G6-E7-B6-C7-D7") == (0, 5, 2, 3, 4)
    names = ("G6", "A6", "B6", "C7", "D7", "E7")
    parsed = {parse_tune("-".join(("v2", *p))) for p in permutations(names, 5)}
    assert len(parsed) == 720
    for other in (
        None,
        "",
        "v1-2500hz-1s",
        "v2-G6-G6-B6-C7-D7",
        "v2-G6-E7-B6-C7",
        "v2-G6-E7-B6-C7-F7",
        "v3-G6-E7-B6-C7-D7",
    ):
        assert parse_tune(other) is None
