"""The schedule's planned half length in the game-phase detector.

Synthetic signal sets (player curve + whistle blasts) for youth-length games: the
detector must accept 25- and 30-minute halves it can now check against, use the
half length to pick the full-time whistle and the kickoff/end priors, and keep
today's behaviour when no half length is known.
"""

from __future__ import annotations

import numpy as np
import pytest

from video_grouper.inference.phase_detector import fuse_phases, half_tolerance_min

STEP = 12.0
KEYS = ("kickoff", "halftime", "second_half", "end")


def _game(
    h1,
    h2,
    *,
    brk=8.0,
    pre=2.0,
    post=3.0,
    linger=0.0,
    whistles=True,
    extra_multis=(),
    end_multi=True,
    cut_after_2h_min=None,
):
    """Signals for a trimmed game: kickoff whistle, halftime double blast, 2nd-half
    whistle and full-time double blast, with a full field in play and an empty one
    otherwise. ``linger`` keeps the players on after full-time; ``extra_multis``
    are further double blasts (seconds after the true end)."""
    ko = pre * 60
    ht = ko + h1 * 60
    sh = ht + brk * 60
    end = sh + h2 * 60
    dur = end + (linger + post) * 60
    if cut_after_2h_min is not None:  # the recording stops mid 2nd half
        dur = sh + cut_after_2h_min * 60
    ts = np.arange(0, dur + STEP, STEP)
    cnt = np.where((ts >= ko - 30) & (ts < ht + 20), 14, 1).astype(np.float32)
    cnt[(ts >= sh - 30) & (ts < end + 20 + linger * 60)] = 14
    events = []
    if whistles:
        events += [(ko, False), (ht, True), (sh, False), (end, end_multi)]
    events += [(end + dt, True) for dt in extra_multis]
    events = [(t, m) for t, m in events if t <= dur]
    blasts, multis = [], []
    for t, multi in sorted(events):
        blasts += [t, t + 1.0] if multi else [t]
        if multi:
            multis.append(t)
    signals = {
        "ts": ts,
        "cnt": cnt,
        "dur": float(ts[-1]),
        "blasts": blasts,
        "multis": multis,
        "blast_loud": [30.0] * len(blasts),
        "ball_ev": [],
        "ball_center": [],
        "sr": 16000,
        "poly": [[0, 0], [1000, 0], [1000, 500], [0, 500]],
    }
    return signals, dict(zip(KEYS, (ko, ht, sh, end), strict=True))


def _errors(result, truth):
    return {k: abs(result["times"][k] - truth[k]) for k in KEYS}


@pytest.mark.parametrize("half", [25, 30])
def test_a_clean_youth_game_fits_with_and_without_the_half_length(half):
    signals, truth = _game(half, half)
    for kwargs in ({}, {"half_length_minutes": half}):
        result = fuse_phases(signals, **kwargs)
        assert result["ok"], result["reasons"]
        assert max(_errors(result, truth).values()) <= STEP


@pytest.mark.parametrize("half", [25, 30])
def test_stoppage_time_within_the_tolerance_passes(half):
    """A 2nd half 4.5 min longer than the 1st fails the default 3-minute asymmetry
    check, but is within the tolerance of the planned half length."""
    signals, truth = _game(half, half + 4.5)
    assert fuse_phases(signals)["reasons"] == ["asym=4.5"]
    result = fuse_phases(signals, half_length_minutes=half)
    assert result["ok"], result["reasons"]
    assert max(_errors(result, truth).values()) <= STEP


def test_a_whistle_after_full_time_is_not_taken_as_the_end():
    """Players stay on after a 30-minute 2nd half and a double blast comes 7 min
    later. Without a half length that whistle is full-time; with one, the end is
    searched near 2nd-half kickoff + 30 min."""
    signals, truth = _game(30, 30, linger=8, extra_multis=(7 * 60,))
    default = fuse_phases(signals)
    assert abs(default["times"]["end"] - (truth["end"] + 7 * 60)) <= 1
    assert not default["ok"]

    result = fuse_phases(signals, half_length_minutes=30)
    assert result["ok"], result["reasons"]
    assert abs(result["times"]["end"] - truth["end"]) <= 1


def test_without_whistles_the_half_length_anchors_end_and_kickoff():
    """No whistle at all and players linger 10 min after full-time: the player
    curve overshoots the end, and the kickoff prior (halftime - 2nd half) inherits
    the error. The planned half length corrects both."""
    signals, truth = _game(25, 25, whistles=False, linger=10)
    default = fuse_phases(signals)
    assert not default["ok"]
    assert _errors(default, truth)["end"] > 9 * 60

    result = fuse_phases(signals, half_length_minutes=25)
    assert result["ok"], result["reasons"]
    errors = _errors(result, truth)
    assert errors["end"] <= 2 * STEP
    assert errors["kickoff"] <= 2 * STEP
    assert "half" in result["used"]


def test_short_halves_pass_only_with_the_half_length():
    """A 12-minute half fails the default 15-50 minute 2nd-half range."""
    signals, _ = _game(12, 12)
    assert fuse_phases(signals)["reasons"] == ["h2=12.0"]
    assert fuse_phases(signals, half_length_minutes=12)["ok"]


def test_a_fit_far_from_the_planned_half_is_rejected():
    signals, _ = _game(25, 25)
    result = fuse_phases(signals, half_length_minutes=40)
    assert not result["ok"]
    assert result["reasons"] == ["h1=25.0(half=40)", "h2=25.0(half=40)"]


@pytest.mark.parametrize("value", [None, 0])
def test_no_half_length_keeps_todays_result(value):
    signals, _ = _game(30, 34.5, linger=8, extra_multis=(7 * 60,))
    base = fuse_phases(signals)
    result = fuse_phases(signals, half_length_minutes=value)
    assert result["times"] == base["times"]
    assert result["reasons"] == base["reasons"]
    assert result["half_length_min"] is None


def test_tolerance_grows_with_the_half():
    assert half_tolerance_min(25) == 5
    assert half_tolerance_min(45) == pytest.approx(6.75)


def test_a_single_final_whistle_beats_a_later_double_blast():
    """Full-time merged into one blast at 30 min; a post-game double blast
    comes 7 min later with players still on. The in-window whistle is the end."""
    signals, truth = _game(30, 30, linger=8, extra_multis=(7 * 60,), end_multi=False)
    result = fuse_phases(signals, half_length_minutes=30)
    assert result["ok"], result["reasons"]
    assert abs(result["times"]["end"] - truth["end"]) <= 1


def test_a_recording_cut_short_keeps_its_end_inside_the_video():
    """No whistles, and the recording stops 15 min into a 25-minute 2nd half.
    The planned end would be after the video: the end stays where play stops
    and the fit is rejected, never reported as ok with an impossible time."""
    signals, _ = _game(25, 25, whistles=False, cut_after_2h_min=15)
    result = fuse_phases(signals, half_length_minutes=25)
    assert result["times"]["end"] <= float(signals["ts"][-1])
    assert not result["ok"]
