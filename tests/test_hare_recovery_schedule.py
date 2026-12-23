"""Recovery decisions for a native, possibly irregular presentation clock."""

import pytest

from training.experiments.hare.recovery_schedule import RecoverySchedule, source_us


def test_first_attempts_and_exact_refill_boundaries():
    schedule = RecoverySchedule()
    calls = [
        (0, False, "full"),
        (1, True, "local"),
        (999_999, True, "deferred"),
        (1_000_000, True, "local"),
        (4_999_999, True, "deferred"),
        (5_000_000, True, "local"),
        (8_999_999, False, "deferred"),
        (9_000_000, False, "full"),
        (36_999_999, False, "deferred"),
        (37_000_000, False, "full"),
    ]
    for now, near, mode in calls:
        assert schedule.reserve(now, near_first=near) == mode
    assert schedule.full_calls == schedule.local_calls == 3


def test_saved_allowance_still_respects_cadence_and_backwards_requests():
    s = RecoverySchedule()
    calls = [
        (100, True, "full"),
        (101, True, "local"),
        (101.449999, True, "deferred"),
        (101.45, True, "local"),
        (105.999999, False, "deferred"),
        (106, False, "full"),
        (101, True, "deferred"),
        (117.999999, True, "local"),
        (118, True, "full"),
        (118, False, "deferred"),
    ]
    for sec, near, mode in calls:
        assert s.reserve(source_us(sec), near_first=near) == mode
    assert s.full_calls == s.local_calls == 3


def test_90_minutes_have_bounded_work_even_in_continuous_loss():
    s = RecoverySchedule()
    for sec in range(5401):
        s.reserve(source_us(sec), near_first=False)
        s.reserve(source_us(sec), near_first=True)
    assert s.full_calls == 194
    assert s.local_calls == 1351


def test_source_timing_uses_presentation_time_to_microsecond_precision():
    assert source_us(1_350_000 * (1 / 150_000)) == 9_000_000
    assert source_us(0.6 - 0.15) == 450_000
    assert source_us(10.9999991) == 10_999_999
    for sec in (-1e-9, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="timestamp"):
            source_us(sec)
    with pytest.raises(ValueError, match="Negative"):
        RecoverySchedule().reserve(-1, near_first=True)
