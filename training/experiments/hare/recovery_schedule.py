"""Schedule Detector B from source time alone, with separate full and local limits."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class RecoveryPolicy:
    """All delays and intervals use microseconds from the first native picture."""

    full_period_us: int = 28_000_000
    second_full_us: int = 9_000_000
    full_gap_us: int = 6_000_000
    full_gap_when_near_us: int = 12_000_000
    local_period_us: int = 4_000_000
    second_local_us: int = 1_000_000
    local_gap_us: int = 450_000
    local_tiles: int = 2


POLICY = RecoveryPolicy()


def source_us(seconds: float) -> int:
    if not isfinite(seconds) or seconds < 0:
        raise ValueError("Need a nonnegative finite source timestamp")
    return round(seconds * 1_000_000)


def _limit(now: int, second: int, period: int) -> int:
    # The first search is available immediately. Preserve unused calls through
    # easy passages so a later difficult sequence can request several searches.
    return 1 if now < second else 2 + (now - second) // period


class RecoverySchedule:
    """One ledger per film. A backwards request cannot rewind an earlier debit."""

    def __init__(self) -> None:
        self.full_calls = self.local_calls = 0
        self.last_full_us: int | None = None
        self.last_local_us: int | None = None

    def reserve(self, now: int, *, near_first: bool) -> str:
        if now < 0:
            raise ValueError("Negative source time")
        gap = POLICY.full_gap_when_near_us if near_first else POLICY.full_gap_us
        if (
            self.last_full_us is None or now - self.last_full_us >= gap
        ) and self.full_calls < _limit(
            now, POLICY.second_full_us, POLICY.full_period_us
        ):
            self.last_full_us = now
            self.full_calls += 1
            return "full"
        if (
            near_first
            and (
                self.last_local_us is None
                or now - self.last_local_us >= POLICY.local_gap_us
            )
            and self.local_calls
            < _limit(now, POLICY.second_local_us, POLICY.local_period_us)
        ):
            self.last_local_us = now
            self.local_calls += 1
            return "local"
        return "deferred"
