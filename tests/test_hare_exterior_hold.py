"""Native clock, exterior distance and repair behavior for publication."""

import numpy as np
import pytest

from training.experiments.hare.exterior_hold import ExteriorHold, eligible

FIELD = [[100, 0], [400, 0], [400, 200], [100, 200]]
OUTSIDE = (20, 100, "hare")  # Exactly eight diameters beyond the touchline.


def gate(stabilize=lambda t, xy: xy, diameter=lambda xy: 10):
    return ExteriorHold(FIELD, diameter, stabilize)


def test_clock_boundary_and_carried_stationary_claim():
    hold = gate()
    times = [0.0, 0.16, 0.30, 0.44, 0.499, 0.5, 0.55]
    results = [hold.observe(t, s, OUTSIDE) for t, s in enumerate(times)]
    assert results == [False] * 5 + [True, True]
    # No moving average. One diameter is allowed, further drift starts afresh.
    assert hold.observe(7, 0.60, (20, 110, "hare"))
    assert not hold.observe(8, 0.65, (20, 111, "hare"))
    assert not hold.observe(9, 0.70, (20, 120, "hare"))


def test_missing_claims_use_elapsed_time_since_last_measurement():
    hold = gate()
    assert not any(hold.observe(t, t / 20, OUTSIDE) for t in range(10))
    assert not hold.observe(10, 0.50, None)
    assert hold.observe(11, 0.55, OUTSIDE)
    assert not hold.observe(12, 0.65, None)
    assert not hold.observe(13, 0.711, OUTSIDE)


def test_raw_distance_and_registered_stationarity_are_separate():
    hold = gate(lambda t, xy: (xy[0] + 2 * t, xy[1]))
    results = [hold.observe(t, t / 20, (20 - 2 * t, 100, "hare")) for t in range(11)]
    assert results == [False] * 10 + [True]
    assert not hold.observe(11, 0.55, (20.1, 100, "hare"))
    moving = gate(lambda t, xy: (xy[0] + 3 * t, xy[1]))
    assert not any(moving.observe(t, t / 20, OUTSIDE) for t in range(60))


def test_on_field_injury_pause_and_nearby_exterior_reset_the_hold():
    hold = gate()
    for t in range(600):
        assert not hold.observe(t, t / 20, (200, 100, "tortoise"))
    assert not any(hold.observe(t, t / 20, OUTSIDE) for t in range(600, 610))
    assert not hold.observe(610, 30.5, (20.1, 100, "hare"))
    assert not hold.observe(611, 30.55, OUTSIDE)


@pytest.mark.parametrize("invalid", [None, (float("nan"), 1), (1, float("inf")), ()])
def test_unregistered_claim_breaks_continuity_and_stays_visible(invalid):
    hold = gate(lambda t, xy: invalid if t == 11 else xy)
    results = [hold.observe(t, t / 20, OUTSIDE) for t in range(13)]
    assert results == [False] * 10 + [True, False, False]


def test_singular_stabilization_cannot_support_a_veto():
    def stabilize(t, xy):
        if t == 11:
            raise np.linalg.LinAlgError("singular transform")
        return xy

    hold = gate(stabilize)
    results = [hold.observe(t, t / 20, OUTSIDE) for t in range(13)]
    assert results == [False] * 10 + [True, False, False]


@pytest.mark.parametrize("invalid", [0, -1, float("nan"), float("inf")])
def test_invalid_scale_cannot_support_a_veto(invalid):
    hold = gate(diameter=lambda xy: invalid if xy[1] == 101 else 10)
    assert not any(hold.observe(t, t / 20, OUTSIDE) for t in range(10))
    assert not hold.observe(10, 0.50, (20, 101, "hare"))
    assert not hold.observe(11, 0.55, OUTSIDE)


def test_veto_binds_only_to_original_position_across_repairs():
    original = list(OUTSIDE)
    blocked = original[:2]
    assert not eligible(None, None)
    assert eligible(original, None)
    assert not eligible(original, blocked)
    assert not eligible((20, 100, "back"), np.asarray(blocked))
    assert eligible((201, 108, "back"), blocked)
    assert tuple(original) == OUTSIDE


def test_order_and_clock_must_be_valid_even_without_claims():
    hold = gate()
    assert not hold.observe(1, 0.05, None)
    for t, seconds in [(1, 0.1), (2, 0.05), (3, float("nan"))]:
        with pytest.raises(ValueError, match="increasing"):
            hold.observe(t, seconds, None)
