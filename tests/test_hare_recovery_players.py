"""Synthetic native clocks and player feet for the optional recovery veto."""

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("scipy")

from training.experiments.hare.recovery_players import RecoveryPlayers  # noqa: E402


class Worker:
    def __init__(self, rows, pending=None):
        self.rows = rows
        self.pending = pending or {}
        self.flushes = 0

    def flush(self):
        self.flushes += 1
        self.rows.update(self.pending)
        self.pending.clear()


def cluster(x, n=12, y=250):
    return [[x + i - 2, y - 12, x + i + 2, y] for i in range(n)]


def guard(worker, *, left=225, right=1575):
    polygon = [[left, 100], [right, 100], [right, 400], [left, 400]]
    clock = [t / 20 + (0.125 if t >= 45 else 0) for t in range(100)]
    return RecoveryPlayers(polygon, 1800, 500, clock, worker, 40)


def test_only_scheduled_measurements_and_preserved_row_identity():
    worker = Worker({0: cluster(1400), 80: cluster(1400)}, {40: cluster(900)})
    g = guard(worker)
    near, far, again = (900, 250, 0.25), (1400, 250, 0.99), (950, 250, 0.55)
    assert g.rows(45, [], {}) == []
    assert worker.flushes == 0
    result = g.rows(45, [near, far, again], {})
    assert result[0] is near and result[1] is again and len(result) == 2
    assert not g.accept(45, SimpleNamespace(xy=far[:2]), {})
    assert worker.flushes == 1
    assert all(
        e["person_frame"] == 40 and e["offset_s"] == pytest.approx(-0.375)
        for e in g.events
    )
    assert g.counts["rows_rejected"] == g.counts["accept_rejected"] == 1
    assert g.accept(80, SimpleNamespace(xy=far[:2]), {})
    assert worker.flushes == 1


@pytest.mark.parametrize(
    "current", [None, [], cluster(900, 11), cluster(900, 11) + cluster(900, 1, 450)]
)
def test_missing_empty_or_too_few_infield_feet_cannot_veto(current):
    worker = Worker({0: cluster(900), 80: cluster(900)})
    if current is not None:
        worker.rows[40] = current
    g = guard(worker)
    assert g.accept(47, SimpleNamespace(xy=(1400, 250)), {})
    assert g.counts["accept_no_context"] == 1
    assert worker.flushes == int(current is None)


def test_both_fourth_foot_and_center_conditions_are_required():
    point = SimpleNamespace(xy=(1400, 250))
    for n in [3, 4]:
        g = guard(Worker({0: cluster(900) + cluster(1400, n)}))
        assert g.accept(0, point, {}) == (n == 4)
    # Fourth foot is distant, but play straddles the candidate in yaw.
    g = guard(Worker({0: cluster(500, 6) + cluster(1300, 6)}))
    assert g.accept(0, SimpleNamespace(xy=(900, 250)), {})
    assert g.events[0]["fourth_deg"] > 12


def test_scaling_and_bounded_examples():
    worker = Worker({0: cluster(900)})
    point = SimpleNamespace(xy=(1150, 250))
    assert guard(worker).accept(0, point, {})
    g = guard(worker, left=500, right=1300)
    for _ in range(50):
        assert not g.accept(0, point, {})
    assert g.counts["accept_rejected"] == 50
    assert len(g.events) == 2
    json.dumps(g.events, allow_nan=False)


def test_no_field_is_not_evidence_against_a_candidate():
    worker = Worker({})
    g = RecoveryPlayers(None, 1800, 500, [0.0], worker, 40)
    assert g.accept(0, SimpleNamespace(xy=(1400, 250)), {})
    assert worker.flushes == 0
    with pytest.raises(ValueError, match="person_step"):
        RecoveryPlayers(None, 1800, 500, [0.0], worker, 0)
