"""Synthetic source-clock replay for the opt-in expired heading follower."""

import numpy as np
import pytest

from training.experiments.hare import follow


def _replay(
    tmp_path,
    *,
    end=56,
    speed=4.0,
    rival=False,
    guard=None,
    near=False,
    clock=None,
    offsets=None,
):
    # The last sighting at 2 is moving right. At 52 the old heading expires.
    requests = []

    class Hare:
        spec = {"offsets": [0]}
        frames = {}

        def add(self, t, image):
            self.frames[t] = image

        def moving(self, *args, **kwargs):
            return None

        def __call__(self, t, centre):
            if t <= 2:
                return (720.0 + 8 * t, 100.0, 0.95)
            if near and t >= 12:
                return (738.0, 100.0, 0.95)
            if t >= 52 and centre[0] < 200:
                dx = speed * (t - 52) if offsets is None else offsets[t - 52]
                return (100.0 + dx, 100.0, 0.95)
            if rival and t >= 52 and 200 <= centre[0] < 350:
                return (250.0 + speed * (t - 52), 100.0, 0.85)
            return None

    class Detector:
        def __call__(self, image):
            self.t = int(image[0, 0, 0])
            return self

        def detect(self, frame):
            assert self.t == 0, "loss recovery bypassed the near-first budget"
            return [(720.0, 100.0, 0.95)]

        def detect_near_first(self, frame, centre):
            requests.append((self.t, tuple(centre)))
            # Both moving proposals are behind four closer, low-score distractions.
            return [
                *((x, 100.0, 0.1) for x in (600, 550, 500, 450)),
                (250.0, 100.0, 0.8),
                (100.0, 100.0, 0.9),
            ]

    n = end + 1
    variant = follow.EXPIRED_HEADING_VARIANT
    trials, _, _, missing = follow.run_clip(
        tmp_path,
        {"segments": [{"seg": "s0", "global_offset": 0, "frames": n}]},
        (0, end),
        {},
        Hare(),
        Detector(),
        tmp_path,
        variants=(variant,),
        diameter=lambda _: 8.0,
        clocks={0: clock or [t / 20 for t in range(n)]},
        frame_source=((t, np.full((2, 2, 3), t, np.uint8)) for t in range(n)),
        global_recovery_guard=guard,
        global_recovery_scout=lambda *_: pytest.fail("unexpected interleaved search"),
    )
    assert not missing
    return trials[variant], requests


def test_expiry_keeps_budgeted_sweeps_and_ranks_fresh_proposals(tmp_path):
    assert follow.EXPIRED_HEADING_VARIANT in follow.OPT_IN_VARIANTS
    track, requests = _replay(tmp_path)
    assert requests == [(t, (736.0, 100.0)) for t in (12, 22, 32, 42, 52)]
    assert sorted(track.forward) == [0, 1, 2, 56]
    assert track.forward[56] == (116.0, 100.0, "hare")
    assert track.out[52] == (100.0, 100.0, "back")
    assert track.recovery_cost["local_loss_confirmed"] == 1


def test_pre_expiry_near_return_does_not_need_two_diameters(tmp_path):
    track, requests = _replay(tmp_path, end=14, near=True)
    assert requests == []
    assert track.forward[14] == (738.0, 100.0, "hare")
    assert track.out[12] == (738.0, 100.0, "back")


@pytest.mark.parametrize(
    ("speed", "end", "rival"),
    [
        (0.0, 61, False),  # stationary spare
        (1.9, 61, False),  # two diameters only over more than 0.4 s
        (8.0, 54, False),  # enough travel, only 0.10 s of evidence
        (4.0, 60, True),  # two equally coherent tracks at different scores
    ],
)
def test_expiry_abstains_without_unique_sustained_motion(tmp_path, speed, end, rival):
    track, _ = _replay(tmp_path, speed=speed, end=end, rival=rival)
    assert sorted(track.out) == [0, 1, 2]
    assert not track.recovery_cost["local_loss_confirmed"]


def test_abrupt_reversal_cannot_confirm_from_displacement_alone(tmp_path):
    # Each step fits the crop and the net motion reaches two diameters in 0.15 s.
    track, _ = _replay(tmp_path, end=55, offsets=(0, 12, 24, 16))
    assert sorted(track.out) == [0, 1, 2]


@pytest.mark.parametrize("extra_gap", [0.0, 0.01])
def test_motion_window_uses_presentation_time_including_endpoint(tmp_path, extra_gap):
    clock = [t / 20 if t <= 52 else 2.6 + (t - 52) * 0.1 + extra_gap for t in range(57)]
    track, _ = _replay(tmp_path, clock=clock)
    assert (56 in track.forward) == (extra_gap == 0.0)


@pytest.mark.parametrize("veto_rows", [False, True])
def test_player_guard_can_veto_rows_or_a_confirmed_path_after_expiry(
    tmp_path, veto_rows
):
    events = []

    class Guard:
        def rows(self, t, rows, forward):
            assert sorted(forward) == [0, 1, 2]
            events.append(("rows", t))
            return [] if veto_rows else rows

        def accept(self, t, candidate, forward):
            assert sorted(forward) == [0, 1, 2]
            assert candidate.xy == (116.0, 100.0)
            events.append(("accept", t))
            return False

    track, _ = _replay(tmp_path, guard=Guard())
    assert events == ([("rows", 52)] if veto_rows else [("rows", 52), ("accept", 56)])
    assert sorted(track.out) == [0, 1, 2]
