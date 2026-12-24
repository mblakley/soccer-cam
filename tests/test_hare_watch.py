"""The search stays near a few candidates, and goes back to the whole field when they are gone."""

import numpy as np

from training.experiments.hare.watch import Watch, replay

GRID = [(x, y) for y in range(128, 2000, 192) for x in range(128, 7600, 192)]


def game(ball, looks=60, spare=(6000, 400)):
    """A ball that rolls, and a spare one that lies still and scores higher."""
    return {
        t: [[*spare, 0.9]] + ([[1000 + 4 * t, 900, 0.8]] if ball(t) else [])
        for t in range(0, 8 * looks, 8)
    }


def test_two_candidates_follow_the_ball_beside_a_better_looking_spare():
    finds = game(lambda t: True)
    seen, cost = replay(finds, finds, GRID, 20.0, 2)
    assert seen == finds
    assert cost["whole_field_share"] == 1 / 60 and cost["crops_share"] < 0.2


def test_one_candidate_only_sees_what_is_near_it():
    finds = game(lambda t: True)
    seen, _ = replay(finds, finds, GRID, 20.0, 1)
    assert len(seen[0]) == 2 and all(len(rows) == 1 for t, rows in seen.items() if t)


def test_the_whole_field_is_searched_again_once_the_ball_is_lost_and_not_before():
    watch, whole = Watch(GRID, 20.0, 5), []
    for t in range(0, 400, 8):
        chosen = watch.crops(t)
        whole.append(watch.whole)
        assert chosen.any()
        # seen for 10 s, then gone, and back somewhere else after 15 s
        rows = [[1000, 900, 0.8]] if t < 200 else [[5000, 900, 0.8]] if t >= 300 else []
        watch.update(t, [r for r in rows if chosen[near(r)]])
    lost = [8 * i for i, w in enumerate(whole) if w]
    assert lost[0] == 0 and 200 < lost[1] <= 224
    assert max(lost) <= 312  # found again, so the whole field is left alone


def near(row):
    return int(np.linalg.norm(np.array(GRID) - row[:2], axis=1).argmin())
