"""The search stays near a few candidates, and goes back to the whole field when they are gone."""

import numpy as np
import pytest

from training.experiments.hare import watch
from training.experiments.hare.watch import (
    Watch,
    around,
    backwards,
    checked,
    covered,
    doubts,
    follower,
    parted,
    replay,
    with_sides,
)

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


def on_a_head(until=160):
    """The hare holds a head that scores well beside the ball it lost; the second finder sees the ball, and at the head nothing."""
    ball = {t: [2000.0 + 5 * t, 900.0] for t in range(0, 640, 8)}
    hare = {t: [[3000.0, 700.0, 0.8, 20.0]] + ([[*p, 0.6, 20.0]] if t < until else []) for t, p in ball.items()}  # fmt: skip
    return ball, hare, {t: [[*p, 0.3, 20.0]] for t, p in ball.items()}


def test_a_second_finder_that_sees_nothing_at_the_candidate_is_asked_for_the_whole_field():  # fmt: skip
    ball, _, sure = on_a_head()
    head = {t: [[*(p if t < 160 else [2790.0, 900.0]), 0.8, 20.0]] for t, p in ball.items()}  # fmt: skip
    seen, did = checked(head, sure, GRID, 20.0, lambda at: 20.0)
    # the ball leaves the head at 160; at 176 it is 3 ball widths away, and four looks without a find make it one of five
    first, *later = did["asked"].items()
    assert first == (0, "no candidate") and later[0] == (208, "doubt")
    assert did["best"][208] == ball[208] and did["tiles"] == 80 - len(did["asked"])
    # in its own tile the second finder's word counts, not the hare's
    assert seen[96] == sure[96] and seen[192] == sure[192]


def test_only_the_second_finder_starts_a_candidate_and_it_needs_no_hare():
    ball, hare, sure = on_a_head()
    hare = {t: [[5000.0, 700.0, 0.9, 20.0], *rows[1:]] for t, rows in hare.items()}
    gone = {t: rows if t < 240 else [] for t, rows in sure.items()}
    for finds in (hare, None):
        _, did = checked(finds, gone, GRID, 20.0, lambda at: 20.0)
        # after 240 nothing answers: it asks at every look, and the hare's head is never taken
        assert {t for t in did["asked"] if t >= 264} == set(range(264, 640, 8))
        assert all(at == ball[t] for t, at in did["best"].items())
    assert (
        min(t for t in did["asked"] if t) == 264
    )  # without the hare never lost before
    assert did["places"] == {} and did["crops_share"] == 0


def lost_at(step, **more):
    """When a watch that looks at every ``step``-th frame gives up a ball last seen at frame 200, and its worth at 208."""
    watch, worth = Watch(GRID, 20.0, 1, **more), None
    for t in range(0, 400, step):
        watch.crops(t)
        if watch.whole and t:
            return t, worth
        watch.update(t, [[1000, 900, 0.8]] if t <= 200 else [])
        worth = watch.candidates[0]["worth"] if t == 208 else worth
    raise AssertionError("never given up")


def test_a_ball_is_given_up_after_the_same_time_at_every_frame_step():
    count, faded = lost_at(8)
    # the count's own step: no change
    assert lost_at(8, worth_frames=8) == (count, pytest.approx(faded))
    for step in (1, 2, 4):
        at, worth = lost_at(step, worth_frames=8)
        assert abs(worth - faded) < 1e-3  # the same weight after the same time
        assert count - 16 <= at <= count
    assert lost_at(1)[1] < faded - 0.3  # look by look it fades eight times sooner
    assert lost_at(1)[0] < lost_at(1, worth_frames=8)[0]


def near(row):
    return int(np.linalg.norm(np.array(GRID) - row[:2], axis=1).argmin())


def walk(watch, places, alone=lambda t: False):
    """What each look asked the whole field for, while one thing is seen at ``places``."""
    asked = []
    for i, at in enumerate(places):
        t = 8 * i
        watch.crops(t)
        asked.append(watch.why)
        watch.update(t, [[*at, 0.9]], lambda _, t=t: alone(t))
    return asked


def test_a_thing_at_rest_and_alone_is_asked_about_once():
    asked = walk(Watch(GRID, 20.0, 5, ("still",)), [(1000, 900)] * 30, lambda t: True)
    assert asked[0] == ["no candidate"]
    # at rest for a second at the look at frame 24, asked at the next one, and never again
    assert [i for i, why in enumerate(asked) if why == ["still"]] == [4]
    assert walk(Watch(GRID, 20.0, 5, ("still",)), [(1000, 900)] * 30)[1:] == [[]] * 29


def test_it_is_asked_again_after_a_player_came_and_left():
    asked = walk(Watch(GRID, 20.0, 5, ("still",)), [(1000, 900)] * 30, lambda t: not 80 <= t < 120)  # fmt: skip
    assert sum(why == ["still"] for why in asked) == 2


def test_a_rolling_ball_far_from_the_players_is_lonely_but_not_still():
    places = [(1000 + 40 * i, 900) for i in range(20)]
    assert not any(walk(Watch(GRID, 20.0, 5, ("still",)), places, lambda t: True)[1:])
    asked = walk(Watch(GRID, 20.0, 5, ("still", "lonely")), places, lambda t: t >= 80)
    assert [i for i, why in enumerate(asked) if why == ["lonely"]] == [11]


def test_another_best_candidate_too_far_away_is_a_jump():
    near = Watch(GRID, 20.0, 5, ("jump",), lambda a, b, s: abs(a[0] - b[0]) < 1000)
    far, asked = {t: [[1000, 900, 0.5]] for t in range(0, 80, 8)}, []
    for t in range(0, 160, 8):
        near.crops(t)
        asked.append(near.why)
        near.update(t, far.get(t, []) + ([[5000, 900, 0.95]] if t >= 40 else []))
    assert sum(why == ["jump"] for why in asked) == 1


def test_another_finder_answers_where_the_whole_field_is_asked_for():
    finds = {t: [[1000, 900, 0.8]] for t in range(0, 400, 8)}
    theirs = {t: [[1000, 900, 0.7], [5000, 900, 0.6]] for t in finds}
    seen, cost = replay(finds, finds, GRID, 20.0, 5, ("still",), None, lambda t: lambda at: True, theirs)  # fmt: skip
    whole = [t for t, w in zip(finds, cost["whole_field_looks"], strict=True) if w]
    # the second place is kept beside the best one, though nothing near the best one leads there
    assert cost["apart_share"] > 0.1 and cost["best"][8] == [1000.0, 900.0]
    assert len(cost["places"][8]) == 2 and 0 not in cost["places"]
    assert whole == [0, 32] and cost["why"] == {"no candidate": 1, "still": 1}
    assert all(seen[t] == (theirs if t in whole else finds)[t] for t in finds)
    # the hare searches nothing while the other finder looks
    without, _ = replay(finds, finds, GRID, 20.0, 5)
    assert without == finds and 0 < cost["crops_share"] < 0.2


def test_a_finished_path_is_doubted_where_it_is_empty_jumps_or_rests():
    looks = [
        *range(0, 800, 8),
        *range(2000, 2400, 8),
    ]  # 20 looks for 8 s; a hole between the halves

    def moving(t):
        return (1000.0 + t, 900.0)

    seen = {t: moving(t) for t in looks}
    can = lambda p, q, s: abs(p[0] - q[0]) <= 400 * s  # noqa: E731
    # each half begins with a new start: only the look after it is there
    assert doubts(seen, looks, 20.0, can) == {8: "new start", 2008: "new start"}
    # 80 frames without a find: the middle look. The next find can be the same ball
    empty = {t: xy for t, xy in seen.items() if not 400 <= t < 480}
    assert doubts(empty, looks, 20.0, can) == {8: "new start", 432: "no find", 2008: "new start"}  # fmt: skip
    short = {t: xy for t, xy in seen.items() if not 400 <= t < 416}
    assert doubts(short, looks, 20.0, can) == doubts(seen, looks, 20.0, can)
    jump = {t: xy if t < 400 else (5000.0 + t, 900.0) for t, xy in seen.items() if t < 2000}  # fmt: skip
    got = doubts(jump, looks[:100], 20.0, can)
    assert got == {8: "new start", 392: "new start", 408: "new start"}
    rest = {t: xy if not 200 <= t <= 304 else (1200.0, 900.0) for t, xy in seen.items() if t < 2000}  # fmt: skip
    assert "rest" in doubts(rest, looks[:100], 20.0, lambda *_: True).values()
    calm = {t: xy if not 200 <= t <= 280 else (1200.0, 900.0) for t, xy in seen.items() if t < 2000}  # fmt: skip
    assert "rest" not in doubts(calm, looks[:100], 20.0, lambda *_: True).values()


def test_two_followers_part_where_only_one_is_on_the_ball():
    """The ball rolls past a spare ball; forwards the follower stays with the spare, backwards it is on the ball to the start."""
    looks = range(0, 400, 8)
    spare = [2000.0, 900.0, 0.9]
    ball = {t: [1000.0 + 5 * t, 900.0, 0.8] for t in looks}
    finds = {t: [spare, ball[t]] if t >= 200 else [ball[t]] for t in looks}
    seen, did = backwards(finds, GRID, 20.0, 1, {t: [ball[t]] for t in looks})
    assert list(did["best"]) and did["best"][0] == ball[0][:2]
    assert did["whole_field_looks"][-1] and not any(did["whole_field_looks"][:-1])
    assert set(seen) == set(looks)
    one = {t: ball[t][:2] if t < 200 else spare[:2] for t in looks}
    two = {t: ball[t][:2] for t in looks}

    def close(p, q):
        return abs(p[0] - q[0]) <= 60

    runs = parted(one, two, 20.0, close)
    assert [(r[0], r[-1]) for r in runs] == [(216, 392)]
    short = {t: xy for t, xy in one.items() if t < 224}
    assert parted(short, two, 20.0, close) == []


def test_a_follower_goes_both_ways_until_it_meets_the_path():
    looks = [*range(0, 400, 8), *range(2000, 2100, 8)]
    ball = {t: [1000.0 + 5 * t, 900.0, 0.8] for t in looks}
    rows = {t: [ball[t], [6000.0, 900.0, 0.9]] for t in looks}
    path = {t: (6000.0, 900.0) if 80 <= t < 280 else ball[t][:2] for t in looks}

    def close(p, q):
        return abs(p[0] - q[0]) <= 60

    seen, crops, n = follower(rows, looks, GRID, 20.0, 200, ball[200], path, close)
    assert min(seen) == 72 and max(seen) == 280 and n == len(seen) and crops >= n
    assert all(ball[t] in seen[t] for t in seen)
    # with no path it ends with the half, not in the next one
    seen, *_ = follower(rows, looks, GRID, 20.0, 200, ball[200], {}, close)
    assert min(seen) == 0 and max(seen) == 392
    gone = {t: [] if t > 240 else r for t, r in rows.items()}
    seen, *_ = follower(gone, looks, GRID, 20.0, 200, ball[200], {}, close)
    assert 240 < max(seen) < 300


def test_a_crop_sized_to_the_ball_covers_its_own_side():
    crops = with_sides([(128, 128), (1000, 1500, 512)])
    assert crops[:, 2].tolist() == [256, 512]
    assert covered(crops, (1250, 1500)) and not covered(crops, (300, 128))
    # 350 px around a place, to the edge of a crop: 478 px from a small centre, 606 from a large one
    assert around(crops, [(1000, 900)]).tolist() == [False, True]
    assert around(with_sides([(1000, 1500)]), [(1000, 900)]).tolist() == [False]


def test_fewer_larger_crops_are_charged():
    finds = game(lambda t: True)
    large = [(x, y, 512) for y in range(256, 2000, 384) for x in range(256, 7600, 384)]
    counts = [replay(finds, finds, g, 20.0, 1)[1]["crops_share"] * len(g) for g in (GRID, large)]  # fmt: skip
    assert counts[1] < counts[0]


def test_a_find_just_outside_every_crop_is_not_seen():
    grid = [(1000.0, 600.0), (3000.0, 600.0)]
    # the candidate at (1000, 600) keeps the first crop; the crop is 256 px, so it ends at 1128
    looks = {0: [[1000.0, 600.0, 0.9]]}
    looks |= {t: [[1000.0, 600.0, 0.9], [1128.0, 600.0, 0.8], [1129.0, 600.0, 0.99]] for t in (8, 16)}  # fmt: skip
    seen, did = replay(looks, looks, grid, 20.0, 1)
    assert did["whole_field_looks"] == [True, False, False]
    assert [f[0] for f in seen[8]] == [f[0] for f in seen[16]] == [1000.0, 1128.0]


def test_a_tile_on_the_path_lets_only_the_second_finder_speak_there():
    wide = lambda at: 10.0  # noqa: E731
    path = {0: (1000.0, 500.0), 8: (1010.0, 500.0)}
    wrong, far = [1000.0, 500.0, 0.9], [3000.0, 500.0, 0.6]
    finds = {0: [wrong, far], 8: [[1010.0, 500.0, 0.8]]}
    sure = {0: [[1100.0, 500.0, 0.7], [3000.0, 500.0, 0.8]], 8: [[1012.0, 500.0, 0.5]]}
    tiles: dict = {}
    out, new = watch.check_path(finds, sure, path, tiles, wide)
    assert new == path
    # the first finder's own thing is gone, its other find stays, and what lies outside the tile is not given away
    assert out[0] == [[1100.0, 500.0, 0.7], far]
    assert out[8] == [[1012.0, 500.0, 0.5]]
    # a place well inside a tile needs no other; one at its edge does
    again = {0: (1100.0, 500.0), 8: (1010.0 + 260.0, 500.0)}
    _, new = watch.check_path(out, sure, again, tiles, wide)
    assert set(new) == {8} and len(tiles[8]) == 2


def test_a_path_the_second_finder_does_not_see_for_a_second_is_refused():
    wide = lambda at: 10.0  # noqa: E731
    looks = [*range(0, 400, 8), *range(1000, 1400, 8)]
    path = dict.fromkeys(looks, (1000.0, 500.0))
    seen = {t: [[1005.0, 500.0, 0.3]] for t in looks}
    assert watch.refused(path, seen, looks, 20.0, wide) == []
    # nothing there at ten looks: the two at each end still have two of five
    gone = seen | {t: [[1500.0, 500.0, 0.9]] for t in range(160, 240, 8)}
    assert watch.refused(path, gone, looks, 20.0, wide) == [list(range(168, 232, 8))]
    # a weak find is none, a path without a place is not seen, and a half's end is not borrowed from the other
    weak = seen | {t: [[1000.0, 500.0, 0.19]] for t in range(360, 400, 8)}
    assert watch.refused(path, weak, looks, 20.0, wide) == [list(range(368, 400, 8))]
    empty = {t: p for t, p in path.items() if not 160 <= t < 240}
    assert watch.refused(empty, seen, looks, 20.0, wide) == [list(range(168, 232, 8))]
    # one short of a second is nothing
    short = seen | {t: [] for t in range(160, 192, 8)}
    assert watch.refused(path, short, looks, 20.0, wide) == []


def test_a_second_finder_can_say_yes_or_no_and_leave_the_score():
    wide = lambda at: 10.0  # noqa: E731
    path = {0: (1000.0, 500.0)}
    ball, head, far = [1000.0, 500.0, 0.9], [1100.0, 500.0, 0.8], [3000.0, 500.0, 0.6]
    finds = {0: [ball, head, far]}
    # it sees the ball a little beside, a thing of its own, something too weak at the head, and one outside the tile
    sure = {0: [[1010.0, 500.0, 0.6], [900.0, 500.0, 0.5], [1100.0, 500.0, 0.19], [3000.0, 500.0, 0.8]]}  # fmt: skip
    out, _ = watch.check_path(finds, sure, path, {}, wide, keep_scores=True)
    assert out[0] == [ball, far, [900.0, 500.0, 0.5], [1100.0, 500.0, 0.19]]
    # a second tile over the same place changes nothing more
    again, new = watch.check_path(out, sure, {0: (1200.0, 500.0)}, {}, wide, True)
    assert new and again[0] == out[0]
    swapped, _ = watch.check_path(finds, sure, path, {}, wide)
    assert swapped[0][:2] == [far, [1010.0, 500.0, 0.6]] and ball not in swapped[0]
