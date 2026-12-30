"""Following one person back through made-up boxes to a readable number."""

import numpy as np

from training.player_tracks.trace_back import chain, chains, who

FPS = 20.0


def scene(*people, hidden=()):
    """``people`` are functions of the frame giving x; ``hidden`` is ``(person, frames)``."""
    hidden = {(p, f) for p, frames in hidden for f in frames}
    rows = [
        (f, p, x(f))
        for f in range(100, -1, -1)
        for p, x in enumerate(people)
        if (p, f) not in hidden
    ]
    frames = np.array([r[0] for r in rows])
    owner = np.array([r[1] for r in rows])
    x = np.array([r[2] for r in rows], float)
    boxes = np.c_[x - 15, np.full(len(x), 20.0), x + 15, np.full(len(x), 100.0)]
    places = np.c_[x / 40, np.zeros(len(x))]  # 40 pixels to the metre
    return frames, owner, boxes, places


def row(frames, owner, person, frame):
    return int(np.flatnonzero((frames == frame) & (owner == person))[0])


def test_a_runner_is_followed_past_a_slower_teammate():
    people = (lambda f: 10.0 * f, lambda f: 400 + 2.0 * f)  # level at frame 50
    frames, owner, boxes, places = scene(*people)
    start = row(frames, owner, 0, 100)
    cost, previous = chains(frames, boxes, places, start, FPS)
    reads = {row(frames, owner, p, 0): n for p, n in ((0, "21"), (1, "8"))}
    number, costs = who(cost, reads)
    assert number == "21"
    path = chain(previous, row(frames, owner, 0, 0))
    assert path[0] == start and np.mean(owner[path] == 0) > 0.9


def test_a_short_gap_is_bridged():
    frames, owner, boxes, places = scene(
        lambda f: 10.0 * f, hidden=[(0, range(40, 55))]
    )
    cost, _ = chains(frames, boxes, places, row(frames, owner, 0, 100), FPS)
    assert who(cost, {row(frames, owner, 0, 0): "21"})[0] == "21"


def test_nobody_is_named_across_an_impossible_distance():
    frames, owner, boxes, places = scene(
        lambda f: 10.0 * f, lambda f: 3000.0, hidden=[(0, range(0, 60))]
    )
    cost, _ = chains(frames, boxes, places, row(frames, owner, 0, 100), FPS)
    assert who(cost, {row(frames, owner, 1, 0): "11"}) == (None, {})


def test_two_numbers_that_fit_equally_well_give_no_name():
    assert who(np.array([0.0, 5.0, 5.5]), {1: "21", 2: "11"})[0] is None
