"""The cost of every find against all paths of a small game, tried one by one."""

import itertools
import math

import numpy as np
import pytest

from training.experiments.hare import second_path as sp


def small_game(seed: int, looks: int = 6, speed: float = 90.0) -> sp.Chain:
    rng = np.random.default_rng(seed)
    count = rng.integers(0, 3, looks)
    angles = [
        np.column_stack([rng.uniform(-40, 40, m), rng.uniform(-10, 10, m)])
        for m in count
    ]
    scores = [rng.uniform(0.05, 1, m) for m in count]
    return sp.Chain(
        np.arange(looks) * 0.4, angles, scores, [-np.log(s) for s in scores], [rng.uniform(0.3, 1, m) for m in count],
        3, 2.1, 6.0, 0.25, speed, 25.0, 1.5,
    )  # fmt: skip


def every_path(c: sp.Chain, links, fresh):
    n = len(c.times)
    for path in itertools.product(*[range(-1, len(e)) for e in c.emit]):
        at = [k for k in range(n) if path[k] >= 0]
        if not at:
            yield path, c.miss * n
            continue
        cost = c.miss * (at[0] + n - 1 - at[-1]) + sum(c.emit[k][path[k]] for k in at)
        for b, k in itertools.pairwise(at):
            link = links[k][b][path[k], path[b]] if b in links[k] else math.inf
            d = c.apart(k, b)[path[k], path[b]]
            size = max(c.scale[k][path[k]], c.scale[b][path[b]])
            over = max(0.0, d - c.speed * size * (c.times[k] - c.times[b]))
            cost += min(link, c.miss * (k - b - 1) + c.restart + c.per_deg * over)
        yield path, cost


@pytest.mark.parametrize("seed", range(25))
@pytest.mark.parametrize("speed", [90.0, 3000.0])  # the fast one: steps beyond ``far``
def test_costs_are_those_of_all_paths_tried_one_by_one(seed, speed):
    c = small_game(seed, speed=speed)
    links, fresh = sp.steps(c)
    s = sp.solve(c, links, fresh)
    paths = list(every_path(c, links, fresh))
    assert s.best == pytest.approx(min(v for _, v in paths))
    for k, own in enumerate(c.emit):
        assert s.missed[k] == pytest.approx(min(v for p, v in paths if p[k] < 0))
        for i in range(len(own)):
            want = min(v for p, v in paths if p[k] == i)
            assert s.total[k][i] == pytest.approx(want)
            choice, linked = sp.through(s, k, i)
            assert choice[k] == i
            assert sp.price(c, links, choice, linked) == pytest.approx(want)
        choice, linked = sp.through(s, k, None)
        assert choice[k] == -1
        assert sp.price(c, links, choice, linked) == pytest.approx(s.missed[k])


def test_a_route_leaves_and_comes_back_where_both_take_the_same_find():
    chosen, other = [0, 0, 1, -1, 0, 0], [0, 0, 0, -1, 1, 0]
    assert sp.branch(chosen, other, 2) == (1, 5)
    assert sp.branch([0, 0], [1, 1], 1) == (-1, 2)


def test_one_find_for_each_other_object():
    finds = np.array([[0, 0, 1], [20, 0, 1], [100, 0, 1], [110, 0, 1], [300, 0, 1.0]])
    cost = np.array([0, 1, 3, 2, 4.0])
    widths = np.full(5, 10.0)
    assert sp.rivals(finds, cost, np.zeros(2), 10.0, widths) == [3, 4]
    assert sp.rivals(finds, cost, None, 10.0, widths) == [0, 3, 4]
