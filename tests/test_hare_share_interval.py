"""The interval for the mean of several games' shares, on made-up games."""

import itertools
import math

import pytest

from training.experiments.hare.share_interval import (
    Z95,
    Z9875,
    effective,
    fitted,
    mean_share,
    statistic,
    wilson,
)


@pytest.mark.parametrize(
    "hits,n", [(0, 20), (7, 20), (133, 140), (140, 140), (181, 200)]
)
@pytest.mark.parametrize("z", [Z95, Z9875])
def test_one_game_gives_wilson(hits, n, z):
    assert mean_share([(hits, n)], z)[1:] == pytest.approx(wilson(hits, n, z), abs=1e-9)


@pytest.mark.parametrize("hits,n", [(136, 140), (70, 100), (200, 200), (0, 50)])
def test_games_alike_give_wilson_of_their_total(hits, n):
    assert mean_share([(hits, n)] * 4)[1:] == pytest.approx(
        wilson(4 * hits, 4 * n), abs=1e-9
    )
    assert effective([(hits, n)] * 4) == pytest.approx(
        wilson(4 * hits, 4 * n), abs=1e-9
    )


CASES = [
    [(140, 140), (136, 140), (130, 140), (137, 140)],
    [(100, 100), (150, 150), (170, 180), (120, 130)],
    [(140, 140)] * 3 + [(119, 140)],
    [(140, 140)] * 4,
    [(100, 100), (120, 120), (150, 150), (180, 180)],
    [(3, 10), (150, 180), (100, 100), (0, 40)],
]


@pytest.mark.parametrize("games", CASES)
def test_the_fitted_shares_have_the_mean_and_no_likelier_ones_do(games):
    def likely(shares):
        total = 0.0
        for p, (hits, n) in zip(shares, games, strict=True):
            for count, chance in ((hits, p), (n - hits, 1 - p)):
                if count:
                    total += count * math.log(chance) if chance > 0 else -math.inf
        return total

    for mean in (0.3, 0.62, 0.9, 0.95, 0.97, 0.995):
        best = fitted(games, mean)
        assert sum(best) / len(best) == pytest.approx(mean, abs=1e-12)
        assert all(0 <= p <= 1 for p in best)
        for i, j in itertools.permutations(range(len(games)), 2):
            for step in (1e-3, 1e-5):
                other = list(best)
                other[i] += step
                other[j] -= step
                if 0 <= other[i] <= 1 and 0 <= other[j] <= 1:
                    assert likely(other) <= likely(best) + 1e-9


@pytest.mark.parametrize("games", CASES)
def test_the_ends_are_where_the_test_turns_and_misses_mirror_hits(games):
    seen, low, high = mean_share(games)
    assert 0 <= low <= seen <= high <= 1
    for i in range(1, 2000):
        mean = i / 2000
        if abs(mean - low) > 1e-9 and abs(mean - high) > 1e-9:
            assert (abs(statistic(games, mean)) <= Z95) == (low < mean < high)
    _, low2, high2 = mean_share([(n - hits, n) for hits, n in games])
    assert (1 - high2, 1 - low2) == pytest.approx((low, high), abs=1e-9)


def test_one_more_hit_never_lowers_an_end():
    for games in CASES:
        _, low, high = mean_share(games)
        for i, (hits, n) in enumerate(games):
            if hits < n:
                more = [*games[:i], (hits + 1, n), *games[i + 1 :]]
                assert mean_share(more)[1] >= low - 1e-12
                assert mean_share(more)[2] >= high - 1e-12


def test_what_is_no_game_is_refused():
    for games in ([], [(1, 0)], [(5, 4)], [(-1, 4)]):
        with pytest.raises(ValueError):
            mean_share(games)
