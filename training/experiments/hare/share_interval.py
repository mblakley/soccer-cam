"""The mean of several games' shares, each game the same weight, with a score interval found by inverting a test.

For a mean ``m`` the games' shares are fitted as likely as they can be with their mean held at ``m``; the test is
``(seen mean - m) / sqrt(sum of fitted share * (1 - fitted share) / n) * games``, and the interval holds every ``m``
at which it lies within ``z``. With one game, or with games alike in size and share, this is Wilson's interval.
The games are fixed: it speaks of these games, not of others.
"""

import math

Z95 = 1.959963984540054  # two-sided 95%
Z9875 = 2.4977054744123723  # two-sided 98.75%: 95% for four games tried together


def wilson(hits: float, n: float, z: float = Z95) -> tuple[float, float]:
    share, grow = hits / n, 1 + z * z / n
    middle = (share + z * z / 2 / n) / grow
    half = z * math.sqrt(share * (1 - share) / n + z * z / 4 / n / n) / grow
    return max(0.0, middle - half), min(1.0, middle + half)


def fitted(games: list[tuple[int, int]], mean: float) -> list[float]:
    """The likeliest shares of ``(hits, n)`` games whose plain mean is ``mean``."""

    def at(push: float) -> list[float]:
        out = []
        for hits, n in games:
            if push == 0:
                out.append(hits / n)
                continue
            b = push + n
            root = math.sqrt(max(0.0, b * b - 4 * push * hits))
            # the root in [0, 1], written so that nothing near 0 is a difference of large numbers
            share = 2 * hits / (b + root) if b > 0 else (b - root) / (2 * push)
            out.append(min(1.0, max(0.0, share)))
        return out

    if mean <= 0 or mean >= 1:
        return [float(mean >= 1)] * len(games)
    low, high = -1.0, 1.0  # a larger push gives smaller shares
    while sum(at(low)) / len(games) < mean:
        low *= 2
    while sum(at(high)) / len(games) > mean:
        high *= 2
    for _ in range(200):
        push = (low + high) / 2
        if push in (low, high):
            break
        if sum(at(push)) / len(games) > mean:
            low = push
        else:
            high = push
    return at((low + high) / 2)


def statistic(games: list[tuple[int, int]], mean: float) -> float:
    k = len(games)
    off = sum(hits / n for hits, n in games) / k - mean
    spread = sum(
        p * (1 - p) / n for p, (_, n) in zip(fitted(games, mean), games, strict=True)
    )
    if spread <= 0:
        return 0.0 if off == 0 else math.copysign(math.inf, off)
    return off * k / math.sqrt(spread)


def mean_share(
    games: list[tuple[int, int]], z: float = Z95
) -> tuple[float, float, float]:
    """``(mean, lower end, upper end)`` of ``(hits, n)`` games, not rounded."""
    if not games or any(n < 1 or not 0 <= hits <= n for hits, n in games):
        raise ValueError(f"not games of (hits, n): {games}")
    seen = sum(hits / n for hits, n in games) / len(games)

    def end(out: float) -> float:
        inside, outside = seen, out
        if seen == out:
            return out
        for _ in range(200):
            middle = (inside + outside) / 2
            if middle in (inside, outside):
                break
            if abs(statistic(games, middle)) <= z:
                inside = middle
            else:
                outside = middle
        return inside

    return seen, end(0.0), end(1.0)


def effective(games: list[tuple[int, int]], z: float = Z95) -> tuple[float, float]:
    """Wilson's interval at the mean share with one n for all games: an approximation."""
    k = len(games)
    n = k * k / sum(1 / n for _, n in games)
    return wilson(sum(hits / m for hits, m in games) / k * n, n, z)
