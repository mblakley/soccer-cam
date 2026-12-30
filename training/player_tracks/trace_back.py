"""Follow one person through every detection, across gaps, to where their number was read.

A tracker stops when a player is missed or hidden. Here one person is known at one moment
and the question is who they were. The path is the cheapest chain of person boxes away from
that moment: motion must be steady, nobody outruns a sprint, and the kit must match. Every
clear shirt number that can be reached is compared, so a name is only given when the chain
to it is clearly better than the chain to any other number.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TraceRules:
    longest_gap: int = 24  # frames from one box to the next
    missed: float = 0.04  # cost per frame without a box
    fastest_mps: float = 9.5
    place_m: float = 1.5  # error allowed in a field position, beside the speed
    steady: float = 0.8  # change of speed, in player heights a second, that costs 1
    settle_s: float = 0.3  # time over which a new speed is taken on
    size: float = 0.25  # change of height (natural log) that costs 1
    kit: float = 1.0  # cost per unit of kit distance
    dearest: float = 4.0  # most that one step may cost
    margin: float = 3.0  # how much cheaper the best number must be


def chains(frames, boxes, places, start, fps, kits=None, rules=TraceRules()):
    """``(cost, previous)`` of the cheapest chain from ``start`` to every box.

    ``frames``, ``boxes`` and ``places`` (field metres) have one row per person box, and
    ``start`` is a row. Frames run away from the start in one direction: pass only rows
    before it, or only rows after it. ``kits`` gives each box's distance from the kit.
    """
    frames = np.asarray(frames)
    boxes = np.asarray(boxes, float)
    places = np.asarray(places, float)
    feet = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]]
    height = np.maximum(boxes[:, 3] - boxes[:, 1], 1)
    away = np.abs(frames - frames[start])
    cost = np.full(len(frames), np.inf)
    previous = np.full(len(frames), -1)
    step = np.full((len(frames), 2), np.nan)  # pixels per frame on arrival
    cost[start] = 0.0
    for i in np.argsort(away, kind="stable"):
        if away[i] == 0:
            continue
        gap = away[i] - away
        near = np.flatnonzero(
            (gap > 0) & (gap <= rules.longest_gap) & np.isfinite(cost)
        )
        if not len(near):
            continue
        moved = np.hypot(*(places[i] - places[near]).T)
        near = near[moved <= rules.place_m + rules.fastest_mps * gap[near] / fps]
        if not len(near):
            continue
        velocity = (feet[i] - feet[near]) / gap[near, None]
        known = np.isfinite(step[near, 0])
        guess = np.where(known[:, None], step[near], velocity)
        size = np.sqrt(height[i] * height[near])
        swerve = np.hypot(*(velocity - guess).T) * fps / size
        price = (
            (swerve / rules.steady) ** 2
            + (np.log(height[i] / height[near]) / rules.size) ** 2
            + (0.0 if kits is None else rules.kit * kits[i])
        )
        total = cost[near] + np.minimum(price, rules.dearest)
        total += rules.missed * (gap[near] - np.min(gap[gap > 0]))
        best = int(np.argmin(total))
        cost[i], previous[i] = total[best], near[best]
        # Boxes jitter, so the speed settles over time, not at once.
        new = 1 - np.exp(-gap[near][best] / fps / rules.settle_s)
        step[i] = new * velocity[best] + (1 - new) * guess[best]
    return cost, previous


def chain(previous, end):
    """Rows from the start to ``end``."""
    rows = [int(end)]
    while previous[rows[-1]] >= 0:
        rows.append(int(previous[rows[-1]]))
    return rows[::-1]


def who(cost, reads, rules=TraceRules()):
    """``(number or None, {number: cheapest cost})`` from ``{row: number}`` clear reads."""
    costs = {}
    for row, number in reads.items():
        if np.isfinite(cost[row]):
            costs[number] = min(costs.get(number, np.inf), float(cost[row]))
    order = sorted(costs, key=costs.get)
    clear = bool(order) and (
        len(order) == 1 or costs[order[1]] - costs[order[0]] >= rules.margin
    )
    return (order[0] if clear else None), costs
