"""Fast, straight ball movements, chained from raw ball candidates.

The game-long ball track often drops the ball just when it is struck at goal. Here every
candidate may belong to a flight: sightings in consecutive samples that keep nearly the
same step in the picture. Candidates that sit on one spot all game (posts, net corners,
corner flags, parked balls) are removed first.
"""

from dataclasses import dataclass

import numpy as np

from training.player_tracks.observations import Observations


@dataclass(frozen=True)
class FlightRules:
    score: float = 0.10
    sightings: int = 3
    step_px: float = 22.0  # slowest step per sample: about 5 m/s at the goals
    longest_step_px: float = 300.0  # about 25 m/s across the view at the goals
    turn: float = 0.10  # change of step allowed, as a share of the step
    fall_px: float = 22.0  # and for gravity between samples (0.4 m at the goals)
    jitter_px: float = 9.0
    fixed_cell_px: int = 6
    fixed_bins: int = 10  # seen on one spot in this many separate 10 s spells


@dataclass(frozen=True)
class Flight:
    frames: np.ndarray
    points: np.ndarray
    scores: np.ndarray

    @property
    def step(self):
        """Picture velocity in pixels per frame."""
        return (self.points[-1] - self.points[0]) / (self.frames[-1] - self.frames[0])


def fixed_spots(obs, start, end, rules=FlightRules()):
    """Mask of candidates lying where something is seen again and again."""
    frames = obs.ball_frames
    use = np.flatnonzero((frames >= start) & (frames < end))
    mask = np.zeros(len(frames), bool)
    if not len(use):
        return mask
    cell = (obs.balls[use, :2] // rules.fixed_cell_px).astype(int)
    cell -= cell.min(axis=0) - 1
    spell = ((frames[use] - start) / (10 * obs.fps)).astype(int)
    shape = cell.max(axis=0) + 2
    visits = np.unique(np.c_[cell, spell], axis=0)
    count = np.zeros(shape, int)
    np.add.at(count, (visits[:, 0], visits[:, 1]), 1)
    mask[use] = count[cell[:, 0], cell[:, 1]] >= rules.fixed_bins
    return mask


def find_flights(obs: Observations, start, end, keep=None, rules=FlightRules()):
    """Longest chains first, no sighting used twice; ``keep`` masks the candidates."""
    usable = obs.balls[:, 2] >= rules.score
    if keep is not None:
        usable = usable & keep
    first, last = np.searchsorted(obs.frames, [start, end])
    rows = [
        np.flatnonzero(usable[obs.ball_start[i] : obs.ball_start[i + 1]])
        + obs.ball_start[i]
        for i in range(first, last)
    ]
    point = obs.balls[:, :2]

    def following(sample, where, step):
        """Best candidate near ``where + step``, also after one missing sample."""
        for skip in (1, 2):
            if sample + skip >= len(rows) or not len(rows[sample + skip]):
                continue
            found = rows[sample + skip]
            gap = np.linalg.norm(point[found] - where - skip * step, axis=1)
            size = np.linalg.norm(step)
            bend = rules.turn * size + min(rules.fall_px, size / 4)
            allowed = rules.jitter_px + bend * skip
            best = int(gap.argmin())
            if gap[best] <= allowed:
                return sample + skip, int(found[best])
        return None

    chains = []
    for sample in range(len(rows) - 2):
        for a in rows[sample]:
            for b in rows[sample + 1]:
                step = point[b] - point[a]
                size = np.hypot(*step)
                if not rules.step_px <= size <= rules.longest_step_px:
                    continue
                chain = [(sample, int(a)), (sample + 1, int(b))]
                while found := following(chain[-1][0], point[chain[-1][1]], step):
                    previous = chain[-1]
                    step = (point[found[1]] - point[previous[1]]) / (
                        found[0] - previous[0]
                    )
                    if np.hypot(*step) < rules.step_px / 2:
                        break
                    chain.append(found)
                if len(chain) >= rules.sightings:
                    chains.append(chain)
    used, flights = set(), []
    chains.sort(key=lambda c: (-len(c), -sum(obs.balls[k, 2] for _, k in c)))
    for chain in chains:
        ids = [k for _, k in chain]
        if used.intersection(ids):
            continue
        used.update(ids)
        flights.append(
            Flight(
                obs.frames[[first + s for s, _ in chain]],
                point[ids],
                obs.balls[ids, 2],
            )
        )
    return sorted(flights, key=lambda flight: flight.frames[0])


def play_area(obs, camera, mouths, margin_m=8.0):
    """Candidates over the field or level with the goals, not in the crowd."""
    world = camera.image_to_world(obs.balls[:, :2])
    size = np.array([camera.length_m, camera.width_m])
    over = ((world > -margin_m) & (world < size + margin_m)).all(axis=1)
    columns = [mouths["left"].feet[0, 0], mouths["right"].feet[1, 0]]
    reach = 3 * mouths["left"].width
    level = (
        (obs.balls[:, 0] > columns[0] - reach)
        & (obs.balls[:, 0] < columns[1] + reach)
        & (obs.balls[:, 1] > min(m.centre[1] for m in mouths.values()) - reach)
    )
    return over | level


def all_flights(obs, camera, mouths, periods, rules=FlightRules()):
    keep = play_area(obs, camera, mouths)
    flights = []
    for _, start, end in periods:
        fixed = fixed_spots(obs, start, end, rules)
        flights += find_flights(obs, start, end, keep & ~fixed, rules)
    return flights
