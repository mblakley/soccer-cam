"""Look for the ball only around the best few candidates, and over the whole field when they fade.

A whole-field look costs about 300 crops. ``Watch`` keeps up to ``k`` candidates and names the crops around
where each should be now; the path is still chosen afterwards from everything that was seen. It asks for the
whole field at the start, when no candidate is left, and when the best one has been weak for half a second.
Nothing runs on a timer.

``replay`` applies it to the saved finds of whole-field looks: a find counts only if a watched crop covers
it. That shows what the path would lose and how many crops it would save, without searching again.
"""

import math

import numpy as np

CROP = 256
REACH_PX = 350  # around a candidate's expected place
START = 0.4  # score at which a new find becomes a candidate
KEEP = 0.15  # score at which a find can carry on a candidate
FORGET_S = 1.0  # a candidate not seen for this long is dropped
WEAK, WEAK_S = (
    0.35,
    0.5,
)  # the best candidate below this for this long: search the whole field


class Watch:
    def __init__(self, grid, fps: float, k: int):
        self.grid = np.array([g[:2] for g in grid], float)
        self.fps, self.k = fps, k
        self.candidates: list[dict] = []
        self.weak_since = None
        self.whole = True

    def expected(self, c: dict, t: int) -> np.ndarray:
        # half the last speed: a ball slows down, and a wrong step should not carry the search away
        return c["at"] + 0.5 * c["speed"] * (t - c["t"]) / self.fps

    def crops(self, t: int) -> np.ndarray:
        """Which crops of the grid to search at frame ``t``."""
        faded = (
            self.weak_since is not None and (t - self.weak_since) / self.fps >= WEAK_S
        )
        self.whole = not self.candidates or faded
        if self.whole:
            return np.ones(len(self.grid), bool)
        chosen = np.zeros(len(self.grid), bool)
        for c in self.candidates:
            away = np.linalg.norm(self.grid - self.expected(c, t), axis=1)
            chosen |= away < REACH_PX + CROP / 2
        return chosen

    def update(self, t: int, finds) -> None:
        """Take in what was found at ``t``: rows of x, y and score."""
        kept, used = [], set()
        for c in self.candidates:
            place = self.expected(c, t)
            near = [
                (1.5 * math.dist(f[:2], place) / REACH_PX - math.log(f[2]), i)
                for i, f in enumerate(finds)
                if i not in used and f[2] >= KEEP and math.dist(f[:2], place) < REACH_PX
            ]
            if near:
                i = min(near)[1]
                used.add(i)
                at = np.array(finds[i][:2], float)
                speed = (at - c["at"]) * self.fps / (t - c["t"])
                worth = 0.8 * c["worth"] + 0.2 * finds[i][2]
                kept.append({"at": at, "speed": speed, "t": t, "worth": worth})
            elif (t - c["t"]) / self.fps < FORGET_S:
                kept.append({**c, "worth": 0.8 * c["worth"]})
        kept += [
            {"at": np.array(f[:2], float), "speed": np.zeros(2), "t": t}
            | {"worth": 0.5 * f[2]}
            for i, f in enumerate(finds)
            if i not in used and f[2] >= START
        ]
        self.candidates = sorted(kept, key=lambda c: -c["worth"])[: self.k]
        if self.whole:
            self.weak_since = None
        if self.candidates and self.candidates[0]["worth"] >= WEAK:
            self.weak_since = None
        elif self.weak_since is None:
            self.weak_since = t


def replay(finds: dict, scores: dict, grid, fps: float, k: int) -> tuple[dict, dict]:
    """The part of ``finds`` that ``k`` candidates would have seen, and what that costs.

    ``scores`` has the same rows with the scores the watch should go by (finds on heads count for less)."""
    watch, seen, crops, whole = Watch(grid, fps, k), {}, 0, 0
    for t in sorted(finds):
        chosen = watch.crops(int(t))
        crops, whole = crops + int(chosen.sum()), whole + watch.whole
        at = watch.grid[chosen]
        covered = [
            bool((np.abs(at - f[:2]).max(axis=1) <= CROP / 2).any()) for f in finds[t]
        ]
        seen[t] = [f for f, c in zip(finds[t], covered, strict=True) if c]
        watch.update(int(t), [f for f, c in zip(scores[t], covered, strict=True) if c])
    looks = max(len(finds), 1)
    return seen, {
        "candidates": k,
        "crops_share": crops / looks / max(len(watch.grid), 1),
        "whole_field_share": whole / looks,
    }
