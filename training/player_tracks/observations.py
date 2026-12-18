"""Whole-game ball and person detections as flat arrays, and where the goals are.

Reads the archived ``candidates/2`` file (ball candidates and person boxes keyed by
global frame). Everything here is in panorama pixels.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

GOAL_WIDTH_M = 7.32
GOAL_HEIGHT_M = 2.44
SIDES = ("left", "right")


@dataclass(frozen=True)
class Observations:
    """``balls[ball_start[i]:ball_start[i + 1]]`` are the candidates of ``frames[i]``."""

    frames: np.ndarray
    balls: np.ndarray  # x, y, score
    ball_start: np.ndarray
    people: np.ndarray  # x1, y1, x2, y2
    people_start: np.ndarray
    fps: float

    @classmethod
    def build(cls, frames, balls, people, fps):
        """From one list of candidates and one list of boxes per frame."""

        def flat(rows, width):
            start = np.r_[0, np.cumsum([len(row) for row in rows])].astype(int)
            values = [item[:width] for row in rows for item in row]
            return np.asarray(values, float).reshape(-1, width), start

        return cls(np.asarray(frames, int), *flat(balls, 3), *flat(people, 4), fps)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as file:
            data = json.load(file)
        if data.get("schema") != "candidates/2":
            raise ValueError(f"{path} is not a candidates/2 file")
        frames = sorted(map(int, data["frames"]))
        return cls.build(
            frames,
            [data["frames"][str(g)] for g in frames],
            [data["people"].get(str(g), []) for g in frames],
            float(data["fps"]),
        )

    @property
    def ball_frames(self):
        """Global frame of every ball candidate."""
        return np.repeat(self.frames, np.diff(self.ball_start))

    def people_at(self, index):
        return self.people[self.people_start[index] : self.people_start[index + 1]]


def halves(game):
    """``[(name, first frame, end frame)]`` from a game.json's human game_state."""
    offset = {s["seg"]: int(s["global_offset"]) for s in game["segments"]}
    found = [
        (
            phase["phase"],
            offset[phase["start"][0]] + int(phase["start"][1]),
            offset[phase["end"][0]] + int(phase["end"][1]),
        )
        for phase in game.get("game_state", [])
        if phase["phase"] in {"first_half", "second_half"}
    ]
    if not found:
        raise ValueError("game.json has no first_half or second_half in game_state")
    return sorted(found, key=lambda half: half[1])


@dataclass(frozen=True)
class Mouth:
    """One goal in the picture: feet of the far and near post, and the post height."""

    side: str
    feet: np.ndarray  # 2 x 2, ordered by column
    height: float  # pixels

    @property
    def width(self):
        return float(np.linalg.norm(self.feet[1] - self.feet[0]))

    @property
    def centre(self):
        return self.feet.mean(axis=0) - [0, self.height / 2]

    def coordinates(self, points):
        """``(across, up)``: 0-1 from post to post, 0-1 from ground to bar."""
        points = np.atleast_2d(np.asarray(points, float))
        (x1, y1), (x2, y2) = self.feet
        across = (points[:, 0] - x1) / (x2 - x1)
        ground = y1 + across * (y2 - y1)
        return np.c_[across, (ground - points[:, 1]) / self.height]

    def contains(self, points, margin=0.0):
        value = self.coordinates(points)
        return ((value >= -margin) & (value <= 1 + margin)).all(axis=1)


def goal_mouths(camera, path=None):
    """Both goals, from measured post feet when given, otherwise from the camera.

    ``path`` is JSON ``{"left": [[x, y], [x, y]], "right": [[x, y], [x, y]]}``. Measured
    feet are much better: the camera puts the goal lines several metres out.
    """
    if path:
        feet = json.loads(Path(path).read_text(encoding="utf-8"))
        feet = {side: np.asarray(feet[side], float) for side in SIDES}
    else:
        middle = camera.width_m / 2
        posts = [middle - GOAL_WIDTH_M / 2, middle + GOAL_WIDTH_M / 2]
        feet = {
            side: camera.world_to_image([[x, y] for y in posts])
            for side, x in zip(SIDES, (0.0, camera.length_m), strict=True)
        }
    result = {}
    for side, pair in feet.items():
        pair = pair[np.argsort(pair[:, 0])]
        ground = camera.image_to_world(pair)
        top = camera.world_to_image(ground, GOAL_HEIGHT_M)
        result[side] = Mouth(side, pair, float(np.mean(pair[:, 1] - top[:, 1])))
    return result
