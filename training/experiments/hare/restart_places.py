"""Where a ball that went out can come back into play (owner's rule, DECISIONS 2026-12-24).

Over a sideline: a throw-in close to where it went out. Over an end line: a corner kick, a goal kick, or
a goal and so a kick-off from the centre spot. ``restart_places`` lists those places in source pixels.

A ball drawn outside the outline is not always out. The outline lies on the ground, so a high ball over
the field is drawn above the far line. Use the last point where the ball was seen on the ground.
"""

from dataclasses import dataclass

import numpy as np

from video_grouper.inference.world_geometry import FieldGeometry

END_LINES = {4: 5, 9: 0}  # outline points 4-5 are the right end, 9-0 the left
THROW_IN_M = 10.0
CORNER_M = 4.0
GOAL_AREA_M = 12.0
CENTRE_M = 4.0
NEAR_CORNER_M = 5.0  # this close to a corner, either line may have been crossed


@dataclass(frozen=True)
class Place:
    kind: str
    xy: tuple[float, float]  # source px
    world: tuple[float, float]  # field metres
    radius_m: float

    def holds(self, geometry: FieldGeometry, xy) -> bool:
        at = geometry.image_to_world(np.asarray(xy, float).reshape(1, 2))[0]
        return bool(np.hypot(*(at - self.world)) <= self.radius_m)


def _crossing(outline: np.ndarray, xy) -> tuple[int, np.ndarray]:
    """``(first point of the outline's nearest line, nearest point on it)``."""
    start, end = outline, np.roll(outline, -1, axis=0)
    along = end - start
    share = ((np.asarray(xy, float) - start) * along).sum(1) / (along**2).sum(1)
    nearest = start + np.clip(share, 0, 1)[:, None] * along
    line = int(np.hypot(*(nearest - xy).T).argmin())
    return line, nearest[line]


def restart_places(geometry: FieldGeometry, xy) -> list[Place]:
    """Places to look for the ball after it went out at source pixel ``xy``."""
    if not geometry.valid or geometry.polygon is None:
        raise ValueError("restart places need a field outline that fits the ground")
    outline = np.asarray(geometry.polygon, float)
    line, crossed = _crossing(outline, xy)
    world = geometry.image_to_world(np.vstack([outline, crossed]))
    ground, out = world[:-1], world[-1]

    def place(kind, at, radius) -> Place:
        x, y = geometry.world_to_image(np.asarray(at, float).reshape(1, 2))[0]
        return Place(kind, (float(x), float(y)), (float(at[0]), float(at[1])), radius)

    def near_corner(end) -> bool:
        corners = ground[[end, END_LINES[end]]]
        return bool(np.hypot(*(corners - out).T).min() <= NEAR_CORNER_M)

    over_end = line in END_LINES
    ends = [line] if over_end else [end for end in END_LINES if near_corner(end)]
    found = []
    if not over_end or near_corner(line):
        found.append(place("throw_in", out, THROW_IN_M))
    for end in ends:
        corners = ground[[end, END_LINES[end]]]
        found += [place("corner", c, CORNER_M) for c in corners]
        found.append(place("goal_kick", corners.mean(0), GOAL_AREA_M))
        found.append(place("kick_off", ground.mean(0), CENTRE_M))
    return found
