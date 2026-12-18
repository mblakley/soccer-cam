"""Who struck the ball: traced back from a goal or shot to the last change of direction.

The game-long ball track can sit on the wrong thing while a goal is scored. So the ball is
traced again for each event, backwards from the goal mouth, through every ball candidate:

Trace: the chain of candidates that ends at the mouth with the most detector support. The
ball may be missed for a few samples. Between sightings it keeps its motion; a sudden
change is cheap where a player can reach the ball, dear where nobody can, and a sharp
turn there is ruled out.

Contact: a change of speed or direction on that chain, within reach of a player. The strike
is the last contact by the attacking team. Where the chain ends short of the mouth, its
end is a contact too: the ball was turned there and lost from sight.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class StrikeRules:
    before_s: float = 5.0
    after_frames: int = 8
    end_frames: int = 16  # the trace may end this long before the goal frame
    score: float = 0.08
    doubt: float = 0.05  # taken off every score: a chain of weak sightings is no ball
    missed: float = 0.04  # cost of each sample without a sighting
    on_body: float = 0.3  # share of a sighting's worth when it may be part of a player
    clear: float = 0.3  # a score this good may be a ball at a player's feet
    longest_gap: int = 5  # samples from one sighting to the next
    fastest_px: float = 60.0  # per frame
    free_px: float = 2.5  # change of velocity that is only noise
    free_share: float = 0.12
    touched: float = 0.04  # cost per px/frame of change near a player
    touched_most: float = 0.6
    untouched: float = 0.12  # and away from all players
    impossible_px: float = 12.0  # no ball turns this much with nobody there
    mouth: float = 2.5  # worth of ending at the goal
    reach: float = 0.55  # ball to body, in heights of that player
    kink_px: float = 3.0  # change of velocity that shows a touch
    kink_share: float = 0.3
    speed_frames: int = 6  # velocity is measured over this many frames
    apart: int = 6  # bends closer than this are one touch
    same: float = 0.3  # overlap that makes two boxes the same person
    unclear: float = 0.6  # a second box overlapping this much of the best: stop
    follow_frames: int = 40
    clear_gap: float = 0.15  # heights by which the striker must be closest


def body_gap(boxes, point):
    """Distance from a point to each box in heights of that box, the arms left out."""
    boxes = np.asarray(boxes, float).reshape(
        -1, np.shape(boxes)[-1] if len(boxes) else 4
    )
    if not len(boxes):
        return np.zeros(0)
    x, y = point
    across = np.maximum(np.maximum(boxes[:, 0] - x, x - boxes[:, 2]), 0)
    down = np.maximum(np.maximum(boxes[:, 1] - y, y - boxes[:, 3]), 0)
    return np.hypot(across, down) / np.maximum(boxes[:, 3] - boxes[:, 1], 1)


def on_body(boxes, point, share=0.75):
    """Whether a point lies in the top ``share`` of a player, where shirts pass for balls."""
    boxes = np.asarray(boxes, float).reshape(
        -1, np.shape(boxes)[-1] if len(boxes) else 4
    )
    knee = boxes[:, 1] + share * (boxes[:, 3] - boxes[:, 1])
    x, y = point
    inside = (boxes[:, 0] <= x) & (x <= boxes[:, 2]) & (boxes[:, 1] <= y) & (y <= knee)
    return bool(inside.any())


def ending(mouth, points):
    """1 inside the goal mouth, falling to 0 half a goal width away from it."""
    value = mouth.coordinates(points)
    across = np.maximum(np.maximum(-value[:, 0], value[:, 0] - 1), 0)
    up = np.maximum(np.maximum(-value[:, 1], value[:, 1] - 1), 0)
    away = np.hypot(across, up * mouth.height / mouth.width)
    return np.clip(1 - 2 * away, 0, 1)


def trace(obs, people, mouth, goal_frame, usable, rules=StrikeRules()):
    """``[(frame, x, y, score)]`` ending at the mouth, or ``[]``.

    ``people`` maps a frame to person boxes; ``usable`` masks the ball candidates.
    """
    first, last = np.searchsorted(
        obs.frames,
        [goal_frame - rules.before_s * obs.fps, goal_frame + rules.after_frames + 1],
    )
    usable = usable & (obs.balls[:, 2] >= rules.score)
    rows = [
        obs.ball_start[i]
        + np.flatnonzero(usable[obs.ball_start[i] : obs.ball_start[i + 1]])
        for i in range(first, last)
    ]
    point, score = obs.balls[:, :2], obs.balls[:, 2]
    near, worths = {}, {}
    for i, ids in enumerate(rows):
        boxes = people.get(int(obs.frames[first + i]), [])
        for k in ids:
            gap = body_gap(boxes, point[k])
            near[k] = bool(len(gap) and gap.min() <= rules.reach)
            worths[k] = float(score[k] - rules.doubt)
            if on_body(boxes, point[k], 0.75 if score[k] >= rules.clear else 1.0):
                worths[k] *= rules.on_body
    # best[k] lists (value, velocity in, previous sighting, its entry) for sighting k.
    best = {}
    for i, ids in enumerate(rows):
        for k in ids:
            worth = worths[k]
            entries = [(worth, None, None, None)]
            for back in range(1, min(rules.longest_gap, i) + 1):
                frames = obs.frames[first + i] - obs.frames[first + i - back]
                for j in rows[i - back]:
                    step = (point[k] - point[j]) / frames
                    if np.hypot(*step) > rules.fastest_px:
                        continue
                    top = None
                    for n, (value, before, _, _) in enumerate(best[j]):
                        cost = 0.0
                        if before is not None:
                            size = max(np.hypot(*step), np.hypot(*before))
                            change = np.hypot(*(step - before))
                            change -= rules.free_px + rules.free_share * size
                            if change > 0 and near[j]:
                                cost = min(rules.touched * change, rules.touched_most)
                            elif change > rules.impossible_px:
                                continue
                            elif change > 0:
                                cost = rules.untouched * change
                        total = value - cost
                        if top is None or total > top[0]:
                            top = (total, n)
                    if top is None:
                        continue
                    entries.append(
                        (top[0] + worth - rules.missed * (back - 1), step, j, top[1])
                    )
            best[k] = entries
    finish, top = None, 0.0
    for i, ids in enumerate(rows):
        if obs.frames[first + i] < goal_frame - rules.end_frames or not len(ids):
            continue
        for k, close in zip(ids, ending(mouth, point[ids]), strict=True):
            if close <= 0:
                continue
            for n, entry in enumerate(best[k]):
                if entry[2] is not None and entry[0] + rules.mouth * close > top:
                    finish, top = (k, n), entry[0] + rules.mouth * close
    if finish is None:
        return []
    frame_of = obs.ball_frames
    path, (k, n) = [], finish
    while k is not None:
        path.append((int(frame_of[k]), *point[k], float(score[k])))
        _, _, j, m = best[k][n]
        k, n = j, m
    return path[::-1]


def overlap(box, boxes):
    """Intersection over union of one box with each of the others."""
    boxes = np.asarray(boxes, float)[:, :4]
    box = np.asarray(box, float)
    size = np.minimum(box[2:4], boxes[:, 2:]) - np.maximum(box[:2], boxes[:, :2])
    shared = np.prod(np.maximum(size, 0), axis=1)
    area = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    return shared / np.maximum(np.prod(box[2:4] - box[:2]) + area - shared, 1e-9)


def speed(path, i, side, rules=StrikeRules()):
    """Velocity just before (``side`` -1) or after (1) sighting ``i``, or None."""
    here = path[i][0]
    part = [p for p in path if 0 <= (p[0] - here) * side <= rules.speed_frames]
    if len(part) < 2:
        # Sightings further apart than the window: use the next one along.
        j = i + side
        if not 0 <= j < len(path):
            return None
        part = [path[i], path[j]]
    t = np.array([p[0] for p in part], float)
    return np.polyfit(t - here, np.array([p[1:3] for p in part], float), 1)[0]


def contacts(path, people, mouth, rules=StrikeRules()):
    """``[(frame, change, [(gap, box index, box frame)])]`` where the ball was touched.

    A bend is seen at a sighting, but the touch may fall in the gap beside it, so the
    players around the neighbouring sightings count too.
    """
    bends = []
    for i in range(1, len(path)):
        before = speed(path, i, -1, rules)
        after = speed(path, i, 1, rules)
        if after is None:  # lost from sight: a touch only if it was not in the goal yet
            if ending(mouth, [path[i][1:3]])[0] >= 1:
                continue
            change, size = np.inf, 0.0
        else:
            change = np.hypot(*(after - before))
            size = max(np.hypot(*before), np.hypot(*after))
        if change > rules.kink_px + rules.kink_share * size:
            bends.append((i, change))
    found = []
    for i, change in bends:
        rivals = [
            c
            for j, c in bends
            if j != i and abs(path[j][0] - path[i][0]) <= rules.apart
        ]
        if rivals and max(rivals) > change:
            continue
        near = []
        for j in range(max(i - 1, 0), min(i + 2, len(path))):
            frame = path[j][0]
            if abs(frame - path[i][0]) > rules.apart:
                continue
            gaps = body_gap(people.get(frame, []), path[j][1:3])
            near += [
                (float(g), n, frame) for n, g in enumerate(gaps) if g <= rules.reach
            ]
        if near:
            found.append((path[i][0], float(change), sorted(near)))
    return found


def follow(people, owner, frame, index, rules=StrikeRules()):
    """The track of a person box, or of the same person a moment later or earlier.

    ``owner(frame, box)`` gives the track holding a box, or None. Returns ``(track,
    frames away)``; following stops where the next box is missing or not clear.
    """
    start = people[frame][index]
    track = owner(frame, start)
    if track is not None:
        return track, 0
    best = None
    for side in (1, -1):
        box = start
        for other in sorted(
            (f for f in people if (f - frame) * side > 0), key=lambda f: f * side
        ):
            away = abs(other - frame)
            if away > rules.follow_frames or not len(people[other]):
                break
            shares = overlap(box, people[other])
            order = np.argsort(-shares)
            if shares[order[0]] < rules.same or (
                len(order) > 1 and shares[order[1]] > rules.unclear * shares[order[0]]
            ):
                break
            box = people[other][order[0]]
            track = owner(other, box)
            if track is not None:
                if best is None or away < best[1]:
                    best = (track, away)
                break
    return best or (None, None)


def striker(path, people, owner, teams, mouth, team, rules=StrikeRules()):
    """``{frame, track, reason}`` for the last contact by ``team`` on the path.

    Contacts by the other team are passed over: a save or deflection is not a shot.
    """
    unnamed = None
    for frame, _, near in reversed(contacts(path, people, mouth, rules)):
        closest = {}
        for gap, n, at in near:
            track, away = follow(people, owner, at, n, rules)
            if track is None:
                if unnamed is None:
                    unnamed = frame
            elif teams.get(track) == team:
                closest[track] = min(closest.get(track, np.inf), gap)
        if not closest:
            continue
        order = sorted(closest, key=closest.get)
        if unnamed is not None and unnamed != frame:
            return {"frame": unnamed, "track": None, "reason": "striker_not_tracked"}
        clear = (
            len(order) == 1 or closest[order[1]] - closest[order[0]] > rules.clear_gap
        ) and unnamed is None
        return {
            "frame": frame,
            "track": order[0],
            "reason": "clear" if clear else "another_player_as_close",
        }
    return {
        "frame": unnamed,
        "track": None,
        "reason": "striker_not_tracked" if unnamed is not None else "no_touch_found",
    }
