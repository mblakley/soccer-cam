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
    missed: float = 0.01  # cost of each frame without a sighting
    on_body: float = 0.3  # share of a sighting's worth when it may be part of a player
    clear: float = 0.3  # a score this good may be a ball at a player's feet
    longest_gap: int = 20  # frames from one sighting to the next
    kept: int = 40  # ways of reaching a sighting that are carried on
    usual_stride: int = 4  # scores count per this many frames, at any sampling rate
    fastest_px: float = 60.0  # per frame
    free_px: float = 2.5  # change of velocity that is only noise
    free_share: float = 0.12
    jitter_px: float = 3.0  # error of one sighting: noisier velocity over fewer frames
    struck_frames: int = 2  # a kick can spread over this many frames of speeding up
    touched: float = 0.04  # cost per px/frame of change near a player
    touched_most: float = 0.25  # 0.15 to 0.3 find the same kicks at every frame
    untouched: float = 0.12  # and away from all players
    impossible_px: float = 12.0  # no ball turns this much with nobody there
    mouth: float = 2.5  # worth of ending at the goal
    reach: float = 0.55  # ball to body, in heights of that player
    at_feet: float = 0.4  # this close to feet, a sighting is not taken for a shirt
    kink_px: float = 3.0  # change of velocity that shows a touch
    kink_share: float = 0.3
    speed_frames: int = 6  # velocity is measured over this many frames
    sped_up: float = 1.5  # a ball leaving this much faster was struck, not deflected
    apart: int = 6  # bends closer than this are one touch
    same: float = 0.3  # overlap that makes two boxes the same person
    unclear: float = 0.6  # a second box overlapping this much of the best: stop
    follow_frames: int = 40
    hidden_frames: int = 8  # the ball out of sight for longer: the strike may be missed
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


def foot_gap(boxes, point):
    """Distance from a point to the feet of each box in heights of that box.

    Someone nearer the camera can cover the ball in the picture without being near it;
    their feet are then far below it.
    """
    boxes = np.asarray(boxes, float).reshape(
        -1, np.shape(boxes)[-1] if len(boxes) else 4
    )
    x, y = point
    height = np.maximum(boxes[:, 3] - boxes[:, 1], 1)
    across = np.maximum(np.maximum(boxes[:, 0] - x, x - boxes[:, 2]), 0)
    down = np.maximum(np.abs(y - boxes[:, 3]) - 0.15 * height, 0)
    return np.hypot(across, down) / height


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


def turning(step, before, near, rules, frames=np.inf):
    """Cost of leaving at ``step`` after arriving at each velocity of ``before``.

    ``near`` says for each whether a player could have turned the ball; ``frames`` is
    how long ``step`` was measured over.
    """
    size = np.maximum(np.hypot(*step), np.hypot(before[:, 0], before[:, 1]))
    change = np.hypot(step[0] - before[:, 0], step[1] - before[:, 1])
    free = rules.free_px + rules.jitter_px / frames + rules.free_share * size
    change = np.maximum(change - free, 0)
    cost = np.where(
        near,
        np.minimum(rules.touched * change, rules.touched_most),
        np.where(change > rules.impossible_px, np.inf, rules.untouched * change),
    )
    return np.where(np.isnan(before[:, 0]), 0.0, cost)  # NaN: the trace starts here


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
    stride = float(np.median(np.diff(obs.frames[first:last])))
    near, worths = {}, {}
    for i, ids in enumerate(rows):
        boxes = people.get(int(obs.frames[first + i]), [])
        for k in ids:
            gap = body_gap(boxes, point[k])
            near[k] = bool(len(gap) and gap.min() <= rules.reach)
            worths[k] = float(score[k] - rules.doubt) * stride / rules.usual_stride
            feet = foot_gap(boxes, point[k])
            if not (len(feet) and feet.min() <= rules.at_feet) and on_body(
                boxes, point[k], 0.75 if score[k] >= rules.clear else 1.0
            ):
                worths[k] *= rules.on_body
    # best[k] lists (value, velocity in, previous sighting, its entry) for sighting k.
    best, values, speeds, struck = {}, {}, {}, {}
    for i, ids in enumerate(rows):
        for k in ids:
            worth = worths[k]
            entries = [(worth, None, None, None)]
            for back in range(1, i + 1):
                frames = obs.frames[first + i] - obs.frames[first + i - back]
                if frames > rules.longest_gap:
                    break
                for j in rows[i - back]:
                    step = (point[k] - point[j]) / frames
                    if np.hypot(*step) > rules.fastest_px:
                        continue
                    totals = values[j] - turning(
                        step, speeds[j], struck[j], rules, frames
                    )
                    n = int(np.argmax(totals))
                    if np.isfinite(totals[n]):
                        total = totals[n] + worth - rules.missed * (frames - stride)
                        entries.append((total, step, j, n))
            entries = sorted(entries, key=lambda e: -e[0])[: rules.kept]
            values[k] = np.array([e[0] for e in entries])
            speeds[k] = np.array(
                [[np.nan, np.nan] if e[1] is None else e[1] for e in entries]
            )
            # The ball may have left the player before it reaches full speed.
            struck[k] = np.array(
                [
                    near[k]
                    or (
                        e[2] is not None
                        and near[e[2]]
                        and obs.ball_frames[k] - obs.ball_frames[e[2]]
                        <= rules.struck_frames
                    )
                    for e in entries
                ]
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
            if ending(mouth, [path[i][1:3]])[0] >= 1 and np.hypot(*after) < np.hypot(
                *before
            ):
                continue  # the net, or a keeper too late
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
            gaps = foot_gap(people.get(frame, []), path[j][1:3])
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

    Only a track whose reason is ``clear`` should be named; any other is a best guess.

    Contacts by the other team are passed over: a save or deflection is not a shot. But a
    ball that leaves one much faster was struck by someone hidden behind that player.
    """
    unnamed = None
    at_frame = {p[0]: i for i, p in enumerate(path)}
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
            i = at_frame[frame]
            before, after = speed(path, i, -1, rules), speed(path, i, 1, rules)
            if unnamed is None and before is not None and after is not None:
                fast = rules.kink_px + rules.sped_up * np.hypot(*before)
                if np.hypot(*after) > fast:
                    return {"frame": frame, "track": None, "reason": "striker_hidden"}
            continue
        order = sorted(closest, key=closest.get)
        if unnamed is not None and unnamed != frame:
            return {"frame": unnamed, "track": None, "reason": "striker_not_tracked"}
        gap = closest[order[0]]
        seen = [frame] + [p[0] for p in path if p[0] > frame]
        if len(seen) > 1 and max(np.diff(seen)) > rules.hidden_frames:
            # Someone else may have struck it while it was out of sight.
            reason = "ball_hidden_after_this_touch"
        elif near[0][0] < gap - rules.clear_gap:
            reason = "opponent_closer"
        elif unnamed is not None or (
            len(order) > 1 and closest[order[1]] - gap <= rules.clear_gap
        ):
            reason = "another_player_as_close"
        else:
            reason = "clear"
        return {"frame": frame, "track": order[0], "reason": reason}
    return {
        "frame": unnamed,
        "track": None,
        "reason": "striker_not_tracked" if unnamed is not None else "no_touch_found",
    }
