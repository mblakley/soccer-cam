"""Continuity guards that protect the offline camera from unsupported ball transfers."""

from collections import deque
from functools import partial

import cv2
import numpy as np

from training.cli.clip_framer import angle_distance, track_angles

DISTANCE = partial(angle_distance, great_circle=True)
MIN_SCORE = 0.12
MIN_LEG_DEG = 18.0
DEEP_DEG = 45.0
SOURCE_RADIUS_DEG = 18.0


def progressing_witnesses(prior, proposed, intermediates, distance):
    """Check whether different updates showed progress between the two rays."""
    length = distance(prior, proposed)[0, 0]
    if length <= 0:
        return False
    earliest = 1.0
    for candidates in intermediates:
        if not len(candidates):
            continue
        left = distance(prior, candidates)[0]
        right = distance(proposed, candidates)[0]
        progress = (left - right + length) / (2 * length)
        on_path = (
            (left + right - length <= 0.12 * length)
            & (progress >= 0.12)
            & (progress <= 0.88)
        )
        if np.any(on_path & (progress - earliest >= 0.20)):
            return True
        if on_path.any():
            earliest = min(earliest, float(progress[on_path].min()))
    return False


def backward_origin(index, destination, times, observations, distance, lookback):
    """Trace a candidate backward through nearby actual observations."""
    cutoff = times[index] - lookback
    last_time = times[index]
    origin = index
    ray = destination
    seen = 0
    for i in range(index - 1, -1, -1):
        if times[i] < cutoff or last_time - times[i] > 0.7:
            break
        candidates = observations[i]
        if not len(candidates):
            continue
        errors = distance(ray, candidates)[0]
        best = int(np.argmin(errors))
        if errors[best] <= 3.0:
            origin = i
            last_time = times[i]
            ray = candidates[best : best + 1]
            seen += 1
    return origin, seen, ray


def guard_transfers(
    times, rows, positions, confidence, track_cfg, path_cfg, image_size, frames, polygon
):
    """Hold the last supported area when a deep transfer lacks a visible path.

    A held position is a camera hint with reduced confidence. It carries no
    claim that the game ball is present at those coordinates.
    """
    observed = np.flatnonzero(confidence >= 1.0)
    if len(observed) < 2:
        return positions.copy(), confidence.copy(), []
    width, height = image_size
    projected = [
        track_angles(row[row[:, 2] >= MIN_SCORE, :2], width, height, track_cfg)
        for row in rows
    ]
    chosen = track_angles(positions[observed], width, height, track_cfg)
    deep = 0.75 * path_cfg.lens_lost_deg
    local = 0.5 * path_cfg.lens_min_deg
    field_margin = -0.035 * height
    uncertain_xy, uncertain_conf = positions.copy(), confidence.copy()

    def distance(a, b):
        return angle_distance(a, b, track_cfg.great_circle)

    events = []
    held_until = -1
    min_gap = 0.5 * track_cfg.max_link_s
    for j in range(1, len(observed)):
        a, b = int(observed[j - 1]), int(observed[j])
        if a < held_until or times[b] - times[a] < min_gap:
            continue
        before, destination = chosen[j - 1 : j], chosen[j : j + 1]
        jump = float(distance(before, destination)[0, 0])
        if jump < deep:
            continue
        origin, seen, origin_ray = backward_origin(
            b, destination, times, projected, distance, 2 * track_cfg.max_link_s
        )
        separate = (
            origin <= a and seen >= 2 and distance(origin_ray, before)[0, 0] > deep
        )
        if not separate and progressing_witnesses(
            before, destination, projected[a + 1 : b], distance
        ):
            continue

        # A lone spectator detection cannot be the camera's continuity reference.
        recent_positions = observed[:j][
            (
                (times[a] - times[observed[:j]] <= track_cfg.interp_max_s)
                & (distance(before, chosen[:j])[0] <= local)
            )
        ]
        credible = [
            positions[k]
            for k in recent_positions
            if cv2.pointPolygonTest(polygon, tuple(positions[k]), True) >= field_margin
        ]
        if len(credible) < 3:
            continue
        if 2 * len(credible) <= len(recent_positions):
            # A weak departure can yield when several local observations
            # support play inside the field or moving along its edge.
            stop = np.searchsorted(
                times[observed], times[b] + track_cfg.max_link_s, side="right"
            )
            separation = distance(destination, chosen[j:stop])[0]
            destination_support = [
                (cv2.pointPolygonTest(polygon, tuple(positions[k]), True), delta)
                for k, delta in zip(observed[j:stop], separation, strict=True)
                if delta <= local
            ]
            in_field = sum(signed >= 0 for signed, _ in destination_support)
            has_moved = sum(
                signed >= field_margin and delta >= track_cfg.angular_pos_sigma_deg
                for signed, delta in destination_support
            )
            if in_field >= 3 or has_moved >= 2:
                continue
        anchor = np.median(credible, axis=0)
        anchor_ray = track_angles(anchor[None, :], width, height, track_cfg)
        # Give recent evidence near the old track a chance to keep the camera
        # there even when the new detector response is locally confident.
        expiry = times[a] + track_cfg.interp_max_s
        deadline = times[a] + 4 * track_cfg.interp_max_s
        recent = []
        end = min(len(times), b + 1)
        for k in range(a + 1, len(times)):
            if confidence[k] >= 1.0 and k >= b:
                next_ray = track_angles(positions[k : k + 1], width, height, track_cfg)
                if distance(anchor_ray, next_ray)[0, 0] <= local:
                    end = k
                    break
            candidates = projected[k]
            if len(candidates) and np.any(distance(anchor_ray, candidates)[0] <= local):
                recent.append(times[k])
            recent = [t for t in recent if times[k] - t <= 1.0]
            if len(recent) >= 3:
                expiry = times[k] + track_cfg.interp_max_s
            if k >= b and times[k] >= min(expiry, deadline):
                end = k
                break
            end = k + 1
        uncertain_xy[a + 1 : end] = anchor
        uncertain_conf[a + 1 : end] = 0.35
        held_until = end
        events.append(
            {
                "departure_frame": int(frames[a]),
                "proposed_frame": int(frames[b]),
                "backward_origin_frame": int(frames[origin]),
                "backward_witnesses": seen,
                "already_separate": bool(separate),
                "held_source_xy": anchor.tolist(),
                "jump_deg": round(jump, 3),
                "guarded_until_exclusive": int(frames[end])
                if end < len(frames)
                else int(frames[-1] + 1),
                "guarded_updates": end - a - 1,
            }
        )
    return uncertain_xy, uncertain_conf, events


class FlightEvidence:
    """Match actual, time-ordered movement between two viewing directions."""

    def __init__(self, frames, times, rows, image_size, track_cfg):
        self.frames = frames
        self.times = times
        self.rows = [row[row[:, 2] >= MIN_SCORE] for row in rows]
        self.image_size = image_size
        self.angles = partial(
            track_angles, width=image_size[0], height=image_size[1], cfg=track_cfg
        )
        self.rays = [self.angles(row[:, :2]) for row in self.rows]
        self.static_radius = 0.004 * image_size[1]

    def stationary(self, index, xy):
        start, end = np.searchsorted(
            self.times, [self.times[index] - 0.8, self.times[index] + 0.8]
        )
        seen = [
            i
            for i in range(start, end)
            if np.any(
                np.linalg.norm(self.rows[i][:, :2] - xy, axis=1) <= self.static_radius
            )
        ]
        return len(seen) >= 3 and self.times[seen[-1]] - self.times[seen[0]] >= 0.6

    def witnesses(self, start, end, left, right):
        src, dst = self.angles([left, right])
        length = DISTANCE(src[None, :], dst[None, :]).item()
        if length <= 0 or end <= start:
            return []
        first, after = np.searchsorted(self.frames, [start, end], side="right")
        early = []
        for i in range(first, after):
            t = (self.frames[i] - start) / (end - start)
            if t >= 1 or not len(self.rays[i]):
                continue
            left_d, right_d = DISTANCE(np.array([src, dst]), self.rays[i])
            progress = (left_d - right_d + length) / (2 * length)
            on_track = (
                (progress >= 0.12)
                & (progress <= 0.88)
                & (np.abs(progress - t) <= 0.22)
                & (left_d + right_d - length <= 0.12 * length)
            )
            for j in np.flatnonzero(on_track):
                x, y, score = self.rows[i][j, :3]
                if self.stationary(i, (x, y)):
                    continue
                sample = [
                    int(self.frames[i]),
                    float(x),
                    float(y),
                    float(score),
                    float(progress[j]),
                ]
                if progress[j] >= 0.58 and t >= 0.46:
                    for earlier in early:
                        if (
                            progress[j] - earlier[-1] >= 0.24
                            and t - (earlier[0] - start) / (end - start) >= 0.14
                        ):
                            return [earlier, sample]
                if progress[j] <= 0.48 and t <= 0.55:
                    early.append(sample)
        return []

    def independent_incoming(self, index, source, destination):
        # Both detectors see the destination, and its short trace approaches it
        # from beyond the endpoint, opposite the proposed cross-field flight.
        exact = self.rows[index]
        matching = exact[
            (exact[:, 2] >= 0.30)
            & (
                np.linalg.norm(exact[:, :2] - destination, axis=1)
                <= 12 * self.image_size[0] / 7680
            )
        ]
        if len(np.unique(matching[:, 3])) < 2:
            return []
        start = np.searchsorted(self.times, self.times[index] - 0.65)
        src, dst = self.angles([source, destination])
        base = DISTANCE(src[None, :], dst[None, :]).item()
        ray = dst[None, :]
        trace = []
        for i in range(index - 1, start - 1, -1):
            if not len(self.rays[i]):
                continue
            d = DISTANCE(ray, self.rays[i])[0]
            j = int(np.argmin(d))
            if d[j] <= 3.0:
                ray = self.rays[i][j : j + 1]
                beyond = DISTANCE(src[None, :], ray).item() - base
                trace.append(
                    [int(self.frames[i]), *self.rows[i][j, :3].tolist(), beyond]
                )
        if (
            len(trace) >= 2
            and trace[0][-1] >= 1.0
            and trace[1][-1] > trace[0][-1] + 0.7
        ):
            return trace[:2]
        return []


def transfer_chains(frames, times, observed, rays, evidence, xy):
    legs = []
    for a, b in zip(observed[:-1], observed[1:], strict=True):
        frame_time = times[b] - times[a]
        if frame_time < 0.60:
            continue
        distance = DISTANCE(rays[a : a + 1], rays[b : b + 1]).item()
        if distance >= MIN_LEG_DEG:
            witnesses = evidence.witnesses(frames[a], frames[b], xy[a], xy[b])
            legs.append((int(a), int(b), distance, witnesses))
    groups = []
    for leg in legs:
        if groups:
            previous = groups[-1][-1][1]
            if (
                times[leg[0]] - times[previous] <= 0.60
                and DISTANCE(
                    rays[previous : previous + 1], rays[leg[0] : leg[0] + 1]
                ).item()
                <= 3.0
            ):
                groups[-1].append(leg)
                continue
        groups.append([leg])
    for group in groups:
        a, b = group[0][0], group[-1][1]
        distance = DISTANCE(rays[a : a + 1], rays[b : b + 1]).item()
        if distance < DEEP_DEG:
            continue
        witnesses = evidence.witnesses(frames[a], frames[b], xy[a], xy[b])
        yield a, b, distance, group, bool(witnesses) or all(leg[3] for leg in group)


def guard_chained_transfers(
    frames, xy, confidence, evidence, polygon, geometry, prior_xy, prior_conf
):
    times = evidence.times
    observed = np.flatnonzero(confidence >= 1.0)
    rays = evidence.angles(xy)
    held_xy, held_conf = prior_xy.copy(), prior_conf.copy()
    guarded_by_primary = np.flatnonzero(prior_conf != confidence)
    decisions = []
    previous_end = -1
    for a, b, distance, legs, flight in transfer_chains(
        frames, times, observed, rays, evidence, xy
    ):
        decision = {
            "start": int(frames[a]),
            "destination": int(frames[b]),
            "jump_deg": round(distance, 3),
            "flight_witnesses": flight,
            "legs": [
                [int(frames[i]), int(frames[j]), round(d, 3), samples]
                for i, j, d, samples in legs
            ],
        }
        decisions.append(decision)
        guard_index = np.searchsorted(guarded_by_primary, a)
        next_primary_guard = (
            guarded_by_primary[guard_index]
            if guard_index < len(guarded_by_primary)
            else len(frames)
        )
        if a < previous_end or next_primary_guard <= b:
            continue
        incoming = []
        if len(legs) >= 2 and not all(leg[3] for leg in legs):
            future = observed[(observed >= b) & (times[observed] <= times[b] + 2.0)]
            stalls = DISTANCE(rays[b : b + 1], rays[future])[0] <= 0.5
            if len(stalls) < 4 or np.mean(stalls) < 0.75:
                continue
            decision["reason"] = "weak chained transfer into a stationary response"
        elif len(legs) == 1 and not flight and distance >= 80:
            previous_d, proposed_d = geometry.expected_ball_diameter_px(xy[[a, b]])
            if proposed_d < 2 * previous_d:
                continue
            incoming = evidence.independent_incoming(b, xy[a], xy[b])
            if not incoming:
                continue
            decision["reason"] = (
                "near hypothesis approached from beyond the destination"
            )
            decision["opposing_trace"] = incoming
        else:
            continue
        recent = observed[(observed <= a) & (times[observed] >= times[a] - 3.0)]
        within = DISTANCE(rays[a : a + 1], rays[recent])[0] <= SOURCE_RADIUS_DEG
        credible = [
            xy[i]
            for i in recent[within]
            if cv2.pointPolygonTest(polygon, tuple(xy[i]), True)
            >= -0.035 * evidence.image_size[1]
        ]
        if len(credible) < 3:
            decision["no_hold_reason"] = "fewer than three credible prior observations"
            continue
        anchor = np.median(credible, axis=0)
        anchor_ray = evidence.angles([anchor])
        expiry, deadline = times[a] + 3.0, times[a] + 12.0
        evidence_times = deque()
        reacquired = 0
        end = b + 1
        for i in range(a + 1, next_primary_guard):
            time = times[i]
            if len(evidence.rays[i]) and np.any(
                DISTANCE(anchor_ray, evidence.rays[i])[0] <= SOURCE_RADIUS_DEG
            ):
                evidence_times.append(time)
            while evidence_times and evidence_times[0] < time - 1.0:
                evidence_times.popleft()
            if len(evidence_times) >= 3:
                expiry = time + 3.0
            if i >= b and confidence[i] >= 1.0:
                if DISTANCE(anchor_ray, rays[i : i + 1]).item() <= SOURCE_RADIUS_DEG:
                    reacquired += 1
                else:
                    reacquired = 0
            limit = deadline if incoming else min(expiry, deadline)
            if i >= b and (reacquired >= 2 or time >= limit):
                end = i
                break
            end = i + 1
        held_xy[a + 1 : end] = anchor
        held_conf[a + 1 : end] = 0.35
        previous_end = end
        decision.update(anchor_xy=anchor.tolist(), held_until=int(frames[end - 1]))
        if incoming and reacquired < 2:
            # The pan hold and the rejected ball have different lifetimes. When
            # the hold expires, let the planner frame the players until the
            # track returns to play or the short recovery interval ends.
            limit = min(
                np.searchsorted(times, deadline + 6.0, side="right"), next_primary_guard
            )
            release = limit
            for i in observed[(observed >= end) & (observed < limit)]:
                if DISTANCE(anchor_ray, rays[i : i + 1]).item() <= SOURCE_RADIUS_DEG:
                    reacquired += 1
                    if reacquired >= 2:
                        release = int(i)
                        break
                else:
                    reacquired = 0
            if release > end:
                held_xy[end:release] = np.nan
                held_conf[end:release] = 0.0
                previous_end = release
                decision["crowd_fallback_through"] = int(frames[release - 1])
    return held_xy, held_conf, decisions


def recover_track(
    frames,
    times,
    active,
    positions,
    confidence,
    *,
    raw_b,
    raw_near,
    filtered_b,
    filtered_near,
    track_cfg,
    path_cfg,
    image_size,
    polygon,
    geometry,
):
    """Supply field-local framing hints, without changing detector association.

    The first guard uses the static-filtered rows and padded tracker context.
    The chained guard uses both detectors' original responses on active frames.
    """
    polygon = np.asarray(polygon, dtype=np.float32)
    observations = (
        filtered_b
        if filtered_near is None
        else [np.vstack((b, n)) for b, n in zip(filtered_b, filtered_near, strict=True)]
    )
    guarded_xy, guarded_conf, events = guard_transfers(
        times,
        observations,
        positions,
        confidence,
        track_cfg,
        path_cfg,
        image_size,
        frames,
        polygon,
    )
    tagged = []
    for index in np.flatnonzero(active):
        ball = raw_b[index]
        rows = np.column_stack((ball, np.zeros(len(ball))))
        if raw_near is not None:
            near = raw_near[index]
            rows = np.vstack((rows, np.column_stack((near, np.ones(len(near))))))
        tagged.append(rows)
    evidence = FlightEvidence(
        frames[active], times[active], tagged, image_size, track_cfg
    )
    guarded_xy[active], guarded_conf[active], chains = guard_chained_transfers(
        frames[active],
        positions[active],
        confidence[active],
        evidence,
        polygon,
        geometry,
        guarded_xy[active],
        guarded_conf[active],
    )
    return (
        guarded_xy,
        guarded_conf,
        {"held_transfers": events, "chained_transfers": chains},
    )
