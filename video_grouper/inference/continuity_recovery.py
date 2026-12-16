"""Evidence-gated camera holds promoted from the offline cohort recovery trial.

The service supplies its own raw selected observations in planning coordinates.
Recovery emits framing hints and leaves the selected ball trajectory untouched.
"""

import json
import re
from collections import deque
from functools import partial
from hashlib import sha256
from math import isclose, isfinite
from pathlib import Path

import cv2
import numpy as np

from video_grouper.inference.fixed_responses import fixed_response_rows
from video_grouper.inference.world_geometry import build_field_geometry
from video_grouper.utils.atomic_json import write_json

_SCHEMA = "camera-recovery/1"
MIN_SCORE = 0.12
MIN_LEG_DEG = 18.0
DEEP_DEG = 45.0
SOURCE_RADIUS_DEG = 18.0
CONTEXT_LIMIT_S = 36.0
CONTEXT_SEARCH_MIN_SCORE = 0.05


def _angles(xy, width, height):
    """Map planning-space pixels to the service's 180-degree panorama rays."""
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    return (xy - np.array([width, height]) / 2) * (180.0 / width)


def _distance(a, b):
    """Pairwise great-circle distance between yaw/pitch rows, in degrees."""

    def unit(angles):
        yaw, pitch = np.radians(angles).T
        return np.column_stack(
            (np.cos(pitch) * np.sin(yaw), np.sin(pitch), np.cos(pitch) * np.cos(yaw))
        )

    return np.degrees(np.arccos(np.clip(unit(a) @ unit(b).T, -1.0, 1.0)))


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


def _destination_has_play_support(
    destination, positions, rays, polygon, distance, field_margin, local, angular_sigma
):
    separation = distance(destination, rays)[0]
    support = [
        (cv2.pointPolygonTest(polygon, tuple(xy), True), delta)
        for xy, delta in zip(positions, separation, strict=True)
        if delta <= local
    ]
    in_field = sum(signed >= 0 for signed, _ in support)
    moving = sum(
        signed >= field_margin and delta >= angular_sigma for signed, delta in support
    )
    return in_field >= 3 or moving >= 2


def guard_transfers(
    times,
    rows,
    positions,
    confidence,
    image_size,
    frames,
    polygon,
    *,
    track_cfg=None,
    path_cfg=None,
):
    """Hold the last supported area when a deep transfer lacks a visible path.

    A held position is a camera hint with reduced confidence. It carries no
    claim that the game ball is present at those coordinates.
    """
    observed = np.flatnonzero(confidence >= 1.0)
    if len(observed) < 2:
        return positions.copy(), confidence.copy(), []
    width, height = image_size
    if track_cfg is None:
        angles = partial(_angles, width=width, height=height)
        distance = _distance
        deep, local = DEEP_DEG, SOURCE_RADIUS_DEG
        max_link_s, interpolation_s, angular_sigma = 2.0, 3.0, 1.5
        max_gap_s = 12.0
    else:
        from video_grouper.inference.experiment_framer import (
            angle_distance,
            track_angles,
        )

        if path_cfg is None:
            raise ValueError("Cohort continuity requires the camera path configuration")
        angles = partial(track_angles, width=width, height=height, cfg=track_cfg)
        distance = partial(angle_distance, great_circle=track_cfg.great_circle)
        deep, local = 0.75 * path_cfg.lens_lost_deg, 0.5 * path_cfg.lens_min_deg
        max_link_s = track_cfg.max_link_s
        interpolation_s = track_cfg.interp_max_s
        angular_sigma = track_cfg.angular_pos_sigma_deg
        max_gap_s = float("inf")
    projected = [angles(row[row[:, 2] >= MIN_SCORE, :2]) for row in rows]
    chosen = angles(positions[observed])
    field_margin = -0.035 * height
    uncertain_xy, uncertain_conf = positions.copy(), confidence.copy()

    events = []
    held_until = -1
    observed_times = times[observed]
    for j in range(1, len(observed)):
        a, b = int(observed[j - 1]), int(observed[j])
        gap = times[b] - times[a]
        if a < held_until or not 0.5 * max_link_s <= gap <= max_gap_s:
            continue
        before, destination = chosen[j - 1 : j], chosen[j : j + 1]
        jump = float(distance(before, destination)[0, 0])
        if jump < deep:
            continue
        origin, seen, origin_ray = backward_origin(
            b, destination, times, projected, distance, 2 * max_link_s
        )
        separate = (
            origin <= a and seen >= 2 and distance(origin_ray, before)[0, 0] > deep
        )
        if not separate and progressing_witnesses(
            before, destination, projected[a + 1 : b], distance
        ):
            continue

        # A lone spectator detection cannot be the camera's continuity reference.
        if track_cfg is None:
            first = np.searchsorted(observed_times, times[a] - interpolation_s)
            recent_positions = observed[first:j][
                distance(before, chosen[first:j])[0] <= local
            ]
        else:
            recent_positions = observed[:j][
                (times[a] - times[observed[:j]] <= interpolation_s)
                & (distance(before, chosen[:j])[0] <= local)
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
            stop = np.searchsorted(observed_times, times[b] + max_link_s, side="right")
            if _destination_has_play_support(
                destination,
                positions[observed[j:stop]],
                chosen[j:stop],
                polygon,
                distance,
                field_margin,
                local,
                angular_sigma,
            ):
                continue
        anchor = np.median(credible, axis=0)
        anchor_ray = angles(anchor[None, :])
        # Give recent evidence near the old track a chance to keep the camera
        # there even when the new detector response is locally confident.
        expiry = times[a] + interpolation_s
        deadline = times[a] + 4 * interpolation_s
        recent = []
        end = min(len(times), b + 1)
        for k in range(a + 1, len(times)):
            if confidence[k] >= 1.0 and k >= b:
                next_ray = angles(positions[k : k + 1])
                if distance(anchor_ray, next_ray)[0, 0] <= local:
                    end = k
                    break
            candidates = projected[k]
            if len(candidates) and np.any(distance(anchor_ray, candidates)[0] <= local):
                recent.append(times[k])
            recent = [t for t in recent if times[k] - t <= 1.0]
            if len(recent) >= 3:
                expiry = times[k] + interpolation_s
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

    def __init__(self, frames, times, rows, image_size, *, track_cfg=None):
        self.frames = frames
        self.times = times
        self.rows = [row[row[:, 2] >= MIN_SCORE] for row in rows]
        self.image_size = image_size
        width, height = image_size
        self.cohort = track_cfg is not None
        if track_cfg is None:
            self.angles = partial(_angles, width=width, height=height)
            self.distance = _distance
        else:
            from video_grouper.inference.experiment_framer import (
                angle_distance,
                track_angles,
            )

            self.angles = partial(
                track_angles, width=width, height=height, cfg=track_cfg
            )
            self.distance = partial(angle_distance, great_circle=True)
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
        length = self.distance(src[None, :], dst[None, :]).item()
        if length <= 0 or end <= start:
            return []
        first, after = np.searchsorted(self.frames, [start, end], side="right")
        early = []
        for i in range(first, after):
            t = (self.frames[i] - start) / (end - start)
            if t >= 1 or not len(self.rays[i]):
                continue
            left_d, right_d = self.distance(np.array([src, dst]), self.rays[i])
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
            & (exact[:, 3] >= 0)
            & (
                np.linalg.norm(exact[:, :2] - destination, axis=1)
                <= 12 * self.image_size[0] / 7680
            )
        ]
        if len(np.unique(matching[:, 3])) < 2:
            return []
        start = np.searchsorted(self.times, self.times[index] - 0.65)
        src, dst = self.angles([source, destination])
        base = self.distance(src[None, :], dst[None, :]).item()
        ray = dst[None, :]
        trace = []
        for i in range(index - 1, start - 1, -1):
            if not len(self.rays[i]):
                continue
            d = self.distance(ray, self.rays[i])[0]
            j = int(np.argmin(d))
            if d[j] <= 3.0:
                ray = self.rays[i][j : j + 1]
                beyond = self.distance(src[None, :], ray).item() - base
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
    distance_between = evidence.distance
    max_gap_s = float("inf") if evidence.cohort else 12.0
    legs = []
    for a, b in zip(observed[:-1], observed[1:], strict=True):
        frame_time = times[b] - times[a]
        if not 0.60 <= frame_time <= max_gap_s:
            continue
        distance = distance_between(rays[a : a + 1], rays[b : b + 1]).item()
        if distance >= MIN_LEG_DEG:
            witnesses = evidence.witnesses(frames[a], frames[b], xy[a], xy[b])
            legs.append((int(a), int(b), distance, witnesses))
    groups = []
    for leg in legs:
        if groups:
            previous = groups[-1][-1][1]
            if (
                times[leg[0]] - times[previous] <= 0.60
                and distance_between(
                    rays[previous : previous + 1], rays[leg[0] : leg[0] + 1]
                ).item()
                <= 3.0
            ):
                groups[-1].append(leg)
                continue
        groups.append([leg])
    for group in groups:
        a, b = group[0][0], group[-1][1]
        distance = distance_between(rays[a : a + 1], rays[b : b + 1]).item()
        if distance < DEEP_DEG:
            continue
        witnesses = evidence.witnesses(frames[a], frames[b], xy[a], xy[b])
        yield a, b, distance, group, bool(witnesses) or all(leg[3] for leg in group)


def guard_chained_transfers(
    frames, xy, confidence, evidence, polygon, geometry, prior_xy, prior_conf
):
    distance_between = evidence.distance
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
            stalls = distance_between(rays[b : b + 1], rays[future])[0] <= 0.5
            if len(stalls) < 4 or np.mean(stalls) < 0.75:
                continue
            decision["reason"] = "weak chained transfer into a stationary response"
        elif len(legs) == 1 and not flight and distance >= 80:
            if geometry is None or not geometry.valid:
                continue
            previous_d, proposed_d = geometry.expected_ball_diameter_px(xy[[a, b]])
            if evidence.cohort:
                if proposed_d < 2 * previous_d:
                    continue
            elif not 0 < previous_d <= proposed_d / 2 or not np.isfinite(proposed_d):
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
        within = distance_between(rays[a : a + 1], rays[recent])[0] <= SOURCE_RADIUS_DEG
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
                distance_between(anchor_ray, evidence.rays[i])[0] <= SOURCE_RADIUS_DEG
            ):
                evidence_times.append(time)
            while evidence_times and evidence_times[0] < time - 1.0:
                evidence_times.popleft()
            if len(evidence_times) >= 3:
                expiry = time + 3.0
            if i >= b and confidence[i] >= 1.0:
                if (
                    distance_between(anchor_ray, rays[i : i + 1]).item()
                    <= SOURCE_RADIUS_DEG
                ):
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
                if (
                    distance_between(anchor_ray, rays[i : i + 1]).item()
                    <= SOURCE_RADIUS_DEG
                ):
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
    """Recover the camera target using padded context and original active detections."""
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
        image_size,
        frames,
        polygon,
        track_cfg=track_cfg,
        path_cfg=path_cfg,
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
        frames[active], times[active], tagged, image_size, track_cfg=track_cfg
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
    context = camera_context_holds(
        evidence,
        positions[active],
        confidence[active],
        guarded_conf[active],
        [observations[i] for i in np.flatnonzero(active)],
        chains,
        polygon,
        track_cfg,
    )
    return (
        guarded_xy,
        guarded_conf,
        {
            "held_transfers": events,
            "chained_transfers": chains,
            "camera_context_holds": context,
        },
    )


def camera_context_holds(
    evidence, positions, confidence, guarded_conf, observations, chains, polygon, cfg
):
    """Find camera-only holds for unsupported branches with an independent origin."""
    if not chains:
        return []

    frames, times = evidence.frames, evidence.times
    rays = evidence.angles(positions)
    observed = np.flatnonzero(confidence >= 1.0)
    existing = np.flatnonzero(guarded_conf != confidence)
    witnessed = [item["start"] for item in chains if item["flight_witnesses"]]
    margin = -0.035 * evidence.image_size[1]
    holds = []

    def on_field(index):
        return cv2.pointPolygonTest(polygon, tuple(positions[index]), True) >= margin

    def independent_origin(departure, destination, floor):
        lookback = 2 * cfg.max_link_s
        first = int(np.searchsorted(times, times[destination] - lookback))
        rows = observations[first : destination + 1]
        projected = [evidence.angles(row[row[:, 2] >= floor, :2]) for row in rows]
        origin, count, ray = backward_origin(
            destination - first,
            rays[destination : destination + 1],
            times[first : destination + 1],
            projected,
            evidence.distance,
            lookback,
        )
        if (
            first + origin <= departure
            and count >= 2
            and evidence.distance(ray, rays[departure : departure + 1]).item()
            > DEEP_DEG
        ):
            return first + origin, count
        return None

    for event in chains:
        if len(event["legs"]) != 1 or event["flight_witnesses"]:
            continue
        a, b = np.searchsorted(frames, [event["start"], event["destination"]])
        if holds and frames[a] < holds[-1]["end_exclusive"]:
            continue
        next_guard = np.searchsorted(existing, a + 1)
        guarded_at = existing[next_guard] if next_guard < len(existing) else len(frames)
        if guarded_at <= b:
            continue
        # A restart can establish plausible play immediately at the destination
        # even if the original flight was occluded.
        early = observed[
            (observed >= b) & (times[observed] <= times[b] + cfg.max_link_s)
        ]
        if _destination_has_play_support(
            rays[b : b + 1],
            positions[early],
            rays[early],
            polygon,
            evidence.distance,
            margin,
            SOURCE_RADIUS_DEG,
            cfg.angular_pos_sigma_deg,
        ):
            continue
        # The weak trace only corroborates a conflict the primary search could not see.
        weak = independent_origin(a, b, CONTEXT_SEARCH_MIN_SCORE)
        if weak is None or independent_origin(a, b, MIN_SCORE) is not None:
            continue
        origin, count = weak
        nearby = observed[(observed <= a) & (times[observed] >= times[a] - 3.0)]
        local = evidence.distance(rays[a : a + 1], rays[nearby])[0]
        nearby = nearby[local <= SOURCE_RADIUS_DEG]
        anchors = [positions[i] for i in nearby if on_field(i)]
        if len(anchors) < 3 or 2 * len(anchors) <= len(nearby):
            continue
        anchor = np.median(anchors, axis=0)
        origin_ray = evidence.angles(anchor[None, :])
        stop = min(np.searchsorted(times, times[a] + CONTEXT_LIMIT_S), guarded_at)
        next_flight = next((g for g in witnessed if g > frames[b]), None)
        if next_flight is not None:
            stop = min(stop, np.searchsorted(frames, next_flight))
        last_reassociated = -np.inf
        for i in observed[(observed >= b) & (observed < stop)]:
            distance = evidence.distance(origin_ray, rays[i : i + 1]).item()
            if distance <= SOURCE_RADIUS_DEG and on_field(i):
                if times[i] - last_reassociated <= cfg.max_link_s:
                    stop = i
                    break
                last_reassociated = times[i]
            else:
                last_reassociated = -np.inf
        if stop <= a + 1:
            continue
        holds.append(
            {
                "departure_frame": int(frames[a]),
                "destination_frame": int(frames[b]),
                "origin_frame": int(frames[origin]),
                "origin_witnesses": count,
                "anchor_xy": anchor.tolist(),
                "end_exclusive": int(frames[stop])
                if stop < len(frames)
                else int(frames[-1] + 1),
            }
        )
    return holds


def attested_raw_frames(art: dict) -> dict | None:
    """Accept dual detector evidence only with distinct model hashes and a full grid."""
    raw = art.get("raw_candidate_frames")
    source_digests = art.get("candidate_source_sha256")
    if (
        art.get("candidate_sources") != ["B", "Near"]
        or not isinstance(source_digests, list)
        or len(source_digests) != 2
        or not all(
            isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest)
            for digest in source_digests
        )
        or source_digests[0] == source_digests[1]
        or not isinstance(raw, dict)
        or raw.keys() != art["frames"].keys()
    ):
        return None
    for rows in raw.values():
        if not isinstance(rows, list) or any(
            not isinstance(row, list | tuple)
            or len(row) != 5
            or type(row[4]) is not int
            or row[4] not in (0, 1)
            or not all(
                isinstance(value, int | float) and isfinite(value) for value in row[:3]
            )
            or (
                row[3] is not None
                and (not isinstance(row[3], int | float) or not isfinite(row[3]))
            )
            for row in rows
        ):
            return None
    return raw


def _tagged_rows(rows, sources):
    if (
        not isinstance(sources, list)
        or not all(isinstance(source, str) and source.strip() for source in sources)
        or len({source.strip().casefold() for source in sources}) != len(sources)
    ):
        sources = []
    tagged = []
    for candidates in rows:
        values = []
        for row in candidates:
            source = row[4] if len(row) > 4 else None
            source_id = (
                source if type(source) is int and 0 <= source < len(sources) else -1
            )
            x, y, score = map(float, row[:3])
            if isfinite(x) and isfinite(y) and isfinite(score):
                values.append((x, y, score, source_id))
        tagged.append(np.asarray(values, dtype=float).reshape(-1, 4))
    return tagged


def _static_filtered(times, rows, height):
    """Filter each declared detector's fixed responses independently."""
    marked = [np.zeros(len(frame), dtype=bool) for frame in rows]
    sources = {int(source) for frame in rows for source in np.unique(frame[:, 3])}
    for source in sorted(sources):
        indices = [np.flatnonzero(frame[:, 3] == source) for frame in rows]
        detector_rows = [
            frame[slots, :3] for frame, slots in zip(rows, indices, strict=True)
        ]
        fixed = fixed_response_rows(
            times, detector_rows, height, radius=0.004, max_gap_s=45.0
        )
        for slots, marks, mask in zip(indices, marked, fixed, strict=True):
            marks[slots[mask]] = True
    return [frame[~mask, :3] for frame, mask in zip(rows, marked, strict=True)]


def _hold_spans(frames, events, chains):
    spans = []

    def add(start, end, anchor):
        if start < end:
            spans.append({"start": start, "end": end, "anchor": anchor})

    def after_update(frame):
        index = int(np.searchsorted(frames, frame, side="right"))
        return int(frames[index] if index < len(frames) else frames[-1] + 1)

    for event in events:
        add(
            event["departure_frame"] + 1,
            event["guarded_until_exclusive"],
            event["held_source_xy"],
        )
    for decision in chains:
        if "held_until" not in decision:
            continue
        end = after_update(decision["held_until"])
        add(decision["start"] + 1, end, decision["anchor_xy"])
        if through := decision.get("crowd_fallback_through"):
            add(end, after_update(through), None)
    return sorted(spans, key=lambda span: span["start"])


def write_recovery(
    path,
    *,
    art,
    frames,
    by_frame,
    selected,
    polygon,
    trajectory_path,
    polygon_path,
    n_frames,
):
    """Build optional service camera hints using actual selector observations."""
    width, height, fps = int(art["src_w"]), int(art["src_h"]), float(art["fps"])
    if width <= 0 or height <= 0 or not isfinite(fps) or fps <= 0:
        raise ValueError(
            "camera recovery requires valid source dimensions and frame rate"
        )
    if frames[0] < 0 or frames[-1] >= n_frames:
        raise ValueError(
            "camera recovery candidates fall outside the source frame range"
        )
    frames = np.asarray(frames, dtype=np.int64)
    times = frames / fps
    polygon = np.asarray(polygon, dtype=np.float32)
    positions = np.full((len(frames), 2), np.nan)
    for index, xy in selected.items():
        positions[index] = xy
    confidence = np.all(np.isfinite(positions), axis=1).astype(float)
    image_size = (width, height)
    raw = attested_raw_frames(art)
    if raw is None:
        tagged = _tagged_rows([by_frame[int(frame)] for frame in frames], None)
    else:
        tagged = _tagged_rows(
            [raw[key] for key in sorted(raw, key=int)], art["candidate_sources"]
        )
    filtered = _static_filtered(times, tagged, height)
    guarded, guarded_conf, events = guard_transfers(
        times, filtered, positions, confidence, image_size, frames, polygon
    )
    geometry = build_field_geometry(polygon, image_size=image_size)
    evidence = FlightEvidence(frames, times, tagged, image_size)
    _, _, chains = guard_chained_transfers(
        frames,
        positions,
        confidence,
        evidence,
        polygon,
        geometry,
        guarded,
        guarded_conf,
    )
    payload = {
        "schema": _SCHEMA,
        "trajectory_sha256": sha256(Path(trajectory_path).read_bytes()).hexdigest(),
        "polygon_sha256": sha256(Path(polygon_path).read_bytes()).hexdigest(),
        "source_size": [width, height],
        "fps": fps,
        "n_frames": n_frames,
        "spans": _hold_spans(frames, events, chains),
        "evidence": {"held_transfers": events, "chained_transfers": chains},
    }
    write_json(str(path), payload)


def apply_recovery(path, trajectory, *, trajectory_path, polygon_path, image_size, fps):
    """Validate the sidecar binding and apply hints to the planner's input."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if (
        not isinstance(payload, dict)
        or payload.get("schema") != _SCHEMA
        or payload.get("trajectory_sha256")
        != sha256(Path(trajectory_path).read_bytes()).hexdigest()
        or not polygon_path
        or payload.get("polygon_sha256")
        != sha256(Path(polygon_path).read_bytes()).hexdigest()
        or payload.get("source_size") != list(image_size)
        or payload.get("n_frames") != len(trajectory)
        or not isinstance(payload.get("fps"), float | int)
        or not isclose(payload["fps"], fps, rel_tol=1e-6)
        or not isinstance(payload.get("spans"), list)
    ):
        raise ValueError(
            "camera recovery hints do not match the trajectory, field, or source clock"
        )
    held = set()
    previous_end = 0
    for span in payload["spans"]:
        start, end, anchor = span["start"], span["end"], span["anchor"]
        if (
            type(start) is not int
            or type(end) is not int
            or not previous_end <= start < end <= len(trajectory)
        ):
            raise ValueError(
                "camera recovery contains overlapping or out-of-range holds"
            )
        if anchor is not None:
            if (
                not isinstance(anchor, list)
                or len(anchor) != 2
                or not all(
                    isinstance(value, float | int) and isfinite(value)
                    for value in anchor
                )
            ):
                raise ValueError("camera recovery contains an invalid hold anchor")
            held.update(range(start, end))
            anchor = (float(anchor[0]), float(anchor[1]))
        trajectory[start:end] = [anchor] * (end - start)
        previous_end = end
    return held
