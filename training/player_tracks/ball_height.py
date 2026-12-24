"""How high the ball went, from one fixed panorama camera and gravity.

A ball in the air lands on the same pixel as a ball on the ground farther away. Between
touches a ball in flight falls at 9.81 m/s^2, so one flight has six unknowns (start
position and velocity). Those are fitted by projecting the path through the fitted camera
and comparing it with where the ball was seen; gravity fixes the vertical scale. A second
model, a ball rolling on the ground, is fitted to the same sightings, and a flight is
``lofted`` only where gravity explains them clearly better.

Positions here are true metres: the camera's metres are stretched to the field's known
length. World axes are the camera's (x along the near touchline, y away from the camera)
plus z up.

Observations are the archived ``candidates/2`` ball candidates (every 4th frame) with
their video time stamps. Frame numbers are global.

    python -m training.player_tracks.ball_height run --candidates detections.json \
        --camera camera.json --game game.json --play 3385:38398 44912:79689 \
        --output height/
    python -m training.player_tracks.ball_height strips --flights height/flights.json \
        --game game.json --videos source/ --output height/
"""

import argparse
import hashlib
import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import repeat
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from training.player_tracks.ball_sources import code_commit
from training.player_tracks.camera import FieldCamera
from training.player_tracks.flights import fixed_spots
from training.player_tracks.observations import Observations

SCHEMA = "ball_flights/1"
GRAVITY = 9.81
BALL_DIAMETER_M = 0.22
RADIUS = BALL_DIAMETER_M / 2
TICKS = 90000  # video time base of the candidates file


@dataclass(frozen=True)
class Rules:
    field_length_m: float = 85.0
    drag: float = 0.013  # 1/m: deceleration is drag * speed^2
    score: float = 0.10
    chain_score: float = 0.20  # mean over a chain
    first_step_px: tuple = (15.0, 400.0)  # per sample
    gate_px: float = 12.0
    gate_share: float = 0.20  # of the step
    sightings: int = 5  # six unknowns need at least five points
    travel_px: float = 80.0
    rms_px: float = 5.0
    lofted_height_m: float = 0.6  # ball centre above its resting height
    lofted_gain: float = 1.5  # ground rms / air rms
    lofted_gain_px: float = 1.0  # and at least this much worse
    top_speed: float = 40.0  # m/s
    bounce_gap_s: float = 0.65
    bounce_px: float = 30.0
    margin_m: float = 10.0  # a flight starting farther off the field is not the ball


class Projector:
    def __init__(self, camera: FieldCamera, field_length_m):
        self.camera = camera
        self.scale = field_length_m / camera.length_m
        x, y, z = camera.position
        self.centre = np.array([x, y, z]) * self.scale
        self.length = camera.length_m * self.scale
        self.width = camera.width_m * self.scale

    def project(self, points):
        points = np.atleast_2d(points) / self.scale
        return self.camera.world_to_image(points[:, :2], points[:, 2])

    def directions(self, pixels):
        """Unit ray of each pixel as (x, y, z up)."""
        rays = self.camera._rays(pixels)
        return np.c_[rays[:, 0], rays[:, 2], -rays[:, 1]]

    def ground(self, pixels, height=RADIUS):
        """Where each ray meets the plane ``height``; NaN if it never does."""
        d = self.directions(pixels)
        with np.errstate(divide="ignore", invalid="ignore"):
            reach = np.where(
                d[:, 2] < -1e-4, (height - self.centre[2]) / d[:, 2], np.nan
            )
        return (self.centre + reach[:, None] * d)[:, :2]

    def diameter_px(self, points):
        distance = np.linalg.norm(np.atleast_2d(points) - self.centre, axis=1)
        return self.camera.focal * BALL_DIAMETER_M / distance


def simulate(start, velocity, times, drag=Rules.drag, step=0.1):
    """Positions at ascending ``times`` (seconds after the start), gravity and drag."""
    x, y, z = map(float, start)
    u, v, w = map(float, velocity)
    now, out = 0.0, []
    for when in times:
        while when - now > 1e-9:
            h = min(step, when - now)
            k = drag * math.sqrt(u * u + v * v + w * w)
            mu, mv, mw = (
                u - k * u * h / 2,
                v - k * v * h / 2,
                w - (GRAVITY + k * w) * h / 2,
            )
            k = drag * math.sqrt(mu * mu + mv * mv + mw * mw)
            x, y, z = x + mu * h, y + mv * h, z + mw * h
            u, v, w = u - k * mu * h, v - k * mv * h, w - (GRAVITY + k * mw) * h
            now += h
        out.append((x, y, z))
    return np.array(out)


def roll(params, times):
    """A ball on the ground: a straight line, slowing evenly until it stops."""
    x, y, vx, vy, slowing = params
    speed = math.hypot(vx, vy)
    t = np.asarray(times, float)
    if slowing > 1e-6:
        t = np.minimum(t, speed / slowing)
    run = speed * t - slowing * t**2 / 2
    heading = np.array([vx, vy]) / max(speed, 1e-9)
    return np.c_[np.array([x, y]) + run[:, None] * heading, np.full(len(t), RADIUS)]


@dataclass(frozen=True)
class Fit:
    params: np.ndarray
    rms: float  # pixels
    cost: float
    covariance: np.ndarray


def _rms(found, seen):
    return float(np.sqrt(np.mean(np.sum((found - seen) ** 2, axis=1))))


def _solve(residual, starts, low, high):
    best = None
    for start in starts:
        start = np.clip(np.nan_to_num(start), low + 1e-6, high - 1e-6)
        found = least_squares(
            residual,
            start,
            bounds=(low, high),
            loss="soft_l1",
            f_scale=3.0,
            x_scale="jac",
            max_nfev=60,
        )
        if best is None or found.cost < best.cost:
            best = found
        if best.cost < len(best.fun) / 2:
            break
    return best


def _covariance(found, rms):
    noise = max(rms, 2.0) ** 2
    return noise * np.linalg.pinv(found.jac.T @ found.jac)


def _linear_start(proj, times, pixels):
    """Drag-free ballistic path closest to every ray: linear in start and velocity."""
    rows, values = [], []
    fall = np.array([0.0, 0.0, -GRAVITY / 2])
    for t, d in zip(times, proj.directions(pixels), strict=True):
        a = np.cross(d, [0.0, 0.0, 1.0])
        a /= np.linalg.norm(a)
        for n in (a, np.cross(d, a)):
            rows.append(np.r_[n, t * n])
            values.append(n @ (proj.centre - fall * t**2))
    return np.linalg.lstsq(np.array(rows), np.array(values), rcond=None)[0]


def _depth_starts(proj, times, pixels):
    """Paths between points at trial depths along the first and last ray."""
    ends = proj.directions(pixels[[0, -1]])
    span = times[-1] - times[0]
    for first, last in ((15, 15), (30, 30), (55, 55), (25, 50), (50, 25)):
        a = proj.centre + first * ends[0]
        b = proj.centre + last * ends[1]
        a[2], b[2] = max(a[2], RADIUS), max(b[2], RADIUS)
        velocity = (b - a) / span + np.array([0.0, 0.0, GRAVITY * span / 2])
        yield np.r_[a, velocity]


def fit_air(proj, times, pixels, rules=Rules(), ground_at=(), diameters=None):
    """Six-number ballistic fit; ``times`` start at 0.

    ``ground_at`` are times the ball is known to touch the ground (bounces).
    ``diameters`` are apparent ball sizes in pixels, NaN where unknown.
    """
    times, pixels = np.asarray(times, float), np.asarray(pixels, float)
    ground_at = np.asarray(ground_at, float)
    every = np.unique(np.r_[times, ground_at[ground_at >= 0]])
    at_seen = np.searchsorted(every, times)
    sized = None
    if diameters is not None:
        diameters = np.asarray(diameters, float)
        sized = np.isfinite(diameters)

    def path(p):
        points = simulate(p[:3], p[3:], every, rules.drag)
        anchors = []
        for t in ground_at:
            if t >= 0:
                anchors.append(points[np.searchsorted(every, t), 2])
            else:  # a bounce just before the first sighting
                anchors.append(p[2] + p[5] * t - GRAVITY * t**2 / 2)
        return points[at_seen], np.array(anchors)

    def residual(p):
        points, anchors = path(p)
        parts = [
            (proj.project(points) - pixels).ravel(),
            100 * np.maximum(0, RADIUS - points[:, 2]),
            [5 * max(0.0, np.linalg.norm(p[3:]) - rules.top_speed)],
            20 * (anchors - RADIUS),
        ]
        if sized is not None:
            expected = proj.diameter_px(points[sized])
            parts.append(10 * (expected / diameters[sized] - 1))
        return np.concatenate(parts)

    low = np.array([-30, -15, RADIUS, -45, -45, -30.0])
    high = np.array([proj.length + 30, proj.width + 40, 30, 45, 45, 30.0])
    starts = [_linear_start(proj, times, pixels), *_depth_starts(proj, times, pixels)]
    found = _solve(residual, starts, low, high)
    rms = _rms(proj.project(path(found.x)[0]), pixels)
    return Fit(found.x, rms, float(found.cost), _covariance(found, rms))


def fit_ground(proj, times, pixels, rules=Rules()):
    """Five-number rolling fit: start x, y, velocity x, y and slowing."""
    times, pixels = np.asarray(times, float), np.asarray(pixels, float)
    seen = proj.ground(pixels[[0, -1]])
    far = proj.centre[:2] + 90 * proj.directions(pixels[[0, -1]])[:, :2]
    seen = np.where(np.isfinite(seen), seen, far)

    def residual(p):
        return (proj.project(roll(p, times)) - pixels).ravel()

    low = np.array([-30, -15, -45, -45, 0.0])
    high = np.array([proj.length + 30, proj.width + 40, 45, 45, 8.0])
    velocity = (seen[1] - seen[0]) / times[-1]
    starts = [np.r_[seen[0], velocity, 0.5], np.r_[seen[0], velocity * 1.3, 3.0]]
    found = _solve(residual, starts, low, high)
    rms = _rms(proj.project(roll(found.x, times)), pixels)
    return Fit(found.x, rms, float(found.cost), _covariance(found, rms))


def top_height(params, span, drag=Rules.drag):
    return float(
        simulate(params[:3], params[3:], np.linspace(0, span, 41), drag)[:, 2].max()
    )


def landing(params, drag=Rules.drag, longest=6.0):
    """``(seconds after start, x, y)`` where the ball comes down, or None."""
    times = np.arange(0.02, longest, 0.02)
    points = simulate(params[:3], params[3:], times, drag, step=0.02)
    before = np.r_[params[2], points[:-1, 2]]
    down = np.flatnonzero((points[:, 2] <= RADIUS + 1e-3) & (points[:, 2] < before))
    if not len(down):
        return None
    i = int(down[0])
    return float(times[i]), float(points[i, 0]), float(points[i, 1])


def is_lofted(air, ground, span, rules=Rules()):
    return bool(
        top_height(air.params, span, rules.drag) - RADIUS >= rules.lofted_height_m
        and ground.rms
        >= max(rules.lofted_gain * air.rms, air.rms + rules.lofted_gain_px)
    )


def believable(proj, params, rules=Rules()):
    """A ballistic fit that did not run into the speed limit or start off the field."""
    position = params[:2]
    return bool(
        np.linalg.norm(params[3:]) < rules.top_speed - 0.5
        and (position > -rules.margin_m).all()
        and position[0] < proj.length + rules.margin_m
        and position[1] < proj.width + rules.margin_m
    )


def chains(samples, rules=Rules()):
    """Smooth moving runs of candidates.

    ``samples`` is ``[(frame, candidates N x 3)]`` at a regular stride. Each chain is a
    list of ``(sample, row)``; the longest are taken first and no candidate twice.
    """
    xy = [c[:, :2] for _, c in samples]

    def predict(chain, ahead):
        last = chain[-3:]
        s = np.array([i for i, _ in last], float)
        p = np.array([xy[i][k] for i, k in last])
        velocity = (p[-1] - p[-2]) / (s[-1] - s[-2])
        bend = np.zeros(2)
        if len(last) == 3:
            older = (p[-2] - p[-3]) / (s[-2] - s[-3])
            bend = np.clip(
                (velocity - older) / ((s[-1] - s[-3]) / 2), [-12, -10], [12, 40]
            )
        step = velocity + bend * ((s[-1] - s[-2]) / 2)
        return p[-1] + step * ahead + bend * ahead**2 / 2, np.linalg.norm(velocity)

    found = []
    for i in range(len(samples) - 1):
        if not len(xy[i]) or not len(xy[i + 1]):
            continue
        step = np.linalg.norm(xy[i + 1][None, :, :] - xy[i][:, None, :], axis=2)
        low, high = rules.first_step_px
        for a, b in zip(*np.nonzero((step >= low) & (step <= high)), strict=True):
            chain = [(i, int(a)), (i + 1, int(b))]
            while True:
                for skip in (1, 2):
                    j = chain[-1][0] + skip
                    if j >= len(samples) or not len(xy[j]):
                        continue
                    guess, speed = predict(chain, skip)
                    gap = np.linalg.norm(xy[j] - guess, axis=1)
                    # a chain of two has no bend yet, so gravity must fit the gate
                    loose = 25.0 if len(chain) == 2 else 0.0
                    if (
                        gap.min()
                        <= rules.gate_px + loose + rules.gate_share * speed * skip
                    ):
                        chain.append((j, int(gap.argmin())))
                        break
                else:
                    break
            if len(chain) < rules.sightings:
                continue
            points = np.array([xy[s][k] for s, k in chain])
            score = np.mean([samples[s][1][k, 2] for s, k in chain])
            travel = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
            if score >= rules.chain_score and travel >= rules.travel_px:
                found.append((len(chain) + 2 * score, chain))
    found.sort(key=lambda item: -item[0])
    used, kept = set(), []
    for _, chain in found:
        if used.intersection(chain):
            continue
        used.update(chain)
        kept.append(chain)
    return sorted(kept, key=lambda c: c[0])


@dataclass(frozen=True)
class Segment:
    frames: np.ndarray
    times: np.ndarray  # absolute seconds
    pixels: np.ndarray
    air: Fit
    ground: Fit

    @property
    def t(self):
        return self.times - self.times[0]


def _bend_cost(times, pixels):
    degree = 2 if len(times) > 3 else 1
    cost = 0.0
    for axis in (0, 1):
        fit = np.polyfit(times - times[0], pixels[:, axis], degree)
        cost += float(
            np.sum((np.polyval(fit, times - times[0]) - pixels[:, axis]) ** 2)
        )
    return cost


def split(proj, frames, times, pixels, rules=Rules()):
    """Cut a chain at its sharpest bend until every part is one flight or one roll."""
    count = len(frames)
    if count < rules.sightings:
        return []
    t = times - times[0]
    ground = fit_ground(proj, t, pixels, rules)
    air = fit_air(proj, t, pixels, rules)
    if min(air.rms, ground.rms) <= rules.rms_px:
        return [Segment(frames, times, pixels, air, ground)]
    short = rules.sightings
    if count < 2 * short:  # a touch at one end: drop it
        for part in (slice(1, None), slice(None, -1)):
            found = split(proj, frames[part], times[part], pixels[part], rules)
            if found:
                return found
        return []
    k = min(
        range(short, count - short + 1),
        key=lambda i: (
            _bend_cost(times[:i], pixels[:i]) + _bend_cost(times[i:], pixels[i:])
        ),
    )
    return split(proj, frames[:k], times[:k], pixels[:k], rules) + split(
        proj, frames[k:], times[k:], pixels[k:], rules
    )


def _image_curve(segment, tail):
    part = slice(-4, None) if tail else slice(None, 4)
    t, p = segment.times[part], segment.pixels[part]
    zero = t[-1] if tail else t[0]
    fits = [np.polyfit(t - zero, p[:, axis], 2) for axis in (0, 1)]

    def at(when):
        return np.array([np.polyval(f, when - zero) for f in fits])

    def speed(when):
        return np.array([np.polyval(np.polyder(f), when - zero) for f in fits])

    return at, speed


def bounce(before, after, rules=Rules()):
    """``(time, pixel)`` where the ball came down and went up again, seen in the picture."""
    gap = after.times[0] - before.times[-1]
    if not -0.01 <= gap <= rules.bounce_gap_s:
        return None
    a, a_speed = _image_curve(before, tail=True)
    b, b_speed = _image_curve(after, tail=False)
    moments = np.linspace(before.times[-1] - 0.2, after.times[0] + 0.2, 81)
    apart = [np.linalg.norm(a(t) - b(t)) for t in moments]
    i = int(np.argmin(apart))
    when = float(moments[i])
    down, up = a_speed(when), b_speed(when)
    if apart[i] > rules.bounce_px or down[1] < 60 or up[1] > -30:
        return None
    if down[0] * up[0] < 0 and min(abs(down[0]), abs(up[0])) > 60:
        return None  # turned back across the picture: a touch, not a bounce
    return when, (a(when) + b(when)) / 2


def find_segments(proj, samples, seconds, rules=Rules(), mapper=map):
    """One window's flights and rolls; ``mapper`` may spread the fits over processes."""
    frames, times, pixels = [], [], []
    for chain in chains(samples, rules):
        frames.append(np.array([samples[s][0] for s, _ in chain]))
        times.append(np.array([seconds[f] for f in frames[-1]]))
        pixels.append(np.array([samples[s][1][k, :2] for s, k in chain]))
    parts = mapper(split, repeat(proj), frames, times, pixels, repeat(rules))
    return sorted((s for part in parts for s in part), key=lambda s: s.frames[0])


def find_bounces(segments, rules=Rules()):
    """``{(index before, index after): (time, pixel)}``."""
    found, taken = {}, set()
    for i, before in enumerate(segments):
        for j in range(i + 1, min(i + 5, len(segments))):
            if j in taken:
                continue
            seen = bounce(before, segments[j], rules)
            if seen:
                found[i, j] = seen
                taken.add(j)
                break
    return found


def describe(proj, segment, bounce_times, seconds_to_frame, rules=Rules()):
    """One output record; ``bounce_times`` are absolute times this flight touched down."""
    span = float(segment.t[-1])
    lofted = is_lofted(segment.air, segment.ground, span, rules)
    fit, anchored = segment.air, False
    if lofted and bounce_times:
        held = fit_air(
            proj,
            segment.t,
            segment.pixels,
            rules,
            ground_at=[b - segment.times[0] for b in bounce_times],
        )
        if held.rms <= 1.3 * rules.rms_px:
            fit, anchored = held, True
    record = {
        "start": int(segment.frames[0]),
        "end": int(segment.frames[-1]),
        "frames": [int(f) for f in segment.frames],
        "observations": [
            [round(float(x), 1), round(float(y), 1)] for x, y in segment.pixels
        ],
        "lofted": lofted,
        "anchored_at_bounce": anchored,
        "air_rms_px": round(fit.rms, 2),
        "ground_rms_px": round(segment.ground.rms, 2),
    }
    if lofted:
        start, velocity = fit.params[:3], fit.params[3:]
        high = top_height(fit.params, span, rules.drag)
        nudge = [
            (top_height(fit.params + 0.05 * e, span, rules.drag) - high) / 0.05
            for e in np.eye(6)
        ]
        spread = float(np.sqrt(max(0.0, nudge @ fit.covariance @ nudge)))
        down = landing(fit.params, rules.drag)
        record["max_height_sd_m"] = round(spread, 2)
        record["rms_px"] = record["air_rms_px"]
    else:
        x, y, vx, vy, _ = segment.ground.params
        start, velocity = np.array([x, y, RADIUS]), np.array([vx, vy, 0.0])
        high, down = RADIUS, None
        record["max_height_sd_m"] = None
        record["rms_px"] = record["ground_rms_px"]
    record |= {
        "start_pos_m": [round(float(v), 2) for v in start],
        "start_vel_mps": [round(float(v), 2) for v in velocity],
        "max_height_m": round(float(high), 2),
        "start_speed_kmh": round(float(np.linalg.norm(velocity)) * 3.6, 1),
        "landing": None
        if down is None
        else {
            "frame": seconds_to_frame(segment.times[0] + down[0]),
            "seconds_after_start": round(down[0], 2),
            "x_m": round(down[1], 2),
            "y_m": round(down[2], 2),
        },
    }
    return record


def _spread(values, digits=2):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"n": 0}
    marks = np.percentile(values, [10, 25, 50, 75, 90, 99, 100])
    names = ("p10", "p25", "p50", "p75", "p90", "p99", "max")
    return {"n": len(values)} | {
        k: round(float(v), digits) for k, v in zip(names, marks, strict=True)
    }


def _share(part, whole):
    return round(part / whole, 3) if whole else None


def bounce_check(proj, segments, bounces, lofted, frame_s):
    """Predict each landing from the flight alone and compare with the seen bounce."""
    metres, frames, pixels, heights, passed, none = [], [], [], [], 0, 0
    total = 0
    for (i, _), (when, pixel) in bounces.items():
        if not lofted[i]:
            continue
        seen = proj.ground(pixel)[0]
        if not np.isfinite(seen).all():
            continue
        total += 1
        air = segments[i].air.params
        since = max(0.0, when - segments[i].times[0])
        heights.append(simulate(air[:3], air[3:], [since])[0, 2] - RADIUS)
        down = landing(air)
        if down is None:
            none += 1
            continue
        far = float(np.hypot(down[1] - seen[0], down[2] - seen[1]))
        late = (segments[i].times[0] + down[0] - when) / frame_s
        metres.append(far)
        frames.append(abs(late))
        there = proj.project([down[1], down[2], RADIUS])[0]
        pixels.append(float(np.linalg.norm(there - pixel)))
        passed += int(far <= 1.0 and abs(late) <= 2)
    return {
        "rule": "landing within 1 m and 2 frames of the bounce seen in the picture",
        "flights": total,
        "no_landing": none,
        "passed": passed,
        "pass_rate": _share(passed, total),
        "within_1m": _share(sum(m <= 1 for m in metres), total),
        "within_2_frames": _share(sum(f <= 2 for f in frames), total),
        "error_m": _spread(metres),
        "error_frames": _spread(frames),
        "error_px": _spread(pixels, 1),
        "height_at_seen_bounce_m": _spread(np.abs(heights)),
    }


def out_of_field_check(proj, segments, lofted, play, margin=1.0):
    """Sightings that would lie past the far touchline must be fitted as airborne."""
    inside_after = []
    for segment in segments:
        ground = proj.ground(segment.pixels)
        inside = (
            (ground[:, 0] > 0)
            & (ground[:, 0] < proj.length)
            & (ground[:, 1] > 0)
            & (ground[:, 1] < proj.width)
        )
        inside_after.append(inside)
    counts = {"any_sighting_beyond": [0, 0], "left_and_play_continued": [0, 0]}
    for i, segment in enumerate(segments):
        ground = proj.ground(segment.pixels)
        beyond = ~np.isfinite(ground[:, 1]) | (ground[:, 1] > proj.width + margin)
        if not beyond.any() or not any(a <= segment.frames[0] <= b for a, b in play):
            continue
        counts["any_sighting_beyond"][0] += 1
        counts["any_sighting_beyond"][1] += bool(lofted[i])
        # started on the field, and the ball is back on it within 5 s
        back = any(
            0 < other.times[0] - segment.times[-1] <= 5 and inside_after[j].any()
            for j, other in enumerate(segments)
        )
        if inside_after[i][0] and back:
            counts["left_and_play_continued"][0] += 1
            counts["left_and_play_continued"][1] += bool(lofted[i])
    return {
        name: {"flights": n, "fitted_airborne": k, "pass_rate": _share(k, n)}
        for name, (n, k) in counts.items()
    }


def holdout_check(proj, segments, lofted, rules=Rules()):
    """Fit without the last two sightings and predict them: air against ground."""
    air_error, ground_error = [], []
    for i, segment in enumerate(segments):
        if not lofted[i] or len(segment.frames) < rules.sightings + 2:
            continue
        t, p = segment.t, segment.pixels
        air = fit_air(proj, t[:-2], p[:-2], rules)
        ground = fit_ground(proj, t[:-2], p[:-2], rules)
        a = proj.project(simulate(air.params[:3], air.params[3:], t, rules.drag))
        g = proj.project(roll(ground.params, t))
        air_error.append(np.linalg.norm(a[-2:] - p[-2:], axis=1).mean())
        ground_error.append(np.linalg.norm(g[-2:] - p[-2:], axis=1).mean())
    wins = int(np.sum(np.array(air_error) < np.array(ground_error)))
    return {
        "lofted_flights": len(air_error),
        "air_predicts_better": wins,
        "share": _share(wins, len(air_error)),
        "air_error_px": _spread(air_error),
        "ground_error_px": _spread(ground_error),
    }


def load_samples(candidates, camera, play, rules=Rules()):
    """``(samples per window, {frame: seconds})`` from a candidates/2 file."""
    obs = Observations.load(candidates)
    with open(candidates, encoding="utf-8") as file:
        stamps = json.load(file)["people_pts"]
    known = np.array(sorted(map(int, stamps)))
    ticks = np.array([stamps[str(f)] for f in known], float) / TICKS
    seconds = {int(f): float(s) for f, s in zip(known, ticks, strict=True)}
    windows = []
    for first, last in play:
        drop = fixed_spots(obs, first, last + 1) | (obs.balls[:, 2] < rules.score)
        lo, hi = np.searchsorted(obs.frames, [first, last + 1])
        samples = []
        for i in range(lo, hi):
            a, b = obs.ball_start[i], obs.ball_start[i + 1]
            samples.append((int(obs.frames[i]), obs.balls[a:b][~drop[a:b]]))
        windows.append(samples)
    return windows, seconds


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _plain(value):
    """A numpy number or flag as the Python one JSON can write."""
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"cannot write {type(value).__name__} as JSON")


def run(args):
    rules = Rules(field_length_m=args.field_length)
    camera = FieldCamera.load(args.camera)
    proj = Projector(camera, rules.field_length_m)
    play = [tuple(int(v) for v in w.split(":")) for w in args.play]
    commit = code_commit()  # as the run starts: the checkout may move while it works
    windows, seconds = load_samples(args.candidates, camera, play, rules)
    frames = np.array(sorted(seconds))
    stamps = np.array([seconds[f] for f in frames])
    frame_s = float(np.median(np.diff(stamps) / np.diff(frames)))

    def to_frame(when):
        return int(round(float(np.interp(when, stamps, frames))))

    segments = []
    with ProcessPoolExecutor(args.workers) as pool:
        for samples in windows:
            segments += find_segments(proj, samples, seconds, rules, pool.map)
    print(f"{len(segments)} flights and rolls", flush=True)
    lofted = [is_lofted(s.air, s.ground, float(s.t[-1]), rules) for s in segments]
    keep = [
        not up or believable(proj, s.air.params, rules)
        for s, up in zip(segments, lofted, strict=True)
    ]
    rejected = keep.count(False)
    segments = [s for s, k in zip(segments, keep, strict=True) if k]
    lofted = [up for up, k in zip(lofted, keep, strict=True) if k]
    bounces = find_bounces(segments, rules)
    touched = {}
    for (i, j), (when, _) in bounces.items():
        touched.setdefault(i, []).append(when)
        touched.setdefault(j, []).append(when)
    records = [
        describe(proj, s, touched.get(i, []), to_frame, rules)
        for i, s in enumerate(segments)
    ]
    for number, record in enumerate(records):
        record["id"] = number

    air = [r for r in records if r["lofted"]]
    heights = [r["max_height_m"] for r in air]
    speeds = [r["start_speed_kmh"] for r in air]
    checks = {
        "size_cross_check": {
            "run": False,
            "reason": "no ball size that tracks the ball: the per-frame box file is a"
            " view window of 55-135 px, and candidate blob size correlates 0.17 with"
            " the size expected on the ground at human-labelled balls",
        },
        "bounce": bounce_check(proj, segments, bounces, lofted, frame_s),
        "out_of_field": out_of_field_check(proj, segments, lofted, play),
        "holdout": holdout_check(proj, segments, lofted, rules),
        "plausibility": {
            "lofted_max_height_m": _spread(heights),
            "lofted_start_speed_kmh": _spread(speeds, 1),
            "lofted_height_sd_m": _spread([r["max_height_sd_m"] for r in air]),
            "ground_start_speed_kmh": _spread(
                [r["start_speed_kmh"] for r in records if not r["lofted"]], 1
            ),
            "height_under_15m": _share(sum(h < 15 for h in heights), len(heights)),
            "speed_30_to_110_kmh": _share(
                sum(30 <= s <= 110 for s in speeds), len(speeds)
            ),
            "speed_over_110_kmh": _share(sum(s > 110 for s in speeds), len(speeds)),
            "height_well_determined": _share(
                sum(
                    r["max_height_sd_m"] < max(0.5, 0.3 * r["max_height_m"])
                    for r in air
                ),
                len(air),
            ),
        },
    }
    provenance = {
        "git_commit": commit,
        "inputs": {
            str(p): _sha256(p) for p in (args.candidates, args.camera, args.game)
        },
        "play": args.play,
        "rules": rules.__dict__ | {"first_step_px": list(rules.first_step_px)},
        "metre_scale": proj.scale,
        "seconds_per_frame": frame_s,
    }
    summary = {
        "flights": len(records),
        "lofted": len(air),
        "ground": len(records) - len(air),
        "bounces_seen": len(bounces),
        "rejected_at_bounds": rejected,
        "anchored": sum(r["anchored_at_bounce"] for r in records),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "flights.json").write_text(
        json.dumps(
            {"schema": SCHEMA, "provenance": provenance, "flights": records},
            default=_plain,
        ),
        encoding="utf-8",
    )
    (args.output / "stage28-selfcheck.json").write_text(
        json.dumps(
            {"provenance": provenance, "summary": summary, "checks": checks},
            indent=1,
            default=_plain,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"summary": summary, "checks": checks}, indent=1, default=_plain))


def _decode(game, videos, wanted):
    """``{(flight, frame): crop}``, frames counted in presentation order per segment.

    ``wanted`` is ``{global frame: [(flight, (left, top, right, bottom))]}``. A decoded
    frame is 50 MB, so only the crops are kept. A box past the picture edge is padded
    with black.
    """
    import av  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    from video_grouper.utils.video_rotation import refuse_rotated  # noqa: PLC0415

    found = {}
    for segment in game["segments"]:
        first = segment["global_offset"]
        mine = sorted(
            f - first for f in wanted if first <= f < first + segment["frames"]
        )
        if not mine:
            continue
        path = Path(videos) / f"{segment['seg']}.mp4"
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            stamps = sorted(p.pts for p in container.demux(stream) if p.pts is not None)
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            stream.thread_count = 4  # every thread holds frames of its own
            decoder, last = None, 0
            for n in mine:
                if decoder is None or n - last > 60:
                    container.seek(stamps[n], stream=stream)
                    decoder = container.decode(stream)
                for frame in decoder:
                    if frame.pts >= stamps[n]:
                        refuse_rotated(frame, path)
                        image = Image.fromarray(frame.to_ndarray(format="rgb24"))
                        for flight, box in wanted[first + n]:
                            found[flight, first + n] = image.crop(box).copy()
                        last = n
                        break
    return found


def view(record):
    """``(frames, ball spots, crop boxes, view name)`` of a flight's eight tiles."""
    frames = np.linspace(record["start"], record["end"], 8).round().astype(int)
    seen = np.array(record["observations"])
    spots = np.c_[
        [np.interp(frames, record["frames"], seen[:, axis]) for axis in (0, 1)]
    ].T
    low, high = seen.min(axis=0), seen.max(axis=0)
    side = float(max(high - low)) + 240
    fixed = side <= 700
    side = max(side, 400) if fixed else 400
    boxes = []
    for spot in spots:
        if fixed:
            left, top = (low + high) / 2 - side / 2
        else:
            left, top = spot - (side / 2, side * 0.45)
        left, top = int(left), int(top)
        boxes.append((left, top, left + int(side), top + int(side)))
    return [int(f) for f in frames], spots, boxes, "fixed" if fixed else "follow"


def strip(record, crops):
    """4 x 2 tiles of eight frames; ticks beside the observed ball, no fitted answer."""
    from PIL import Image, ImageDraw  # noqa: PLC0415

    frames, spots, boxes, _ = view(record)
    sheet = Image.new("RGB", (1200, 600))
    for i, (frame, spot, box) in enumerate(zip(frames, spots, boxes, strict=True)):
        side = box[2] - box[0]
        tile = crops[record["id"], frame].resize((300, 300), Image.LANCZOS)
        draw = ImageDraw.Draw(tile)
        x, y = (spot - box[:2]) * 300 / side
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            draw.line(
                [(x + 10 * dx, y + 10 * dy), (x + 18 * dx, y + 18 * dy)],
                fill=(255, 0, 255),
            )
        label = f"{i + 1}  +{(frame - record['start']) / 20:.2f}s"
        draw.text((4, 4), label, fill=(255, 255, 0))
        draw.rectangle([0, 0, 299, 299], outline=(40, 40, 40))
        sheet.paste(tile, ((i % 4) * 300, (i // 4) * 300))
    return sheet


def strips(args):
    records = json.loads(args.flights.read_text(encoding="utf-8"))["flights"]
    game = json.loads(args.game.read_text(encoding="utf-8"))
    rng = np.random.default_rng(args.seed)
    chosen = []
    for lofted in (True, False):
        pool = [r for r in records if r["lofted"] is lofted]
        size = min(args.count // 2, len(pool))
        chosen += [pool[i] for i in rng.choice(len(pool), size, replace=False)]
    chosen = [chosen[i] for i in rng.permutation(len(chosen))]
    wanted = {}
    for record in chosen:
        frames, _, boxes, _ = view(record)
        for frame, box in zip(frames, boxes, strict=True):
            wanted.setdefault(frame, []).append((record["id"], box))
    crops = _decode(game, args.videos, wanted)
    folder = args.output / "strips"
    folder.mkdir(parents=True, exist_ok=True)
    items, key = [], []
    for number, record in enumerate(chosen):
        name = f"item{number:03d}"
        frames, _, _, kind = view(record)
        strip(record, crops).save(folder / f"{name}.jpg", quality=92)
        items.append(
            {"id": name, "strip": f"{name}.jpg", "frames": frames, "view": kind}
        )
        key.append(
            {"id": name, "flight": record["id"]}
            | {k: record[k] for k in ("lofted", "max_height_m", "max_height_sd_m")}
        )
    for path, rows in (
        (folder / "items.jsonl", items),
        (args.output / "strips-key.jsonl", key),
    ):
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(items)} strips in {folder}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    fitting = commands.add_parser("run")
    fitting.add_argument("--candidates", type=Path, required=True)
    fitting.add_argument("--camera", type=Path, required=True)
    fitting.add_argument("--play", nargs="+", required=True, help="first:last")
    fitting.add_argument("--field-length", type=float, default=Rules.field_length_m)
    fitting.add_argument("--workers", type=int, default=8)
    review = commands.add_parser("strips")
    review.add_argument("--flights", type=Path, required=True)
    review.add_argument("--videos", type=Path, required=True)
    review.add_argument("--count", type=int, default=60)
    review.add_argument("--seed", type=int, default=28)
    for command in (fitting, review):
        command.add_argument("--game", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    (run if args.command == "run" else strips)(args)


if __name__ == "__main__":
    main()
