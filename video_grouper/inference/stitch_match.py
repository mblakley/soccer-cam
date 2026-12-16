"""Native foreground echo matcher from the held-out recorded-stitch study (5f54a02e)."""

from collections import defaultdict
from dataclasses import dataclass

import cv2
import numpy as np

PATCH_RADIUS = 5
MIN_DX, MAX_DX = 7, 32
MAX_DY = 13
SEAM_RADIUS = 58
MAX_ECHO_MIDPOINT_DISTANCE = 32.0
BAND_HEIGHT = 180
MIN_PEAK_SEPARATION = 0.055
MAX_DOMAIN_DISAGREEMENT = 1.75
MAX_MATCHES_PER_SAMPLE_BAND = 5
MAX_MATCHES_PER_WINDOW_BAND = 14
MAX_STATIC_CHECKS_PER_BAND = 4


@dataclass(frozen=True)
class _Match:
    sample_id: str
    window_id: str
    xy: tuple[float, float]
    delta: tuple[float, float]
    confidence: float
    visual_signature: np.ndarray
    changing: bool


@dataclass(frozen=True)
class _Reference:
    window_id: str
    time_s: float
    origin: tuple[int, int]
    gray: np.ndarray


def _reference_windows(samples, frames):
    grouped = defaultdict(list)
    for sample, frame in zip(samples, frames, strict=True):
        grouped[sample.get("window_id", sample["id"])].append((sample, frame))
    representatives = []
    for key, entries in grouped.items():
        entries.sort(key=lambda item: float(item[0]["time_s"]))
        sample, image = entries[len(entries) // 2]
        representatives.append((float(sample["time_s"]), key, sample, image))
    representatives.sort(key=lambda item: item[0])
    count = min(20, len(representatives))
    chosen = np.linspace(0, len(representatives) - 1, count, dtype=int)
    return [
        _Reference(
            key,
            time_s,
            tuple(int(v) for v in sample["origin_xy"]),
            cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),
        )
        for time_s, key, sample, image in (representatives[index] for index in chosen)
    ]


def _changing_appearance(gray, x, y, native_xy, references, window_id, time_s):
    """Find this patch in other windows without requiring the echo to match."""
    r = 7
    template = gray[y - r : y + r + 1, x - r : x + r + 1]
    if template.shape != (2 * r + 1, 2 * r + 1):
        return False
    static = observations = foreground = 0
    for ref in references:
        if ref.window_id == window_id or abs(ref.time_s - time_s) < 0.55:
            continue
        u, v = native_xy[0] - ref.origin[0], native_xy[1] - ref.origin[1]
        h, w = ref.gray.shape
        if not (r + 5 <= u < w - r - 5 and r + 13 <= v < h - r - 13):
            continue
        search = ref.gray[v - r - 13 : v + r + 14, u - r - 5 : u + r + 6]
        scores = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
        _, score, _, (j, i) = cv2.minMaxLoc(scores)
        patch = search[i : i + 2 * r + 1, j : j + 2 * r + 1]
        difference = cv2.absdiff(patch, template)
        median = float(np.median(difference))
        if score >= 0.70 and median <= 11:
            static += 1
        if median >= 15 and np.count_nonzero(difference > 20) >= 48:
            foreground += 1
        observations += 1
        if static >= 2:
            return False
    return (
        foreground >= max(1, min(2, observations)) and foreground >= observations * 0.50
    )


def _second_peak(scores, i, j):
    separate = scores.copy()
    separate[max(0, i - 2) : i + 3, max(0, j - 2) : j + 3] = -1
    return float(np.max(separate))


def _vertex(scores, index):
    if index == 0 or index == len(scores) - 1:
        return 0.0
    low, high, upper = scores[index - 1 : index + 2]
    curvature = 2 * high - low - upper
    return (
        float(np.clip((upper - low) / (2 * curvature), -0.5, 0.5))
        if curvature > 1e-6
        else 0.0
    )


def _search(image, x, y, horizontal_lo, horizontal_hi):
    r = PATCH_RADIUS
    span = image[
        y - MAX_DY - r : y + MAX_DY + r + 1,
        x + horizontal_lo - r : x + horizontal_hi + r + 1,
    ]
    template = image[y - r : y + r + 1, x - r : x + r + 1]
    scores = cv2.matchTemplate(span, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, (j, i) = cv2.minMaxLoc(scores)
    difference = score - _second_peak(scores, i, j)
    dx = horizontal_lo + j + _vertex(scores[i], j)
    dy = i - MAX_DY + _vertex(scores[:, j], i)
    return dx, dy, float(score), difference


def _corners(gray, left, right):
    r = PATCH_RADIUS
    margin_y = MAX_DY + r
    for start in range(0, gray.shape[0], BAND_HEIGHT):
        lo, hi = max(start, margin_y), min(start + BAND_HEIGHT, len(gray) - margin_y)
        if hi - lo < 1:
            continue
        mask = np.zeros((hi - lo + 4, gray.shape[1]), dtype=np.uint8)
        mask[2:-2, left:right] = 255
        points = cv2.goodFeaturesToTrack(
            gray[lo - 2 : hi + 2],
            maxCorners=34,
            qualityLevel=0.015,
            minDistance=8,
            mask=mask,
            blockSize=5,
            useHarrisDetector=False,
        )
        if points is not None:
            for x, y in points.reshape(-1, 2):
                yield int(x), int(y) + lo - 2


def _measure_frame(sample, frame, seam_x, references):
    x0, y0 = (int(v) for v in sample["origin_xy"])
    seam = float(seam_x) - x0
    r = PATCH_RADIUS
    left = max(MAX_DX + r + 1, int(np.floor(seam - SEAM_RADIUS)))
    right = min(frame.shape[1] - MAX_DX - r, int(np.ceil(seam + SEAM_RADIUS - MIN_DX)))
    if right - left < 2 or frame.shape[0] <= 2 * (MAX_DY + r):
        return []

    # Discard columns that the matcher cannot sample. This keeps conversion and
    # both convolutions seam-local even when a caller hands us a full-width ROI.
    cut_left = left - MAX_DX - r - 1
    cut_right = right + MAX_DX + r
    frame = frame[:, cut_left:cut_right]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    bgr = frame.astype(np.float32)
    detail = cv2.GaussianBlur(bgr, (0, 0), 0.7) - cv2.GaussianBlur(bgr, (0, 0), 2.4)
    candidates = []
    for x, y in _corners(gray, left - cut_left, right - cut_left):
        native_xy = x + x0 + cut_left, y + y0
        foreground = sample.get("foreground_box")
        if foreground is not None and not _inside(native_xy, foreground):
            continue
        ahead_gray = _search(gray, x, y, MIN_DX, MAX_DX)
        if ahead_gray[2] < 0.64 or ahead_gray[3] < MIN_PEAK_SEPARATION:
            continue
        if (
            abs(x + x0 + cut_left + ahead_gray[0] / 2 - seam_x)
            > MAX_ECHO_MIDPOINT_DISTANCE
        ):
            continue
        ahead_detail = _search(detail, x, y, MIN_DX, MAX_DX)
        if ahead_detail[2] < 0.60 or ahead_detail[3] < MIN_PEAK_SEPARATION:
            continue
        gdx, gdy = ahead_gray[:2]
        ddx, ddy = ahead_detail[:2]
        if np.hypot(gdx - ddx, gdy - ddy) > MAX_DOMAIN_DISAGREEMENT:
            continue
        dx, dy = (gdx + ddx) / 2, (gdy + ddy) / 2
        if not MIN_DX + 0.25 < dx < MAX_DX - 0.25 or abs(dy) >= MAX_DY - 0.5:
            continue
        if foreground is not None and not _inside(
            (native_xy[0] + dx, native_xy[1] + dy), foreground
        ):
            continue
        right_x, right_y = x + round(dx), y + round(dy)
        if (
            right_x + r + 1 > len(gray[0])
            or right_x - MAX_DX - r < 0
            or not MAX_DY + r <= right_y < len(gray) - MAX_DY - r
        ):
            continue
        back = _search(detail, right_x, right_y, -MAX_DX, -MIN_DX)
        if (
            back[2] < 0.57
            or back[3] < 0.035
            or np.hypot(right_x + back[0] - x, right_y + back[1] - y) > 1.7
        ):
            continue
        # A repeating grass/paint stripe often has strong vertical or
        # horizontal correlation with no identifiable feature on the other axis.
        left_detail = detail[y - r : y + r + 1, x - r : x + r + 1]
        energy_x = float(np.mean(np.diff(left_detail, axis=1) ** 2))
        energy_y = float(np.mean(np.diff(left_detail, axis=0) ** 2))
        if min(energy_x, energy_y) < 2.0 or min(energy_x, energy_y) < 0.10 * max(
            energy_x, energy_y
        ):
            continue
        signature = cv2.resize(
            left_detail, (7, 7), interpolation=cv2.INTER_AREA
        ).ravel()
        signature -= np.mean(signature)
        signature /= max(float(np.linalg.norm(signature)), 1e-6)
        confidence = min(ahead_gray[2], ahead_detail[2], back[2])
        window_id = sample.get("window_id", sample["id"])
        changing = _changing_appearance(
            gray, x, y, native_xy, references, window_id, float(sample["time_s"])
        )
        candidates.append(
            _Match(
                sample["id"],
                window_id,
                native_xy,
                (dx, dy),
                confidence,
                signature,
                changing,
            )
        )
    return candidates


def _inside(point, box):
    x, y = point
    x0, y0, x1, y1 = box
    return x0 <= x < x1 and y0 <= y < y1


def _within(delta, center, dx=2.15, dy=1.75):
    return abs(delta[0] - center[0]) <= dx and abs(delta[1] - center[1]) <= dy


def _partition_repeated_appearance(matches, window_count):
    """Find the same spatial texture returning in separate time windows.

    A repeated grass blade pattern can match itself just as well as an echo
    does, so a repeated texture does not count as multiple moving witnesses.
    """
    by_cell = defaultdict(list)
    tracks = []
    for match in sorted(matches, key=lambda item: item.confidence, reverse=True):
        col, row = int(match.xy[0] // 4), int(match.xy[1] // 10)
        nearby = (
            index
            for x in range(col - 1, col + 2)
            for y in range(row - 1, row + 2)
            for index in by_cell[x, y]
        )
        track = None
        best_similarity = 0.88
        for index in nearby:
            head = tracks[index][0]
            if (
                abs(match.xy[0] - head.xy[0]) > 4
                or abs(match.xy[1] - head.xy[1]) > 10
                or not _within(match.delta, head.delta)
            ):
                continue
            similarity = float(np.dot(match.visual_signature, head.visual_signature))
            if similarity > best_similarity:
                track, best_similarity = tracks[index], similarity
        if track is None:
            by_cell[col, row].append(len(tracks))
            tracks.append([match])
        else:
            track.append(match)
    repeated = []
    other = []
    min_windows = max(3, min(5, (window_count + 3) // 4))
    for track in tracks:
        static = sum(not match.changing for match in track)
        if (
            static >= len(track) - static
            or len({match.window_id for match in track}) >= min_windows
        ):
            repeated.append(track[0])
        else:
            other.extend(match for match in track if match.changing)
    return other, repeated


def _well_supported_windows(group):
    by_window = defaultdict(list)
    for match in group:
        by_window[match.window_id].append(match)
    return {
        window: matches
        for window, matches in by_window.items()
        if len({item.sample_id for item in matches}) >= 2
        or any(
            np.hypot(item.xy[0] - matches[0].xy[0], item.xy[1] - matches[0].xy[1]) >= 13
            for item in matches[1:]
        )
    }


def _spread_across_features(rows):
    points = np.array([match.xy for match in rows])
    if len(points) < 3:
        return False
    # A tiny neighborhood can be one static clump with moving highlights.
    # It provides one feature, however many adjacent frames repeat its votes.
    spread_x, spread_y = np.percentile(points, 90, axis=0) - np.percentile(
        points, 10, axis=0
    )
    return spread_x >= 12 or spread_y >= 24


def _supported(candidates, window_count):
    """Take one mode per height band, with separate foreground windows as votes."""
    by_band = defaultdict(list)
    for match in candidates:
        by_band[int(match.xy[1] // BAND_HEIGHT)].append(match)

    accepted = []
    for band in sorted(by_band):
        rows, static = _partition_repeated_appearance(by_band[band], window_count)
        if len({row.window_id for row in rows}) < 2:
            continue
        scored = []
        for x in range(MIN_DX, MAX_DX + 1):
            for y in range(-MAX_DY, MAX_DY + 1):
                group = [row for row in rows if _within(row.delta, (x, y))]
                supported = _well_supported_windows(group)
                if len(supported) >= 2 and _spread_across_features(
                    [row for matches in supported.values() for row in matches]
                ):
                    strength = sum(
                        max(row.confidence for row in matches)
                        for matches in supported.values()
                    )
                    scored.append((strength, len(supported), x, y, supported))
        if not scored:
            continue
        scored.sort(key=lambda item: item[:4], reverse=True)
        best = scored[0]
        alternative = next(
            (
                item
                for item in scored[1:]
                if not _within(item[2:4], best[2:4], dx=5, dy=4)
            ),
            None,
        )
        if alternative is not None and alternative[0] > best[0] * 0.84:
            continue
        for group in best[4].values():
            by_sample = defaultdict(list)
            for row in sorted(group, key=lambda m: m.confidence, reverse=True):
                accepted_in_sample = by_sample[row.sample_id]
                if len(accepted_in_sample) < MAX_MATCHES_PER_SAMPLE_BAND and all(
                    np.hypot(row.xy[0] - prior.xy[0], row.xy[1] - prior.xy[1]) >= 13
                    for prior in accepted_in_sample
                ):
                    accepted_in_sample.append(row)
            # Round-robin by confidence-ranked sample so a single frame does not
            # exhaust the per-window budget.
            selected = []
            for rank in range(MAX_MATCHES_PER_SAMPLE_BAND):
                selected.extend(
                    items[rank] for items in by_sample.values() if len(items) > rank
                )
            accepted.extend(
                (band, row, False) for row in selected[:MAX_MATCHES_PER_WINDOW_BAND]
            )
        accepted_static = []
        for row in sorted(static, key=lambda match: match.confidence, reverse=True):
            if _within(row.delta, best[2:4]) and all(
                np.hypot(row.xy[0] - prior.xy[0], row.xy[1] - prior.xy[1]) >= 16
                for prior in accepted_static
            ):
                accepted_static.append(row)
                if len(accepted_static) == MAX_STATIC_CHECKS_PER_BAND:
                    break
        accepted.extend((band, row, True) for row in accepted_static)
    return accepted


def _candidates(samples, frames, seam_x, background):
    """Measure every echo candidate in native ROIs, checking each sample once."""
    if len(samples) != len(frames):
        raise ValueError("Provide one native ROI for each sample")
    seen = set()
    for sample, frame in zip(samples, frames, strict=True):
        expected = (int(sample["height"]), int(sample["width"]), 3)
        if frame.shape != expected or frame.dtype != np.uint8:
            raise ValueError(f"Unexpected decoded BGR geometry for {sample['id']}")
        if sample["id"] in seen:
            raise ValueError(f"Repeated sample ID {sample['id']}")
        seen.add(sample["id"])
    references = _reference_windows(samples, frames)
    if background:
        static_samples, static_frames = zip(*background, strict=True)
        references.extend(_reference_windows(static_samples, static_frames))
    return [
        candidate
        for sample, frame in zip(samples, frames, strict=True)
        for candidate in _measure_frame(
            sample, frame, sample.get("seam_x", seam_x), references
        )
    ]


def windows_matching(samples, frames, seam_x, displacement_at, rows, *, background=()):
    """Name the crossing windows whose moving echoes repeat one displacement.

    ``displacement_at`` gives the expected (dx, dy) at a native row inside the
    half-open ``rows``. Run on seam samples and on off-seam controls, this asks
    both populations the same question.
    """
    top, bottom = rows
    matches = [
        match
        for match in _candidates(samples, frames, seam_x, background)
        if match.changing
        and top <= match.xy[1] < bottom
        and _within(match.delta, displacement_at(match.xy[1]))
    ]
    return set(_well_supported_windows(matches))


def propose(samples, frames, seam_x, *, background=()):
    """Return repeatable, source-coordinate proposals from fused native ROIs.

    A proposal labels the smaller image-column copy first. A fused image cannot
    independently certify the contributing sensor for each candidate. The caller
    owns timing, fit/holdout selection and whether a proposal may alter pixels.
    """
    candidates = _candidates(samples, frames, seam_x, background)
    source_order = {sample["id"]: index for index, sample in enumerate(samples)}
    windows = {sample.get("window_id", sample["id"]) for sample in samples}
    found = _supported(candidates, len(windows))
    found.sort(
        key=lambda item: (
            source_order[item[1].sample_id],
            item[0],
            item[1].xy[1],
            item[1].xy[0],
        )
    )
    return [
        {
            "sample_id": item.sample_id,
            "group": "automatic-static" if static else "automatic",
            "left_xy": list(item.xy),
            "right_xy": [
                round(a + b, 3) for a, b in zip(item.xy, item.delta, strict=True)
            ],
            "confidence": round(item.confidence, 3),
            **({"role": "check"} if static else {}),
        }
        for _, item, static in found
    ]
