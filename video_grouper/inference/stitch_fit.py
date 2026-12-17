"""Fit one native stitch map for a recording from independent seam crossings.

The misalignment belongs to the camera's optics for that recording, so every
crossing is evidence for the same map whenever it happened.
"""

import hashlib
import json
import math
from collections import defaultdict
from itertools import pairwise

import numpy as np

from video_grouper.inference.stitch_match import propose, windows_matching
from video_grouper.pipeline.steps.render_stitch import StitchMap, _Rejoin

# The fitted displacement must be this many times more common in held-out seam
# crossings than in the same players' windows away from the seam.
SEAM_TO_CONTROL_RATE = 3.0
MIN_MATCHING_CHECK_WINDOWS = 2


def _array(rows):
    return np.asarray([(r["y"], r["dx"], r["dy"]) for r in rows], dtype=float).reshape(
        -1, 3
    )


def _by_window(rows):
    windows = defaultdict(list)
    for row in rows:
        windows[row["window"]].append(row)
    return dict(windows)


def _weights(rows):
    groups = _by_window(rows)
    return np.asarray([1.0 / len(groups[r["window"]]) for r in rows])


def _design(y, base_y, linear):
    intercept = np.ones(len(y))
    return (
        np.column_stack((intercept, (y - base_y) / 100.0))
        if linear
        else intercept[:, None]
    )


def _estimate(train, base_y, linear):
    """Huber-weighted fit, with equal initial weight per observed crossing."""
    data = _array(train)
    design = _design(data[:, 0], base_y, linear)
    weights = _weights(train)
    robust = np.ones(len(data))
    for _ in range(6):
        weight = np.sqrt(weights * robust)[:, None]
        fit, *_ = np.linalg.lstsq(design * weight, data[:, 1:] * weight, rcond=None)
        residual = np.linalg.norm(data[:, 1:] - design @ fit, axis=1)
        robust = np.minimum(1.0, 1.75 / np.maximum(residual, 0.001))
    return fit


def _error(rows, base_y, fit):
    data = _array(rows)
    predicted = _design(data[:, 0], base_y, len(fit) == 2) @ fit
    residual = np.linalg.norm(data[:, 1:] - predicted, axis=1)
    return {
        "rmse_px": float(np.sqrt(np.average(residual**2, weights=_weights(rows)))),
        "p90_px": float(np.percentile(residual, 90)),
        "matches": len(rows),
        "windows": len(_by_window(rows)),
    }


def _choose_model(train, base_y, row_span, groups):
    # An optional per-row slope must win on fit-only crossing folds. The
    # independent check windows never select a model.
    linear = False
    if row_span >= 90:
        errors = []
        for window, review in groups.items():
            fit_rows = [r for r in train if r["window"] != window]
            if np.ptp(_array(fit_rows)[:, 0]) < 65:
                break
            errors.append(
                [
                    _error(review, base_y, _estimate(fit_rows, base_y, slope))[
                        "rmse_px"
                    ]
                    for slope in (False, True)
                ]
            )
        if len(errors) == len(groups):
            constant_error, linear_error = np.mean(errors, axis=0)
            linear = constant_error - linear_error >= 0.2
    return _estimate(train, base_y, linear), linear


def _merge_row_groups(train):
    group = []
    for row in sorted(train, key=lambda r: r["y"]):
        if group and row["y"] - group[-1]["y"] > 120:
            yield group
            group = []
        group.append(row)
    if group:
        yield group


def fit_matches(train, held_out, *, seam_x=3840.0, size=(7680, 2160)):
    """Fit one map to every supported native row and check it on held-out crossings.

    Rows carry ``window``, ``y``, ``dx`` and ``dy``. The two partitions must
    describe separate crossing episodes, even when they share a player. Row
    groups with too little independent evidence of their own neither shape the
    map nor extend it. Everything inside the map's rows that did not shape it,
    including such bands, must agree with it.
    """
    train_windows, check_windows = _by_window(train), _by_window(held_out)
    if train_windows.keys() & check_windows.keys():
        raise ValueError(
            "Fit and holdout must contain different native crossing windows"
        )
    groups = []
    fit_rows, unused_rows, check_rows = [], [], []
    for group in _merge_row_groups(train):
        data = _array(group)
        top, bottom = math.floor(data[:, 0].min()), math.ceil(data[:, 0].max()) + 1
        checks = [r for r in held_out if top <= r["y"] <= bottom - 1]
        windows, check_groups = _by_window(group), _by_window(checks)
        supported = (
            len(windows) >= 3
            and len(check_groups) >= 2
            and len(checks) >= 3
            and bottom - top >= 16
        )
        groups.append(
            {
                "native_rows": [top, bottom],
                "fit_windows": sorted(windows),
                "check_windows": sorted(check_groups),
                "supported": supported,
            }
        )
        if supported:
            fit_rows.extend(group)
            check_rows.append(checks)
        else:
            unused_rows.extend(group)
    result = {"status": "insufficient_independent_evidence", "row_groups": groups}
    if not fit_rows:
        return result
    supported_rows = [g["native_rows"] for g in groups if g["supported"]]
    top, bottom = supported_rows[0][0], supported_rows[-1][1]
    pooled = [r for r in held_out + unused_rows if top <= r["y"] <= bottom - 1]
    origin = float(np.median(_array(fit_rows)[:, 0]))
    fit, linear = _choose_model(fit_rows, origin, bottom - top, _by_window(fit_rows))
    baseline = _error(pooled, origin, np.zeros((1, 2)))["rmse_px"]
    result.update(
        status="holdout_failed",
        native_rows=[top, bottom],
        fit=_error(fit_rows, origin, fit),
        held_out=_error(pooled, origin, fit),
        held_out_uncorrected_rmse_px=baseline,
        excluded_check_matches=sum(not top <= r["y"] <= bottom - 1 for r in held_out),
        model="row_linear" if linear else "translation",
    )
    endpoints = _design(np.asarray([top, bottom - 1]), origin, linear) @ fit
    if (
        not np.isfinite(endpoints).all()
        or np.any(endpoints[:, 0] < 3)
        or np.any(endpoints[:, 0] > 42)
        or np.any(np.abs(endpoints[:, 1]) > 18)
    ):
        result["status"] = "out_of_bounds"
        return result
    for checks in [pooled, *check_rows]:
        error = _error(checks, origin, fit)
        uncorrected = _error(checks, origin, np.zeros((1, 2)))["rmse_px"]
        if (
            error["rmse_px"] > 2.25
            or error["p90_px"] > 3.5
            or error["rmse_px"] >= 0.5 * uncorrected
        ):
            return result
    row_map = {
        "seam_x": seam_x - 1.5,
        "half_width": 78,
        "join_width": 3,
        "rows": [top, bottom],
        "edge_taper": [min(16, (bottom - top) // 3)] * 2,
        "right_minus_left_px": [
            [y, round(float(dx), 4), round(float(dy), 4)]
            for y, (dx, dy) in zip((top, bottom - 1), endpoints, strict=True)
        ],
    }
    try:
        # Run the same bounds and fold checks used by the renderer
        # before publishing a profile that would fail during rendering.
        _Rejoin(StitchMap.model_validate(row_map), *size)
    except ValueError:
        result["status"] = "invalid_sampling_geometry"
    else:
        result.update(status="supported", map=row_map)
    return result


def _partition(seam_samples):
    windows = defaultdict(list)
    for row in seam_samples:
        windows[row["window_id"]].append(row)
    ordered = sorted(windows, key=lambda key: min(row["frame"] for row in windows[key]))
    labels = {}
    for key in ordered:
        group = windows[key]
        times = [row["time_s"] for row in group]
        if max(times) - min(times) > 2.0:
            raise ValueError(
                "A stitch crossing window cannot span more than two seconds"
            )
        roles = {row.get("role") for row in group}
        if len(roles) != 1 or roles - {None, "fit", "check"}:
            raise ValueError(
                "A source crossing window must have one predeclared fit/check role"
            )
        (labels[key],) = roles
    if any(labels.values()):
        if any(role is None for role in labels.values()):
            raise ValueError(
                "Specify a role for every crossing or use the deterministic split"
            )
    else:
        held = max(2, len(ordered) // 3)
        labels = {key: "check" if key in ordered[-held:] else "fit" for key in ordered}
    spans = {
        key: (min(r["frame"] for r in group), max(r["frame"] for r in group) + 1)
        for key, group in windows.items()
    }
    if any(spans[left][1] > spans[right][0] for left, right in pairwise(ordered)):
        raise ValueError("Native crossing windows overlap")
    return (
        [row for row in seam_samples if labels[row["window_id"]] == "fit"],
        [row for row in seam_samples if labels[row["window_id"]] == "check"],
        spans,
    )


def _measure(samples, frames, seam_x, background):
    sample_to_window = {row["id"]: row["window_id"] for row in samples}
    proposed = propose(
        samples, [frames[row["id"]] for row in samples], seam_x, background=background
    )
    return [
        {
            "window": sample_to_window[row["sample_id"]],
            "x": (row["left_xy"][0] + row["right_xy"][0]) / 2,
            "y": row["left_xy"][1],
            "dx": row["right_xy"][0] - row["left_xy"][0],
            "dy": row["right_xy"][1] - row["left_xy"][1],
        }
        for row in proposed
        if row["group"] == "automatic"
    ]


def _bind_samples(samples, frames, start, end, size):
    kinds = {"seam": [], "off_seam": [], "background": []}
    seen = set()
    digest = hashlib.sha256()
    for source in samples:
        sample = dict(source)
        key, g = sample["id"], sample["frame"]
        image = frames[key]
        if (
            key in seen
            or not start <= g < end
            or image.ndim != 3
            or image.shape[2] != 3
            or image.dtype != np.uint8
            or not math.isfinite(sample["time_s"])
        ):
            raise ValueError("Expected unique, source-clock BGR stitch samples")
        sample["height"], sample["width"] = image.shape[:2]
        x, y = sample["origin_xy"]
        if (
            x < 0
            or y < 0
            or x + sample["width"] > size[0]
            or y + sample["height"] > size[1]
        ):
            raise ValueError("Stitch crop is outside its native panorama")
        kind = sample.get("kind", "seam")
        if kind != "background":
            box = sample["foreground_box"]
            if not (len(box) == 4 and box[0] < box[2] and box[1] < box[3]):
                raise ValueError("Moving stitch samples need a native foreground box")
        kinds[kind].append(sample)
        seen.add(key)
        digest.update(json.dumps(sample, sort_keys=True, allow_nan=False).encode())
        digest.update(image.tobytes())
    return kinds, digest.hexdigest()


_FIT_REASONS = {
    "insufficient_independent_evidence": "insufficient_independent_crossing_evidence",
    "holdout_failed": "crossings_disagree_on_one_map",
    "out_of_bounds": "stitch_displacement_out_of_range",
    "invalid_sampling_geometry": "stitch_displacement_out_of_range",
}


def _control_rates(row_map, check, controls, frames, seam_x, background):
    """Ask seam and off-seam windows the same question about the fitted map."""
    rows, dxs, dys = zip(*row_map["right_minus_left_px"], strict=True)

    def displacement_at(y):
        return float(np.interp(y, rows, dxs)), float(np.interp(y, rows, dys))

    rates = {}
    for name, samples in (("check", check), ("off_seam", controls)):
        matching = windows_matching(
            samples,
            [frames[row["id"]] for row in samples],
            seam_x,
            displacement_at,
            row_map["rows"],
            background=background,
        )
        rates[name] = {
            "matching_windows": sorted(matching),
            "windows": len({row["window_id"] for row in samples}),
        }
    return rates


def assess_recording(samples, frames, *, start, end, seam_x, size):
    """Fit one map from all crossings in a recording.

    Returns the accepted map or ``None``, the reason it was refused or
    ``None``, and the evidence for either.
    """
    kinds, sample_digest = _bind_samples(samples, frames, start, end, size)
    train, check, spans = _partition(kinds["seam"])
    controls = [
        row
        for row in kinds["off_seam"]
        if abs(row["seam_x"] - seam_x) >= 120 and row.get("control_of") in spans
    ]
    quiet = [row for row in kinds["background"] if row.get("control_of") in spans]
    control_groups = len({row["control_of"] for row in controls})
    quiet_groups = len({row["control_of"] for row in quiet})
    report = {
        "samples_sha256": sample_digest,
        "fit_windows": sorted({row["window_id"] for row in train}),
        "check_windows": sorted({row["window_id"] for row in check}),
        "off_seam_control_windows": control_groups,
        "background_control_windows": quiet_groups,
    }
    if control_groups < 2 or quiet_groups < 2:
        return None, "insufficient_seam_controls", report

    background = [(row, frames[row["id"]]) for row in quiet]
    fit_rows = _measure(train, frames, seam_x, background) if train else []
    check_rows = _measure(check, frames, seam_x, background) if check else []
    fit = fit_matches(fit_rows, check_rows, seam_x=seam_x, size=size)
    if fit_rows:
        # The two copies of a detail straddle the real join.
        report["echo_column"] = float(np.median([row["x"] for row in fit_rows]))
    report.update(fit_matches=len(fit_rows), check_matches=len(check_rows), fit=fit)
    if fit["status"] != "supported":
        return None, _FIT_REASONS[fit["status"]], report

    # Ordinary kit repeats inside one player: a badge beside a sponsor mark, or
    # two boots. Such matches away from the seam only count against the map
    # when they repeat its displacement, because then the seam did not cause it.
    rates = _control_rates(fit["map"], check, controls, frames, seam_x, background)
    report["displacement_controls"] = rates
    seam_rate, control_rate = (
        len(rates[name]["matching_windows"]) / rates[name]["windows"]
        for name in ("check", "off_seam")
    )
    if len(rates["check"]["matching_windows"]) < MIN_MATCHING_CHECK_WINDOWS:
        return None, "displacement_not_repeated_at_the_seam", report
    if seam_rate <= SEAM_TO_CONTROL_RATE * control_rate:
        return None, "displacement_also_found_away_from_seam", report
    return fit["map"], None, report
