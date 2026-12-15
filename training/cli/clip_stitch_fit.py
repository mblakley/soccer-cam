"""Fit source-local stitch corrections from independent native match-play crops."""

import hashlib
import json
import math
from collections import defaultdict
from itertools import pairwise

import numpy as np

from training.cli.clip_render_stitch import _Rejoin, load_stitch
from training.cli.clip_stitch_match import propose
from training.data_prep.game_sidecars import active_play_ranges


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
    # independent check windows never select a model or set its row limits.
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


def fit_matches(train, held_out, *, seam_x=3840.0):
    """Evaluate matched native points on crossing groups specified before fitting.

    Rows carry ``window``, ``y``, ``dx`` and ``dy``. The two partitions must
    describe separate crossing episodes, even when they share a player.
    """
    train_windows, check_windows = _by_window(train), _by_window(held_out)
    if train_windows.keys() & check_windows.keys():
        raise ValueError(
            "Fit and holdout must contain different native crossing windows"
        )
    outcomes = []
    for group in _merge_row_groups(train):
        data = _array(group)
        origin = float(np.median(data[:, 0]))
        top, bottom = math.floor(data[:, 0].min()), math.ceil(data[:, 0].max()) + 1
        checks = [r for r in held_out if top <= r["y"] <= bottom - 1]
        windows, check_groups = _by_window(group), _by_window(checks)
        result = {
            "status": "insufficient_independent_evidence",
            "native_rows": [top, bottom],
            "fit_windows": sorted(windows),
            "check_windows": sorted(check_groups),
            "excluded_check_matches_outside_rows": len(held_out) - len(checks),
        }
        outcomes.append(result)
        if (
            len(windows) < 3
            or len(check_groups) < 2
            or len(checks) < 3
            or bottom - top < 16
        ):
            continue
        fit, linear = _choose_model(group, origin, bottom - top, windows)
        check_error = _error(checks, origin, fit)
        baseline = _error(checks, origin, np.zeros((1, 2)))["rmse_px"]
        result.update(
            status="holdout_failed",
            fit=_error(group, origin, fit),
            held_out=check_error,
            held_out_uncorrected_rmse_px=baseline,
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
            continue
        if (
            check_error["rmse_px"] <= 2.25
            and check_error["p90_px"] <= 3.5
            and check_error["rmse_px"] < 0.5 * baseline
        ):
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
                _Rejoin(row_map, 7680, 2160)
            except ValueError:
                result["status"] = "invalid_sampling_geometry"
            else:
                result.update(status="supported_local_proposal", map=row_map)
    return outcomes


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
            "y": row["left_xy"][1],
            "dx": row["right_xy"][0] - row["left_xy"][0],
            "dy": row["right_xy"][1] - row["left_xy"][1],
        }
        for row in proposed
        if row["group"] == "automatic"
    ]


def _bind_samples(samples, frames, active, start, end):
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
            or not any(lo <= g < hi for lo, hi in active)
            or image.ndim != 3
            or image.shape[2] != 3
            or image.dtype != np.uint8
            or not math.isfinite(sample["time_s"])
        ):
            raise ValueError(
                "Expected unique, active-play, source-clock BGR stitch samples"
            )
        sample["height"], sample["width"] = image.shape[:2]
        x, y = sample["origin_xy"]
        if x < 0 or y < 0 or x + sample["width"] > 7680 or y + sample["height"] > 2160:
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


def fit_profile(game, game_sha256, samples, frames, *, start, end, seam_x, evidence):
    """Create a renderer profile or an explicit abstention for the supplied interval.

    ``samples`` describe decoded source ROIs and ``frames`` maps sample IDs to
    the BGR arrays. Detector-guided seam samples and quiet/off-seam controls
    bind their rectangles to native coordinates and identify crossing windows.
    """
    segments = game["segments"]
    identity = load_stitch(
        None, game=game, game_sha256=game_sha256, start=start, end=end
    ).receipt()
    profile = {
        "schema": "camera-stitch-profile/1",
        "game_id": game["game_id"],
        "game_sha256": game_sha256,
        "source_size": [segments[0]["w"], segments[0]["h"]],
        "decision": "abstained",
        "evidence": {**evidence},
        "windows": [],
    }
    if identity["status"] == "not_applicable":
        profile["evidence"]["summary"] = identity["reason"]
        return profile

    active = active_play_ranges(segments, game.get("game_state"))
    kinds, sample_digest = _bind_samples(samples, frames, active, start, end)
    profile["evidence"].setdefault("sha256", sample_digest)
    profile["evidence"]["samples_sha256"] = sample_digest
    train, check, spans = _partition(kinds["seam"])
    controls = [
        row
        for row in kinds["off_seam"]
        if abs(row["seam_x"] - seam_x) >= 120 and row.get("control_of") in spans
    ]
    quiet = [row for row in kinds["background"] if row.get("control_of") in spans]
    background = [(row, frames[row["id"]]) for row in quiet]
    control_matches = _measure(controls, frames, seam_x, background) if controls else []
    # Treat corroborated non-seam echoes as a failed control. Static checks are
    # references to reject texture, not extra foreground fit/check votes.
    control_groups = len({row["control_of"] for row in controls})
    quiet_groups = len({row["control_of"] for row in quiet})
    report = {
        "fit_windows": sorted({row["window_id"] for row in train}),
        "check_windows": sorted({row["window_id"] for row in check}),
        "off_seam_control_windows": control_groups,
        "background_control_windows": quiet_groups,
        "off_seam_matches": len(control_matches),
    }
    profile["evidence"]["fit_report"] = report
    if control_groups < 2 or quiet_groups < 2 or control_matches:
        profile["evidence"]["summary"] = (
            "Foreground echoes appeared outside the seam."
            if control_matches
            else "Insufficient independent off-seam or quiet controls."
        )
        return profile

    fit_rows = _measure(train, frames, seam_x, background) if train else []
    check_rows = _measure(check, frames, seam_x, background) if check else []
    results = fit_matches(fit_rows, check_rows, seam_x=seam_x)
    report.update(
        fit_matches=len(fit_rows), check_matches=len(check_rows), row_groups=results
    )
    by_window = {}
    for group in sorted(
        results, key=lambda row: row.get("held_out", {}).get("rmse_px", math.inf)
    ):
        if group["status"] == "supported_local_proposal":
            for key in group["fit_windows"] + group["check_windows"]:
                by_window.setdefault(key, group["map"])
    for key, row_map in sorted(by_window.items(), key=lambda item: spans[item[0]]):
        lo, hi = spans[key]
        profile["windows"].append(
            {
                "start": lo,
                "end": hi,
                "ramp_frames": min(3, (hi - lo) // 2),
                "map": row_map,
            }
        )
    if profile["windows"]:
        profile["decision"] = "applied"
        profile["evidence"]["summary"] = (
            "Moving foreground echoes passed independent crossing and control checks."
        )
    else:
        profile["evidence"]["summary"] = (
            "No native row group passed independent crossing checks."
        )
    return profile
