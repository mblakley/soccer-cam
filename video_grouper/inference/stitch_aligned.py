"""Positive evidence that a seam has no misalignment worth correcting.

The echo matcher cannot see displacements under about seven working pixels, so
finding no echo does not show that the halves line up. Two measurements do,
each compared with the same measurement where the picture has no seam:

- *jump*: a detail on a person who passes the column, against close neighbours
  on the same body that do not pass it between the same two frames. A narrow
  join adds its displacement to that one detail.
- *detail*: the fine detail left in a tracked patch at the column, against the
  same patch further out. A wide blend of two copies that do not line up blurs
  it, where the jump is spread too thinly to see.

Either one alone misses misalignments that the other finds. Too few people
passing, or a wide spread, is unclear evidence and never counts as aligned. Nor
does a seam where a share of the people disagree with the rest, because the
halves can line up at some rows and not at others.

Both measurements only see a join close to the column they are made at, so the
caller has to know where the join is.

Either way the offset has to be too small to see in the rendered video, shown by
enough people at the top, middle and bottom rows of the join, each group on its
own. When there is clearly some offset under that limit, the join is not called
aligned.
"""

from collections import defaultdict

import cv2
import numpy as np

from video_grouper.inference.camera_planner import PlannerConfig
from video_grouper.inference.stitch_geometry import WORKING_WIDTH
from video_grouper.inference.stitch_scout import sampled_boxes
from video_grouper.inference.world_geometry import PANORAMA_SRC_HFOV_DEG

OFFSETS = range(-24, 25, 2)
HALF_VIEW = 200
MAX_WINDOWS = 80
CONTROL_COLUMNS = (-900, -500, 500, 900)
CONTROL_WINDOWS = 10
MIN_MEASURED = 12
# The least detail a patch may keep at the seam, relative to the controls.
MIN_DETAIL = 0.9
# One person counts as disagreeing past these. Where there is no join, about one
# in fifteen does.
PERSON_JUMP = 2.0
PERSON_DETAIL = 0.8
MAX_DISAGREEING = 0.15
# An offset is too small to see when it stays under two pixels of a 1920-wide
# output at the planner's normal zoom. In working pixels that is about 1.9.
_NORMAL_VIEW_DEG = PlannerConfig.zoom_base_deg * PlannerConfig.zoom_scale
MAX_UNSEEN_JUMP = (
    2 * (_NORMAL_VIEW_DEG / 1920) * (WORKING_WIDTH / PANORAMA_SRC_HFOV_DEG)
)
# The jump reads low: trackers hold on to the part of a patch that has not passed
# yet. Known cuts added to real people read back at 0.6 to 0.9 of their size.
JUMP_RECOVERED = 0.6
# Readings closer to zero than this are not told from no offset.
NO_JUMP = 0.25
ROW_GROUPS = 3
MIN_IN_ROW_GROUP = 8

_TRACKER = {
    "winSize": (13, 13),
    "maxLevel": 2,
    "criteria": (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 20, 0.01),
}


def passing_samples(crossings, column, size, limit, kind):
    """Wide grey views of up to ``limit`` separate people passing ``column``."""
    samples, used = [], []
    for crossing in crossings:
        if len(used) == limit:
            break
        if any(abs(crossing.frame - frame) < 78 for frame in used):
            continue
        first, last = crossing.observations[0][0], crossing.observations[-1][0]
        offsets = [o for o in OFFSETS if first <= crossing.frame + o <= last]
        if len(offsets) < 9:
            continue
        used.append(crossing.frame)
        views = sampled_boxes(
            kind, crossing.frame, column, crossing.observations, offsets
        )
        window = f"{kind}-{int(column)}-{crossing.frame}"
        # One view for the whole window, so a track is in fixed coordinates.
        y0 = max(0, int(min(box[1] for *_, box in views)) - 24)
        y1 = min(size[1], int(max(box[3] for *_, box in views)) + 25)
        x0 = max(0, int(column) - HALF_VIEW)
        x1 = min(size[0], int(column) + HALF_VIEW + 1)
        samples += [
            {
                "id": f"{window}-{frame}",
                "window_id": window,
                "kind": kind,
                "frame": int(frame),
                "bounds": [x0, y0, x1, y1],
                "column": float(column) - x0,
                "box": (box - [x0, y0, x0, y0]).tolist(),
                "gray": True,
            }
            for _, frame, _, box in views
        ]
    return samples


def _tracks(images, boxes):
    """Follow corners on the person both ways from several starting frames."""
    found = []
    for start in range(1, len(images) - 1, 4):
        mask = np.zeros_like(images[start])
        x0, y0, x1, y1 = np.maximum(boxes[start], 0).astype(int)
        mask[y0:y1, x0:x1] = 255
        points = cv2.goodFeaturesToTrack(
            images[start], 30, 0.02, 7, mask=mask, blockSize=5
        )
        if points is None:
            continue
        tracks = np.full((len(points), len(images), 2), np.nan)
        tracks[:, start] = points[:, 0]
        for step in (1, -1):
            here, good, index = points, np.ones(len(points), dtype=bool), start
            while 0 <= index + step < len(images) and good.any():
                now, then = images[index], images[index + step]
                ahead, ok, _ = cv2.calcOpticalFlowPyrLK(
                    now, then, here, None, **_TRACKER
                )
                back, ok_back, _ = cv2.calcOpticalFlowPyrLK(
                    then, now, ahead, None, **_TRACKER
                )
                returned = np.linalg.norm(back - here, axis=2)[:, 0] < 0.7
                good &= (ok[:, 0] > 0) & (ok_back[:, 0] > 0) & returned
                index += step
                tracks[good, index] = ahead[good, 0]
                here = ahead
        found.append(tracks)
    return np.concatenate(found) if found else np.zeros((0, len(images), 2))


def _jump(tracks, column):
    """How much further a detail moves than its neighbours by passing the column.

    Returns that displacement and the row it was measured at.
    """
    x = tracks[:, :, 0] - column
    count = tracks.shape[1]
    extra, heights = [], []
    for i in range(count):
        for j in range(i + 1, min(count, i + 9)):
            # A detail within three pixels is not clearly on either side.
            usable = (np.abs(x[:, i]) > 3) & (np.abs(x[:, j]) > 3)
            turn = np.sign(x[:, j]) - np.sign(x[:, i])
            if not np.any(usable & (turn != 0)):
                continue
            moved = tracks[:, j] - tracks[:, i]
            middle = (tracks[:, i] + tracks[:, j]) / 2
            stay = np.flatnonzero(usable & (turn == 0))
            for f in np.flatnonzero(usable & (turn != 0)):
                apart = middle[stay] - middle[f]
                near = (np.abs(apart[:, 1]) < 28) & (np.abs(apart[:, 0]) < 70)
                ahead = stay[near & (apart[:, 0] > 0)]
                behind = stay[near & (apart[:, 0] < 0)]
                # One on each side cancels turning and growing.
                if not len(ahead) or not len(behind):
                    continue
                motion = [np.median(moved[side], axis=0) for side in (behind, ahead)]
                if np.linalg.norm(motion[0] - motion[1]) > 4:
                    continue
                a, b = (
                    abs(np.median(middle[side, 0]) - middle[f, 0])
                    for side in (behind, ahead)
                )
                body = (motion[0] * b + motion[1] * a) / (a + b)
                extra.append((moved[f] - body) * np.sign(turn[f]))
                heights.append(middle[f, 1])
    if len(extra) < 4:
        return None
    return np.median(extra, axis=0), float(np.median(heights))


def _detail_energy(images):
    energy = []
    for image in images:
        pixels = image.astype(np.float32)
        detail = cv2.GaussianBlur(pixels, (0, 0), 0.7) - cv2.GaussianBlur(
            pixels, (0, 0), 2.4
        )
        energy.append(cv2.boxFilter(detail * detail, -1, (11, 11)))
    return energy


def _detail_kept(energy, tracks, column):
    """Log ratio of a patch's fine detail at the column to that further out."""
    height, width = energy[0].shape
    ratios = []
    for track in tracks:
        at, out = [], []
        for index in np.flatnonzero(np.isfinite(track[:, 0])):
            x, y = np.rint(track[index]).astype(int)
            if not (6 <= x < width - 6 and 6 <= y < height - 6):
                continue
            distance = abs(track[index, 0] - column)
            if distance < 12:
                at.append(energy[index][y, x])
            elif 48 < distance < 110:
                out.append(energy[index][y, x])
        if at and out:
            ratios.append(np.log(np.median(at) + 1) - np.log(np.median(out) + 1))
    return float(np.median(ratios)) if len(ratios) >= 3 else None


def _difference(seam, control):
    """95% interval of the seam's median minus the controls' median."""
    rng = np.random.default_rng(0)
    draws = [
        np.median(seam[rng.integers(0, len(seam), len(seam))], axis=0)
        - np.median(control[rng.integers(0, len(control), len(control))], axis=0)
        for _ in range(500)
    ]
    return np.percentile(draws, [2.5, 97.5], axis=0)


def _unseen(jumps, heights, away_jumps):
    """Whether the offset is clearly too small to see at every measured row."""
    report = []
    for group in np.array_split(np.argsort(heights, kind="stable"), ROW_GROUPS):
        if len(group) < MIN_IN_ROW_GROUP:
            return False, report
        interval = _difference(jumps[group], away_jumps)
        report.append(
            {
                "rows": np.round(heights[group][[0, -1]]).astype(int).tolist(),
                "people": len(group),
                "jump_px_ci95": np.round(interval.T, 3).tolist(),
                "unseen": bool(
                    np.abs(interval).max() < MAX_UNSEEN_JUMP * JUMP_RECOVERED
                ),
            }
        )
    return all(row["unseen"] for row in report), report


def assess_alignment(samples, frames):
    """Return ``"aligned"``, ``"too_small_to_see"`` or ``None``, with the evidence."""
    windows = defaultdict(list)
    for sample in samples:
        windows[sample["kind"], sample["window_id"]].append(sample)
    jumps, details, heights = defaultdict(list), defaultdict(list), []
    for (kind, _), rows in windows.items():
        rows.sort(key=lambda row: row["frame"])
        images = [frames[row["id"]] for row in rows]
        tracks = _tracks(images, np.array([row["box"] for row in rows]))
        column = rows[0]["column"]
        if (found := _jump(tracks, column)) is not None:
            jumps[kind].append(found[0])
            if kind == "passing":
                heights.append(found[1] + rows[0]["bounds"][1])
        kept = _detail_kept(_detail_energy(images), tracks, column)
        if kept is not None:
            details[kind].append(kept)
    people, elsewhere = (
        [len(jumps[kind]), len(details[kind])] for kind in ("passing", "elsewhere")
    )
    report: dict[str, object] = {"people": people, "people_elsewhere": elsewhere}
    if min(people + elsewhere) < MIN_MEASURED:
        return None, report
    here, away = np.array(jumps["passing"]), np.array(jumps["elsewhere"])
    sharp, sharp_away = np.array(details["passing"]), np.array(details["elsewhere"])
    jump = _difference(here, away)
    kept = np.exp(_difference(sharp, sharp_away))
    disagree = [
        np.mean(np.abs(here - np.median(away, axis=0)).max(axis=1) > PERSON_JUMP),
        np.mean(np.exp(sharp - np.median(sharp_away)) < PERSON_DETAIL),
    ]
    report |= {
        "jump_px_ci95": np.round(jump.T, 3).tolist(),
        "detail_kept_ci95": np.round(kept, 3).tolist(),
        "people_disagreeing": np.round(disagree, 3).tolist(),
    }
    if kept[0] < MIN_DETAIL or max(disagree) > MAX_DISAGREEING:
        return None, report
    report["limit_px"] = round(MAX_UNSEEN_JUMP * JUMP_RECOVERED, 3)
    unseen, report["by_rows"] = _unseen(here, np.array(heights), away)
    if not unseen:
        return None, report
    offset = np.any((jump[0] > NO_JUMP) | (jump[1] < -NO_JUMP))
    return ("too_small_to_see" if offset else "aligned"), report
