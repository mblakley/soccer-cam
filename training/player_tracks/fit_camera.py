"""Fit a field camera to a new field, keeping the lens of an already fitted one.

The lens, focal length and vertical scale belong to the camera and are taken from a donor
``field_camera/1`` file. Field size and camera pose are fitted to points marked on one
frame and to the players' standing heights.

usage: python -m training.player_tracks.fit_camera --donor CAM.json --marks MARKS.json
       --detections CANDIDATES2.json --output OUT.json

MARKS: ``{"points": [{"pixel": [x, y], "at": [along, across]}],
"lines": {"near": [[x, y]], "far": [[x, y]]}, "goals": [[[x, y], [x, y]]]}``.
``at`` is the share of length and width (0, 0 is the near left corner). ``lines`` are
points anywhere on a touchline. ``goals`` are post bases: they are never fitted to,
only reported, as the check.
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from training.player_tracks.camera import FieldCamera

PLAYER_HEIGHT_M = 1.6
COLUMN_PX = 1280
ROW_BANDS = (180, 400, 650, 1000, 1600)
MIN_CELL = 60
MAX_CELL = 100  # a median needs no more; a whole game has millions of boxes


def height_cells(boxes, max_aspect=0.42):
    """Upright boxes grouped by where they stand in the picture, sparse groups dropped."""
    boxes = np.asarray(boxes, float)
    boxes = boxes[
        (boxes[:, 2] - boxes[:, 0]) / (boxes[:, 3] - boxes[:, 1]) < max_aspect
    ]
    middle = (boxes[:, 0] + boxes[:, 2]) / 2
    cells = []
    for left in range(0, int(middle.max(initial=0)) + 1, COLUMN_PX):
        for low, high in zip(ROW_BANDS, ROW_BANDS[1:], strict=False):
            pick = (
                (middle >= left)
                & (middle < left + COLUMN_PX)
                & (boxes[:, 3] >= low)
                & (boxes[:, 3] < high)
            )
            if pick.sum() >= MIN_CELL:
                found = boxes[pick]
                cells.append(found[:: -(-len(found) // MAX_CELL)])
    return cells


def camera_from(donor, p):
    length, width, x, y, z, yaw, tilt, roll, row = (float(v) for v in p)
    return replace(
        donor,
        length_m=length,
        width_m=width,
        position=(x, y, z),
        angles=(yaw, tilt, roll),
        centre=(donor.centre[0], row),
    )


def standing_heights(camera, boxes):
    """Height of each box: what puts the top of an upright player, standing on the
    box's bottom middle, on the box's top row.

    :meth:`FieldCamera.heights` reads the top along the foot's own column, which is
    over a tenth short towards the edges of a wide field and would bend the fit.
    """
    feet = camera.image_to_world(np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]])
    heights, step = np.full(len(boxes), PLAYER_HEIGHT_M), 0.1
    for _ in range(3):  # Newton: the top row is close to linear in height
        row = camera.world_to_image(feet, height=heights)[:, 1]
        above = camera.world_to_image(feet, height=heights + step)[:, 1]
        heights = heights + step * (boxes[:, 1] - row) / (above - row)
    return heights


def line_gaps(camera, pixels, across):
    """Pixel distance from each point to the curve a touchline draws in the picture."""
    along = np.linspace(-5, camera.length_m + 5, 2000)
    curve = camera.world_to_image(np.c_[along, np.full(len(along), across)])
    pixels = np.asarray(pixels, float)
    return np.sqrt(((pixels[:, None] - curve[None]) ** 2).sum(2).min(1))


def fit(donor, marks, cells, player_height=PLAYER_HEIGHT_M):
    """``(camera, report)``: the best of a few starting poses."""
    at = np.array([m["at"] for m in marks["points"]], float)
    seen = np.array([m["pixel"] for m in marks["points"]], float)

    def point_errors(camera):
        world = at * (camera.length_m, camera.width_m)
        return (camera.world_to_image(world) - seen).ravel()

    def line_errors(camera):
        out = [np.empty(0)]
        for name, across in (("near", 0.0), ("far", camera.width_m)):
            if marks.get("lines", {}).get(name):
                out.append(line_gaps(camera, marks["lines"][name], across))
        return np.concatenate(out)

    stacked = np.concatenate(cells) if cells else np.empty((0, 4))
    splits = np.cumsum([len(c) for c in cells])[:-1]

    def tallness(camera):
        if not cells:
            return np.empty(0)
        heights = np.split(standing_heights(camera, stacked), splits)
        # A pose that puts a whole group above the horizon is far wrong.
        return np.array(
            [
                np.median(h[np.isfinite(h)]) if np.isfinite(h).any() else 9.0
                for h in heights
            ]
        )

    def residuals(p):
        camera = camera_from(donor, p)
        return np.r_[
            point_errors(camera),
            line_errors(camera),
            100 * (tallness(camera) / player_height - 1),
        ]

    best = None
    for length, width in ((95, 60), (85, 55), (70, 50)):
        for height, tilt in ((4.0, 0.45), (3.0, 0.3)):
            start = [length, width, length / 2, -5, height, 0, tilt, 0]
            result = least_squares(
                residuals,
                np.r_[start, donor.centre[1]],
                bounds=(
                    [40, 30, -20, -30, 1.5, -0.6, 0.0, -0.3, 0],
                    [130, 90, 150, 2, 12, 0.6, 1.0, 0.3, 2160],
                ),
                loss="soft_l1",
                f_scale=4,
                x_scale="jac",
                max_nfev=400,
            )
            if best is None or result.cost < best.cost:
                best = result
    camera = camera_from(donor, best.x)
    heights = tallness(camera) if cells else np.empty(0)
    report = {
        "point_error_px": [
            round(float(v), 1)
            for v in np.linalg.norm(point_errors(camera).reshape(-1, 2), axis=1)
        ],
        "line_error_px": [round(float(v), 1) for v in line_errors(camera)],
        "height_median_m": round(float(np.median(heights)), 2) if cells else None,
        "height_spread": round(float(heights.std() / heights.mean()), 3)
        if cells
        else None,
        "goal_widths_m": [
            round(float(np.linalg.norm(np.diff(camera.image_to_world(g), axis=0))), 2)
            for g in marks.get("goals", [])
        ],
    }
    return camera, report


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--donor", type=Path, required=True)
    parser.add_argument("--marks", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True, help="candidates/2")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    donor = FieldCamera.load(args.donor)
    marks = json.loads(args.marks.read_text(encoding="utf-8"))
    data = json.loads(args.detections.read_text(encoding="utf-8"))
    boxes = [b[:4] for frame in data["people"].values() for b in frame]
    camera, report = fit(donor, marks, height_cells(boxes))
    camera.save(
        args.output,
        {
            "method": f"lens from {args.donor.name}; field size and pose from marked "
            f"points, touchlines and player heights ({PLAYER_HEIGHT_M} m); "
            "goals held out",
            **report,
        },
    )
    print(json.dumps(report))


if __name__ == "__main__":
    main()
