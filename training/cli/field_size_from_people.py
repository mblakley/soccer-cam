"""Measure a field from the people on it and a known height. Research only: the product doesn't use it.

People are about as tall everywhere on the field, so their boxes give the camera's tilt. With the tilt, every
point on the ground has a place, in camera heights. The camera's height turns that into metres when it is
known; otherwise an assumed height of a person's box does. No field size goes in. Results and limits:
``training/docs/FIELD_SIZE_ESTIMATE.md``.

Points read by hand (corners, halfway line, centre circle, goals) give the same field without the detected
outline, and say how high the camera stood by three rulers that don't depend on people's height.

usage: python -m training.cli.field_size_from_people <detections.json> <field_polygon.json>
       [--points points.json --game A] [--camera-height METRES]
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from training.cli.provenance import file_sha256, git_state
from video_grouper.inference.world_geometry import PanoramaProjection

#: Height in metres of the box around a player of about 13 on the move. Assumed, see the document.
PERSON_BOX_M = 1.55
MIN_IN_CELL, MAX_IN_CELL, MIN_CELLS = 40, 300, 20
TILT_ERROR_DEG = 0.5
#: Usual length per width, by the length it goes up to. From 2,680 mapped pitches, see the document.
USUAL_SHAPE = ((62.0, 1.5), (78.0, 1.6), (float("inf"), 1.67))
FULL_LENGTH_M = 95.0


def axes(pitch: float, roll: float):
    """Down, right and ahead in camera axes (x right, y down, z forward)."""
    down = np.array(
        [np.sin(roll) * np.cos(pitch), np.cos(roll) * np.cos(pitch), np.sin(pitch)]
    )
    ahead = np.array([0.0, 0.0, 1.0]) - down * down[2]
    ahead /= np.linalg.norm(ahead)
    return down, np.cross(down, ahead), ahead


def on_ground(pixels, view: PanoramaProjection, pitch: float, roll: float):
    """Where points on the ground are, in camera heights from the camera."""
    down, right, ahead = axes(pitch, roll)
    rays = view.pixels_to_rays(np.asarray(pixels, float))
    rays = rays / (rays @ down)[:, None]
    return np.column_stack([rays @ right, rays @ ahead])


def upright(top, foot, view: PanoramaProjection, pitch: float, roll: float) -> float:
    """How tall something upright is, in camera heights."""
    down = axes(pitch, roll)[0]
    head, base = view.pixels_to_rays(np.array([top, foot], float))
    base = base / (base @ down)
    return float(np.linalg.lstsq(np.c_[-down, -head], -base, rcond=None)[0][0])


def _ray(yaw, pitch) -> np.ndarray:
    return np.stack(
        [np.cos(pitch) * np.sin(yaw), np.sin(pitch), np.cos(pitch) * np.cos(yaw)], -1
    )


def box_heights(middle, bottom, top, pitch: float, roll: float) -> np.ndarray:
    """How tall the people in the boxes are, in camera heights, standing upright on flat ground.

    The boxes come as angles: the yaw of the middle, and the pitch of the bottom and the top edge. Towards
    the sides of a panorama upright people lean, so the head is not straight above the feet; the middle of
    the box is halfway between them."""
    down = axes(pitch, roll)[0]
    lean = np.zeros(len(middle))
    for _ in range(4):
        foot, head = _ray(middle - lean / 2, bottom), _ray(middle + lean / 2, top)
        f = np.clip(foot @ down, 1e-4, 1 - 1e-9)
        h = np.clip(head @ down, -1 + 1e-9, 1 - 1e-9)
        tall = 1.0 - (h / np.sqrt(1 - h**2)) * (np.sqrt(1 - f**2) / f)
        stands = foot / f[:, None] - tall[:, None] * down
        turned = np.arctan2(stands[:, 0], stands[:, 2]) - (middle - lean / 2)
        lean = np.clip((turned + np.pi) % (2 * np.pi) - np.pi, -0.1, 0.1)
    return tall


def _people_by_place(boxes, polygon, view: PanoramaProjection):
    """The people standing on the field as the angles ``box_heights`` takes, for each part of the picture,
    so that every part has the same say."""
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    feet = np.column_stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]])
    tall = boxes[:, 3] - boxes[:, 1]
    shape = tall / np.maximum(boxes[:, 2] - boxes[:, 0], 1e-6)
    ring = np.float32(polygon).reshape(-1, 1, 2)
    inside = [cv2.pointPolygonTest(ring, (float(u), float(v)), False) for u, v in feet]
    ok = (np.array(inside) >= 0) & (shape > 1.3) & (shape < 4.5) & (tall > 25)
    ok &= boxes[:, 3] < view.src_h - 5
    feet, tops = feet[ok], boxes[ok, 1]
    if not len(feet):
        return []
    low = view.pixels_to_rays(feet)
    high = view.pixels_to_rays(np.column_stack([feet[:, 0], tops]))
    angles = np.array(
        [np.arctan2(low[:, 0], low[:, 2]), np.arcsin(low[:, 1]), np.arcsin(high[:, 1])]
    )
    rows = np.quantile(feet[:, 1], np.linspace(0, 1, 9))[1:-1]
    cell = np.clip(feet[:, 0] / view.src_w * 12, 0, 11).astype(int) * 8
    cell += np.searchsorted(rows, feet[:, 1])
    found = [np.nonzero(cell == c)[0] for c in np.unique(cell)]
    return [
        angles[:, c[np.linspace(0, len(c) - 1, min(len(c), MAX_IN_CELL)).astype(int)]]
        for c in found
        if len(c) >= MIN_IN_CELL
    ]


def tilt_from_people(boxes, polygon, view: PanoramaProjection):
    """Pitch and roll in radians, and a person's box in camera heights: the tilt at which people are equally
    tall in every part of the picture. None when too few parts have enough people to say."""
    from scipy.optimize import least_squares  # noqa: PLC0415

    cells = _people_by_place(boxes, polygon, view)
    if len(cells) < MIN_CELLS:
        return None
    people = np.concatenate(cells, axis=1)
    ends = np.cumsum([c.shape[1] for c in cells])[:-1]

    def uneven(x):
        tall = np.split(box_heights(*people, x[0], x[1]), ends)
        return (np.array([np.median(t) for t in tall]) / np.exp(x[2]) - 1) / 0.05

    fits = [
        least_squares(
            uneven,
            [pitch, 0.0, np.log(0.4)],
            loss="soft_l1",
            diff_step=1e-4,
            x_scale=[0.05, 0.02, 0.1],
        )
        for pitch in (0.3, 0.45)
    ]
    pitch, roll, tall = min(fits, key=lambda fit: fit.cost).x
    return float(pitch), float(roll), float(np.exp(tall))


def size_of(points: dict, view: PanoramaProjection, pitch: float, roll: float) -> dict:
    """Near touchline, width and, with goals, the way from goal to goal, in camera heights."""
    names = [n for n in points if n not in ("circle", "goals")]
    at = dict(
        zip(
            names, on_ground([points[n] for n in names], view, pitch, roll), strict=True
        )
    )
    near = at["half_near"] if "near_right" not in at else at["near_right"]
    length = np.linalg.norm(near - at["near_left"]) * (1 if "near_right" in at else 2)
    out = {
        "near_line": float(length),
        "width": float(np.linalg.norm(at["half_far"] - at["half_near"])),
    }
    if "goals" in points:
        middles = [
            on_ground([g[0], g[2]], view, pitch, roll).mean(0) for g in points["goals"]
        ]
        out["goal_to_goal"] = float(np.linalg.norm(middles[0] - middles[1]))
    return out


def camera_by_marks(
    points: dict, view: PanoramaProjection, pitch: float, roll: float
) -> dict:
    """The camera's height in metres if the circle is 18.3 m across and the goals are 7.32 x 2.44 m."""
    left, right = on_ground(points["circle"], view, pitch, roll)
    goals = points["goals"]
    posts = [upright(g[i + 1], g[i], view, pitch, roll) for g in goals for i in (0, 2)]
    wide = [
        float(
            np.linalg.norm(np.diff(on_ground([g[0], g[2]], view, pitch, roll), axis=0))
        )
        for g in goals
    ]
    return {
        "circle": 18.3 / float(np.linalg.norm(left - right)),
        "goal_height": 2.44 / float(np.median(posts)),
        "goal_widths": [7.32 / w for w in wide],
    }


def points_of_outline(polygon) -> dict:
    """The same points from the detected outline: near side left to right, then the far side back."""
    return {
        name: list(map(float, polygon[i]))
        for name, i in (
            ("near_left", 0),
            ("half_near", 2),
            ("near_right", 4),
            ("half_far", 7),
        )
    }


def width_from_length(length_m: float) -> float:
    """The width a field of this length usually has."""
    return length_m / next(shape for up_to, shape in USUAL_SHAPE if length_m <= up_to)


def why_decline(
    length_m: float,
    person_m: float,
    *,
    corners_seen: bool,
    goal_to_goal_m: float | None = None,
) -> str:
    """Why to keep the assumed full size, or nothing when the estimate may be used."""
    if not corners_seen:
        return "a near corner was not seen"
    if not 18 <= length_m <= 125:
        return "no field is this long"
    if not 1.2 <= person_m <= 1.9:
        return "players would not be this tall"
    if goal_to_goal_m and abs(goal_to_goal_m / length_m - 1) > 0.15:
        return "the touchline and the goals disagree"
    if length_m >= 0.85 * FULL_LENGTH_M:
        return "it can't be told from full size"
    return ""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("detections", type=Path)
    parser.add_argument("polygon", type=Path)
    parser.add_argument("--points", type=Path)
    parser.add_argument("--game", help="which game in the points file")
    parser.add_argument("--camera-height", type=float, help="of the lens, in metres")
    parser.add_argument("--person-height", type=float, default=PERSON_BOX_M)
    parser.add_argument("--every", type=int, default=5, help="use every n-th look")
    args = parser.parse_args()
    found = json.loads(args.detections.read_bytes())
    polygon = np.array(json.loads(args.polygon.read_bytes())["polygon"], float)
    view = PanoramaProjection(int(found["src_w"]), int(found["src_h"]))
    looks = list(found["people"].values())[:: args.every]
    tilt = tilt_from_people([box[:4] for look in looks for box in look], polygon, view)
    inputs = [args.detections, args.polygon, *([args.points] if args.points else [])]
    out: dict = {
        "every": args.every,
        "code": git_state(Path(__file__).resolve().parents[2]),
        "inputs": {p.name: file_sha256(p) for p in inputs},
    }
    if tilt:
        pitch, roll, person = tilt
        camera = args.camera_height or args.person_height / person
        out |= {
            "pitch_deg": round(float(np.degrees(pitch)), 2),
            "roll_deg": round(float(np.degrees(roll)), 2),
            "camera_m": round(camera, 2),
            "scale_from": "camera" if args.camera_height else "person",
            "person_box_m": round(person * camera, 2),
        }
        sources = {"outline": points_of_outline(polygon)}
        if args.points:
            sources["points"] = json.loads(args.points.read_bytes())[args.game]
            marks = camera_by_marks(sources["points"], view, pitch, roll)
            out["camera_by_marks_m"] = {
                k: np.round(v, 2).tolist() for k, v in marks.items()
            }
        off = np.radians(TILT_ERROR_DEG)
        for source, points in sources.items():
            out[f"metres_from_{source}"] = {
                name: [
                    round(size_of(points, view, pitch + d, roll)[name] * camera, 1)
                    for d in (-off, 0.0, off)
                ]
                for name in size_of(points, view, pitch, roll)
            }
            size = size_of(points, view, pitch, roll)
            length = size["near_line"] * camera
            across = size.get("goal_to_goal")
            out[f"answer_from_{source}"] = {
                "length_m": round(length, 1),
                "usual_width_m": round(width_from_length(length), 1),
                "keep_full_size_because": why_decline(
                    length,
                    person * camera,
                    corners_seen="near_right" in points and source == "points",
                    goal_to_goal_m=across * camera if across else None,
                ),
            }
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
