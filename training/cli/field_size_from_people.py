"""Estimate a field's length from the people on it and one height. Research only: the product doesn't use it.

People are about as tall everywhere on the field, so their boxes give the camera's tilt. With the tilt, every
point on the ground has a place, in camera heights. The camera's height turns that into metres when it is
known; otherwise an assumed height of a person's box does. Neither the boxes nor the lens are calibrated.
Results, limits and the rules for declining: ``training/docs/FIELD_SIZE_ESTIMATE.md``.

The output has one ``decision`` and, apart from it, ``diagnostics``. Only an accepted decision has a size.

Points file, by game: pixels of ``near_left``, ``near_right``, ``half_near`` and ``half_far``; ``seen``, the near
corners a person saw in the picture; if wanted ``circle`` (left and right end) with ``circle_m``, and ``goals``
(left, then right: foot and top of one post, foot and top of the other) with ``goal_m`` (width, height).

usage: python -m training.cli.field_size_from_people <detections.json> <field_polygon.json>
       [--points points.json --game A] [--camera-height METRES | --person-height METRES]
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from training.cli.provenance import file_sha256, git_state
from video_grouper.inference.field_size import FORMATS
from video_grouper.inference.world_geometry import PanoramaProjection

#: Height in metres of the box around a player of about 13 on the move. Assumed, see the document.
PERSON_BOX_M = 1.55
MIN_IN_CELL, MAX_IN_CELL, MIN_CELLS = 40, 300, 20
#: Closer to the horizon than this, a point is not taken as ground: it would be over 100 heights away.
MIN_DOWN = np.sin(np.radians(0.5))
#: What the tilt fit may find: pitch and roll in radians, log of a person's height in camera heights.
LOWEST = (np.radians(5), np.radians(-15), np.log(0.15))
HIGHEST = (np.radians(60), np.radians(15), np.log(0.8))
#: How unequal people may come out, how unsure the tilt may be, and how many boxes may make no sense.
MAX_UNEVEN, MAX_TILT_SIGMA_DEG, MAX_PERSON_SIGMA, MAX_SENSELESS = 0.1, 0.5, 0.05, 0.05
PITCH_SWEEP_DEG = 0.5
FULL_LENGTH_M = FORMATS["11v11"].nominal[0]
MAX_RULERS_APART = 0.15
CORNERS = ("near_left", "near_right")
GROUND_POINTS = (*CORNERS, "half_near", "half_far")


class CannotTell(ValueError):
    """Why there is no size, in words."""


def axes(pitch: float, roll: float):
    """Down, right and ahead in camera axes (x right, y down, z forward)."""
    down = np.array(
        [np.sin(roll) * np.cos(pitch), np.cos(roll) * np.cos(pitch), np.sin(pitch)]
    )
    ahead = np.array([0.0, 0.0, 1.0]) - down * down[2]
    ahead /= np.linalg.norm(ahead)
    return down, np.cross(down, ahead), ahead


def _rays(pixels, view: PanoramaProjection) -> np.ndarray:
    pixels = np.asarray(pixels, float).reshape(-1, 2)
    if not np.isfinite(pixels).all():
        raise CannotTell("a point is not a number")
    return view.pixels_to_rays(pixels)


def on_ground(pixels, view: PanoramaProjection, pitch: float, roll: float):
    """Where points on the ground are, in camera heights from the camera."""
    down, right, ahead = axes(pitch, roll)
    rays = _rays(pixels, view)
    below = rays @ down
    if not (below > MIN_DOWN).all():
        raise CannotTell("a point on the ground is at or above the horizon")
    rays = rays / below[:, None]
    return np.column_stack([rays @ right, rays @ ahead])


def upright(top, foot, view: PanoramaProjection, pitch: float, roll: float) -> float:
    """How tall something upright is, in camera heights."""
    down, right, ahead = axes(pitch, roll)
    x, y = on_ground([foot], view, pitch, roll)[0]
    base = down + x * right + y * ahead
    head = _rays([top], view)[0]
    tall = float(np.linalg.lstsq(np.c_[-down, -head], -base, rcond=None)[0][0])
    if not tall > 0:
        raise CannotTell("something upright has its top below its foot")
    return tall


def _ray(yaw, pitch) -> np.ndarray:
    return np.stack(
        [np.cos(pitch) * np.sin(yaw), np.sin(pitch), np.cos(pitch) * np.cos(yaw)], -1
    )


def box_heights(middle, bottom, top, pitch: float, roll: float) -> np.ndarray:
    """How tall the people in the boxes are, in camera heights, standing upright on flat ground. NaN for a box
    that can't be someone standing there, such as one with its feet at or above the horizon.

    The boxes come as angles: the yaw of the middle, and the pitch of the bottom and the top edge. Towards
    the sides of a panorama upright people lean, so the head is not straight above the feet; the middle of
    the box is halfway between them."""
    down = axes(pitch, roll)[0]
    lean = np.zeros(len(middle))
    with np.errstate(all="ignore"):
        for _ in range(8):
            foot, head = _ray(middle - lean / 2, bottom), _ray(middle + lean / 2, top)
            f, h = foot @ down, head @ down
            f = np.where((f > MIN_DOWN) & (f < 1), f, np.nan)
            h = np.where(np.abs(h) < 1, h, np.nan)
            tall = 1.0 - (h / np.sqrt(1 - h**2)) * (np.sqrt(1 - f**2) / f)
            stands = foot / f[:, None] - tall[:, None] * down
            turned = np.arctan2(stands[:, 0], stands[:, 2]) - (middle - lean / 2)
            before, lean = lean, (turned + np.pi) % (2 * np.pi) - np.pi
        settled = np.abs(lean - before) < 1e-3
        return np.where(settled & (tall > 0), tall, np.nan)


def _people_by_place(boxes, polygon, view: PanoramaProjection):
    """The people standing on the field as the angles ``box_heights`` takes, for each part of the picture,
    so that every part has the same say."""
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    boxes = boxes[np.isfinite(boxes).all(axis=1)]
    feet = np.column_stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]])
    wide, tall = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    ring = np.float32(polygon).reshape(-1, 1, 2)
    inside = [cv2.pointPolygonTest(ring, (float(u), float(v)), False) for u, v in feet]
    ok = (np.array(inside) >= 0) & (wide > 0) & (tall > 25)
    ok &= (tall > 1.3 * wide) & (tall < 4.5 * wide)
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


@dataclass(frozen=True)
class Tilt:
    pitch: float  # radians
    roll: float
    person: float  # a person's box, in camera heights
    uneven: float  # how far the parts of the picture differ from it, root mean square
    pitch_sigma_deg: float
    roll_sigma_deg: float


def tilt_from_people(boxes, polygon, view: PanoramaProjection) -> Tilt:
    """The tilt at which people are equally tall in every part of the picture."""
    from scipy.optimize import least_squares  # noqa: PLC0415

    polygon = np.asarray(polygon, float).reshape(-1, 2)
    if len(polygon) < 3 or not np.isfinite(polygon).all():
        raise CannotTell("the field outline is not usable")
    cells = _people_by_place(boxes, polygon, view)
    if len(cells) < MIN_CELLS:
        raise CannotTell("too few people were seen to tell the tilt")
    people = np.concatenate(cells, axis=1)
    ends = np.cumsum([c.shape[1] for c in cells])[:-1]

    def uneven(x):
        tall = box_heights(*people, x[0], x[1])
        # A box that can't be a person counts as very tall: it pushes the fit away and never helps it.
        tall = np.where(np.isfinite(tall), tall, 10.0)
        middle = np.array([np.median(t) for t in np.split(tall, ends)])
        return (middle / np.exp(x[2]) - 1) / 0.05

    fits = [
        least_squares(
            uneven,
            [pitch, 0.0, np.log(0.4)],
            bounds=(LOWEST, HIGHEST),
            loss="soft_l1",
            diff_step=1e-4,
            x_scale=[0.05, 0.02, 0.1],
        )
        for pitch in (0.3, 0.45)
    ]
    fits = [fit for fit in fits if fit.success and np.isfinite(fit.cost)]
    if not fits:
        raise CannotTell("the tilt could not be worked out")
    fit = min(fits, key=lambda fit: fit.cost)
    if fit.active_mask.any() or np.isclose(fit.x, (LOWEST, HIGHEST), atol=1e-4).any():
        raise CannotTell("the tilt is at the edge of what a tripod can have")
    pitch, roll = float(fit.x[0]), float(fit.x[1])
    if np.isnan(box_heights(*people, pitch, roll)).mean() > MAX_SENSELESS:
        raise CannotTell("too many people would stand above the horizon")
    off = uneven(fit.x)
    spread = float(np.sqrt(np.mean(off**2)) * 0.05)
    if not spread <= MAX_UNEVEN:
        raise CannotTell("no tilt makes people equally tall")
    if np.linalg.matrix_rank(fit.jac) < 3:
        raise CannotTell("people don't settle the tilt")
    variance = np.linalg.inv(fit.jac.T @ fit.jac) * max(1.0, float(np.mean(off**2)))
    sigma = np.sqrt(np.diag(variance))
    if (
        not np.degrees(sigma[:2]).max() <= MAX_TILT_SIGMA_DEG
        or not sigma[2] <= MAX_PERSON_SIGMA
    ):
        raise CannotTell("people don't settle the tilt")
    return Tilt(
        pitch,
        roll,
        float(np.exp(fit.x[2])),
        spread,
        float(np.degrees(sigma[0])),
        float(np.degrees(sigma[1])),
    )


def size_of(points: dict, view: PanoramaProjection, pitch: float, roll: float) -> dict:
    """Near touchline, width and, with goals, the way from goal to goal, in camera heights. What the points
    don't give is left out: half a touchline is not doubled."""
    at = {
        n: on_ground([points[n]], view, pitch, roll)[0]
        for n in GROUND_POINTS
        if n in points
    }
    ways = {"near_line": CORNERS, "width": ("half_near", "half_far")}
    out = {
        name: float(np.linalg.norm(at[a] - at[b]))
        for name, (a, b) in ways.items()
        if a in at and b in at
    }
    if "goals" in points:
        left, right = (
            on_ground([g[0], g[2]], view, pitch, roll).mean(0) for g in points["goals"]
        )
        out["goal_to_goal"] = float(np.linalg.norm(left - right))
    return out


def _height_by(real_m, seen: float) -> float:
    """The camera's height if something *seen* camera heights long is *real_m* metres long."""
    if not (np.isfinite(real_m) and real_m > 0 and np.isfinite(seen) and seen > 0):
        raise CannotTell("a marking has no size")
    return float(real_m / seen)


def camera_by_marks(
    points: dict, view: PanoramaProjection, pitch: float, roll: float
) -> dict:
    """The camera's height in metres by each marking whose real size the points file states."""
    out = {}
    if "circle" in points and "circle_m" in points:
        left, right = on_ground(points["circle"], view, pitch, roll)
        out["circle"] = _height_by(points["circle_m"], np.linalg.norm(left - right))
    if "goals" in points and "goal_m" in points:
        wide, high = points["goal_m"]
        for side, g in zip(("left", "right"), points["goals"], strict=True):
            feet = on_ground([g[0], g[2]], view, pitch, roll)
            posts = [upright(g[i + 1], g[i], view, pitch, roll) for i in (0, 2)]
            out[f"{side}_goal_width"] = _height_by(
                wide, np.linalg.norm(feet[0] - feet[1])
            )
            out[f"{side}_goal_height"] = _height_by(high, np.mean(posts))
    return out


def points_of_outline(polygon) -> dict:
    """The ground points from a field outline: near side left to right, then the far side back."""
    if len(polygon) != 10:
        raise CannotTell("the field outline is not usable")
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
    """The width of a field of this length with the shape of the format nearest to it."""
    sizes = [kind.nominal for kind in FORMATS.values()]
    long, wide = min(sizes, key=lambda size: abs(size[0] - length_m))
    return length_m * wide / long


def why_decline(
    length_m: float | None,
    camera_m: float,
    *,
    seen=(),
    person_m: float | None = None,
    goal_to_goal_m: float | None = None,
    cameras_by_marks: dict | None = None,
) -> str:
    """Why to keep the assumed full size, or nothing when the estimate may be used.

    *person_m* only when the scale came from the camera's height. When it came from the person, a person is
    the assumed height by definition, and that checks nothing."""
    if length_m is None or not set(CORNERS) <= set(seen):
        return "nobody saw both near corners"
    if not np.isfinite(length_m) or not 18 <= length_m <= 125:
        return "no field is this long"
    if person_m is not None and not 1.2 <= person_m <= 1.9:
        return "players would not be this tall"
    if goal_to_goal_m is not None and not (
        np.isfinite(goal_to_goal_m)
        and abs(goal_to_goal_m / length_m - 1) <= MAX_RULERS_APART
    ):
        return "the touchline and the goals disagree"
    for name, height in (cameras_by_marks or {}).items():
        if not (np.isfinite(height) and abs(height / camera_m - 1) <= MAX_RULERS_APART):
            return f"the scale does not fit the {name.replace('_', ' ')}"
    if length_m >= 0.85 * FULL_LENGTH_M:
        return "it can't be told from full size"
    return ""


def measure(
    boxes,
    polygon,
    view: PanoramaProjection,
    *,
    points: dict | None = None,
    outline_confirmed: bool = False,
    camera_m: float | None = None,
    person_m: float = PERSON_BOX_M,
) -> dict:
    """``decision``: accepted with a size, or declined with the reason and no size. ``diagnostics``: what was
    worked out on the way, which is not an answer."""
    diagnostics: dict = {
        "scale_from": "camera height" if camera_m else "assumed person height"
    }
    try:
        tilt = tilt_from_people(boxes, polygon, view)
        camera = camera_m or person_m / tilt.person
        diagnostics |= {
            "pitch_deg": float(np.degrees(tilt.pitch)),
            "roll_deg": float(np.degrees(tilt.roll)),
            "pitch_sigma_deg": tilt.pitch_sigma_deg,
            "roll_sigma_deg": tilt.roll_sigma_deg,
            "people_uneven": tilt.uneven,
            "camera_m": camera,
            "person_box_m": tilt.person * camera,
        }
        points = points if points is not None else points_of_outline(polygon)
        seen = CORNERS if outline_confirmed else tuple(points.get("seen", ()))
        size = size_of(points, view, tilt.pitch, tilt.roll)
        marks = camera_by_marks(points, view, tilt.pitch, tilt.roll)
        diagnostics["metres"] = {k: v * camera for k, v in size.items()}
        diagnostics["camera_m_by_marks"] = marks
        diagnostics["sensitivity_to_pitch"] = {
            f"{d:+.1f}_deg": _metres_at(points, view, tilt, camera, d)
            for d in (-PITCH_SWEEP_DEG, PITCH_SWEEP_DEG)
        }
        length = size["near_line"] * camera if "near_line" in size else None
        across = size["goal_to_goal"] * camera if "goal_to_goal" in size else None
        diagnostics["rulers_that_can_refuse"] = [
            *(["person height"] if camera_m else []),
            *(["goal to goal"] if across is not None else []),
            *marks,
        ]
        why = why_decline(
            length,
            camera,
            seen=seen,
            person_m=tilt.person * camera if camera_m else None,
            goal_to_goal_m=across,
            cameras_by_marks=marks,
        )
    except CannotTell as exc:
        why, length = str(exc), None
    if why or length is None:
        return {
            "decision": {"accepted": False, "reason": why},
            "diagnostics": diagnostics,
        }
    size_m = {
        "length": round(length, 1),
        "width": round(width_from_length(length), 1),
        "width_from": "usual shape",
    }
    return {
        "decision": {"accepted": True, "size_m": size_m},
        "diagnostics": diagnostics,
    }


def _metres_at(points, view, tilt: Tilt, camera: float, degrees: float):
    """The same with another pitch: how much hangs on it, not how wrong it is."""
    try:
        size = size_of(points, view, tilt.pitch + np.radians(degrees), tilt.roll)
    except CannotTell as exc:
        return str(exc)
    return {k: v * camera for k, v in size.items()}


def _metres(text: str) -> float:
    value = float(text)
    if not (np.isfinite(value) and value > 0):
        raise argparse.ArgumentTypeError("must be a number above 0")
    return value


def _count(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return value


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("detections", type=Path)
    parser.add_argument("polygon", type=Path)
    parser.add_argument("--points", type=Path, help="read by a person, see above")
    parser.add_argument("--game", help="which game in the points file")
    parser.add_argument(
        "--outline-confirmed",
        action="store_true",
        help="a person put both near corners of the outline where they are",
    )
    scale = parser.add_mutually_exclusive_group()
    scale.add_argument("--camera-height", type=_metres, help="of the lens, in metres")
    scale.add_argument("--person-height", type=_metres, default=PERSON_BOX_M)
    parser.add_argument("--every", type=_count, default=5, help="use every n-th look")
    args = parser.parse_args(argv)
    if bool(args.points) != bool(args.game):
        parser.error("--points and --game go together")
    if args.points and args.outline_confirmed:
        parser.error("--outline-confirmed is for the outline, not for --points")
    found = json.loads(args.detections.read_bytes())
    polygon = json.loads(args.polygon.read_bytes())["polygon"]
    points = json.loads(args.points.read_bytes())[args.game] if args.points else None
    width, height = int(found["src_w"]), int(found["src_h"])
    if width < 1 or height < 1:
        parser.error("the picture has no size")
    out = measure(
        [
            box[:4]
            for look in list(found["people"].values())[:: args.every]
            for box in look
        ],
        polygon,
        PanoramaProjection(width, height),
        points=points,
        outline_confirmed=args.outline_confirmed,
        camera_m=args.camera_height,
        person_m=args.person_height,
    )
    inputs = [args.detections, args.polygon, *([args.points] if args.points else [])]
    out["provenance"] = {
        "every": args.every,
        "code": git_state(Path(__file__).resolve().parents[2]),
        "inputs": {p.name: file_sha256(p) for p in inputs},
    }
    print(json.dumps(out, indent=1, default=str, allow_nan=False))


if __name__ == "__main__":
    main()
