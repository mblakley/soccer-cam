"""The outline of a recording's field, as a person confirmed or corrected it.

Ten points: 0 to 4 along the near touchline from left to right, 5 to 9 along the far one
back, each at a quarter of the field's length. A person places the four corners;
:func:`from_corners` finds the points between them, on lines that bow as they do in the
panorama. :mod:`field_setup` hands a saved outline to ``field_detect``, which then does not
run the model for this recording. See ``docs/FIELD_AND_GAMES.md``.
"""

import json
from math import isfinite
from pathlib import Path
from typing import Any

import numpy as np

from video_grouper.pipeline.field_setup import (
    OUTLINE_FILENAME,
    SETUP_FILENAME,
    Saved,
    pipeline_state,
)
from video_grouper.pipeline.reprocess import make_video_again
from video_grouper.utils.atomic_json import read_json, update_json, write_json

Outline = list[list[float]]

#: Where the corners are among the ten points: near left, near right, far right, far left.
CORNERS = (0, 4, 5, 9)


class OutlineError(ValueError):
    """What is wrong with an outline, in words for the person who drew it."""


def from_corners(corners: Outline, width: int, height: int) -> Outline:
    """The ten points of the field with these corners, in the order of CORNERS."""
    from video_grouper.inference.world_geometry import (
        PanoramaProjection,
        _fit_ray_homography,
        _touchline_world_points,
    )

    world = _touchline_world_points(1.0, 1.0)
    view = PanoramaProjection(width, height)
    fit = _fit_ray_homography(
        view.pixels_to_rays(np.asarray(corners)), world[list(CORNERS)], 1.0, 1.0
    )
    try:
        if fit is None:
            raise np.linalg.LinAlgError
        back = np.linalg.inv(fit)
    except np.linalg.LinAlgError:
        raise OutlineError(
            "Those dots can't form a field. Move the four big dots to the corners."
        ) from None
    points = view.rays_to_pixels(np.column_stack([world, np.ones(len(world))]) @ back.T)
    outline = np.clip(points, 0, [width - 1, height - 1]).round(1)
    outline[list(CORNERS)] = corners
    return outline.tolist()


def starting_outline(width: int, height: int) -> Outline:
    """Something to drag when no field was found."""
    corners = [[0.03, 0.85], [0.97, 0.85], [0.7, 0.45], [0.3, 0.45]]
    return from_corners([[x * width, y * height] for x, y in corners], width, height)


def checked(points: Any, width: int, height: int, count: int = 10) -> Outline:
    """*points* as numbers inside the picture; raises :class:`OutlineError`."""
    if not isinstance(points, list) or len(points) != count:
        raise OutlineError("The field outline isn't complete. Reload the page.")
    out = []
    for point in points:
        if (
            not isinstance(point, list)
            or len(point) != 2
            or any(type(v) not in (int, float) or not isfinite(v) for v in point)
        ):
            raise OutlineError("The field outline isn't complete. Reload the page.")
        x, y = point
        out.append([min(max(x, 0), width - 1), min(max(y, 0), height - 1)])
    return out


def _crosses_itself(outline: Outline) -> bool:
    def side(a, b, c) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    n = len(outline)
    edges = [(outline[i], outline[(i + 1) % n]) for i in range(n)]
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue  # neighbours
            (a, b), (c, d) = edges[i], edges[j]
            if side(a, b, c) * side(a, b, d) < 0 and side(c, d, a) * side(c, d, b) < 0:
                return True
    return False


def check_shape(outline: Outline, width: int, height: int) -> None:
    """Raises :class:`OutlineError` for an outline the camera could not be planned with."""
    from video_grouper.inference.world_geometry import (
        _polygon_ordering_ok,
        build_field_geometry,
    )

    if _crosses_itself(outline):
        raise OutlineError("The lines cross. Move the dots so they don't.")
    if not _polygon_ordering_ok(np.asarray(outline)):
        raise OutlineError(
            "The side nearest the camera has to be lower in the picture and longer "
            "than the far side. Check that each dot is on its own corner."
        )
    # The fit is the same for a field of any size.
    if not build_field_geometry(np.asarray(outline), image_size=(width, height)).valid:
        raise OutlineError(
            "This doesn't look like a field seen from the camera. Check that the "
            "dots are on the corners of the field."
        )


def _found(group_dir: Path) -> dict:
    """What ``field_detect`` wrote, or nothing."""
    for step in pipeline_state(group_dir).get("steps") or []:
        path = (step.get("produced") or {}).get("field_polygon_path")
        if step.get("type") == "field_detect" and path:
            try:
                found = json.loads(Path(path).read_bytes())
            except (OSError, ValueError):
                return {}
            polygon = found.get("polygon") if isinstance(found, dict) else None
            return found if isinstance(polygon, list) and len(polygon) == 10 else {}
    return {}


def _saved(group_dir: Path) -> dict:
    saved = read_json(str(Path(group_dir) / OUTLINE_FILENAME), {})
    return saved if isinstance(saved, dict) and saved.get("polygon") else {}


def given(group_dir: Path) -> Outline | None:
    """The outline a person drew."""
    return _saved(group_dir).get("polygon")


def outline_of(group_dir: Path) -> Outline | None:
    """The recording's outline: the corrected one, else the one that was found."""
    return (_saved(group_dir) or _found(group_dir)).get("polygon")


def same_outline(one: Outline, other: Outline | None) -> bool:
    """Nobody moved a dot."""
    return other is not None and bool(
        np.abs(np.asarray(one) - np.asarray(other)).max() < 0.5
    )


def state(group_dir: Path) -> str:
    """``done`` when a person confirmed or drew the outline, ``check`` when one was
    found, ``draw`` when none could be, and nothing before that was tried."""
    if _saved(group_dir):
        return "done"
    if polygon := _found(group_dir).get("polygon"):
        seen = read_json(str(Path(group_dir) / SETUP_FILENAME), {}) or {}
        return "done" if seen.get("outline_confirmed") == polygon else "check"
    failed = any(
        step.get("type") == "field_detect" and step.get("status") == "failed"
        for step in pipeline_state(group_dir).get("steps") or []
    )
    return "draw" if failed else ""


def video_of(group_dir: Path) -> Path | None:
    """The video the outline belongs to: with the seam corrected, when that was done."""
    data = pipeline_state(group_dir)
    for path in (
        (data.get("artifacts") or {}).get("input_path"),
        data.get("input_path"),
    ):
        if path and Path(path).is_file():
            return Path(path)
    return None


def confirm(group_dir: Path) -> None:
    polygon = outline_of(group_dir)
    update_json(
        str(Path(group_dir) / SETUP_FILENAME),
        lambda data: data.__setitem__("outline_confirmed", polygon),
        strict=True,
    )


def save(group_dir: Path, outline: Outline, width: int, height: int) -> None:
    """Keep a corrected outline for this recording, in the form of a
    ``field_calibration_path`` file. A size kept with the old one stays."""
    data: dict[str, Any] = {"source_size": [width, height], "polygon": outline}
    if size := (_saved(group_dir) or _found(group_dir)).get("field_size_m"):
        data["field_size_m"] = size
    write_json(str(Path(group_dir) / OUTLINE_FILENAME), data)


def set_outline(
    group_dir: Path, outline: Outline, width: int, height: int, *, requested_by: str
) -> Saved:
    """Keep the outline someone agreed with or corrected, and make the video again when it
    changed. Raises :class:`OutlineError` when it can't be one; nothing is kept then."""
    check_shape(outline, width, height)
    before = outline_of(group_dir)
    # Drawn dots are kept inside the picture, and a found one can be right on its edge.
    if same_outline(outline, before and checked(before, width, height)):
        confirm(group_dir)
        return Saved(same=True, again=False)
    # First, as with a size: stopping in between never leaves the old video as the answer.
    again = make_video_again(group_dir, requested_by=requested_by)
    save(group_dir, outline, width, height)
    return Saved(same=False, again=again)
