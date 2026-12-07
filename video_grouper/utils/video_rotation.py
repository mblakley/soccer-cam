"""Display rotation for decoded video: the one place the product reads, applies or refuses it.

Some recordings store upside-down pixels plus a display-matrix tag (``rotation=-180``). cv2 applies
the tag when it decodes; PyAV does not, so a PyAV decode hands back the *stored* pixels. Anything
that maps detections, labels or a field polygon onto those frames lands in the wrong place on such
a file while every hash still matches.

Rules for a decode path that uses PyAV (see CLAUDE.md "Rotated games"):

* Pixel consumers whose coordinates must match the displayed frame call :func:`refuse_rotated`
  on each frame (or :func:`probe_rotation` on the file) and stop with :class:`RotatedVideoError`.
* Training code that must keep rotated games applies the tag with :func:`apply_display_rotation`
  (``training.data_prep.warped_dataset`` re-exports it).

Customer recordings are untagged today (the cameras bake any mount flip into the pixels), so for
the product refusing is the safe default: a tagged file can never silently produce wrong output.
"""

from __future__ import annotations

from typing import Any

import numpy as np

# 180 degrees keeps width x height, so no downstream shape changes; 90/270 would swap them and
# no recording in the corpus carries one.
SUPPORTED_ROTATIONS = (0, 180)


class RotatedVideoError(ValueError):
    """The video carries a display rotation this step cannot honour."""


def normalize_rotation(rotation: Any) -> int:
    """``None``/0 -> 0; -180/180 -> 180; anything else raises :class:`RotatedVideoError`."""
    deg = int(rotation or 0) % 360
    if deg not in SUPPORTED_ROTATIONS:
        raise RotatedVideoError(
            f"unsupported display rotation {rotation} degrees (only 0 and 180 are handled)"
        )
    return deg


def frame_rotation(frame: Any) -> int:
    """The display rotation PyAV reports for a decoded frame (``frame.rotation``), normalized."""
    return normalize_rotation(getattr(frame, "rotation", 0))


def rotated_message(source: object, rotation: int) -> str:
    return (
        f"{source} carries a {rotation} degree display rotation tag, which this step does not "
        "apply, so its output would be upside-down or misplaced. Re-encode the recording upright "
        "first (ffmpeg applies the tag on re-encode: "
        "`ffmpeg -i in.mp4 -c:v libx264 -crf 18 -c:a copy out.mp4`) and use the new file."
    )


def refuse_rotated(frame: Any, source: object = "video") -> None:
    """Raise :class:`RotatedVideoError` if ``frame`` carries a nonzero display rotation."""
    try:
        rot = frame_rotation(frame)
    except RotatedVideoError as e:
        raise RotatedVideoError(f"{source}: {e}") from None
    if rot:
        raise RotatedVideoError(rotated_message(source, rot))


def probe_rotation(path: object) -> int:
    """Display rotation of the first video frame of ``path`` (0 or 180). Decodes one frame."""
    import av  # noqa: PLC0415

    with av.open(str(path)) as c:
        for frame in c.decode(video=0):
            return frame_rotation(frame)
    return 0


def apply_display_rotation(img: np.ndarray, rotation: Any) -> np.ndarray:
    """Rotate a decoded (H, W, C) image by the display rotation; 0 returns ``img`` itself."""
    if normalize_rotation(rotation) == 180:
        return np.ascontiguousarray(img[::-1, ::-1])
    return img
