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


def game_json_rotation(where: object) -> int | None:
    """The canonical ``video_rotation`` from the ``game.json`` in ``where`` (a game directory, or a
    file beside it); ``None`` when there is no game.json or it records none.

    ``game.json`` ``video_rotation`` is the rotation PyAV-decoded pixels need to be upright. It is
    NOT the same as the file's tag: some games are upside-down with no tag (raw camera segments,
    ``video_rotation=-180``), some tagged files carry the same value (DECISIONS 2026-06-26).
    """
    import json  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    if not where:
        return None
    p = Path(str(where))
    gj = (p if p.is_dir() else p.parent) / "game.json"
    try:
        data = json.loads(gj.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if data.get("video_rotation") is None:
        return None
    return normalize_rotation(data["video_rotation"])


def effective_rotation(frame: Any, canonical: int | None = None) -> int:
    """The rotation to apply to this PyAV frame, applied exactly once.

    ``canonical`` (game.json ``video_rotation``) decides when known, whatever the file's tag says;
    with none, the file's own tag decides. A tagged file whose tag disagrees with game.json is a
    data error and raises (a rotation applied or skipped wrongly would silently flip the labels).
    """
    tag = frame_rotation(frame)
    if canonical is None:
        return tag
    want = normalize_rotation(canonical)
    if tag and tag != want:
        raise RotatedVideoError(
            f"file tag rotation {tag} conflicts with game.json video_rotation {canonical}"
        )
    return want


def cv2_extra_rotation(cap: Any, canonical: int | None = None) -> int:
    """Extra rotation to apply to frames read from a cv2 capture: 0 or 180.

    Asks cv2 to apply the file's tag (``CAP_PROP_ORIENTATION_AUTO=1``) and reads the setting back:
    some builds ignore it, and then cv2 hands back stored pixels even though it reports the tag. If
    auto is on, cv2 applied the tag and only what ``canonical`` adds beyond it is left; if auto is
    off, the whole rotation is left for the caller. With no ``canonical`` the tag decides. A tag
    that disagrees with ``canonical`` raises, like :func:`effective_rotation`.
    """
    import cv2  # noqa: PLC0415

    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    auto_on = bool(cap.get(cv2.CAP_PROP_ORIENTATION_AUTO))
    tag = normalize_rotation(cap.get(cv2.CAP_PROP_ORIENTATION_META) or 0)
    want = tag if canonical is None else normalize_rotation(canonical)
    if tag and tag != want:
        raise RotatedVideoError(
            f"file tag rotation {tag} conflicts with game.json video_rotation {canonical}"
        )
    return (want - (tag if auto_on else 0)) % 360


def resolve_canonical_rotation(
    where: object, payload_rotation: Any = None
) -> int | None:
    """The rotation a tile/label task uses. A readable ``game.json`` wins and a payload that
    disagrees with it raises; the payload is used only when game.json is unreachable."""
    gj = game_json_rotation(where)
    if gj is None:
        return (
            None if payload_rotation is None else normalize_rotation(payload_rotation)
        )
    if payload_rotation is not None and normalize_rotation(payload_rotation) != gj:
        raise RotatedVideoError(
            f"queue payload video_rotation {payload_rotation} conflicts with game.json "
            f"video_rotation {gj} for {where}"
        )
    return gj


def require_unrotated_game(where: object, tool: str) -> None:
    """For the retired standalone tilers: refuse any game whose game.json cannot be read or whose
    canonical rotation is nonzero. They never fall back to the file's tag."""
    import json  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    p = Path(str(where)) if where else None
    gj = None if p is None else (p if p.is_dir() else p.parent) / "game.json"
    try:
        data = json.loads(gj.read_text(encoding="utf-8")) if gj else None
    except (OSError, ValueError):
        data = None
    if not isinstance(data, dict):
        raise RotatedVideoError(
            f"{tool} refuses {where}: its game.json cannot be read, so its rotation is unknown. "
            "Use the live tile task (training/tasks/tile.py) instead."
        )
    if normalize_rotation(data.get("video_rotation")):
        raise RotatedVideoError(
            f"{tool} refuses {where}: game.json video_rotation={data.get('video_rotation')} and "
            "this retired tool cannot apply it. Use the live tile task (training/tasks/tile.py)."
        )


def check_pack_rotation(recorded: Any, canonical: int | None, game_id: str) -> None:
    """Refuse tiles made under a different rotation than the game's canonical one. ``recorded`` is
    the rotation tile.py stored in the pack manifest (None for packs tiled before it was recorded).
    A missing record is accepted only for an unrotated game."""
    want = normalize_rotation(canonical)
    if recorded is None:
        if want:
            raise RotatedVideoError(
                f"{game_id}: tiles record no rotation but game.json video_rotation is {canonical}; "
                "they predate the rotation fix and may be upside-down. Re-tile this game."
            )
        return
    if normalize_rotation(recorded) != want:
        raise RotatedVideoError(
            f"{game_id}: tiles were made with rotation {recorded} but game.json video_rotation "
            f"is {canonical}. Re-tile this game."
        )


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
