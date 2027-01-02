"""What a person said about the field of a recording: its size and its outline.

Soccer-Cam never assumes how big a field is. ``ball_select`` plans in metres, so the
runner asks here before that step: :func:`with_answer` puts the recording's answer into
the step's settings, and while there is none (:func:`size_missing`) the recording waits
and the Status page asks. Changed settings already make a step run again, so a size given
later needs no other bookkeeping. See ``docs/FIELD_AND_GAMES.md``.
"""

import json
import logging
from hashlib import sha256
from math import isfinite
from pathlib import Path
from typing import Any

from video_grouper.inference.field_size import FORMATS
from video_grouper.models.match_info import MatchInfo
from video_grouper.pipeline.base import StepSpec
from video_grouper.pipeline.manifest import MANIFEST_FILENAME
from video_grouper.utils.atomic_json import read_json, update_json

logger = logging.getLogger(__name__)

#: The recording's own answer, in its folder.
SETUP_FILENAME = "field_setup.json"
#: The outline a person drew for the recording (see :mod:`field_outline`).
OUTLINE_FILENAME = "field_outline.json"
#: The sizes to use again, by team and place, in the video folder.
REMEMBERED_FILENAME = "field_sizes.json"

#: What a waiting step waits for (its status is ``awaiting_field_size``).
FIELD_SIZE = "field_size"
QUESTION = (
    "How big is the field?",
    "Soccer-Cam needs the field size to finish a recording. "
    "Open the Status page to answer.",
)

#: The same for someone who looks at the recording elsewhere.
WAITING_FOR = "the field size. Add it on the Status page in Soccer-Cam."

METERS = {"yards": 0.9144, "feet": 0.3048, "meters": 1.0}
#: In meters. Smaller or larger is a typing mistake or the wrong unit.
LENGTHS, WIDTHS = (12.0, 130.0), (8.0, 100.0)


class SizeError(ValueError):
    """What is wrong with the size someone typed, in words for them."""


def _meters(text: str, unit: str) -> float | None:
    text = text.strip().replace(",", ".")
    if not text:
        return None
    if unit not in METERS:
        raise SizeError("Choose yards, feet or meters.")
    try:
        value = float(text)
    except ValueError:
        value = 0.0
    if not isfinite(value) or value <= 0:
        raise SizeError("Enter the length and width as numbers, like 30.")
    return value * METERS[unit]


def size_from_form(length: str, width: str, unit: str, kind: str) -> dict | None:
    """The ``field_size_m`` someone described, or None when they said nothing."""
    long, short = _meters(length, unit), _meters(width, unit)
    if kind and kind not in FORMATS:
        raise SizeError("Choose the kind of field from the list.")
    if long is None and short is None:
        if not kind:
            return None
        nominal = FORMATS[kind].nominal
        return {
            "length": nominal[0],
            "width": nominal[1],
            "source": f"prior:{kind} (chosen)",
        }
    source = "given"
    if long is None or short is None:
        source = "given:one side"
        # Without a kind, the 3 to 2 that most fields are close to.
        nominal = FORMATS[kind].nominal if kind else (3.0, 2.0)
        if long is None:
            assert short is not None
            long = short * nominal[0] / nominal[1]
        else:
            short = long * nominal[1] / nominal[0]
    assert short is not None
    if long < short:
        long, short = short, long
    if not (LENGTHS[0] <= long <= LENGTHS[1] and WIDTHS[0] <= short <= WIDTHS[1]):
        raise SizeError(
            f"That comes out to {long:.0f} by {short:.0f} meters. Check the numbers "
            "and whether they're in yards, feet, or meters."
        )
    return {"length": round(long, 2), "width": round(short, 2), "source": source}


def in_words(size: dict) -> str:
    """ "27 x 18 meters (30 x 20 yards)", with "about" when it is a rough kind."""
    long, short = float(size["length"]), float(size["width"])
    yard = METERS["yards"]
    about = "about " if str(size.get("source")).startswith("prior:") else ""
    return (
        f"{about}{long:.0f} x {short:.0f} meters "
        f"({long / yard:.0f} x {short / yard:.0f} yards)"
    )


def same_size(one: dict | None, other: dict | None) -> bool:
    """To the nearest few centimeters, and as exactly known."""
    if not one or not other:
        return one == other
    rough = [str(size.get("source")).startswith("prior:") for size in (one, other)]
    return rough[0] == rough[1] and all(
        abs(float(one[side]) - float(other[side])) < 0.05
        for side in ("length", "width")
    )


def read_answer(group_dir: Path) -> dict[str, Any]:
    """``field_size_m`` or ``without_size``, or neither when nobody has said."""
    data = read_json(str(Path(group_dir) / SETUP_FILENAME), {})
    if not isinstance(data, dict):
        return {}
    return {k: data[k] for k in ("field_size_m", "without_size") if data.get(k)}


def place_of(group_dir: Path) -> str | None:
    """The team and place a size can be used again for; None for an away game or a
    place nobody named."""
    path = Path(group_dir) / "match_info.ini"
    info = MatchInfo.from_file(str(path)) if path.is_file() else None
    return place_key(info.my_team_name, info.location) if info else None


def place_key(team: str, location: str) -> str | None:
    team, place = (" ".join(part.split()).casefold() for part in (team, location))
    if not team or place in ("", "away", "unknown", "field unspecified"):
        return None
    return f"{team} @ {place}"


def remembered_size(storage: Path, place: str | None) -> dict | None:
    if place is None:
        return None
    sizes = read_json(str(Path(storage) / REMEMBERED_FILENAME), {})
    size = sizes.get(place) if isinstance(sizes, dict) else None
    return size if isinstance(size, dict) else None


def save_answer(
    group_dir: Path, storage: Path, size: dict | None, *, remember: bool = False
) -> None:
    """Keep the answer for this recording; ``None`` is "go on without it"."""

    def mutate(data: dict) -> None:
        data.pop("field_size_m", None)
        data.pop("without_size", None)
        if size is None:
            data["without_size"] = True
        else:
            data["field_size_m"] = size

    update_json(str(Path(group_dir) / SETUP_FILENAME), mutate, strict=True)
    place = place_of(group_dir) if remember and size else None
    if place:
        update_json(
            str(Path(storage) / REMEMBERED_FILENAME),
            lambda sizes: sizes.__setitem__(place, size),
            strict=True,
        )


def uses_size(spec: StepSpec) -> bool:
    """The clip framer plans in meters. It is off when turned off, and a selector of
    one's own takes its place."""
    framer = spec.config.get("select_clip_framer")
    return spec.type == "ball_select" and bool(
        not spec.config.get("select_model_path") if framer is None else framer
    )


def with_answer(spec: StepSpec, group_dir: Path, storage: Path) -> StepSpec:
    """*spec* with this recording's answer in its settings, if there is one."""
    if spec.type == "field_detect":
        outline = Path(group_dir) / OUTLINE_FILENAME
        if not outline.is_file():
            return spec
        drawn = {
            "field_calibration_path": str(outline),
            "field_calibration_sha256": sha256(outline.read_bytes()).hexdigest(),
        }
        return StepSpec(spec.step_id, spec.type, {**spec.config, **drawn})
    if not uses_size(spec):
        return spec
    answer = read_answer(group_dir)
    if not answer:
        size = remembered_size(storage, place_of(group_dir))
        if size is None:
            return spec
        # Kept with the recording, so a later change of the remembered size does
        # not alter a game that is already processed.
        save_answer(group_dir, storage, size)
        logger.info("field size of %s: the one kept for its place", group_dir)
        answer = {"field_size_m": size}
    settings = (
        {"select_field_size_m": answer["field_size_m"]}
        if answer.get("field_size_m")
        else {"select_without_field_size": True}
    )
    return StepSpec(spec.step_id, spec.type, {**spec.config, **settings})


def size_missing(spec: StepSpec, outline_path: str | None) -> bool:
    """*spec* (after :func:`with_answer`) has no size to work with."""
    if not uses_size(spec) or any(
        spec.config.get(key)
        for key in (
            "select_field_size_m",
            "select_without_field_size",
            "select_framer_field_format",
        )
    ):
        return False
    try:
        outline = json.loads(Path(outline_path or "").read_bytes())
    except (OSError, ValueError):
        return True
    return not (isinstance(outline, dict) and outline.get("field_size_m"))


def asks(specs: list[StepSpec]) -> bool:
    """Recordings processed with *specs* need the size from someone."""
    return any(
        uses_size(spec) and not spec.config.get("select_framer_field_format")
        for spec in specs
    )


def pipeline_state(group_dir: Path) -> dict[str, Any]:
    """The recording's pipeline manifest, or nothing."""
    data = read_json(str(Path(group_dir) / MANIFEST_FILENAME), {})
    return data if isinstance(data, dict) else {}


def is_waiting(group_dir: Path) -> bool:
    """The recording waits for its field size."""
    if not any(
        step.get("status") == f"awaiting_{FIELD_SIZE}"
        for step in pipeline_state(group_dir).get("steps") or []
    ):
        return False
    return not read_answer(group_dir)
