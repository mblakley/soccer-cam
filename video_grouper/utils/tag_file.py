"""Read a file of tagged moments that someone was sent.

UTF-8 JSON: ``format`` "moment-tags", ``version`` 1, a ``game`` (``id``, ``label``) and
``tags``. A tag has an ``id``, ``tagged_at`` (UTC, by the phone's clock), ``label``,
``player_name``, ``highlight`` and ``clock_offset_ms``: how far that clock was ahead, or
null when nobody measured it. The file can come from anyone: only these fields are taken,
as plain text of limited length.
"""

import hashlib
import json
import math
import unicodedata
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

MAX_BYTES = 256 * 1024
MAX_TAGS = 500
MAX_TEXT = 100

_NOT_TAGS = "This isn't a tag file from Moment Tagger."


class TagFileError(ValueError):
    """Why a file can't be used, in words for the person who opened it."""


@dataclass(frozen=True)
class Tag:
    code: str  # the same for the same tag of the same game, and safe in a file name
    at: datetime  # when it was tagged, in UTC, by the right time
    label: str
    player: str
    highlight: bool


@dataclass(frozen=True)
class TagFile:
    game: str
    tags: list[Tag]


def _fields(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TagFileError(_NOT_TAGS)
    return value


def _id(value: Any) -> str:
    if not isinstance(value, str) or not 0 < len(value) <= MAX_TEXT:
        raise TagFileError(_NOT_TAGS)
    return value


def _text(value: Any) -> str:
    """One line of plain text; "" for anything else."""
    if not isinstance(value, str):
        return ""
    plain = "".join(" " if unicodedata.category(c)[0] == "C" else c for c in value)
    return " ".join(plain.split())[:MAX_TEXT].strip()


def _time(value: Any, ahead_ms: Any) -> datetime:
    measured = (
        isinstance(ahead_ms, int | float)
        and not isinstance(ahead_ms, bool)
        and math.isfinite(ahead_ms)
    )
    try:
        at = datetime.fromisoformat(value)
        if at.tzinfo is None:
            raise ValueError("no time zone")
        return at.astimezone(UTC) - timedelta(milliseconds=ahead_ms if measured else 0)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TagFileError(_NOT_TAGS) from exc


def read_tag_file(data: bytes) -> TagFile:
    if len(data) > MAX_BYTES:
        raise TagFileError("This file is too big to be a tag file.")
    try:
        raw = _fields(json.loads(data.decode("utf-8-sig")))
    except (ValueError, RecursionError) as exc:
        raise TagFileError(_NOT_TAGS) from exc
    if raw.get("format") != "moment-tags":
        raise TagFileError(_NOT_TAGS)
    if raw.get("version") != 1 or isinstance(raw["version"], bool):
        raise TagFileError(
            "This file is from another version of Moment Tagger. Update Soccer-Cam, "
            "then open the file again."
        )
    listed = raw.get("tags")
    if not isinstance(listed, list):
        raise TagFileError(_NOT_TAGS)
    if len(listed) > MAX_TAGS:
        raise TagFileError(f"This file has too many tags. The limit is {MAX_TAGS}.")
    if not listed:
        raise TagFileError("There are no tags in this file.")
    game = _fields(raw.get("game"))
    game_id = _id(game.get("id"))
    tags = {}
    for tag in map(_fields, listed):
        named = json.dumps([game_id, _id(tag.get("id"))]).encode()
        code = hashlib.sha256(named).hexdigest()[:10]
        tags[code] = Tag(
            code=code,
            at=_time(tag.get("tagged_at"), tag.get("clock_offset_ms")),
            label=_text(tag.get("label")),
            player=_text(tag.get("player_name")),
            highlight=tag.get("highlight") is True,
        )
    return TagFile(
        game=_text(game.get("label")), tags=sorted(tags.values(), key=lambda t: t.at)
    )
