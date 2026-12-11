"""Compatibility shim: field-plane geometry is PRODUCT code now.

Moved to :mod:`video_grouper.inference.world_geometry` (Mark 2026-07-10: single
homegrown path — the training harness imports the same implementation the
product runs).
"""

import datetime as dt
import re

from video_grouper.inference.field_size import FieldSize, field_size
from video_grouper.inference.world_geometry import (  # noqa: F401
    DEFAULT_FALLBACK_BALL_PX,
    DEFAULT_FIELD_LENGTH_M,
    DEFAULT_FIELD_WIDTH_M,
    MAX_REPROJ_ERROR_PX,
    MIN_POLYGON_AREA_PX,
    SOCCER_BALL_DIAMETER_M,
    FieldGeometry,
    _apply_homography,
    _touchline_world_points,
    build_field_geometry,
)

# Team birth years, from training/docs/GAMES.md ("Flash 2013s", "Heat 2012s"; "guzzetta" is the
# legacy name of the Heat). They give each game's U-age for the field size prior.
TEAM_BIRTH_YEAR = {"flash": 2013, "heat": 2012, "guzzetta": 2012}


def game_field_size(game_id: str, record: dict | None = None) -> FieldSize:
    """Field size of a game: ``field_size_m`` from its ``game.json`` or registry entry when
    recorded, else the prior for the team's age group on the game's date
    (:func:`video_grouper.inference.field_size.field_size`). Raises when neither is known."""
    m = re.match(r"([a-z]+)__(\d{4})\.(\d{2})\.(\d{2})", game_id or "")
    birth = TEAM_BIRTH_YEAR.get(m.group(1)) if m else None
    date = dt.date(*(int(m.group(i)) for i in (2, 3, 4))) if m else None
    return field_size(record, birth, date)
