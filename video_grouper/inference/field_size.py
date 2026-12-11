"""Per-game field size: a measured size when one is recorded, else a prior from the age group.

The field is not a fixed size (Mark, 2026-12-10: "The field is NOT a fixed size, and varies for
different venues, ages, etc"; "For U13 and up, the fields are full 11v11 fields"). Painted lines
fix a field's shape only up to scale, so a size comes from one of, in order:

1. a measured size recorded with the game (``field_size_m: {"length": .., "width": .., "source":
   ..}`` in its ``game.json`` or registry entry: a map measurement, a tape, or Mark's word);
2. the age group's format: the team's birth year and the game's date give the U-age, which gives
   the format (11v11 from U13, 9v9 at U11-U12, 7v7 at U9-U10) and its size range.

A prior is labelled as such (``source`` starts with ``prior:``) so every metric result can say
which kind of size it stands on.
"""

import datetime as dt
from dataclasses import dataclass

# Length and width ranges (m) and the nominal size used as the prior's centre, per format.
# 11v11: the Laws of the Game range (90-120 x 45-90 m); nominal 95 x 60 m, the youth size the
# framer assumed for every game before per-game sizes. 9v9 and 7v7: US Youth Soccer's small-sided
# recommendations (70-80 x 45-55 yd and 55-65 x 35-45 yd), nominal at their middle.
FORMATS = {
    "11v11": {"length": (90.0, 120.0), "width": (45.0, 90.0), "nominal": (95.0, 60.0)},
    "9v9": {"length": (64.0, 73.2), "width": (41.1, 50.3), "nominal": (68.6, 45.7)},
    "7v7": {"length": (50.3, 59.4), "width": (32.0, 41.1), "nominal": (54.9, 36.6)},
}


@dataclass(frozen=True)
class FieldSize:
    length_m: float
    width_m: float
    source: str
    length_range_m: tuple = ()
    width_range_m: tuple = ()

    @property
    def measured(self) -> bool:
        return not self.source.startswith("prior:")


def seasonal_year(date: dt.date) -> int:
    """US youth soccer's seasonal year: August 1 to July 31, named by the year it ends."""
    return date.year + 1 if date.month >= 8 else date.year


def u_age(birth_year: int, date: dt.date) -> int:
    return seasonal_year(date) - int(birth_year)


def format_for_u_age(age: int) -> str:
    if age >= 13:
        return "11v11"
    if age >= 11:
        return "9v9"
    if age >= 9:
        return "7v7"
    raise ValueError(f"no field size prior for U{age}")


def measured_size(record: dict | None) -> FieldSize | None:
    """The ``field_size_m`` recorded with a game, if any."""
    entry = (record or {}).get("field_size_m")
    if not entry:
        return None
    length, width = float(entry["length"]), float(entry["width"])
    if not (length > 0 and width > 0):
        raise ValueError(f"invalid field_size_m {entry}")
    return FieldSize(length, width, str(entry.get("source") or "measured"))


def field_size(
    record: dict | None, birth_year: int | None, date: dt.date | None
) -> FieldSize:
    """The game's field size: measured if recorded, else the age group's prior. Raises when
    neither is available, so no caller falls back to a size silently."""
    size = measured_size(record)
    if size is not None:
        return size
    if birth_year is None or date is None:
        raise ValueError(
            "no measured field size and no birth year and date for a prior"
        )
    age = u_age(birth_year, date)
    fmt = format_for_u_age(age)
    spec = FORMATS[fmt]
    return FieldSize(
        *spec["nominal"],
        source=f"prior:{fmt} (U{age})",
        length_range_m=spec["length"],
        width_range_m=spec["width"],
    )
