"""Per-game field size: a measured size when one is recorded, else a prior from the age group.

The field is not a fixed size (Mark, 2026-12-10: "The field is NOT a fixed size, and varies for
different venues, ages, etc"; "For U13 and up, the fields are full 11v11 fields"). Painted lines
fix a field's shape only up to scale, so a size comes from one of, in order:

1. a measured size recorded with the game (``field_size_m: {"length": .., "width": .., "source":
   ..}`` in its ``game.json`` or registry entry: a map measurement, a tape, or Mark's word);
2. the age group's format: the team's birth year and the game's date give the U-age, which gives
   the format (11v11 from U13, 9v9 at U11-U12, 7v7 at U9-U10) and its size range.

Soccer-Cam itself has no age group to go by. A person can give the size (``pipeline/field_setup.py``);
without one the field is taken as 11v11, and the source says so (:data:`NO_SIZE_GIVEN`).

A prior is labelled as such (``source`` starts with ``prior:``) so every metric result can say
which kind of size it stands on.
"""

import datetime as dt
from dataclasses import dataclass

# Length and width ranges (m) and the nominal size used as the prior's centre, per format.
# 11v11: the Laws of the Game range (90-120 x 45-90 m); nominal 95 x 60 m, the youth size the
# framer assumed for every game before per-game sizes. 7v7: U.S. Soccer's small-sided standard
# (55-65 x 35-45 yd). 9v9: U.S. Soccer's small-sided standard (70-80 x 45-55 yd). Nominal at
# the middle of each small-sided range. small: 3v3 to 5v5, indoors too. From U.S. Soccer's shortest
# 4v4 field (25 x 15 yd) to the largest futsal court (42 x 25 m), so its nominal says little.
# Ball: size 5 (0.22 m) from U13, size 4 (about 0.205 m, 63.5-66 cm round) below.
BALL_SIZE_5_M = 0.22

#: The source of the 11v11 size used when nobody gave one.
NO_SIZE_GIVEN = "prior:11v11 (no size given)"


@dataclass(frozen=True)
class Format:
    length: tuple[float, float]
    width: tuple[float, float]
    nominal: tuple[float, float]
    ball_m: float


FORMATS = {
    "11v11": Format((90.0, 120.0), (45.0, 90.0), (95.0, 60.0), BALL_SIZE_5_M),
    "9v9": Format((64.0, 73.2), (41.1, 50.3), (68.6, 45.7), 0.205),
    "7v7": Format((50.3, 59.4), (32.0, 41.1), (54.9, 36.6), 0.205),
    "small": Format((22.9, 42.0), (13.7, 25.0), (30.0, 20.0), 0.205),
}


def ball_for_length(length_m: float) -> float:
    """The ball of a field whose players' age is not known: size 4 on small-sided fields."""
    return BALL_SIZE_5_M if length_m > FORMATS["9v9"].length[1] else 0.205


@dataclass(frozen=True)
class FieldSize:
    length_m: float
    width_m: float
    source: str
    length_range_m: tuple = ()
    width_range_m: tuple = ()
    ball_diameter_m: float = BALL_SIZE_5_M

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


def measured_size(
    record: dict | None, ball_m: float = BALL_SIZE_5_M
) -> FieldSize | None:
    """The ``field_size_m`` recorded with a game, if any."""
    entry = (record or {}).get("field_size_m")
    if not entry:
        return None
    length, width = float(entry["length"]), float(entry["width"])
    if not (length > 0 and width > 0):
        raise ValueError(f"invalid field_size_m {entry}")
    return FieldSize(
        length, width, str(entry.get("source") or "measured"), ball_diameter_m=ball_m
    )


def field_size(
    record: dict | None, birth_year: int | None, date: dt.date | None
) -> FieldSize:
    """The game's field size: measured if recorded, else the age group's prior. Raises when
    neither is available, so no caller falls back to a size silently."""
    age = None
    if birth_year is not None and date is not None:
        age = u_age(birth_year, date)
    # a recorded size wins; the age, when known, still sets the ball (size 5 from U13)
    ball_m = BALL_SIZE_5_M if age is None or age >= 13 else FORMATS["9v9"].ball_m
    recorded = measured_size(record, ball_m)
    if recorded is not None:
        return recorded
    if age is None:
        raise ValueError(
            "no measured field size and no birth year and date for a prior"
        )
    fmt = format_for_u_age(age)
    spec = FORMATS[fmt]
    return FieldSize(
        spec.nominal[0],
        spec.nominal[1],
        source=f"prior:{fmt} (U{age})",
        length_range_m=spec.length,
        width_range_m=spec.width,
        ball_diameter_m=ball_m,
    )
