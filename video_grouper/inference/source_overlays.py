"""Fixed camera overlays in source pixel coordinates."""

from video_grouper.utils.video_rotation import normalize_rotation

type SourceRect = tuple[float, float, float, float]


def timestamp_region(width: int, height: int, rotation: int = 0) -> SourceRect | None:
    """Return the timestamp band for the Reolink Duo panorama layout."""
    if width < 1920 or width * 9 != height * 32:
        return None
    # The right-aligned stamp includes the date, clock, weekday, and outlines.
    left, top, bottom = width * 0.8, height * (24 / 2160), height * (152 / 2160)
    if normalize_rotation(rotation) == 180:
        return 0.0, height - bottom, width - left, height - top
    return left, top, float(width), bottom


def is_timestamp(x: float, y: float, region: SourceRect | None) -> bool:
    if region is None:
        return False
    left, top, right, bottom = region
    return left <= x < right and top <= y < bottom
