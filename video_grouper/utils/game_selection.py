"""
Shared game selection logic for matching recordings to scheduled games.

Used by TeamSnap, PlayMetrics, and mock APIs to consistently select the best
game for a given recording timespan. The algorithm:

1. Proximity guard: reject games whose midpoint is more than 2 hours from the
   recording's midpoint. This prevents assigning a distant game when none was
   actually scheduled near the recording time. If nothing passes, return None
   so the NTFY fallback asks the user.

2. Midpoint heuristic: among candidates, prefer the game whose midpoint falls
   within the recording timespan and is closest to the recording's midpoint.
   Fallback: closest midpoint overall.
"""

import logging
from datetime import datetime, timedelta
from typing import Any

logger = logging.getLogger(__name__)

# Type alias: each candidate is (game_object, game_start_utc, game_end_utc)
GameCandidate = tuple[Any, datetime, datetime]

MAX_PROXIMITY = timedelta(hours=2)


def overlapping_games(
    candidates: list[GameCandidate], recording_windows: list[tuple[datetime, datetime]]
) -> list[Any]:
    """The scheduled games with actual time overlap, for unattended routing."""
    return [
        game
        for game, start, end in candidates
        if any(max(start, lo) < min(end, hi) for lo, hi in recording_windows)
    ]


def select_best_game(
    candidates: list[GameCandidate],
    recording_start: datetime,
    recording_end: datetime,
    game_label_fn=None,
) -> Any | None:
    """
    Select the best game for a recording from a list of candidates.

    Args:
        candidates: List of (game, game_start_utc, game_end_utc) tuples.
            The game object can be any type (dict, TypedDict, etc.) — it is
            returned as-is.
        recording_start: Recording start time (timezone-aware UTC).
        recording_end: Recording end time (timezone-aware UTC).
        game_label_fn: Optional callable(game) -> str for logging. If None,
            uses repr(game).

    Returns:
        The best game object, or None if no candidate passes the proximity guard.
    """
    if not candidates:
        return None

    if game_label_fn is None:
        game_label_fn = repr

    recording_mid = recording_start + (recording_end - recording_start) / 2

    # Apply proximity guard
    nearby = []
    for game, g_start, g_end in candidates:
        g_mid = g_start + (g_end - g_start) / 2
        distance = abs(g_mid - recording_mid)

        if distance <= MAX_PROXIMITY:
            nearby.append((game, g_start, g_end, g_mid))
            logger.info(
                f"Game candidate: {game_label_fn(game)}, midpoint distance: {distance}"
            )
        else:
            logger.debug(
                f"Game rejected by proximity guard: {game_label_fn(game)}, "
                f"midpoint distance: {distance}"
            )

    if not nearby:
        # Before giving up: check the ±12h shift. TeamSnap and PlayMetrics
        # both let users input game times manually, and an AM/PM data-entry
        # error (a 6:30 PM game scheduled as 6:30 AM) is a recurring class
        # of mistake — for the recording to overlap the *intended* game
        # window we'd need to compare against the time-shifted version.
        # Only one shift can pass the proximity guard against a real
        # recording, so this can never coexist with a literal-time match.
        for game, g_start, g_end in candidates:
            g_mid = g_start + (g_end - g_start) / 2
            for shift in (timedelta(hours=12), timedelta(hours=-12)):
                shifted_mid = g_mid + shift
                distance = abs(shifted_mid - recording_mid)
                if distance <= MAX_PROXIMITY:
                    logger.warning(
                        f"AM/PM mismatch detected: game "
                        f"{game_label_fn(game)} scheduled at "
                        f"{g_start.isoformat()} but the recording is "
                        f"{recording_start.isoformat()} — treating as a "
                        f"12-hour-shift match. The source schedule "
                        f"(TeamSnap/PlayMetrics) probably has the wrong "
                        f"AM/PM for this game."
                    )
                    return game
        logger.info(
            "No matching game found within 2-hour proximity of recording "
            f"(midpoint: {recording_mid}) — checked literal times and "
            f"\xb112-hour AM/PM shift."
        )
        return None

    if len(nearby) == 1:
        selected = nearby[0][0]
        logger.info(f"Single game candidate: {game_label_fn(selected)}")
        return selected

    # Multiple candidates: prefer midpoint within recording range, closest to recording_mid
    best_game = None
    best_distance = float("inf")

    # First pass: games whose midpoint is within the recording window
    for game, _g_start, _g_end, g_mid in nearby:
        if recording_start <= g_mid <= recording_end:
            dist = abs((g_mid - recording_mid).total_seconds())
            if dist < best_distance:
                best_distance = dist
                best_game = game

    # Fallback: closest midpoint overall
    if best_game is None:
        for game, _g_start, _g_end, g_mid in nearby:
            dist = abs((g_mid - recording_mid).total_seconds())
            if dist < best_distance:
                best_distance = dist
                best_game = game

    logger.info(
        f"Selected best game from {len(nearby)} candidates: "
        f"{game_label_fn(best_game) if best_game else 'None'}"
    )
    return best_game
