"""No game on a committed hold-out list may be in a box detector's tile set.

The lists are every ``training/holdouts/*.json``: its ``games`` and ``unregistered`` ids. A game is
also refused when it shares a date with a listed one, so a second id for the same recording cannot
slip through. No list, or a list that cannot be read, refuses too. Only whole games are checked:
a file's ``sets`` entries name labelling sets and are not applied here.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path

HOLDOUTS = Path(__file__).resolve().parents[1] / "holdouts"
_DATE = re.compile(r"\d{4}[._-]\d{2}[._-]\d{2}")


def _dates(game_id: str) -> set[str]:
    return {re.sub(r"[_-]", ".", d) for d in _DATE.findall(game_id)}


def listed_games(folder: Path | None = None) -> dict[str, list[str]]:
    """``{game id: [files that list it]}`` over every committed hold-out file."""
    folder = folder or HOLDOUTS
    files = sorted(folder.glob("*.json"))
    if not files:
        raise SystemExit(f"hold-out refused: no hold-out files in {folder}")
    games: dict[str, list[str]] = {}
    for path in files:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            ids = [*data["games"], *data.get("unregistered", [])]
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise SystemExit(f"hold-out refused: {path.name}: {e!r}") from e
        for game_id in ids:
            games.setdefault(game_id, []).append(path.name)
    return games


def require_not_listed(
    game_ids: Iterable[str], what: str, folder: Path | None = None
) -> None:
    """Exit unless none of ``game_ids`` is a listed game or shares a date with one."""
    listed = listed_games(folder)
    hits = []
    for game_id in sorted(set(game_ids)):
        same = [o for o in listed if o == game_id or _dates(o) & _dates(game_id)]
        if same:
            hits.append(f"{game_id} (listed: {', '.join(sorted(same))})")
    if hits:
        raise SystemExit(f"{what}: held-out game(s): {'; '.join(hits)}")
