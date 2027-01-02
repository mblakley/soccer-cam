"""Tells the person, once for each recording and question, that a game waits for an
answer: who played, or how big the field is."""

import json
import logging
import os
import threading
import urllib.request
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

#: After the name of a recording that waits for its field size, not its game.
FIELD = "/field"


def told_file() -> Path:
    """Kept for each Windows user: everyone's own tray tells them."""
    base = os.environ.get("LOCALAPPDATA")
    folder = Path(base) / "SoccerCam" if base else Path.home() / ".soccer-cam"
    return folder / "games-told.json"


class WaitingGamesPoller(threading.Thread):
    SECONDS = 60
    KEPT = 1000

    def __init__(
        self,
        url: Callable[[], str],
        on_waiting: Callable[[list[str]], None],
        told: Path | None = None,
    ):
        super().__init__(name="waiting-games", daemon=True)
        self._url = url
        self._on_waiting = on_waiting
        self._file = told or told_file()
        self._told = self._read()
        self._last: set[str] = set()
        self._stop_event = threading.Event()

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        while not self._stop_event.is_set():
            try:
                with urllib.request.urlopen(self._url(), timeout=10) as answer:
                    found = json.loads(answer.read())
                self.look(
                    found["waiting"]
                    + [name + FIELD for name in found.get("field_size", [])]
                )
            except Exception as exc:  # starting, or an older service
                logger.debug("Could not ask for waiting games: %s", exc)
            self._stop_event.wait(self.SECONDS)

    def look(self, waiting: list[str]) -> None:
        # Twice in a row: the schedule may still be looked up.
        news = [n for n in waiting if n in self._last and n not in self._told]
        self._last = set(waiting)
        if not news:
            return
        self._told = (self._told + news)[-self.KEPT :]
        self._save()
        self._on_waiting(news)

    def _read(self) -> list[str]:
        try:
            told = json.loads(self._file.read_text("utf-8"))
        except (OSError, ValueError):
            return []
        return [str(n) for n in told] if isinstance(told, list) else []

    def _save(self) -> None:
        try:
            self._file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._file.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._told), "utf-8")
            os.replace(tmp, self._file)
        except OSError as exc:
            logger.warning("Could not note which games were told: %s", exc)


def message(names: list[str]) -> tuple[str, str, str]:
    """Title, text, and the page a click opens."""
    if len(names) > 1:
        return (
            f"{len(names)} games are waiting for details",
            "Click to answer, and Soccer-Cam will process them.",
            "/#games",
        )
    name = names[0].removesuffix(FIELD)
    start = datetime.strptime(name, "%Y.%m.%d-%H.%M.%S")
    if names[0] != name:
        return (
            "How big is the field?",
            f"Recorded {start:%A} {start.day} {start:%B}, {start:%H:%M}. "
            "Click to answer, and Soccer-Cam will finish the video.",
            f"/recordings/{name}/field",
        )
    return (
        "A game is waiting for details",
        f"Recorded {start:%A} {start.day} {start:%B}, {start:%H:%M}. "
        "Click to say who played, and Soccer-Cam will process it.",
        f"/recordings/{name}/details",
    )
