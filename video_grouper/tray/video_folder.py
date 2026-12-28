"""Telling the person when no game can be saved, in the tray."""

import json
import logging
import threading
import urllib.request
from collections.abc import Callable

logger = logging.getLogger(__name__)


class VideoFolderPoller(threading.Thread):
    """Asks the service whether it can save, and reports each change."""

    SECONDS = 10

    def __init__(self, url: Callable[[], str], on_change: Callable[[str], None]):
        super().__init__(name="video-folder-status", daemon=True)
        self._url = url
        self._on_change = on_change
        self._reported = ""
        self._last = ""
        self._stop_event = threading.Event()

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        while not self._stop_event.is_set():
            try:
                with urllib.request.urlopen(self._url(), timeout=10) as answer:
                    self.look(json.loads(answer.read()))
            except Exception as exc:  # starting, or an older service
                logger.debug("Could not ask about the video folder: %s", exc)
            self._stop_event.wait(self.SECONDS)

    def look(self, answer: dict[str, str]) -> None:
        text = message(answer)
        # Twice in a row: a USB drive may still be waking up.
        if text == self._last and text != self._reported:
            self._reported = text
            self._on_change(text)
        self._last = text


def message(answer: dict[str, str]) -> str:
    """What to tell the person; "" when all is well."""
    if not answer.get("problem"):
        return ""
    if answer.get("missing_drive"):
        return (
            f"Soccer-Cam can't save games: drive {answer['missing_drive']} is not "
            "connected. Plug it in, or click here to choose another folder."
        )
    return (
        f"Soccer-Cam can't save games in {answer.get('folder')}. Click here to choose "
        "the folder again."
    )
