"""Team Tech Tools' schedule (``ScheduleService``, the local cache of TTT games).

Authoritative: a TTT team's TeamSnap / PlayMetrics / calendar games are already
in TTT, so a TTT match ends the search. Location as TTT gives it; no date/time;
the TTT game id, so the recording is reported against that game.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from ..base import ScheduledGame, register_schedule_source
from ._service_adapter import ServiceBackedSource


@register_schedule_source
class TTTScheduleSource(ServiceBackedSource):
    name = "TTT"
    priority = 0
    authoritative = True
    service_key = "ttt_schedule"

    @property
    def enabled(self) -> bool:
        return self._service is not None

    def find_game_for_group(
        self, recording_start: datetime, recording_end: datetime, group_dir: str
    ) -> ScheduledGame | None:
        game = self._service.find_game_for_recording(
            recording_start, recording_end, group_dir=group_dir
        )
        return self.to_game(game) if game else None

    def to_game(self, game: dict[str, Any]) -> ScheduledGame:
        return ScheduledGame(
            source=self.name,
            team_name=game.get("team_name", ""),
            opponent=game.get("opponent_name", ""),
            location=game.get("location", ""),
            ttt_game_id=str(game.get("game_id") or ""),
            raw=game,
        )
