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

    def __init__(
        self, service: Any, *, full_capture: bool = False, shared_routing: bool = False
    ):
        super().__init__(service)
        self.exclusive = shared_routing
        self.full_capture = full_capture or shared_routing

    @property
    def enabled(self) -> bool:
        return self._service is not None

    def find_game(
        self, recording_start: datetime, recording_end: datetime
    ) -> ScheduledGame | None:
        if self.exclusive:
            return None
        return super().find_game(recording_start, recording_end)

    def find_game_for_group(
        self, recording_start: datetime, recording_end: datetime, group_dir: str
    ) -> ScheduledGame | None:
        if self.exclusive:
            game = self._service.select_shared_game(group_dir)
            return self.to_game(game) if game else None
        match_options: dict[str, Any] = {"group_dir": group_dir}
        if self.full_capture:
            match_options["require_unique_overlap"] = True
        game = self._service.find_game_for_recording(
            recording_start, recording_end, **match_options
        )
        if self.full_capture and (
            not game
            or not all(
                game.get(key)
                for key in ("game_id", "team_name", "ttt_team_id", "ttt_endpoint")
            )
        ):
            return None
        return self.to_game(game) if game else None

    def to_game(self, game: dict[str, Any]) -> ScheduledGame:
        return ScheduledGame(
            source=self.name,
            team_name=game.get("team_name", ""),
            opponent=game.get("opponent_name")
            or ("Opponent unspecified" if self.full_capture else ""),
            location=game.get("location")
            or ("Field unspecified" if self.full_capture else ""),
            ttt_game_id=str(game.get("game_id") or ""),
            full_capture=self.full_capture
            and bool(game.get("ttt_team_id") and game.get("ttt_endpoint")),
            raw=game,
        )
