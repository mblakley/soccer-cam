"""TTT schedule cache and game auto-match for recordings."""

from __future__ import annotations

import json
import logging
import os
import tempfile
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

from video_grouper.api_integrations.ttt_api import (
    TTTApiError,
    managed_team_choices,
    select_recording_team,
)
from video_grouper.models import DirectoryState

if TYPE_CHECKING:
    from video_grouper.api_integrations.ttt_api import TTTApiClient
    from video_grouper.utils.config import Config

logger = logging.getLogger(__name__)

# Don't hammer the TTT schedule endpoint every poll cycle — the schedule barely
# changes. Refresh at most this often; the local cache serves reads in between.
_REFRESH_MIN_INTERVAL = timedelta(hours=1)
_DEFAULT_TZ = "America/New_York"


class ScheduleService:
    """Fetches and caches the TTT team schedule, then matches recordings to games.

    All public methods are best-effort and never raise — errors are logged and
    safe return values (False / None) are returned instead.
    """

    def __init__(
        self,
        storage_path: str | Path,
        config: Config,
        ttt_client: TTTApiClient,
    ):
        self._storage_path = Path(storage_path)
        self._config = config
        self._ttt_client = ttt_client
        self._team_id: str | None = None
        self._team_name: str | None = None
        self._user_id: str | None = None
        self._last_refresh_at: datetime | None = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _sync_user(self) -> None:
        current_user = getattr(self._ttt_client, "current_user_id", None)
        user_id = current_user() if callable(current_user) else None
        if self._user_id != user_id:
            self._user_id = user_id
            self._team_id = self._team_name = None
            self._last_refresh_at = None

    def _resolve_team_id(
        self, *, refresh: bool = False, allow_offline: bool = False
    ) -> str | None:
        """Resolve the recording team, retaining the last known choice offline."""
        self._sync_user()
        if self._team_id and not refresh:
            return self._team_id
        try:
            choices = managed_team_choices(self._ttt_client.get_team_assignments())
            team_id = select_recording_team(choices, self._config.ttt.team_id)
            if team_id != self._team_id:
                self._last_refresh_at = None
            self._team_id = team_id
            self._team_name = choices.get(self._team_id) if self._team_id else None
            return self._team_id
        except Exception as exc:
            logger.error("ScheduleService: failed to resolve team_id: %s", exc)
            if isinstance(exc, TTTApiError) and exc.status_code in (401, 403):
                self._team_id = self._team_name = None
                self._last_refresh_at = None
            if allow_offline:
                return self._team_id
            return None

    def _get_team_name(self) -> str:
        """Return the TTT team name resolved from the device-link assignment.

        Falls back to a ``config.ttt.team_name`` if set, else "".
        """
        if self._team_name:
            return self._team_name
        try:
            ttt_cfg = getattr(self._config, "ttt", None)
            name = getattr(ttt_cfg, "team_name", None)
            if name:
                return str(name)
        except Exception:
            pass
        return ""

    def _cache_path(self, team_id: str) -> Path:
        endpoint = getattr(self._ttt_client, "api_base_url", None)
        prefix = (
            f"{sha256(endpoint.encode()).hexdigest()[:12]}_"
            if isinstance(endpoint, str)
            else ""
        )
        return self._storage_path / "ttt" / f"schedule_{prefix}{team_id}.json"

    def _camera_tz(self) -> ZoneInfo:
        """The camera's local timezone (config.app.timezone), used to convert
        TTT's UTC game times to the same naive-local frame as recording times.
        """
        tz_name = _DEFAULT_TZ
        try:
            app_cfg = getattr(self._config, "app", None)
            tz_name = getattr(app_cfg, "timezone", None) or _DEFAULT_TZ
        except Exception:
            pass
        try:
            return ZoneInfo(tz_name)
        except Exception:
            return ZoneInfo(_DEFAULT_TZ)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def refresh(self) -> bool:
        """Fetch the schedule from TTT and write it to the local cache.

        Returns True on success, False on any error (never raises).
        Window: −30 days to +180 days from today.
        """
        self._sync_user()
        now = datetime.now()
        if (
            self._last_refresh_at is not None
            and now - self._last_refresh_at < _REFRESH_MIN_INTERVAL
        ):
            # Cache is still fresh — the poller calls this every cycle; don't
            # hit the API more than once per _REFRESH_MIN_INTERVAL.
            return True
        team_id = self._resolve_team_id(refresh=True)
        if not team_id:
            return False
        try:
            start_date = (now - timedelta(days=30)).strftime("%Y-%m-%d")
            end_date = (now + timedelta(days=180)).strftime("%Y-%m-%d")
            schedule = self._ttt_client.get_schedule(
                team_id,
                start_date=start_date,
                end_date=end_date,
            )
            ttt_dir = self._storage_path / "ttt"
            ttt_dir.mkdir(parents=True, exist_ok=True)
            dest = self._cache_path(team_id)
            # Atomic write via rename
            fd, tmp_path = tempfile.mkstemp(dir=str(ttt_dir), suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump(schedule, fh)
                os.replace(tmp_path, dest)
            except Exception:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
                raise
            self._last_refresh_at = now
            logger.debug(
                "ScheduleService: wrote %d game(s) to %s",
                len(schedule or []),
                dest,
            )
            return True
        except Exception as exc:
            logger.error("ScheduleService: refresh failed: %s", exc)
            return False

    def find_game_for_recording(
        self,
        start: datetime,
        end: datetime,
        *,
        group_dir: str | None = None,
    ) -> dict[str, Any] | None:
        """Find the best TTT game that overlaps the recording window.

        Reads the local cache written by :meth:`refresh`; returns ``None``
        when the cache is absent, empty, or no game is close enough (per the
        2-hour proximity guard in
        :func:`~video_grouper.utils.game_selection.select_best_game`).

        Tags the returned dict with ``source="TTT"`` and ``team_name``.
        Never raises.
        """
        team_id = self._resolve_team_id(refresh=bool(group_dir), allow_offline=True)
        if not team_id:
            return None
        if group_dir:
            try:
                state = DirectoryState(group_dir, str(self._storage_path), strict=True)
            except Exception as exc:
                logger.warning(
                    "ScheduleService: could not read recording scope: %s", exc
                )
                return None
            scope = state.ttt_recording_scope
            if scope and (
                scope.get("endpoint") != self._ttt_client.api_base_url
                or scope.get("team_id") != team_id
            ):
                return None
        cache = self._cache_path(team_id)
        if not cache.exists():
            return None
        try:
            games: list[dict[str, Any]] = (
                json.loads(cache.read_text(encoding="utf-8")) or []
            )
        except Exception as exc:
            logger.warning("ScheduleService: could not read schedule cache: %s", exc)
            return None

        from video_grouper.utils.game_selection import select_best_game

        cam_tz = self._camera_tz()

        def _to_local_naive(raw: str) -> datetime:
            # TTT serialises game times as UTC (TIMESTAMPTZ). Recording times are
            # naive camera-local. Convert UTC -> camera tz BEFORE dropping tzinfo,
            # or a naive-UTC value would be off by the UTC offset and never match.
            dt = datetime.fromisoformat(raw)
            if dt.tzinfo is not None:
                dt = dt.astimezone(cam_tz).replace(tzinfo=None)
            return dt

        candidates = []
        for game in games:
            try:
                g_start_raw = game.get("start_time")
                g_end_raw = game.get("end_time")
                if not g_start_raw:
                    continue
                g_start = _to_local_naive(g_start_raw)
                g_end = (
                    _to_local_naive(g_end_raw)
                    if g_end_raw
                    else g_start + timedelta(hours=2)
                )
                candidates.append((game, g_start, g_end))
            except (ValueError, TypeError) as exc:
                logger.debug(
                    "ScheduleService: skipping game with unparseable time: %s", exc
                )

        if not candidates:
            return None

        selected = select_best_game(
            candidates,
            start,
            end,
            game_label_fn=lambda g: g.get("game_id", g.get("id", "?")),
        )
        if selected is None:
            return None

        # Tag with source and team name; copy so we don't mutate the cached dict
        result = dict(selected)
        result["source"] = "TTT"
        result["team_name"] = self._get_team_name()
        return result
