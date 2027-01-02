"""TTT schedule cache and game auto-match for recordings."""

from __future__ import annotations

import json
import logging
import os
import tempfile
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

from video_grouper.api_integrations.ttt_api import (
    TTTApiError,
    managed_team_choices,
    select_recording_team,
)
from video_grouper.integrations.device_link import SCHEDULE, RemoteChanges
from video_grouper.models import DirectoryState
from video_grouper.utils.game_selection import overlapping_games, select_best_game
from video_grouper.utils.paths import get_combined_video_path
from video_grouper.utils.recording_timeline import (
    CameraSpan,
    camera_spans,
    read_media_spans,
)

if TYPE_CHECKING:
    from video_grouper.api_integrations.ttt_api import TTTApiClient
    from video_grouper.utils.config import Config

logger = logging.getLogger(__name__)

# The schedule is fetched at start-up and whenever the device link's check-in
# says it changed (the ``schedule`` counter); the local cache serves reads in
# between. Besides that it is fetched once a day regardless, because TTT
# refreshes a team's external calendar feeds when the schedule is asked for,
# and a feed's edits move no counter. Not more often: every request to TTT's
# API from an idle install wakes a server function, and that is what an idle
# install costs.
SCHEDULE_MAX_AGE_SECONDS = 24 * 3600
_DEFAULT_TZ = "America/New_York"
# A game window opens this long before a scheduled start; a game with no end
# time is taken to last this long.
_GAME_LEAD = timedelta(minutes=30)
_GAME_DEFAULT_LENGTH = timedelta(hours=2)
#: A game that was on for less of a recording than this isn't in it: the camera was set up
#: while the game before was ending.
_GAME_IN_RECORDING = timedelta(minutes=20)


_UNRESOLVED = object()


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
        changes: RemoteChanges | None = None,
    ):
        self._storage_path = Path(storage_path)
        self._config = config
        self._ttt_client = ttt_client
        self._team_id: str | None = None
        self._team_name: str | None = None
        self._user_id: str | None = None
        self._watch = (changes or RemoteChanges()).watch(
            SCHEDULE, max_age=SCHEDULE_MAX_AGE_SECONDS
        )
        # (cache path, mtime) -> its games' (start, end) in UTC, for the game
        # window check.
        self._windows: (
            tuple[tuple[Path, float], list[tuple[datetime, datetime]]] | None
        ) = None
        # The last recording lookup couldn't be answered (TTT or the cache
        # was unavailable), as opposed to finding no game.
        self.lookup_failed = False

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _sync_user(self) -> None:
        current_user = getattr(self._ttt_client, "current_user_id", None)
        user_id = current_user() if callable(current_user) else None
        if self._user_id != user_id:
            self._user_id = user_id
            self._team_id = self._team_name = None
            self._watch.reset()

    def _resolve_team_id(
        self, *, refresh: bool = False, allow_offline: bool = False
    ) -> str | None:
        """Resolve the recording team, retaining the last known choice offline."""
        self._sync_user()
        if self._team_id and not refresh:
            return self._team_id
        self._resolve_error = False
        self._resolved_for = self._configured_team()
        try:
            choices = managed_team_choices(self._ttt_client.get_team_assignments())
            team_id = select_recording_team(choices, self._config.ttt.team_id)
            if team_id != self._team_id:
                self._watch.reset()
            self._team_id = team_id
            self._team_name = choices.get(self._team_id) if self._team_id else None
            return self._team_id
        except Exception as exc:
            logger.error("ScheduleService: failed to resolve team_id: %s", exc)
            self.lookup_failed = True
            self._resolve_error = True
            if isinstance(exc, TTTApiError) and exc.status_code in (401, 403):
                self._team_id = self._team_name = None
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

    def _utc_camera_time(self, dt: datetime) -> datetime:
        if dt.utcoffset() is None:
            zone = self._camera_tz()
            first = dt.replace(tzinfo=zone, fold=0)
            second = dt.replace(tzinfo=zone, fold=1)
            if first.utcoffset() != second.utcoffset():
                raise ValueError("ambiguous camera clock time")
            dt = first
        return dt.astimezone(UTC)

    def _recording_windows(
        self, state: DirectoryState
    ) -> list[tuple[datetime, datetime]]:
        files = [
            file
            for file in state.files.values()
            if not file.skip and file.status != "skipped"
        ]
        combined = get_combined_video_path(
            state.directory_path, str(self._storage_path)
        )
        spans: list[CameraSpan] = camera_spans(combined, files)
        if not spans and not read_media_spans(combined):
            # No timing sidecar for this combined video (made by a version that
            # wrote none, or a stop between replacing the video and saving it):
            # fall back to the files' own camera times rather than wait forever.
            spans = [
                CameraSpan(
                    file_name=os.path.basename(str(f.file_path)),
                    file_start=f.start_time.isoformat(),
                    source_offset=0.0,
                    video_start=0.0,
                    duration=(f.end_time - f.start_time).total_seconds(),
                )
                for f in files
                if f.start_time and f.end_time and f.end_time > f.start_time
            ]
        if (
            sum(span["duration"] for span in spans)
            < self._config.recording.min_duration
        ):
            return []
        windows = []
        for span in spans:
            origin = self._utc_camera_time(datetime.fromisoformat(span["file_start"]))
            lo = origin + timedelta(seconds=span["source_offset"])
            windows.append((lo, lo + timedelta(seconds=span["duration"])))
        return windows

    def _shared_candidates(self, state: DirectoryState) -> list[dict[str, Any]]:
        windows = self._recording_windows(state)
        if not windows or len(state.camera_names) > 1:
            raise ValueError("verified recording coverage is unavailable")
        team_ids = list(dict.fromkeys(self._config.ttt.shared_team_ids))
        if len(team_ids) < 2:
            raise ValueError("select at least two teams for shared routing")
        endpoint = self._ttt_client.api_base_url
        scope = state.ttt_recording_scope
        if scope:
            if scope.get("endpoint") != endpoint or not scope.get("team_id"):
                raise ValueError("recording was registered at another destination")
            team_ids = [scope["team_id"]]
        choices = managed_team_choices(self._ttt_client.get_team_assignments())
        if any(team_id not in choices for team_id in team_ids):
            raise ValueError("one or more routing teams are unavailable")

        # Team schedules use a local date. Include adjacent dates so UTC
        # midnight, team timezone differences, and games spanning midnight fit.
        first = min(lo.date() for lo, _ in windows) - timedelta(days=2)
        last = max(hi.date() for _, hi in windows) + timedelta(days=2)
        candidates = []
        for team_id in team_ids:
            games = self._ttt_client.get_schedule(
                team_id, start_date=first.isoformat(), end_date=last.isoformat()
            )
            if not isinstance(games, list):
                raise ValueError("schedule response was not a game list")
            for game in games:
                start_raw = game.get("start_time")
                if not start_raw:
                    continue
                start = self._utc_camera_time(datetime.fromisoformat(start_raw))
                end_raw = game.get("end_time")
                end = (
                    self._utc_camera_time(datetime.fromisoformat(end_raw))
                    if end_raw
                    else start + timedelta(hours=2)
                )
                game_id = game.get("game_id")
                if not isinstance(game_id, str) or not game_id or end <= start:
                    raise ValueError("schedule included an invalid game")
                candidate = {
                    "game_id": game_id,
                    "start_time": start.astimezone(self._camera_tz()).isoformat(),
                    "team_name": choices[team_id] or team_id,
                    "opponent_name": game.get("opponent_name"),
                    "location": game.get("location"),
                    "ttt_team_id": team_id,
                    "ttt_endpoint": endpoint,
                }
                candidates.append((candidate, start, end))
        overlapping = overlapping_games(candidates, windows)
        # A game can be on both precisely opted-in teams' schedules. Each
        # (team, game) is a distinct destination for ownership of the footage.
        return list(
            {
                (game["ttt_team_id"], game["game_id"]): game for game in overlapping
            }.values()
        )

    def shared_games_for_review(self, group_dir: str) -> list[dict] | None:
        try:
            state = DirectoryState(group_dir, str(self._storage_path), strict=True)
            if state.status != "combined" or state.ttt_shared_game:
                return []
            return self._shared_candidates(state)
        except Exception as exc:
            logger.warning("Unable to check shared recording schedules: %s", exc)
            return None

    def select_shared_game(
        self, group_dir: str, *, reviewed_team: str = "", reviewed_game: str = ""
    ) -> dict | None:
        """Save an exact choice from live schedules before routing the footage."""
        self.lookup_failed = False
        try:
            state = DirectoryState(group_dir, str(self._storage_path), strict=True)
            if state.ttt_shared_game:
                saved = state.ttt_shared_game
                if saved.get("ttt_endpoint") != self._ttt_client.api_base_url:
                    return None
                if reviewed_game and (reviewed_team, reviewed_game) != (
                    saved.get("ttt_team_id"),
                    saved.get("game_id"),
                ):
                    return None
                return saved
            if state.status != "combined":
                return None
            # This group's destination is decided by shared routing (see
            # TTTRecordingSink.prepare_publication).
            state.mark_shared_routing()
            candidates = self._shared_candidates(state)
            if reviewed_game:
                choice = next(
                    (
                        game
                        for game in candidates
                        if game["ttt_team_id"] == reviewed_team
                        and game["game_id"] == reviewed_game
                    ),
                    None,
                )
                if choice is not None:
                    result = state.choose_shared_game(choice, reviewed=True)
                    if result is not None and (reviewed_team, reviewed_game) == (
                        result["ttt_team_id"],
                        result["game_id"],
                    ):
                        return result
            elif len(candidates) > 1:
                state.choose_shared_game(None)
            elif len(candidates) == 1 and not state.ttt_game_review_required:
                return state.choose_shared_game(candidates[0])
        except Exception as exc:
            logger.warning("Unable to route shared recording: %s", exc)
            # ValueError: the recording or the schedules don't allow a choice.
            self.lookup_failed = not isinstance(exc, ValueError)
        return None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def refresh_due(self) -> bool:
        """Whether :meth:`refresh` would fetch now (no request): never fetched
        this run, the schedule counter moved since, ``SCHEDULE_MAX_AGE_SECONDS``
        passed, or a failed fetch's retry wait is over."""
        self._sync_user()
        due = self._watch.due()  # always: it snapshots the counter that done() records
        # A changed recording-team setting resolves again at once.
        return due or self._configured_team() != getattr(
            self, "_resolved_for", _UNRESOLVED
        )

    def refresh(self, *, force: bool = False) -> bool:
        """Fetch the schedule from TTT and write it to the local cache, when
        due (:meth:`refresh_due`) or ``force``.

        Returns True on success (or when nothing was due), False on any error
        (never raises). Window: −30 days to +180 days from today.
        """
        if not self.refresh_due() and not force:
            return True
        team_id = self._resolve_team_id(refresh=True)
        if not team_id:
            if getattr(self, "_resolve_error", True):
                self._watch.failed()  # TTT unreachable or refused: retry with backoff
            else:
                # TTT answered, but no single team can be chosen (several managed, none
                # configured). Retrying can't change that: wait for a counter change, the
                # daily refresh, or a new team setting, not a retry every few minutes.
                self._watch.done()
            return False
        if self._fetch_schedule(team_id):
            self._watch.done()
            return True
        self._watch.failed()
        return False

    def _configured_team(self) -> str | None:
        ttt = getattr(self._config, "ttt", None)
        return getattr(ttt, "team_id", None) or None

    def in_game_window(self, now: datetime | None = None) -> bool:
        """A game on the cached schedule starts within ``_GAME_LEAD`` or is on
        now (local only: no request). False with no team or no cache yet."""
        team_id = self._team_id
        if not team_id:
            return False
        path = self._cache_path(team_id)
        try:
            mtime = path.stat().st_mtime
        except OSError:
            return False
        if self._windows is None or self._windows[0] != (path, mtime):
            self._windows = ((path, mtime), self._game_windows(path))
        moment = now or datetime.now(UTC)
        return any(
            start - _GAME_LEAD <= moment <= end for start, end in self._windows[1]
        )

    def _game_windows(self, path: Path) -> list[tuple[datetime, datetime]]:
        try:
            games = json.loads(path.read_text(encoding="utf-8")) or []
        except Exception:
            return []
        windows = []
        for game in games if isinstance(games, list) else []:
            try:
                start = self._utc_camera_time(
                    datetime.fromisoformat(game["start_time"])
                )
                end_raw = game.get("end_time")
                end = (
                    self._utc_camera_time(datetime.fromisoformat(end_raw))
                    if end_raw
                    else start + _GAME_DEFAULT_LENGTH
                )
            except (KeyError, TypeError, ValueError, AttributeError):
                continue
            windows.append((start, end))
        return windows

    def several_games(self, group_dir: str) -> bool:
        """More than one game on the cached schedule was on while this was recorded
        (local only: no request). False when that isn't known. A game is over when the
        team's next one starts: many schedules give no end."""
        try:
            state = DirectoryState(group_dir, str(self._storage_path), strict=True)
            scope = state.ttt_recording_scope or {}
            if scope and scope.get("endpoint") != self._ttt_client.api_base_url:
                return False
            team_id = scope.get("team_id") or self._team_id
            if not team_id:
                return False
            recorded = self._recording_windows(state)
            games = sorted(dict(self._games_of(team_id)).items())  # one at a time
            found = 0
            for start, end in games:
                end = min([end, *(later for later, _ in games if later > start)])
                shared = [min(end, hi) - max(start, lo) for lo, hi in recorded]
                on = sum((s for s in shared if s > timedelta(0)), timedelta(0))
                found += on >= _GAME_IN_RECORDING
            return found > 1
        except Exception as exc:  # noqa: BLE001 -- best effort, as all of this
            logger.debug("ScheduleService: games during %s: %s", group_dir, exc)
            return False

    def _games_of(self, team_id: str) -> list[tuple[datetime, datetime]]:
        path = self._cache_path(team_id)
        return self._game_windows(path) if path.exists() else []

    def _fetch_schedule(self, team_id: str) -> bool:
        """Fetch *team_id*'s schedule into its cache file; False on any error."""
        now = datetime.now()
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
            logger.debug(
                "ScheduleService: wrote %d game(s) to %s",
                len(schedule or []),
                dest,
            )
            return True
        except Exception as exc:
            logger.error("ScheduleService: refresh failed: %s", exc)
            self.lookup_failed = True
            return False

    def find_game_for_recording(
        self,
        start: datetime,
        end: datetime,
        *,
        group_dir: str | None = None,
        require_unique_overlap: bool = False,
    ) -> dict[str, Any] | None:
        """Find the best TTT game that overlaps the recording window.

        Reads the local cache written by :meth:`refresh`; returns ``None``
        when the cache is absent, empty, or no game is close enough (per the
        2-hour proximity guard in
        :func:`~video_grouper.utils.game_selection.select_best_game`).

        Tags the returned dict with ``source="TTT"`` and ``team_name``.
        Never raises.
        """
        self.lookup_failed = False
        team_id = self._resolve_team_id(
            refresh=bool(group_dir), allow_offline=not require_unique_overlap
        )
        if not team_id:
            return None
        windows: list[tuple[datetime, datetime]] = []
        team_name: str | None = None  # set when matching the registered team
        if group_dir:
            try:
                state = DirectoryState(group_dir, str(self._storage_path), strict=True)
            except Exception as exc:
                logger.warning(
                    "ScheduleService: could not read recording scope: %s", exc
                )
                return None
            scope = state.ttt_recording_scope
            if scope and scope.get("endpoint") != self._ttt_client.api_base_url:
                return None
            if scope and scope.get("team_id") != team_id:
                # Registered with another team (the recording team changed since):
                # match against that team's schedule while it is still managed.
                try:
                    choices = managed_team_choices(
                        self._ttt_client.get_team_assignments()
                    )
                except Exception as exc:
                    logger.warning("ScheduleService: could not list teams: %s", exc)
                    self.lookup_failed = True
                    return None
                recorded_team = scope.get("team_id")
                if not recorded_team or recorded_team not in choices:
                    return None
                team_id = recorded_team
                team_name = choices.get(recorded_team) or ""
                if not self._fetch_schedule(team_id) and require_unique_overlap:
                    return None
            if require_unique_overlap:
                try:
                    windows = self._recording_windows(state)
                except (ValueError, OverflowError):
                    return None
        if require_unique_overlap:
            if not windows:
                return None
            if team_name is None:
                # The team was resolved live just above: fetch its schedule
                # without asking for the assignments a second time.
                if not self._fetch_schedule(team_id):
                    return None
        cache = self._cache_path(team_id)
        if not cache.exists():
            self.lookup_failed = True  # never fetched
            return None
        try:
            games: list[dict[str, Any]] = (
                json.loads(cache.read_text(encoding="utf-8")) or []
            )
        except Exception as exc:
            logger.warning("ScheduleService: could not read schedule cache: %s", exc)
            self.lookup_failed = True
            return None

        cam_tz = self._camera_tz()

        def _match_time(dt: datetime) -> datetime:
            if require_unique_overlap:
                return self._utc_camera_time(dt)
            # TTT serialises game times as UTC (TIMESTAMPTZ). Recording times are
            # naive camera-local. Convert UTC -> camera tz BEFORE dropping tzinfo,
            # or a naive-UTC value would be off by the UTC offset and never match.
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
                g_start = _match_time(datetime.fromisoformat(g_start_raw))
                g_end = (
                    _match_time(datetime.fromisoformat(g_end_raw))
                    if g_end_raw
                    else g_start + timedelta(hours=2)
                )
                candidates.append((game, g_start, g_end))
            except (ValueError, TypeError) as exc:
                logger.debug(
                    "ScheduleService: skipping game with unparseable time: %s", exc
                )
                if require_unique_overlap:
                    return None

        if not candidates:
            return None

        if require_unique_overlap:
            overlapping = overlapping_games(candidates, windows)
            selected = overlapping[0] if len(overlapping) == 1 else None
        else:
            selected = select_best_game(
                candidates,
                _match_time(start),
                _match_time(end),
                game_label_fn=lambda g: g.get("game_id", g.get("id", "?")),
            )
        if selected is None:
            return None

        # Tag with source and team name; copy so we don't mutate the cached dict
        result = dict(selected)
        result["source"] = "TTT"
        result["team_name"] = (
            team_name if team_name is not None else self._get_team_name()
        )
        if require_unique_overlap:
            result["ttt_team_id"] = team_id
            result["ttt_endpoint"] = self._ttt_client.api_base_url
        return result
