"""Team Tech Tools recording sink.

- ``recording_found`` registers the camera files and keeps TTT's recording id in
  the group's state.json (``ttt_recording_id``) -- TTT's id, TTT's field.
- ``progress`` upserts the step on that recording.
- ``published`` auto-attaches the video to the TTT game (the matched game's id
  from match_info.ini when the schedule match came from TTT). If the scheduled
  game is unavailable, the upload stays in Camera Manager for review.
- ``field`` sends the field's outline, and a picture of it through an address that
  TTT signs for that one file. TTT deletes the picture after a day at most.
- ``phases`` / ``phase_verified`` write the game session found by the group
  directory name.

Remote calls are best-effort. Reports for registered recordings are saved
before sending so they can be delivered even after Soccer Cam archives footage.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from collections.abc import Callable
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

import httpx

from video_grouper.api_integrations.ttt_api import (
    TTTApiError,
    managed_team_choices,
    select_recording_team,
    send_picture,
)
from video_grouper.integrations.registry import provides
from video_grouper.integrations.ttt_recording_time import (
    playback_spans as camera_playback_spans,
)
from video_grouper.integrations.ttt_recording_time import recording_time_iso
from video_grouper.models.match_info import MatchInfo
from video_grouper.utils.atomic_json import read_json, update_json
from video_grouper.utils.recording_timeline import CameraSpan, PlaybackSpan, UploadSpans

from ..base import (
    ConfirmedGame,
    ConfirmedGames,
    FieldLook,
    IRecordingSink,
    PublicationSaveError,
    RecordingPart,
    RegisteredPart,
    SplitConflict,
    StepReport,
)

logger = logging.getLogger(__name__)

#: Seconds before a report about the field is sent again. It is sent once a game, so a server that
#: is away for a moment must not lose it.
_FIELD_REPORT_PAUSES = (5, 30)

_UNSET = object()

# phase boundary -> TTT game_sessions offset column (seconds into the trimmed video)
_OFFSET_COLUMNS = {
    "kickoff": "phase_kickoff_offset",
    "halftime": "phase_halftime_offset",
    "second_half": "phase_second_half_offset",
    "end": "phase_end_offset",
}
# phase boundary -> TTT per-phase human verification column
_VERIFIED_COLUMNS = {
    "kickoff": "phase_kickoff_verified",
    "halftime": "phase_halftime_verified",
    "second_half": "phase_second_half_verified",
    "end": "phase_end_verified",
}


def phases_to_session_fields(payload: dict[str, Any] | None) -> dict[str, Any]:
    """A phase payload (``{times:{kickoff,...}, ok, source, truncated_*}``) as
    TTT game-session columns; ``{}`` when there are no boundary times."""
    times = (payload or {}).get("times") or {}
    fields: dict[str, Any] = {
        col: float(times[key])
        for key, col in _OFFSET_COLUMNS.items()
        if times.get(key) is not None
    }
    if not fields:
        return {}
    assert payload is not None
    fields["phase_source"] = payload.get("source") or "phase_fused"
    if payload.get("ok") is not None:
        fields["phase_ok"] = bool(payload["ok"])
    for flag in ("truncated_start", "truncated_end"):
        if payload.get(flag) is not None:
            fields[f"phase_{flag}"] = bool(payload[flag])
    return fields


def _time(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value else None


def _dir_name(group_dir: str) -> str:
    return os.path.basename(str(group_dir).rstrip("/\\"))


def publication_pending(storage_path: str, group_dir: str) -> bool:
    """True while a saved publication of *group_dir* still waits to be
    delivered to TTT (or the queue of saved publications can't be read)."""
    path = os.path.join(storage_path, "ttt", "recording-publications.json")
    if not os.path.isfile(path):
        return False
    try:
        pending = read_json(path, {})
    except (OSError, ValueError):
        return True
    if not isinstance(pending, dict):
        return True
    name = _dir_name(group_dir)
    return any(
        isinstance(entry, dict)
        and (entry.get("request") or {}).get("recording_group_dir") == name
        for entry in pending.values()
    )


def _read_match(group_dir: str) -> MatchInfo | None:
    path = os.path.join(group_dir, "match_info.ini")
    if not os.path.isfile(path):
        return None
    match = MatchInfo.from_file(path)
    if match is None:
        raise PublicationSaveError(f"Could not read the game selection for {group_dir}")
    return match


# Group statuses after the schedule step (which runs at "combined").
_PAST_SCHEDULE_STEP = frozenset(
    {
        "trimmed",
        "ball_tracking_complete",
        "pipeline_queued_reprocess",
        "pipeline_complete",
        "pipeline_failed",
        "pipeline_cancelled",
        "upload_blocked",
        "complete",
        "archived",
    }
)


@provides(IRecordingSink)
class TTTRecordingSink(IRecordingSink):
    name = "ttt"
    priority = 10

    def __init__(
        self,
        client: Any,
        camera_id: str | None = None,
        cameras: Any = None,
        storage_path: str | None = None,
        machine_id: Any = _UNSET,
        timezone: str | None = None,
        team_id: str = "",
        shared_routing: bool = False,
    ):
        self._timezone = timezone
        self._client = client
        self._storage_path = storage_path
        self._publications_path = (
            os.path.join(storage_path, "ttt", "recording-publications.json")
            if storage_path
            else None
        )
        self._sending_publications: set[str] = set()
        # This install's id (looked up once): the install that downloads a
        # recording holds its footage, so TTT gives it the reels cut from it.
        self._machine_id = machine_id
        if cameras is None:
            from video_grouper.integrations.ttt_cameras import TTTCameraIds

            cameras = TTTCameraIds(None, camera_id)
        # camera name -> TTT camera id, filled by the TTT device link
        self._cameras = cameras
        self._configured_team_id = team_id
        self._shared_routing = shared_routing
        # cameras already logged as having no TTT id (logged once each)
        self._unreported_cameras: set[str] = set()

    @classmethod
    def from_context(cls, context) -> TTTRecordingSink | None:
        if not context.ttt_enabled():
            return None
        shared_team_ids = getattr(context.config.ttt, "shared_team_ids", None)
        return cls(
            context.ttt_client(),
            cameras=context.ttt_cameras(),
            storage_path=context.storage_path,
            timezone=getattr(getattr(context.config, "app", None), "timezone", None),
            team_id=getattr(context.config.ttt, "team_id", ""),
            shared_routing=isinstance(shared_team_ids, list) and bool(shared_team_ids),
        )

    # -- helpers -------------------------------------------------------------

    def _awaits_shared_choice(self, state) -> bool:
        """Shared routing decides this group's team and game: it reached the
        schedule step under shared routing (or is at it now). A group already
        past that step when shared routing was turned on keeps the destination
        it was given then, instead of waiting for a choice that is only ever
        made at that step."""
        return self._shared_routing and (
            state.status not in _PAST_SCHEDULE_STEP or bool(state.ttt_shared_routing)
        )

    async def _signed_in(self) -> bool:
        """The shared session is usable (refreshed when expired), checked off
        the event loop because a refresh is a network call."""
        try:
            return bool(await asyncio.to_thread(self._client.ensure_signed_in))
        except Exception:
            return False

    def _machine(self) -> str | None:
        if self._machine_id is _UNSET:
            from video_grouper.utils.machine_id import machine_id_or_none

            self._machine_id = machine_id_or_none(self._storage_path)
        return self._machine_id

    def _endpoint(self) -> str | None:
        url = getattr(self._client, "api_base_url", None)
        return url if isinstance(url, str) else None

    def _team_id_sync(self, preferred: str | None = None) -> str | None:
        try:
            choices = managed_team_choices(self._client.get_team_assignments())
            return select_recording_team(
                choices, self._configured_team_id if preferred is None else preferred
            )
        except Exception as e:
            logger.warning("TTT: could not read team assignments: %s", e)
            return None

    def _session_id_sync(self, group_dir: str) -> str | None:
        from video_grouper.models import DirectoryState

        scope = DirectoryState(group_dir, strict=True).ttt_recording_scope
        if self._shared_routing and not scope:
            return None
        if scope and scope.get("endpoint") != self._endpoint():
            return None
        team_id = self._team_id_sync(scope.get("team_id") if scope else None)
        if not team_id:
            return None
        sessions = self._client.get_game_sessions(
            team_id=team_id, recording_group_dir=_dir_name(group_dir)
        )
        return sessions[0].get("id") if sessions else None

    # -- port ----------------------------------------------------------------

    async def recording_found(
        self,
        group_dir: str,
        files: list[Any],
        camera: str | None = None,
        *,
        destination_team: str | None = None,
    ) -> None:
        camera_id = self._cameras.id_for(camera)
        if not camera_id:
            # Not registered with TTT (or TTT refused it): its recordings are
            # not reported, rather than reported under another camera's id.
            key = camera or ""
            if key not in self._unreported_cameras:
                self._unreported_cameras.add(key)
                logger.info(
                    "TTT: camera %s has no TTT camera id; its recordings are "
                    "not reported to TTT",
                    camera or "(unnamed)",
                )
            return
        if not files or not await self._signed_in():
            return
        try:
            from video_grouper.models import DirectoryState

            state = DirectoryState(group_dir, strict=True)
            scope = state.ttt_recording_scope
            endpoint = self._endpoint()
            if self._shared_routing and scope and scope.get("endpoint") != endpoint:
                return
            chosen = state.ttt_shared_game
            if chosen:
                if chosen.get("ttt_endpoint") != endpoint or not chosen.get(
                    "ttt_team_id"
                ):
                    return
                if destination_team and destination_team != chosen["ttt_team_id"]:
                    return
                destination_team = chosen["ttt_team_id"]
            elif (
                self._awaits_shared_choice(state) or state.ttt_game_review_required
            ) and not scope:
                return
            if state.ttt_publication_game_id is not None and (
                not scope or scope.get("endpoint") != endpoint
            ):
                return
            if (
                scope
                and scope.get("endpoint") == endpoint
                and scope.get("camera_id") != camera_id
            ):
                logger.warning("TTT: camera changed for registered group %s", group_dir)
                return
            # A late file from an already registered group belongs with its
            # original recording even if the install now uses another team.
            previous_team = (
                scope.get("team_id")
                if scope and scope.get("endpoint") == endpoint
                else None
            )
            if previous_team and destination_team and previous_team != destination_team:
                return
            if previous_team:
                # Only what TTT has not taken yet.
                known = await asyncio.to_thread(state.ttt_registered_files) or set()
                files = [
                    f for f in files if os.path.basename(str(f.file_path)) not in known
                ]
                if not files:
                    return
            team_id = await asyncio.to_thread(
                self._team_id_sync, previous_team or destination_team
            )
            if not team_id:
                return
            file_group = _dir_name(group_dir)
            rows = [self._row(f, file_group, f.start_time, f.end_time) for f in files]
            registered = await asyncio.to_thread(
                self._client.register_recordings,
                camera_id,
                team_id,
                rows,
                self._machine(),
            )
            ttt_id = registered[0].get("id") if registered else None
            if ttt_id:
                scope = (
                    {"endpoint": endpoint, "team_id": team_id, "camera_id": camera_id}
                    if endpoint
                    else None
                )
                await state.set_ttt_recording_id(ttt_id, scope=scope)
                await asyncio.to_thread(
                    state.mark_ttt_registered,
                    [os.path.basename(str(f.file_path)) for f in files],
                )
                logger.info("TTT: registered %d file(s) for %s", len(rows), file_group)
        except Exception as e:
            logger.warning("TTT: registering %s failed: %s", group_dir, e)

    def _row(
        self, file: Any, file_group: str, start: datetime | None, end: datetime | None
    ) -> dict[str, Any]:
        return {
            "file_name": os.path.basename(str(file.file_path)),
            "file_group": file_group,
            # Cameras report it as "size" (the search result the poller keeps as
            # the file's metadata).
            "file_size_bytes": _file_size(file),
            "duration_seconds": None,
            "recording_start": recording_time_iso(start, self._timezone),
            "recording_end": recording_time_iso(end, self._timezone),
        }

    async def confirmed_games(self, group_dir: str) -> ConfirmedGames | None:
        from video_grouper.models import DirectoryState

        state = await asyncio.to_thread(DirectoryState, group_dir, strict=True)
        scope = state.ttt_recording_scope
        if (
            not state.ttt_recording_id
            or not scope
            or scope.get("endpoint") != self._endpoint()
        ):
            return None
        if not await self._signed_in():
            raise ConnectionError("not signed in to Team Tech Tools")
        row = await asyncio.to_thread(
            self._client.get_camera_recording, state.ttt_recording_id
        )
        if not isinstance(row, dict):
            raise ValueError("Team Tech Tools did not return the recording")
        if "confirmed_games" not in row:
            return None  # a version that doesn't know this yet
        confirmed = row["confirmed_games"]
        if confirmed is None:
            return ConfirmedGames()
        return ConfirmedGames(
            confirmed["version"],
            tuple(
                ConfirmedGame(
                    game_id=str(game["game_id"]),
                    team_name=game.get("team_name") or "",
                    opponent_name=game.get("opponent_name") or "",
                    location=game.get("location") or "",
                    start=_time(game.get("start")),
                    end=_time(game.get("end")),
                )
                for game in confirmed["games"]
            ),
        )

    async def register_part(
        self, group_dir: str, part: RecordingPart
    ) -> RegisteredPart:
        from video_grouper.models import DirectoryState

        state = await asyncio.to_thread(DirectoryState, group_dir, strict=True)
        scope = state.ttt_recording_scope
        if (
            not state.ttt_recording_id
            or not scope
            or scope.get("endpoint") != self._endpoint()
        ):
            raise ValueError(f"{group_dir} is not registered with Team Tech Tools")
        # The recording itself keeps its files whole; the other parts only have what
        # was cut for them.
        whole = part.folder == _dir_name(group_dir)
        split_from = {
            "recording_id": state.ttt_recording_id,
            "version": part.version,
            "game_id": part.game_id,
            "start": recording_time_iso(part.start, self._timezone),
            "end": recording_time_iso(part.end, self._timezone),
        }
        rows = []
        for file in state.files.values():
            if file.skip or file.status == "skipped" or not file.start_time:
                continue
            start = file.start_time.replace(tzinfo=None)
            end = (file.end_time or file.start_time).replace(tzinfo=None)
            if start >= part.end or end <= part.start:
                continue
            if not whole:
                start, end = max(start, part.start), min(end, part.end)
            rows.append(
                {**self._row(file, part.folder, start, end), "split_from": split_from}
            )
        if not rows:
            raise ValueError(f"no camera files for the game at {part.start}")
        try:
            answer = await asyncio.to_thread(
                self._client.register_recordings,
                scope["camera_id"],
                scope["team_id"],
                rows,
                self._machine(),
            )
        except TTTApiError as exc:
            if exc.status_code == 409:
                raise SplitConflict(str(exc)) from exc
            raise
        row = answer[0] if answer else {}
        applied = row.get("split_from")
        if not row.get("id") or not isinstance(applied, dict):
            raise ValueError("Team Tech Tools did not take the split")
        return RegisteredPart(str(row["id"]), dict(scope), applied.get("game_id"))

    async def prepare_publication(self, group_dir: str) -> bool:
        from video_grouper.models import DirectoryState

        endpoint = self._endpoint()
        try:
            state = await asyncio.to_thread(DirectoryState, group_dir, strict=True)
            game_id = state.ttt_publication_game_id
            team_id: str | None
            if game_id is None:
                chosen = state.ttt_shared_game
                if chosen:
                    game_id, team_id = chosen.get("game_id"), chosen.get("ttt_team_id")
                    if chosen.get("ttt_endpoint") != endpoint:
                        return False
                else:
                    if state.ttt_game_review_required or (
                        self._awaits_shared_choice(state)
                        and not state.ttt_recording_scope
                    ):
                        return False
                    match = await asyncio.to_thread(_read_match, group_dir)
                    if not match or not (
                        match.full_capture or match.ttt_team_id or match.ttt_endpoint
                    ):
                        return True
                    game_id, team_id = match.ttt_game_id, match.ttt_team_id
                    if match.ttt_endpoint != endpoint:
                        return False
            else:
                team_id = (state.ttt_recording_scope or {}).get("team_id")
            if not game_id or not team_id or not self._publications_path:
                return False
            if len(state.camera_names) > 1:
                return False
            camera = next(iter(state.camera_names), None)
            camera_id = self._cameras.id_for(camera)
            if not camera_id:
                return False
            wanted = [
                file
                for file in state.files.values()
                if not file.skip and file.status != "skipped"
            ]
            if state.ttt_recording_scope:
                # A file found while TTT was unreachable was never registered
                # (TTT inserts on every call, so only the missing ones go).
                known = await asyncio.to_thread(state.ttt_registered_files)
                if known is None:
                    # Registered before files were tracked: take what's there as
                    # registered rather than send them all twice.
                    await asyncio.to_thread(
                        state.mark_ttt_registered,
                        [os.path.basename(str(f.file_path)) for f in wanted],
                    )
                missing = [
                    f
                    for f in wanted
                    if known is not None
                    and os.path.basename(str(f.file_path)) not in known
                ]
                if missing:
                    await self.recording_found(
                        group_dir, missing, camera=camera, destination_team=team_id
                    )
            else:
                await self.recording_found(
                    group_dir, wanted, camera=camera, destination_team=team_id
                )
                state = await asyncio.to_thread(DirectoryState, group_dir, strict=True)
        except (OSError, ValueError) as exc:
            raise PublicationSaveError(
                f"Could not verify the Team Tech Tools destination for {group_dir}"
            ) from exc

        if not state.ttt_recording_id or state.ttt_recording_scope != {
            "endpoint": endpoint,
            "team_id": team_id,
            "camera_id": camera_id,
        }:
            return False
        try:
            row = await asyncio.to_thread(
                self._client.get_camera_recording, state.ttt_recording_id
            )
        except Exception as exc:
            logger.warning("TTT: waiting to verify recording %s: %s", group_dir, exc)
            return False
        if not isinstance(row, dict) or (
            row.get("id"),
            row.get("team_id"),
            row.get("camera_id"),
            row.get("file_group"),
        ) != (
            state.ttt_recording_id,
            team_id,
            camera_id,
            _dir_name(group_dir),
        ):
            return False
        try:
            await state.pin_ttt_publication(game_id)
        except (OSError, ValueError) as exc:
            raise PublicationSaveError(
                f"Could not save the scheduled TTT destination for {group_dir}"
            ) from exc
        return True

    async def progress(self, group_dir: str, report: StepReport) -> bool | None:
        """Best effort: never raises. True once TTT took the report; None when
        this recording has no TTT step to report (more than one camera, or
        registered with another TTT); False otherwise (not registered or not
        signed in yet, or the request failed)."""
        try:
            from video_grouper.models import DirectoryState

            state = DirectoryState(group_dir)
            recording_id = state.ttt_recording_id
            if len(state.camera_names) > 1:
                return None
            if (
                state.ttt_recording_scope
                and state.ttt_recording_scope.get("endpoint") != self._endpoint()
            ):
                return None
            if not recording_id or not await self._signed_in():
                return False
            await asyncio.to_thread(
                lambda: self._client.update_recording_step(
                    recording_id,
                    step_id=report.step_id,
                    step_type=report.step_type,
                    label=report.label,
                    status=report.status,
                    started_at=report.started_at,
                    completed_at=report.completed_at,
                    error=report.error,
                    config=report.config,
                    artifacts=report.artifacts,
                    pipeline_preset=report.pipeline_preset,
                )
            )
            return True
        except Exception as e:
            logger.warning(
                "TTT: step %s for %s failed: %s", report.step_id, group_dir, e
            )
            return False

    def _timeline_payload(
        self, spans: list[CameraSpan]
    ) -> dict[str, list[PlaybackSpan]] | None:
        payload = camera_playback_spans(spans, self._timezone)
        return {"spans": payload} if payload else None

    async def _send_publication(self, request: dict[str, Any]) -> dict[str, Any] | None:
        args = request.copy()
        result = await asyncio.to_thread(
            self._client.auto_match_video,
            args.pop("team_id"),
            args.pop("video_url"),
            args.pop("recorded_at"),
            **args,
        )
        if isinstance(result, dict):
            logger.info(
                "TTT: reported %s: matched=%s %s",
                request["recording_group_dir"],
                result.get("matched"),
                result.get("message", ""),
            )
            return result
        return None

    async def _save_publication(
        self, path: str, endpoint: str, request: dict[str, Any]
    ) -> None:
        scope = (
            endpoint,
            request["team_id"],
            request.get("recording_id") or request["recording_group_dir"],
        )
        key = sha256(json.dumps(scope).encode()).hexdigest()
        entry = {"endpoint": endpoint, "request": request}
        try:
            await asyncio.to_thread(
                Path(path).parent.mkdir, parents=True, exist_ok=True
            )
            await asyncio.to_thread(
                update_json,
                path,
                lambda pending: pending.__setitem__(key, entry),
                strict=True,
            )
        except (OSError, ValueError, TypeError) as e:
            raise PublicationSaveError(
                f"Could not save TTT publication for {request['recording_group_dir']}"
            ) from e
        await self._retry_publication(path, key, entry)

    async def _retry_publication(
        self, path: str, key: str, entry: dict[str, Any]
    ) -> None:
        if (
            key in self._sending_publications
            or entry.get("endpoint") != self._endpoint()
        ):
            return
        self._sending_publications.add(key)
        try:
            pending = await asyncio.to_thread(read_json, path, {})
            if not isinstance(pending, dict) or pending.get(key) != entry:
                return
            request = entry["request"]
            if not await self._signed_in():
                return
            team_id = await asyncio.to_thread(
                self._team_id_sync, request.get("team_id")
            )
            if not team_id:
                return
            result = await self._send_publication({**request, "team_id": team_id})
            # The API stores a registered recording's videos even when it
            # returns matched=false and leaves game assignment to the club.
            if result is None or not isinstance(result.get("matched"), bool):
                logger.warning(
                    "TTT: no publication acknowledgement for %s",
                    request["recording_group_dir"],
                )
                return

            def remove_acknowledged(pending: dict) -> None:
                if pending.get(key) == entry:
                    pending.pop(key)

            await asyncio.to_thread(update_json, path, remove_acknowledged, strict=True)
        except Exception as e:
            logger.warning("TTT: publication %s is still pending: %s", key, e)
        finally:
            self._sending_publications.discard(key)

    async def retry_publications(self) -> None:
        path = self._publications_path
        if not path or not os.path.isfile(path):
            return
        try:
            pending = await asyncio.to_thread(read_json, path, {})
        except OSError as e:
            logger.warning("TTT: could not read pending publications: %s", e)
            return
        if not isinstance(pending, dict):
            logger.error("TTT: pending publications at %s are not a JSON object", path)
            return
        for key, entry in pending.items():
            if isinstance(entry, dict):
                await self._retry_publication(path, key, entry)

    async def published(
        self,
        group_dir: str,
        video_url: str | None,
        recorded_at: datetime,
        full_field_video_url: str | None = None,
        playback_spans: UploadSpans | None = None,
    ) -> bool | None:
        # None: TTT never takes this publication (sending it again is no use).
        if not (video_url or full_field_video_url):
            return None
        checkpoint_required = bool(self._publications_path)
        try:
            from video_grouper.models import DirectoryState

            state = DirectoryState(group_dir, strict=checkpoint_required)
            if len(state.camera_names) > 1:
                logger.warning(
                    "TTT: refusing to attach mixed-camera footage from %s", group_dir
                )
                return None
            scope = state.ttt_recording_scope
            path = self._publications_path if state.ttt_recording_id and scope else None
            checkpoint_required = bool(path)
            registered_endpoint = scope.get("endpoint") if scope else None
            game_id = state.ttt_publication_game_id
            exact_game = game_id is not None
            if exact_game:
                if (
                    not game_id
                    or not path
                    or not registered_endpoint
                    or not scope
                    or not scope.get("team_id")
                ):
                    raise PublicationSaveError(
                        f"Could not preserve the scheduled TTT destination for {group_dir}"
                    )
            else:
                if (
                    state.ttt_shared_game
                    or state.ttt_game_review_required
                    or (self._shared_routing and not scope)
                ):
                    raise PublicationSaveError(
                        f"Choose and verify the Team Tech Tools game for {group_dir}"
                    )
                match = await asyncio.to_thread(_read_match, group_dir)
                if match and (
                    match.full_capture or match.ttt_team_id or match.ttt_endpoint
                ):
                    raise PublicationSaveError(
                        f"The scheduled TTT destination for {group_dir} was not saved before upload"
                    )
                game_id = (match.ttt_game_id or None) if match else None
            queued_unregistered = False
            if path and registered_endpoint and scope:
                # The original destination remains authoritative even if the
                # install changed endpoints or signed out since registration.
                team_id = scope.get("team_id")
            elif (
                self._publications_path
                and self._endpoint()
                and not (scope and registered_endpoint != self._endpoint())
            ):
                # Not registered with TTT (it was unreachable then): still keep
                # the publication in the retry queue, so a TTT outage or a failed
                # send can't let the group complete (and be archived) without it.
                # Its team is resolved when it is sent.
                path = self._publications_path
                registered_endpoint = self._endpoint()
                checkpoint_required = True
                queued_unregistered = True
                team_id = scope.get("team_id") if scope else None
            else:
                if scope and registered_endpoint != self._endpoint():
                    logger.warning(
                        "TTT: recording %s must be registered at this destination before attaching it",
                        group_dir,
                    )
                    return None
                if not await self._signed_in():
                    return False
                team_id = await asyncio.to_thread(
                    self._team_id_sync, scope.get("team_id") if scope else None
                )
            if not team_id and not queued_unregistered:
                return False

            request: dict[str, Any] = {
                "team_id": team_id,
                "video_url": video_url,
                "recorded_at": recording_time_iso(recorded_at, self._timezone),
                "game_id": game_id,
                "full_field_video_url": full_field_video_url,
                "recording_group_dir": _dir_name(group_dir),
            }
            if state.ttt_recording_id:
                request["recording_id"] = state.ttt_recording_id
            if exact_game:
                request["exact_game"] = True
            if playback_spans:
                tracked = self._timeline_payload(playback_spans.get("tracked", []))
                full_field = self._timeline_payload(
                    playback_spans.get("full_field", [])
                )
                if tracked and video_url:
                    request["tracked_playback_timeline"] = tracked
                if full_field and full_field_video_url:
                    request["full_field_playback_timeline"] = full_field
            if path and registered_endpoint:
                # Saved: delivered now or by a later retry.
                await self._save_publication(path, registered_endpoint, request)
                return True
            return await self._send_publication(request) is not None
        except PublicationSaveError:
            raise
        except Exception as e:
            if checkpoint_required:
                raise PublicationSaveError(
                    f"Could not prepare TTT publication for {group_dir}"
                ) from e
            logger.warning("TTT: attaching %s failed: %s", group_dir, e)
            return False

    async def field(
        self, group_dir: str, look: FieldLook, picture: Callable[[], bytes] | None
    ) -> int | None:
        from video_grouper.models import DirectoryState

        state = DirectoryState(group_dir)
        scope = state.ttt_recording_scope
        if (
            not state.ttt_recording_id
            or (scope and scope.get("endpoint") != self._endpoint())
            or not await self._signed_in()
        ):
            return None
        recording_id = state.ttt_recording_id

        async def report(size: int | None, asked: bool) -> dict[str, Any]:
            for pause in (*_FIELD_REPORT_PAUSES, None):
                try:
                    return await asyncio.to_thread(
                        lambda: self._client.report_recording_field(
                            recording_id,
                            state=look.state,
                            points=look.points,
                            width=look.width,
                            height=look.height,
                            picture_bytes=size,
                            asked=asked,
                        )
                    )
                except (TTTApiError, httpx.HTTPError) as e:
                    refused = getattr(e, "status_code", None) or 500
                    if pause is None or refused < 500:
                        raise
                    await asyncio.sleep(pause)
            raise AssertionError("unreachable")

        jpeg = None
        try:
            if picture:
                try:
                    jpeg = await asyncio.to_thread(picture)
                except Exception as e:
                    logger.warning("no picture of the field in %s: %s", group_dir, e)
                    if look.asked:
                        return None
            # Also without a picture: someone has to hear that no field was found.
            answer = await report(len(jpeg) if jpeg else None, look.asked)
            if not jpeg:
                return int(answer.get("wait_seconds") or 0)
            url = answer.get("upload_url")
            if not url:
                return None  # nobody can look at one there
            try:
                await asyncio.to_thread(
                    send_picture, url, answer.get("upload_headers") or {}, jpeg
                )
            except Exception as e:
                logger.warning("TTT: the picture of %s was not sent: %s", group_dir, e)
                # So nobody is offered a picture that isn't there, or told that we wait.
                await report(None, True)
                return None
            return int(answer.get("wait_seconds") or 0)
        except Exception as e:
            logger.warning("TTT: the field of %s was not sent: %s", group_dir, e)
            return None

    async def team_game(self, group_dir: str) -> bool:
        from video_grouper.models import DirectoryState

        try:
            state = await asyncio.to_thread(DirectoryState, group_dir)
        except Exception as e:  # noqa: BLE001 -- unreadable: not shared
            logger.warning("TTT: could not read %s: %s", group_dir, e)
            return False
        scope = state.ttt_recording_scope or {}
        # Pinned by prepare_publication: a registered recording, bound to the
        # game it will be published to, for a team at this endpoint. A game
        # filmed by several cameras is several groups (one per camera), each
        # pinned and published on its own. A single group mixing two cameras'
        # footage is never attached to the game (published() refuses it), so
        # it isn't shared either.
        return bool(
            state.ttt_publication_game_id
            and state.ttt_recording_id
            and scope.get("team_id")
            and scope.get("endpoint")
            and scope.get("endpoint") == self._endpoint()
            and len(state.camera_names) <= 1
        )

    def recording_ref(self, group_dir: str) -> str | None:
        try:
            from video_grouper.models import DirectoryState

            return DirectoryState(group_dir).ttt_recording_id or None
        except Exception:  # noqa: BLE001 -- no state: no id
            return None

    async def video_unavailable(
        self,
        group_dir: str,
        video_url: str,
        reason: str,
        *,
        recording_ref: str | None = None,
    ) -> bool:
        recording_id = recording_ref or self.recording_ref(group_dir)
        if not recording_id or not await self._signed_in():
            return False
        try:
            result = await asyncio.to_thread(
                self._client.mark_recording_video_unavailable,
                recording_id,
                video_url,
                reason,
            )
            # Nothing marked: the video isn't attached in TTT yet. Not recorded,
            # so it is reported again at the next check.
            marked = (result or {}).get("marked") or 0
            logger.info(
                "TTT: %s marked unavailable for %s (%s video(s))",
                video_url,
                _dir_name(group_dir),
                marked,
            )
            return marked > 0
        except Exception as e:
            logger.warning("TTT: marking %s unavailable failed: %s", video_url, e)
            return False

    async def video_available(
        self, group_dir: str, video_url: str, *, recording_ref: str | None = None
    ) -> bool:
        recording_id = recording_ref or self.recording_ref(group_dir)
        if not recording_id or not await self._signed_in():
            return False
        try:
            result = await asyncio.to_thread(
                self._client.mark_recording_video_available, recording_id, video_url
            )
            return result is not None
        except Exception as e:
            logger.warning("TTT: marking %s available failed: %s", video_url, e)
            return False

    async def phases(self, group_dir: str, payload: dict[str, Any]) -> bool:
        fields = phases_to_session_fields(payload)
        return bool(fields) and await self._write_session(group_dir, fields)

    async def phase_verified(self, group_dir: str, phase: str, verdict: str) -> bool:
        column = _VERIFIED_COLUMNS.get(phase)
        if column is None or verdict not in ("correct", "not_correct"):
            return False
        return await self._write_session(group_dir, {column: verdict})

    async def _write_session(self, group_dir: str, fields: dict[str, Any]) -> bool:
        if not await self._signed_in():
            return False
        try:
            session_id = await asyncio.to_thread(self._session_id_sync, group_dir)
            if not session_id:
                logger.info("TTT: no game session for %s", _dir_name(group_dir))
                return False
            await asyncio.to_thread(
                lambda: self._client.update_game_session_phases(session_id, **fields)
            )
            return True
        except Exception as e:
            logger.warning("TTT: game-session update for %s failed: %s", group_dir, e)
            return False


def _file_size(f: Any) -> int | None:
    meta = getattr(f, "metadata", None) or {}
    for key in ("size", "file_size"):
        try:
            value = int(meta[key])
        except (KeyError, TypeError, ValueError):
            continue
        if value > 0:
            return value
    total = getattr(f, "total_size", 0)
    return total if isinstance(total, int) and total > 0 else None
