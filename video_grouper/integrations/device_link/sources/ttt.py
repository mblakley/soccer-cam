"""Team Tech Tools device link.

=====================  ===================================================
port                   TTT client call(s)
=====================  ===================================================
register(capabilities) register_service(machine_name, capabilities), once
                       it returns an id; only while signed in
register_cameras       register_device(machine_id, machine_name, cameras)
check_in(next, health, check_in({p_machine_id, p_service_id,
         contacts)      p_next_check_in_seconds, p_health, p_cameras}):
                       one call to the address the session names, never
                       to TTT's API. On {registered: false}:
                       register_device(machine_id, machine_name, the last
                       described cameras or none), then check_in again.
stitch_profiles        get_camera_config(camera_id) per camera; None
                       (can't say) when signed out or any lookup failed
report_quota_project   set_youtube_quota_project(project_id), while signed in
acknowledge_command    acknowledge_command(command_id)
complete_command       complete_command(command_id, result)
report_stuck_downloads report_stuck_downloads(machine_id, rows)
                                                  if machine_id + signed in
=====================  ===================================================

The check-in reports every camera id this install has (``p_cameras``), with
``reachable`` only for a camera it polls and has polled since start-up: TTT
returns commands and enablement only for the cameras reported, and has already
left out commands addressed to another install. Stuck downloads are sent under
each camera's TTT id; one whose camera has no id here is left out.

"Signed in" is ``ensure_signed_in`` (an expired access token is renewed
first) plus a session that names where to check in (``has_sync``). Signed out,
a check-in sends nothing and reports no news. ``camera_id`` is each id in the
shared ``TTTCameraIds`` (the registered ids, else ``[TTT] camera_id``);
``machine_name`` is ``[TTT] machine_name`` or the host name; ``machine_id`` is
this computer's stable id (``utils.machine_id``), looked up once. Every call is
caught and logged on its own, so a failing call never reaches the caller.
"""

from __future__ import annotations

import asyncio
import logging
import math
import platform
from dataclasses import asdict
from datetime import datetime
from typing import Any

from video_grouper.api_integrations.ttt_api import TTTApiClient
from video_grouper.integrations.registry import provides
from video_grouper.integrations.ttt_recording_time import recording_time_iso

from ..base import (
    CameraContact,
    CheckInReply,
    CommandReport,
    DeviceCamera,
    DeviceCommand,
    DeviceHealth,
    IDeviceLink,
    StuckDownload,
)

logger = logging.getLogger(__name__)

# The most cameras one check-in takes (the other end dedupes and caps there).
MAX_REPORTED_CAMERAS = 64

_UNSET = object()

# What PUT /device-link/stuck-downloads accepts; a longer error is cut, an
# entry with a longer name would fail the whole list and is left out.
_MAX_STUCK_DOWNLOADS = 500
_MAX_GROUP_DIR = 128
_MAX_FILE_NAME = 255
_MAX_ERROR = 500

# HTTP answers to a command report that mean the server will never take it
# (the command is unknown, gone, or already settled, or the report is
# malformed). Anything else (no answer, a server error, auth) may get through
# later, so it is "retry".
_REFUSED_STATUSES = frozenset({400, 404, 409, 410, 422})


def _report_failed(verb: str, command_id: str, error: Exception) -> CommandReport:
    status = getattr(error, "status_code", None)
    if status in _REFUSED_STATUSES:
        logger.error(
            "TTT: server refused to %s command %s (HTTP %s): %s",
            verb,
            command_id,
            status,
            error,
        )
        return "refused"
    logger.warning(
        "TTT: could not %s command %s, will try again: %s", verb, command_id, error
    )
    return "retry"


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number >= 0 else None


def _version(value: Any) -> int | None:
    """A change counter from the reply (None: absent or not a number)."""
    if isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _iso_or_none(value: str | None) -> str | None:
    """``value`` as it is when it parses as an ISO time, else None. state.json
    holds naive local times; no time zone is invented for them."""
    if not value:
        return None
    try:
        datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return str(value)


@provides(IDeviceLink)
class TTTDeviceLink(IDeviceLink):
    name = "ttt"
    priority = 10

    def __init__(
        self,
        client: Any,
        ttt_config: Any,
        storage_path: str | None = None,
        machine_id: Any = _UNSET,
        camera_ids: Any = None,
        timezone: str | None = None,
    ):
        self._timezone = timezone
        self._client = client
        self._ttt_config = ttt_config
        self._storage_path = storage_path
        if camera_ids is None:
            from video_grouper.integrations.ttt_cameras import TTTCameraIds

            camera_ids = TTTCameraIds(
                storage_path, getattr(ttt_config, "camera_id", "") or None
            )
        # camera name -> TTT camera id (shared with the TTT recording sink)
        self._cameras = camera_ids
        self._machine_id = machine_id
        self._service_id: str | None = None
        # The cameras last described to register_cameras, for registering the
        # machine again when TTT no longer knows it.
        self._described: list[DeviceCamera] = []
        # The last stuck-downloads report failed (logged once until it works).
        self._stuck_report_failing = False
        # The last check-in failed (logged once until one works).
        self._check_in_failing = False

    @classmethod
    def from_context(cls, context) -> TTTDeviceLink | None:
        if not context.ttt_enabled():
            return None
        return cls(
            context.ttt_client(),
            context.config.ttt,
            context.storage_path,
            camera_ids=context.ttt_cameras(),
            timezone=getattr(getattr(context.config, "app", None), "timezone", None),
        )

    def _machine(self) -> str | None:
        if self._machine_id is _UNSET:
            if not self._storage_path:
                self._machine_id = None  # nowhere to keep a stable id
                return None
            try:
                from video_grouper.utils.machine_id import get_or_create_machine_id

                self._machine_id = get_or_create_machine_id(self._storage_path)
            except Exception:
                self._machine_id = None
        return self._machine_id

    async def _signed_in(self) -> bool:
        """The shared session is usable (refreshed when expired), checked off
        the event loop because a refresh is a network call."""
        try:
            return bool(await asyncio.to_thread(self._client.ensure_signed_in))
        except Exception:
            return False

    @property
    def can_check_in(self) -> bool:
        """A machine id, a session, and an address to check in at (no
        network)."""
        try:
            return (
                self._machine() is not None
                and bool(self._client.has_session())
                and bool(self._client.has_sync())
            )
        except Exception:
            return False

    def _machine_name(self) -> str:
        return getattr(self._ttt_config, "machine_name", "") or platform.node()

    # ------------------------------------------------------------------
    # register
    # ------------------------------------------------------------------

    async def register(self, capabilities: dict[str, Any]) -> None:
        if self._service_id is not None:
            return
        if not await self._signed_in():
            logger.debug("TTT: not signed in, service registration deferred")
            return
        machine_name = self._machine_name()
        try:
            result = await asyncio.to_thread(
                self._client.register_service, machine_name, capabilities
            )
            self._service_id = result.get("id") if result else None
            logger.info(
                "TTT_JOBS: registered service as '%s' (id=%s)",
                machine_name,
                self._service_id,
            )
        except Exception as exc:
            logger.error("TTT_JOBS: failed to register service: %s", exc)

    @property
    def registers_cameras(self) -> bool:
        """A machine id and a session to register with (no network)."""
        try:
            return self._machine() is not None and bool(self._client.has_session())
        except Exception:
            return False

    async def register_cameras(self, cameras: list[DeviceCamera]) -> dict[str, str]:
        """POST /device-link/register: this machine + its cameras (keyed on
        serial by TTT), ids remembered for the recording sink."""
        cameras = [c for c in cameras if c.serial]
        if cameras:
            self._described = list(cameras)
        machine_id = self._machine()
        if not cameras or not machine_id or not await self._signed_in():
            return {}
        return await self._register_device(machine_id, cameras) or {}

    async def _register_device(
        self, machine_id: str, cameras: list[DeviceCamera]
    ) -> dict[str, str] | None:
        """Register this machine with ``cameras`` (may be none). The ids TTT
        gave the cameras; None when the call failed."""
        try:
            result = await asyncio.to_thread(
                self._client.register_device,
                machine_id,
                self._machine_name(),
                [
                    {
                        "name": c.name,
                        "serial": c.serial,
                        "camera_type": c.camera_type,
                        "model": c.model,
                        "mac_address": c.mac_address,
                    }
                    for c in cameras
                ],
            )
        except Exception as e:
            logger.warning("TTT: device registration failed: %s", e)
            return None
        rows = (result or {}).get("cameras", [])
        for row in rows:
            if row.get("error"):
                logger.warning(
                    "TTT: camera %s (%s) not registered: %s",
                    row.get("name"),
                    row.get("serial"),
                    row["error"],
                )
        ids = {
            str(row["name"]): str(row["camera_id"])
            for row in rows
            if row.get("name") and row.get("camera_id") and not row.get("error")
        }
        self._cameras.update(ids)
        if ids:
            logger.info("TTT: registered %d camera(s): %s", len(ids), sorted(ids))
        return ids

    # ------------------------------------------------------------------
    # check-in
    # ------------------------------------------------------------------

    async def check_in(
        self,
        next_check_in_seconds: int,
        health: DeviceHealth | None = None,
        contacts: dict[str, CameraContact] | None = None,
    ) -> CheckInReply:
        machine_id = self._machine()
        if not machine_id or not self.can_check_in or not await self._signed_in():
            return CheckInReply()  # no news: keep the last camera state
        ids = self._cameras.all_ids()
        body: dict[str, Any] = {
            "p_machine_id": machine_id,
            "p_next_check_in_seconds": int(next_check_in_seconds),
            "p_health": (
                {k: v for k, v in asdict(health).items() if v is not None}
                if health
                else {}
            ),
            "p_cameras": self._camera_reports(ids, contacts or {}),
        }
        if self._service_id:
            body["p_service_id"] = self._service_id
        data = await self._post_check_in(body)
        if data is not None and data.get("registered") is False:
            # TTT doesn't know this machine (yet, or any more): register it,
            # with the cameras last described here (or none), and check in
            # again.
            logger.info("TTT: this install is not registered; registering it")
            registered = await self._register_device(machine_id, self._described)
            if registered is None:
                return CheckInReply()
            ids = self._cameras.all_ids()
            body["p_cameras"] = self._camera_reports(ids, contacts or {})
            data = await self._post_check_in(body)
            if data is not None and data.get("registered") is False:
                logger.warning("TTT: check-in still finds no registered machine")
                return CheckInReply()
        if data is None:
            return CheckInReply()
        if data.get("throttled"):
            wait = _number(data.get("retry_after_seconds"))
            logger.debug("TTT: check-in throttled; next in %ss", wait)
            return CheckInReply(retry_after=wait if wait is not None else 15.0)
        return self._reply(data, ids)

    @staticmethod
    def _sent_as(data: dict[str, Any]) -> str | None:
        account = data.get(TTTApiClient.CHECK_IN_ACCOUNT_KEY)
        return account if isinstance(account, str) and account else None

    async def _post_check_in(self, body: dict[str, Any]) -> dict[str, Any] | None:
        try:
            data = await asyncio.to_thread(self._client.check_in, body)
        except Exception as e:
            log = logger.debug if self._check_in_failing else logger.warning
            log("TTT: check-in failed: %s", e)
            self._check_in_failing = True
            return None
        if self._check_in_failing:
            logger.info("TTT: check-in works again")
        self._check_in_failing = False
        return data if isinstance(data, dict) else None

    @staticmethod
    def _camera_reports(
        ids: dict[str, str], contacts: dict[str, CameraContact]
    ) -> list[dict[str, Any]]:
        """Every camera id this install has, with ``reachable`` only for a
        camera it polls and has polled since start-up (TTT times it); one
        with no contact here is reported without a claim either way. The
        camera id configured without a name (``""``) is this install's only
        camera.

        Each camera id goes once (two local names for one camera: reachable
        if either reached it), and at most ``MAX_REPORTED_CAMERAS`` -- the
        most the check-in takes."""
        reports: dict[str, dict[str, Any]] = {}
        for name, camera_id in ids.items():
            if not camera_id:
                continue
            contact = contacts.get(name)
            if contact is None and name == "" and len(contacts) == 1:
                contact = next(iter(contacts.values()))
            entry = reports.setdefault(camera_id, {"camera_id": camera_id})
            if contact is not None:
                entry["reachable"] = entry.get("reachable", False) or contact.reachable
        if len(reports) > MAX_REPORTED_CAMERAS:
            logger.warning(
                "TTT: %d cameras; the check-in reports the first %d",
                len(reports),
                MAX_REPORTED_CAMERAS,
            )
        return list(reports.values())[:MAX_REPORTED_CAMERAS]

    def _reply(self, data: dict[str, Any], ids: dict[str, str]) -> CheckInReply:
        names = {camera_id: name for name, camera_id in ids.items()}
        camera_enabled: dict[str, bool] = {}
        for entry in data.get("cameras") or []:
            if not isinstance(entry, dict):
                continue
            camera_id = str(entry.get("camera_id") or "")
            # This install's name for it; the id configured without a name
            # goes by TTT's name for the camera.
            name = names.get(camera_id) or str(entry.get("camera_name") or "")
            if name:
                camera_enabled[name] = bool(entry.get("enabled"))
        commands = [
            DeviceCommand(
                id=str(cmd["id"]),
                type=cmd.get("command_type") or "",
                parameters=cmd.get("parameters") or {},
                camera=names.get(str(cmd.get("camera_id") or "")) or None,
            )
            for cmd in data.get("commands") or []
            if isinstance(cmd, dict) and cmd.get("id")
        ]
        if commands:
            logger.info("TTT: Found %d pending command(s)", len(commands))
        return CheckInReply(
            camera_enabled=camera_enabled,
            commands=commands,
            work_version=_version(data.get("work_version")),
            schedule_version=_version(data.get("schedule_version")),
            reached=True,
            account=self._sent_as(data),
        )

    # ------------------------------------------------------------------
    # commands
    # ------------------------------------------------------------------

    async def stitch_profiles(self) -> dict[str, dict[str, Any]] | None:
        """GET /device-link/camera-config per registered camera ->
        ``stitch_profile`` (set in TTT's calibration tool). None when signed
        out or any camera's lookup failed: a partial answer could miss the
        profile that changed, or disagree with the one that wasn't read."""
        if not await self._signed_in():
            return None
        profiles: dict[str, dict[str, Any]] = {}
        complete = True
        for name, camera_id in self._cameras.all_ids().items():
            try:
                config = await asyncio.to_thread(
                    self._client.get_camera_config, camera_id
                )
            except Exception as e:
                logger.warning("TTT: camera config for %s failed: %s", camera_id, e)
                complete = False
                continue
            profile = (config or {}).get("stitch_profile")
            if isinstance(profile, dict):
                profiles[name] = profile
        return profiles if complete else None

    async def acknowledge_command(self, command_id: str) -> CommandReport:
        try:
            await asyncio.to_thread(self._client.acknowledge_command, command_id)
        except Exception as e:
            return _report_failed("acknowledge", command_id, e)
        logger.debug("TTT: Acknowledged command %s", command_id)
        return "delivered"

    async def complete_command(
        self, command_id: str, result: dict[str, Any]
    ) -> CommandReport:
        try:
            await asyncio.to_thread(self._client.complete_command, command_id, result)
        except Exception as e:
            return _report_failed("complete", command_id, e)
        logger.debug("TTT: Completed command %s", command_id)
        return "delivered"

    # ------------------------------------------------------------------
    # stuck downloads
    # ------------------------------------------------------------------

    def _stuck_rows(self, downloads: list[StuckDownload]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for d in downloads:
            # No camera name (an old entry): the install's only camera, if it
            # has just one (id_for(None) decides).
            camera_id = self._cameras.id_for(d.camera)
            if not camera_id:
                continue  # TTT knows no camera to list it under
            if not (0 < len(d.group) <= _MAX_GROUP_DIR) or not (
                0 < len(d.file_name) <= _MAX_FILE_NAME
            ):
                continue
            rows.append(
                {
                    "camera_id": camera_id,
                    "group_dir": d.group,
                    "file_name": d.file_name,
                    "recorded_at": recording_time_iso(d.recorded_at, self._timezone),
                    "failed_attempts": max(0, int(d.failed_attempts or 0)),
                    "error_message": str(d.error)[:_MAX_ERROR] if d.error else None,
                    "last_failed_at": _iso_or_none(d.last_failed_at),
                }
            )
        return rows[:_MAX_STUCK_DOWNLOADS]  # oldest first: the most overdue

    async def report_quota_project(self, project_id: str) -> CommandReport:
        """PUT /youtube/quota-project. A 404 means TTT doesn't offer this (yet):
        nothing to say about it."""
        if not await self._signed_in():
            return "retry"
        try:
            await asyncio.to_thread(self._client.set_youtube_quota_project, project_id)
        except Exception as e:
            status = getattr(e, "status_code", None)
            if status in (400, 422):
                logger.warning("TTT: the YouTube quota project id was refused")
                return "refused"
            log = logger.debug if status == 404 else logger.warning
            log("TTT: could not send the YouTube quota project id: %s", e)
            return "retry"
        logger.info("TTT: sent the YouTube quota project id")
        return "delivered"

    async def report_stuck_downloads(self, downloads: list[StuckDownload]) -> bool:
        """PUT /device-link/stuck-downloads: replaces this machine's list."""
        machine_id = self._machine()
        if not machine_id or not await self._signed_in():
            return False
        rows = self._stuck_rows(downloads)
        try:
            await asyncio.to_thread(
                self._client.report_stuck_downloads, machine_id, rows
            )
        except Exception as e:
            # The processor tries again later until it works: say so once.
            log = logger.debug if self._stuck_report_failing else logger.warning
            log("TTT: reporting stuck downloads failed: %s", e)
            self._stuck_report_failing = True
            return False
        if self._stuck_report_failing:
            logger.info("TTT: reporting stuck downloads works again")
        self._stuck_report_failing = False
        logger.debug("TTT: reported %d stuck download(s)", len(rows))
        return True
