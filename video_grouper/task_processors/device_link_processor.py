"""Keeps this install's device link alive: announce, heartbeat, run commands.

Each tick (every ``link.heartbeat_interval`` seconds): ``register`` this
install's capabilities when it offers to take processing jobs (the link makes
that idempotent), ``heartbeat``, remember which cameras the reply says this
install should poll, then run each command the reply carries -- acknowledge,
execute, report the result. A command is run only once its acknowledgement got
through; a result that did not get through is kept on disk
(``UNSENT_RESULTS_FILE``) and sent again every tick until the other end takes
or refuses it, up to ``UNSENT_RESULT_MAX_AGE``. Last, report the downloads that keep failing here
(``directory_state.list_stuck_downloads``) when that list changed, and hourly
regardless, so a person elsewhere sees a current list and can skip one. The
camera pollers ask :meth:`is_camera_enabled` before every poll.

Talks only to :class:`IDeviceLink`; with TTT off that is the Null link and
every tick is a no-op that leaves every camera enabled.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from collections.abc import Callable
from typing import Any

from ..integrations.device_link import (
    CameraContact,
    DeviceCamera,
    DeviceCommand,
    DeviceHealth,
    HeartbeatReply,
    IDeviceLink,
    StuckDownload,
)
from ..models.directory_state import list_stuck_downloads
from ..utils.atomic_json import read_json, write_json
from ..utils.config import Config
from .base_polling_processor import PollingProcessor

logger = logging.getLogger(__name__)

# Command results the device link could not deliver, kept under the storage
# root until the other end takes them.
UNSENT_RESULTS_FILE = "device_link_unsent_results.json"
# A result still undelivered after this long is given up (logged as an error):
# the command it answers is long stale on the other end by then.
UNSENT_RESULT_MAX_AGE = 7 * 24 * 3600


def job_capabilities(config: Config) -> dict[str, Any]:
    """What this install announces when it takes remote processing jobs.

    An install with no camera yet (setup's camera step was skipped) announces
    no camera rather than failing to start.
    """
    caps: dict[str, Any] = {
        "ffmpeg": True,
        "pipeline": config.pipeline.is_active(),
    }
    if config.cameras:
        caps["camera_type"] = config.camera.type
        caps["camera_ip"] = config.camera.device_ip
    return caps


class DeviceLinkProcessor(PollingProcessor):
    def __init__(
        self,
        storage_path: str,
        config: Config,
        link: IDeviceLink,
        *,
        command_executor: Any = None,
        capabilities: dict[str, Any] | None = None,
        error_tracker: Any = None,
        cameras: Callable[[], list[Any]] | None = None,
    ):
        super().__init__(storage_path, config, link.heartbeat_interval)
        self.link = link
        self.command_executor = command_executor
        # None: this install does not announce itself (takes no remote jobs).
        self.capabilities = capabilities
        # Recent errors, reported with each heartbeat (None: none tracked).
        self.error_tracker = error_tracker
        # This install's camera objects (None: don't register cameras).
        self.cameras = cameras
        # time.monotonic() of the next camera registration attempt, and the
        # wait after the next failure.
        self._next_camera_registration = 0.0
        self._camera_retry = self.CAMERA_REGISTRATION_RETRY
        self._profiles_checked_at: float | None = None
        # camera name -> enabled here. Empty: nothing heard yet, all enabled.
        self._camera_enabled: dict[str, bool] = {}
        # The camera ids the last successful registration returned.
        self._registered_ids: dict[str, str] = {}
        # The stuck-download list the link last took (None: none yet, so the
        # next tick sends one) and time.monotonic() when it took it.
        self._stuck_sent: list[StuckDownload] | None = None
        self._stuck_sent_at = 0.0
        # After a report the link could not deliver, wait this long (monotonic).
        self._stuck_retry_at = 0.0
        # Command results the other end has not taken yet, by command id:
        # {"result": ..., "first_failed": time.time()}. Kept on disk so a
        # restart does not lose them; sent again every tick until taken.
        self._unsent_path = os.path.join(storage_path, UNSENT_RESULTS_FILE)
        self._unsent: dict[str, dict[str, Any]] = self._load_unsent()

    def _health(self) -> DeviceHealth:
        """This install's health for the heartbeat (blocking: psutil samples)."""
        from video_grouper.utils.system_metrics import get_system_metrics
        from video_grouper.version import __version__

        metrics = get_system_metrics()
        tracker = self.error_tracker
        return DeviceHealth(
            cpu_usage_percent=metrics.get("cpu_usage_percent"),
            memory_usage_percent=metrics.get("memory_usage_percent"),
            disk_free_gb=metrics.get("disk_free_gb"),
            uptime_seconds=metrics.get("uptime_seconds"),
            version=__version__,
            last_error=tracker.get_last_error() if tracker else None,
            error_count_24h=tracker.get_error_count_24h() if tracker else None,
        )

    # Cameras rarely change; re-announce hourly so an added camera shows up.
    CAMERA_REGISTRATION_INTERVAL = 3600
    # A failed attempt (camera offline, link refused, no ids back) is retried
    # after this long, doubling up to the hourly interval.
    CAMERA_REGISTRATION_RETRY = 300

    async def _maybe_register_cameras(self) -> None:
        if self.cameras is None or not self.link.registers_cameras:
            return  # nobody to register with: don't even ask the cameras
        now = time.monotonic()
        if now < self._next_camera_registration:
            return
        ids: dict[str, str] = {}
        try:
            described = [d for d in [await _describe(c) for c in self.cameras()] if d]
            if described:
                ids = await self.link.register_cameras(described)
        finally:
            # Every attempt counts, so a failure isn't retried every tick.
            if ids and ids != self._registered_ids:
                # A stuck download sent before its camera had an id was left
                # out of the report: send the list again now it has one.
                self._registered_ids = dict(ids)
                self._stuck_sent = None
            if ids:
                self._camera_retry = self.CAMERA_REGISTRATION_RETRY
                self._next_camera_registration = now + self.CAMERA_REGISTRATION_INTERVAL
            else:
                self._next_camera_registration = now + self._camera_retry
                self._camera_retry = min(
                    self._camera_retry * 2, self.CAMERA_REGISTRATION_INTERVAL
                )

    STITCH_PROFILE_INTERVAL = 3600

    async def _maybe_pull_stitch_profile(self) -> None:
        """Install a stitch profile saved in a web calibration tool at the file
        the local calibration writes, unless a newer local calibration is
        there (see :func:`video_grouper.utils.stitch_remap.local_profile_path`)."""
        now = time.monotonic()
        if (
            self._profiles_checked_at is not None
            and now - self._profiles_checked_at < self.STITCH_PROFILE_INTERVAL
        ):
            return
        self._profiles_checked_at = now
        profiles = await self.link.stitch_profiles()
        if not profiles:
            return
        distinct = {json.dumps(p, sort_keys=True) for p in profiles.values()}
        if len(distinct) > 1:
            # One profile file serves the install; two cameras with different
            # profiles can't both be installed there.
            logger.warning(
                "DEVICE_LINK: cameras %s have different stitch profiles; "
                "not installing either",
                sorted(profiles),
            )
            return
        from video_grouper.utils.stitch_remap import (
            install_pulled_profile,
            local_profile_path,
        )

        outcome = await asyncio.to_thread(
            install_pulled_profile,
            local_profile_path(self.storage_path),
            next(iter(profiles.values())),
        )
        logger.info("DEVICE_LINK: stitch profile from the link: %s", outcome)

    # An unchanged stuck-download list is sent again this often, so the other
    # end can tell the report is current rather than an install gone quiet.
    STUCK_DOWNLOADS_REFRESH = 3600
    # A report the link could not deliver is tried again after this long, not
    # every tick (an older TTT without the route answers 404 for good).
    STUCK_DOWNLOADS_RETRY = 300

    async def _maybe_report_stuck_downloads(self) -> None:
        # The account gate camera registration uses: with nobody signed in to
        # report to (TTT off, signed out), the list isn't even read.
        if not self.link.registers_cameras:
            self._stuck_sent = None  # signing in again sends it at once
            return
        now = time.monotonic()
        if now < self._stuck_retry_at:
            return
        entries = await asyncio.to_thread(list_stuck_downloads, self.storage_path)
        stuck = [_stuck_download(e) for e in entries]
        if (
            stuck == self._stuck_sent
            and now - self._stuck_sent_at < self.STUCK_DOWNLOADS_REFRESH
        ):
            return
        if await self.link.report_stuck_downloads(stuck):
            self._stuck_sent, self._stuck_sent_at = stuck, now
            self._stuck_retry_at = 0.0
        else:
            self._stuck_retry_at = now + self.STUCK_DOWNLOADS_RETRY

    def is_camera_enabled(self, camera_name: str) -> bool:
        """False only when the link said this camera is not polled here."""
        return self._camera_enabled.get(camera_name, True)

    async def discover_work(self) -> None:
        """One tick. Called again after ``poll_interval`` whatever happens.

        Each step runs on its own: one that raises is logged and the rest
        (above all the heartbeat and its commands) still run. The stuck
        downloads go last, so a skip command run this tick is in the report."""
        if self.capabilities is not None:
            await self._step("register", self.link.register(self.capabilities))
        await self._step("camera registration", self._maybe_register_cameras())
        await self._step("stitch profile pull", self._maybe_pull_stitch_profile())
        reply = await self._step("heartbeat", self._heartbeat())
        if reply is not None:
            self._apply_camera_state(reply)
            await self._step("unsent command results", self._resend_results())
            for command in reply.commands:
                await self._step(f"command {command.id}", self._run_command(command))
        await self._step("stuck downloads report", self._maybe_report_stuck_downloads())

    async def _heartbeat(self) -> HeartbeatReply:
        health = await asyncio.to_thread(self._health)
        return await self.link.heartbeat(health, self._camera_contacts())

    def _camera_contacts(self) -> dict[str, CameraContact]:
        """By camera name, whether this install reached each camera on its
        latest poll. A camera this install doesn't poll, or hasn't polled yet
        since start-up, is left out."""
        if self.cameras is None:
            return {}
        contacts: dict[str, CameraContact] = {}
        for camera in self.cameras():
            reachable = getattr(camera, "reachable", None)
            if isinstance(reachable, bool):
                contacts[camera.name] = CameraContact(reachable=reachable)
        return contacts

    async def _step(self, name: str, coro: Any) -> Any:
        try:
            return await coro
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("DEVICE_LINK: %s raised; the other steps still run", name)
            return None

    def _apply_camera_state(self, reply: HeartbeatReply) -> None:
        new_state = reply.camera_enabled
        if new_state is None or new_state == self._camera_enabled:
            return
        for name, was_enabled in self._camera_enabled.items():
            if was_enabled and not new_state.get(name, True):
                logger.info("DEVICE_LINK: camera %s disabled on this machine", name)
        self._camera_enabled = dict(new_state)

    async def _run_command(self, command: DeviceCommand) -> None:
        ack = await self.link.acknowledge_command(command.id)
        if ack != "delivered":
            # Not acknowledged, so not run. On "retry" the other end still has
            # it pending and offers it again on a later heartbeat; on
            # "refused" it does not know it, and nobody would get the result.
            logger.warning(
                "DEVICE_LINK: command %s (%s) not acknowledged (%s); not run",
                command.id,
                command.type,
                ack,
            )
            return
        if self.command_executor is None:
            result = {"success": False, "message": "Command executor not available"}
        else:
            try:
                result = await self.command_executor.execute(command)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                # Acknowledged commands are not offered again, so a failure
                # must still be reported or the other end waits forever.
                logger.exception("DEVICE_LINK: command %s raised", command.id)
                result = {
                    "success": False,
                    "message": f"{command.type} failed: {type(e).__name__}: {e}"[:500],
                }
        await self._send_result(command.id, result)

    async def _send_result(self, command_id: str, result: dict[str, Any]) -> None:
        outcome = await self.link.complete_command(command_id, result)
        if outcome == "retry":
            logger.warning(
                "DEVICE_LINK: result of command %s not delivered; kept to send again",
                command_id,
            )
            self._unsent[command_id] = {"result": result, "first_failed": time.time()}
            self._save_unsent()
        elif outcome == "refused":
            logger.error(
                "DEVICE_LINK: result of command %s refused by the other end; dropped: %s",
                command_id,
                result,
            )

    async def _resend_results(self) -> None:
        """Send again every result the other end has not taken yet."""
        if not self._unsent:
            return
        changed = False
        for command_id, entry in list(self._unsent.items()):
            outcome = await self.link.complete_command(command_id, entry["result"])
            if outcome == "delivered":
                logger.info(
                    "DEVICE_LINK: delivered the result of command %s", command_id
                )
            elif outcome == "refused":
                logger.error(
                    "DEVICE_LINK: result of command %s refused by the other end; "
                    "dropped: %s",
                    command_id,
                    entry["result"],
                )
            elif time.time() - entry["first_failed"] > UNSENT_RESULT_MAX_AGE:
                logger.error(
                    "DEVICE_LINK: result of command %s undelivered for over %d days; "
                    "given up: %s",
                    command_id,
                    UNSENT_RESULT_MAX_AGE // 86400,
                    entry["result"],
                )
            else:
                continue  # still "retry": keep it for the next tick
            del self._unsent[command_id]
            changed = True
        if changed:
            self._save_unsent()

    def _load_unsent(self) -> dict[str, dict[str, Any]]:
        data = read_json(self._unsent_path, default={})
        if not isinstance(data, dict):
            return {}
        return {
            str(k): v
            for k, v in data.items()
            if isinstance(v, dict)
            and isinstance(v.get("result"), dict)
            and isinstance(v.get("first_failed"), int | float)
        }

    def _save_unsent(self) -> None:
        write_json(self._unsent_path, self._unsent)


def _text(value: Any) -> str | None:
    return None if value is None else str(value)


def _stuck_download(entry: dict[str, Any]) -> StuckDownload:
    """One ``list_stuck_downloads`` entry as the port's StuckDownload."""
    return StuckDownload(
        camera=_text(entry.get("camera")) or None,
        group=str(entry.get("group") or ""),
        file_name=str(entry.get("file_name") or ""),
        recorded_at=_text(entry.get("start_time")),
        failed_attempts=int(entry.get("failed_attempts") or 0),
        error=_text(entry.get("last_error")),
        last_failed_at=_text(entry.get("last_failed_at")),
    )


async def _describe(camera: Any) -> DeviceCamera | None:
    """How ``camera`` identifies itself (None when it can't say: offline, or
    no serial number -- registration is keyed on the serial)."""
    try:
        info = await camera.get_device_info()
    except Exception as e:
        logger.debug("DEVICE_LINK: no device info for %s: %s", camera.name, e)
        return None
    serial = (info or {}).get("serial_number") or ""
    if not serial:
        return None
    return DeviceCamera(
        name=camera.name,
        serial=str(serial),
        camera_type=str(getattr(getattr(camera, "config", None), "type", "") or ""),
        model=(info or {}).get("model") or None,
        mac_address=(info or {}).get("mac_address") or None,
    )
