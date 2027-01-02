"""Keeps this install's device link alive: announce, check in, run commands.

Each tick: ``register`` this install's capabilities when it offers to take
processing jobs (the link makes that idempotent), register its cameras when the
set it describes changed, ``check_in``, remember which cameras the reply says
this install should poll, record the reply's change counters in the shared
:class:`RemoteChanges` (the pollers fetch remote work and the schedule only
when those move), then run each command the reply carries -- acknowledge,
execute, report the result. A command is run only once its acknowledgement got
through; a result that did not get through is kept on disk
(``UNSENT_RESULTS_FILE``) and sent again every tick until the other end takes
or refuses it, up to ``UNSENT_RESULT_MAX_AGE``. The stitch profile is pulled at
the first check-in and whenever the work counter moves. The id of the user's own
YouTube quota project is sent when there is one and it (or the account) changed.
Last, the downloads that
keep failing here (``directory_state.list_stuck_downloads``) are reported when
that list changed. A stitch-profile pull or a camera registration that did not
fully work is tried again after a wait, without waiting for another change. The camera pollers ask :meth:`is_camera_enabled` before
every poll.

When the next tick comes is adaptive (:meth:`next_interval`), and each
check-in tells the other end that interval, so it knows when to expect the
next:

- ``ACTIVE_INTERVAL`` (60 s) while something is going on: local work in
  progress (``busy``), command results still to send, a command or a counter
  change on the last check-in, or a scheduled game from
  ``GAME_LEAD_SECONDS`` before its start until its end (``in_game_window``).
- Otherwise idle: ``IDLE_FIRST_INTERVAL`` (120 s), times ``IDLE_BACKOFF`` after
  each check-in in a row that changed nothing, up to ``IDLE_MAX_INTERVAL``
  (300 s).
- A local action asks for a check-in at once
  (:meth:`RemoteChanges.request_check_in`), no sooner than
  ``MIN_CHECK_IN_SPACING`` after the last.
- A throttled check-in waits what the other end asked.
- Nobody to check in with (signed out, TTT off): no call at all; the processor
  wakes every ``IDLE_MAX_INTERVAL`` or when asked, and looks again.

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
    WORK,
    CameraContact,
    CheckInReply,
    DeviceCamera,
    DeviceCommand,
    DeviceHealth,
    IDeviceLink,
    RemoteChanges,
    StuckDownload,
)
from ..integrations.device_link.changes import KEEP_ACCOUNT
from ..models.directory_state import list_stuck_downloads
from ..utils.atomic_json import read_json, write_json
from ..utils.config import Config
from ..utils.youtube_quota_project import user_quota_project
from ..utils.youtube_upload import YOUTUBE_DIR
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
        changes: RemoteChanges | None = None,
        busy: Callable[[], bool] | None = None,
        in_game_window: Callable[[], bool] | None = None,
    ):
        super().__init__(storage_path, config, self.IDLE_FIRST_INTERVAL)
        self.link = link
        # Shared with the pollers: the reply's change counters go here, and
        # local actions ask for a check-in through it.
        self.changes = changes if changes is not None else RemoteChanges()
        # Local work in progress (a job, reel or clip claimed or processing).
        self.busy = busy
        # A scheduled game is near or on (from the locally cached schedule).
        self.in_game_window = in_game_window
        # The idle interval the next idle tick waits; grows while nothing
        # changes.
        self._idle_interval = float(self.IDLE_FIRST_INTERVAL)
        # The last check-in carried a command or a counter change.
        self._recent_activity = False
        # Seconds the next wait must last at least (throttled), else None.
        self._retry_after: float | None = None
        # time.monotonic() of the last check-in the other end answered.
        self._last_check_in: float | None = None
        self._clock = time.monotonic
        self.command_executor = command_executor
        # None: this install does not announce itself (takes no remote jobs).
        self.capabilities = capabilities
        # Recent errors, reported with each check-in (None: none tracked).
        self.error_tracker = error_tracker
        # This install's camera objects (None: don't register cameras).
        self.cameras = cameras
        # time.monotonic() of the next camera description, of the next
        # registration attempt after a failure, and the wait after the next
        # failure.
        self._next_camera_description = 0.0
        self._next_camera_registration = 0.0
        self._camera_retry = self.CAMERA_REGISTRATION_RETRY
        # The camera set last registered (None: none yet this run).
        self._registered_cameras: list[DeviceCamera] | None = None
        # When the stitch profile is due: at the first answered check-in,
        # when the work counter moves, and after a failed pull (doubling wait).
        self._profiles_watch = self.changes.watch(WORK, clock=lambda: self._clock())
        # camera name -> enabled here. Empty: nothing heard yet, all enabled.
        self._camera_enabled: dict[str, bool] = {}
        # The camera ids the last successful registration returned.
        self._registered_ids: dict[str, str] = {}
        # The account of the last check-in that reached the other end.
        self._account: str | None = None
        # (account, project id) the link has taken or refused for good, and
        # when one it could not take now is tried again.
        self._quota_settled: tuple[str | None, str] | None = None
        self._quota_tried: tuple[str | None, str] | None = None
        self._quota_retry_at = 0.0
        # The stuck-download list the link last took (None: none yet, so the
        # next tick sends one).
        self._stuck_sent: list[StuckDownload] | None = None
        # After a report the link could not deliver, wait this long (monotonic).
        self._stuck_retry_at = 0.0
        # Command results the other end has not taken yet, by command id:
        # {"result": ..., "first_failed": time.time()}. Kept on disk so a
        # restart does not lose them; sent again every tick until taken.
        self._unsent_path = os.path.join(storage_path, UNSENT_RESULTS_FILE)
        self._unsent: dict[str, dict[str, Any]] = self._load_unsent()

    # Set by the app when this install follows the games confirmed at the other end.
    can_split_recordings = False

    def _health(self) -> DeviceHealth:
        """This install's health for the check-in (blocking: psutil samples)."""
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
            can_split_recordings=self.can_split_recordings or None,
        )

    # Cadence (seconds); see the module docstring.
    ACTIVE_INTERVAL = 60
    IDLE_FIRST_INTERVAL = 120
    IDLE_BACKOFF = 1.5
    IDLE_MAX_INTERVAL = 300
    # The other end takes one check-in per 15 s; a "check in now" waits that
    # long after the last.
    MIN_CHECK_IN_SPACING = 15
    # A game window opens this long before a scheduled start.
    GAME_LEAD_SECONDS = 30 * 60

    # The cameras are asked to describe themselves (a local call, no request to
    # the other end) this often; they are registered only when what they say
    # changed.
    CAMERA_DESCRIBE_INTERVAL = 300
    # A failed registration (link refused, no ids back) is retried after this
    # long, doubling up to CAMERA_REGISTRATION_RETRY_MAX.
    CAMERA_REGISTRATION_RETRY = 300
    CAMERA_REGISTRATION_RETRY_MAX = 3600

    async def _maybe_register_cameras(self) -> None:
        if self.cameras is None or not self.link.registers_cameras:
            self._registered_cameras = None  # signing in again registers them
            return  # nobody to register with: don't even ask the cameras
        now = self._clock()
        if now < self._next_camera_description:
            return
        self._next_camera_description = now + self.CAMERA_DESCRIBE_INTERVAL
        described = [d for d in [await _describe(c) for c in self.cameras()] if d]
        if not described:
            return  # offline (at the field): nothing new to say
        if described == self._registered_cameras:
            return
        if now < self._next_camera_registration:
            return
        ids = await self.link.register_cameras(described)
        if ids and ids != self._registered_ids:
            # A stuck download sent before its camera had an id was left out
            # of the report: send the list again now it has one.
            self._registered_ids = dict(ids)
            self._stuck_sent = None
        if not ids or any(camera.name not in ids for camera in described):
            # Refused, or a camera got no id (registered only in part): try
            # again after a wait, not only once what the cameras say changes.
            self._next_camera_registration = now + self._camera_retry
            self._camera_retry = min(
                self._camera_retry * 2, self.CAMERA_REGISTRATION_RETRY_MAX
            )
            # Asked again at the retry, not only at the next description.
            self._next_camera_description = self._next_camera_registration
            return
        self._registered_cameras = described
        self._camera_retry = self.CAMERA_REGISTRATION_RETRY
        self._next_camera_registration = 0.0

    async def _maybe_pull_stitch_profile(self, reply: CheckInReply) -> None:
        """Install a stitch profile saved in a web calibration tool at the file
        the local calibration writes, unless a newer local calibration is
        there (see :func:`video_grouper.utils.stitch_remap.local_profile_path`).
        Pulled at the first check-in the other end answers and whenever the
        work counter moves (a saved profile moves it); a pull that failed is
        tried again after a wait doubling up to ten minutes. The counter is
        recorded as seen only once the profile is installed (or there is none
        to install)."""
        if not reply.reached or not self._profiles_watch.due():
            return
        try:
            profiles = await self.link.stitch_profiles()
        except Exception:
            self._profiles_watch.failed()
            raise
        if profiles is None:
            logger.info("DEVICE_LINK: stitch profile not available now; retrying")
            self._profiles_watch.failed()
            return
        if not profiles:
            self._profiles_watch.done()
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
            self._profiles_watch.done()  # nothing to retry until it changes
            return
        from video_grouper.utils.stitch_remap import (
            install_pulled_profile,
            local_profile_path,
        )

        try:
            outcome = await asyncio.to_thread(
                install_pulled_profile,
                local_profile_path(self.storage_path),
                next(iter(profiles.values())),
            )
        except Exception:
            self._profiles_watch.failed()
            raise
        self._profiles_watch.done()
        logger.info("DEVICE_LINK: stitch profile from the link: %s", outcome)

    # A quota project id the link could not take is tried again after this long.
    QUOTA_PROJECT_RETRY = 3600

    async def _maybe_report_quota_project(self) -> None:
        """Send the id of the user's own YouTube quota project when it, or the
        signed-in account, changed (and once after start-up)."""
        if not self.link.registers_cameras:  # the same account gate
            self._quota_settled = self._quota_tried = None
            return
        project_id = await asyncio.to_thread(
            user_quota_project, os.path.join(self.storage_path, YOUTUBE_DIR)
        )
        if project_id is None:
            return
        key = (self._account, project_id)
        now = self._clock()
        if key == self._quota_settled or (
            key == self._quota_tried and now < self._quota_retry_at
        ):
            return
        if await self.link.report_quota_project(project_id) == "retry":
            self._quota_tried = key
            self._quota_retry_at = now + self.QUOTA_PROJECT_RETRY
        else:
            self._quota_settled = key

    # A report the link could not deliver is tried again after this long, not
    # every tick.
    STUCK_DOWNLOADS_RETRY = 300

    async def _maybe_report_stuck_downloads(self) -> None:
        """Send the stuck-download list when it changed since the link last
        took it (and once after start-up or a sign-in)."""
        # The account gate camera registration uses: with nobody signed in to
        # report to (TTT off, signed out), the list isn't even read.
        if not self.link.registers_cameras:
            self._stuck_sent = None  # signing in again sends it at once
            return
        now = self._clock()
        if now < self._stuck_retry_at:
            return
        entries = await asyncio.to_thread(list_stuck_downloads, self.storage_path)
        stuck = [_stuck_download(e) for e in entries]
        if stuck == self._stuck_sent:
            return
        if await self.link.report_stuck_downloads(stuck):
            self._stuck_sent = stuck
            self._stuck_retry_at = 0.0
        else:
            self._stuck_retry_at = now + self.STUCK_DOWNLOADS_RETRY

    def is_camera_enabled(self, camera_name: str) -> bool:
        """False only when the link said this camera is not polled here."""
        return self._camera_enabled.get(camera_name, True)

    # ------------------------------------------------------------------
    # Cadence
    # ------------------------------------------------------------------

    def _active(self) -> bool:
        """Something is going on that the other end may need to hear about
        (or answer) soon. Local only: no request."""
        if self._unsent or self._recent_activity:
            return True
        for check in (self.busy, self.in_game_window):
            if check is None:
                continue
            try:
                if check():
                    return True
            except Exception:
                logger.debug("DEVICE_LINK: activity check raised", exc_info=True)
        return False

    def next_interval(self) -> int:
        """Seconds until the next check-in, as it will be announced."""
        if self._active():
            return self.ACTIVE_INTERVAL
        return int(round(self._idle_interval))

    def _after_check_in(
        self, reply: CheckInReply, changed: bool, was_idle: bool
    ) -> None:
        self._recent_activity = bool(reply.commands) or changed
        if not reply.reached:
            return
        self._last_check_in = self._clock()
        if was_idle and not self._recent_activity:
            # An idle check-in that changed nothing grows the next idle wait.
            self._idle_interval = min(
                self._idle_interval * self.IDLE_BACKOFF, self.IDLE_MAX_INTERVAL
            )
        else:
            # Activity: the next idle stretch starts over.
            self._idle_interval = float(self.IDLE_FIRST_INTERVAL)

    async def _run(self) -> None:
        """Tick, then wait for the planned interval or a "check in now"."""
        while not self._shutdown_event.is_set():
            try:
                await self.discover_work()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("DEVICE_LINK: tick raised")
            await self._wait()

    async def _wait(self) -> None:
        if self._retry_after is not None:
            wait, self._retry_after = self._retry_after, None
            await asyncio.sleep(max(1.0, wait))
            return
        if not self.link.can_check_in:
            wait = float(self.IDLE_MAX_INTERVAL)
        else:
            wait = float(self.poll_interval)
        if await self.changes.wait_for_check_in_request(wait):
            # Asked to check in now: not sooner than the other end takes it.
            if self._last_check_in is not None:
                spacing = self.MIN_CHECK_IN_SPACING - (
                    self._clock() - self._last_check_in
                )
                if spacing > 0:
                    await asyncio.sleep(spacing)
            # Whatever the user did may want a quick answer: start idling over.
            self._idle_interval = float(self.IDLE_FIRST_INTERVAL)

    async def discover_work(self) -> None:
        """One tick.

        Each step runs on its own: one that raises is logged and the rest
        (above all the check-in and its commands) still run. The stuck
        downloads go last, so a skip command run this tick is in the report.
        With nobody to check in with, nothing is sent at all."""
        if not self.link.can_check_in:
            self._stuck_sent = None
            self._registered_cameras = None
            self._profiles_watch.reset()
            # Signed out: the next account's counters start a new generation,
            # whoever it is. (Local only: nothing is fetched while signed out.)
            self.changes.note(None, None, account=None)
            return
        if self.capabilities is not None:
            await self._step("register", self.link.register(self.capabilities))
        await self._step("camera registration", self._maybe_register_cameras())
        was_idle = not self._active()
        interval = self.next_interval()
        answered = await self._step("check-in", self._check_in(interval))
        reply = answered if answered is not None else CheckInReply()
        self.poll_interval = interval
        if reply.retry_after is not None:
            self._retry_after = reply.retry_after
        # The counters are the account's the check-in was sent as; a reply that
        # never reached the other end says nothing about the account.
        changed = self.changes.note(
            reply.work_version,
            reply.schedule_version,
            account=reply.account if reply.reached else KEEP_ACCOUNT,
        )
        if answered is not None:
            self._apply_camera_state(reply)
            await self._step("unsent command results", self._resend_results())
            for command in reply.commands:
                await self._step(f"command {command.id}", self._run_command(command))
        await self._step("stitch profile pull", self._maybe_pull_stitch_profile(reply))
        if reply.reached:
            self._account = reply.account
        await self._step("quota project report", self._maybe_report_quota_project())
        self._after_check_in(reply, changed, was_idle)
        if self._recent_activity:
            # A command or a change just arrived: follow up within a minute.
            self.poll_interval = min(self.poll_interval, self.ACTIVE_INTERVAL)
        await self._step("stuck downloads report", self._maybe_report_stuck_downloads())

    async def _check_in(self, interval: int) -> CheckInReply:
        health = await asyncio.to_thread(self._health)
        return await self.link.check_in(interval, health, self._camera_contacts())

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

    def _apply_camera_state(self, reply: CheckInReply) -> None:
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
            # it pending and offers it again on a later check-in; on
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
