"""IDeviceLink: this install's live link to whoever manages it remotely.

The app announces what this install can do (``register``), checks in
(``check_in``, saying when it will check in next), and runs the commands the
reply carries, acknowledging each before it runs and reporting its result after
(``acknowledge_command`` / ``complete_command``). The reply also says which of
this install's cameras it should be polling (a camera can be moved to another
computer remotely) and carries two change counters, one for remote work and one
for the schedule, so the app fetches those only when they changed. The app also
reports the downloads that keep failing here (``report_stuck_downloads``), so a
person elsewhere can give up on one.

Best-effort throughout: no method raises, and with nobody on the other end the
reply says nothing (every camera stays enabled, no commands, no counters). A
command report says whether it got through (``CommandReport``), so a result the
other end did not receive can be sent again instead of being lost.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal

from video_grouper.integrations.registry import Provider

# What became of a command report (an acknowledgement or a result):
#   "delivered": the other end has it.
#   "retry":     it did not get through now (network, server error, signed
#                out); send it again later.
#   "refused":   the other end will never take it (e.g. it no longer knows the
#                command); sending it again is pointless.
CommandReport = Literal["delivered", "retry", "refused"]


@dataclass(frozen=True)
class DeviceCommand:
    """A remote command for this install (``type`` e.g. ``"skip_download"``)."""

    id: str
    type: str
    parameters: dict[str, Any] = field(default_factory=dict)
    camera: str | None = None  # the camera it targets, when known


@dataclass(frozen=True)
class DeviceCamera:
    """One of this install's cameras, as it identifies itself."""

    name: str
    serial: str
    camera_type: str
    model: str | None = None
    # Read from the camera itself: with the serial, evidence that this install
    # actually has the camera (a printed serial alone isn't enough to join it).
    mac_address: str | None = None


@dataclass(frozen=True)
class CheckInReply:
    # camera name -> enabled on this install. None: no news this time (keep
    # what you knew). A camera missing from the map is enabled.
    camera_enabled: dict[str, bool] | None = None
    commands: list[DeviceCommand] = field(default_factory=list)
    # Change counters: each moves when something the app fetches changed on
    # the other end (remote work / the schedule). None: no news.
    work_version: int | None = None
    schedule_version: int | None = None
    # The other end asked for no check-in sooner than this many seconds (the
    # check-in was too soon after the last; nothing was recorded).
    retry_after: float | None = None
    # The other end took the check-in (False: signed out, unreachable, or it
    # failed; the reply then says nothing).
    reached: bool = False
    # The account the check-in was sent as (the session it carried), when the
    # link can tell. The counters are that account's: another account's equal
    # sum is not the same state (RemoteChanges starts a new generation).
    account: str | None = None


@dataclass(frozen=True)
class DeviceHealth:
    """How this install is doing, sent with each check-in. Every field is
    optional; a link sends what it knows how to store."""

    cpu_usage_percent: float | None = None
    memory_usage_percent: float | None = None
    disk_free_gb: float | None = None
    uptime_seconds: int | None = None
    version: str | None = None
    last_error: str | None = None
    error_count_24h: int | None = None
    active_job_count: int | None = None
    queue_depth: int | None = None
    # It makes a video of each game confirmed at the other end, and follows a
    # single confirmed game.
    can_split_recordings: bool | None = None


@dataclass(frozen=True)
class CameraContact:
    """Whether this install could reach one of its cameras, as its camera
    poller last found it (no extra call to the camera). Away from this
    install's network -- at a game, on its battery -- a camera is unreachable
    and that is normal, so this is reported as a fact, not as a fault. No
    timestamp is sent: the other end times reports by its own clock, since
    this computer's clock can be wrong."""

    reachable: bool  # the latest poll reached the camera


@dataclass(frozen=True)
class StuckDownload:
    """A download that keeps failing and holds up its camera's watermark, as
    ``directory_state.list_stuck_downloads`` finds it. A person elsewhere can
    give up on it with a ``skip_download`` command."""

    camera: str | None  # this install's camera name (None: not recorded)
    group: str  # the recording group directory's name
    file_name: str
    recorded_at: str | None = None  # the recording's start, local ISO time
    failed_attempts: int = 0
    error: str | None = None  # the last failure
    last_failed_at: str | None = None  # local ISO time


class IDeviceLink(Provider, ABC):
    @property
    def can_check_in(self) -> bool:
        """Whether :meth:`check_in` can reach anyone right now (cheap, no
        network): signed in, with somewhere to check in. When False the caller
        makes no call at all until something changes locally."""
        return True

    @abstractmethod
    async def register(self, capabilities: dict[str, Any]) -> None:
        """Announce this install and what it can do. Idempotent: once it has
        succeeded, later calls do nothing; until then each call retries."""

    @property
    def registers_cameras(self) -> bool:
        """Whether :meth:`register_cameras` can do anything right now (cheap,
        no network). When False the caller doesn't ask the cameras to describe
        themselves at all."""
        return True

    @abstractmethod
    async def register_cameras(self, cameras: list[DeviceCamera]) -> dict[str, str]:
        """Make this install and its cameras known; idempotent. Returns the
        link's id for each camera by name ({} when it can't say right now)."""

    @abstractmethod
    async def check_in(
        self,
        next_check_in_seconds: int,
        health: DeviceHealth | None = None,
        contacts: dict[str, CameraContact] | None = None,
    ) -> CheckInReply:
        """Check in, saying when the next check-in will come (the other end
        counts this install as online until then, plus a grace period). The
        reply carries camera state, commands and the change counters.
        ``contacts`` is, by camera name, what this install knows about reaching
        each camera it polls; a camera missing from it (not polled here, or not
        polled yet since start-up) is reported without a claim either way.
        One call: an install the other end does not know yet is registered and
        checked in again inside it."""

    @abstractmethod
    async def stitch_profiles(self) -> dict[str, dict[str, Any]] | None:
        """Stitch profiles saved for this install's cameras elsewhere (e.g. a
        web calibration tool), by camera name; cameras without one are absent.
        None when it can't say right now (signed out, a camera's lookup
        failed): the caller asks again later rather than taking "none"."""

    @abstractmethod
    async def acknowledge_command(self, command_id: str) -> CommandReport:
        """Tell the other end a command was received (before it runs). The
        caller runs the command only once this is ``"delivered"``."""

    @abstractmethod
    async def complete_command(
        self, command_id: str, result: dict[str, Any]
    ) -> CommandReport:
        """Report a command's result (``{"success": bool, "message": str}``).
        On ``"retry"`` the caller keeps the result and sends it again."""

    @abstractmethod
    async def report_quota_project(self, project_id: str) -> CommandReport:
        """Tell the other end the id of the user's own YouTube quota project.
        ``"refused"``: it will not take this id; ``"retry"``: not now (signed
        out, unreachable, or it does not offer this)."""

    @abstractmethod
    async def report_stuck_downloads(self, downloads: list[StuckDownload]) -> bool:
        """Replace the other end's list of this install's stuck downloads with
        ``downloads`` (``[]`` clears it). True once it has them; False when it
        could not take them right now (the caller sends them again)."""
