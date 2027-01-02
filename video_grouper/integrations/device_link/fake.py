"""In-memory IDeviceLink for tests: replies with what it was given and records
every call. Not registered."""

from __future__ import annotations

from typing import Any

from .base import (
    CameraContact,
    CheckInReply,
    CommandReport,
    DeviceCamera,
    DeviceCommand,
    DeviceHealth,
    IDeviceLink,
    StuckDownload,
)


class FakeDeviceLink(IDeviceLink):
    """Each check-in pops the next of ``replies`` (the last one repeats; none
    -> an empty reply that reached the other end). ``errors`` maps a verb to
    the exception it raises -- for proving consumers survive a link that
    breaks its no-raise promise. ``connected`` is what ``can_check_in``
    says."""

    name = "fake"

    def __init__(
        self,
        replies: list[CheckInReply] | None = None,
        *,
        errors: dict[str, BaseException] | None = None,
        registers_cameras: bool = True,
        connected: bool = True,
    ):
        self.can_register_cameras = registers_cameras
        self.connected = connected
        self.replies = list(replies or [])
        self.errors = dict(errors or {})
        self.registered: list[dict[str, Any]] = []
        self.health_reports: list[DeviceHealth | None] = []
        self.contact_reports: list[dict[str, CameraContact] | None] = []
        self.registered_cameras: list[list[DeviceCamera]] = []
        self.camera_ids: dict[str, str] = {}
        # None: stitch_profiles can't say right now.
        self.profiles: dict[str, dict[str, Any]] | None = {}
        self.check_ins = 0
        # next_check_in_seconds of every check-in, in order
        self.announced: list[int] = []
        # ("ack", id) / ("complete", id, result), in call order
        self.command_calls: list[tuple[Any, ...]] = []
        # Outcomes the next acknowledge_command / complete_command calls
        # return, in order, by verb; once used up, "delivered".
        self.command_outcomes: dict[str, list[CommandReport]] = {}
        # Every stuck-download list it was given; False: refuse them (as a
        # link that could not deliver them would).
        self.stuck_reports: list[list[StuckDownload]] = []
        self.accepts_stuck_reports = True
        # Every quota project id it was given; outcomes as for commands,
        # under "report_quota_project".
        self.quota_projects: list[str] = []

    @classmethod
    def from_context(cls, context) -> None:
        return None

    @classmethod
    def replying(
        cls,
        camera_enabled: dict[str, bool] | None = None,
        commands: list[DeviceCommand] | None = None,
        **kwargs: Any,
    ) -> FakeDeviceLink:
        return cls(
            [CheckInReply(camera_enabled, list(commands or []), reached=True)],
            **kwargs,
        )

    def _maybe_raise(self, verb: str) -> None:
        if verb in self.errors:
            raise self.errors[verb]

    @property
    def can_check_in(self) -> bool:
        return self.connected

    async def register(self, capabilities: dict[str, Any]) -> None:
        self.registered.append(dict(capabilities))
        self._maybe_raise("register")

    @property
    def registers_cameras(self) -> bool:
        return self.can_register_cameras

    async def register_cameras(self, cameras: list[DeviceCamera]) -> dict[str, str]:
        self.registered_cameras.append(list(cameras))
        self._maybe_raise("register_cameras")
        return {
            c.name: self.camera_ids[c.name]
            for c in cameras
            if c.name in self.camera_ids
        }

    async def check_in(
        self,
        next_check_in_seconds: int,
        health: DeviceHealth | None = None,
        contacts: dict[str, CameraContact] | None = None,
    ) -> CheckInReply:
        self.check_ins += 1
        self.announced.append(next_check_in_seconds)
        self.health_reports.append(health)
        self.contact_reports.append(contacts)
        self._maybe_raise("check_in")
        if not self.replies:
            return CheckInReply(reached=True)
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]

    async def stitch_profiles(self) -> dict[str, dict[str, Any]] | None:
        self._maybe_raise("stitch_profiles")
        return None if self.profiles is None else dict(self.profiles)

    def _outcome(self, verb: str) -> CommandReport:
        queued = self.command_outcomes.get(verb)
        return queued.pop(0) if queued else "delivered"

    async def acknowledge_command(self, command_id: str) -> CommandReport:
        self.command_calls.append(("ack", command_id))
        self._maybe_raise("acknowledge_command")
        return self._outcome("acknowledge_command")

    async def complete_command(
        self, command_id: str, result: dict[str, Any]
    ) -> CommandReport:
        self.command_calls.append(("complete", command_id, result))
        self._maybe_raise("complete_command")
        return self._outcome("complete_command")

    async def report_quota_project(self, project_id: str) -> CommandReport:
        self.quota_projects.append(project_id)
        self._maybe_raise("report_quota_project")
        return self._outcome("report_quota_project")

    async def report_stuck_downloads(self, downloads: list[StuckDownload]) -> bool:
        self.stuck_reports.append(list(downloads))
        self._maybe_raise("report_stuck_downloads")
        return self.accepts_stuck_reports
