"""No device link (TTT off): nothing is sent, every camera stays enabled, no
commands ever arrive and no change counters either."""

from __future__ import annotations

from typing import Any

from video_grouper.integrations.registry import NULL_PRIORITY, provides

from ..base import (
    CameraContact,
    CheckInReply,
    CommandReport,
    DeviceCamera,
    DeviceHealth,
    IDeviceLink,
    StuckDownload,
)


@provides(IDeviceLink)
class NullDeviceLink(IDeviceLink):
    name = "none"
    priority = NULL_PRIORITY

    @classmethod
    def from_context(cls, context) -> NullDeviceLink:
        return cls()

    @property
    def can_check_in(self) -> bool:
        return False  # nobody to check in with

    async def register(self, capabilities: dict[str, Any]) -> None:
        return None

    @property
    def registers_cameras(self) -> bool:
        return False  # nobody to register them with

    async def register_cameras(self, cameras: list[DeviceCamera]) -> dict[str, str]:
        return {}

    async def check_in(
        self,
        next_check_in_seconds: int,
        health: DeviceHealth | None = None,
        contacts: dict[str, CameraContact] | None = None,
    ) -> CheckInReply:
        return CheckInReply()

    async def stitch_profiles(self) -> dict[str, dict[str, Any]] | None:
        return {}

    # No commands ever arrive here; a report has nobody to go to.
    async def acknowledge_command(self, command_id: str) -> CommandReport:
        return "refused"

    async def complete_command(
        self, command_id: str, result: dict[str, Any]
    ) -> CommandReport:
        return "refused"

    async def report_quota_project(self, project_id: str) -> CommandReport:
        return "retry"  # nobody to tell

    async def report_stuck_downloads(self, downloads: list[StuckDownload]) -> bool:
        return False  # nobody to tell
