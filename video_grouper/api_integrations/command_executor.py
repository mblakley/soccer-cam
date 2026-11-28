"""Executes remote commands received over the device link (IDeviceLink).

Commands are validated before execution. Soccer-cam only executes
commands it understands and considers safe.

Every result is ``{"success": bool, "message": str}`` and ``success`` is True
only when the command actually did what it names. A command this application
does not handle is answered ``success: False`` -- never acknowledged as done."""

import asyncio
import logging

from video_grouper.integrations.device_link import DeviceCommand
from video_grouper.models.directory_state import SkipDownloadError, skip_download

logger = logging.getLogger(__name__)

# Commands this application runs.
SUPPORTED_COMMANDS = {"skip_download"}

# Command names the device link may still send that this application does
# not handle. Camera control (restart, start/stop recording) and on-camera file
# deletion go from the camera manager's phone straight to the camera's own API
# on the local network; they are not this application's job. The names stay
# recognised so a server that still queues one gets a clear refusal
# ("<name> is not handled by this application") rather than "unknown command".
# Until 2026-11-28 these four logged a line and reported success without doing
# anything.
NOT_SUPPORTED_COMMANDS = {
    "restart",
    "start_recording",
    "stop_recording",
    "delete_old_files",
}


class CommandExecutor:
    """Validates and executes remote commands from the device link."""

    def __init__(self, app):
        """
        Args:
            app: SoccerCamApp instance (for camera/processor access)
        """
        self.app = app

    async def execute(self, command: DeviceCommand) -> dict:
        """Execute a command and return the result.

        Returns:
            dict with success: bool, message: str. ``success`` is False for a
            command this application does not run (recognised or not).
        """
        cmd_type = command.type
        params = command.parameters

        if cmd_type in NOT_SUPPORTED_COMMANDS:
            return _not_supported(cmd_type)
        if cmd_type not in SUPPORTED_COMMANDS:
            return {"success": False, "message": f"Unknown command: {cmd_type}"}

        try:
            if cmd_type == "skip_download":
                return await self._skip_download(params, command.camera)
        except Exception as e:
            logger.error("Command execution failed [%s]: %s", cmd_type, e)
            return {"success": False, "message": str(e)}
        # Listed as supported with no code above to run it: still not a success.
        return _not_supported(cmd_type)

    async def _skip_download(self, params: dict, camera: str | None = None) -> dict:
        """Give up on a download that keeps failing, for a person in TTT.

        The same ``skip_download`` the dashboard's Skip button runs, recorded
        as ``TTT: <requested_by>``. ``parameters``: ``group_dir``,
        ``file_name``, ``requested_by``, optional ``reason`` (and the
        ``machine_id`` the device link already matched to this install).
        """
        # machine_id: the device link already matched it to this install; a
        # command without one was not addressed to an install and is refused.
        required = ("machine_id", "group_dir", "file_name", "requested_by")
        values = {
            k: params.get(k).strip() if isinstance(params.get(k), str) else ""
            for k in required
        }
        missing = [k for k in required if not values[k]]
        if missing:
            return {
                "success": False,
                "message": f"skip_download is missing {', '.join(missing)}",
            }
        storage_path = getattr(self.app, "storage_path", None)
        if not storage_path:
            return {"success": False, "message": "No storage folder to skip in"}
        reason = params.get("reason")
        try:
            result = await asyncio.to_thread(
                skip_download,
                storage_path,
                values["group_dir"],
                values["file_name"],
                by=f"TTT: {_one_line(values['requested_by'], 100)}",
                reason=_one_line(str(reason), 200) if reason is not None else None,
                # Only what this install listed as stuck, on the camera the
                # command was sent for.
                require_failing=True,
                camera=camera,
            )
        except SkipDownloadError as e:
            return {"success": False, "message": str(e)}
        if result.changed:
            message = (
                f"Skipped {result.file_name} in {result.group} "
                f"(was {result.previous_status})"
            )
        else:
            message = f"{result.file_name} in {result.group} was already skipped"
        return {"success": True, "message": message, "changed": result.changed}


def _not_supported(cmd_type: str) -> dict:
    """The failed result for a command this application does not handle."""
    logger.warning(
        "Remote command %s refused: not handled by this application", cmd_type
    )
    return {
        "success": False,
        "message": f"{cmd_type} is not handled by this application",
    }


def _one_line(text: str, limit: int) -> str:
    """``text`` without control characters (no forged log lines), on one line,
    at most ``limit`` characters."""
    cleaned = "".join(ch if ch.isprintable() else " " for ch in text)
    return " ".join(cleaned.split())[:limit]
