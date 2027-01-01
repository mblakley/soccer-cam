"""The camera password kept by Team Tech Tools, for the camera setup and settings pages.

Only for someone signed in to Team Tech Tools whose account has it. Cameras are matched by
serial number. The password never goes to a page and is never logged: what goes wrong is
logged by its kind and HTTP status only. Signed out, offline, refused or rate-limited, every
call says there is nothing there, and the pages work as they do without it.
"""

import logging
from dataclasses import dataclass

from video_grouper.api_integrations.ttt_api import TTTApiClient

logger = logging.getLogger(__name__)

NAME = "Team Tech Tools"
USING = f"Using the password saved in {NAME}."
#: What to say after saving, by the ``ttt_password`` in the address.
SAID = {
    "saved": f"The camera password is also saved to {NAME}.",
    "used": USING,
    "failed": f"The camera password couldn't be saved to {NAME}.",
}


@dataclass(frozen=True)
class SharedCamera:
    """A camera as Team Tech Tools has it."""

    camera_id: str
    serial: str
    has_password: bool


def _failed(what: str, exc: Exception) -> None:
    # Never the exception's text: an answer could repeat what was sent.
    status = getattr(exc, "status_code", None)
    logger.info("TTT: could not %s (%s %s)", what, type(exc).__name__, status or "")


def cameras(api: TTTApiClient | None) -> list[SharedCamera] | None:
    """The cameras of the signed-in camera manager; None when this isn't available."""
    try:
        # Signed in as the device link means it. Not ``has_session``: a sign-in that
        # can't be renewed would be signed out by asking, just by opening a page.
        if api is None or not api.has_sync() or not api.ensure_signed_in():
            return None
        return [
            SharedCamera(
                str(row["camera_id"]),
                str(row.get("serial") or ""),
                row.get("has_password") is True,
            )
            for row in api.get_live_stream_setup()["cameras"]
        ]
    except Exception as exc:
        _failed("list cameras", exc)
        return None


def match(found: list[SharedCamera] | None, serial: str) -> SharedCamera | None:
    """The one camera with this serial number. Some cameras report all zeros, which
    says nothing about which one it is."""
    serial = (serial or "").strip()
    if not serial.strip("0"):
        return None
    same = [camera for camera in found or [] if camera.serial.strip() == serial]
    return same[0] if len(same) == 1 else None


def find(api: TTTApiClient | None, serial: str) -> SharedCamera | None:
    return match(cameras(api), serial) if serial else None


def fetch(api: TTTApiClient | None, camera: SharedCamera | None) -> str:
    """The saved password, or ""."""
    if api is None or camera is None or not camera.has_password:
        return ""
    try:
        return str(api.get_camera_password(camera.camera_id)["password"])
    except Exception as exc:
        _failed("get a camera password", exc)
        return ""


def save(api: TTTApiClient | None, camera: SharedCamera | None, password: str) -> bool:
    if api is None or camera is None or not password:
        return False
    try:
        api.save_camera_password(camera.camera_id, password)
    except Exception as exc:
        _failed("save a camera password", exc)
        return False
    return True


def remove(api: TTTApiClient | None, camera: SharedCamera | None) -> bool:
    if api is None or camera is None:
        return False
    try:
        api.delete_camera_password(camera.camera_id)
    except Exception as exc:
        _failed("remove a camera password", exc)
        return False
    return True
