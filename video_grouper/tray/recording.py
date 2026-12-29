"""Whether the camera records, for the tray's Pause / Resume Recording."""

import sys

import httpx
from PyQt6.QtGui import QColor, QIcon, QPainter

from video_grouper.utils.config import CameraConfig

# The menu waits for the answer, so a camera that is switched off must not take long.
TIMEOUT = httpx.Timeout(10.0, connect=5.0)

# How the icon's menu is opened.
CLICK = "click" if sys.platform == "darwin" else "right-click"
TOOLTIP = "Soccer-Cam: recording is paused"
PAUSED = (
    "Recording is paused",
    f"The camera won't record your next game. Before the game, {CLICK} the "
    "Soccer-Cam icon and click Resume Recording.",
)
# Of the menu item, by what the camera answered; None before its first answer.
LABELS = {
    None: "Recording: asking the camera...",
    "on": "Pause Recording",
    "paused": "Resume Recording",
    "automatic": "Recording: the camera switches it by itself",
    "unknown": "Recording: the camera doesn't answer",
}


async def ask_camera(
    config: CameraConfig, storage_path: str, enable: bool | None
) -> tuple[str, str]:
    """The camera's recording state (see ``read_recording``) and what to tell the
    person. ``enable`` switches recording first; None only reads it."""
    # The camera code is only needed for this, not to start the tray.
    from video_grouper.cameras.reolink import ReolinkCamera
    from video_grouper.cameras.reolink_setup import read_recording, set_recording

    camera = ReolinkCamera(
        config, storage_path, client=httpx.AsyncClient(timeout=TIMEOUT)
    )
    if enable is None:
        return await read_recording(camera), ""
    done, message = await set_recording(camera, enable)
    if not done:
        return "", message
    return "on" if enable else "paused", message


def paused_icon(icon: QIcon) -> QIcon:
    """``icon`` with a pause sign in its corner."""
    picture = icon.pixmap(64, 64)  # or the largest one it has
    size = picture.width()
    half = size // 2
    bar = max(half // 4, 1)
    painter = QPainter(picture)
    painter.fillRect(half, half, half, half, QColor("#c62828"))
    for left in (half // 2 - bar - bar // 2, half // 2 + bar // 2):
        painter.fillRect(half + left, half + bar, bar, half - 2 * bar, QColor("white"))
    painter.end()
    return QIcon(picture)
