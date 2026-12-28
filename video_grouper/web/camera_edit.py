"""Changing one camera's address, sign-in or sound, from Settings."""

import html
import logging
from pathlib import Path
from urllib.parse import quote

from fastapi import APIRouter, Form, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse, Response

from video_grouper.utils.config import CameraConfig, Config, load_config, save_config
from video_grouper.web import camera_names, chrome
from video_grouper.web.setup.router import CAMERA_TEST_JS, test_connection

logger = logging.getLogger(__name__)

PATH = "/config/camera"
_CSS = """
#camera-form > label { display: block; margin-top: 16px; }
#camera-form > label > input { display: block; max-width: 460px; }
#camera-form .row { margin-top: 24px; }
"""
_BACK = "/config#sec-camera"
#: After saving, what to say when the camera's sound isn't as chosen yet.
SOUND_SAID = {
    "recording": "Your camera is recording right now. Soccer-Cam will change the "
    "sound setting when recording stops.",
    "unreachable": "Couldn't reach your camera. Soccer-Cam will change the sound "
    "setting the next time it's connected.",
    "failed": "Your camera didn't accept the sound setting. Change it in your "
    "camera's own app.",
}
_PASSWORD_AGAIN = (
    "Enter the camera's password. You can't use the saved password when you change "
    "the address or username."
)


def _password(camera: CameraConfig, address: str, username: str, typed: str) -> str:
    """The one to sign in with, or "". The saved one goes only to the address and
    user name it was saved with, never to another device."""
    same = (address, username) == (camera.device_ip, camera.username)
    return typed or (camera.password if same else "")


async def _match_sound(camera: CameraConfig, storage: Path) -> str:
    """What became of making the camera's sound match (``SoundOutcome``)."""
    from video_grouper.cameras import (  # noqa: F401
        create_camera,
        dahua,
        discovery,
        reolink,
    )

    if not await discovery.anything_answers(camera.device_ip):
        return "unreachable"
    device = create_camera(camera, str(storage))
    try:
        return await device.match_sound() or "failed"
    finally:
        await device.close()


def _render(
    camera: CameraConfig,
    address: str,
    username: str,
    problem: str = "",
    *,
    can_save: bool = False,
) -> str:
    name = html.escape(camera_names.shown(camera.name))
    said = f'<p class="err" role="alert">{html.escape(problem)}</p>' if problem else ""
    if can_save:
        said += (
            '<p><button class="btn btn-secondary" type="submit" name="anyway" '
            'value="1">Save anyway</button></p>'
        )
    body = (
        '<main class="shell shell--narrow"><h1>Camera settings</h1>'
        f'<p class="muted">{name}</p>'
        f'<form method="post" action="{PATH}" id="camera-form" data-test="{PATH}/test">'
        f'<input type="hidden" name="name" value="{html.escape(camera.name)}">'
        "<label>Camera address"
        '<input name="camera_ip" id="camera-ip" type="text" spellcheck="false" '
        f'value="{html.escape(address)}" required></label>'
        "<label>Username"
        '<input name="camera_username" id="camera-username" type="text" '
        f'spellcheck="false" value="{html.escape(username)}" required></label>'
        "<label>Password"
        '<input name="camera_password" id="camera-password" type="password" value="" '
        'autocomplete="new-password">'
        '<span class="hint">Leave blank to keep the saved password.</span></label>'
        '<div class="row"><button type="button" class="btn btn-secondary" id="test-btn">'
        'Test connection</button><span id="test-result" class="hint" role="status">'
        "</span></div>"
        '<div><input type="hidden" name="record_sound" value="false">'
        '<label class="row"><input id="record-sound" type="checkbox" '
        'name="record_sound" value="true"'
        f"{' checked' if camera.record_sound else ''}>Record sound</label>"
        '<p class="hint">When this is on, Soccer-Cam makes sure your camera records '
        f"sound.</p></div>{said}"
        f'<div class="row"><a class="btn btn-ghost" href="{_BACK}">Cancel</a>'
        '<button class="btn" type="submit">Save</button></div></form></main>'
        + CAMERA_TEST_JS
    )
    return chrome.page("Camera settings", body, active="/config", extra_css=_CSS)


def build_router(config_path: Path) -> APIRouter:
    router = APIRouter()

    def _find(name: str) -> tuple[Config, CameraConfig]:
        config = load_config(config_path)
        camera = next((c for c in config.cameras if c.name == name), None)
        if camera is None:
            raise HTTPException(status_code=404, detail="camera not found")
        return config, camera

    @router.get(PATH, response_class=HTMLResponse)
    def change(name: str) -> HTMLResponse:
        _, camera = _find(name)
        return HTMLResponse(_render(camera, camera.device_ip, camera.username))

    @router.post(f"{PATH}/test")
    async def test(
        name: str = Form(...),
        camera_ip: str = Form(""),
        camera_username: str = Form(""),
        camera_password: str = Form(""),
    ) -> dict:
        _, camera = _find(name)
        address, username = camera_ip.strip(), camera_username.strip()
        if not address:
            return {"ok": False, "message": "Enter the camera's address first."}
        password = _password(camera, address, username, camera_password)
        if not password:
            return {"ok": False, "message": _PASSWORD_AGAIN}
        return await test_connection(address, username, password)

    @router.post(PATH, response_class=HTMLResponse)
    async def save(
        name: str = Form(...),
        camera_ip: str = Form(...),
        camera_username: str = Form(...),
        camera_password: str = Form(""),
        record_sound: bool | None = Form(None),
        anyway: bool = Form(False),
    ) -> Response:
        _, camera = _find(name)
        address, username = camera_ip.strip(), camera_username.strip()
        password = _password(camera, address, username, camera_password)
        sound = camera.record_sound if record_sound is None else record_sound
        new_sound = sound != camera.record_sound
        camera.record_sound = sound  # shown again if this can't be saved
        if not password:
            page = _render(camera, address, username, _PASSWORD_AGAIN)
            return HTMLResponse(page, status_code=422)
        new_sign_in = (address, username, password) != (
            camera.device_ip,
            camera.username,
            camera.password,
        )
        if not new_sign_in and not new_sound:
            return RedirectResponse(url=_BACK, status_code=303)
        found = {}
        if new_sign_in and not anyway:
            found = await test_connection(address, username, password)
            if not found["ok"]:
                page = _render(
                    camera, address, username, found["message"], can_save=True
                )
                return HTMLResponse(page, status_code=422)
        config, camera = _find(name)  # the test took a while
        camera.device_ip, camera.username = address, username
        camera.password = password
        camera.record_sound = sound
        if found:
            camera.type = found["camera_type"]
        if found.get("serial") and found["serial"] != camera.serial:
            # Another camera in its place: with the old one's identity it would be
            # taken for the wrong device, and searched for.
            camera.serial, camera.mac = found["serial"], found["mac"]
        try:
            save_config(config, config_path)
        except OSError as exc:
            logger.error("could not save camera %s: %s", name, exc)
            page = _render(camera, address, username, f"Could not save: {exc}")
            return HTMLResponse(page, status_code=500)
        logger.info("Settings: camera %s changed", quote(name))
        outcome = "done" if anyway else await _match_sound(camera, config_path.parent)
        if outcome != "done":
            return RedirectResponse(
                url=f"/config?saved=1&sound={outcome}", status_code=303
            )
        return RedirectResponse(url="/config?saved=1#sec-camera", status_code=303)

    return router
