"""Changing one camera's address or sign-in, from Settings."""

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
#camera-form label { display: block; margin-top: 16px; }
#camera-form input { max-width: 460px; }
#camera-form .row { margin-top: 24px; }
"""
_BACK = "/config#sec-camera"
_PASSWORD_AGAIN = (
    "Enter the camera's password. You can't use the saved password when you change "
    "the address or username."
)


def _password(camera: CameraConfig, address: str, username: str, typed: str) -> str:
    """The one to sign in with, or "". The saved one goes only to the address and
    user name it was saved with, never to another device."""
    same = (address, username) == (camera.device_ip, camera.username)
    return typed or (camera.password if same else "")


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
        '<main class="shell shell--narrow"><h1>Change address or password</h1>'
        f'<p class="muted">{name}. Your other settings stay the same.</p>'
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
        f"</span></div>{said}"
        f'<div class="row"><a class="btn btn-ghost" href="{_BACK}">Cancel</a>'
        '<button class="btn" type="submit">Save</button></div></form></main>'
        + CAMERA_TEST_JS
    )
    return chrome.page(
        "Change address or password", body, active="/config", extra_css=_CSS
    )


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
        anyway: bool = Form(False),
    ) -> Response:
        _, camera = _find(name)
        address, username = camera_ip.strip(), camera_username.strip()
        password = _password(camera, address, username, camera_password)
        if not password:
            page = _render(camera, address, username, _PASSWORD_AGAIN)
            return HTMLResponse(page, status_code=422)
        if (address, username, password) == (
            camera.device_ip,
            camera.username,
            camera.password,
        ):
            return RedirectResponse(url=_BACK, status_code=303)
        found = {}
        if not anyway:
            found = await test_connection(address, username, password)
            if not found["ok"]:
                page = _render(
                    camera, address, username, found["message"], can_save=True
                )
                return HTMLResponse(page, status_code=422)
        config, camera = _find(name)  # the test took a while
        camera.device_ip, camera.username = address, username
        camera.password = password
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
        logger.info("Settings: camera %s has a new address or sign-in", quote(name))
        return RedirectResponse(url="/config?saved=1#sec-camera", status_code=303)

    return router
