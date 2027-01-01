"""Changing one camera's address, sign-in or sound, from Settings."""

import asyncio
import html
import logging
from pathlib import Path
from urllib.parse import quote

from fastapi import APIRouter, Form, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse, Response

from video_grouper.api_integrations.ttt_api import TTTApiClient
from video_grouper.cameras.relocate import known_serial
from video_grouper.utils.config import CameraConfig, Config, load_config, save_config
from video_grouper.web import camera_names, camera_password, chrome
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


def _password_fields(
    shared: camera_password.SharedCamera | None, use_saved: bool
) -> str:
    """The password field, and what Team Tech Tools has to do with it."""
    stored = shared is not None and shared.has_password
    keep = "saved on this computer" if stored else "saved password"
    fields = (
        "<label>Password"
        '<input name="camera_password" id="camera-password" type="password" value="" '
        'autocomplete="new-password">'
        f'<span class="hint">Leave blank to keep the {keep}.</span></label>'
    )
    if shared is None:
        return fields
    if stored:
        fields += (
            # In a div: a label straight in the form stacks its input.
            '<div><label class="row"><input type="checkbox" '
            f'name="use_ttt_password" value="true"{" checked" if use_saved else ""}>'
            "Use the password saved in Team Tech Tools</label></div>"
            '<p><button class="btn btn-ghost" type="submit" form="forget-password">'
            'Remove saved password</button><span class="hint">Removes it from Team '
            "Tech Tools. This computer keeps its own copy.</span></p>"
        )
    return fields + (
        '<p class="hint">A password you type here is also saved to Team Tech Tools '
        "once the camera accepts it.</p>"
    )


def _render(
    camera: CameraConfig,
    address: str,
    username: str,
    problem: str = "",
    *,
    can_save: bool = False,
    shared: camera_password.SharedCamera | None = None,
    use_saved: bool = False,
    notice: str = "",
) -> str:
    name = html.escape(camera_names.shown(camera.name))
    said = f'<p class="err" role="alert">{html.escape(problem)}</p>' if problem else ""
    if can_save:
        said += (
            '<p><button class="btn btn-secondary" type="submit" name="anyway" '
            'value="1">Save anyway</button></p>'
        )
    if notice:
        said = f'<p role="status">{html.escape(notice)}</p>' + said
    forget = ""
    if shared is not None and shared.has_password:
        # Its own form: removing needs none of the camera's fields.
        forget = (
            f'<form method="post" action="{PATH}/password/remove" '
            'id="forget-password">'
            f'<input type="hidden" name="name" value="{html.escape(camera.name)}">'
            "</form>"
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
        f"{_password_fields(shared, use_saved)}"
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
        '<button class="btn" type="submit">Save</button></div></form>'
        f"{forget}</main>" + CAMERA_TEST_JS
    )
    return chrome.page("Camera settings", body, active="/config", extra_css=_CSS)


def build_router(config_path: Path, ttt: TTTApiClient | None = None) -> APIRouter:
    router = APIRouter()

    def _find(name: str) -> tuple[Config, CameraConfig]:
        config = load_config(config_path)
        camera = next((c for c in config.cameras if c.name == name), None)
        if camera is None:
            raise HTTPException(status_code=404, detail="camera not found")
        return config, camera

    def _shared(
        config: Config, camera: CameraConfig
    ) -> camera_password.SharedCamera | None:
        """This camera in Team Tech Tools, by its serial number."""
        return camera_password.find(ttt, known_serial(camera, config.storage.path))

    @router.get(PATH, response_class=HTMLResponse)
    def change(name: str, removed: int | None = None) -> HTMLResponse:
        config, camera = _find(name)
        shared = _shared(config, camera)
        notice = ""
        if removed is not None:
            notice = (
                "Removed the password saved in Team Tech Tools."
                if removed
                else "Couldn't remove the password from Team Tech Tools. Try again."
            )
        return HTMLResponse(
            _render(
                camera,
                camera.device_ip,
                camera.username,
                shared=shared,
                use_saved=not camera.password,
                notice=notice,
            )
        )

    @router.post(f"{PATH}/password/remove")
    def forget_password(name: str = Form(...)) -> Response:
        config, camera = _find(name)
        removed = camera_password.remove(ttt, _shared(config, camera))
        return RedirectResponse(
            url=f"{PATH}?name={quote(name)}&removed={int(removed)}", status_code=303
        )

    @router.post(f"{PATH}/test")
    async def test(
        name: str = Form(...),
        camera_ip: str = Form(""),
        camera_username: str = Form(""),
        camera_password_typed: str = Form("", alias="camera_password"),
        use_ttt_password: bool = Form(False),
    ) -> dict:
        config, camera = _find(name)
        address, username = camera_ip.strip(), camera_username.strip()
        if not address:
            return {"ok": False, "message": "Enter the camera's address first."}
        fetched = ""
        if use_ttt_password and not camera_password_typed:
            shared = await asyncio.to_thread(_shared, config, camera)
            fetched = await asyncio.to_thread(camera_password.fetch, ttt, shared)
        password = fetched or _password(
            camera, address, username, camera_password_typed
        )
        if not password:
            return {"ok": False, "message": _PASSWORD_AGAIN}
        result = await test_connection(address, username, password)
        if fetched:
            result["message"] = f"{result['message']}. {camera_password.USING}".replace(
                "..", "."
            )
        return result

    @router.post(PATH, response_class=HTMLResponse)
    async def save(
        name: str = Form(...),
        camera_ip: str = Form(...),
        camera_username: str = Form(...),
        camera_password_typed: str = Form("", alias="camera_password"),
        use_ttt_password: bool = Form(False),
        record_sound: bool | None = Form(None),
        anyway: bool = Form(False),
    ) -> Response:
        config, camera = _find(name)
        address, username = camera_ip.strip(), camera_username.strip()
        shared = await asyncio.to_thread(_shared, config, camera)
        fetched = ""
        if use_ttt_password and not camera_password_typed:
            fetched = await asyncio.to_thread(camera_password.fetch, ttt, shared)
        password = fetched or _password(
            camera, address, username, camera_password_typed
        )
        sound = camera.record_sound if record_sound is None else record_sound
        new_sound = sound != camera.record_sound
        camera.record_sound = sound  # shown again if this can't be saved

        def again(problem: str, status: int, **more) -> HTMLResponse:
            page = _render(
                camera,
                address,
                username,
                problem,
                shared=shared,
                use_saved=use_ttt_password,
                **more,
            )
            return HTMLResponse(page, status_code=status)

        if not password:
            return again(_PASSWORD_AGAIN, 422)
        new_sign_in = (address, username, password) != (
            camera.device_ip,
            camera.username,
            camera.password,
        )
        # Typing the password this computer already has still saves it to TTT.
        share = bool(camera_password_typed) and shared is not None
        if not new_sign_in and not new_sound and not share:
            return RedirectResponse(url=_BACK, status_code=303)
        found = {}
        if (new_sign_in or share) and not anyway:
            found = await test_connection(address, username, password)
            if not found["ok"] and new_sign_in:
                message = found["message"]
                if fetched:
                    message = f"{message} ({camera_password.USING})"
                return again(message, 422, can_save=True)
        accepted = bool(found.get("ok"))
        config, camera = _find(name)  # the test took a while
        camera.device_ip, camera.username = address, username
        camera.password = password
        camera.record_sound = sound
        if accepted:
            camera.type = found["camera_type"]
        if found.get("serial") and found["serial"] != camera.serial:
            # Another camera in its place: with the old one's identity it would be
            # taken for the wrong device, and searched for.
            camera.serial, camera.mac = found["serial"], found["mac"]
        try:
            save_config(config, config_path)
        except OSError as exc:
            logger.error("could not save camera %s: %s", name, exc)
            return again(f"Could not save: {exc}", 500)
        logger.info("Settings: camera %s changed", quote(name))
        said = "used" if fetched and accepted else ""
        if share and accepted:
            # Of the camera that took it, which may not be the one that was here.
            took = await asyncio.to_thread(
                camera_password.find, ttt, found.get("serial", "")
            )
            if took is not None:
                kept = await asyncio.to_thread(
                    camera_password.save, ttt, took, password
                )
                said = "saved" if kept else "failed"
        flags = f"&ttt_password={said}" if said else ""
        outcome = "done" if anyway else await _match_sound(camera, config_path.parent)
        if outcome != "done":
            return RedirectResponse(
                url=f"/config?saved=1&sound={outcome}{flags}", status_code=303
            )
        return RedirectResponse(
            url=f"/config?saved=1{flags}#sec-camera", status_code=303
        )

    return router
