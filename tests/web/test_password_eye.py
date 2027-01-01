"""Every password field gets a button that shows what was typed."""

from video_grouper.web import camera_edit, chrome, config_editor
from video_grouper.web.setup import router


def test_every_page_head_carries_the_button():
    for head in (chrome.head("A"), chrome.head("B", webfonts=False, inline_css=True)):
        assert chrome._EYE_JS in head
    assert chrome._EYE_JS in config_editor._PAGE.replace(
        "__CHROME_HEAD__", chrome.head("Settings")
    )
    assert chrome._EYE_JS in router._page("camera", "Camera", "", "")


def test_button_is_a_labelled_button_that_starts_hidden():
    js = chrome._EYE_JS
    assert 'button.type = "button"' in js  # reachable by keyboard, never submits
    assert '"aria-label"' in js
    assert "set(false);" in js
    assert "querySelectorAll('input[type=\"password\"]')" in js


def test_a_saved_camera_password_is_not_on_the_page():
    camera = camera_edit.CameraConfig(
        name="default",
        type="dahua",
        device_ip="192.168.1.50",
        username="admin",
        password="kept-to-itself",
    )
    page = camera_edit._render(camera, camera.device_ip, camera.username)
    assert 'type="password" value=""' in page
    assert "kept-to-itself" not in page
