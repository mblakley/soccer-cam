"""Changing one camera's address or sign-in, from Settings."""

import pytest
from fastapi.testclient import TestClient

from video_grouper.cameras import discovery
from video_grouper.cameras.dahua import DahuaCamera
from video_grouper.cameras.reolink import ReolinkCamera
from video_grouper.utils.config import (
    CameraConfig,
    TTTConfig,
    create_default_config,
    load_config,
    save_config,
)
from video_grouper.web.auth_server import create_app

HERE = "http://localhost:8765"
SAVED = "saved-one"


@pytest.fixture
def path(tmp_path):
    path = tmp_path / "config.ini"
    config = create_default_config(path, str(tmp_path))
    config.setup.onboarding_completed = True
    for name, address in (("default", "192.168.1.50"), ("camera2", "192.168.1.51")):
        config.cameras.append(
            CameraConfig(
                name=name,
                type="dahua",
                device_ip=address,
                username="admin",
                password=SAVED,
                serial="OLD",
                mac="aa",
            )
        )
    save_config(config, path)
    return path


@pytest.fixture
def client(path, tmp_path):
    app = create_app(TTTConfig(), str(tmp_path), config_path=path)
    with TestClient(app, base_url=HERE, headers={"origin": HERE}) as client:
        yield client


@pytest.fixture
def tried(monkeypatch):
    """The sign-ins a camera got. It takes ``saved-one`` and ``new-one``."""
    calls = []

    async def there(address):
        return True

    async def identify(address, username, password):
        calls.append((address, username, password))
        if password not in (SAVED, "new-one"):
            return None
        return "reolink", discovery.DiscoveredCamera(
            ip=address,
            name="",
            model="Duo 3",
            mac="bb",
            firmware="",
            serial="NEW" if address.endswith(".99") else "OLD",
            manufacturer="Reolink",
        )

    monkeypatch.setattr(discovery, "anything_answers", there)
    monkeypatch.setattr(discovery, "is_a_camera", there)
    monkeypatch.setattr(discovery, "identify_camera", identify)
    monkeypatch.setattr(ReolinkCamera, "match_sound", _sound("done"))
    monkeypatch.setattr(DahuaCamera, "match_sound", _sound("done"))
    return calls


def _sound(outcome):
    """A camera's ``match_sound``; ``.asked``: what it was asked for each time."""

    async def match_sound(camera):
        match_sound.asked.append((camera.config.name, camera.config.record_sound))
        return outcome

    match_sound.asked = []
    return match_sound


def _form(**changed):
    return {
        "name": "default",
        "camera_ip": "192.168.1.50",
        "camera_username": "admin",
        "camera_password": "",
        **changed,
    }


def _save(client, **changed):
    return client.post("/config/camera", data=_form(**changed), follow_redirects=False)


def test_settings_leads_to_each_camera(client):
    page = client.get("/config").text
    assert 'href="/config/camera?name=default"' in page
    assert 'href="/config/camera?name=camera2"' in page


def test_the_page_has_the_address_and_never_the_password(client):
    page = client.get("/config/camera?name=default").text
    assert 'value="192.168.1.50"' in page and 'value="admin"' in page
    assert "192.168.1.51" not in page and SAVED not in page
    assert client.get("/config/camera?name=nobody").status_code == 404


def test_a_new_password_is_saved_for_that_camera_only(client, path, tried):
    answer = _save(client, camera_password="new-one")
    assert answer.headers["location"] == "/config?saved=1#sec-camera"
    one, other = load_config(path).cameras
    assert (one.name, one.password, one.type) == ("default", "new-one", "reolink")
    assert (other.password, other.type) == (SAVED, "dahua")
    assert (one.serial, one.mac) == ("OLD", "aa")


def test_another_camera_in_its_place_gets_its_own_identity(client, path, tried):
    _save(client, camera_ip="192.168.1.99", camera_password="new-one")
    one = load_config(path).cameras[0]
    assert (one.device_ip, one.serial, one.mac) == ("192.168.1.99", "NEW", "bb")


@pytest.mark.parametrize(
    "changed", [{"camera_ip": "192.168.1.99"}, {"camera_username": "guest"}]
)
def test_the_saved_password_goes_to_no_other_device(client, path, tried, changed):
    before = path.read_bytes()
    answer = _save(client, **changed)
    assert (
        answer.status_code == 422 and "Enter the camera&#x27;s password" in answer.text
    )
    asked = client.post("/config/camera/test", data=_form(**changed)).json()
    assert not asked["ok"]
    assert tried == [] and path.read_bytes() == before


def test_the_test_can_use_the_saved_password(client, tried):
    assert client.post("/config/camera/test", data=_form()).json()["ok"]
    assert tried == [("192.168.1.50", "admin", SAVED)]


def test_a_refused_sign_in_is_not_saved_unless_wanted(client, path, tried):
    answer = _save(client, camera_password="wrong")
    assert answer.status_code == 422 and "Save anyway" in answer.text
    assert 'value="wrong"' not in answer.text
    assert load_config(path).cameras[0].password == SAVED
    _save(client, camera_password="wrong", anyway="1")
    assert load_config(path).cameras[0].password == "wrong"


def test_nothing_changed_restarts_nothing(client, path, tried):
    before = path.stat().st_mtime_ns
    assert _save(client).headers["location"] == "/config#sec-camera"
    assert path.stat().st_mtime_ns == before and tried == []


def test_sound_is_on_unless_turned_off(client, path, tried):
    toggle = 'type="checkbox" name="record_sound" value="true"'
    assert f"{toggle} checked>" in client.get("/config/camera?name=default").text
    answer = _save(client, record_sound="false")
    assert answer.headers["location"] == "/config?saved=1#sec-camera"
    one, other = load_config(path).cameras
    assert (one.record_sound, other.record_sound) == (False, True)
    # The camera was asked at once, and signed in to with what was saved.
    assert DahuaCamera.match_sound.asked == [("default", False)] and tried == []
    assert f"{toggle}>" in client.get("/config/camera?name=default").text


@pytest.mark.parametrize(
    ("outcome", "said"),
    [
        ("failed", "accept the sound setting"),
        ("recording", "recording right now"),
        ("unreachable", "reach your camera"),
    ],
)
def test_a_sound_setting_that_did_not_work_is_said(
    client, path, tried, monkeypatch, outcome, said
):
    monkeypatch.setattr(DahuaCamera, "match_sound", _sound(outcome))
    answer = _save(client, record_sound="false")
    assert load_config(path).cameras[0].record_sound is False
    page = client.get(answer.headers["location"]).text
    warning = page.split('<div class="banner banner--warn">')[1].split("</div>")[0]
    assert said in warning


def test_status_says_when_the_sound_could_not_be_set(path, tmp_path):
    live = {"name": "default", "connected": True, "sound_failed": True}
    app = create_app(
        TTTConfig(),
        str(tmp_path),
        config_path=path,
        status_provider=lambda: {"queue_sizes": {}, "cameras": [live]},
    )
    with TestClient(app, base_url=HERE) as client:
        page = client.get("/").text
        assert "sound setting" in page and 'href="/config/camera?name=default"' in page
        live["sound_failed"] = False
        assert "sound setting" not in client.get("/").text
