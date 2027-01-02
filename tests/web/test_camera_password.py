"""The camera password kept by Team Tech Tools, on the setup and settings pages."""

# The fixtures imported from test_camera_edit are named again by each test.
# ruff: noqa: F811

import logging

import pytest

from video_grouper.api_integrations.ttt_api import TTTApiClient, TTTApiError
from video_grouper.utils.config import load_config
from video_grouper.web import auth_server, camera_password

from .test_camera_edit import SAVED, client, path, tried  # noqa: F401

# The camera takes SAVED and "new-one"; here Team Tech Tools has the latter.
IN_TTT = "new-one"
REMOVE = "Remove saved password"
USE = 'name="use_ttt_password"'


class Ttt:
    """Team Tech Tools for a signed-in camera manager with one camera."""

    def __init__(self, serial="OLD"):
        self.serial = serial
        self.password = IN_TTT
        self.down: Exception | None = None
        self.saved: list[str] = []
        self.read = 0

    def _up(self):
        if self.down:
            raise self.down

    def setup(self):
        self._up()
        return {
            "cameras": [
                {
                    "camera_id": "cam-1",
                    "serial": self.serial,
                    "has_password": bool(self.password),
                }
            ]
        }

    def get(self, camera_id):
        self._up()
        self.read += 1
        return {"password": self.password}

    def put(self, camera_id, password):
        self._up()
        self.saved.append(password)
        self.password = password

    def delete(self, camera_id):
        self._up()
        self.password = ""


@pytest.fixture
def ttt(monkeypatch):
    fake = Ttt()
    monkeypatch.setattr(TTTApiClient, "has_sync", lambda api: True)
    monkeypatch.setattr(TTTApiClient, "ensure_signed_in", lambda api: True)
    monkeypatch.setattr(TTTApiClient, "get_live_stream_setup", lambda api: fake.setup())
    monkeypatch.setattr(TTTApiClient, "get_camera_password", lambda api, c: fake.get(c))
    monkeypatch.setattr(
        TTTApiClient, "save_camera_password", lambda api, c, p: fake.put(c, p)
    )
    monkeypatch.setattr(
        TTTApiClient, "delete_camera_password", lambda api, c: fake.delete(c)
    )
    monkeypatch.setattr(auth_server, "_read_status", lambda *a: {"authenticated": True})
    return fake


def _form(**changed):
    return {
        "name": "default",
        "camera_ip": "192.168.1.50",
        "camera_username": "admin",
        "camera_password": "",
        **changed,
    }


def _saved(path):
    return load_config(path).cameras[0].password


def test_the_saved_password_is_offered_but_not_sent_to_the_page(client, ttt, tried):
    page = client.get("/config/camera", params={"name": "default"}).text
    assert USE in page and REMOVE in page
    assert "Team Tech Tools" in page
    assert IN_TTT not in page
    assert ttt.read == 0


def test_the_saved_password_is_applied_by_soccer_cam(client, path, ttt, tried):
    said = client.post("/config/camera/test", data=_form(use_ttt_password="true"))
    assert said.json()["ok"]
    assert camera_password.USING in said.json()["message"]
    assert IN_TTT not in said.text

    done = client.post(
        "/config/camera",
        data=_form(use_ttt_password="true"),
        follow_redirects=False,
    )
    assert "ttt_password=used" in done.headers["location"]
    assert tried[-1] == ("192.168.1.50", "admin", IN_TTT)
    assert _saved(path) == IN_TTT
    assert ttt.saved == []


def test_a_typed_password_is_saved_once_the_camera_takes_it(client, ttt, tried):
    ttt.password = ""
    # The one this computer already has: typing it still puts it in TTT.
    done = client.post(
        "/config/camera", data=_form(camera_password=SAVED), follow_redirects=False
    )
    assert "ttt_password=saved" in done.headers["location"]
    assert ttt.saved == [SAVED]
    assert "also saved to Team Tech Tools" in client.get(done.headers["location"]).text


@pytest.mark.parametrize("more", [{}, {"anyway": "1"}])
def test_a_password_the_camera_did_not_take_is_not_saved(client, ttt, tried, more):
    client.post(
        "/config/camera",
        data=_form(camera_password="wrong", **more),
        follow_redirects=False,
    )
    assert ttt.saved == []


def test_a_camera_ttt_does_not_have_works_as_before(client, path, ttt, tried):
    ttt.serial = "ANOTHER"
    page = client.get("/config/camera", params={"name": "default"}).text
    assert "Team Tech Tools" not in page
    done = client.post(
        "/config/camera",
        data=_form(camera_password="new-one"),
        follow_redirects=False,
    )
    assert done.headers["location"] == "/config?saved=1#sec-camera"
    assert ttt.saved == []


@pytest.mark.parametrize(
    "problem",
    [
        TTTApiError("no", status_code=404),
        TTTApiError("slow down", status_code=429),
        OSError("offline"),
    ],
)
def test_without_ttt_the_page_is_as_before(client, path, ttt, tried, problem):
    ttt.down = problem
    page = client.get("/config/camera", params={"name": "default"}).text
    assert "Team Tech Tools" not in page
    done = client.post(
        "/config/camera",
        data=_form(camera_password="new-one"),
        follow_redirects=False,
    )
    assert done.headers["location"] == "/config?saved=1#sec-camera"
    assert _saved(path) == "new-one"


def test_signed_out_asks_ttt_nothing(client, ttt, tried, monkeypatch):
    monkeypatch.setattr(TTTApiClient, "has_sync", lambda api: False)
    ttt.down = AssertionError("asked")
    page = client.get("/config/camera", params={"name": "default"}).text
    assert "Team Tech Tools" not in page


def test_the_saved_password_can_be_removed(client, path, ttt, tried):
    done = client.post(
        "/config/camera/password/remove",
        data={"name": "default"},
        follow_redirects=False,
    )
    assert ttt.password == ""
    page = client.get(done.headers["location"]).text
    assert "Removed the password saved in Team Tech Tools." in page
    assert REMOVE not in page
    assert _saved(path) == SAVED


def test_a_failure_is_logged_without_the_password(client, ttt, tried, caplog):
    def refuse(camera_id, password):
        raise TTTApiError(f"echo {password}", status_code=400)

    ttt.put = refuse
    caplog.set_level(logging.DEBUG)
    done = client.post(
        "/config/camera",
        data=_form(camera_password="new-one"),
        follow_redirects=False,
    )
    assert "ttt_password=failed" in done.headers["location"]
    assert "new-one" not in caplog.text and SAVED not in caplog.text


def test_cameras_reporting_all_zeros_are_not_matched():
    one = camera_password.SharedCamera("a", "0000000000", True)
    assert camera_password.match([one], "0000000000") is None


def _wizard(client, tmp_path):
    client.get("/setup/camera")
    client.post(
        "/setup/storage",
        data={"storage_path": str(tmp_path / "videos")},
        follow_redirects=False,
    )
    return client.get("/setup/camera").text


def _camera(**changed):
    return {
        "camera_type": "dahua",
        "camera_name": "default",
        "camera_ip": "192.168.1.50",
        "camera_username": "admin",
        "camera_password": "",
        **changed,
    }


def test_setup_fills_in_the_saved_password(client, tmp_path, path, ttt, tried):
    page = _wizard(client, tmp_path)
    assert USE in page and IN_TTT not in page

    said = client.post("/setup/camera/identify", data=_camera(use_ttt_password="true"))
    assert camera_password.USING in said.json()["message"]

    client.post(
        "/setup/camera",
        data=_camera(use_ttt_password="true"),
        follow_redirects=False,
    )
    assert tried[-1] == ("192.168.1.50", "admin", IN_TTT)
    again = client.get("/setup/camera").text
    assert camera_password.USING in again and IN_TTT not in again
    client.post("/setup/finish", follow_redirects=False)
    assert _saved(path) == IN_TTT
    assert ttt.saved == []


def test_setup_saves_an_accepted_password_when_it_is_saved(
    client,
    tmp_path,
    path,
    ttt,
    tried,
):
    ttt.password = ""
    _wizard(client, tmp_path)
    client.post(
        "/setup/camera",
        data=_camera(camera_password="new-one"),
        follow_redirects=False,
    )
    assert ttt.saved == []
    assert "Saved to Team Tech Tools when you save" in client.get("/setup/summary").text
    client.post("/setup/finish", follow_redirects=False)
    assert ttt.saved == ["new-one"]


def test_setup_does_not_save_a_password_the_camera_never_took(
    client,
    tmp_path,
    ttt,
    tried,
):
    _wizard(client, tmp_path)
    client.post(
        "/setup/camera",
        data=_camera(camera_password="wrong", anyway="1"),
        follow_redirects=False,
    )
    client.post("/setup/finish", follow_redirects=False)
    assert ttt.saved == []


def test_a_typed_password_is_still_saved_when_the_camera_takes_it_later(
    client, tmp_path, ttt, tried
):
    ttt.password = ""
    _wizard(client, tmp_path)
    client.post("/setup/camera", data=_camera(camera_password="wrong"))
    client.post("/setup/camera", data=_camera(camera_password="new-one", anyway="1"))
    # Sent again from the kept copy, and taken this time.
    client.post("/setup/camera", data=_camera(), follow_redirects=False)
    client.post("/setup/finish", follow_redirects=False)
    assert ttt.saved == ["new-one"]
