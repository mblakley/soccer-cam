"""The page shown while the service waits for its video folder."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from video_grouper.web import waiting_page


def _client(folder, monkeypatch, *, there, problem="Can't save <there>."):
    monkeypatch.setattr(waiting_page, "_is_there", lambda anchor: there)
    app = waiting_page.create_app(lambda: Path(folder), lambda: problem)
    return TestClient(app, base_url="http://localhost:8765")


@pytest.mark.skipif(not Path("S:/x").drive, reason="drive letters are Windows'")
def test_it_names_the_drive_and_says_it_goes_on_by_itself(monkeypatch):
    client = _client("S:/Soccer-Cam", monkeypatch, there=False)
    answer = client.get("/")
    assert answer.status_code == 503  # nothing may take this for the real page
    assert "Plug in your drive" in answer.text
    assert "drive <strong>S:</strong>" in answer.text
    assert "resumes automatically" in answer.text


@pytest.mark.skipif(not Path("S:/x").drive, reason="drive letters are Windows'")
def test_a_network_folder_is_not_called_a_drive(monkeypatch):
    page = _client("//nas/videos/x", monkeypatch, there=False).get("/").text
    assert "Plug in" not in page
    assert "Soccer-Cam can&#x27;t reach your video folder" in page
    assert "nas" in page


def test_a_folder_that_refuses_is_not_called_unplugged(tmp_path, monkeypatch):
    page = _client(tmp_path, monkeypatch, there=True).get("/").text
    assert "Plug in" not in page
    assert "Can&#x27;t save &lt;there&gt;." in page
    assert "resumes automatically" in page


def test_every_address_shows_it_and_the_look_is_the_shared_one(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch, there=True)
    assert "resumes automatically" in client.get("/config").text
    assert client.get("/static/soccer-cam.css").status_code == 200


def test_the_page_opens_the_real_one_when_it_is_back(tmp_path, monkeypatch):
    page = _client(tmp_path, monkeypatch, there=True).get("/").text
    assert "location.reload()" in page


def test_it_says_what_to_do_and_shows_no_command(tmp_path, monkeypatch):
    page = _client(tmp_path, monkeypatch, there=True).get("/").text
    assert "Video folder..." in page
    assert "icacls" not in page and "Terminal" not in page


def test_there_is_always_a_reason(tmp_path, monkeypatch):
    page = _client(tmp_path, monkeypatch, there=True, problem="").get("/").text
    assert "can&#x27;t save files in" in page and tmp_path.name in page


@pytest.mark.skipif(not Path("S:/x").drive, reason="network folders are Windows'")
def test_a_network_folder_leads_to_a_drive_in_this_computer(monkeypatch):
    page = _client("//nas/videos/x", monkeypatch, there=True).get("/").text
    assert "Choose a drive inside or plugged into this computer" in page


def test_the_tray_can_ask(tmp_path, monkeypatch):
    answer = _client(tmp_path, monkeypatch, there=True).get("/api/video-folder")
    assert answer.status_code == 200
    assert answer.json() == {
        "folder": str(tmp_path),
        "problem": "Can't save <there>.",
        "missing_drive": "",
    }


@pytest.mark.skipif(not Path("S:/x").drive, reason="drive letters are Windows'")
def test_the_tray_hears_which_drive_is_missing(monkeypatch):
    client = _client("S:/Soccer-Cam", monkeypatch, there=False)
    assert client.get("/api/video-folder").json()["missing_drive"] == "S:"
