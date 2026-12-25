"""The page shown while the service waits for its video folder."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from video_grouper.utils.config import create_default_config, load_config
from video_grouper.web import waiting_page

HERE = "http://localhost:8765"


def _client(folder, monkeypatch, *, there, config_path=Path("config.ini")):
    monkeypatch.setattr(waiting_page, "_is_there", lambda anchor: there)
    app = waiting_page.create_app(
        lambda: Path(folder), lambda: "Can't save <there>.", config_path
    )
    return TestClient(app, base_url=HERE, headers={"origin": HERE})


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
    assert "Soccer-Cam can&#x27;t save in " in page and tmp_path.name in page
    assert "resumes automatically" in page


def test_every_address_shows_it_and_the_look_is_the_shared_one(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch, there=True)
    assert "resumes automatically" in client.get("/config").text
    assert client.get("/static/soccer-cam.css").status_code == 200


def test_the_page_opens_the_real_one_when_it_is_back(tmp_path, monkeypatch):
    page = _client(tmp_path, monkeypatch, there=True).get("/").text
    assert "location.replace(" in page


def test_another_folder_can_be_chosen_there(tmp_path, monkeypatch):
    config_path = tmp_path / "config.ini"
    create_default_config(config_path, "S:/Soccer-Cam")
    client = _client("S:/Soccer-Cam", monkeypatch, there=False, config_path=config_path)
    assert 'name="STORAGE.path"' in client.get("/config").text
    assert client.get("/api/folders").status_code == 200

    new = tmp_path / "games"
    answer = client.post(
        "/config", data={"STORAGE.path": str(new)}, follow_redirects=False
    )
    assert answer.headers["location"] == "/config"
    assert load_config(config_path).storage.path == str(new)


@pytest.mark.skipif(not Path("S:/x").drive, reason="folders of Windows")
def test_a_folder_that_cannot_be_used_is_not_taken(tmp_path, monkeypatch):
    config_path = tmp_path / "config.ini"
    create_default_config(config_path, "S:/Soccer-Cam")
    client = _client("S:/Soccer-Cam", monkeypatch, there=False, config_path=config_path)
    (tmp_path / "file").touch()
    chosen = str(tmp_path / "file" / "games")
    answer = client.post("/config", data={"STORAGE.path": chosen})
    assert answer.status_code == 422
    assert 'id="STORAGE.path-problem"' in answer.text and chosen in answer.text
    assert load_config(config_path).storage.path == "S:/Soccer-Cam"


def test_other_pages_can_change_nothing(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch, there=True)
    elsewhere = {"origin": "http://example.com"}
    assert client.post("/config", headers=elsewhere).status_code == 403
    assert client.get("/api/folders", headers={"host": "a.test"}).status_code == 403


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
