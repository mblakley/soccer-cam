"""The page shown while the service waits for its video folder."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from video_grouper.web import waiting_page


def _client(folder, monkeypatch, *, there):
    monkeypatch.setattr(waiting_page, "_is_there", lambda anchor: there)
    app = waiting_page.create_app(Path(folder), lambda: "Can't save <there>.")
    return TestClient(app, base_url="http://localhost:8765")


@pytest.mark.skipif(not Path("S:/x").drive, reason="drive letters are Windows'")
def test_it_names_the_drive_and_says_it_goes_on_by_itself(monkeypatch):
    client = _client("S:/Soccer-Cam", monkeypatch, there=False)
    answer = client.get("/")
    assert answer.status_code == 503  # nothing may take this for the real page
    assert "Plug in your drive" in answer.text
    assert "drive <strong>S:</strong>" in answer.text
    assert "goes on by itself" in answer.text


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
    assert "goes on by itself" in page


def test_every_address_shows_it_and_the_look_is_the_shared_one(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch, there=True)
    assert "goes on by itself" in client.get("/config").text
    assert client.get("/static/soccer-cam.css").status_code == 200


def test_the_page_opens_the_real_one_when_it_is_back(tmp_path, monkeypatch):
    page = _client(tmp_path, monkeypatch, there=True).get("/").text
    assert "location.reload()" in page
