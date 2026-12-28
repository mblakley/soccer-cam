"""The three answers at the top of Status."""

import json

import pytest
from fastapi.testclient import TestClient

from video_grouper.utils.config import (
    CameraConfig,
    create_default_config,
    save_config,
)
from video_grouper.web import overview
from video_grouper.web.auth_server import create_app
from video_grouper.web.auth_status import write_auth_needed

GAME = "2026.12.19-10.00.00"
WHO = overview.Need("tell Soccer-Cam who played.", "/details", "Say who played")


@pytest.mark.parametrize(
    ("cameras", "short", "href"),
    [
        ([], "No camera yet", "/setup/camera?add=1"),
        ([{"name": "A", "connected": True}], "Yes", ""),
        ([{"name": "A", "connected": False}], "No", ""),
        ([{"name": "A", "connected": None}], "Checking", ""),
        ([{"name": "A", "enabled": False}], "Turned off", "#cameras"),
        (
            [{"name": "A", "enabled": False}, {"name": "B", "connected": True}],
            "Yes",
            "",
        ),
    ],
)
def test_camera(cameras, short, href):
    answer = overview.camera(cameras)
    assert (answer.short, answer.href) == (short, href)


def test_an_unplugged_camera_is_normal():
    answer = overview.camera([{"name": "A", "connected": False}])
    assert answer.tone == "off"
    assert "plug it in" in answer.more


@pytest.mark.parametrize(
    ("status", "uploads_on", "problem", "short", "href"),
    [
        ("complete", True, False, "Yes", ""),
        ("archived", True, False, "Yes", ""),
        ("downloading", True, False, "Not yet", ""),
        ("pipeline_complete", True, False, "Not yet", ""),
        ("pipeline_complete", True, True, "Not yet", "#youtube"),
        (
            "pipeline_complete",
            False,
            False,
            "No, uploads are off",
            "/config#sec-youtube",
        ),
        ("pipeline_failed", True, False, "No", "#games"),
        ("pipeline_cancelled", True, False, "No", "#games"),
        ("skipped", True, False, "No games yet", ""),
    ],
)
def test_last_game(status, uploads_on, problem, short, href):
    answer = overview.last_game(
        [{"name": GAME, "status": status}], uploads_on, {}, problem
    )
    assert (answer.short, answer.href) == (short, href)


def test_the_last_game_waits_for_its_details():
    answer = overview.last_game(
        [{"name": GAME, "status": "combined"}], True, {GAME: WHO}
    )
    assert answer.more == "Saturday, December 19, 10:00 AM: tell Soccer-Cam who played."
    assert (answer.href, answer.label) == ("/details", "Say who played")


@pytest.fixture
def status(tmp_path):
    def get(**settings) -> str:
        path = tmp_path / "config.ini"
        config = create_default_config(path, str(tmp_path))
        config.setup.onboarding_completed = True
        config.cameras.append(
            CameraConfig(
                name="Field cam",
                type="reolink",
                device_ip="192.168.1.50",
                username="admin",
                password="p",
            )
        )
        for section, on in settings.items():
            getattr(config, section).enabled = on
        save_config(config, path)
        app = create_app(
            config.ttt,
            str(tmp_path),
            config_path=path,
            status_provider=lambda: {
                "queue_sizes": {},
                "cameras": [{"name": "Field cam", "connected": True}],
            },
        )
        with TestClient(app, base_url="http://localhost:8765") as client:
            return client.get("/").text

    return get


def _top(page: str) -> str:
    return page.split('id="overview"')[
        2 if page.count('id="overview"') > 1 else 1
    ].split('id="games"')[0]


def _game(storage, status: str) -> None:
    (storage / GAME).mkdir()
    (storage / GAME / "state.json").write_text(
        json.dumps({"status": status, "files": {}})
    )


def test_all_is_well(status, tmp_path):
    _game(tmp_path, "complete")
    top = _top(status(youtube=False, ttt=False))
    assert top.count("status-dot on") == 3
    assert "You&#x27;re all set." in top


def test_what_needs_me_is_listed_with_its_link(status, tmp_path):
    _game(tmp_path, "combined")
    write_auth_needed(tmp_path, "youtube", "invalid_grant: raw words")
    top = _top(status(youtube=True, ttt=True))
    assert f"/recordings/{GAME}/details" in top
    assert "YouTube needs you to sign in again." in top
    assert "signed out of Team Tech Tools" in top and 'href="/login"' in top
    assert "invalid_grant" not in top


def test_the_technical_part_is_under_advanced_and_closed(status, tmp_path):
    _game(tmp_path, "complete")
    plain, advanced = status().split('<details class="advanced"')
    assert advanced.startswith(' id="advanced">')
    for name in ("tray", "pipeline", "game-controls", "downloads"):
        assert f'id="{name}"' in advanced and f'id="{name}"' not in plain


def test_no_placeholder_is_left(status):
    assert "_BLOCK__" not in status() and "__STUCK" not in status()


def test_with_uploads_off_nothing_waits_for_an_upload(status, tmp_path):
    _game(tmp_path, "pipeline_complete")
    page = status()
    assert "Ready to upload" not in page and page.count("Saved on this computer") == 2
    assert "Ready to upload" in status(youtube=True)
