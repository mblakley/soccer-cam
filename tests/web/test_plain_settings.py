"""Settings in plain words, with everything else under Advanced."""

import re

import pytest
from fastapi.testclient import TestClient

from video_grouper.utils.config import (
    CameraConfig,
    Config,
    TTTConfig,
    create_default_config,
    load_config,
    save_config,
)
from video_grouper.web import config_editor
from video_grouper.web.auth_server import create_app


@pytest.fixture
def path(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "video_grouper.utils.video_folder.prepare",
        lambda chosen, in_use="": (chosen, ""),
    )
    path = tmp_path / "config.ini"
    config = create_default_config(path, "/data/games")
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
    save_config(config, path)
    return path


@pytest.fixture
def client(path, tmp_path):
    app = create_app(TTTConfig(), str(tmp_path), config_path=path)
    with TestClient(
        app,
        base_url="http://localhost:8765",
        headers={"origin": "http://localhost:8765"},
    ) as client:
        yield client


def _split(client) -> tuple[str, str]:
    plain, advanced = client.get("/config").text.split('<details class="advanced"')
    return plain, advanced


def test_what_a_customer_changes_comes_first(client):
    plain, _ = _split(client)
    titles = re.findall(r'<h2 class="sec-title">([^<]+)</h2>', plain)
    assert titles == [
        "Video folders",
        "Ball tracking",
        "Camera",
        "Uploads and YouTube",
        "Team Tech Tools",
        "Notifications",
    ]
    assert plain.count('class="cfg-intro"') == len(titles)
    assert "Field cam" in plain and 'href="/config/camera?name=Field%20cam"' in plain
    words = re.sub(r"<[^>]+>", " ", plain.split("<main")[1])
    for developer_word in ("client_secret", "tick", "NTFY", "CLOUD_SYNC", "NODE"):
        assert developer_word not in words


def test_advanced_is_closed_and_has_the_names_in_config_ini(client):
    _, advanced = _split(client)
    assert advanced.startswith(' id="advanced">')
    for name in ("CLOUD_SYNC", "MOMENT_TAGGING", "AUTOCAM"):
        assert f'<h2 class="sec-title">{name}</h2>' in advanced


def test_every_setting_is_on_the_form_once(client):
    body = client.get("/config").text
    for name, info in Config.model_fields.items():
        alias = info.alias or name.upper()
        fields = getattr(info.annotation, "model_fields", {})
        if alias in config_editor._MACHINE_OWNED_SECTIONS:
            continue
        for field, field_info in fields.items():
            if (
                alias,
                field,
            ) in config_editor._SEPARATE_EDITOR_FIELDS or not (
                config_editor._is_scalar_field(field_info.annotation)
            ):
                continue
            shown = len(
                re.findall(rf'<(?:input|select)[^>]* id="{alias}.{field}"', body)
            )
            named = len(re.findall(rf'name="{alias}.{field}"', body))
            assert (shown, named > 0) == (1, True), f"{alias}.{field}"


def test_ids_are_unique(client):
    ids = re.findall(r'\sid="([^"]+)"', client.get("/config").text)
    assert sorted(ids) == sorted(set(ids))


def test_plain_and_advanced_settings_save_together(client, path):
    done = client.post(
        "/config",
        data={
            "NTFY.enabled": "true",
            "NTFY.topic": "our-games",
            "STORAGE.min_free_gb": "2.5",
        },
        follow_redirects=False,
    )
    assert done.status_code == 303
    config = load_config(path)
    assert (config.ntfy.enabled, config.ntfy.topic) == (True, "our-games")
    assert config.storage.min_free_gb == 2.5


def test_a_refused_value_opens_advanced(client):
    page = client.post("/config", data={"APP.check_interval_seconds": "soon"})
    assert page.status_code == 422
    assert "Not saved. Please check:" in page.text
    assert '<details class="advanced" id="advanced" open>' in page.text


def test_numbers_may_have_decimals(client):
    # A closed section would hide why the browser refuses 2.5.
    for number in re.findall(
        r'<input[^>]*type="number"[^>]*>', client.get("/config").text
    ):
        assert 'step="any"' in number
