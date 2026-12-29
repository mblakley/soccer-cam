"""Tests for the dashboard's Tray status section.

The tray writes to ``<storage>/logs/video_grouper_tray.log`` after
config loads (same convention as the service log). The dashboard reads
it directly from that path — no marker file involved.
"""

import os
import sys
import time

import pytest

from video_grouper.web.auth_server import _render_tray_section


@pytest.fixture
def storage(tmp_path):
    return tmp_path


def _write_tray_log(storage, contents: str):
    log_dir = storage / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / "video_grouper_tray.log"
    log.write_text(contents, encoding="utf-8")
    return log


def test_a_missing_log_is_explained_in_plain_words(storage, monkeypatch):
    monkeypatch.setattr("video_grouper.web.auth_server.sys.platform", "win32")
    out = _render_tray_section(storage, False)
    assert "open Soccer-Cam from the Start menu" in out
    for jargon in ("[PIPELINE]", "LOCALAPPDATA", "bootstrap", ".log", "Docker"):
        assert jargon not in out


def _quiet_for_hours(storage):
    log = _write_tray_log(storage, "2026-05-10 12:00:00 | INFO | line with <html>\n")
    old = time.time() - 5 * 3600
    os.utime(log, (old, old))


def test_a_running_tray_with_nothing_to_write_is_fine(storage):
    """Quiet, or busy with one long job: the log's age says nothing."""
    _quiet_for_hours(storage)
    out = _render_tray_section(storage, True)
    assert "status-dot on" in out and "Running" in out
    assert "bad" not in out and "stopped" not in out
    assert "&lt;html&gt;" in out


def test_a_stopped_tray_is_red_however_new_its_log_is(storage):
    _write_tray_log(storage, "just now\n")
    out = _render_tray_section(storage, False)
    assert "status-dot bad" in out
    place = "Applications" if sys.platform == "darwin" else "the Start menu"
    assert f"pen Soccer-Cam from {place}" in out


def test_not_knowing_is_not_red(storage):
    _quiet_for_hours(storage)
    out = _render_tray_section(storage, None)
    assert "status-dot off" in out and "bad" not in out


def test_a_running_tray_that_has_no_log_here_is_running(storage):
    out = _render_tray_section(storage, True)
    assert "status-dot on" in out and "hasn't started" not in out


def test_status_asks_the_lock_beside_the_config(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from video_grouper.utils.config import create_default_config, save_config
    from video_grouper.web.auth_server import create_app

    path = tmp_path / "config.ini"
    config = create_default_config(path, str(tmp_path))
    config.setup.onboarding_completed = True
    save_config(config, path)
    _quiet_for_hours(tmp_path)
    app = create_app(config.ttt, str(tmp_path), config_path=path)
    with TestClient(app, base_url="http://localhost:8765") as client:
        (tmp_path / "tray_agent.lock").write_text(f"{os.getpid()}\n")
        assert "Running" in client.get("/").text.split('id="tray"')[1][:400]
        (tmp_path / "tray_agent.lock").unlink()
        assert "status-dot bad" in client.get("/").text.split('id="tray"')[1][:400]
