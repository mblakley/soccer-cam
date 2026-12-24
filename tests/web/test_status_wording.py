"""What the Status page calls things."""

import time
from types import SimpleNamespace

import pytest

from video_grouper.web import auth_server


@pytest.mark.parametrize(
    ("outcome", "says"),
    [("skipped", "up to date"), ("failed", "failed"), ("deferred", "deferred")],
)
def test_the_last_update_check_in_words(outcome, says):
    snapshot = SimpleNamespace(
        auto_update=True,
        current_version="0.6.1",
        currently_checking=False,
        last_check_at=time.time(),
        last_check_outcome=outcome,
        last_check_error=None,
        pending_version=None,
    )
    out = auth_server._render_updates_section(snapshot)
    assert says in out and "skipped" not in out


def test_nothing_is_billed_to_anyone(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "video_grouper.web.youtube_connect.youtube_connection",
        lambda storage: {
            "available": True,
            "connected": True,
            "quota_project": "soccer-cam-abc",
            "account": "a@x.com",
            "no_channel": False,
            "provisioning": False,
        },
    )
    out = auth_server._render_youtube_section(tmp_path)
    assert "Uploads use your free Google project" in out and "billed" not in out


def test_status_says_what_it_shows():
    assert "What Soccer-Cam is doing now." in auth_server._DASHBOARD_BODY
