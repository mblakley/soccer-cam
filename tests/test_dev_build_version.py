"""Dev builds carry their own version, so a local upgrade test can't loop.

Every dev build used to be stamped 0.0.0: an install couldn't tell the build it
runs from one it was offered, so serving any build above 0.0.0 offered the
updated install the same build again, forever. Now a dev build is the next
patch release plus ``.dev<commit count>``, and the local release server
advertises an installer only under its own version.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, Mock, patch

import pytest
from fastapi.testclient import TestClient
from packaging.version import Version

from scripts.serve_test_release import (
    LEGACY_BOOTSTRAP_VERSION,
    advertised_version,
    build_app,
)
from scripts.stamp_version import newest_release, stamp
from video_grouper.update.update_manager import (
    UpdateManager,
    app_version,
    newest_app_release,
)
from video_grouper.version import app_version_string

# --- Stamping (scripts/stamp_version.py) ------------------------------------


def test_a_tag_build_is_that_release():
    assert stamp("refs/tags/v0.5.15", ["v0.5.14"], 1438) == ("0.5.15", "0")


def test_a_dev_build_is_the_next_patch_numbered_by_commit_count():
    assert stamp("refs/heads/main", ["v0.5.13", "v0.5.14"], 1438) == ("0.5.15", "1438")
    assert stamp("refs/pull/288/merge", ["v0.5.14"], 1439) == ("0.5.15", "1439")


def test_only_release_tags_count():
    tags = ["v0.5.14", "field-outline-v3.0.0", "v0.9.0.dev3", "v0.5.9", "vnext"]
    assert newest_release(tags) == (0, 5, 14)  # numeric, not string, order
    assert stamp("refs/heads/main", tags, 7) == ("0.5.15", "7")


def test_no_release_tag_yet():
    assert stamp("refs/heads/main", [], 3) == ("0.0.1", "3")


# --- The version the app reports (video_grouper.version) ---------------------


def test_app_version_string():
    assert app_version_string("0.5.15", "0") == "0.5.15"
    assert app_version_string("0.5.15", "") == "0.5.15"
    assert app_version_string("0.5.15", "1438") == "0.5.15.dev1438"


def test_dev_builds_order_between_releases():
    old_dev = Version("0.0.0")  # what every dev build reported before
    a = Version(app_version_string("0.5.15", "1438"))
    b = Version(app_version_string("0.5.15", "1439"))
    assert old_dev < Version("0.5.14") < a < b < Version("0.5.15")


# --- Release tags the updater reads (update_manager) --------------------------


def test_the_updater_reads_dev_tags_and_still_ignores_model_releases():
    assert app_version("v0.5.15.dev1438") == Version("0.5.15.dev1438")
    assert app_version("v0.5.15") == Version("0.5.15")
    assert app_version("field-outline-v3.0.0") is None
    assert app_version("v0.5.15-rc1") is None
    releases = [
        {"tag_name": "v0.5.14"},
        {"tag_name": "field-outline-v3.0.0"},
        {"tag_name": "v0.5.15"},
        {"tag_name": "v0.5.16", "draft": True},
    ]
    assert newest_app_release(releases)["tag_name"] == "v0.5.15"


# --- The local release server (scripts/serve_test_release.py) ----------------


@pytest.fixture
def artifact(tmp_path):
    """A CI artifact: the installer and the version.json beside it."""
    exe = tmp_path / "SoccerCamSetup.exe"
    exe.write_bytes(b"MZ" + b"\0" * 64)
    (tmp_path / "version.json").write_text(
        json.dumps(
            {
                "version": "0.5.15.dev1438",
                "base_version": "0.5.15",
                "build_number": "1438",
            }
        ),
        encoding="utf-8",
    )
    return exe


def test_the_server_advertises_the_installers_own_version(artifact):
    assert advertised_version(artifact) == "0.5.15.dev1438"
    assert advertised_version(artifact, requested="0.5.15.dev1438") == "0.5.15.dev1438"


def test_the_server_refuses_another_version(artifact):
    with pytest.raises(SystemExit, match="not this installer's version"):
        advertised_version(artifact, requested="0.0.1")


def test_without_version_json_a_version_must_be_given(tmp_path):
    exe = tmp_path / "SoccerCamSetup.exe"
    exe.write_bytes(b"MZ")
    with pytest.raises(SystemExit, match="No version.json"):
        advertised_version(exe)
    assert advertised_version(exe, requested="0.5.15.dev9") == "0.5.15.dev9"


def test_legacy_bootstrap_serves_below_the_build(artifact, tmp_path):
    assert (
        advertised_version(artifact, legacy_bootstrap=True) == LEGACY_BOOTSTRAP_VERSION
    )
    old = tmp_path / "old"
    old.mkdir()
    (old / "SoccerCamSetup.exe").write_bytes(b"MZ")
    (old / "version.json").write_text('{"version": "0.0.0"}', encoding="utf-8")
    with pytest.raises(SystemExit, match="needs a build above"):
        advertised_version(old / "SoccerCamSetup.exe", legacy_bootstrap=True)


# --- Serve, install, check again: no loop -------------------------------------


async def _check(current_version: str, release: dict) -> bool:
    response = Mock(status_code=200)
    response.json.return_value = release
    response.raise_for_status = Mock()
    client = AsyncMock()
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=False)
    client.get = AsyncMock(return_value=response)
    manager = UpdateManager(
        current_version=current_version,
        github_repo="mblakley/soccer-cam",
        api_url_override="http://127.0.0.1:9876/repos/mblakley/soccer-cam/releases/latest",
    )
    with patch("httpx.AsyncClient", return_value=client):
        has_update, _info = await manager.check_for_updates()
    return has_update


def _served_release(exe, version: str) -> dict:
    with TestClient(build_app(exe, version), base_url="http://127.0.0.1:9876") as c:
        return c.get("/repos/mblakley/soccer-cam/releases/latest").json()


@pytest.mark.asyncio
async def test_after_installing_the_served_build_the_next_check_finds_nothing(artifact):
    served = _served_release(artifact, advertised_version(artifact))
    assert served["tag_name"] == "v0.5.15.dev1438"
    # An older dev build takes it...
    assert await _check(app_version_string("0.5.15", "1400"), served) is True
    # ...and once it runs it, the same server offers it nothing.
    assert await _check(app_version_string("0.5.15", "1438"), served) is False


@pytest.mark.asyncio
async def test_legacy_bootstrap_installs_once_and_does_not_loop(artifact):
    served = _served_release(
        artifact, advertised_version(artifact, legacy_bootstrap=True)
    )
    assert served["tag_name"] == "v0.0.1"
    # An install from before this change reports 0.0.0 and takes it...
    assert await _check("0.0.0", served) is True
    # ...and the build it installed reports its own dev version: nothing newer.
    assert await _check(app_version_string("0.5.15", "1438"), served) is False


@pytest.mark.asyncio
async def test_a_dev_install_still_takes_the_next_real_release():
    release = {
        "tag_name": "v0.5.15",
        "assets": [
            {
                "name": "SoccerCamSetup.exe",
                "browser_download_url": "https://example.invalid/SoccerCamSetup.exe",
                "size": 1,
                "digest": "sha256:00",
            }
        ],
    }
    assert await _check(app_version_string("0.5.15", "1438"), release) is True
