"""Tests for PluginManager: sync, verification gating, refresh-on-headroom, load."""

import hashlib
import json
import zipfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from video_grouper.plugins.plugin_manager import PluginManager


@pytest.fixture(autouse=True)
def mock_file_system():
    yield None


@pytest.fixture(autouse=True)
def mock_httpx():
    yield None


@pytest.fixture(autouse=True)
def mock_ffmpeg():
    yield None


USER_ID = "11111111-1111-1111-1111-111111111111"


def _keypair() -> tuple[Ed25519PrivateKey, str]:
    priv = Ed25519PrivateKey.generate()
    pub_hex = (
        priv.public_key()
        .public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
        .hex()
    )
    return priv, pub_hex


def _canonical(obj: dict) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _make_signed_zip(
    zip_path: Path,
    priv: Ed25519PrivateKey,
    *,
    version: str = "1.0.0",
    user_id: str = USER_ID,
    expires_in_days: int = 30,
    plugin_source: bytes = b"VALUE = 42\n",
    helper_source: bytes | None = None,
) -> None:
    plugin_files = {
        "plugin/__init__.py": plugin_source,
    }
    if helper_source is not None:
        plugin_files["plugin/helper.py"] = helper_source
    files_meta = [
        {"path": p, "sha256": hashlib.sha256(c).hexdigest()}
        for p, c in plugin_files.items()
    ]
    expires = datetime.now(UTC) + timedelta(days=expires_in_days)
    manifest = {
        "plugin_key": "premium.test.feature",
        "version": version,
        "user_id": user_id,
        "issued_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "expires_at": expires.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "files": files_meta,
    }
    manifest_bytes = _canonical(manifest)
    signature = priv.sign(manifest_bytes)
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("manifest.json", manifest_bytes)
        zf.writestr("manifest.json.sig", signature.hex())
        for p, c in plugin_files.items():
            zf.writestr(p, c)


def _make_ttt_client(priv: Ed25519PrivateKey, *, available: list[dict]) -> MagicMock:
    """An IEntitlements stand-in (PluginManager only sees the port)."""
    client = MagicMock()
    client.licensee = MagicMock(return_value=USER_ID)
    client.list_plugins = MagicMock(return_value=available)

    def fake_download(key: str, dest_path: Path) -> None:
        _make_signed_zip(dest_path, priv, version=_version_for(available, key))

    client.fetch_plugin = MagicMock(side_effect=fake_download)
    return client


def _version_for(available: list[dict], key: str) -> str:
    for entry in available:
        if entry["key"] == key:
            return entry.get("version", "1.0.0")
    return "1.0.0"


# ---------------------------------------------------------------------------
# sync + install
# ---------------------------------------------------------------------------


class TestSyncInstall:
    def test_downloads_and_installs_new_plugin(self, tmp_path):
        priv, pub = _keypair()
        client = _make_ttt_client(
            priv,
            available=[
                {"key": "premium.test.feature", "version": "1.0.0"},
            ],
        )
        mgr = PluginManager(client, tmp_path, public_keys=[pub])
        mgr.sync_plugins()

        plugin_dir = tmp_path / "plugins" / "premium.test.feature"
        assert plugin_dir.is_dir()
        assert (plugin_dir / "manifest.json").is_file()
        assert (plugin_dir / "plugin" / "__init__.py").is_file()

    def test_skips_when_already_up_to_date(self, tmp_path):
        priv, pub = _keypair()
        client = _make_ttt_client(
            priv,
            available=[
                {"key": "premium.test.feature", "version": "1.0.0"},
            ],
        )
        mgr = PluginManager(client, tmp_path, public_keys=[pub])
        mgr.sync_plugins()
        assert client.fetch_plugin.call_count == 1

        # Second sync with same version + fresh manifest — no re-download
        client.fetch_plugin.reset_mock()
        mgr.sync_plugins()
        assert client.fetch_plugin.call_count == 0

    def test_refresh_on_expiry_headroom(self, tmp_path):
        priv, pub = _keypair()
        # Install a plugin manually with a manifest expiring in 5 days
        plugin_dir = tmp_path / "plugins" / "premium.test.feature"
        plugin_dir.mkdir(parents=True)
        staging_zip = tmp_path / "staging.zip"
        _make_signed_zip(staging_zip, priv, version="1.0.0", expires_in_days=5)
        with zipfile.ZipFile(staging_zip) as zf:
            zf.extractall(plugin_dir)

        client = _make_ttt_client(
            priv,
            available=[
                {"key": "premium.test.feature", "version": "1.0.0"},
            ],
        )
        # 7-day headroom on a 5-day manifest → refresh triggers
        mgr = PluginManager(
            client, tmp_path, public_keys=[pub], refresh_headroom_days=7
        )
        mgr.sync_plugins()
        assert client.fetch_plugin.call_count == 1

    def test_bad_signature_refuses_install(self, tmp_path):
        priv, _ = _keypair()
        _, wrong_pub = _keypair()
        client = _make_ttt_client(
            priv,
            available=[
                {"key": "premium.test.feature", "version": "1.0.0"},
            ],
        )
        mgr = PluginManager(client, tmp_path, public_keys=[wrong_pub])
        mgr.sync_plugins()
        assert not (tmp_path / "plugins" / "premium.test.feature").exists()

    def test_removes_plugin_no_longer_available_but_keeps_community(self, tmp_path):
        community_init = tmp_path / "plugins" / "community" / "example" / "__init__.py"
        community_init.parent.mkdir(parents=True)
        community_init.write_text("VALUE = 17\n", encoding="utf-8")
        priv, pub = _keypair()
        client = _make_ttt_client(
            priv,
            available=[
                {"key": "premium.test.feature", "version": "1.0.0"},
            ],
        )
        mgr = PluginManager(client, tmp_path, public_keys=[pub])
        mgr.sync_plugins()
        assert (tmp_path / "plugins" / "premium.test.feature").is_dir()

        client.list_plugins.return_value = []
        mgr.sync_plugins()
        assert not (tmp_path / "plugins" / "premium.test.feature").exists()
        assert community_init.read_text(encoding="utf-8") == "VALUE = 17\n"

    @pytest.mark.parametrize("reserved_key", ["community", "Community"])
    def test_rejects_reserved_community_key(self, reserved_key, tmp_path):
        community_init = tmp_path / "plugins" / "community" / "example" / "__init__.py"
        community_init.parent.mkdir(parents=True)
        community_init.write_text("VALUE = 17\n", encoding="utf-8")
        priv, pub = _keypair()
        client = _make_ttt_client(
            priv, available=[{"key": reserved_key, "version": "1.0.0"}]
        )

        PluginManager(client, tmp_path, public_keys=[pub]).sync_plugins()

        client.fetch_plugin.assert_not_called()
        assert community_init.read_text(encoding="utf-8") == "VALUE = 17\n"

    def test_no_current_user_refuses_install(self, tmp_path):
        priv, pub = _keypair()
        client = _make_ttt_client(
            priv,
            available=[
                {"key": "premium.test.feature", "version": "1.0.0"},
            ],
        )
        client.licensee = MagicMock(return_value=None)
        mgr = PluginManager(client, tmp_path, public_keys=[pub])
        mgr.sync_plugins()
        assert not (tmp_path / "plugins" / "premium.test.feature").exists()


# ---------------------------------------------------------------------------
# load
# ---------------------------------------------------------------------------


class TestLoad:
    def test_loads_valid_plugin(self, tmp_path):
        priv, pub = _keypair()
        client = _make_ttt_client(
            priv,
            available=[
                {"key": "premium.test.feature", "version": "1.0.0"},
            ],
        )
        mgr = PluginManager(client, tmp_path, public_keys=[pub])
        mgr.sync_plugins()
        mgr.load_plugins()
        assert "premium.test.feature" in mgr.get_loaded_plugins()

    def test_does_not_verify_community_as_signed_cache(self, tmp_path, monkeypatch):
        (tmp_path / "plugins" / "community").mkdir(parents=True)
        priv, pub = _keypair()
        client = _make_ttt_client(priv, available=[])
        verify = MagicMock(return_value=False)
        monkeypatch.setattr(
            "video_grouper.plugins.plugin_manager.verify_extracted_plugin", verify
        )

        PluginManager(client, tmp_path, public_keys=[pub]).load_plugins()

        verify.assert_not_called()

    def test_skips_tampered_plugin(self, tmp_path):
        priv, pub = _keypair()
        client = _make_ttt_client(
            priv,
            available=[
                {"key": "premium.test.feature", "version": "1.0.0"},
            ],
        )
        mgr = PluginManager(client, tmp_path, public_keys=[pub])
        mgr.sync_plugins()

        # Tamper with the extracted file after install
        tampered = (
            tmp_path / "plugins" / "premium.test.feature" / "plugin" / "__init__.py"
        )
        tampered.write_bytes(b"VALUE = 999\n")

        mgr.load_plugins()
        assert "premium.test.feature" not in mgr.get_loaded_plugins()


# ---------------------------------------------------------------------------
# signed out: against the port (FakeEntitlements), nothing is removed/unloaded
# ---------------------------------------------------------------------------

KEY = "premium.test.feature"


def _signed_in_fake(tmp_path, priv, **bundle_options):
    from video_grouper.integrations.entitlements.fake import FakeEntitlements

    bundle = tmp_path / "bundle.zip"
    _make_signed_zip(bundle, priv, **bundle_options)
    return FakeEntitlements(
        licensee=USER_ID,
        plugins={KEY: bundle.read_bytes()},
        plugin_listing=[{"key": KEY, "version": "1.0.0"}],
    )


class TestSignedOut:
    def test_signed_out_keeps_installed_and_loaded_plugins(self, tmp_path):
        priv, pub = _keypair()
        ent = _signed_in_fake(tmp_path, priv)
        mgr = PluginManager(ent, tmp_path, public_keys=[pub])
        mgr.sync_plugins()
        mgr.load_plugins()
        assert KEY in mgr.get_loaded_plugins()

        ent._licensee = None  # signed out (token expired, offline, ...)
        mgr.sync_plugins()
        mgr.check_entitlements()
        assert (tmp_path / "plugins" / KEY / "manifest.json").is_file()
        assert KEY in mgr.get_loaded_plugins()

        # Signed in again and genuinely no longer entitled: removed.
        ent._licensee = USER_ID
        ent.plugin_listing = []
        mgr.sync_plugins()
        mgr.check_entitlements()
        assert not (tmp_path / "plugins" / KEY).exists()
        assert KEY not in mgr.get_loaded_plugins()

    def test_an_empty_list_from_a_signed_out_provider_removes_nothing(self, tmp_path):
        """Belt and braces: a provider that answers [] instead of raising
        while not available doesn't wipe the installed plugins."""
        priv, pub = _keypair()
        ent = _signed_in_fake(tmp_path, priv)
        mgr = PluginManager(ent, tmp_path, public_keys=[pub])
        mgr.sync_plugins()
        mgr.load_plugins()

        ent._licensee = None
        ent.list_plugins = lambda: []  # type: ignore[method-assign]
        mgr.sync_plugins()
        mgr.check_entitlements()
        assert (tmp_path / "plugins" / KEY).is_dir()
        assert KEY in mgr.get_loaded_plugins()


@pytest.mark.parametrize("removal", ["entitlement", "sync", "invalid_cache"])
def test_signed_detectors_only_live_with_verified_plugin(tmp_path, removal):
    from video_grouper.inference.detector_registry import detector_families

    family = "signed_test"
    priv, pub = _keypair()
    ent = _signed_in_fake(
        tmp_path,
        priv,
        helper_source=b"VALUE = 42.0\n",
        plugin_source=b"""\
import plugin
from . import helper
from video_grouper.inference.detector_registry import register_detector


class Detector:
    def __init__(self, session, config):
        pass

    def detect(self, frame):
        from .helper import VALUE
        return [(VALUE, 20.0, 0.8, None)]

    def close(self):
        pass


assert plugin.__name__ == __name__
register_detector("signed_test", Detector)
""",
    )
    mgr = PluginManager(ent, tmp_path, public_keys=[pub])
    mgr.sync_plugins()
    wrong_pub = _keypair()[1]
    PluginManager(ent, tmp_path, public_keys=[wrong_pub]).load_plugins()
    assert family not in detector_families()

    try:
        mgr.load_plugins()
        detector = detector_families()[family].factory(None, None)
        assert detector.detect(None) == [(42.0, 20.0, 0.8, None)]
        ent._licensee = None
        mgr.check_entitlements()
        assert family in detector_families()
        ent._licensee = USER_ID

        match removal:
            case "entitlement":
                ent.plugin_listing = []
                mgr.check_entitlements()
            case "sync":
                ent.plugin_listing = []
                mgr.sync_plugins()
            case "invalid_cache":
                init = tmp_path / "plugins" / KEY / "plugin" / "__init__.py"
                init.write_text("VALUE = 999\n", encoding="utf-8")
                mgr.load_plugins()
        assert family not in detector_families()
        assert KEY not in mgr.get_loaded_plugins()
    finally:
        ent.plugin_listing = []
        mgr.check_entitlements()
