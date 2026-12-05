"""Signing keys and node capabilities follow the release, not a frozen copy.

Earlier releases wrote the default signing keys and worker capabilities into
config.ini on every save, so a key rotation, a revocation or a new capability
in a later release never reached existing installs. The release now supplies
them; config.ini holds only what an operator added (extra keys) or narrowed
(fewer capabilities). Config migration v5 strips the frozen copies.
"""

from __future__ import annotations

import configparser
from pathlib import Path

import pytest

from video_grouper.utils import config as config_module
from video_grouper.utils.config import (
    RELEASE_NODE_CAPABILITIES,
    RELEASE_SIGNING_PUBLIC_KEYS,
    Config,
    NodeConfig,
    StorageConfig,
    TTTConfig,
    load_config,
    save_config,
)
from video_grouper.utils.config_migrations import migrate, migrate_config_file

OLD_KEY = "a0c4e0e103b82c60e567b8521cbff1778e4947116db17f081228b1eeafa899f2"
NEW_KEY = "b" * 64
OWN_KEY = "c" * 64


def _upgraded_install(tmp_path: Path, keys: str, capabilities: str) -> Path:
    """A config.ini as a version-4 release left it."""
    path = tmp_path / "config.ini"
    save_config(Config(storage=StorageConfig(path=str(tmp_path))), path)
    parser = configparser.ConfigParser()
    parser.read(path, encoding="utf-8")
    parser["SCHEMA"]["version"] = "4"
    parser["TTT"]["plugin_signing_public_keys"] = keys
    if "NODE" not in parser:
        parser["NODE"] = {}
    parser["NODE"]["capabilities"] = capabilities
    with path.open("w", encoding="utf-8") as f:
        parser.write(f)
    return path


def test_a_rotated_key_reaches_an_upgraded_install(tmp_path, monkeypatch):
    path = _upgraded_install(
        tmp_path, f"['{OLD_KEY}']", "['combine', 'trim', 'pipeline']"
    )
    migrate_config_file(path)
    # A later release rotates: the new key replaces the old one.
    monkeypatch.setattr(config_module, "RELEASE_SIGNING_PUBLIC_KEYS", (NEW_KEY,))
    ttt = load_config(path).ttt
    assert ttt.trusted_signing_keys() == [NEW_KEY]
    assert OLD_KEY not in ttt.trusted_signing_keys(), "revoked key still trusted"


def test_an_operator_added_key_survives_the_upgrade_and_saves(tmp_path):
    path = _upgraded_install(tmp_path, f"['{OLD_KEY}', '{OWN_KEY}']", "[]")
    migrate_config_file(path)
    config = load_config(path)
    assert config.ttt.plugin_signing_public_keys == [OWN_KEY]
    assert config.ttt.trusted_signing_keys() == [*RELEASE_SIGNING_PUBLIC_KEYS, OWN_KEY]
    save_config(config, path)
    assert OLD_KEY not in path.read_text(encoding="utf-8")


def test_a_fresh_config_never_writes_the_release_keys(tmp_path):
    path = tmp_path / "config.ini"
    save_config(Config(storage=StorageConfig(path=str(tmp_path))), path)
    assert OLD_KEY not in path.read_text(encoding="utf-8")
    assert load_config(path).ttt.trusted_signing_keys() == list(
        RELEASE_SIGNING_PUBLIC_KEYS
    )


def test_a_new_capability_reaches_an_upgraded_worker(tmp_path, monkeypatch):
    path = _upgraded_install(
        tmp_path, f"['{OLD_KEY}']", "['combine', 'trim', 'pipeline']"
    )
    migrate_config_file(path)
    monkeypatch.setattr(
        config_module,
        "RELEASE_NODE_CAPABILITIES",
        (*RELEASE_NODE_CAPABILITIES, "detect"),
    )
    assert "detect" in load_config(path).node.advertised_capabilities()


def test_a_narrowed_capability_list_is_kept(tmp_path):
    path = _upgraded_install(tmp_path, "[]", "['combine']")
    migrate_config_file(path)
    assert load_config(path).node.advertised_capabilities() == ["combine"]


@pytest.mark.parametrize(
    ("keys", "expected"),
    [
        (f"['{OLD_KEY}']", "[]"),
        (OLD_KEY, "[]"),  # hand-edited, comma form
        (f"['{OLD_KEY.upper()}', '{OWN_KEY}']", f"['{OWN_KEY}']"),
        ("[]", "[]"),
    ],
)
def test_the_migration_keeps_only_added_keys(keys, expected):
    raw, applied = migrate(
        {
            "SCHEMA": {"version": "4"},
            "TTT": {"plugin_signing_public_keys": keys},
        }
    )
    assert 5 in [m.version for m in applied]
    assert raw["TTT"]["plugin_signing_public_keys"] == expected


def test_trusted_keys_have_no_repeats():
    ttt = TTTConfig(plugin_signing_public_keys=[*RELEASE_SIGNING_PUBLIC_KEYS, OWN_KEY])
    assert ttt.trusted_signing_keys() == [*RELEASE_SIGNING_PUBLIC_KEYS, OWN_KEY]


def test_licensed_models_trust_the_release_keys():
    from video_grouper.task_processors.pipeline_processor import _trusted_signing_keys

    config = Config(storage=StorageConfig(path="."))
    assert _trusted_signing_keys(config) == list(RELEASE_SIGNING_PUBLIC_KEYS)
    config.ttt.plugin_signing_public_keys = [OWN_KEY]
    assert _trusted_signing_keys(config)[-1] == OWN_KEY


def test_node_default_is_the_release_set():
    assert NodeConfig().advertised_capabilities() == list(RELEASE_NODE_CAPABILITIES)


def test_a_release_key_is_never_kept_as_an_extra(tmp_path):
    ttt = TTTConfig(
        plugin_signing_public_keys=[RELEASE_SIGNING_PUBLIC_KEYS[0].upper(), OWN_KEY]
    )
    assert ttt.plugin_signing_public_keys == [OWN_KEY]


def test_a_saved_release_key_does_not_survive_its_revocation(tmp_path, monkeypatch):
    """Load and save without migrating first (e.g. an old file the editor
    saves): the frozen key still isn't written, so revoking it works."""
    path = _upgraded_install(tmp_path, f"['{OLD_KEY}']", "[]")
    save_config(load_config(path), path)
    assert OLD_KEY not in path.read_text(encoding="utf-8")
    monkeypatch.setattr(config_module, "RELEASE_SIGNING_PUBLIC_KEYS", (NEW_KEY,))
    assert OLD_KEY not in load_config(path).ttt.trusted_signing_keys()


def test_malformed_and_non_string_keys_are_not_trusted():
    ttt = TTTConfig(plugin_signing_public_keys=["not-hex", "ab" * 10, OWN_KEY])
    assert ttt.plugin_signing_public_keys == [OWN_KEY]
    raw, _ = migrate(
        {
            "SCHEMA": {"version": "4"},
            "TTT": {"plugin_signing_public_keys": "[" + "1" * 64 + "]"},
        }
    )
    assert raw["TTT"]["plugin_signing_public_keys"] == "[]"


def test_an_explicit_empty_capability_list_keeps_its_old_meaning():
    raw, _ = migrate({"SCHEMA": {"version": "4"}, "NODE": {"capabilities": "[]"}})
    assert raw["NODE"]["capabilities"] == "['combine', 'trim']"


def test_a_capability_the_release_dropped_is_not_advertised(monkeypatch):
    node = NodeConfig(capabilities=["combine", "pipeline"])
    monkeypatch.setattr(config_module, "RELEASE_NODE_CAPABILITIES", ("combine", "trim"))
    assert node.advertised_capabilities() == ["combine"]


def test_listing_every_capability_follows_the_release():
    assert NodeConfig(capabilities=list(RELEASE_NODE_CAPABILITIES)).capabilities == []
