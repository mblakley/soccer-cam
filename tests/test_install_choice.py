"""The installer's update-check choice reaches config.ini."""

from __future__ import annotations

from pathlib import Path

import pytest

from video_grouper.update import install_choice
from video_grouper.utils.config import create_default_config, load_config


@pytest.fixture(autouse=True)
def mock_file_system():
    """The real file system: these tests write config.ini."""
    yield None


def _config(tmp_path: Path):
    path = tmp_path / "config.ini"
    create_default_config(path, str(tmp_path))
    return load_config(path), path


@pytest.mark.parametrize(
    ("choice", "expected"), [("false", False), ("true", True), (" FALSE ", False)]
)
def test_a_valid_choice_is_written_to_config(tmp_path, choice, expected):
    config, path = _config(tmp_path)
    assert install_choice.apply_choice(config, path, choice) is True
    assert config.app.auto_update is expected
    assert load_config(path).app.auto_update is expected


@pytest.mark.parametrize("choice", [None, "", "maybe"])
def test_no_or_unknown_choice_changes_nothing(tmp_path, choice):
    config, path = _config(tmp_path)
    before = path.read_text(encoding="utf-8")
    assert install_choice.apply_choice(config, path, choice) is False
    assert path.read_text(encoding="utf-8") == before
    assert config.app.auto_update is True


def test_the_choice_is_cleared_only_after_it_applied(tmp_path, monkeypatch):
    config, path = _config(tmp_path)
    cleared = []
    monkeypatch.setattr(install_choice, "read_registry_choice", lambda: "false")
    monkeypatch.setattr(
        install_choice, "clear_registry_choice", lambda: cleared.append(True)
    )
    install_choice.apply_installer_choice(config, path)
    assert cleared == [True]
    assert load_config(path).app.auto_update is False

    cleared.clear()
    monkeypatch.setattr(install_choice, "read_registry_choice", lambda: None)
    install_choice.apply_installer_choice(config, path)
    assert cleared == []


def test_a_failure_never_stops_the_service(tmp_path, monkeypatch):
    config, path = _config(tmp_path)

    def boom():
        raise RuntimeError("registry unavailable")

    monkeypatch.setattr(install_choice, "read_registry_choice", boom)
    install_choice.apply_installer_choice(config, path)  # must not raise
