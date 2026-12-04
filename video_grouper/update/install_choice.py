"""Carry the installer's update-check choice into config.ini.

The Windows installer's privacy page asks whether Soccer-Cam may check for
updates and writes the answer to ``HKLM\\Software\\SoccerCam\\AutoUpdateChoice``
("true" or "false"). config.ini may not exist yet at that point (the service
writes it on first start), so the service applies the value here, at start,
after the config is loaded, and then deletes it: later changes made in the
dashboard win, and an upgrade does not reapply an old answer.
"""

from __future__ import annotations

import logging
from pathlib import Path

from video_grouper.utils.config import Config, save_config

logger = logging.getLogger(__name__)

REGISTRY_KEY = r"Software\SoccerCam"
REGISTRY_VALUE = "AutoUpdateChoice"


def read_registry_choice() -> str | None:
    """The pending installer choice, or None (no value, or not Windows)."""
    try:
        import winreg
    except ImportError:
        return None
    try:
        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            REGISTRY_KEY,
            0,
            winreg.KEY_READ | winreg.KEY_WOW64_64KEY,
        ) as key:
            value, _ = winreg.QueryValueEx(key, REGISTRY_VALUE)
            return str(value)
    except FileNotFoundError:
        return None  # no pending choice
    except OSError as exc:
        logger.error("could not read the installer's update choice: %s", exc)
        return None


def clear_registry_choice() -> None:
    try:
        import winreg
    except ImportError:
        return
    try:
        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            REGISTRY_KEY,
            0,
            winreg.KEY_SET_VALUE | winreg.KEY_WOW64_64KEY,
        ) as key:
            winreg.DeleteValue(key, REGISTRY_VALUE)
    except OSError as exc:
        logger.warning("could not clear the installer's update choice: %s", exc)


def apply_choice(config: Config, config_path: Path, choice: str | None) -> bool:
    """Set ``[APP] auto_update`` from the installer's choice.

    Returns True when the choice was a valid answer (applied, or already the
    configured value), so the caller may clear it. An unrecognised value is
    left alone and reported.
    """
    if choice is None:
        return False
    normalized = choice.strip().lower()
    if normalized not in ("true", "false"):
        logger.warning("ignoring installer update choice %r", choice)
        return False
    wanted = normalized == "true"
    if config.app.auto_update != wanted:
        config.app.auto_update = wanted
        save_config(config, config_path)
    logger.info(
        "update check %s, as chosen in the installer",
        "on" if wanted else "off",
    )
    return True


def apply_installer_choice(config: Config, config_path: Path) -> None:
    """Apply and clear a pending installer choice. Never raises."""
    try:
        if apply_choice(config, config_path, read_registry_choice()):
            clear_registry_choice()
    except Exception as exc:  # noqa: BLE001 -- must not stop the service starting
        logger.error("could not apply the installer's update choice: %s", exc)
