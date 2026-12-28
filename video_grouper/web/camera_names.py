"""What a camera is called on the pages. Its name in config.ini keys its state and its
recordings, so that one never changes; the names setup gives are only shown in words."""

import re


def shown(name: str) -> str:
    if name.lower() == "default":
        return "Camera"
    numbered = re.fullmatch(r"camera(\d+)", name)
    return f"Camera {numbered[1]}" if numbered else name


def named(typed: str, name: str) -> str:
    """The name for config.ini when *typed* stands where ``shown(name)`` was."""
    typed = typed.strip()
    return name if typed == shown(name) else typed
