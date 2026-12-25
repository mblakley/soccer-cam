"""The guide describes the tray menu that the tray app really has."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_the_guide_lists_the_items_in_the_tray_menu():
    tray = (ROOT / "video_grouper/tray/main.py").read_text(encoding="utf-8")
    guide = (ROOT / "docs/GETTING_STARTED.md").read_text(encoding="utf-8")
    section = guide.split("### The Tray App", 1)[1].split("\n### ", 1)[0]

    in_menu = set(re.findall(r'QAction\("([^"]+)", self\)', tray))
    in_guide = set(re.findall(r"\*\*([^*]+)\*\*", section))

    assert "Open Dashboard" in in_menu
    assert in_guide == in_menu
