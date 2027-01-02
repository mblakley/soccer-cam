"""scripts/check_recording_data.py.

The check lets the year 2099 through, so the values it must report here use another
made-up year, put together at run time.
"""

import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "check_recording_data",
    Path(__file__).parents[1] / "scripts" / "check_recording_data.py",
)
check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check)

# Assembled so that this file passes the check it tests.
DATE = ".".join(["2031", "01", "02"])
KEY = DATE + "-03.04.05"
GAME = "flash__" + DATE
HASH = "0123456789abcdef" * 4


def _diff(path: str, *lines: str) -> str:
    return "\n".join([f"diff --git a/{path} b/{path}", "@@ -1 +7 @@", *lines])


@pytest.mark.parametrize(
    ("line", "kind"),
    [
        (f"see {KEY}", "game date key"),
        (f"{GAME}_vs_Nobody_home", "game id"),
        ("Rec" + "M01_DST" + "20310102_030405.mp4", "camera file name"),
        (f"played {DATE}", "date"),
        (f"sha256 {HASH}", "file hash"),
    ],
)
def test_added_line_is_reported_without_its_value(line, kind):
    assert check.check_diff(_diff("training/docs/X.md", "+" + line)) == [
        f"training/docs/X.md:7: {kind}"
    ]


@pytest.mark.parametrize(
    "line",
    [
        "flash__2099.01.02_vs_Nobody_home 2099.01.02-03.04.05",
        "a" * 64,
        f"{HASH}  # not-from-a-recording",
        "2026-01-02: a dated docs entry, version 1.2.3",
    ],
)
def test_made_up_and_ordinary_lines_pass(line):
    assert check.check_diff(_diff("tests/test_x.py", "+" + line)) == []


def test_bare_dates_and_hashes_pass_outside_docs_and_tests():
    assert check.check_diff(_diff("video_grouper/x.py", f"+{DATE} {HASH}")) == []
    assert check.check_diff(_diff("video_grouper/x.py", f"+{KEY}"))


def test_edited_line_passes_but_a_second_copy_does_not():
    path = "training/docs/X.md"
    assert check.check_diff(_diff(path, f"-{GAME} old", f"+{GAME} new")) == []
    assert check.check_diff(_diff(path, f"-{GAME}", f"+{GAME}", f"+{GAME}")) == [
        f"{path}:8: game id"
    ]


def test_moved_file_keeps_its_name():
    moved = "\n".join(
        [
            f"diff --git a/a/{GAME}.json b/a/{GAME}.json",
            "deleted file mode 100644",
            f"diff --git a/b/{GAME}.json b/b/{GAME}.json",
            "new file mode 100644",
        ]
    )
    assert check.check_diff(moved) == []


def test_new_file_name_and_pull_request_text():
    diff = f"diff --git a/x/{GAME}.json b/x/{GAME}.json\nnew file mode 100644"
    assert check.check_diff(diff) == ["a new file name: game id"]
    assert check.check_text("title", f"Fix {GAME}") == ["title, line 1: game id"]
