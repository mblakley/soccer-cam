"""The version and build number a Windows build is stamped with.

A build of a ``v*`` tag is that release: ``VERSION`` is the tag's version and
``BUILD_NUMBER`` is "0". Any other build is a dev build of the next patch
release after the newest ``vX.Y.Z`` tag reachable from it, numbered by its
commit count: the app then reports ``{VERSION}.dev{BUILD_NUMBER}`` (see
``video_grouper.version.app_version_string``). Before this, every dev build
was stamped 0.0.0, so an install could not tell one dev build from another,
and offering it any build above 0.0.0 for a local upgrade test offered it the
same build again after it installed.

CI runs this and appends its output to ``$GITHUB_ENV``::

    uv run python scripts/stamp_version.py >> $env:GITHUB_ENV
"""

from __future__ import annotations

import re
import subprocess
import sys

_RELEASE_TAG = re.compile(r"v([0-9]+)\.([0-9]+)\.([0-9]+)")


def newest_release(tags: list[str]) -> tuple[int, int, int] | None:
    """The highest ``vX.Y.Z`` among ``tags`` (other tags ignored)."""
    found = [
        tuple(int(g) for g in m.groups())
        for t in tags
        if (m := _RELEASE_TAG.fullmatch(t.strip()))
    ]
    return max(found) if found else None  # type: ignore[return-value]


def stamp(ref: str, tags: list[str], commit_count: int) -> tuple[str, str]:
    """``(VERSION, BUILD_NUMBER)`` for a build of ``ref`` (``GITHUB_REF``), given
    the tags reachable from it."""
    if ref.startswith("refs/tags/v"):
        return ref[len("refs/tags/v") :], "0"
    newest = newest_release(tags)
    if newest:
        major, minor, patch = newest
        version = f"{major}.{minor}.{patch + 1}"
    else:
        version = "0.0.1"  # no release yet
    return version, str(commit_count)


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def main() -> int:
    import os

    ref = os.environ.get("GITHUB_REF", "")
    tags = _git("tag", "--merged", "HEAD", "--list", "v*").splitlines()
    version, build = stamp(ref, tags, int(_git("rev-list", "--count", "HEAD")))
    print(f"VERSION={version}")
    print(f"BUILD_NUMBER={build}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
