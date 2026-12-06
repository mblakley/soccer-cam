"""scripts/move_image_tags.sh, run against a stand-in registry.

A stub ``docker`` on PATH keeps the registry in files: ``tags/<tag>`` holds a
digest, ``images/<hex>`` the commit the image was built from. Writes and
read-backs can be made to fail for a named tag.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "move_image_tags.sh"
REPO = "acme/app"


def _bash() -> str | None:
    if os.name != "nt":
        return shutil.which("bash")
    # On Windows, Git's bash (System32's is WSL's, which does not see this
    # PATH; and a bare lookup can hit a directory another package added).
    git = shutil.which("git")
    if not git:
        return None
    root = Path(git).resolve().parents[1]
    for bash in (root / "bin" / "bash.exe", root.parent / "bin" / "bash.exe"):
        if bash.is_file():
            return str(bash)
    return None


BASH = _bash()
pytestmark = pytest.mark.skipif(BASH is None, reason="needs a POSIX bash")

STUB = r"""#!/usr/bin/env bash
# docker buildx imagetools {inspect REF --format F | create --prefer-index=false -t REPO:TAG REPO@DIGEST}
set -u
reg="$REGISTRY"
[ "$1 $2" = "buildx imagetools" ] || { echo "unexpected: $*" >&2; exit 9; }
case "$3" in
inspect)
    ref=$4; fmt=$6
    if [[ "$ref" == *@* ]]; then
        digest=${ref#*@}
        [ -f "$reg/images/${digest#sha256:}" ] || { echo "ERROR: $ref: not found" >&2; exit 1; }
    else
        tag=${ref#*:}
        [ -f "$reg/tags/$tag" ] || { echo "ERROR: $ref: not found" >&2; exit 1; }
        [ "${FAIL_INSPECT_TAG:-}" = "$tag" ] && { echo "ERROR: registry unavailable" >&2; exit 1; }
        digest=$(cat "$reg/tags/$tag")
    fi
    if [[ "$fmt" == *Manifest.Digest* ]]; then printf '"%s"\n' "$digest"
    else cat "$reg/images/${digest#sha256:}"; echo; fi
    ;;
create)
    tag=${6#*:}; src=${7#*@}
    echo "create $tag $src" >> "$reg/log"
    [ "${FAIL_CREATE_TAG:-}" = "$tag" ] && { echo "ERROR: denied" >&2; exit 1; }
    # Once: the registry stores something else (a concurrent writer, say).
    if [ "${WRONG_READBACK_TAG:-}" = "$tag" ] && [ ! -e "$reg/corrupted" ]; then
        touch "$reg/corrupted"; echo "sha256:$(printf 'f%.0s' {1..64})" > "$reg/tags/$tag"
    else echo "$src" > "$reg/tags/$tag"; fi
    ;;
*) echo "unexpected: $*" >&2; exit 9 ;;
esac
"""


def _digest(c: str) -> str:
    return "sha256:" + c * 64


OLD_IMG, NEW_IMG, CUDA_IMG = _digest("1"), _digest("2"), _digest("3")


@pytest.fixture
def world(tmp_path):
    """A git history old -> new, and a registry holding images from both."""
    repo = tmp_path / "src"
    repo.mkdir()

    def git(*a):
        return subprocess.run(
            ["git", "-C", str(repo), *a], check=True, capture_output=True, text=True
        ).stdout.strip()

    git("init", "-q")
    git(
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@t",
        "commit",
        "-q",
        "--allow-empty",
        "-m",
        "old",
    )
    old = git("rev-parse", "HEAD")
    git(
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@t",
        "commit",
        "-q",
        "--allow-empty",
        "-m",
        "new",
    )
    new = git("rev-parse", "HEAD")

    reg = tmp_path / "registry"
    (reg / "tags").mkdir(parents=True)
    (reg / "images").mkdir()
    for d, rev in ((OLD_IMG, old), (NEW_IMG, new), (CUDA_IMG, new)):
        # Named by hex alone: a ":" in a Windows file name opens a data stream.
        (reg / "images" / d.removeprefix("sha256:")).write_text(rev, encoding="utf-8")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "docker").write_text(STUB, encoding="utf-8", newline="\n")
    (bin_dir / "docker").chmod(0o755)

    class World:
        def __init__(self):
            self.old, self.new, self.reg, self.repo = old, new, reg, repo

        def tag(self, name, digest=None):
            path = reg / "tags" / name
            if digest is not None:
                path.write_text(digest + "\n", encoding="utf-8")
            return path.read_text(encoding="utf-8").strip() if path.exists() else None

        def run(self, revision, *pairs, older=None, cwd=None, **env):
            e = {**os.environ, "REGISTRY": str(reg), **env}
            e["PATH"] = str(bin_dir) + os.pathsep + e["PATH"]
            return subprocess.run(
                [
                    str(BASH),
                    str(SCRIPT),
                    *([f"--older={older}"] if older else []),
                    REPO,
                    revision,
                    *pairs,
                ],
                cwd=cwd or repo,
                env=e,
                capture_output=True,
                text=True,
            )

    return World()


def test_moves_every_tag_and_reads_each_back(world):
    r = world.run(world.new, f"latest={NEW_IMG}", f"cuda-candidate={CUDA_IMG}")
    assert r.returncode == 0, r.stderr
    assert world.tag("latest") == NEW_IMG
    assert world.tag("cuda-candidate") == CUDA_IMG


def test_an_older_commit_never_replaces_a_newer_one(world):
    """A run of an earlier commit that publishes after a later one moves
    nothing (runs of one ref are serialized, so this check is not raced)."""
    world.tag("latest", NEW_IMG)
    r = world.run(world.old, f"latest={OLD_IMG}")
    assert r.returncode == 0, r.stderr
    assert "later commit" in r.stdout
    assert world.tag("latest") == NEW_IMG
    assert not (world.reg / "log").exists()


@pytest.mark.parametrize("older, code, moved", [("fail", 3, False), ("allow", 0, True)])
def test_an_older_image_is_refused_or_allowed_on_request(world, older, code, moved):
    """Promoting by hand: an older image over a newer one fails, unless a
    rollback is asked for."""
    world.tag("latest-cuda", NEW_IMG)
    r = world.run(world.old, f"latest-cuda={OLD_IMG}", older=older)
    assert r.returncode == code, r.stderr
    assert world.tag("latest-cuda") == (OLD_IMG if moved else NEW_IMG)


def test_an_image_of_an_unknown_commit_fails_closed(world):
    """Which is newer cannot be told: nothing moves, and the job fails."""
    other = _digest("4")
    (world.reg / "images" / other.removeprefix("sha256:")).write_text(
        "ab" * 20, encoding="utf-8"
    )
    world.tag("latest", other)
    r = world.run(world.new, f"latest={NEW_IMG}")
    assert r.returncode == 1 and "not in the commit history" in r.stderr
    assert world.tag("latest") == other


def test_a_shallow_history_fails_closed(world, tmp_path):
    """A shallow clone cannot show ancestry: it must not skip or move."""
    import subprocess

    shallow = tmp_path / "shallow"
    subprocess.run(
        ["git", "clone", "-q", "--depth", "1", f"file://{world.repo}", str(shallow)],
        check=True,
        capture_output=True,
    )
    world.tag("latest", OLD_IMG)
    r = world.run(world.new, f"latest={NEW_IMG}", cwd=shallow)
    assert r.returncode == 1 and "shallow" in r.stderr
    assert world.tag("latest") == OLD_IMG


def test_a_newer_commit_replaces_an_older_one(world):
    world.tag("latest", OLD_IMG)
    assert world.run(world.new, f"latest={NEW_IMG}").returncode == 0
    assert world.tag("latest") == NEW_IMG


@pytest.mark.parametrize("fail", ["FAIL_CREATE_TAG", "WRONG_READBACK_TAG"])
def test_a_failed_write_puts_the_moved_tags_back(world, fail):
    world.tag("cuda-candidate", OLD_IMG)
    world.tag("latest", OLD_IMG)
    r = world.run(
        world.new, f"cuda-candidate={CUDA_IMG}", f"latest={NEW_IMG}", **{fail: "latest"}
    )
    assert r.returncode == 1
    assert world.tag("cuda-candidate") == OLD_IMG  # rolled back
    assert world.tag("latest") == OLD_IMG


def test_a_missing_source_moves_nothing(world):
    r = world.run(world.new, f"latest={NEW_IMG}", f"cuda-candidate={_digest('9')}")
    assert r.returncode == 1
    assert world.tag("latest") is None


def test_a_registry_error_is_not_taken_for_a_missing_tag(world):
    """Reading what a tag holds fails for a reason other than 'not found':
    nothing moves (it would otherwise skip the newer-commit check)."""
    world.tag("latest", NEW_IMG)
    r = world.run(world.old, f"latest={OLD_IMG}", FAIL_INSPECT_TAG="latest")
    assert r.returncode == 1
    assert world.tag("latest") == NEW_IMG


@pytest.mark.parametrize(
    "args",
    [
        ("not-a-sha", f"latest={NEW_IMG}"),
        (None, "latest=sha256:abc"),
        (None, f"bad/tag={NEW_IMG}"),
    ],
)
def test_bad_arguments_move_nothing(world, args):
    revision, pair = args
    r = world.run(revision or world.new, pair)
    assert r.returncode == 2
    assert world.tag("latest") is None
