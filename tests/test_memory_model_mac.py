"""The short-lived unencrypted copies a Mac needs to open a licensed model."""

import os
import stat
import subprocess
import sys
import tempfile

import pytest

from video_grouper.inference import memory_model_mac

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="macOS folders")


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """What macOS compiled: one model from before, in a folder of the test's own."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "temp"))
    (tmp_path / "temp").mkdir()
    folder = tmp_path / "cache"
    (folder / "public").mkdir(parents=True)
    os.utime(folder / "public", (1, 1))
    monkeypatch.setattr(
        memory_model_mac, "_compiled_by_macos", lambda: list(folder.iterdir())
    )
    return folder


def _left(cache):
    return sorted(p.name for p in cache.iterdir()), list(
        (cache.parent / "temp").iterdir()
    )


@pytest.mark.parametrize("fails", [False, True])
def test_both_copies_are_deleted_after_opening(cache, fails):
    try:
        with memory_model_mac.private_folder() as folder:
            assert stat.S_IMODE(folder.stat().st_mode) == 0o700
            (folder / "weights").write_bytes(b"secret")
            (cache / "licensed").mkdir()
            memory_model_mac.remove_leftovers()  # another process: not its folder
            assert (folder / "weights").exists()
            if fails:
                raise RuntimeError("Core ML")
    except RuntimeError:
        assert fails
    assert _left(cache) == (["public"], [])


def test_what_a_killed_program_left_is_deleted_at_the_next_start(cache):
    code = (
        "import os, signal, sys, tempfile\n"
        "from video_grouper.inference import memory_model_mac as m\n"
        "tempfile.tempdir = sys.argv[1]\n"
        "with m.private_folder() as folder:\n"
        "    (folder / 'weights').write_bytes(b'secret')\n"
        "    os.mkdir(sys.argv[2])\n"
        "    os.kill(os.getpid(), signal.SIGKILL)\n"
    )
    temp = str(cache.parent / "temp")
    subprocess.run([sys.executable, "-c", code, temp, str(cache / "licensed")])
    assert len(_left(cache)[1]) == 1
    memory_model_mac.remove_leftovers()
    assert _left(cache) == (["public"], [])
