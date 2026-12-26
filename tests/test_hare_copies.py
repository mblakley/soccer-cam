"""A recording is searched only from a copy with the checksum of its original."""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from training.experiments.hare import common

HARE = Path(common.__file__).parent


@pytest.fixture(autouse=True)
def mock_file_system():
    """These tests copy real files."""


def test_a_copy_of_the_right_size_with_other_bytes_is_refused(tmp_path, monkeypatch):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"picture" * 1000)
    to = common.copy_checked(clip, tmp_path / "copy.mp4")
    assert to.read_bytes() == clip.read_bytes()

    def cut_short(source, to):
        whole = Path(source).read_bytes()
        Path(to).write_bytes(whole[:3000] + bytes(len(whole) - 3000))

    monkeypatch.setattr(shutil, "copyfile", cut_short)
    with pytest.raises(SystemExit, match="differs"):
        common.copy_checked(clip, to)


@pytest.mark.skipif(not shutil.which("powershell"), reason="needs Windows")
def test_a_listed_original_is_not_read_again_until_it_changes(tmp_path):
    game, to, listed = tmp_path / "game", tmp_path / "copy.mp4", tmp_path / "list.txt"
    game.mkdir()
    clip = game / "clip.mp4"

    def copy():
        script = "function Say($t) { Write-Output $t }; function Stop-Run($t) { Write-Output $t; exit 1 }; "  # fmt: skip
        script += f". '{HARE / 'copy_clip.ps1'}'; Copy-Clip (Get-Item -LiteralPath '{clip}') '{to}'"  # fmt: skip
        call = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script]  # fmt: skip
        env = os.environ | {"HARE_ORIGINALS": str(listed)}
        done = subprocess.run(call, env=env, capture_output=True, text=True, check=False)  # fmt: skip
        return done.returncode, done.stdout

    clip.write_bytes(b"first" * 100)
    os.utime(clip, (1e9, 1e9))
    assert copy() == (0, "") and to.read_bytes() == clip.read_bytes()
    assert len(listed.read_text().splitlines()) == 1
    # other bytes, same size and time: only a new reading could tell
    clip.write_bytes(b"other" * 100)
    os.utime(clip, (1e9, 1e9))
    assert copy() == (0, "") and to.read_bytes() == b"first" * 100
    # a damaged copy is always seen, and never replaced by other bytes than those listed
    to.write_bytes(b"first" * 60 + bytes(200))
    code, said = copy()
    assert code == 1 and "made anew" in said and "refused" in said
    # a new change time: the original is read and listed again
    os.utime(clip, (1.1e9, 1.1e9))
    code, said = copy()
    assert code == 0 and to.read_bytes() == b"other" * 100
    assert len(listed.read_text().splitlines()) == 2


def test_the_job_scripts_copy_recordings_only_with_the_check():
    for name in ("run_game_test", "run_every_frame", "run_showcase"):
        text = (HARE / f"{name}.ps1").read_text(encoding="utf-8")
        assert "copy_clip.ps1" in text and "Copy-Clip $from $to" in text, name
        assert not re.search(r"Copy-Item .*\$from", text), name


def test_a_model_scored_elsewhere_is_scored_as_the_round_does_it():
    done, there = ((HARE / f"{n}.ps1").read_text(encoding="utf-8") for n in ("run_round", "run_scores"))  # fmt: skip
    assert "[int]$Margin = 100" in there and "'--margin', \"$Margin\"" in there
    for text in (done, there):
        assert "'--far', '100000', '--floor', '0.05'" in text
        # the manifest says that the model is whole, so it is copied last
        assert "foreach ($f in 'hare.onnx', 'manifest.json') { Copy-Clip" in text
    assert "if ($Set -and -not $Publish) {   # every mark" in done


def test_an_arm_with_x_and_y_is_trained_on_the_data_of_the_arm_without():
    text = (HARE / "run_round.ps1").read_text(encoding="utf-8")
    assert "$taught = $arm -replace '-xy$', ''" in text
    assert "if ($taught -ne $arm) { $a += '--pos' }" in text
    assert "set-$Set-$taught.json" in text and "$data-$taught-$Set" in text
