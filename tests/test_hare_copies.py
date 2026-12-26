"""A recording is searched only from a copy with the checksum of its original."""

import re
import shutil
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


def test_the_job_scripts_copy_recordings_only_with_the_check():
    for name in ("run_game_test", "run_every_frame", "run_showcase"):
        text = (HARE / f"{name}.ps1").read_text(encoding="utf-8")
        assert "copy_clip.ps1" in text and "Copy-Clip $from $to" in text, name
        assert not re.search(r"Copy-Item .*\$from", text), name


def test_an_arm_with_x_and_y_is_trained_on_the_data_of_the_arm_without():
    text = (HARE / "run_round.ps1").read_text(encoding="utf-8")
    assert "$taught = $arm -replace '-xy$', ''" in text
    assert "if ($taught -ne $arm) { $a += '--pos' }" in text
    assert "set-$Set-$taught.json" in text and "$data-$taught-$Set" in text
