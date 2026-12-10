"""Detection-row jobs: the frames a run reads, and the record of its code."""

import json
import subprocess

import pytest

from training.cli import row_jobs


def test_frames_file_is_sorted_and_distinct(tmp_path):
    path = tmp_path / "frames.json"
    path.write_text(json.dumps([12, 5, 12, 7]))
    assert row_jobs.wanted_frames(path, None, None, 4) == [5, 7, 12]


def test_range_needs_the_stride_grid():
    assert row_jobs.wanted_frames(None, 8, 20, 4) == [8, 12, 16]
    with pytest.raises(SystemExit):
        row_jobs.wanted_frames(None, 9, 20, 4)


def test_one_form_only(tmp_path):
    path = tmp_path / "frames.json"
    path.write_text("[1]")
    with pytest.raises(SystemExit):
        row_jobs.wanted_frames(path, 0, 8, 4)
    with pytest.raises(SystemExit):
        row_jobs.wanted_frames(None, 0, None, 4)
    path.write_text("[]")
    with pytest.raises(SystemExit):
        row_jobs.wanted_frames(path, None, None, 4)


def test_an_export_reads_its_revision(tmp_path):
    (tmp_path / "REVISION").write_text("abc123\n")
    assert row_jobs.code_state(tmp_path) == {
        "commit": "abc123",
        "dirty": False,
        "source": "export",
    }


def test_a_checkout_reports_commit_and_dirty(tmp_path):
    def git(*args):
        subprocess.run(
            ["git", "-C", str(tmp_path), *args], check=True, capture_output=True
        )

    git("init", "-q")
    (tmp_path / "a.txt").write_text("a")
    git("add", "a.txt")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "a")
    clean = row_jobs.code_state(tmp_path)
    assert (
        clean["source"] == "git"
        and clean["dirty"] is False
        and len(clean["commit"]) == 40
    )
    (tmp_path / "b.txt").write_text("b")
    assert row_jobs.code_state(tmp_path)["dirty"] is True
