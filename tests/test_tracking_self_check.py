"""``--tracking-check``: the built program tracks a generated clip (the clip itself
and the exit codes; the build workflow runs the real thing in the built program)."""

import json
import sys

import pytest

from video_grouper.pipeline import self_check


@pytest.fixture(autouse=True)
def mock_file_system():  # noqa: PT004
    yield None


@pytest.fixture(autouse=True)
def mock_ffmpeg():  # noqa: PT004
    yield None


def test_the_generated_clip_has_the_frames_the_check_expects(tmp_path):
    clip = tmp_path / "clip-raw.mp4"
    self_check.write_clip(clip)
    assert self_check._frame_count(clip) == self_check.FRAMES


@pytest.mark.parametrize(("ok", "code"), [(True, 0), (False, 1)])
def test_the_exit_code_says_whether_tracking_worked(tmp_path, monkeypatch, ok, code):
    async def run_check(work):
        return {"ok": ok, "failed_step": None if ok else "ball_select"}

    monkeypatch.setattr(self_check, "run_check", run_check)
    out = tmp_path / "result.json"
    assert self_check.command([self_check.CHECK_ARG, str(out), str(tmp_path)]) == code
    assert json.loads(out.read_text(encoding="utf-8"))["ok"] is ok


def test_a_crash_still_writes_a_result_and_fails(tmp_path, monkeypatch):
    async def run_check(work):
        raise ModuleNotFoundError("No module named 'scipy._cyutility'")

    monkeypatch.setattr(self_check, "run_check", run_check)
    out = tmp_path / "result.json"
    assert self_check.command([self_check.CHECK_ARG, str(out)]) == 1
    assert "scipy._cyutility" in out.read_text(encoding="utf-8")


@pytest.mark.skipif(sys.platform != "win32", reason="the service is Windows-only")
def test_the_service_hands_the_flag_to_the_check(monkeypatch):
    pytest.importorskip("servicemanager")
    from video_grouper.service import main as service_main

    seen = []
    monkeypatch.setattr(self_check, "command", lambda argv: seen.append(argv) or 7)
    argv = [self_check.CHECK_ARG, "out.json"]
    monkeypatch.setattr(sys, "argv", ["SoccerCamService.exe", *argv])
    with pytest.raises(SystemExit) as stopped:
        service_main.main()
    assert stopped.value.code == 7
    assert seen == [argv]
