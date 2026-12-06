"""The dashboard's record of where detection ran (video_grouper.inference.execution_report)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from video_grouper.inference import execution_report
from video_grouper.pipeline.steps import gpu_fallback

CPU = {"gpu_fallback": True, "warning": "on the CPU", "providers": ["CPU"]}
GPU = {"gpu_fallback": False}


def test_a_run_that_started_earlier_does_not_replace_a_later_run(tmp_path):
    early, late = execution_report.start_run(), execution_report.start_run()
    assert execution_report.record(tmp_path, GPU, "rec-a", "phase", late) == "written"
    assert execution_report.record(tmp_path, CPU, "rec-a", "phase", early) == "stale"
    assert execution_report.read(tmp_path, "phase")["gpu_fallback"] is False


def test_run_order_does_not_follow_the_clock(tmp_path, monkeypatch):
    """A clock set back between two runs does not reorder them."""
    early = execution_report.start_run()
    monkeypatch.setattr(execution_report, "datetime", _ClockSetBack)
    late = execution_report.start_run()
    assert execution_report.record(tmp_path, GPU, "rec-a", "phase", late) == "written"
    assert execution_report.record(tmp_path, CPU, "rec-a", "phase", early) == "stale"


class _ClockSetBack:
    @staticmethod
    def now(tz=None):
        from datetime import datetime

        return datetime(2000, 1, 1, tzinfo=tz)


def test_the_same_run_can_rewrite_its_record(tmp_path):
    # Ball detection writes at the first frame and again at the end of a run.
    run = execution_report.start_run()
    assert execution_report.record(tmp_path, GPU, "rec-a", run=run) == "written"
    assert execution_report.record(tmp_path, CPU, "rec-a", run=run) == "written"
    assert execution_report.read(tmp_path)["gpu_fallback"] is True


def test_runs_are_ordered_per_recording(tmp_path):
    # Another recording's run, however it overlaps, is the latest run written.
    early, late = execution_report.start_run(), execution_report.start_run()
    assert execution_report.record(tmp_path, GPU, "rec-a", "phase", late) == "written"
    assert execution_report.record(tmp_path, CPU, "rec-b", "phase", early) == "written"
    record = execution_report.read(tmp_path, "phase")
    assert record["recording"] == "rec-b" and record["gpu_fallback"] is True
    # rec-a's later run is still remembered, however many recordings follow.
    for i in range(200):
        execution_report.record(tmp_path, GPU, f"rec-{i}", "phase")
    assert execution_report.record(tmp_path, CPU, "rec-a", "phase", early) == "stale"


def test_a_record_without_a_run_number_is_the_newest(tmp_path):
    assert execution_report.record(tmp_path, CPU, "rec-a", "phase") == "written"
    assert execution_report.record(tmp_path, GPU, "rec-a", "phase") == "written"
    assert execution_report.read(tmp_path, "phase")["gpu_fallback"] is False


def test_a_failed_write_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr(execution_report, "_write", lambda *_a: False)
    assert execution_report.record(tmp_path, CPU, "rec-a", "phase") == "failed"


def _ctx(tmp_path, sent):
    async def notify(title, message):
        sent.append(title)
        return True

    return SimpleNamespace(storage_path=tmp_path, notify=notify)


@pytest.mark.asyncio
async def test_a_fallback_is_alerted_even_when_its_record_cannot_be_written(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(gpu_fallback, "_alerted", set())
    monkeypatch.setattr(execution_report, "_write", lambda *_a: False)
    sent: list[str] = []
    await gpu_fallback.report(_ctx(tmp_path, sent), "phase", CPU, "rec-a")
    assert sent == ["Phase detection is running on the CPU"]


@pytest.mark.asyncio
async def test_a_stale_runs_fallback_is_not_alerted(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu_fallback, "_alerted", set())
    early, late = execution_report.start_run(), execution_report.start_run()
    sent: list[str] = []
    ctx = _ctx(tmp_path, sent)
    await gpu_fallback.report(ctx, "phase", GPU, "rec-a", late)
    await gpu_fallback.report(ctx, "phase", CPU, "rec-a", early)
    assert sent == []
