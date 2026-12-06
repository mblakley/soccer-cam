"""The dashboard's record of where detection ran (video_grouper.inference.execution_report)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from video_grouper.inference import execution_report
from video_grouper.pipeline.steps import gpu_fallback

CPU = {"gpu_fallback": True, "warning": "on the CPU", "providers": ["CPU"]}
GPU = {"gpu_fallback": False}


def test_the_latest_write_is_the_record(tmp_path):
    assert execution_report.record(tmp_path, CPU, "rec-a", "phase")
    assert execution_report.record(tmp_path, GPU, "rec-b", "phase")
    record = execution_report.read(tmp_path, "phase")
    assert record["recording"] == "rec-b" and record["gpu_fallback"] is False


def test_a_failed_write_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr(execution_report, "_write", lambda *_a: False)
    assert execution_report.record(tmp_path, CPU, "rec-a", "phase") is False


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
