"""The dashboard's record of where detection ran (video_grouper.inference.execution_report)."""

from __future__ import annotations

from video_grouper.inference import execution_report

CPU = {"gpu_fallback": True, "warning": "on the CPU"}
GPU = {"gpu_fallback": False}


def test_a_run_that_started_earlier_does_not_replace_a_later_run(tmp_path):
    early, late = execution_report.now(), execution_report.now()
    assert execution_report.record(tmp_path, GPU, "rec-a", "phase", late)
    assert not execution_report.record(tmp_path, CPU, "rec-a", "phase", early)
    assert execution_report.read(tmp_path, "phase")["gpu_fallback"] is False


def test_the_same_run_can_rewrite_its_record(tmp_path):
    # Ball detection writes at the first frame and again at the end of a run.
    started = execution_report.now()
    assert execution_report.record(tmp_path, GPU, "rec-a", started=started)
    assert execution_report.record(tmp_path, CPU, "rec-a", started=started)
    assert execution_report.read(tmp_path)["gpu_fallback"] is True


def test_runs_are_ordered_per_recording(tmp_path):
    # Another recording's run, however it overlaps, is the latest run written.
    early, late = execution_report.now(), execution_report.now()
    assert execution_report.record(tmp_path, GPU, "rec-a", "phase", late)
    assert execution_report.record(tmp_path, CPU, "rec-b", "phase", early)
    record = execution_report.read(tmp_path, "phase")
    assert record["recording"] == "rec-b" and record["gpu_fallback"] is True
    # rec-a's later run is still remembered.
    assert not execution_report.record(tmp_path, CPU, "rec-a", "phase", early)


def test_a_record_without_a_start_is_the_write_time(tmp_path):
    assert execution_report.record(tmp_path, CPU, "rec-a", "phase")
    assert execution_report.record(tmp_path, GPU, "rec-a", "phase")
    assert execution_report.read(tmp_path, "phase")["gpu_fallback"] is False
