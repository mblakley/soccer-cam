"""Tests for restarting a recording's processing from a chosen step.

The rules live in :mod:`video_grouper.pipeline.reprocess` as plain functions
over a group dir; the dashboard route and the work-source request processor
both call them. Every test runs against a real ``tmp_path`` group dir.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import video_grouper.models as models_mod
from video_grouper.pipeline.reprocess import (
    REQUEUE_TERMINAL_STATUSES,
    apply_restart,
    invalidate_pipeline_from,
    nudge_to_reprocess,
    pipeline_step_statuses,
    preset_step_ids,
    validate_preset,
    write_group_status,
)


@pytest.fixture(autouse=True)
def mock_file_system():  # noqa: PT004 -- real files under tmp_path
    yield None


def _group(tmp_path: Path, status: str = "pipeline_complete", **extra) -> Path:
    g = tmp_path / "2026.06.06-15.01.33"
    g.mkdir()
    (g / "state.json").write_text(json.dumps({"status": status, **extra}))
    return g


def _state(g: Path) -> dict:
    return json.loads((g / "state.json").read_text())


def _seed_manifest(g: Path, steps: list[tuple[str, str]]) -> None:
    (g / "pipeline_state.json").write_text(
        json.dumps(
            {
                "version": 1,
                "input_path": str(g / "combined.mp4"),
                "output_path": str(g / "out.mp4"),
                "artifacts": {},
                "steps": [
                    {
                        "step_id": sid,
                        "type": sid,
                        "status": status,
                        "config_fingerprint": f"fp-{sid}",
                    }
                    for sid, status in steps
                ],
            }
        )
    )


def _manifest_status(g: Path) -> dict[str, dict]:
    data = json.loads((g / "pipeline_state.json").read_text())
    return {s["step_id"]: s for s in data["steps"]}


def _fake_match_info(monkeypatch, populated: bool) -> None:
    class _MI:
        def is_populated(self):
            return populated

    monkeypatch.setattr(
        models_mod,
        "MatchInfo",
        type(
            "MatchInfo",
            (),
            {"get_or_create": staticmethod(lambda gd, **kw: (_MI(), None))},
        ),
    )


def _restart(g: Path, step: str, preset: str | None = None) -> None:
    apply_restart(
        g, step, preset, storage_path=str(g.parent), requested_by=f"test:{step}"
    )


# ---------------------------------------------------------------------------
# apply_restart -- one test per from_step branch
# ---------------------------------------------------------------------------


def test_trim_moves_group_back_to_combined(tmp_path, monkeypatch):
    g = _group(tmp_path, "trim_failed", error_message="boom")
    _fake_match_info(monkeypatch, populated=True)
    _restart(g, "trim")
    state = _state(g)
    assert state["status"] == "combined"
    assert "error_message" not in state


def test_trim_refuses_without_match_info(tmp_path, monkeypatch):
    g = _group(tmp_path, "trim_failed")
    _fake_match_info(monkeypatch, populated=False)
    with pytest.raises(ValueError, match="start time are not recorded"):
        _restart(g, "trim")
    assert _state(g)["status"] == "trim_failed"


def test_combine_deletes_combined_and_resets_to_downloaded(tmp_path):
    g = _group(tmp_path, "combine_failed")
    (g / "combined.mp4").write_bytes(b"x")
    _restart(g, "combine")
    assert not (g / "combined.mp4").exists()
    assert _state(g)["status"] == "downloaded"


def test_upload_sets_pipeline_complete(tmp_path):
    g = _group(tmp_path, "complete")
    _restart(g, "upload")
    assert _state(g)["status"] == "pipeline_complete"


def test_download_falls_back_to_downloaded_and_keeps_files(tmp_path):
    g = _group(tmp_path, "complete")
    (g / "a.dav").write_bytes(b"raw")
    _restart(g, "download")
    assert _state(g)["status"] == "downloaded"
    assert (g / "a.dav").exists()


def test_pipeline_step_invalidates_from_step_and_requeues(tmp_path):
    g = _group(tmp_path, "pipeline_failed")
    _seed_manifest(
        g, [("field_detect", "complete"), ("ball_detect", "failed"), ("render", "")]
    )
    _restart(g, "ball_detect")

    steps = _manifest_status(g)
    assert steps["field_detect"]["status"] == "complete"
    assert steps["field_detect"]["config_fingerprint"] == "fp-field_detect"
    assert steps["ball_detect"]["status"] == "pending"
    assert "config_fingerprint" not in steps["ball_detect"]
    assert steps["render"]["status"] == "pending"
    assert _state(g)["status"] == "pipeline_queued_reprocess"
    rr = json.loads((g / "reprocess_request.json").read_text())
    assert rr["requested_by"] == "test:ball_detect"
    assert "config_preset" not in rr


def test_pipeline_step_without_manifest_still_queues(tmp_path):
    g = _group(tmp_path, "pipeline_cancelled")
    _restart(g, "render")
    assert not (g / "pipeline_state.json").exists()
    assert _state(g)["status"] == "pipeline_queued_reprocess"
    assert (g / "reprocess_request.json").exists()


def test_pipeline_step_with_preset_records_it(tmp_path):
    g = _group(tmp_path)
    _restart(g, "render", "autocam")
    rr = json.loads((g / "reprocess_request.json").read_text())
    assert rr["config_preset"] == "autocam"


def test_unknown_preset_changes_nothing(tmp_path):
    g = _group(tmp_path)
    _seed_manifest(g, [("render", "complete")])
    with pytest.raises(ValueError, match="Unknown pipeline preset"):
        _restart(g, "render", "no_such_preset")
    assert _manifest_status(g)["render"]["status"] == "complete"
    assert not (g / "reprocess_request.json").exists()
    assert _state(g)["status"] == "pipeline_complete"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def test_validate_preset():
    validate_preset("homegrown")
    with pytest.raises(ValueError):
        validate_preset("nope")


@pytest.mark.parametrize("status", sorted(REQUEUE_TERMINAL_STATUSES))
def test_nudge_requeues_every_terminal_status(tmp_path, status):
    g = _group(tmp_path, status, error_message="old")
    assert nudge_to_reprocess(g) is True
    state = _state(g)
    assert state["status"] == "pipeline_queued_reprocess"
    assert "error_message" not in state


def test_failed_and_cancelled_runs_are_terminal():
    assert {"pipeline_failed", "pipeline_cancelled"} <= REQUEUE_TERMINAL_STATUSES


def test_nudge_leaves_in_progress_status_alone(tmp_path):
    g = _group(tmp_path, "downloading")
    assert nudge_to_reprocess(g) is False
    assert _state(g)["status"] == "downloading"


def test_write_group_status_creates_state_when_missing(tmp_path):
    g = tmp_path / "g"
    g.mkdir()
    write_group_status(g, "downloaded")
    assert _state(g) == {"status": "downloaded"}


def test_invalidate_pipeline_from_writes_requested_by(tmp_path):
    g = _group(tmp_path)
    invalidate_pipeline_from(g, "render", None, requested_by="someone")
    rr = json.loads((g / "reprocess_request.json").read_text())
    assert rr["requested_by"] == "someone"


def test_pipeline_step_statuses_reads_manifest_in_order(tmp_path):
    g = _group(tmp_path)
    assert pipeline_step_statuses(g) == []
    _seed_manifest(g, [("a", "complete"), ("b", "failed")])
    data = json.loads((g / "pipeline_state.json").read_text())
    data["steps"][1]["error"] = "decoder exploded"
    (g / "pipeline_state.json").write_text(json.dumps(data))
    assert pipeline_step_statuses(g) == [
        {"step_id": "a", "status": "complete", "error": None, "warning": None},
        {
            "step_id": "b",
            "status": "failed",
            "error": "decoder exploded",
            "warning": None,
        },
    ]


def test_pipeline_step_statuses_tolerates_garbage(tmp_path):
    g = _group(tmp_path)
    (g / "pipeline_state.json").write_text("not json")
    assert pipeline_step_statuses(g) == []


def test_preset_step_ids_cover_every_preset():
    ids = preset_step_ids()
    assert "ball_detect" in ids and "render" in ids and "autocam" in ids
    assert len(ids) == len(set(ids))
