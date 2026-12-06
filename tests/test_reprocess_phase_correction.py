"""S4: phase_correction reprocess kind — apply a human phase edit locally + re-push to TTT.

Verifies the new `kind` dispatch: a phase_correction row overwrites the local phases
(source=human) and re-confirms them to TTT, while an ordinary (stabilization) row is
unchanged. Against the interfaces: the request comes from a FakeWorkSource, phases
are re-reported to the fake recording sink.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from video_grouper.integrations.work.fake import FakeWorkSource
from video_grouper.task_processors.reprocess_request_processor import (
    ReprocessRequestProcessor,
)
from video_grouper.task_processors.tasks.ttt.reprocess_request_task import (
    ReprocessRequestTask,
)


@pytest.fixture(autouse=True)
def _mocks():  # noqa: PT004
    yield None


def _mk_processor(storage_path, work):
    return ReprocessRequestProcessor(
        storage_path=str(storage_path),
        config=MagicMock(),
        work=work,
        resource_manager=None,
    )


def _mk_work(claimed: dict, file_group: str = "grp-1") -> FakeWorkSource:
    """A work source whose claim returns ``claimed`` and whose details resolve
    its recording to ``file_group``."""
    return FakeWorkSource(
        claims={claimed["id"]: claimed},
        details={
            claimed["id"]: {"recording": {"id": "rec-1", "file_group": file_group}}
        },
    )


def _outcome(work) -> tuple[str, tuple]:
    """The request's single terminal report: ("complete", ({},)) or ("fail", (msg,))."""
    (call,) = [c for c in work.calls if c.verb in ("complete", "fail")]
    return call.verb, call.args


def _restart_running(work) -> bool:
    """A restart was applied: reported running, nothing final yet."""
    return bool(work.called("progress")) and not [
        c for c in work.calls if c.verb in ("complete", "fail", "cancelled")
    ]


def _seed_group(storage, file_group, status="pipeline_complete"):
    g = storage / file_group
    g.mkdir(parents=True)
    (g / "state.json").write_text(json.dumps({"status": status}))
    return g


def _claim(**over):
    base = {
        "id": "req-1",
        "status": "claimed",
        "recording_id": "rec-1",
        "kind": "phase_correction",
        "phases": {
            "kickoff": 45.0,
            "halftime": 2880.0,
            "second_half": 3480.0,
            "end": 5640.0,
        },
        "requested_by": "u",
    }
    base.update(over)
    return base


@pytest.mark.asyncio
async def test_phase_correction_applies_human_phases_and_repushes(
    tmp_path: Path, fake_integrations
):
    group = _seed_group(tmp_path, "grp-1")
    work = _mk_work(_claim())
    proc = _mk_processor(tmp_path, work)

    await proc.process_item(
        ReprocessRequestTask(
            ttt_id="req-1", payload={"id": "req-1", "recording_id": "rec-1"}
        )
    )

    # local phases overwritten, source=human
    state = json.loads((group / "state.json").read_text())
    gp = state["game_phases"]
    assert gp["source"] == "human"
    assert gp["times"]["kickoff"] == 45.0
    assert gp["times"]["end"] == 5640.0
    # NOT the stabilization path
    assert not (group / "reprocess_request.json").exists()
    # re-reported with the human offsets
    ((group_dir, payload),) = fake_integrations.recordings.phase_payloads
    assert Path(group_dir).name == "grp-1"
    assert payload["times"]["kickoff"] == 45.0
    assert payload["source"] == "human"
    # completion reported
    assert [c.id for c in work.called("complete")] == ["req-1"]


@pytest.mark.asyncio
async def test_phase_correction_no_times_reports_failure(
    tmp_path: Path, fake_integrations
):
    _seed_group(tmp_path, "grp-1")
    work = _mk_work(_claim(phases={}))
    proc = _mk_processor(tmp_path, work)

    await proc.process_item(
        ReprocessRequestTask(
            ttt_id="req-1", payload={"id": "req-1", "recording_id": "rec-1"}
        )
    )

    assert _outcome(work)[0] == "fail"
    assert fake_integrations.recordings.phase_payloads == []


@pytest.mark.asyncio
async def test_phase_correction_repush_skipped_when_no_session(
    tmp_path: Path, fake_integrations
):
    group = _seed_group(tmp_path, "grp-1")
    work = _mk_work(_claim())
    # The sink has nowhere to record them (TTT: no game session for the group).
    fake_integrations.recordings._accept_phases = False
    proc = _mk_processor(tmp_path, work)

    await proc.process_item(
        ReprocessRequestTask(
            ttt_id="req-1", payload={"id": "req-1", "recording_id": "rec-1"}
        )
    )

    # still applied locally + completed; the sink was offered them and declined
    assert (
        json.loads((group / "state.json").read_text())["game_phases"]["source"]
        == "human"
    )
    assert len(fake_integrations.recordings.phase_payloads) == 1
    assert _outcome(work)[0] == "complete"


@pytest.mark.asyncio
async def test_verify_phases_calls_callback_and_completes(
    tmp_path: Path, fake_integrations
):
    group = _seed_group(tmp_path, "grp-1")
    work = _mk_work(
        {
            "id": "req-v",
            "recording_id": "rec-1",
            "kind": "verify_phases",
        }
    )
    called = {}

    async def _cb(gd):
        called["group_dir"] = gd

    proc = _mk_processor(tmp_path, work)
    proc.on_verify_phases = _cb

    await proc.process_item(
        ReprocessRequestTask(
            ttt_id="req-v", payload={"id": "req-v", "recording_id": "rec-1"}
        )
    )

    assert str(called["group_dir"]) == str(group)
    assert _outcome(work)[0] == "complete"
    assert fake_integrations.recordings.phase_payloads == []


@pytest.mark.asyncio
async def test_verify_phases_without_callback_reports_failure(tmp_path: Path):
    _seed_group(tmp_path, "grp-1")
    work = _mk_work(
        {
            "id": "req-v",
            "recording_id": "rec-1",
            "kind": "verify_phases",
        }
    )
    proc = _mk_processor(tmp_path, work)  # on_verify_phases stays None

    await proc.process_item(
        ReprocessRequestTask(
            ttt_id="req-v", payload={"id": "req-v", "recording_id": "rec-1"}
        )
    )

    assert _outcome(work)[0] == "fail"


@pytest.mark.asyncio
async def test_stabilization_row_unchanged_by_dispatch(
    tmp_path: Path, fake_integrations
):
    """A row with no `kind` still takes the stabilization marker path."""
    group = _seed_group(tmp_path, "grp-1")
    work = _mk_work(
        {
            "id": "req-2",
            "recording_id": "rec-1",
            "stabilization_strength": "heavy",
            "skip_detect": False,
            "created_at": "t",
            "requested_by": "u",
        }
    )
    proc = _mk_processor(tmp_path, work)

    await proc.process_item(
        ReprocessRequestTask(
            ttt_id="req-2", payload={"id": "req-2", "recording_id": "rec-1"}
        )
    )

    marker = json.loads((group / "reprocess_request.json").read_text())
    assert marker["stabilization_strength"] == "heavy"
    assert fake_integrations.recordings.phase_payloads == []


@pytest.mark.asyncio
async def test_truncated_start_reruns_and_repushes(
    tmp_path: Path, monkeypatch, fake_integrations
):
    """kind=truncated_start -> re-run detector (truncated_start=True), trim 0,
    persist + re-push phases carrying phase_truncated_start, report completion."""
    group = _seed_group(tmp_path, "grp-1")
    (group / "combined.mp4").write_bytes(b"x")
    work = _mk_work(_claim(kind="truncated_start", phases=None))

    import video_grouper.task_processors.phase_game_start as pgs

    seen = {}

    async def fake_run(
        group_dir, video, *, truncated_start=False, truncated_end=False, **_k
    ):
        seen["ts"], seen["te"] = truncated_start, truncated_end
        seen["storage_path"] = _k.get("storage_path")
        return {
            "ok": True,
            "times": {"kickoff": 0.0, "halftime": 2000.0, "end": 5000.0},
            "truncated_start": True,
            "truncated_end": False,
            "execution": {"gpu_fallback": True, "warning": "on the CPU"},
        }

    monkeypatch.setattr(pgs, "_run_detector", fake_run)
    proc = _mk_processor(tmp_path, work)
    await proc.process_item(
        ReprocessRequestTask(
            ttt_id="req-1", payload={"id": "req-1", "recording_id": "rec-1"}
        )
    )

    assert seen == {"ts": True, "te": False, "storage_path": str(tmp_path)}
    gp = json.loads((group / "state.json").read_text())["game_phases"]
    assert gp["truncated_start"] is True
    assert gp["times"]["kickoff"] == 0.0
    # Where the re-run ran stays with the recording; TTT gets the phases only.
    assert gp["execution"]["gpu_fallback"] is True
    ((_, payload),) = fake_integrations.recordings.phase_payloads
    assert payload["truncated_start"] is True
    assert payload["times"]["kickoff"] == 0.0
    assert "execution" not in payload
    assert not (group / "reprocess_request.json").exists()  # not the stabilization path
    assert _outcome(work)[0] == "complete"


@pytest.mark.asyncio
async def test_truncated_end_reruns_with_end_flag(
    tmp_path: Path, monkeypatch, fake_integrations
):
    """kind=truncated_end -> re-run detector with truncated_end=True; re-push carries
    phase_truncated_end. The start trim is left alone."""
    group = _seed_group(tmp_path, "grp-1")
    (group / "combined.mp4").write_bytes(b"x")
    work = _mk_work(_claim(kind="truncated_end", phases=None))

    import video_grouper.task_processors.phase_game_start as pgs

    seen = {}

    async def fake_run(
        group_dir, video, *, truncated_start=False, truncated_end=False, **_k
    ):
        seen["ts"], seen["te"] = truncated_start, truncated_end
        seen["storage_path"] = _k.get("storage_path")
        return {
            "ok": True,
            "times": {"kickoff": 60.0, "end": 5400.0},
            "truncated_start": False,
            "truncated_end": True,
            "execution": {"gpu_fallback": False},
        }

    monkeypatch.setattr(pgs, "_run_detector", fake_run)
    proc = _mk_processor(tmp_path, work)
    await proc.process_item(
        ReprocessRequestTask(
            ttt_id="req-1", payload={"id": "req-1", "recording_id": "rec-1"}
        )
    )

    assert seen == {"ts": False, "te": True, "storage_path": str(tmp_path)}
    gp = json.loads((group / "state.json").read_text())["game_phases"]
    assert gp["execution"] == {"gpu_fallback": False}
    ((_, payload),) = fake_integrations.recordings.phase_payloads
    assert payload["truncated_end"] is True
    assert "execution" not in payload
    assert _outcome(work)[0] == "complete"


@pytest.mark.asyncio
async def test_truncated_rerun_never_runs_beside_another_decode(
    tmp_path: Path, monkeypatch, fake_integrations
):
    """While another decode of the recording holds its lock (an NTFY "already
    started" re-run, say), a TTT truncation request starts no second one, and
    is neither applied nor reported done: the poller offers it again."""
    group = _seed_group(tmp_path, "grp-1")
    (group / "combined.mp4").write_bytes(b"x")
    work = _mk_work(_claim(kind="truncated_end", phases=None))

    import video_grouper.task_processors.phase_game_start as pgs

    calls = []

    async def fake_run(*_a, **_k):
        calls.append(1)
        return {"ok": True, "times": {"kickoff": 60.0}}

    monkeypatch.setattr(pgs, "_run_detector", fake_run)
    from video_grouper.inference import decode_lock

    monkeypatch.setattr(decode_lock, "_HELD", {})
    assert decode_lock.try_hold(str(group))  # held by another decode
    proc = _mk_processor(tmp_path, work)
    await proc.process_item(
        ReprocessRequestTask(
            ttt_id="req-1", payload={"id": "req-1", "recording_id": "rec-1"}
        )
    )

    assert calls == []
    assert fake_integrations.recordings.phase_payloads == []
    assert not [c for c in work.calls if c.verb in ("complete", "fail", "cancelled")]
    assert decode_lock.decode_busy(str(group))  # the other decode's lock is untouched

    # Once that decode ends, the next offer applies it.
    decode_lock._HELD.clear()
    await proc.process_item(
        ReprocessRequestTask(
            ttt_id="req-1", payload={"id": "req-1", "recording_id": "rec-1"}
        )
    )
    assert calls == [1]
    assert _outcome(work)[0] == "complete"
    assert not decode_lock.decode_busy(str(group))


def _truncation_setup(tmp_path, monkeypatch, result=None, **claim):
    """A claimed truncated_end request on a recording with a combined video, and
    a detector stand-in that counts its runs."""
    import video_grouper.task_processors.phase_game_start as pgs

    group = _seed_group(tmp_path, "grp-1")
    (group / "combined.mp4").write_bytes(b"x")
    work = _mk_work(_claim(kind="truncated_end", phases=None, **claim))
    calls = []

    async def fake_run(*_a, **_k):
        calls.append(1)
        return result

    monkeypatch.setattr(pgs, "_run_detector", fake_run)
    return group, work, calls, _mk_processor(tmp_path, work)


async def _offer(proc):
    await proc.process_item(
        ReprocessRequestTask(
            ttt_id="req-1", payload={"id": "req-1", "recording_id": "rec-1"}
        )
    )


_FOUND = {"ok": True, "times": {"kickoff": 60.0, "end": 5000.0}, "truncated_end": True}


@pytest.mark.asyncio
async def test_an_applied_truncation_is_not_re_run_when_its_report_is_retried(
    tmp_path: Path, monkeypatch, fake_integrations
):
    """The completion report did not get through: the next offer reports it
    again, without decoding the video a second time."""
    group, work, calls, proc = _truncation_setup(tmp_path, monkeypatch, _FOUND)
    real_complete = work.complete
    lost = {"n": 0}

    async def flaky_complete(item, result):
        if not lost["n"]:
            lost["n"] += 1
            raise TimeoutError("lost")
        await real_complete(item, result)

    monkeypatch.setattr(work, "complete", flaky_complete)
    await _offer(proc)
    assert calls == [1] and not work.called("complete")
    await _offer(proc)
    assert calls == [1]  # not decoded again
    assert _outcome(work)[0] == "complete"


@pytest.mark.asyncio
async def test_a_truncation_cancelled_before_it_was_applied_is_not_applied(
    tmp_path: Path, monkeypatch, fake_integrations
):
    group, work, calls, proc = _truncation_setup(
        tmp_path, monkeypatch, _FOUND, cancel_requested=True
    )
    await _offer(proc)
    assert calls == []
    assert fake_integrations.recordings.phase_payloads == []
    assert work.called("cancelled")
    assert not [c for c in work.calls if c.verb in ("complete", "fail")]


@pytest.mark.asyncio
@pytest.mark.parametrize("why", ["nothing_found", "detector_raised", "no_video"])
async def test_a_truncation_not_applied_is_failed_not_completed(
    tmp_path: Path, monkeypatch, fake_integrations, why
):
    import video_grouper.task_processors.phase_game_start as pgs

    group, work, calls, proc = _truncation_setup(tmp_path, monkeypatch, None)
    if why == "detector_raised":

        async def boom(*_a, **_k):
            raise RuntimeError("decoder broke")

        monkeypatch.setattr(pgs, "_run_detector", boom)
    if why == "no_video":
        (group / "combined.mp4").unlink()
    await _offer(proc)
    verb, args = _outcome(work)
    assert verb == "fail"
    if why == "detector_raised":
        assert "decoder broke" in args[0]
    assert fake_integrations.recordings.phase_payloads == []


@pytest.mark.asyncio
async def test_a_truncation_waiting_too_long_for_the_decode_lock_is_failed(
    tmp_path: Path, monkeypatch, fake_integrations
):
    """A decode that never ends (stuck) holds the lock for good: the request is
    failed with the reason after the wait limit, not left claimed forever."""
    from video_grouper.inference import decode_lock
    from video_grouper.task_processors import reprocess_request_processor as rrp

    group, work, calls, proc = _truncation_setup(tmp_path, monkeypatch, _FOUND)
    monkeypatch.setattr(decode_lock, "_HELD", {})
    assert decode_lock.try_hold(str(group))  # held by another decode
    now = [1000.0]
    monkeypatch.setattr(rrp.time, "monotonic", lambda: now[0])

    await _offer(proc)
    assert not [c for c in work.calls if c.verb in ("complete", "fail")]
    now[0] += proc.truncation_wait_limit - 1
    await _offer(proc)
    assert not [c for c in work.calls if c.verb in ("complete", "fail")]
    now[0] += 1
    await _offer(proc)
    verb, args = _outcome(work)
    assert verb == "fail" and "running for" in args[0]
    assert calls == []


# ---------------------------------------------------------------------------
# Restart dispatch tests (kind="restart")
# ---------------------------------------------------------------------------


def _restart_claim(from_step: str, config_preset: str | None = None, **over):
    base = {
        "id": "req-r",
        "status": "claimed",
        "recording_id": "rec-1",
        "kind": "restart",
        "phases": {"from_step": from_step},
        "requested_by": "u",
    }
    if config_preset is not None:
        base["phases"]["config_preset"] = config_preset
    base.update(over)
    return base


@pytest.mark.asyncio
async def test_restart_trim_sets_combined_state(tmp_path: Path, monkeypatch):
    """kind=restart from_step=trim -> state set to 'combined' so TrimTask re-queues."""
    group = _seed_group(tmp_path, "grp-1", status="pipeline_complete")
    work = _mk_work(_restart_claim("trim"))

    import video_grouper.models as models_mod

    class _FakeMI:
        def is_populated(self):
            return True

    monkeypatch.setattr(
        models_mod,
        "MatchInfo",
        type(
            "MatchInfo",
            (),
            {"get_or_create": staticmethod(lambda gd, **kw: (_FakeMI(), None))},
        ),
    )

    proc = _mk_processor(tmp_path, work)
    await proc.process_item(
        ReprocessRequestTask(
            ttt_id="req-r", payload={"id": "req-r", "recording_id": "rec-1"}
        )
    )

    state = json.loads((group / "state.json").read_text())
    assert state["status"] == "combined"
    assert _restart_running(work)
    assert not (group / "reprocess_request.json").exists()


@pytest.mark.asyncio
async def test_restart_trim_fails_when_match_info_not_populated(
    tmp_path: Path, monkeypatch
):
    """from_step=trim with unpopulated MatchInfo reports failure (not crash)."""
    _seed_group(tmp_path, "grp-1")
    work = _mk_work(_restart_claim("trim"))

    import video_grouper.models as models_mod

    class _EmptyMI:
        def is_populated(self):
            return False

    monkeypatch.setattr(
        models_mod,
        "MatchInfo",
        type(
            "MatchInfo",
            (),
            {"get_or_create": staticmethod(lambda gd, **kw: (_EmptyMI(), None))},
        ),
    )

    proc = _mk_processor(tmp_path, work)
    await proc.process_item(
        ReprocessRequestTask(
            ttt_id="req-r", payload={"id": "req-r", "recording_id": "rec-1"}
        )
    )

    assert _outcome(work)[0] == "fail"


@pytest.mark.asyncio
async def test_restart_pipeline_step_invalidates_manifest_and_queues(
    tmp_path: Path, monkeypatch
):
    """from_step=ball_detect -> manifest invalidated + state -> pipeline_queued_reprocess."""
    import json as _json

    group = _seed_group(tmp_path, "grp-1", status="pipeline_complete")
    work = _mk_work(_restart_claim("ball_detect"))

    # Seed a minimal pipeline_state.json with ball_detect + render steps
    manifest_data = {
        "version": 1,
        "input_path": str(group / "combined.mp4"),
        "output_path": str(group / "out.mp4"),
        "artifacts": {
            "input_path": str(group / "combined.mp4"),
            "output_path": str(group / "out.mp4"),
        },
        "steps": [
            {
                "step_id": "field_detect",
                "type": "field_detect",
                "status": "complete",
                "config_fingerprint": "fp1",
            },
            {
                "step_id": "ball_detect",
                "type": "ball_detect",
                "status": "complete",
                "config_fingerprint": "fp2",
            },
            {
                "step_id": "render",
                "type": "render",
                "status": "complete",
                "config_fingerprint": "fp3",
            },
        ],
    }
    (group / "pipeline_state.json").write_text(_json.dumps(manifest_data))

    proc = _mk_processor(tmp_path, work)
    await proc.process_item(
        ReprocessRequestTask(
            ttt_id="req-r", payload={"id": "req-r", "recording_id": "rec-1"}
        )
    )

    # Manifest: field_detect stays complete; ball_detect + render reset to pending
    saved = _json.loads((group / "pipeline_state.json").read_text())
    steps = {s["step_id"]: s for s in saved["steps"]}
    assert steps["field_detect"]["status"] == "complete"
    assert steps["ball_detect"]["status"] == "pending"
    assert "config_fingerprint" not in steps["ball_detect"]
    assert steps["render"]["status"] == "pending"

    # State -> pipeline_queued_reprocess
    state = _json.loads((group / "state.json").read_text())
    assert state["status"] == "pipeline_queued_reprocess"

    # reprocess_request.json written
    rr = _json.loads((group / "reprocess_request.json").read_text())
    assert "ttt:restart:ball_detect" in rr["requested_by"]

    assert _restart_running(work)


@pytest.mark.asyncio
async def test_restart_pipeline_step_with_preset(tmp_path: Path, monkeypatch):
    """config_preset is validated and stored in reprocess_request.json."""
    import json as _json

    group = _seed_group(tmp_path, "grp-1", status="pipeline_complete")
    work = _mk_work(_restart_claim("render", config_preset="homegrown"))

    proc = _mk_processor(tmp_path, work)
    await proc.process_item(
        ReprocessRequestTask(
            ttt_id="req-r", payload={"id": "req-r", "recording_id": "rec-1"}
        )
    )

    rr = _json.loads((group / "reprocess_request.json").read_text())
    assert rr.get("config_preset") == "homegrown"
    assert _restart_running(work)


@pytest.mark.asyncio
async def test_restart_pipeline_step_invalid_preset_reports_failure(tmp_path: Path):
    """An unknown preset name must report failure, not crash."""
    _seed_group(tmp_path, "grp-1", status="pipeline_complete")
    work = _mk_work(_restart_claim("render", config_preset="nonexistent_preset"))

    proc = _mk_processor(tmp_path, work)
    await proc.process_item(
        ReprocessRequestTask(
            ttt_id="req-r", payload={"id": "req-r", "recording_id": "rec-1"}
        )
    )

    assert _outcome(work)[0] == "fail"


@pytest.mark.asyncio
async def test_restart_upload_sets_pipeline_complete(tmp_path: Path):
    """from_step=upload -> state -> pipeline_complete for upload recovery."""
    group = _seed_group(tmp_path, "grp-1", status="complete")
    work = _mk_work(_restart_claim("upload"))

    proc = _mk_processor(tmp_path, work)
    await proc.process_item(
        ReprocessRequestTask(
            ttt_id="req-r", payload={"id": "req-r", "recording_id": "rec-1"}
        )
    )

    state = json.loads((group / "state.json").read_text())
    assert state["status"] == "pipeline_complete"
    assert _restart_running(work)


@pytest.mark.asyncio
async def test_restart_missing_from_step_reports_failure(tmp_path: Path):
    """A restart request with no from_step must fail cleanly."""
    _seed_group(tmp_path, "grp-1")
    bad_claim = {
        "id": "req-r",
        "recording_id": "rec-1",
        "kind": "restart",
        "phases": {},  # no from_step
    }
    work = _mk_work(bad_claim)

    proc = _mk_processor(tmp_path, work)
    await proc.process_item(
        ReprocessRequestTask(
            ttt_id="req-r", payload={"id": "req-r", "recording_id": "rec-1"}
        )
    )

    assert _outcome(work)[0] == "fail"


@pytest.mark.asyncio
async def test_restart_reports_running_not_completed(tmp_path: Path):
    """Free launch audit finding 5: applying a restart is not completing it.
    The request goes to running (with a step) and stays in flight until the
    re-run reaches a new upload; the receipt records it was applied once."""
    _seed_group(tmp_path, "grp-1", status="complete")
    work = _mk_work(_restart_claim("upload"))

    proc = _mk_processor(tmp_path, work)
    task = ReprocessRequestTask(
        ttt_id="req-r", payload={"id": "req-r", "recording_id": "rec-1"}
    )
    await proc.process_item(task)

    assert _restart_running(work)
    receipt = json.loads((tmp_path / "grp-1" / "restart_request.json").read_text())
    assert receipt["req-r"]["applied"] is True
    assert receipt["req-r"]["reported"] == "running"
    state = json.loads((tmp_path / "grp-1" / "state.json").read_text())
    assert state["status"] == "pipeline_complete"

    # The same request again (a lost claim response, a service restart):
    # not applied a second time.
    (tmp_path / "grp-1" / "state.json").write_text(json.dumps({"status": "complete"}))
    await proc.process_item(task)
    state = json.loads((tmp_path / "grp-1" / "state.json").read_text())
    assert state["status"] == "complete"


@pytest.mark.asyncio
async def test_a_truncation_whose_phases_cannot_be_saved_is_failed(
    tmp_path: Path, monkeypatch, fake_integrations
):
    """The real setter hits a state.json lock timeout: the request is failed,
    nothing is pushed, and the receipt holds the phases but is not applied, so
    a later attempt applies it."""
    from video_grouper.models import DirectoryState, directory_state
    from video_grouper.pipeline.reprocess import restart_receipt

    group, work, calls, proc = _truncation_setup(tmp_path, monkeypatch, _FOUND)
    real_lock = directory_state.FileLock
    armed = {"on": False}

    class _TimingOut:
        def __init__(self, path, *a, **k):
            self._lock = real_lock(path, *a, **k)

        def __enter__(self):
            if armed["on"]:
                raise TimeoutError("state.json is locked")
            return self._lock.__enter__()

        def __exit__(self, *exc):
            return self._lock.__exit__(*exc)

    real_set = DirectoryState.set_game_phases

    def set_with_the_lock_taken(self, phases, **kw):
        armed["on"] = True
        try:
            return real_set(self, phases, **kw)
        finally:
            armed["on"] = False

    monkeypatch.setattr(directory_state, "FileLock", _TimingOut)
    monkeypatch.setattr(DirectoryState, "set_game_phases", set_with_the_lock_taken)
    await _offer(proc)
    verb, args = _outcome(work)
    assert verb == "fail" and "state.json is locked" in args[0]
    receipt = restart_receipt(group, "req-1")
    assert receipt is not None and receipt["applied"] is False
    assert receipt["phases"]["truncated_end"] is True
    assert DirectoryState(str(group)).get_game_phases() is None
    assert fake_integrations.recordings.phase_payloads == []


@pytest.mark.asyncio
async def test_the_decode_lock_is_held_until_the_truncation_phases_are_pushed(
    tmp_path: Path, monkeypatch, fake_integrations
):
    """No other decode of the game may run, or save, between this request's
    decode and its save and push."""
    from video_grouper.inference import decode_lock

    monkeypatch.setattr(decode_lock, "_HELD", {})
    group, work, calls, proc = _truncation_setup(tmp_path, monkeypatch, _FOUND)
    busy_at_push = []
    real_phases = fake_integrations.recordings.phases

    async def phases(group_dir, payload):
        busy_at_push.append(decode_lock.decode_busy(group_dir))
        return await real_phases(group_dir, payload)

    monkeypatch.setattr(fake_integrations.recordings, "phases", phases)
    await _offer(proc)
    assert _outcome(work)[0] == "complete"
    assert busy_at_push == [True]
    assert not decode_lock.decode_busy(str(group))


@pytest.mark.asyncio
async def test_a_request_seen_again_reapplies_its_receipt_phases_without_decoding(
    tmp_path: Path, monkeypatch, fake_integrations
):
    """The service stopped after the decode: the receipt holds the phases to
    save, so they are saved and pushed without a second decode."""
    from video_grouper.models import DirectoryState
    from video_grouper.pipeline.reprocess import restart_receipt, write_restart_receipt

    group, work, calls, proc = _truncation_setup(tmp_path, monkeypatch, _FOUND)
    target = {
        "source": "phase_fused",
        "ok": True,
        "times": {"kickoff": 60.0, "end": 5000.0},
        "truncated_start": False,
        "truncated_end": True,
        "execution": {"gpu_fallback": False},
    }
    write_restart_receipt(
        group, "req-1", kind="truncated_end", applied=False, phases=target
    )
    await _offer(proc)
    assert calls == []  # not decoded again
    assert DirectoryState(str(group)).get_game_phases() == target
    ((_g, pushed),) = fake_integrations.recordings.phase_payloads
    assert "execution" not in pushed and pushed["truncated_end"] is True
    assert restart_receipt(group, "req-1")["applied"] is True
    assert _outcome(work)[0] == "complete"


@pytest.mark.asyncio
async def test_a_cancel_seen_during_the_rerun_saves_nothing(
    tmp_path: Path, monkeypatch, fake_integrations
):
    import video_grouper.task_processors.phase_game_start as pgs
    from video_grouper.models import DirectoryState

    group, work, calls, proc = _truncation_setup(tmp_path, monkeypatch, _FOUND)

    async def cancelled_meanwhile(*_a, **_k):
        proc.note_cancel("req-1")  # the poller saw TTT's cancel
        return _FOUND

    monkeypatch.setattr(pgs, "_run_detector", cancelled_meanwhile)
    await _offer(proc)
    assert work.called("cancelled") and not work.called("complete")
    assert DirectoryState(str(group)).get_game_phases() is None
    assert fake_integrations.recordings.phase_payloads == []


@pytest.mark.asyncio
async def test_a_lost_failure_report_keeps_the_wait(
    tmp_path: Path, monkeypatch, fake_integrations
):
    """The lock stayed busy past the limit and the failure report did not get
    through: the next poll reports the failure again, rather than start a
    fresh wait."""
    import video_grouper.task_processors.reprocess_request_processor as rrp
    from video_grouper.inference import decode_lock

    monkeypatch.setattr(decode_lock, "_HELD", {})
    group, work, calls, proc = _truncation_setup(tmp_path, monkeypatch, _FOUND)
    assert decode_lock.try_hold(str(group))  # another decode, for good
    monkeypatch.setattr(type(proc), "truncation_wait_limit", property(lambda _s: 100.0))
    clock = {"now": 0.0}
    monkeypatch.setattr(rrp.time, "monotonic", lambda: clock["now"])
    attempts = []
    real_fail = work.fail

    async def flaky_fail(item, error):
        attempts.append(error)
        if len(attempts) == 1:
            raise TimeoutError("lost")
        await real_fail(item, error)

    monkeypatch.setattr(work, "fail", flaky_fail)
    await _offer(proc)  # t=0: the wait starts
    clock["now"] = 200.0
    await _offer(proc)  # past the limit: the failure report is lost
    clock["now"] = 201.0
    await _offer(proc)  # reported again
    assert len(attempts) == 2 and calls == []
    assert _outcome(work)[0] == "fail"


@pytest.mark.asyncio
async def test_a_truncation_keeps_the_flags_a_person_set_before(
    tmp_path: Path, monkeypatch, fake_integrations
):
    """'Already started', then 'ended early': the second re-run keeps both."""
    import video_grouper.task_processors.phase_game_start as pgs
    from video_grouper.models import DirectoryState

    group, work, calls, proc = _truncation_setup(tmp_path, monkeypatch, _FOUND)
    DirectoryState(str(group)).set_game_phases(
        {"source": "phase_fused", "times": {"kickoff": 0.0}, "truncated_start": True}
    )
    seen = {}

    async def fake_run(*_a, **kw):
        seen.update(kw)
        return {**_FOUND, "truncated_start": True}

    monkeypatch.setattr(pgs, "_run_detector", fake_run)
    await _offer(proc)
    assert seen.get("truncated_start") is True and seen.get("truncated_end") is True
    stored = DirectoryState(str(group)).get_game_phases()
    assert stored["truncated_start"] is True and stored["truncated_end"] is True


@pytest.mark.asyncio
async def test_a_start_trim_that_cannot_be_set_fails_the_request(
    tmp_path: Path, monkeypatch, fake_integrations
):
    from video_grouper.models import MatchInfo

    group, work, calls, proc = _truncation_setup(tmp_path, monkeypatch, _FOUND)
    work = _mk_work(_claim(kind="truncated_start", phases=None))
    proc = _mk_processor(tmp_path, work)

    def locked(*_a, **_k):
        raise PermissionError("match_info.ini is locked")

    monkeypatch.setattr(MatchInfo, "update_game_times", locked)
    await _offer(proc)
    verb, args = _outcome(work)
    assert verb == "fail" and "start trim" in args[0]
    assert calls == []  # nothing decoded on a trim that was not set
