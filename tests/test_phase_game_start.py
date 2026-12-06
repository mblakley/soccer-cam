"""Unit tests for phase-detection game start (decisions 1, 7, 8).

Two layers:
  * the resolver ``maybe_resolve_phase_game_start`` — gating + offset write +
    fallback (detector mocked, real filesystem temp dirs);
  * the NtfyProcessor wiring — a handled fit skips the NTFY game-start walk; an
    unhandled one (Dahua / ntfy mode / rejected) falls back to it.
"""

from __future__ import annotations

import asyncio
import os
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import video_grouper.task_processors.phase_game_start as pgs
from video_grouper.inference import decode_lock
from video_grouper.models import DirectoryState, MatchInfo


def _cfg(method: str = "phase_detection", cam_type: str = "reolink"):
    return SimpleNamespace(
        processing=SimpleNamespace(game_start_method=method),
        cameras=[SimpleNamespace(type=cam_type)],
    )


def _make_group(tmp_path):
    group = tmp_path / "2026.06.18-10.00.00"
    group.mkdir()
    combined = group / "combined.mp4"
    combined.write_bytes(b"x")  # must exist; the detector itself is mocked
    return str(group), str(combined)


def _async_return(value):
    async def _fake(*_a, **_k):
        return value

    return _fake


# --------------------------------------------------------------------------
# Gating
# --------------------------------------------------------------------------


def test_enabled_for_reolink_phase_detection():
    assert pgs.phase_game_start_enabled(_cfg("phase_detection", "reolink")) is True


def test_disabled_for_dahua():
    assert pgs.phase_game_start_enabled(_cfg("phase_detection", "dahua")) is False


def test_disabled_for_ntfy_mode():
    assert pgs.phase_game_start_enabled(_cfg("ntfy", "reolink")) is False


def test_method_defaults_to_phase_detection_when_unset():
    cfg = SimpleNamespace(
        processing=SimpleNamespace(), cameras=[SimpleNamespace(type="reolink")]
    )
    assert pgs.phase_game_start_enabled(cfg) is True


def test_camera_type_via_section_accessor_fallback():
    # configparser-style config: no `cameras` list, a `camera.type` accessor.
    cfg = SimpleNamespace(
        processing=SimpleNamespace(game_start_method="phase_detection"),
        cameras=None,
        camera=SimpleNamespace(type="reolink"),
    )
    assert pgs.phase_game_start_enabled(cfg) is True


# --------------------------------------------------------------------------
# Resolver: Reolink + ok=True -> sets offset from KO + backup, persists phases
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reolink_ok_sets_offset_and_persists_phases(tmp_path, monkeypatch):
    group, combined = _make_group(tmp_path)
    fake = {
        "ok": True,
        "ko_trustworthy": True,
        "times": {
            "kickoff": 600.0,
            "halftime": 1500.0,
            "second_half": 2100.0,
            "end": 3600.0,
        },
        "reasons": [],
        "used": "whistle+kick",
    }
    monkeypatch.setattr(pgs, "_run_detector", _async_return(fake))

    handled = await pgs.maybe_resolve_phase_game_start(
        group, combined, _cfg(), storage_path=str(tmp_path)
    )
    assert handled is True

    # 600s kickoff - 60s phase backup = 540s -> "09:00".
    assert pgs.PHASE_KO_TRIM_BACKUP_SECONDS == 60
    mi = MatchInfo.get_or_create(group, str(tmp_path))[0]
    assert mi.start_time_offset == "09:00"

    # Phases persisted to the group state (source phase_fused) for S2.
    from video_grouper.models import DirectoryState

    stored = DirectoryState(group, str(tmp_path)).get_game_phases()
    assert stored is not None
    assert stored["source"] == "phase_fused"
    assert stored["ok"] is True
    assert stored["times"]["end"] == 3600.0


@pytest.mark.asyncio
async def test_reolink_kickoff_clamped_at_zero(tmp_path, monkeypatch):
    """A kickoff smaller than the backup floors start at 00:00 (never negative)."""
    group, combined = _make_group(tmp_path)
    monkeypatch.setattr(
        pgs,
        "_run_detector",
        _async_return({"ok": True, "ko_trustworthy": True, "times": {"kickoff": 30.0}}),
    )
    handled = await pgs.maybe_resolve_phase_game_start(
        group, combined, _cfg(), str(tmp_path)
    )
    assert handled is True
    mi = MatchInfo.get_or_create(group, str(tmp_path))[0]
    assert mi.start_time_offset == "00:00"


@pytest.mark.asyncio
async def test_ko_trustworthy_but_not_ok_still_trims(tmp_path, monkeypatch):
    """The gate is ``ko_trustworthy``, not ``ok``: a game with an exact
    kickoff-whistle KO but a failed full-fit (ok=False) is still auto-trimmed
    (05.27 / 06.06-Sullivan: KO -1s, ok=False, localized -> trusted)."""
    group, combined = _make_group(tmp_path)
    monkeypatch.setattr(
        pgs,
        "_run_detector",
        _async_return(
            {
                "ok": False,
                "ko_trustworthy": True,
                "reasons": ["asym=16.3"],
                "times": {"kickoff": 600.0},
            }
        ),
    )
    handled = await pgs.maybe_resolve_phase_game_start(
        group, combined, _cfg(), str(tmp_path)
    )
    assert handled is True
    mi = MatchInfo.get_or_create(group, str(tmp_path))[0]
    assert mi.start_time_offset == "09:00"  # 600s - 60s backup


# --------------------------------------------------------------------------
# Resolver: fallbacks (return False, nothing written)
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_untrustworthy_ko_falls_back(tmp_path, monkeypatch):
    """A KO that is not ``ko_trustworthy`` (symmetric prior / non-localized
    warm-up whistle: 03.21, 05.30) falls back to the NTFY walk — even if a
    kickoff time was produced."""
    group, combined = _make_group(tmp_path)
    monkeypatch.setattr(
        pgs,
        "_run_detector",
        _async_return(
            {
                "ok": False,
                "ko_trustworthy": False,
                "times": {"kickoff": 600.0},
                "reasons": ["asym"],
            }
        ),
    )
    handled = await pgs.maybe_resolve_phase_game_start(
        group, combined, _cfg(), str(tmp_path)
    )
    assert handled is False
    mi = MatchInfo.get_or_create(group, str(tmp_path))[0]
    assert not (mi.start_time_offset or "").strip()  # unchanged


@pytest.mark.asyncio
async def test_reolink_none_result_falls_back(tmp_path, monkeypatch):
    group, combined = _make_group(tmp_path)
    monkeypatch.setattr(pgs, "_run_detector", _async_return(None))
    handled = await pgs.maybe_resolve_phase_game_start(
        group, combined, _cfg(), str(tmp_path)
    )
    assert handled is False


@pytest.mark.asyncio
async def test_dahua_does_not_run_detector(tmp_path, monkeypatch):
    group, combined = _make_group(tmp_path)
    calls = {"n": 0}

    async def fake_run(*_a, **_k):
        calls["n"] += 1
        return {"ok": True, "times": {"kickoff": 0.0}}

    monkeypatch.setattr(pgs, "_run_detector", fake_run)
    handled = await pgs.maybe_resolve_phase_game_start(
        group, combined, _cfg(cam_type="dahua"), str(tmp_path)
    )
    assert handled is False
    assert calls["n"] == 0  # gated out before any detection work


@pytest.mark.asyncio
async def test_ntfy_mode_does_not_run_detector(tmp_path, monkeypatch):
    group, combined = _make_group(tmp_path)
    calls = {"n": 0}

    async def fake_run(*_a, **_k):
        calls["n"] += 1
        return None

    monkeypatch.setattr(pgs, "_run_detector", fake_run)
    handled = await pgs.maybe_resolve_phase_game_start(
        group, combined, _cfg(method="ntfy"), str(tmp_path)
    )
    assert handled is False
    assert calls["n"] == 0


@pytest.mark.asyncio
async def test_already_set_returns_handled_without_rerunning(tmp_path, monkeypatch):
    """An already-resolved start is handled without re-running the detector."""
    group, combined = _make_group(tmp_path)
    MatchInfo.update_game_times(
        group, start_time_offset="05:00", storage_path=str(tmp_path)
    )
    calls = {"n": 0}

    async def fake_run(*_a, **_k):
        calls["n"] += 1
        return None

    monkeypatch.setattr(pgs, "_run_detector", fake_run)
    handled = await pgs.maybe_resolve_phase_game_start(
        group, combined, _cfg(), str(tmp_path)
    )
    assert handled is True
    assert calls["n"] == 0


# --------------------------------------------------------------------------
# NtfyProcessor wiring: handled -> skip the walk; unhandled -> run it
# --------------------------------------------------------------------------


def _build_processor(mock_config, tmp_path, *, video_processor=None):
    from video_grouper.task_processors.ntfy_processor import NtfyProcessor
    from video_grouper.utils.config import ProcessingConfig

    mock_config.processing = ProcessingConfig()  # game_start_method defaults to phase

    ntfy_service = MagicMock()
    ntfy_service.has_been_processed.return_value = False
    ntfy_service.is_waiting_for_input.return_value = False
    ntfy_service.is_failed_to_send.return_value = False

    processor = NtfyProcessor(
        storage_path=str(tmp_path),
        config=mock_config,
        ntfy_service=ntfy_service,
        match_info_service=MagicMock(),
    )
    processor._queue = asyncio.Queue()
    processor.video_processor = video_processor
    return processor


def _drain_task_types(processor) -> list[str]:
    types = []
    while not processor._queue.empty():
        _, _, task = processor._queue.get_nowait()
        types.append(task.__class__.__name__)
    return types


@pytest.mark.asyncio
async def test_wiring_handled_skips_game_start_walk(mock_config, tmp_path, monkeypatch):
    """maybe_resolve True -> the NTFY GameStartTask is NOT enqueued."""
    processor = _build_processor(mock_config, tmp_path)
    monkeypatch.setattr(pgs, "maybe_resolve_phase_game_start", _async_return(True))

    mock_match_info = MagicMock()
    mock_match_info.is_populated.return_value = False
    mock_match_info.get_team_info.return_value = {
        "my_team_name": "A",
        "opponent_team_name": "B",
        "location": "Home",
    }
    mock_match_info.start_time_offset = "06:00"

    with patch("video_grouper.task_processors.ntfy_processor.MatchInfo") as mock_mi:
        mock_mi.get_or_create.return_value = (mock_match_info, False)
        await processor.request_match_info_for_directory(
            str(tmp_path / "g"), str(tmp_path / "g" / "combined.mp4")
        )

    assert "GameStartTask" not in _drain_task_types(processor)


@pytest.mark.asyncio
async def test_wiring_unhandled_runs_game_start_walk(
    mock_config, tmp_path, monkeypatch
):
    """maybe_resolve False (e.g. rejected fit) -> GameStartTask IS enqueued."""
    processor = _build_processor(mock_config, tmp_path)
    monkeypatch.setattr(pgs, "maybe_resolve_phase_game_start", _async_return(False))

    mock_match_info = MagicMock()
    mock_match_info.is_populated.return_value = False
    mock_match_info.get_team_info.return_value = {
        "my_team_name": "A",
        "opponent_team_name": "B",
        "location": "Home",
    }
    mock_match_info.start_time_offset = ""

    with patch("video_grouper.task_processors.ntfy_processor.MatchInfo") as mock_mi:
        mock_mi.get_or_create.return_value = (mock_match_info, False)
        await processor.request_match_info_for_directory(
            str(tmp_path / "g"), str(tmp_path / "g" / "combined.mp4")
        )

    assert "GameStartTask" in _drain_task_types(processor)


@pytest.mark.asyncio
async def test_wiring_dahua_falls_back_to_walk(mock_config, tmp_path):
    """Real resolver + a Dahua camera -> gated out, GameStartTask enqueued."""
    processor = _build_processor(mock_config, tmp_path)
    mock_config.set("CAMERA", "type", "dahua")  # gate phase detection out

    mock_match_info = MagicMock()
    mock_match_info.is_populated.return_value = False
    mock_match_info.get_team_info.return_value = {
        "my_team_name": "A",
        "opponent_team_name": "B",
        "location": "Home",
    }
    mock_match_info.start_time_offset = ""

    with patch("video_grouper.task_processors.ntfy_processor.MatchInfo") as mock_mi:
        mock_mi.get_or_create.return_value = (mock_match_info, False)
        await processor.request_match_info_for_directory(
            str(tmp_path / "g"), str(tmp_path / "g" / "combined.mp4")
        )

    assert "GameStartTask" in _drain_task_types(processor)


# --------------------------------------------------------------------------
# GameStartTask: overload "Yes" at 00:00 = truncated start (NTFY 3-button cap)
# --------------------------------------------------------------------------


def _game_start_task(tmp_path, time_seconds=0):
    from video_grouper.task_processors.tasks.ntfy.game_start_task import GameStartTask

    group = tmp_path / "grp"
    group.mkdir(exist_ok=True)
    combined = group / "combined.mp4"
    combined.write_bytes(b"x")
    # Lightweight config/service — the task only reads config.ntfy.{topic,server_url,
    # enabled} for the buttons; the detector re-run is mocked in these tests.
    config = SimpleNamespace(
        ntfy=SimpleNamespace(topic="t", server_url="https://ntfy.sh", enabled=True),
        ttt=SimpleNamespace(),
        storage=SimpleNamespace(path=str(tmp_path)),
    )
    to = f"{time_seconds // 60:02d}:{time_seconds % 60:02d}"
    return GameStartTask(
        str(group),
        config,
        MagicMock(),
        str(combined),
        time_offset=to,
        time_seconds=time_seconds,
    )


@pytest.mark.asyncio
async def test_game_start_yes_at_zero_triggers_truncated(tmp_path, monkeypatch):
    """'Yes' on the 00:00 frame -> truncated-start re-run (not the normal offset)."""
    task = _game_start_task(tmp_path, time_seconds=0)
    called = {}

    async def fake_resolve(group_dir, video, config, storage_path=None, **_k):
        called["args"] = (group_dir, video)
        called["storage_path"] = storage_path
        return pgs.RERUN

    monkeypatch.setattr(pgs, "resolve_truncated_start", fake_resolve)
    result = await task.process_response("Yes, already in progress at 00:00")
    assert called  # the truncated re-run was invoked
    # Passed on, so a fallback during the re-run reaches the dashboard record.
    assert called["storage_path"] == str(tmp_path)
    assert result.should_continue is False
    assert result.metadata.get("truncated_start") is True
    assert result.metadata.get("start_time_offset") == "00:00"


@pytest.mark.asyncio
async def test_game_start_yes_after_zero_is_normal(tmp_path, monkeypatch):
    """'Yes' at a later frame keeps the normal walk behavior (offset = T - backup)."""
    task = _game_start_task(tmp_path, time_seconds=600)  # 10:00
    calls = {"n": 0}

    async def fake_resolve(*_a, **_k):
        calls["n"] += 1
        return pgs.RERUN

    monkeypatch.setattr(pgs, "resolve_truncated_start", fake_resolve)
    result = await task.process_response("Yes, game started at 10:00")
    assert calls["n"] == 0  # NOT the truncated path
    assert result.should_continue is False
    assert result.metadata.get("start_time_offset") == "06:00"  # 600 - 240s backup


@pytest.mark.asyncio
async def test_game_start_zero_question_is_truncation_framed(tmp_path):
    """The 00:00 question is phrased as the 'already in progress?' truncation check."""
    task = _game_start_task(tmp_path, time_seconds=0)
    task.generate_screenshot = _async_return(None)
    q = await task.create_question()
    assert "already in progress" in q["message"].lower()
    assert "Already started" in [a["label"] for a in q["actions"]]


# --------------------------------------------------------------------------
# Single-flight + timeout: one decode per group, never two at once
# --------------------------------------------------------------------------

_OK_RESULT = {
    "ok": True,
    "ko_trustworthy": True,
    "times": {
        "kickoff": 600.0,
        "halftime": 1500.0,
        "second_half": 2100.0,
        "end": 3600.0,
    },
    "reasons": [],
    "used": "whistle+kick",
}


_GATES: list = []


def _gated_detector(release, result=None):
    """A fake _run_detector that counts calls and decodes in a real worker
    thread under the game's lock (``run_holding``), blocked until ``release``
    (a ``threading.Event``) is set: the multi-minute decode a timed-out or
    cancelled caller leaves running. ``calls["ended"]`` is set when that thread
    has let go of the lock."""
    import threading

    _GATES.append(release)
    calls = {"n": 0, "entered": asyncio.Event(), "ended": threading.Event()}

    def decode():
        try:
            release.wait(60)  # set by the test (or the fixture's teardown)
            return result
        finally:
            calls["ended"].set()

    async def _fake(*_a, hold, **_k):
        calls["n"] += 1
        calls["entered"].set()
        return await decode_lock.run_holding(hold, decode)

    return _fake, calls


async def _decode_ended(calls) -> None:
    """The gated decode thread has ended (its ``finally`` has run)."""
    assert await asyncio.to_thread(calls["ended"].wait, 60)
    await asyncio.sleep(0)


@pytest.fixture
def fresh_flight_state(monkeypatch):
    yield from _fresh_flight_state(monkeypatch)


def _fresh_flight_state(monkeypatch):
    _GATES.clear()
    monkeypatch.setattr(pgs, "_INFLIGHT", {})
    monkeypatch.setattr(pgs, "_GAVE_UP", set())
    monkeypatch.setattr(decode_lock, "_HELD", {})
    monkeypatch.setattr(decode_lock, "_WAITERS", {})
    yield
    for gate in _GATES:  # no decode thread is left blocked after a test
        gate.set()


@pytest.mark.asyncio
async def test_duplicate_triggers_share_one_detector_run(
    tmp_path, monkeypatch, fresh_flight_state
):
    group, combined = _make_group(tmp_path)
    release = threading.Event()
    fake, calls = _gated_detector(release, _OK_RESULT)
    monkeypatch.setattr(pgs, "_run_detector", fake)

    # Post-combine hook and StateAuditor fire for the same group together.
    first = asyncio.create_task(
        pgs.maybe_resolve_phase_game_start(group, combined, _cfg(), str(tmp_path))
    )
    second = asyncio.create_task(
        pgs.maybe_resolve_phase_game_start(group, combined, _cfg(), str(tmp_path))
    )
    # Wait for the first run to really be inside the detector (a fixed sleep
    # flaked under a loaded parallel run), then let the duplicate settle.
    await asyncio.wait_for(calls["entered"].wait(), timeout=5)
    for _ in range(5):  # the duplicate reaches its await without blocking
        await asyncio.sleep(0)
    assert calls["n"] == 1  # the duplicate is waiting on the first run
    release.set()

    assert await asyncio.gather(first, second) == [True, True]
    assert calls["n"] == 1
    assert pgs._INFLIGHT == {}  # entry cleared once the run finished


@pytest.mark.asyncio
async def test_cancelled_duplicate_does_not_cancel_shared_run(
    tmp_path, monkeypatch, fresh_flight_state
):
    group, combined = _make_group(tmp_path)
    release = threading.Event()
    fake, calls = _gated_detector(release, _OK_RESULT)
    monkeypatch.setattr(pgs, "_run_detector", fake)

    first = asyncio.create_task(
        pgs.maybe_resolve_phase_game_start(group, combined, _cfg(), str(tmp_path))
    )
    dup = asyncio.create_task(
        pgs.maybe_resolve_phase_game_start(group, combined, _cfg(), str(tmp_path))
    )
    # Wait for the first run to really be inside the detector (a fixed sleep
    # flaked under a loaded parallel run), then let the duplicate settle.
    await asyncio.wait_for(calls["entered"].wait(), timeout=5)
    for _ in range(5):  # the duplicate reaches its await without blocking
        await asyncio.sleep(0)
    dup.cancel()
    release.set()

    assert await first is True
    with pytest.raises(asyncio.CancelledError):
        await dup  # the duplicate really was cancelled...
    assert calls["n"] == 1  # ...without cancelling the shared run
    assert pgs._INFLIGHT == {}  # and the in-flight entry is cleared


@pytest.mark.asyncio
async def test_timeout_falls_back_and_never_restarts_that_games_detection(
    tmp_path, monkeypatch, fresh_flight_state
):
    group, combined = _make_group(tmp_path)
    release = threading.Event()
    fake, calls = _gated_detector(release, _OK_RESULT)
    monkeypatch.setattr(pgs, "_run_detector", fake)
    monkeypatch.setattr(pgs, "PHASE_DETECT_TIMEOUT_SECONDS", 0.05)

    # The run exceeds the ceiling: fall back to the NTFY walk, write nothing.
    assert (
        await pgs.maybe_resolve_phase_game_start(group, combined, _cfg(), str(tmp_path))
        is False
    )
    assert calls["n"] == 1
    assert not MatchInfo.get_or_create(group, str(tmp_path))[0].start_time_offset

    # The abandoned decode is still running: a new trigger must not start another.
    assert (
        await pgs.maybe_resolve_phase_game_start(group, combined, _cfg(), str(tmp_path))
        is False
    )
    assert calls["n"] == 1

    # Even after the abandoned decode finishes, detection is not restarted
    # for this game: the NTFY walk owns its game start now (a rerun would take
    # as long again and could race the answer).
    release.set()
    await _decode_ended(calls)
    assert not decode_lock.decode_busy(group)
    monkeypatch.setattr(pgs, "PHASE_DETECT_TIMEOUT_SECONDS", 0)  # 0 = no ceiling
    assert (
        await pgs.maybe_resolve_phase_game_start(group, combined, _cfg(), str(tmp_path))
        is False
    )
    assert calls["n"] == 1


@pytest.mark.asyncio
async def test_a_truncated_rerun_never_runs_beside_an_abandoned_decode(
    tmp_path, monkeypatch, fresh_flight_state
):
    group, combined = _make_group(tmp_path)
    release = threading.Event()
    fake, calls = _gated_detector(release, _OK_RESULT)
    monkeypatch.setattr(pgs, "_run_detector", fake)
    monkeypatch.setattr(pgs, "PHASE_DETECT_TIMEOUT_SECONDS", 0.05)
    assert (
        await pgs.maybe_resolve_phase_game_start(group, combined, _cfg(), str(tmp_path))
        is False
    )
    # The user answers "already started" while the abandoned decode still runs:
    # the offset is written and the flag saved as pending; nothing decodes
    # beside it.
    assert (
        await pgs.resolve_truncated_start(group, combined, _cfg(), str(tmp_path))
        == pgs.PENDING
    )
    assert calls["n"] == 1
    assert MatchInfo.get_or_create(group, str(tmp_path))[0].start_time_offset
    assert DirectoryState(group, str(tmp_path)).get_rerun_pending() == [
        "truncated_start"
    ]
    release.set()
    await _decode_ended(calls)
    assert calls["n"] == 1


@pytest.mark.asyncio
async def test_a_cancelled_run_leaves_its_decode_marked(
    tmp_path, monkeypatch, fresh_flight_state
):
    group, combined = _make_group(tmp_path)
    release = threading.Event()
    fake, calls = _gated_detector(release, _OK_RESULT)
    monkeypatch.setattr(pgs, "_run_detector", fake)
    run = asyncio.create_task(
        pgs.maybe_resolve_phase_game_start(group, combined, _cfg(), str(tmp_path))
    )
    await asyncio.wait_for(calls["entered"].wait(), timeout=5)
    pgs._INFLIGHT[pgs._inflight_key(group)].cancel()  # e.g. a shutdown
    with pytest.raises(asyncio.CancelledError):
        await run
    # The decode thread is still going: no second decode may start.
    assert (
        await pgs.maybe_resolve_phase_game_start(group, combined, _cfg(), str(tmp_path))
        is False
    )
    assert calls["n"] == 1
    release.set()


@pytest.mark.parametrize(
    "raw, expected", [("120", 120.0), ("1.5", 1.5), ("-1", 0.0), ("soon", 3600)]
)
def test_timeout_setting_is_parsed_safely(monkeypatch, raw, expected):
    monkeypatch.setenv("PHASE_DETECT_TIMEOUT_SECONDS", raw)
    assert pgs._env_seconds("PHASE_DETECT_TIMEOUT_SECONDS", 3600) == expected


@pytest.mark.asyncio
async def test_game_start_detection_reports_a_cpu_reset(tmp_path, monkeypatch):
    """Game-start detection shares the person-model session with the phase step: a
    CPU reset during its own runs is recorded for the dashboard the same way
    (reported, not fatal), and the result still comes back."""
    from unittest.mock import MagicMock

    import numpy as np

    from video_grouper.inference import execution_report, phase_detector

    dml = ["DmlExecutionProvider", "CPUExecutionProvider"]
    state = {"providers": list(dml)}
    session = MagicMock()
    session.get_providers.side_effect = lambda: list(state["providers"])
    session.get_inputs.return_value = [MagicMock(name="input")]

    def run(_outputs, _feeds):
        state["providers"] = ["CPUExecutionProvider"]
        return [np.zeros((1, 0, 6), np.float32)]

    session.run.side_effect = run
    monkeypatch.setattr(phase_detector.ort, "get_available_providers", lambda: dml)
    monkeypatch.setattr(phase_detector.ort, "InferenceSession", lambda *a, **k: session)
    monkeypatch.setattr(phase_detector, "_SESS_CACHE", {})

    def fake_detect_phases(video, polygon, **_k):
        s = phase_detector.sess("person.onnx")
        phase_detector.persons(np.zeros((64, 128, 3), np.uint8), s)
        return {"ok": True, "times": {"kickoff": 1.0}, "reasons": []}

    monkeypatch.setattr(phase_detector, "detect_phases", fake_detect_phases)
    monkeypatch.setattr(
        pgs, "_load_field_polygon", lambda *_a: [[0, 0], [1, 0], [1, 1]]
    )
    group = tmp_path / "2026.12.06-10.00.00"
    group.mkdir()
    hold = decode_lock.try_hold(str(group))
    result = await pgs._guarded_rerun(
        str(group), str(group / "combined.mp4"), str(tmp_path), hold
    )
    assert result["ok"] is True
    assert decode_lock.decode_busy(str(group))  # until its owner saved
    hold.release_at("caller")
    assert not decode_lock.decode_busy(str(group))
    record = execution_report.read(tmp_path, "phase")
    assert record["gpu_fallback"] is True
    assert "failed during inference" in record["warning"]
    assert record["recording"] == group.name
    # Kept with the recording too: the dashboard record is the install's latest.
    assert result["execution"]["gpu_fallback"] is True
    from video_grouper.models import DirectoryState

    pgs._persist_phases(str(group), str(tmp_path), result)
    saved = DirectoryState(str(group), str(tmp_path)).get_game_phases()
    assert saved["execution"]["gpu_fallback"] is True


@pytest.mark.asyncio
async def test_game_start_fallback_is_recorded_after_the_caller_stops_waiting(
    tmp_path, monkeypatch
):
    """A timeout or shutdown cancels the await, not the decode thread: the
    fallback that thread runs into is still recorded when it ends."""
    import threading
    from unittest.mock import MagicMock

    import numpy as np

    from video_grouper.inference import execution_report, phase_detector

    dml = ["DmlExecutionProvider", "CPUExecutionProvider"]
    state = {"providers": list(dml)}
    session = MagicMock()
    session.get_providers.side_effect = lambda: list(state["providers"])
    session.get_inputs.return_value = [MagicMock(name="input")]

    def run(_outputs, _feeds):
        state["providers"] = ["CPUExecutionProvider"]
        return [np.zeros((1, 0, 6), np.float32)]

    session.run.side_effect = run
    monkeypatch.setattr(phase_detector.ort, "get_available_providers", lambda: dml)
    monkeypatch.setattr(phase_detector.ort, "InferenceSession", lambda *a, **k: session)
    monkeypatch.setattr(phase_detector, "_SESS_CACHE", {})
    go, done, entered = threading.Event(), threading.Event(), threading.Event()

    def slow_detect_phases(video, polygon, **_k):
        try:
            entered.set()
            go.wait(5)
            s = phase_detector.sess("person.onnx")
            phase_detector.persons(np.zeros((64, 128, 3), np.uint8), s)
            return {"ok": True, "times": {}, "reasons": []}
        finally:
            done.set()

    monkeypatch.setattr(phase_detector, "detect_phases", slow_detect_phases)
    monkeypatch.setattr(
        pgs, "_load_field_polygon", lambda *_a: [[0, 0], [1, 0], [1, 1]]
    )
    recorded = threading.Event()
    real_record = pgs._record_execution

    def record_and_signal(*a):
        try:
            return real_record(*a)
        finally:
            recorded.set()

    monkeypatch.setattr(pgs, "_record_execution", record_and_signal)
    group = tmp_path / "grp-cancel"
    group.mkdir()
    hold = decode_lock.try_hold(str(group))

    async def owner():
        try:
            await pgs._guarded_rerun(
                str(group), str(group / "combined.mp4"), str(tmp_path), hold
            )
        finally:
            hold.release_at("caller")

    task = asyncio.ensure_future(owner())
    assert await asyncio.to_thread(entered.wait, 5)  # the decode thread is running
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    # The decode thread still runs, and still holds the game's lock.
    assert decode_lock.decode_busy(str(group))
    go.set()
    assert done.wait(5)
    assert recorded.wait(5)  # written just after detect_phases returns
    record = execution_report.read(tmp_path, "phase")
    assert record and record["gpu_fallback"] is True


class _Decodes:
    """Game-start detection in real decode threads, each blocked until let go,
    so the per-game decode lock is exercised as it is held in production."""

    def __init__(self, monkeypatch, result=None):
        import contextlib
        import threading

        from video_grouper.inference import phase_detector

        self.calls: list[dict] = []
        # Where each decode ran (set before it runs to stage a fallback).
        self.status: dict = {"gpu_fallback": False}
        self.entered = threading.Event()
        self.go = threading.Event()
        self.released = threading.Event()
        self.active = 0
        self.most_at_once = 0
        count = threading.Lock()
        local = threading.local()

        @contextlib.contextmanager
        def track(run):
            local.run = run
            yield

        def detect(video, polygon, **flags):
            with count:
                self.active += 1
                self.most_at_once = max(self.most_at_once, self.active)
            self.calls.append(flags)
            self.entered.set()
            try:
                assert self.go.wait(5)
                local.run["status"] = dict(self.status)
                return dict(result or _OK_RESULT)
            finally:
                with count:
                    self.active -= 1

        real_let_go = decode_lock.DecodeHold._let_go

        def let_go(hold):
            freed = hold._held
            real_let_go(hold)
            if freed:
                self.released.set()

        monkeypatch.setattr(phase_detector, "track_execution", track)
        monkeypatch.setattr(
            phase_detector, "execution_of", lambda run: run.get("status")
        )
        monkeypatch.setattr(phase_detector, "detect_phases", detect)
        monkeypatch.setattr(decode_lock.DecodeHold, "_let_go", let_go)
        monkeypatch.setattr(
            pgs, "_load_field_polygon", lambda *_a: [[0, 0], [1, 0], [1, 1]]
        )
        monkeypatch.setattr(pgs, "_fetch_event_tap_anchors", _async_return({}))

    async def wait_entered(self):
        assert await asyncio.to_thread(self.entered.wait, 5)

    async def let_go(self):
        self.go.set()
        assert await asyncio.to_thread(self.released.wait, 5)


async def _settled(group):
    """Nothing holds the game's lock any more."""
    for _ in range(5):  # done callbacks of the last decode
        if not decode_lock.decode_busy(group):
            break
        await asyncio.sleep(0)
    assert not decode_lock.decode_busy(group)


def _auto(group, combined, tmp_path):
    return pgs.maybe_resolve_phase_game_start(group, combined, _cfg(), str(tmp_path))


def _ntfy_start(group, combined, tmp_path):
    return pgs.resolve_truncated_start(group, combined, _cfg(), str(tmp_path))


def _ntfy_end(group, combined, tmp_path):
    return pgs.resolve_truncated_end(group, combined, _cfg(), str(tmp_path))


_PATHS = {"auto": _auto, "ntfy_start": _ntfy_start, "ntfy_end": _ntfy_end}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("first", "second"),
    # Two automatic triggers share one run instead (see
    # test_duplicate_triggers_share_one_detector_run).
    [(a, b) for a in _PATHS for b in _PATHS if (a, b) != ("auto", "auto")],
)
async def test_no_path_decodes_beside_another(
    tmp_path, monkeypatch, fresh_flight_state, first, second
):
    """Each game-start path, started while another holds the game's decode
    lock, starts no decode beside it: the automatic run falls back to the NTFY
    walk, an NTFY answer is saved with its re-run pending. Never two at once."""
    group, combined = _make_group(tmp_path)
    decodes = _Decodes(monkeypatch)
    running = asyncio.create_task(_PATHS[first](group, combined, tmp_path))
    await decodes.wait_entered()

    outcome = await _PATHS[second](group, combined, tmp_path)
    if second == "auto":
        # Refused; or, after an "already started" answer set the offset, the
        # game start counts as resolved. Either way nothing starts.
        assert outcome is (first == "ntfy_start")
    else:
        assert outcome == pgs.PENDING
    assert len(decodes.calls) == 1
    assert decode_lock.decode_busy(group)

    await decodes.let_go()
    await running
    await _settled(group)
    assert len(decodes.calls) == 1
    assert decodes.most_at_once == 1


@pytest.mark.asyncio
async def test_the_automatic_run_holds_the_lock_while_it_fetches_hints(
    tmp_path, monkeypatch, fresh_flight_state
):
    """The automatic run takes the lock before its event-tap fetch: a re-run
    asked for in that gap starts no decode beside it."""
    group, combined = _make_group(tmp_path)
    decodes = _Decodes(monkeypatch)
    fetched = asyncio.Event()

    async def slow_hints(*_a):
        await fetched.wait()
        return {}

    monkeypatch.setattr(pgs, "_fetch_event_tap_anchors", slow_hints)
    running = asyncio.create_task(_auto(group, combined, tmp_path))
    for _ in range(5):  # into the fetch, without blocking
        await asyncio.sleep(0)
    assert decodes.calls == []
    assert await _ntfy_end(group, combined, tmp_path) == pgs.PENDING
    fetched.set()
    await decodes.wait_entered()
    await decodes.let_go()
    assert await running is True
    await _settled(group)
    # No "ended early" decode beside the automatic run; its flag stays pending
    # (the automatic run did not run under it).
    assert len(decodes.calls) == 1
    assert decodes.most_at_once == 1
    assert DirectoryState(group, str(tmp_path)).get_rerun_pending() == ["truncated_end"]


@pytest.mark.asyncio
async def test_a_run_cancelled_while_fetching_hints_frees_the_lock(
    tmp_path, monkeypatch, fresh_flight_state
):
    group, combined = _make_group(tmp_path)
    _Decodes(monkeypatch)
    never = asyncio.Event()

    async def stuck_hints(*_a):
        await never.wait()
        return {}

    monkeypatch.setattr(pgs, "_fetch_event_tap_anchors", stuck_hints)
    running = asyncio.create_task(_auto(group, combined, tmp_path))
    for _ in range(5):
        await asyncio.sleep(0)
    assert decode_lock.decode_busy(group)
    pgs._INFLIGHT[pgs._inflight_key(group)].cancel()  # e.g. a shutdown
    with pytest.raises(asyncio.CancelledError):
        await running
    assert not decode_lock.decode_busy(group)


@pytest.mark.asyncio
async def test_a_rerun_cancelled_mid_decode_keeps_the_lock_until_the_decode_ends(
    tmp_path, monkeypatch, fresh_flight_state
):
    group, combined = _make_group(tmp_path)
    decodes = _Decodes(monkeypatch)
    rerun = asyncio.create_task(_ntfy_end(group, combined, tmp_path))
    await decodes.wait_entered()
    rerun.cancel()
    with pytest.raises(asyncio.CancelledError):
        await rerun
    assert decode_lock.decode_busy(group)
    assert await _auto(group, combined, tmp_path) is False
    assert len(decodes.calls) == 1
    await decodes.let_go()
    assert not decode_lock.decode_busy(group)


@pytest.mark.asyncio
async def test_a_run_left_on_a_closed_loop_lets_go_of_its_lock(
    tmp_path, monkeypatch, fresh_flight_state
):
    """A run that never got past its event-tap fetch on an event loop that was
    then closed never runs its done callback; the next call lets go of the lock
    it took, so detection is not refused for the rest of the process."""
    import threading

    group, combined = _make_group(tmp_path)
    decodes = _Decodes(monkeypatch)

    def old_loop():
        loop = asyncio.new_event_loop()

        async def stuck_hints(*_a):
            await asyncio.Event().wait()

        async def start():
            monkeypatch.setattr(pgs, "_fetch_event_tap_anchors", stuck_hints)
            asyncio.ensure_future(_auto(group, combined, tmp_path))
            for _ in range(5):
                await asyncio.sleep(0)

        loop.run_until_complete(start())
        loop.close()  # the run is left pending, its callbacks never run

    t = threading.Thread(target=old_loop)
    t.start()
    t.join(5)
    # Held by a run its loop abandoned: shown free, and the next run takes it.
    assert decode_lock._key(group) in decode_lock._HELD
    assert not decode_lock.decode_busy(group)

    monkeypatch.setattr(pgs, "_fetch_event_tap_anchors", _async_return({}))
    running = asyncio.create_task(_auto(group, combined, tmp_path))
    await decodes.wait_entered()
    await decodes.let_go()
    assert await running is True
    assert not decode_lock.decode_busy(group)


@pytest.mark.asyncio
async def test_a_run_with_no_field_polygon_frees_the_lock(
    tmp_path, monkeypatch, fresh_flight_state
):
    group, combined = _make_group(tmp_path)
    _Decodes(monkeypatch)
    monkeypatch.setattr(pgs, "_load_field_polygon", lambda *_a: None)
    assert await _ntfy_end(group, combined, tmp_path) == pgs.NOT_RERUN
    for _ in range(5):  # the detector task's done callback lets go
        await asyncio.sleep(0)
    assert not decode_lock.decode_busy(group)


def _fake_detection(monkeypatch, result):
    """detect_phases returns ``result`` after a run that fell back to the CPU."""
    import contextlib
    import threading

    from video_grouper.inference import phase_detector

    local = threading.local()

    @contextlib.contextmanager
    def track(run):
        local.run = run
        yield

    def detect(video, polygon, **_k):
        local.run["status"] = {"gpu_fallback": True, "warning": "on the CPU"}
        return result

    monkeypatch.setattr(phase_detector, "track_execution", track)
    monkeypatch.setattr(phase_detector, "execution_of", lambda run: run.get("status"))
    monkeypatch.setattr(phase_detector, "detect_phases", detect)
    monkeypatch.setattr(
        pgs, "_load_field_polygon", lambda *_a: [[0, 0], [1, 0], [1, 1]]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "result",
    [
        # An untrusted kickoff: no phases are persisted.
        {"ok": False, "ko_trustworthy": False, "times": {"kickoff": 600.0}},
        # No play found: the detector returns nothing.
        None,
    ],
)
async def test_where_detection_ran_is_kept_when_no_phases_are(
    tmp_path, monkeypatch, fresh_flight_state, result
):
    import json

    group, combined = _make_group(tmp_path)
    _fake_detection(monkeypatch, result)
    assert (
        await pgs.maybe_resolve_phase_game_start(group, combined, _cfg(), str(tmp_path))
        is False
    )
    state = json.loads((Path(group) / "state.json").read_text(encoding="utf-8"))
    assert state["phase_execution"]["gpu_fallback"] is True
    assert "game_phases" not in state


@pytest.mark.asyncio
async def test_an_ntfy_rerun_holds_the_lock_until_its_phases_are_pushed(
    tmp_path, monkeypatch, fresh_flight_state
):
    """No other decode of the game runs, or saves, between this re-run's decode
    and its save and push (a pipeline run that saved after it would overwrite
    the person's correction)."""
    group, combined = _make_group(tmp_path)
    decodes = _Decodes(monkeypatch)
    decodes.go.set()
    busy_at_save = []
    real = pgs._persist_and_push

    async def persist_and_push(*a):
        busy_at_save.append(decode_lock.decode_busy(group))
        return await real(*a)

    monkeypatch.setattr(pgs, "_persist_and_push", persist_and_push)
    assert await _ntfy_end(group, combined, tmp_path) == pgs.RERUN
    assert busy_at_save == [True]
    assert not decode_lock.decode_busy(group)


@pytest.mark.asyncio
async def test_ended_early_after_already_started_keeps_both_flags(
    tmp_path, monkeypatch, fresh_flight_state
):
    from video_grouper.models import DirectoryState

    group, combined = _make_group(tmp_path)
    decodes = _Decodes(monkeypatch)
    decodes.go.set()
    assert await _ntfy_start(group, combined, tmp_path) == pgs.RERUN
    assert await _ntfy_end(group, combined, tmp_path) == pgs.RERUN
    assert decodes.calls[1]["truncated_start"] is True
    assert decodes.calls[1]["truncated_end"] is True
    stored = DirectoryState(group, str(tmp_path)).get_game_phases()
    assert stored.get("truncated_start") is True


class _Ntfy:
    def __init__(self):
        self.sent: list[str] = []

    async def send_notification(self, message, title, tags=None, priority=None):
        self.sent.append(title)
        return True


@pytest.mark.asyncio
async def test_an_answer_that_cannot_rerun_now_is_saved_pending_and_alerted(
    tmp_path, monkeypatch, fresh_flight_state
):
    """Another decode holds the game's lock: the answer is not dropped. Its flag
    is saved as pending (the dashboard lists it) and the camera manager is
    told."""
    from video_grouper.models.directory_state import read_rerun_pending

    group, combined = _make_group(tmp_path)
    _Decodes(monkeypatch)
    assert decode_lock.try_hold(group)  # a decode that is still running
    ntfy = _Ntfy()
    answer = await pgs.resolve_truncated_end(
        group, combined, _cfg(), str(tmp_path), ntfy_service=ntfy
    )
    assert answer == pgs.PENDING
    assert ntfy.sent == ["Phases not re-run"]
    assert DirectoryState(group, str(tmp_path)).get_truncation_flags() == {
        "truncated_end": True
    }
    name = os.path.basename(group)
    assert read_rerun_pending(str(tmp_path)) == {name: ["truncated_end"]}


@pytest.mark.asyncio
async def test_a_pending_answer_that_cannot_be_saved_is_alerted(
    tmp_path, monkeypatch, fresh_flight_state
):
    from video_grouper.models import directory_state

    group, combined = _make_group(tmp_path)
    _Decodes(monkeypatch)
    assert decode_lock.try_hold(group)

    def locked(self, flag):
        raise TimeoutError("state.json is locked")

    monkeypatch.setattr(directory_state.DirectoryState, "mark_rerun_pending", locked)
    ntfy = _Ntfy()
    answer = await pgs.resolve_truncated_end(
        group, combined, _cfg(), str(tmp_path), ntfy_service=ntfy
    )
    assert answer == pgs.NOT_RERUN
    assert ntfy.sent == ["Phases not re-run"]


@pytest.mark.asyncio
async def test_an_alert_that_never_answers_is_given_up(
    tmp_path, monkeypatch, fresh_flight_state
):
    from video_grouper.pipeline.steps import gpu_fallback

    monkeypatch.setattr(gpu_fallback, "ALERT_TIMEOUT_SECONDS", 0.01)

    async def never(title, message):
        await asyncio.Event().wait()

    await asyncio.wait_for(pgs._alert(never, "t", "m"), 5)


@pytest.mark.asyncio
async def test_a_game_start_fallback_is_alerted_even_if_its_record_fails(
    tmp_path, monkeypatch, fresh_flight_state
):
    from video_grouper.inference import execution_report
    from video_grouper.pipeline.steps import gpu_fallback

    monkeypatch.setattr(gpu_fallback, "_alerted", set())
    monkeypatch.setattr(execution_report, "_write", lambda *_a: False)
    group, combined = _make_group(tmp_path)
    decodes = _Decodes(monkeypatch)
    decodes.status = {
        "gpu_fallback": True,
        "cause": "not_started",
        "requested_gpu": ["DmlExecutionProvider"],
        "providers": ["CPUExecutionProvider"],
        "warning": "phase detect: the GPU provider could not start",
    }
    decodes.go.set()
    ntfy = _Ntfy()
    assert (
        await pgs.resolve_truncated_end(
            group, combined, _cfg(), str(tmp_path), ntfy_service=ntfy
        )
        == pgs.RERUN
    )
    for _ in range(5):  # the alert is scheduled from the decode thread
        await asyncio.sleep(0)
    assert ntfy.sent == ["Phase detection is running on the CPU"]
