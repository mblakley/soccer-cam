"""Unit tests for the phase_detect pipeline step.

The real detector (onnxruntime + video decode) is stubbed; these exercise the
step's plumbing: it loads the field polygon, calls detect_phases, writes the
phases.json artifact, records phases_path, and persists the fused phases to the
group state (source phase_fused).
"""

from __future__ import annotations

import json

import pytest

# Importing register_steps registers all built-ins as a side effect.
import video_grouper.pipeline.register_steps  # noqa: F401
from video_grouper.models import DirectoryState
from video_grouper.pipeline import create_step, get_step_meta
from video_grouper.pipeline.base import StepContext
from video_grouper.pipeline.manifest import PipelineManifest
from video_grouper.pipeline.steps.phase_detect import PhaseDetectStep, _build_payload


def _ctx(tmp_path):
    return StepContext(group_dir=tmp_path, team_name=None, storage_path=tmp_path)


def _manifest_with_polygon(tmp_path):
    """A manifest seeded with input_path + a field_polygon.json artifact."""
    poly_path = tmp_path / "field_polygon.json"
    poly_path.write_text(
        json.dumps(
            {
                "polygon": [[0.0, 0.0], [100.0, 0.0], [100.0, 50.0], [0.0, 50.0]],
                "source": "full_frame",
            }
        ),
        encoding="utf-8",
    )
    manifest = PipelineManifest.load_or_init(
        tmp_path, str(tmp_path / "game.mp4"), str(tmp_path / "out.mp4")
    )
    manifest.put("field_polygon_path", str(poly_path))
    return manifest


def test_phase_detect_registered_with_expected_metadata():
    meta = get_step_meta("phase_detect")
    assert meta.runtime == "service"
    assert meta.resources == ("gpu",)
    assert meta.requires == ("onnxruntime", "cv2", "av")


def test_phase_detect_consumes_polygon_and_produces_phases():
    step = create_step("phase_detect", {})
    assert isinstance(step, PhaseDetectStep)
    assert step.consumes == ("input_path", "field_polygon_path")
    assert step.produces == ("phases_path",)
    assert step.config.phase_step_seconds == 12.0


def test_build_payload_none_is_ok_false_no_play():
    payload = _build_payload(None)
    assert payload == {
        "ok": False,
        "source": "phase_fused",
        "times": {},
        "reasons": ["no_play"],
    }


def test_build_payload_clamps_negative_kickoff():
    result = {
        "ok": True,
        "times": {
            "kickoff": -3.0,
            "halftime": 1500.0,
            "second_half": 2100.0,
            "end": 3600.0,
        },
        "reasons": [],
        "used": "whistle+kick",
    }
    payload = _build_payload(result)
    assert payload["ok"] is True
    assert payload["source"] == "phase_fused"
    assert payload["times"]["kickoff"] == 0.0  # clamped
    assert payload["times"]["end"] == 3600.0
    assert payload["used"] == "whistle+kick"


@pytest.mark.asyncio
async def test_phase_detect_writes_artifact_manifest_and_state(tmp_path, monkeypatch):
    """ok=True fit: phases.json + manifest phases_path + state.json game_phases."""
    fake = {
        "ok": True,
        "times": {
            "kickoff": 120.0,
            "halftime": 1500.0,
            "second_half": 2100.0,
            "end": 3600.0,
        },
        "reasons": [],
        "used": "whistle+kick+player",
    }
    captured = {}

    def fake_detect_phases(video_path, polygon, *, step=12.0, person_model=None):
        captured["video_path"] = video_path
        captured["polygon"] = polygon
        captured["step"] = step
        captured["person_model"] = person_model
        return fake

    monkeypatch.setattr(
        "video_grouper.pipeline.steps.phase_detect.detect_phases", fake_detect_phases
    )

    manifest = _manifest_with_polygon(tmp_path)
    step = create_step("phase_detect", {"phase_step_seconds": 8.0})
    ok = await step.run(manifest, _ctx(tmp_path))
    assert ok is True

    # Detector got the loaded polygon + configured step cadence.
    assert captured["step"] == 8.0
    assert captured["polygon"] == [[0.0, 0.0], [100.0, 0.0], [100.0, 50.0], [0.0, 50.0]]

    phases_path = tmp_path / "phases.json"
    assert manifest.get("phases_path") == str(phases_path)
    payload = json.loads(phases_path.read_text(encoding="utf-8"))
    assert payload["ok"] is True
    assert payload["source"] == "phase_fused"
    assert payload["times"] == {
        "kickoff": 120.0,
        "halftime": 1500.0,
        "second_half": 2100.0,
        "end": 3600.0,
    }

    # Persisted to the group state for the later TTT push (S2).
    from video_grouper.models import DirectoryState

    stored = DirectoryState(str(tmp_path)).get_game_phases()
    assert stored is not None
    assert stored["source"] == "phase_fused"
    assert stored["ok"] is True
    assert stored["times"]["kickoff"] == 120.0


@pytest.mark.asyncio
async def test_phase_detect_records_rejected_fit(tmp_path, monkeypatch):
    """A sanity-gate-rejected fit (ok=False) is still recorded — the output
    artifact always exists so the runner's non-empty contract holds."""
    monkeypatch.setattr(
        "video_grouper.pipeline.steps.phase_detect.detect_phases",
        lambda *a, **k: {
            "ok": False,
            "times": {
                "kickoff": 10.0,
                "halftime": 50.0,
                "second_half": 60.0,
                "end": 70.0,
            },
            "reasons": ["asym=5.0"],
            "used": "player",
        },
    )
    manifest = _manifest_with_polygon(tmp_path)
    step = create_step("phase_detect", {})
    ok = await step.run(manifest, _ctx(tmp_path))
    assert ok is True

    payload = json.loads((tmp_path / "phases.json").read_text(encoding="utf-8"))
    assert payload["ok"] is False
    assert payload["reasons"] == ["asym=5.0"]


@pytest.mark.asyncio
async def test_phase_detect_no_play_writes_empty_artifact(tmp_path, monkeypatch):
    """detect_phases returning None (no play) still writes a non-empty output."""
    monkeypatch.setattr(
        "video_grouper.pipeline.steps.phase_detect.detect_phases",
        lambda *a, **k: None,
    )
    manifest = _manifest_with_polygon(tmp_path)
    step = create_step("phase_detect", {})
    ok = await step.run(manifest, _ctx(tmp_path))
    assert ok is True

    payload = json.loads((tmp_path / "phases.json").read_text(encoding="utf-8"))
    assert payload["ok"] is False
    assert payload["times"] == {}
    assert payload["reasons"] == ["no_play"]


@pytest.mark.asyncio
async def test_phase_detect_missing_person_model_degrades(tmp_path, monkeypatch):
    """No resolvable person model -> ok=false artifact, not a pipeline crash.

    The player-on-field curve is the detector's backbone, so a missing model
    raises PersonModelUnavailable; the step must catch it and still write the
    declared output (like field_detect degrading to a full-frame polygon)."""
    from video_grouper.inference.phase_detector import PersonModelUnavailable

    def _raise(*a, **k):
        raise PersonModelUnavailable("no person model")

    monkeypatch.setattr(
        "video_grouper.pipeline.steps.phase_detect.detect_phases", _raise
    )
    manifest = _manifest_with_polygon(tmp_path)
    step = create_step("phase_detect", {})
    ok = await step.run(manifest, _ctx(tmp_path))
    assert ok is True

    payload = json.loads((tmp_path / "phases.json").read_text(encoding="utf-8"))
    assert payload["ok"] is False
    assert payload["times"] == {}
    assert payload["reasons"] == ["no_person_model"]


@pytest.mark.asyncio
async def test_phase_detect_reports_a_cpu_reset_without_failing(tmp_path, monkeypatch):
    """The person model's session is moved to the CPU by ONNX Runtime during a run:
    the step still writes its phases, and the fallback goes into phases.json, the
    dashboard record and one alert."""
    from unittest.mock import MagicMock

    import numpy as np

    from video_grouper.inference import execution_report, phase_detector
    from video_grouper.pipeline.steps import gpu_fallback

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
    monkeypatch.setattr(gpu_fallback, "_alerted", set())

    def fake_detect_phases(video_path, polygon, *, step=12.0, person_model=None):
        s = phase_detector.sess(person_model)
        phase_detector.persons(np.zeros((64, 128, 3), np.uint8), s)
        return {"ok": True, "times": {"kickoff": 1.0}, "reasons": [], "used": "player"}

    monkeypatch.setattr(
        "video_grouper.pipeline.steps.phase_detect.detect_phases", fake_detect_phases
    )
    alerts = []

    async def notify(title, message):
        alerts.append(title)
        return True

    ctx = StepContext(
        group_dir=tmp_path, team_name=None, storage_path=tmp_path, notify=notify
    )
    step = create_step("phase_detect", {"model_path": str(tmp_path / "person.onnx")})
    assert await step.run(_manifest_with_polygon(tmp_path), ctx) is True

    written = json.loads((tmp_path / "phases.json").read_text())
    assert written["ok"] is True
    assert written["execution"]["gpu_fallback"] is True
    assert "failed during inference" in written["execution"]["warning"]
    assert execution_report.read(tmp_path, "phase")["gpu_fallback"] is True
    assert alerts == ["Phase detection is running on the CPU"]


@pytest.mark.asyncio
async def test_phase_detect_waits_for_a_decode_of_the_same_game(tmp_path, monkeypatch):
    """A game-start decode of this game (one whose caller timed out, say) holds
    the game's decode lock: the step decodes after it, never beside it, so the
    older run's record cannot land after the step's."""
    import asyncio

    from video_grouper.inference import decode_lock, execution_report
    from video_grouper.pipeline.steps import phase_detect

    monkeypatch.setattr(decode_lock, "_HELD", {})
    decoded = []

    def detect(*_a, **_k):
        decoded.append(1)
        return None

    monkeypatch.setattr(phase_detect, "detect_phases", detect)
    monkeypatch.setattr(
        phase_detect, "execution_of", lambda run: {"gpu_fallback": False}
    )
    hold = decode_lock.try_hold(str(tmp_path))
    step = create_step("phase_detect", {})
    run = asyncio.create_task(
        step.run(_manifest_with_polygon(tmp_path), _ctx(tmp_path))
    )
    while str(decode_lock._key(str(tmp_path))) not in decode_lock._WAITERS:
        await asyncio.sleep(0)  # the step is waiting on the lock (no timers)
    assert decoded == [] and not run.done()

    # The earlier decode records (on the CPU) and lets go; the step runs after.
    execution_report.record(tmp_path, {"gpu_fallback": True}, tmp_path.name, "phase")
    hold.release()
    assert await asyncio.wait_for(run, 5) is True
    assert decoded == [1]
    assert execution_report.read(tmp_path, "phase")["gpu_fallback"] is False
    assert not decode_lock.decode_busy(str(tmp_path))


@pytest.mark.asyncio
async def test_phase_detect_keeps_the_truncation_a_person_set(tmp_path, monkeypatch):
    """After an "already started" answer, re-detection runs under the same flag
    (KO pinned to the file head) and keeps it, instead of replacing the
    person's correction with a fresh, unflagged guess."""
    from video_grouper.inference import decode_lock
    from video_grouper.models import DirectoryState
    from video_grouper.pipeline.steps import phase_detect

    monkeypatch.setattr(decode_lock, "_HELD", {})
    seen = {}

    def detect(*_a, **flags):
        seen.update(flags)
        return {"ok": True, "times": {"kickoff": 0.0}, **flags}

    monkeypatch.setattr(phase_detect, "detect_phases", detect)
    DirectoryState(str(tmp_path)).set_game_phases(
        {
            "source": "phase_fused",
            "ok": True,
            "times": {"kickoff": 0.0},
            "truncated_start": True,
        }
    )
    step = create_step("phase_detect", {})
    assert await step.run(_manifest_with_polygon(tmp_path), _ctx(tmp_path)) is True
    assert seen.get("truncated_start") is True and "truncated_end" not in seen
    stored = DirectoryState(str(tmp_path)).get_game_phases()
    assert stored["truncated_start"] is True


@pytest.mark.asyncio
async def test_phase_detect_gives_up_on_a_decode_that_never_ends(tmp_path, monkeypatch):
    """A decode of the game that never ends: the step fails, saying so, after
    the wait limit, instead of holding its pipeline for good."""
    from video_grouper.inference import decode_lock
    from video_grouper.pipeline.steps import phase_detect

    monkeypatch.setattr(decode_lock, "_HELD", {})
    monkeypatch.setattr(decode_lock, "WAIT_LIMIT_SECONDS", 0.05)
    monkeypatch.setattr(phase_detect, "detect_phases", lambda *a, **k: None)
    assert decode_lock.try_hold(str(tmp_path))
    step = create_step("phase_detect", {})
    with pytest.raises(decode_lock.DecodeBusy, match="over"):
        await step.run(_manifest_with_polygon(tmp_path), _ctx(tmp_path))


@pytest.mark.asyncio
async def test_phase_detect_holds_the_lock_until_its_phases_are_pushed(
    tmp_path, monkeypatch
):
    """No other decode of the game runs, or saves, between this step's decode
    and its save and push (a truncation saved in between would be overwritten
    by this run's older phases)."""
    from video_grouper.inference import decode_lock

    monkeypatch.setattr(decode_lock, "_HELD", {})
    monkeypatch.setattr(
        "video_grouper.pipeline.steps.phase_detect.detect_phases",
        lambda *_a, **_k: {"ok": True, "times": {"kickoff": 1.0}, "reasons": []},
    )
    busy_at_push = []

    class Recordings:
        async def phases(self, group_dir, _payload):
            busy_at_push.append(decode_lock.decode_busy(group_dir))

    ctx = StepContext(
        group_dir=tmp_path,
        team_name=None,
        storage_path=tmp_path,
        recordings=Recordings(),
    )
    step = create_step("phase_detect", {"model_path": str(tmp_path / "person.onnx")})
    assert await step.run(_manifest_with_polygon(tmp_path), ctx) is True
    assert busy_at_push == [True]
    assert not decode_lock.decode_busy(str(tmp_path))


def _cpu_reset_session(monkeypatch, *, raise_on_run: Exception | None = None):
    """A person-model session on DirectML whose run moves it to the CPU (or raises)."""
    from unittest.mock import MagicMock

    import numpy as np

    from video_grouper.inference import phase_detector
    from video_grouper.pipeline.steps import gpu_fallback

    dml = ["DmlExecutionProvider", "CPUExecutionProvider"]
    state = {"providers": list(dml)}
    session = MagicMock()
    session.get_providers.side_effect = lambda: list(state["providers"])
    session.get_inputs.return_value = [MagicMock(name="input")]
    session.end_profiling.return_value = ""

    def run(_outputs, _feeds):
        if raise_on_run is not None:
            raise raise_on_run
        state["providers"] = ["CPUExecutionProvider"]
        return [np.zeros((1, 0, 6), np.float32)]

    session.run.side_effect = run
    monkeypatch.setattr(phase_detector.ort, "get_available_providers", lambda: dml)
    monkeypatch.setattr(phase_detector.ort, "InferenceSession", lambda *a, **k: session)
    monkeypatch.setattr(phase_detector, "_SESS_CACHE", {})
    monkeypatch.setattr(gpu_fallback, "_alerted", set())
    return session


@pytest.mark.asyncio
async def test_phase_detect_publishes_its_phases_before_it_alerts(
    tmp_path, monkeypatch
):
    """The alert waits on the network: it is sent after phases.json, state.json
    and the TTT push, so a slow alert holds nothing open between decode and save."""
    import numpy as np

    from video_grouper.inference import phase_detector

    _cpu_reset_session(monkeypatch)

    def fake_detect_phases(video_path, polygon, *, step=12.0, person_model=None):
        s = phase_detector.sess(person_model)
        phase_detector.persons(np.zeros((64, 128, 3), np.uint8), s)
        return {"ok": True, "times": {"kickoff": 1.0}, "reasons": [], "used": "player"}

    monkeypatch.setattr(
        "video_grouper.pipeline.steps.phase_detect.detect_phases", fake_detect_phases
    )
    seen_at_alert: dict = {}

    class Recordings:
        pushed = False

        async def phases(self, _group, _payload):
            Recordings.pushed = True

    async def notify(title, message):
        from video_grouper.models import DirectoryState

        seen_at_alert["phases_json"] = (tmp_path / "phases.json").exists()
        seen_at_alert["pushed"] = Recordings.pushed
        # The game's decode lock is let go before the alert's network wait.
        from video_grouper.inference import decode_lock

        seen_at_alert["busy"] = decode_lock.decode_busy(str(tmp_path))
        seen_at_alert["state"] = DirectoryState(str(tmp_path)).get_game_phases()
        return True

    ctx = StepContext(
        group_dir=tmp_path,
        team_name=None,
        storage_path=tmp_path,
        notify=notify,
        recordings=Recordings(),
    )
    step = create_step("phase_detect", {"model_path": str(tmp_path / "person.onnx")})
    assert await step.run(_manifest_with_polygon(tmp_path), ctx) is True
    assert seen_at_alert["phases_json"] and seen_at_alert["pushed"]
    assert seen_at_alert["busy"] is False


@pytest.mark.asyncio
async def test_phase_detect_reports_a_fallback_when_the_decode_then_raises(
    tmp_path, monkeypatch
):
    """A run that fell back to the CPU and then failed is still reported."""
    import numpy as np

    from video_grouper.inference import execution_report, phase_detector

    _cpu_reset_session(monkeypatch)

    def fails_after_a_run(video_path, polygon, *, step=12.0, person_model=None):
        s = phase_detector.sess(person_model)
        phase_detector.persons(np.zeros((64, 128, 3), np.uint8), s)
        raise RuntimeError("decode error")

    monkeypatch.setattr(
        "video_grouper.pipeline.steps.phase_detect.detect_phases", fails_after_a_run
    )
    alerts = []

    async def notify(title, message):
        alerts.append(title)
        return True

    ctx = StepContext(
        group_dir=tmp_path, team_name=None, storage_path=tmp_path, notify=notify
    )
    step = create_step("phase_detect", {"model_path": str(tmp_path / "person.onnx")})
    with pytest.raises(RuntimeError, match="decode error"):
        await step.run(_manifest_with_polygon(tmp_path), ctx)
    assert execution_report.read(tmp_path, "phase")["gpu_fallback"] is True
    assert alerts == ["Phase detection is running on the CPU"]


def test_a_person_session_whose_run_raised_is_recreated(monkeypatch):
    """A GPU removed or reset under DirectML fails every later run of that
    session: the failed session is not kept for the next recording."""
    import numpy as np

    from video_grouper.inference import phase_detector

    _cpu_reset_session(monkeypatch, raise_on_run=RuntimeError("device removed"))
    s = phase_detector.sess("person.onnx")
    with pytest.raises(RuntimeError, match="device removed"):
        phase_detector.persons(np.zeros((64, 128, 3), np.uint8), s)
    assert phase_detector._SESS_CACHE == {}


def test_a_person_session_with_its_nodes_on_the_cpu_is_a_fallback(monkeypatch):
    """DirectML stays registered but the first run's nodes ran on the CPU."""
    import numpy as np

    from video_grouper.inference import ball_detector, phase_detector

    session = _cpu_reset_session(monkeypatch)
    session.run.side_effect = lambda *_a: [np.zeros((1, 0, 6), np.float32)]
    monkeypatch.setattr(
        ball_detector,
        "node_placement",
        lambda _s: {
            "nodes": {"CPUExecutionProvider": 40},
            "kernel_us": {},
            "cpu_compute_nodes": 40,
            "cpu_compute_share": 1.0,
        },
    )
    run: dict = {}
    with phase_detector.track_execution(run):
        s = phase_detector.sess("person.onnx")
        phase_detector.persons(np.zeros((64, 128, 3), np.uint8), s)
    status = phase_detector.execution_of(run)
    assert status["gpu_fallback"] is True
    assert status["cause"] == "nodes_on_cpu"
    assert phase_detector._SESS_CACHE == {}


def test_a_person_session_that_cannot_be_created_leaves_no_trace_folder(
    monkeypatch, tmp_path
):
    from video_grouper.inference import ball_detector, phase_detector

    made = []
    real = ball_detector.placement_session_options

    def options():
        opts = real()
        made.append(opts)
        return opts

    def refuse(*_a, **_k):
        raise RuntimeError("bad model")

    monkeypatch.setattr(ball_detector, "placement_session_options", options)
    monkeypatch.setattr(
        phase_detector.ort,
        "get_available_providers",
        lambda: ["DmlExecutionProvider", "CPUExecutionProvider"],
    )
    monkeypatch.setattr(phase_detector.ort, "InferenceSession", refuse)
    monkeypatch.setattr(phase_detector, "_SESS_CACHE", {})
    with pytest.raises(RuntimeError, match="bad model"):
        phase_detector.sess(str(tmp_path / "person.onnx"))
    from pathlib import Path

    assert made and made[0] is not None
    assert not Path(made[0].profile_file_prefix).parent.exists()


@pytest.mark.parametrize("failure", ["unreadable", "too_short"])
def test_a_person_session_that_never_runs_gives_back_its_trace_folder(
    monkeypatch, tmp_path, failure
):
    """The video could not be read, or was too short to sample: the session made
    for it never ran, so its profiling folder is deleted and the session is not
    kept (the next recording's fresh one reads its placement)."""
    from pathlib import Path
    from unittest.mock import MagicMock

    from video_grouper.inference import ball_detector, phase_detector

    made = []
    real = ball_detector.placement_session_options

    def options():
        opts = real()
        made.append(opts)
        return opts

    session = MagicMock()
    session.get_providers.return_value = [
        "DmlExecutionProvider",
        "CPUExecutionProvider",
    ]
    session.end_profiling.return_value = ""
    model = tmp_path / "person.onnx"
    model.write_bytes(b"x" * 1_000_001)
    monkeypatch.setattr(ball_detector, "placement_session_options", options)
    monkeypatch.setattr(
        phase_detector.ort,
        "get_available_providers",
        lambda: ["DmlExecutionProvider", "CPUExecutionProvider"],
    )
    monkeypatch.setattr(phase_detector.ort, "InferenceSession", lambda *a, **k: session)
    monkeypatch.setattr(phase_detector, "_SESS_CACHE", {})

    def curve(*_a):
        if failure == "unreadable":
            raise OSError("cannot open the video")
        return [], [], 0.0  # nothing sampled

    monkeypatch.setattr(phase_detector, "player_curve", curve)
    monkeypatch.setattr(
        phase_detector, "whistle_blasts", lambda *_a: ([], [], 16000, [])
    )
    monkeypatch.setattr(phase_detector, "ball_restarts", lambda *_a: ([], None))
    try:
        phase_detector.compute_signals(
            str(tmp_path / "game.mp4"), None, 0, None, 12.0, person_model=str(model)
        )
    except OSError:
        assert failure == "unreadable"
    assert made and made[0] is not None
    assert not Path(made[0].profile_file_prefix).parent.exists()
    assert phase_detector._SESS_CACHE == {}


def test_a_shared_person_session_keeps_its_trace_while_another_caller_holds_it(
    monkeypatch, tmp_path
):
    """Two callers hold the cached session; the first's video cannot be read.
    The session is not released under the second, whose first run then reads
    the placement (a CPU-only run with DirectML registered is a fallback)."""
    from pathlib import Path
    from unittest.mock import MagicMock

    import numpy as np

    from video_grouper.inference import ball_detector, phase_detector

    made = []
    real = ball_detector.placement_session_options

    def options():
        opts = real()
        made.append(opts)
        return opts

    session = MagicMock()
    session.get_providers.return_value = [
        "DmlExecutionProvider",
        "CPUExecutionProvider",
    ]
    session.get_inputs.return_value = [MagicMock(name="input")]
    session.run.return_value = [np.zeros((1, 0, 6), np.float32)]
    placement = {
        "nodes": {"CPUExecutionProvider": 30},
        "kernel_us": {},
        "cpu_compute_nodes": 30,
        "cpu_compute_share": 1.0,
    }
    monkeypatch.setattr(ball_detector, "placement_session_options", options)
    monkeypatch.setattr(ball_detector, "node_placement", lambda _s: placement)
    monkeypatch.setattr(
        phase_detector.ort,
        "get_available_providers",
        lambda: ["DmlExecutionProvider", "CPUExecutionProvider"],
    )
    monkeypatch.setattr(phase_detector.ort, "InferenceSession", lambda *a, **k: session)
    monkeypatch.setattr(phase_detector, "_SESS_CACHE", {})
    model = str(tmp_path / "person.onnx")

    first = phase_detector.borrow_session(model)
    second = phase_detector.borrow_session(model)
    assert first is second
    phase_detector.return_session(first)  # its video could not be read
    trace_dir = Path(made[0].profile_file_prefix).parent
    assert trace_dir.exists()
    assert phase_detector._SESS_CACHE == {model: second}

    run: dict = {}
    token = phase_detector._RUN.set(run)
    try:
        phase_detector.persons(np.zeros((64, 128, 3), np.uint8), second)
    finally:
        phase_detector._RUN.reset(token)
    phase_detector.return_session(second)
    status = phase_detector.execution_of(run)
    assert status["gpu_fallback"] is True and status["cause"] == "nodes_on_cpu"
    assert not trace_dir.exists()


def test_detection_without_onnx_runtime_names_the_fix(monkeypatch, tmp_path):
    """No ONNX Runtime build installed (a plain Windows `pip install .`): the app
    still imports, and making a session raises an error naming the extras,
    never a silent fallback."""
    import builtins

    from video_grouper.inference import phase_detector, providers

    real_import = builtins.__import__

    def no_ort(name, *a, **k):
        if name == "onnxruntime" or name.startswith("onnxruntime."):
            raise ImportError("No module named 'onnxruntime'")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_ort)
    stand_in = providers.import_onnxruntime()
    monkeypatch.setattr(builtins, "__import__", real_import)
    monkeypatch.setattr(phase_detector, "ort", stand_in)
    monkeypatch.setattr(phase_detector, "_SESS_CACHE", {})
    with pytest.raises(providers.OnnxRuntimeMissing) as err:
        phase_detector.sess(str(tmp_path / "person.onnx"))
    assert "soccer-cam[directml]" in str(err.value)
    assert "soccer-cam[cuda]" in str(err.value)


def _game_start_question(group, combined, storage):
    """The stored metadata of an NTFY game-start question at 00:00, as the
    service keeps it until the answer comes (JSON, config reduced to NTFY)."""
    from types import SimpleNamespace

    from video_grouper.task_processors.tasks.ntfy.game_start_task import (
        GameStartTask,
    )
    from video_grouper.utils.config import NtfyConfig

    config = SimpleNamespace(
        ntfy=NtfyConfig(enabled=True, topic="t"), storage=SimpleNamespace(path=storage)
    )
    task = GameStartTask(group, config, None, combined, "00:00", 0)
    return json.loads(json.dumps(task.metadata))


@pytest.mark.asyncio
async def test_already_started_while_a_decode_runs_is_pending_then_applied(
    tmp_path, monkeypatch
):
    """End to end, through the real NTFY dispatcher with the question's stored
    metadata (the answer is rebuilt with only the NTFY config): another decode
    holds the game's lock, so the answer's trim is saved, its re-run is marked
    pending (state and dashboard) and the camera manager is told; the next
    phase detection runs under the flag and clears the mark."""
    from video_grouper.inference import decode_lock
    from video_grouper.models import MatchInfo
    from video_grouper.models.directory_state import read_rerun_pending
    from video_grouper.pipeline.steps import phase_detect
    from video_grouper.task_processors.services.ntfy_service import NtfyService
    from video_grouper.utils.config import NtfyConfig

    monkeypatch.setattr(decode_lock, "_HELD", {})
    monkeypatch.setattr(decode_lock, "_WAITERS", {})
    group = tmp_path / "2026.06.18-10.00.00"
    group.mkdir()
    combined = group / "combined.mp4"
    combined.write_bytes(b"x")
    metadata = _game_start_question(str(group), str(combined), str(tmp_path))

    service = NtfyService(NtfyConfig(enabled=True, topic="t"), str(tmp_path))
    sent: list[str] = []

    async def send_notification(message, title=None, **_k):
        sent.append(title)
        return True

    monkeypatch.setattr(service, "send_notification", send_notification)
    running = decode_lock.try_hold(str(group))  # e.g. the pipeline's phase step
    await service._process_task_response(
        str(group), "game_start_time", metadata, "Yes, already in progress"
    )
    assert MatchInfo.get_or_create(str(group), str(tmp_path))[0].start_time_offset
    state = DirectoryState(str(group))
    assert state.get_rerun_pending() == ["truncated_start"]
    assert read_rerun_pending(str(tmp_path)) == {group.name: ["truncated_start"]}
    assert sent == ["Phases not re-run"]
    running.release()

    ran_with = {}

    def detect(*_a, **kw):
        ran_with.update(kw)
        return {
            "ok": True,
            "times": {"kickoff": 0.0, "end": 5000.0},
            "reasons": [],
            "truncated_start": kw.get("truncated_start", False),
        }

    monkeypatch.setattr(phase_detect, "detect_phases", detect)
    ctx = StepContext(group_dir=group, team_name=None, storage_path=tmp_path)
    step = create_step("phase_detect", {"model_path": str(tmp_path / "p.onnx")})
    assert await step.run(_manifest_with_polygon(group), ctx) is True
    assert ran_with.get("truncated_start") is True
    stored = state.get_game_phases()
    assert stored["truncated_start"] is True and "rerun_pending" not in stored
    assert read_rerun_pending(str(tmp_path)) == {}


@pytest.mark.asyncio
async def test_a_correction_saved_during_a_run_is_kept_and_left_pending(
    tmp_path, monkeypatch
):
    """The run started before the person's answer was saved: its phases are
    saved without dropping the answer, which stays pending."""
    from video_grouper.inference import decode_lock
    from video_grouper.pipeline.steps import phase_detect

    monkeypatch.setattr(decode_lock, "_HELD", {})

    def detect(*_a, **kw):
        DirectoryState(str(tmp_path)).mark_rerun_pending("truncated_end")
        return {"ok": True, "times": {"kickoff": 1.0}, "reasons": []}

    monkeypatch.setattr(phase_detect, "detect_phases", detect)
    step = create_step("phase_detect", {"model_path": str(tmp_path / "p.onnx")})
    assert await step.run(_manifest_with_polygon(tmp_path), _ctx(tmp_path)) is True
    stored = DirectoryState(str(tmp_path)).get_game_phases()
    assert stored["truncated_end"] is True
    assert stored["rerun_pending"] == ["truncated_end"]
    assert stored["times"] == {"kickoff": 1.0}


@pytest.mark.asyncio
@pytest.mark.parametrize("found", ["no_play", "no_person_model"])
async def test_a_degraded_run_keeps_the_flags_it_ran_under(
    tmp_path, monkeypatch, found
):
    from video_grouper.inference import decode_lock
    from video_grouper.inference.phase_detector import PersonModelUnavailable
    from video_grouper.pipeline.steps import phase_detect

    monkeypatch.setattr(decode_lock, "_HELD", {})
    DirectoryState(str(tmp_path)).set_game_phases(
        {"source": "phase_fused", "times": {}, "truncated_end": True}
    )

    def detect(*_a, **_k):
        if found == "no_person_model":
            raise PersonModelUnavailable("none")
        return None

    monkeypatch.setattr(phase_detect, "detect_phases", detect)
    step = create_step("phase_detect", {"model_path": str(tmp_path / "p.onnx")})
    assert await step.run(_manifest_with_polygon(tmp_path), _ctx(tmp_path)) is True
    stored = DirectoryState(str(tmp_path)).get_game_phases()
    assert stored["truncated_end"] is True and "rerun_pending" not in stored
    written = json.loads((tmp_path / "phases.json").read_text())
    assert written["truncated_end"] is True


@pytest.mark.asyncio
async def test_phases_that_cannot_be_saved_fail_the_step_and_are_not_pushed(
    tmp_path, monkeypatch
):
    from video_grouper.inference import decode_lock
    from video_grouper.pipeline.steps import phase_detect

    monkeypatch.setattr(decode_lock, "_HELD", {})
    monkeypatch.setattr(
        phase_detect,
        "detect_phases",
        lambda *_a, **_k: {"ok": True, "times": {"kickoff": 1.0}, "reasons": []},
    )

    def locked(self, *_a, **_k):
        raise TimeoutError("state.json is locked")

    monkeypatch.setattr(DirectoryState, "set_game_phases", locked)
    pushed = []

    class Recordings:
        async def phases(self, group_dir, payload):
            pushed.append(payload)

    ctx = StepContext(
        group_dir=tmp_path,
        team_name=None,
        storage_path=tmp_path,
        recordings=Recordings(),
    )
    step = create_step("phase_detect", {"model_path": str(tmp_path / "p.onnx")})
    with pytest.raises(TimeoutError):
        await step.run(_manifest_with_polygon(tmp_path), ctx)
    assert pushed == []
    assert not decode_lock.decode_busy(str(tmp_path))


def test_where_detection_ran_never_replaces_an_unreadable_state(tmp_path):
    state_file = tmp_path / "state.json"
    state_file.write_text("{not json")
    with pytest.raises(json.JSONDecodeError):
        DirectoryState(str(tmp_path)).set_phase_execution({"gpu_fallback": False})
    assert state_file.read_text() == "{not json"


@pytest.mark.asyncio
async def test_a_step_cancelled_during_its_push_keeps_the_lock_until_it_ends(
    tmp_path, monkeypatch
):
    """Cancelled while pushing (a shutdown): the game's lock stays held until
    the push ends, so a later decode's phases are never overtaken by it."""
    import asyncio

    from video_grouper.inference import decode_lock
    from video_grouper.pipeline.steps import phase_detect

    monkeypatch.setattr(decode_lock, "_HELD", {})
    monkeypatch.setattr(
        phase_detect,
        "detect_phases",
        lambda *_a, **_k: {"ok": True, "times": {"kickoff": 1.0}, "reasons": []},
    )
    pushing = asyncio.Event()
    finish = asyncio.Event()

    class Recordings:
        async def phases(self, group_dir, payload):
            pushing.set()
            await finish.wait()

    ctx = StepContext(
        group_dir=tmp_path,
        team_name=None,
        storage_path=tmp_path,
        recordings=Recordings(),
    )
    step = create_step("phase_detect", {"model_path": str(tmp_path / "p.onnx")})
    run = asyncio.create_task(step.run(_manifest_with_polygon(tmp_path), ctx))
    await asyncio.wait_for(pushing.wait(), 5)
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run
    assert decode_lock.decode_busy(str(tmp_path))
    finish.set()
    for _ in range(5):
        await asyncio.sleep(0)
    assert not decode_lock.decode_busy(str(tmp_path))
