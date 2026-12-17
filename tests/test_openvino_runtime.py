"""The optional OpenVINO runtime: install, checks, fallback, and never during a game."""

import hashlib
import io
import json
import zipfile

import numpy as np
import pytest

from video_grouper.inference import model_runtime
from video_grouper.inference import openvino_runtime as ov


@pytest.fixture(autouse=True)
def mock_file_system():  # noqa: PT004
    yield None


@pytest.fixture(autouse=True)
def mock_ffmpeg():  # noqa: PT004
    yield None


@pytest.fixture
def program_data(tmp_path, monkeypatch):
    monkeypatch.setenv("ProgramData", str(tmp_path))
    monkeypatch.setattr(ov, "_restrict_to_administrators", lambda folder: None)
    return tmp_path


def _wheel() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as wheel:
        wheel.writestr("openvino/__init__.py", "VERSION = 'test'\n")
        wheel.writestr("openvino/LICENSE", "Apache-2.0\n")
        wheel.writestr("openvino/libs/openvino.dll", b"dll")
        wheel.writestr("openvino/libs/openvino_intel_gpu_plugin.dll", b"gpu")
        wheel.writestr("openvino/libs/openvino_intel_npu_compiler.dll", b"npu")
        wheel.writestr("openvino/libs/openvino.lib", b"lib")
        wheel.writestr("openvino/tools/ovc/__init__.py", "")
        wheel.writestr("openvino_telemetry/__init__.py", "")
        wheel.writestr("openvino-2026.5.1.dist-info/METADATA", "")
    return buffer.getvalue()


def test_outputs_within_the_tolerance_agree():
    rng = np.random.default_rng(0)
    reference = [rng.normal(size=(1, 50, 6)).astype(np.float32)]
    fp16 = [reference[0].astype(np.float16).astype(np.float32)]
    assert ov.outputs_agree(fp16, reference)[0]
    wrong = [reference[0] + 0.5]
    assert not ov.outputs_agree(wrong, reference)[0]
    assert not ov.outputs_agree([np.full((1, 50, 6), np.nan)], reference)[0]
    assert not ov.outputs_agree([reference[0][:, :10]], reference)[0]
    assert not ov.outputs_agree([], reference)[0]


def test_install_keeps_only_what_runs_models_and_records_hashes(
    program_data, monkeypatch
):
    data = _wheel()
    monkeypatch.setattr(ov, "SHA256", hashlib.sha256(data).hexdigest())
    folder = ov.install(lambda: data)
    names = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
    assert names == {
        "MANIFEST.json",
        "openvino/__init__.py",
        "openvino/LICENSE",
        "openvino/libs/openvino.dll",
        "openvino/libs/openvino_intel_gpu_plugin.dll",
    }
    assert ov.verify(folder) is None
    (folder / "openvino" / "__init__.py").write_text("changed", encoding="utf-8")
    assert "changed since it was installed" in ov.verify(folder)


def test_a_wheel_with_the_wrong_hash_is_refused(program_data):
    with pytest.raises(ValueError, match="SHA-256"):
        ov.install(lambda: b"not the wheel")
    assert not ov.addon_dir().exists()


class _Session:
    def __init__(self, outputs, fail=False):
        self.outputs = outputs
        self.fail = fail
        self.calls = 0

    def get_inputs(self):
        return []

    def get_outputs(self):
        return []

    def get_modelmeta(self):
        return None

    def get_providers(self):
        return ["DmlExecutionProvider", "CPUExecutionProvider"]

    def run(self, names, feed, *args):
        self.calls += 1
        if self.fail:
            raise RuntimeError("device lost")
        return self.outputs


class _Primary(_Session):
    device_name = "Intel GPU"


def test_a_failure_during_a_game_repeats_the_call_on_the_default_runtime(
    monkeypatch,
):
    good = [np.ones((2, 2), np.float32)]
    fallback = _Session(good)
    session = ov.FallbackSession(_Primary(good, fail=True), lambda: fallback)
    assert session.run(None, {"x": 1}) == good
    assert fallback.calls == 1
    assert "device lost" in session.fallback_reason
    session.run(None, {"x": 1})
    assert fallback.calls == 2
    monkeypatch.setattr(
        "video_grouper.inference.ball_detector.execution_status",
        lambda s, gpu, placement=None: {"runtime": {"name": "onnxruntime"}},
    )
    report = session.execution(True)
    assert report["runtime"]["fallback_reason"] == session.fallback_reason


def test_a_spot_check_outside_the_tolerance_switches_for_the_rest_of_the_game():
    reference = [np.ones((4, 4), np.float32)]
    primary = _Primary([np.full((4, 4), 3.0, np.float32)])
    fallback = _Session(reference)
    session = ov.FallbackSession(primary, lambda: fallback)
    assert session.run(None, {}) == reference  # the first call is checked
    assert "spot check" in session.fallback_reason
    session.run(None, {})
    assert primary.calls == 1


def test_matching_spot_checks_keep_openvino(monkeypatch):
    monkeypatch.setattr(ov, "SPOT_CHECK_EVERY", 3)
    outputs = [np.ones((4, 4), np.float32)]
    primary = _Primary(outputs)
    fallback = _Session(outputs)
    session = ov.FallbackSession(primary, lambda: fallback)
    for _ in range(7):
        session.run(None, {})
    assert primary.calls == 7
    assert fallback.calls == 3  # calls 1, 3 and 6
    report = session.execution(True)
    assert report["runtime"]["name"] == "openvino"
    assert report["runtime"]["device"] == "Intel GPU"
    assert report["runtime"]["fallback_reason"] is None


def test_preparation_waits_while_a_game_is_processing(program_data, monkeypatch):
    adapter = {"name": "Intel", "driver_version": "1.2", "vendor_id": 0x8086}
    monkeypatch.setattr(ov.sys, "platform", "win32")
    monkeypatch.setattr(ov, "nvidia_first", lambda: False)
    monkeypatch.setattr(ov, "intel_gpu", lambda: adapter)
    waits = []

    def wait(seconds):
        waits.append(seconds)
        return True  # the service is stopping

    with model_runtime.game_in_progress():
        assert ov.prepare(busy=model_runtime.busy, wait=wait) == "stopped"
    assert waits == [30]
    assert not ov.addon_dir().exists()


def test_a_qualified_runtime_is_used_and_recorded_per_driver(program_data, monkeypatch):
    data = _wheel()
    monkeypatch.setattr(ov, "SHA256", hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(ov, "download", lambda busy=None: data)
    adapter = {"name": "Intel", "driver_version": "1.2", "vendor_id": 0x8086}
    monkeypatch.setattr(ov.sys, "platform", "win32")
    monkeypatch.setattr(ov, "nvidia_first", lambda: False)
    monkeypatch.setattr(ov, "intel_gpu", lambda: adapter)
    monkeypatch.setattr(
        ov, "run_qualification", lambda busy: {"ok": True, "openvino_ms": 1}
    )
    assert ov.prepare(busy=lambda: False, wait=lambda s: False) == "qualified"
    assert ov.usable_here()[0]
    monkeypatch.setattr(ov, "intel_gpu", lambda: {**adapter, "driver_version": "1.3"})
    assert ov.usable_here() == (False, "not qualified for this graphics driver")


def test_a_slower_runtime_is_not_retried_but_a_failed_one_is(program_data, monkeypatch):
    data = _wheel()
    monkeypatch.setattr(ov, "SHA256", hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(ov, "download", lambda busy=None: data)
    adapter = {"name": "Intel", "driver_version": "1.2", "vendor_id": 0x8086}
    monkeypatch.setattr(ov.sys, "platform", "win32")
    monkeypatch.setattr(ov, "nvidia_first", lambda: False)
    monkeypatch.setattr(ov, "intel_gpu", lambda: adapter)
    results = iter(
        [
            {"ok": False, "error": "RuntimeError: driver crashed"},
            {"ok": False, "error": "ValueError: not faster: 10 ms against 9 ms"},
        ]
    )
    monkeypatch.setattr(ov, "run_qualification", lambda busy: next(results))
    assert "driver crashed" in ov.prepare(busy=lambda: False, wait=lambda s: False)
    assert "qualified" not in ov.read_state()
    outcome = ov.prepare(busy=lambda: False, wait=lambda s: False)
    assert "not faster" in outcome
    assert ov.prepare(busy=lambda: False, wait=lambda s: False).startswith("not used")
    assert not ov.usable_here()[0]


def test_nvidia_keeps_first_place(monkeypatch):
    monkeypatch.setattr(ov.sys, "platform", "win32")
    monkeypatch.setattr(ov, "nvidia_first", lambda: True)
    assert ov.usable_here() == (False, "an NVIDIA card is used first")


def test_turned_off_in_the_settings():
    runtime = ov.OpenVinoRuntime()
    runtime.enabled = False
    assert not runtime.available()
    assert runtime.reason == "turned off in the settings"


def test_a_model_that_will_not_load_opens_on_the_default_runtime(monkeypatch):
    fallback = _Session([np.zeros(1)])
    monkeypatch.setattr(
        ov, "open_openvino", lambda model: (_ for _ in ()).throw(RuntimeError("bad op"))
    )
    monkeypatch.setattr(
        model_runtime.OnnxRuntime, "open", lambda self, model, **kw: fallback
    )
    session = ov.OpenVinoRuntime().open(b"model")
    assert "bad op" in session.fallback_reason
    assert session.run(None, {}) == fallback.outputs


def test_the_download_stops_when_a_game_starts(monkeypatch):
    class Response:
        def __init__(self):
            self.chunks = [b"a" * 10, b"b" * 10]

        def read(self, _size):
            return self.chunks.pop(0) if self.chunks else b""

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(ov.urllib.request, "urlopen", lambda *a, **k: Response())
    with pytest.raises(ov.Interrupted):
        ov.download(busy=lambda: True)
    assert ov.download(busy=lambda: False) == b"a" * 10 + b"b" * 10


def test_telemetry_is_never_imported(tmp_path):
    finder = ov._AddonFinder(tmp_path)
    with pytest.raises(ModuleNotFoundError):
        finder.find_spec("openvino_telemetry", None)
    assert finder.find_spec("numpy", None) is None


@pytest.mark.asyncio
async def test_the_pipeline_marks_a_game_in_progress(monkeypatch, tmp_path):
    from video_grouper.pipeline import runner as runner_module
    from video_grouper.pipeline.base import StepContext

    seen = []

    async def fake_run(self, input_path, output_path, ctx):
        seen.append(model_runtime.busy())
        return "done"

    monkeypatch.setattr(runner_module.PipelineRunner, "_run", fake_run)
    pipeline = runner_module.PipelineRunner([])
    ctx = StepContext(group_dir=tmp_path, team_name=None, storage_path=tmp_path)
    assert await pipeline.run("in", "out", ctx) == "done"
    assert seen == [True]
    assert not model_runtime.busy()


def test_the_qualification_result_is_read_from_its_file(monkeypatch):
    import sys

    def command(out):
        code = f"open({out!r}, 'w').write({json.dumps(json.dumps({'ok': True}))})"
        return [sys.executable, "-c", code]

    monkeypatch.setattr(ov, "_qualify_command", command)
    assert ov.run_qualification(lambda: False) == {"ok": True}


def test_only_ball_models_and_gpu_runs_open_on_openvino(monkeypatch):
    opened = []
    monkeypatch.setattr(
        ov, "open_openvino", lambda model: opened.append(model) or _Primary([])
    )
    default = _Session([])
    monkeypatch.setattr(
        model_runtime.OnnxRuntime, "open", lambda self, model, **kw: default
    )
    runtime = ov.OpenVinoRuntime()
    assert runtime.open(b"person", role="person") is default
    assert runtime.open(b"ball", use_gpu=False) is default
    assert isinstance(runtime.open(b"ball"), ov.FallbackSession)
    assert isinstance(runtime.open(b"near", role="near"), ov.FallbackSession)
    assert opened == [b"ball", b"near"]


def test_sessions_from_the_add_on_report_themselves(monkeypatch):
    session = ov.FallbackSession(_Primary([]), lambda: _Session([]))
    assert model_runtime.measure_placement(session) is None
    assert model_runtime.device_identity(session, None) is None
    from video_grouper.inference.ball_detector import runs_on_gpu

    assert runs_on_gpu(session)


def test_box_query_outputs_compare_as_candidates():
    rng = np.random.default_rng(1)
    boxes = rng.uniform(0.1, 0.9, size=(1, 300, 4)).astype(np.float32)
    logits = np.full((1, 300, 2), -8.0, np.float32)
    logits[0, :3, 0] = [2.0, 0.5, -1.0]  # three candidates above the floor
    order = rng.permutation(300)
    shuffled = [boxes[:, order], logits[:, order]]
    # Same candidates in another query order agree.
    assert ov.outputs_agree(shuffled, [boxes, logits], 560)[0]
    moved = boxes.copy()
    moved[0, 0, 0] += 3 / 560  # the best candidate moves 3 px
    ok, note = ov.outputs_agree([moved, logits], [boxes, logits], 560)
    assert not ok and "1 lost" in note


def test_a_success_clears_the_last_failure(program_data, monkeypatch):
    data = _wheel()
    monkeypatch.setattr(ov, "SHA256", hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(ov, "download", lambda busy=None: data)
    adapter = {"name": "Intel", "driver_version": "1.2", "vendor_id": 0x8086}
    monkeypatch.setattr(ov.sys, "platform", "win32")
    monkeypatch.setattr(ov, "nvidia_first", lambda: False)
    monkeypatch.setattr(ov, "intel_gpu", lambda: adapter)
    results = iter([{"ok": False, "error": "RuntimeError: x"}, {"ok": True}])
    monkeypatch.setattr(ov, "run_qualification", lambda busy: next(results))
    ov.prepare(busy=lambda: False, wait=lambda s: False)
    assert ov.read_state()["last_failure"]
    assert ov.prepare(busy=lambda: False, wait=lambda s: False) == "qualified"
    assert not ov.read_state()["last_failure"]


def test_spot_checks_compare_what_the_detector_decodes():
    # Raw rows differ (a junk row moved), but the decoded candidates agree.
    reference = [np.array([[1.0, 2.0, 0.9], [7.0, 7.0, 0.01]])]
    shifted = [np.array([[1.0, 2.0, 0.9], [9.0, 9.0, 0.01]])]
    primary = _Primary(shifted)
    session = ov.FallbackSession(primary, lambda: _Session(reference))
    session.parity_decoder = lambda out: [
        (x, y, s, 0.0) for x, y, s in out[0] if s >= 0.05
    ]
    assert session.run(None, {}) is shifted
    assert session.fallback_reason is None
