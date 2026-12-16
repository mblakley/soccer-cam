from dataclasses import replace
from hashlib import sha256

import pytest

from video_grouper.inference import box_query_checkpoint
from video_grouper.inference.ball_detector import DetectorFrame
from video_grouper.inference.box_query_checkpoint import BoxQueryCheckpoint


@pytest.mark.parametrize(
    "invalidated", ["source", "runtime", "placement", "corrupt", "clock"]
)
def test_checkpoint_rejects_unbound_or_corrupt_rows(tmp_path, monkeypatch, invalidated):
    monkeypatch.setattr(box_query_checkpoint, "BLOCK_SAMPLES", 2)
    state = {"provider": "cuda"}
    placement = {"measured": "cuda"}
    identity = {"source": "native-capture-a"}
    frames = [
        DetectorFrame(None, index, index / 20, pts=index * 500, time_base=(1, 10000))
        for index in range(1, 13, 3)
    ]
    calls = []

    def infer(frame):
        calls.append(frame.index)
        return [] if frame.index == 4 else [(10.0, 12.0, 0.8, 3.0)]

    def checkpoint():
        return BoxQueryCheckpoint(
            tmp_path, identity, 3, 1, lambda: state.copy(), lambda: None, placement.copy
        )

    original = checkpoint()
    original_rows = [original.detect(frame, infer) for frame in frames]
    assert len(list(tmp_path.glob("*/*.json"))) == 2
    calls.clear()
    matching = checkpoint()
    assert [matching.detect(frame, infer) for frame in frames] == original_rows
    assert calls == [1]
    assert matching.replayed == 3
    calls.clear()

    if invalidated == "source":
        identity = {"source": "native-capture-b"}
    elif invalidated == "runtime":
        state["provider"] = "cpu"
    elif invalidated == "placement":
        placement["measured"] = "cpu"
    elif invalidated == "corrupt":
        next(tmp_path.glob("*/0000000001.json")).write_text("{interrupted")
    else:
        frames[1] = replace(frames[1], pts=2100)

    retried = checkpoint()
    assert [retried.detect(frame, infer) for frame in frames] == original_rows
    assert calls == [1, 4, 7, 10]
    assert retried.replayed == 0


def test_source_drift_cannot_publish_a_checkpoint_block(tmp_path, monkeypatch):
    monkeypatch.setattr(box_query_checkpoint, "BLOCK_SAMPLES", 2)
    source = "original"

    def verify_source():
        if source != "original":
            raise RuntimeError("source changed")

    def checkpoint():
        return BoxQueryCheckpoint(
            tmp_path, {"source": "original"}, 1, 0, dict, verify_source, dict
        )

    first = DetectorFrame(None, 0, 0.0, pts=0, time_base=(1, 20))
    second = DetectorFrame(None, 1, 0.05, pts=1, time_base=(1, 20))
    interrupted = checkpoint()
    interrupted.detect(first, lambda _: [])
    source = "replacement"
    with pytest.raises(RuntimeError, match="source changed"):
        interrupted.detect(second, lambda _: [(5.0, 5.0, 0.9, 2.0)])
    assert not list(tmp_path.glob("*/*"))

    source = "original"
    retry = checkpoint()
    assert retry.detect(first, lambda _: []) == []
    assert retry.detect(second, lambda _: [(2.0, 2.0, 0.8, 1.0)]) == [
        (2.0, 2.0, 0.8, 1.0)
    ]
    assert retry.replayed == 0


@pytest.mark.asyncio
async def test_checkpoint_model_load_and_provenance_use_the_same_bytes(
    tmp_path, monkeypatch
):
    from video_grouper.pipeline.base import StepContext
    from video_grouper.pipeline.steps import ball_detect

    path = tmp_path / "ball.onnx"
    payload = b"pinned ONNX model"
    path.write_bytes(payload)
    session = object()
    inputs = []

    def load_model(model, *_args, **_kwargs):
        inputs.append(model)
        path.write_bytes(b"new model on disk after session opened")
        return session

    monkeypatch.setattr(ball_detect, "create_session", load_model)
    monkeypatch.setattr(ball_detect, "embedded_selector", lambda _: None)
    cfg = ball_detect.BallDetectStepConfig(
        device="cpu", model_path=str(path), resume_box_query=True
    )
    opened, model = await ball_detect.BallDetectStep(cfg)._open_model(
        StepContext(tmp_path, None, tmp_path)
    )
    assert opened is session
    assert inputs == [payload]
    assert model["sha256"] == sha256(payload).hexdigest()
