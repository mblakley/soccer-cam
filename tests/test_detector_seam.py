"""Per-recording detector contract and compatibility with candidates/2 artifacts."""

import json
from types import SimpleNamespace

import av
import numpy as np
import pytest

from video_grouper.pipeline.steps.ball_detect import (
    BallDetectStepConfig,
    _run_detection_with_session,
)


@pytest.fixture
def mock_ffmpeg():
    """Use the real PyAV decoder for the lossless reference clip."""


class TensorSession:
    def __init__(self, input_shape, output_shape):
        self.input = SimpleNamespace(
            name="pixels", shape=input_shape, type="tensor(float)"
        )
        self.output = SimpleNamespace(
            name="result", shape=output_shape, type="tensor(float)"
        )

    def get_inputs(self):
        return [self.input]

    def get_outputs(self):
        return [self.output]


class TemporalSession(TensorSession):
    """Every plane affects scores, including history between sampled frames."""

    def __init__(self):
        super().__init__([1, 4, "h", "w"], [1, 1, "h", "w"])

    def run(self, names, feed):
        a, b, c, geo = feed["pixels"][0]
        return [(0.2 * a + 0.3 * b + 0.45 * c + 0.05 * geo)[None, None]]


def test_heatmap_artifact_matches_before_refactor(tmp_path):
    path = tmp_path / "fixture.mkv"
    polygon = (
        np.array(
            [
                [20, 200],
                [100, 202],
                [192, 203],
                [284, 202],
                [364, 200],
                [320, 60],
                [256, 59],
                [192, 58],
                [128, 59],
                [64, 60],
            ],
            float,
        )
        * 5
    )
    with av.open(str(path), "w") as container:
        stream = container.add_stream("ffv1", rate=20)
        stream.width, stream.height, stream.pix_fmt = 1920, 1200, "bgr0"
        for i in range(7):
            bgr = np.zeros((1200, 1920, 3), np.uint8)
            if i < 4:
                x = 396 + 60 * i
                bgr[600:604, x : x + 4] = [120, 200, 255]
            for packet in stream.encode(
                av.VideoFrame.from_ndarray(bgr, format="bgr24")
            ):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)

    out = tmp_path / "detections.json"
    cfg = BallDetectStepConfig(
        detect_frame_interval=2,
        detect_tile_w=64,
        detect_overlap=8,
        detect_target_width=480,
        detect_far_margin=8,
        detect_top_k=3,
    )
    _run_detection_with_session(str(path), str(out), TemporalSession(), polygon, cfg)
    # Golden artifact from the video loop at 5e2840f, before extracting the adapters.
    assert json.loads(out.read_text()) == {
        "schema": "candidates/2",
        "stride": 2,
        "src_w": 1920,
        "src_h": 1200,
        "fps": 20.0,
        "n_frames": 7,
        "frames": {
            "0": [[396.0, 602.0, 0.5563, 4.5]],
            "2": [
                [516.0, 602.0, 0.2641, 4.5],
                [456.0, 602.0, 0.1765, 555.2],
                [396.0, 602.0, 0.118, 555.2],
            ],
            "4": [[576.0, 602.0, 0.1765, 555.2], [516.0, 602.0, 0.118, 555.2]],
            "6": [],
        },
    }
