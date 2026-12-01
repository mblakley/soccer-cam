"""Per-recording detector contract and compatibility with candidates/2 artifacts."""

import json
from types import SimpleNamespace

import av
import numpy as np
import pytest

from video_grouper.inference.ball_detector import (
    DetectorConfig,
    DetectorFrame,
    HeatmapDetector,
    create_detector,
)
from video_grouper.inference.yolo_detector import YoloBoxDetector
from video_grouper.pipeline.steps.ball_detect import (
    BallDetectStepConfig,
    _run_detection_with_session,
)

FIELD = np.array(
    [
        [100, 1000],
        [500, 1010],
        [960, 1015],
        [1420, 1010],
        [1820, 1000],
        [1600, 300],
        [1280, 295],
        [960, 290],
        [640, 295],
        [320, 300],
    ],
    float,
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

    def get_modelmeta(self):
        return SimpleNamespace(custom_metadata_map=getattr(self, "meta", {}))

    def get_inputs(self):
        return [self.input]

    def get_outputs(self):
        return [self.output]


class TemporalSession(TensorSession):
    """Every plane affects scores, including history between sampled frames."""

    def __init__(self, out_ch=1):
        super().__init__([1, 4, "h", "w"], [1, out_ch, "h", "w"])
        self.output.name = "heatmap"

    def run(self, names, feed):
        a, b, c, geo = feed["pixels"][0]
        ball = 0.2 * a + 0.3 * b + 0.45 * c + 0.05 * geo
        if self.output.shape[1] == 2:
            # A brighter person plane must have no effect on the ball peaks.
            return [np.stack([ball, np.ones_like(ball)])[None]]
        return [ball[None, None]]


@pytest.fixture
def fixture_video(tmp_path):
    path = tmp_path / "fixture.mkv"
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

    return path


@pytest.mark.parametrize("out_ch", [1, 2])
@pytest.mark.parametrize("family", [None, "heatmap"])
def test_heatmap_artifact_matches_before_refactor(
    tmp_path, fixture_video, out_ch, family
):
    out = tmp_path / "detections.json"
    cfg = BallDetectStepConfig(
        detect_frame_interval=2,
        detect_tile_w=64,
        detect_overlap=8,
        detect_target_width=480,
        detect_far_margin=8,
        detect_top_k=3,
        detector_family=family,
    )
    _run_detection_with_session(
        str(fixture_video), str(out), TemporalSession(out_ch), FIELD, cfg
    )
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


@pytest.mark.parametrize("channels", [3, 4])
def test_heatmap_dispatch(channels):
    cfg = DetectorConfig(FIELD, 1920, 1200, target_width=480)
    session = TemporalSession()
    session.input.shape[1] = channels
    assert isinstance(create_detector(session, cfg), HeatmapDetector)


@pytest.mark.parametrize(
    ("src", "dst"),
    [
        ([1, 4, 80, 80], [1, "n", 6]),
        ([1, 3, 80, 80], [1, 84, 8400]),
        ([1, 3, 80, 80], [2, 100, 6]),
        ([1, 80, 80, 3], [100, 6]),
    ],
)
def test_unrecognized_signature_names_both_families(src, dst):
    cfg = DetectorConfig(np.ones((10, 2)), 128, 100)
    with pytest.raises(ValueError, match="heatmap.*YOLO.*Got inputs"):
        create_detector(TensorSession(src, dst), cfg)


class BoxSession(TensorSession):
    def __init__(self, tile_size, outputs, batched=True):
        shape = ["boxes", 6]
        super().__init__(
            [1, 3, tile_size, tile_size], [1, *shape] if batched else shape
        )
        self.meta = {
            "task": "detect",
            "names": "{0: 'football'}",
            "imgsz": "[80, 80]",
            "args": "{'nms': True}",
        }
        self.outputs = iter(outputs)
        self.batched = batched

    def run(self, names, feed):
        tile = feed[self.input.name]
        assert list(tile.shape) == self.input.shape
        assert tile.dtype == np.float32
        # BGR [0, 0, 255] became unit-scaled RGB.
        np.testing.assert_equal(tile[0, :, 0, 0], [1.0, 0.0, 0.0])
        rows = np.asarray(next(self.outputs), np.float32).reshape(-1, 6)
        return [rows[None] if self.batched else rows]


def _red_frame(width, height):
    bgr = np.zeros((height, width, 3), np.uint8)
    bgr[:, :, 2] = 255
    return bgr


@pytest.mark.parametrize("batched", [False, True])
def test_boxes_tile_offsets_confidence_nms_and_field_filter(batched):
    # Edge-anchored origins: x=[0,48], y=[0,20]. Two overlap boxes are the same ball.
    outputs = [
        [[55, 32, 65, 40, 0.75, 0], [69, 32, 75, 40, 0.65, 0]],
        [[7, 32, 17, 40, 0.88, 0], [76, 20, 80, 24, 0.99, 0]],
        [],
        [[0, 50, 6, 56, 0.5, 0], [10, 10, 14, 14, 0.01, 0]],
    ]
    session = BoxSession(80, outputs, batched)
    polygon = np.array([[0, 0], [70, 0], [70, 100], [0, 100]], float)
    detector = create_detector(session, DetectorConfig(polygon, 128, 100, stride=2))
    assert isinstance(detector, YoloBoxDetector)
    frame = _red_frame(128, 100)
    result = detector.detect(DetectorFrame(frame, 0, 0.0))
    # x=72 remains within the historical 50 px margin, x=126 is removed.
    np.testing.assert_allclose(
        result,
        [
            [60, 36, 0.88, 9],
            [72, 36, 0.65, 7],
            [51, 73, 0.5, 6],
        ],
    )
    assert detector.detect(DetectorFrame(frame, 1, 0.05)) == []
    detector.close()


def test_yolo_maps_resized_panorama_back_to_source():
    # 7 columns x 4 rows after resizing to the original 4096 x 1800 training pano.
    # Make one detection on the second tile, whose work-frame x origin is 576.
    from itertools import chain, repeat

    session = BoxSession(640, chain([[], [[20, 10, 28, 18, 0.75, 0]]], repeat([])))
    polygon = np.array([[0, 0], [6144, 0], [6144, 900], [0, 900]], float)
    detector = create_detector(session, DetectorConfig(polygon, 6144, 900))
    assert detector.detect(DetectorFrame(_red_frame(6144, 900), 0, 0.0)) == [
        (900.0, 7.0, 0.75, 8.0),
    ]
    detector.close()


def test_boxes_in_padding_are_excluded():
    session = BoxSession(80, [[[50, 50, 70, 70, 0.9, 0], [4, 4, 8, 8, 0.5, 0]]])
    polygon = np.array([[0, 0], [40, 0], [40, 40], [0, 40]], float)
    detector = create_detector(session, DetectorConfig(polygon, 40, 40))
    assert detector.detect(DetectorFrame(_red_frame(40, 40), 0, 0.0)) == [
        (6.0, 6.0, 0.5, 4.0)
    ]
    detector.close()


@pytest.mark.parametrize("fail", [False, True])
def test_video_feeds_source_frames_and_closes(fixture_video, monkeypatch, fail):
    from unittest.mock import Mock

    from video_grouper.inference import ball_detector

    received = []

    def detect(frame):
        received.append((frame.index, frame.timestamp, frame.bgr.shape))
        if fail:
            raise ValueError("inference failure")
        return []

    detector = Mock(detect=detect)
    monkeypatch.setattr(ball_detector, "create_detector", lambda *args: detector)
    if fail:
        with pytest.raises(ValueError, match="inference failure"):
            ball_detector.detect_video_candidates(
                fixture_video, object(), FIELD, stride=3
            )
    else:
        rows, _ = ball_detector.detect_video_candidates(
            fixture_video, object(), FIELD, stride=3
        )
        assert rows == {0: [], 3: [], 6: []}
        assert received == [(i, i / 20, (1200, 1920, 3)) for i in range(7)]
    detector.close.assert_called_once_with()


@pytest.mark.asyncio
@pytest.mark.parametrize("licensed", [False, True])
async def test_box_session_through_detect_and_select(
    tmp_path, fixture_video, monkeypatch, licensed
):
    from video_grouper.pipeline.base import StepContext
    from video_grouper.pipeline.manifest import PipelineManifest
    from video_grouper.pipeline.steps import ball_detect, ball_select

    class RecordingSession(TensorSession):
        def get_modelmeta(self):
            return SimpleNamespace(
                custom_metadata_map={
                    "task": "detect",
                    "names": "{0: 'ball'}",
                    "args": '{"nms": true}',
                }
            )

        def run(self, names, feed):
            # The same tile-local box on every tile. Only in-field boxes can win.
            return [np.array([[[416, 616, 424, 624, 0.75, 0]]], np.float32)]

    session = RecordingSession([1, 3, 640, 640], [1, 1, 6])
    cfg = {"model_path": "fixture.onnx"}
    if licensed:
        cfg = {"model_key": "fixture"}
        monkeypatch.setattr(
            ball_detect,
            "acquire_licensed_model",
            lambda *args: SimpleNamespace(session=session, version="0.1.0"),
        )
    else:
        monkeypatch.setattr(ball_detect, "create_session", lambda *args: session)
        monkeypatch.setattr(ball_select, "_selector_from_model_file", lambda path: None)
    ctx = StepContext(group_dir=tmp_path, team_name=None, storage_path=tmp_path)
    manifest = PipelineManifest.load_or_init(
        tmp_path, str(fixture_video), str(tmp_path / "out.mp4")
    )
    poly_path = tmp_path / "field.json"
    poly_path.write_text(json.dumps({"polygon": FIELD.tolist()}))
    manifest.put("field_polygon_path", str(poly_path))

    assert await ball_detect.BallDetectStep(
        ball_detect.BallDetectStepConfig(**cfg)
    ).run(manifest, ctx)
    artifact = json.loads((tmp_path / "detections.json").read_text())
    assert artifact["schema"] == "candidates/2"
    assert list(artifact["frames"]) == ["0", "4"]
    assert artifact["frames"]["0"][0] == [420, 620, 0.75, 8]
    if licensed:
        assert artifact["model"]["has_selector"] is False
    assert await ball_select.BallSelectStep(ball_select.BallSelectStepConfig()).run(
        manifest, ctx
    )
    assert json.loads((tmp_path / "trajectory.json").read_text()) == [
        [420, 620]
    ] * 5 + [None, None]


def test_boxes_require_declared_format_and_class():
    session = BoxSession(80, [])
    session.meta = {"task": "detect", "names": "{0: 'ball'}", "args": "{'nms': False}"}
    with pytest.raises(ValueError, match="Set box_format"):
        create_detector(session, DetectorConfig(FIELD, 80, 80))
    session.meta = {}
    with pytest.raises(ValueError, match="Set ball_class"):
        create_detector(
            session, DetectorConfig(FIELD, 80, 80, box_format="xyxy_conf_cls")
        )


def test_raw_six_column_center_size_uses_final_confidence():
    session = BoxSession(80, [[[45, 30, 6, 8, 0.01, 0.75], [20, 20, 4, 4, 0.99, 0.01]]])
    session.meta = {}
    poly = np.array([[0, 0], [80, 0], [80, 80], [0, 80]], float)
    detector = create_detector(
        session, DetectorConfig(poly, 80, 80, box_format="cxcywh_aux_conf")
    )
    assert detector.detect(DetectorFrame(_red_frame(80, 80), 0, 0.0)) == [
        (45, 30, 0.75, 7)
    ]


@pytest.mark.parametrize(
    ("override", "label"), [(None, "sports ball"), (None, "ball"), (1, "football")]
)
def test_box_ball_class_is_filtered_before_nms(override, label, caplog):
    session = BoxSession(80, [[[10, 10, 20, 20, 0.99, 0], [10, 10, 20, 20, 0.75, 1]]])
    session.meta["names"] = str({0: "person", 1: label})
    poly = np.array([[0, 0], [80, 0], [80, 80], [0, 80]], float)
    with caplog.at_level("INFO"):
        detector = create_detector(
            session, DetectorConfig(poly, 80, 80, ball_class=override)
        )
    assert "family=YOLO format=xyxy_conf_cls ball_class=1" in caplog.text
    assert detector.detect(DetectorFrame(_red_frame(80, 80), 0, 0.0)) == [
        (15, 15, 0.75, 10)
    ]


@pytest.mark.parametrize(
    ("index", "timestamp", "reset"),
    [
        (100, 0.1, True),  # seek
        (2, 1.2, True),  # timestamp gap despite consecutive indices
        (2, 0.0, True),  # reversed timestamp
        (2, 0.8, False),  # ordinary variable cadence
    ],
)
def test_heatmap_history_and_stabilizer_at_discontinuity(
    index, timestamp, reset, monkeypatch
):
    from unittest.mock import Mock

    class StackSession(TemporalSession):
        def run(self, names, feed):
            self.stack = feed["pixels"][0]
            return [self.stack[2][None, None]]

    session = StackSession()
    detector = HeatmapDetector(
        session, DetectorConfig(FIELD, 1920, 1200, stabilize=True, target_width=96)
    )
    reset_anchor = Mock(wraps=detector.stabilizer.reset)
    monkeypatch.setattr(detector.stabilizer, "reset", reset_anchor)
    for i, t, value in [(0, 0.0, 50), (1, 0.05, 100), (index, timestamp, 200)]:
        detector.detect(DetectorFrame(np.full((1200, 1920, 3), value, np.uint8), i, t))
    assert reset_anchor.call_count == int(reset)
    levels = session.stack[:3].max(axis=(1, 2)) * 255
    np.testing.assert_allclose(levels, [200, 200, 200] if reset else [50, 100, 200])


def test_bottom_touching_heatmap_uses_clipped_band_transform():
    # A 79-row crop at half width rounds to 40 rows. Check the actual
    # vertical scale rather than the nominal 0.5 used horizontally.
    field = FIELD.copy()
    field[:, 0] /= 10
    field[:5, 1] = 100
    field[5:, 1] = 42
    session = TemporalSession()
    session.input.shape[1] = 3

    def fixed_peak(names, feed):
        heatmap = np.zeros_like(feed["pixels"][:, :1])
        heatmap[0, 0, 39, 48] = 1.0
        return [heatmap]

    session.run = fixed_peak
    detector = HeatmapDetector(
        session, DetectorConfig(field, 192, 101, target_width=96, far_margin=0)
    )
    warp = detector.warp
    assert (warp.y_top, warp.y_bot, warp.shape) == (22, 100, (40, 96))
    assert warp.scale_y == 40 / 79
    src_y = 22 + 39 * 79 / 40
    np.testing.assert_allclose(warp.points([[96, src_y]]), [[48, 39]])
    assert detector.mask[39, 48]
    rows = detector.detect(DetectorFrame(_red_frame(192, 101), 0, 0.0))
    assert rows[0][:3] == (96, round(src_y, 1), 1.0)


@pytest.mark.asyncio
async def test_community_detector_through_ball_detect_step(
    tmp_path, fixture_video, monkeypatch
):
    from video_grouper.pipeline.base import StepContext
    from video_grouper.pipeline.manifest import PipelineManifest
    from video_grouper.pipeline.steps import ball_detect
    from video_grouper.plugins.community_loader import CommunityPluginLoader

    plugins = tmp_path / "plugins" / "community"
    package = plugins / "fixture_detector"
    package.mkdir(parents=True)
    init = package / "__init__.py"
    init.write_text(
        """\
from video_grouper.inference.detector_registry import register_detector


class FixtureDetector:
    def __init__(self, session, config):
        self.config = config
        self.frames = 0

    def detect(self, frame):
        self.frames += 1
        if not self.config.sampled(frame.index):
            return []
        x = float(self.config.detector_options["center_x"])
        return [(x, 600.0, 0.75, float(self.frames))]

    def close(self):
        assert self.frames == 7


def matches(session):
    return session.get_outputs()[0].name == "fixture_output"


register_detector("fixture_detector", FixtureDetector, matches)
""",
        encoding="utf-8",
    )
    cfg = BallDetectStepConfig(
        model_path=str(tmp_path / "fixture.onnx"),
        detector_family="fixture_detector",
        detector_options='{"center_x": 420}',
        detect_frame_interval=2,
    )
    session = TensorSession([1, 3, 640, 640], [1, 10, 7])
    model_path = str(tmp_path / "fixture.onnx")
    reopened = []

    def open_model(path, use_gpu):
        reopened.append(str(path))
        return session

    monkeypatch.setattr(ball_detect, "create_session", open_model)
    ctx = StepContext(group_dir=tmp_path, team_name=None, storage_path=tmp_path)
    manifest = PipelineManifest.load_or_init(
        tmp_path, str(fixture_video), str(tmp_path / "out.mp4")
    )
    polygon_path = tmp_path / "field.json"
    polygon_path.write_text(json.dumps({"polygon": FIELD.tolist()}), encoding="utf-8")
    manifest.put("field_polygon_path", str(polygon_path))
    step = ball_detect.BallDetectStep(cfg)

    with pytest.raises(
        ValueError, match="Unknown ball detector family 'fixture_detector'"
    ):
        await step.run(manifest, ctx)
    loader = CommunityPluginLoader(plugins)
    try:
        loader.load_plugins()
        with pytest.raises(ValueError, match="fixture_detector.*incompatible"):
            await step.run(manifest, ctx)
        session.output.name = "fixture_output"
        with pytest.raises(ValueError, match="Unsupported ball detector"):
            create_detector(session, DetectorConfig(FIELD, 1920, 1200))
        assert await step.run(manifest, ctx)
        assert reopened == [model_path] * 3
        artifact = json.loads((tmp_path / "detections.json").read_text())
        assert artifact["schema"] == "candidates/2"
        assert artifact["model"]["source"] == "path"
        assert artifact["frames"] == {
            str(i): [[420.0, 600.0, 0.75, i + 1.0]] for i in (0, 2, 4, 6)
        }
    finally:
        init.unlink()
        loader.load_plugins()


@pytest.mark.parametrize("options", ['{"bad":', "[]", "null"])
def test_bad_detector_options_fail_validation(options):
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="detector_options"):
        BallDetectStepConfig(detector_options=options)


@pytest.mark.asyncio
async def test_missing_model_path_error(tmp_path, monkeypatch):
    from video_grouper.pipeline.base import StepContext
    from video_grouper.pipeline.steps import ball_detect

    def missing(*args):
        raise FileNotFoundError("missing")

    monkeypatch.setattr(ball_detect, "create_session", missing)
    cfg = BallDetectStepConfig(model_path=str(tmp_path / "missing.onnx"))
    ctx = StepContext(group_dir=tmp_path, team_name=None, storage_path=tmp_path)
    with pytest.raises(
        RuntimeError, match="could not open local ONNX model_path .*missing.onnx"
    ):
        await ball_detect.BallDetectStep(cfg)._open_model(ctx)
