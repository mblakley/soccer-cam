"""One synthetic camera stream drives calibration, motion and the Hare loop."""

from fractions import Fraction
from types import SimpleNamespace
from unittest.mock import Mock

import av
import numpy as np
import pytest

from training.data_prep import segment_decode
from training.experiments.hare import follow, single_decode
from video_grouper.utils.video_rotation import RotatedVideoError

TICK = Fraction(1, 1000)
FIELD = [
    [3, 45],
    [25, 51],
    [48, 54],
    [72, 51],
    [93, 45],
    [90, 25],
    [70, 20],
    [48, 18],
    [26, 20],
    [6, 25],
]


def make_stream(monkeypatch, n, **options):
    video, audio = SimpleNamespace(), SimpleNamespace()
    pts = [37 + 50 * i + 7 * (i // 5) for i in range(n)]
    packets, pictures, sounds = [], [], []
    texture = np.random.default_rng(5).integers(16, 235, (60, 96), dtype=np.uint8)
    for i, stamp in enumerate(pts):
        yuv = np.full((90, 96), 128, np.uint8)
        yuv[:60] = np.roll(texture, i % 3, axis=1)
        native = av.VideoFrame.from_ndarray(yuv, format="yuv420p")
        native.pts, native.time_base = stamp, TICK
        # Observe conversions without mocking out the real native luma plane.
        frame = SimpleNamespace(
            pts=stamp,
            time_base=TICK,
            width=native.width,
            height=native.height,
            planes=native.planes,
            format=native.format,
            to_ndarray=Mock(wraps=native.to_ndarray),
        )
        pictures.append(frame)
        if i % 7 == 0:
            sounds.append(SimpleNamespace(stream=audio, dts=i))
            packets.append(sounds[-1])
        packets.append(
            SimpleNamespace(
                stream=video,
                size=1,
                is_discard=False,
                decode=Mock(return_value=[frame]),
            )
        )
    tail = SimpleNamespace(stream=audio, dts=n)
    packets.extend([tail, SimpleNamespace(stream=audio, dts=None)])
    container = SimpleNamespace(
        streams=SimpleNamespace(video=[video], audio=[audio]),
        demux=Mock(return_value=iter(packets)),
    )
    session = SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])
    provider = Mock(return_value=session)
    infer = Mock(return_value=(np.asarray(FIELD, dtype=np.float32), np.ones(10)))
    monkeypatch.setattr(single_decode, "create_field_session", provider)
    monkeypatch.setattr(single_decode, "_infer_keypoints", infer)
    decoder = single_decode.SingleDecode(
        container, "synthetic", pts, TICK, "a" * 64, "field.onnx", **options
    )
    return SimpleNamespace(
        decoder=decoder,
        container=container,
        pts=pts,
        pictures=pictures,
        packets=packets,
        sounds=sounds,
        tail=tail,
        provider=provider,
        infer=infer,
    )


def test_rotated_picture_is_rejected_before_calibration(monkeypatch):
    case = make_stream(monkeypatch, 5)
    case.pictures[0].rotation = 180
    with pytest.raises(RotatedVideoError):
        next(iter(case.decoder))
    case.provider.assert_not_called()
    case.pictures[0].to_ndarray.assert_not_called()


@pytest.mark.parametrize("step", [0, -1, 1.5, True])
def test_invalid_bgr_step(monkeypatch, step):
    with pytest.raises(ValueError, match="bgr_step"):
        make_stream(monkeypatch, 1, bgr_step=step)


@pytest.mark.parametrize(
    "n, options",
    [
        (5, {}),
        (71, {}),
        (5, {"bgr_step": 3}),
        (71, {"bgr_step": 10}),
        (72, {"bgr_step": 40}),
    ],
)
def test_single_decode_preserves_clock_images_and_audio(monkeypatch, n, options):
    case = make_stream(monkeypatch, n, **options)
    sampled = set(range(0, n, options.get("bgr_step", 1)))
    decoder = case.decoder
    sequence = iter(decoder)
    marker, field = next(sequence)
    assert marker == -1 and field["polygon"] == FIELD
    case.provider.assert_called_once_with("field.onnx", False)
    assert case.infer.call_count == min(12, n)
    assert sum(f.to_ndarray.call_count for f in case.pictures) == min(12, n)
    received = []
    for i, item in sequence:
        assert i == len(received)
        received.append(item)
    assert len(received) == n
    with pytest.raises(RuntimeError, match="only be consumed once"):
        next(iter(decoder))
    case.container.demux.assert_called_once()
    for packet in case.packets:
        if hasattr(packet, "decode"):
            packet.decode.assert_called_once_with()
    calibration = np.linspace(0, min(n, 56) - 1, min(12, n), dtype=int).tolist()
    assert decoder.stats["field_indices"] == calibration
    converted = sampled.union(calibration)
    assert decoder.stats["bgr_conversions"] == len(converted)
    for call, i in zip(case.infer.call_args_list, calibration, strict=True):
        if i in sampled:
            assert call.args[0] is received[i].bgr
    assert [p for item in received for p in item.audio] == case.sounds
    assert decoder.audio_tail == [case.tail]
    assert decoder.stats["audio_packets"] == len(case.sounds) + 1
    assert decoder.motion.input_sha256 == "a" * 64
    assert Fraction(*decoder.motion.time_base) == TICK
    assert len(decoder.motion.frames) == n
    for i, item in enumerate(received):
        assert item.native is case.pictures[i]
        if i in converted:
            item.native.to_ndarray.assert_called_once_with(format="bgr24")
        else:
            item.native.to_ndarray.assert_not_called()
        if i in sampled:
            assert item.bgr.shape == (60, 96, 3)
        else:
            assert item.bgr is None
        assert decoder.motion.frames[i].pts == case.pts[i]
        np.testing.assert_allclose(
            item.affine, decoder.motion.frames[i].sampling_affine, rtol=0, atol=1e-12
        )
    for key in [
        "decoded_video_frames",
        "video_packets",
        "released_frames",
    ]:
        assert decoder.stats[key] == n
    if n > 56:
        assert decoder.stats["peak_pending_motion"] < n
    for key in [
        "startup_with_calibration_s",
        "motion_worker_s",
        "decode_worker_s",
        "bgr_worker_s",
    ]:
        assert np.isfinite(decoder.stats[key]) and decoder.stats[key] >= 0


@pytest.mark.parametrize("fault", ["pts", "time_base", "truncated"])
def test_invalid_native_clock_stops_before_calibration(monkeypatch, fault):
    case = make_stream(monkeypatch, 4)
    if fault == "pts":
        case.pictures[1].pts += 1
    elif fault == "time_base":
        case.pictures[1].time_base = Fraction(1, 90000)
    else:
        case.pts.append(250)
    with pytest.raises(ValueError, match="clock"):
        next(iter(case.decoder))
    case.provider.assert_not_called()
    assert case.decoder.stats["bgr_conversions"] == 0
    assert case.decoder.motion is None


@pytest.mark.parametrize("absent", [None, 3])
def test_shared_frame_source_and_step_order(tmp_path, monkeypatch, absent):
    def forbidden(*args, **kwargs):
        pytest.fail("shared source reopened the staged video")

    monkeypatch.setattr(segment_decode, "iter_frames_from_segments", forbidden)
    monkeypatch.setattr(segment_decode, "segment_frame_times", forbidden)
    game = {"segments": [{"seg": "native", "global_offset": 0, "frames": 7}]}
    clock = [i / 20 for i in range(7)]
    indices = [i for i in range(7) if i != absent]
    added, steps = [], []

    class Hare:
        spec = {"offsets": [0]}
        frames = {}

        def add(self, t, img):
            added.append(t)
            self.frames[t] = img

        def moving(self, *args, **kwargs):
            return None

        def __call__(self, t, centre):
            return 20.0 + t, 10.0, 0.9

    detector = SimpleNamespace(detect=lambda frame: [(20.0, 10.0, 0.9)])

    def observe(t, followers):
        assert followers[follow.MAIN].trace[-1]["t"] == t
        steps.append(t)

    frames = ((t, np.full((16, 48, 3), t, np.uint8)) for t in indices)
    _, _, _, missing = follow.run_clip(
        tmp_path,
        game,
        (0, 6),
        {},
        Hare(),
        lambda image: detector,
        tmp_path,
        variants=(follow.MAIN,),
        clocks={0: clock},
        trace=True,
        frame_source=frames,
        on_step=observe,
    )
    assert added == steps == indices
    assert missing == ([] if absent is None else [absent])
