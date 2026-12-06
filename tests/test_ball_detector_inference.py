"""Heatmap candidate detector (product): peaks, tiling, coordinate mapping."""

from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
import pytest

from video_grouper.inference.ball_detector import (
    _pad8,
    extract_peaks,
    infer_band,
)
from video_grouper.inference.iso_warp import (
    CropIsoWarp,
    band_mask,
    expand_polygon,
    far_margin_polygon,
    field_band_from_polygon,
    native_iso_warp,
)


class _StubSession:
    """onnxruntime-session stand-in: heatmap = mean of the 3 input frames."""

    calls: int = 0

    def get_inputs(self):
        class _In:
            name = "frames"

        return [_In()]

    def run(self, _outs, feeds):
        x = feeds["frames"]  # (1, 3, H, W)
        self.calls = getattr(self, "calls", 0) + 1
        return [x.mean(axis=1, keepdims=True)]


def test_extract_peaks_finds_local_maxima_score_descending():
    hm = np.zeros((64, 96), np.float32)
    hm[10, 20] = 0.9
    hm[40, 70] = 0.5
    hm[41, 71] = 0.45  # suppressed: within the NMS radius of (40, 70)
    peaks = extract_peaks(hm, top_k=8, threshold=0.1, min_distance=3)
    assert [(x, y) for x, y, _s in peaks] == [(20.0, 10.0), (70.0, 40.0)]
    assert peaks[0][2] > peaks[1][2]


def test_extract_peaks_threshold_and_topk():
    hm = np.zeros((32, 32), np.float32)
    hm[5, 5] = 0.05  # below floor
    hm[20, 20] = 0.6
    hm[10, 25] = 0.3
    assert len(extract_peaks(hm, top_k=8, threshold=0.1)) == 2
    assert len(extract_peaks(hm, top_k=1, threshold=0.1)) == 1


def test_pad8_pads_to_multiples_of_8():
    a = np.zeros((3, 30, 100), np.float32)
    padded, h, w = _pad8(a)
    assert (h, w) == (30, 100)
    assert padded.shape == (3, 32, 104)


def test_infer_band_tiles_and_stitches():
    sess = _StubSession()
    stack = np.random.default_rng(0).random((3, 40, 700), dtype=np.float32)
    hm = infer_band(sess, stack, tile_w=256, overlap=64)
    assert hm.shape == (40, 700)
    assert sess.calls > 1  # actually tiled
    np.testing.assert_allclose(hm, stack.mean(axis=0), atol=1e-6)


def test_band_coordinate_round_trip():
    """Band coords -> source px uses (scale, y_top) exactly like warp.points."""
    poly = np.array(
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
    far = far_margin_polygon(poly, 100.0)
    assert far[5:, 1].max() <= 200.0
    warp = native_iso_warp(far, 1920, 1080, target_width=960)
    assert isinstance(warp, CropIsoWarp)
    yt, yb = field_band_from_polygon(far)
    assert (warp.y_top, warp.y_bot) == (yt, yb)
    src_pt = np.array([[700.0, 800.0]])
    bx, by = warp.points(src_pt)[0]
    # the detector maps peaks back with x / scale, y / scale + y_top
    assert bx / warp.scale == 700.0
    assert by / warp.scale + warp.y_top == 800.0
    mask = band_mask(warp, far)
    assert mask.shape == warp.shape
    assert mask.max() == 255


_GEO_POLY = np.array(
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


def test_band_geo_plane_gradient_shape_and_quantization():
    """The gray3geo geometry plane: correct band shape, values in [0,1], apparent
    size DECREASES toward the far touchline (band top), and every value sits on
    the store's uint8/255 grid (bit-parity between training store and runtime)."""
    from video_grouper.inference.ball_detector import band_geo_map_u8, band_geo_plane

    far = far_margin_polygon(_GEO_POLY, 100.0)
    warp = native_iso_warp(far, 1920, 1080, target_width=960)
    plane = band_geo_plane(_GEO_POLY, warp)
    assert plane.shape == warp.shape
    assert plane.dtype == np.float32
    assert 0.0 <= plane.min() and plane.max() <= 1.0
    bh = warp.shape[0]
    # perspective: near (band bottom) balls are bigger than far (band top)
    assert plane[bh - 5, :].mean() > plane[5, :].mean() * 1.5
    # exact uint8 quantization grid — parity with the stored crop channel
    u8 = band_geo_map_u8(_GEO_POLY, warp)
    np.testing.assert_array_equal(plane, u8.astype(np.float32) / 255.0)


def test_band_geo_plane_rejects_flipped_polygon():
    """A near/far-swapped polygon must fail LOUDLY (a backwards geometry plane
    is worse than none) — the ordering gate propagates as ValueError."""
    import pytest

    from video_grouper.inference.ball_detector import band_geo_plane

    swapped = np.concatenate([_GEO_POLY[5:10][::-1], _GEO_POLY[0:5][::-1]], axis=0)
    far = far_margin_polygon(_GEO_POLY, 100.0)
    warp = native_iso_warp(far, 1920, 1080, target_width=960)
    with pytest.raises(ValueError, match="geometry"):
        band_geo_plane(swapped, warp)


def test_model_input_channels_reads_static_channel_dim():
    from video_grouper.inference.ball_detector import model_input_channels

    class _In:
        name = "frames"

        def __init__(self, shape):
            self.shape = shape

    class _Sess:
        def __init__(self, shape):
            self._in = _In(shape)

        def get_inputs(self):
            return [self._in]

    assert model_input_channels(_Sess([1, 3, "h", "w"])) == 3
    assert model_input_channels(_Sess([1, 4, "h", "w"])) == 4
    # symbolic/absent channel dim degrades to the legacy 3
    assert model_input_channels(_Sess([1, "c", "h", "w"])) == 3


def test_expand_polygon_widens_boundaries_for_oob():
    """The end-line/dome margin: a behind-goal point outside the raw polygon lands
    INSIDE the expanded polygon (so the detector can see out-of-play exits)."""
    import cv2

    poly = np.array(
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
    # a point just outside the right end line (behind the goal)
    behind_goal = (1880.0, 950.0)
    raw = cv2.pointPolygonTest(
        poly.astype(np.float32).reshape(-1, 1, 2), behind_goal, False
    )
    assert raw < 0  # outside today
    exp = expand_polygon(poly, 150.0)
    now = cv2.pointPolygonTest(
        exp.astype(np.float32).reshape(-1, 1, 2), behind_goal, False
    )
    assert now >= 0  # inside after the margin
    # margin 0 is a no-op (legacy)
    np.testing.assert_allclose(expand_polygon(poly, 0.0), poly)


def _textured_band(h=200, w=800, seed=3):
    """Structured band with enough texture for phase correlation to lock onto."""
    rng = np.random.default_rng(seed)
    img = (rng.random((h, w)) * 60 + 60).astype(np.float32)
    for x in range(50, w, 120):  # field-line-ish verticals
        img[:, x : x + 3] += 120
    for y in range(30, h, 60):
        img[y : y + 2, :] += 100
    return np.clip(img, 0, 255).astype(np.uint8)


def _shift_img(img, dx, dy):
    import cv2

    m = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(
        img, m, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR, borderValue=0
    )


def test_band_stabilizer_first_frame_is_anchor():
    from video_grouper.inference.iso_warp import BandStabilizer

    stab = BandStabilizer()
    img = _textured_band()
    out = stab.align(img)
    assert stab.last == (0.0, 0.0)
    np.testing.assert_array_equal(out, img)


def test_band_stabilizer_estimates_and_undoes_known_shift():
    """A wind gust = translated content: estimate ~= the true shift, and align
    warps the content back onto the anchor (EXP-BALL-57)."""
    from video_grouper.inference.iso_warp import BandStabilizer

    img = _textured_band()
    dx, dy = 9.0, -6.0
    shifted = _shift_img(img, dx, dy)
    stab = BandStabilizer()
    stab.align(img)  # anchor
    aligned = stab.align(shifted)
    edx, edy = stab.last
    assert abs(edx - dx) < 1.0 and abs(edy - dy) < 1.0
    # the aligned frame is registered to the anchor: residual shift ~ 0
    # (pixel-diff would punish sub-pixel interpolation smoothing on this
    # noise texture — registration is the property that matters)
    probe = BandStabilizer()
    probe.align(img)
    probe.align(aligned)
    assert abs(probe.last[0]) < 0.75 and abs(probe.last[1]) < 0.75


def test_band_stabilizer_coordinate_mapping():
    """A raw-frame point maps into the aligned band as band_coords - last, and an
    aligned detection maps back as + last — the convention every call site uses."""
    from video_grouper.inference.iso_warp import BandStabilizer

    img = _textured_band()
    px, py = 400, 100
    img[py - 2 : py + 3, px - 2 : px + 3] = 255  # bright dot = "the ball"
    dx, dy = 12.0, 5.0
    shifted = _shift_img(img, dx, dy)  # ball now at (px+dx, py+dy) on the raw frame
    stab = BandStabilizer()
    stab.align(img)
    aligned = stab.align(shifted)
    edx, edy = stab.last
    # raw ball position corrected by the measured shift lands on the anchor position
    rx, ry = (px + dx) - edx, (py + dy) - edy
    assert abs(rx - px) < 1.0 and abs(ry - py) < 1.0
    # and the dot content itself is back at the anchor position
    win = aligned[py - 4 : py + 5, px - 4 : px + 5]
    assert win.max() >= 250


def test_band_stabilizer_flat_frame_keeps_previous_shift():
    """No usable correlation (flat frame) -> keep the last shift, don't snap to 0."""
    from video_grouper.inference.iso_warp import BandStabilizer

    img = _textured_band()
    stab = BandStabilizer()
    stab.align(img)
    stab.align(_shift_img(img, 8.0, 3.0))
    prev = stab.last
    assert abs(prev[0] - 8.0) < 1.0
    stab.align(np.full_like(img, 90))  # flat: every patch below min_response
    assert stab.last == prev


def test_dewarp_mask_gray_stabilized_pulls_content_back():
    """dewarp_mask_gray with a stabilizer masks AFTER alignment, so content that
    wind pushed toward the mask edge is pulled back before zeroing."""
    import cv2

    from video_grouper.inference.iso_warp import BandStabilizer, dewarp_mask_gray

    poly = np.array(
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
    far = far_margin_polygon(poly, 100.0)
    warp = native_iso_warp(far, 1920, 1080, target_width=None)
    mask = band_mask(warp, far)
    rng = np.random.default_rng(7)
    frame = (rng.random((1080, 1920, 3)) * 80 + 60).astype(np.uint8)
    for x in range(100, 1920, 160):
        frame[:, x : x + 4] = 220
    stab = BandStabilizer()
    ref = dewarp_mask_gray(frame, warp, mask, stab)
    shifted = _shift_img(frame, 10.0, 0.0)
    out = dewarp_mask_gray(shifted, warp, mask, stab)
    assert abs(stab.last[0] - 10.0) < 1.5
    # aligned output matches the reference in the mask interior
    inner = cv2.erode(mask, np.ones((25, 25), np.uint8)) > 0
    diff = np.abs(out.astype(np.float32) - ref.astype(np.float32))[inner]
    assert float(diff.mean()) < 6.0


def test_training_dewarp_wrapper_accepts_stabilizer():
    """Every training CLI imports heatmap_dataset._dewarp_mask_gray, not the
    product function — the wrapper must pass the stabilizer through (the wind
    A/B chain crashed on exactly this)."""
    from training.data_prep.heatmap_dataset import _dewarp_mask_gray
    from video_grouper.inference.iso_warp import BandStabilizer

    poly = np.array(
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
    far = far_margin_polygon(poly, 100.0)
    warp = native_iso_warp(far, 1920, 1080, target_width=None)
    mask = band_mask(warp, far)
    frame = _textured_band(1080, 1920)[..., None].repeat(3, axis=2)
    stab = BandStabilizer()
    out = _dewarp_mask_gray(frame, warp, mask, stab)
    assert out.shape == warp.shape
    assert stab.last == (0.0, 0.0)  # first frame became the anchor
    # legacy 3-arg call still works
    out2 = _dewarp_mask_gray(frame, warp, mask)
    assert out2.shape == warp.shape


# --- GPU execution-provider fallback -------------------------------------------


class _ProvidersSession:
    """Stands in for an onnxruntime session: only ``get_providers`` matters here."""

    def __init__(self, providers):
        self.providers = list(providers)

    def get_providers(self):
        return list(self.providers)


def _gpu_build(
    monkeypatch, available=("CUDAExecutionProvider", "CPUExecutionProvider")
):
    import video_grouper.inference.ball_detector as bd

    monkeypatch.setattr(bd.ort, "get_available_providers", lambda: list(available))
    monkeypatch.setattr(bd, "_gpu_name", lambda: "NVIDIA GeForce GTX 1060 6GB")
    return bd


def test_execution_status_reports_cuda_dropped_to_cpu(monkeypatch):
    bd = _gpu_build(monkeypatch)
    st = bd.execution_status(_ProvidersSession(["CPUExecutionProvider"]))
    assert st["gpu_fallback"] is True
    assert st["requested_gpu"] == ["CUDAExecutionProvider"]
    assert st["providers"] == ["CPUExecutionProvider"]
    assert "GTX 1060" in st["warning"] and "CPU" in st["warning"]


def test_execution_status_no_warning_when_gpu_active(monkeypatch):
    bd = _gpu_build(monkeypatch)
    sess = _ProvidersSession(["CUDAExecutionProvider", "CPUExecutionProvider"])
    st = bd.execution_status(sess)
    assert st["gpu_fallback"] is False and "warning" not in st


def test_execution_status_cpu_requested_is_not_a_fallback(monkeypatch):
    bd = _gpu_build(monkeypatch)
    st = bd.execution_status(_ProvidersSession(["CPUExecutionProvider"]), use_gpu=False)
    assert st["gpu_fallback"] is False and st["requested_gpu"] == []


def test_execution_status_cpu_only_build_is_reported(monkeypatch):
    """A GPU wanted from a runtime with no GPU provider runs on the CPU: say so."""
    bd = _gpu_build(monkeypatch, available=("CPUExecutionProvider",))
    st = bd.execution_status(_ProvidersSession(["CPUExecutionProvider"]))
    assert st["gpu_fallback"] is True and st["requested_gpu"] == []
    assert "no GPU provider" in st["warning"]


def test_execution_status_directml_dropped_has_no_nvidia_name(monkeypatch):
    bd = _gpu_build(
        monkeypatch, available=("DmlExecutionProvider", "CPUExecutionProvider")
    )
    st = bd.execution_status(_ProvidersSession(["CPUExecutionProvider"]))
    assert st["gpu_fallback"] is True
    assert "DmlExecutionProvider" in st["warning"] and "GTX 1060" not in st["warning"]
    assert "DirectX 12" in st["warning"] and "cuDNN" not in st["warning"]


def test_execution_status_tolerates_non_ort_session(monkeypatch):
    bd = _gpu_build(monkeypatch)
    assert bd.execution_status(object())["gpu_fallback"] is False


def test_create_session_warns_when_gpu_provider_is_dropped(monkeypatch, caplog):
    bd = _gpu_build(monkeypatch)
    requested = {}

    def fake_session(path, providers):
        requested["providers"] = providers
        return _ProvidersSession(["CPUExecutionProvider"])

    monkeypatch.setattr(bd.ort, "InferenceSession", fake_session)
    with caplog.at_level("WARNING", logger=bd.__name__):
        bd.create_session("m.onnx", use_gpu=True)
    assert requested["providers"] == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert any("running on CPUExecutionProvider" in r.message for r in caplog.records)


def test_create_session_silent_when_cuda_runs(monkeypatch, caplog):
    bd = _gpu_build(monkeypatch)
    monkeypatch.setattr(
        bd.ort,
        "InferenceSession",
        lambda path, providers: _ProvidersSession(providers),
    )
    with caplog.at_level("WARNING", logger=bd.__name__):
        bd.create_session("m.onnx", use_gpu=True)
    assert not [r for r in caplog.records if r.levelname == "WARNING"]


def test_detect_records_run_time_fallback_in_artifact(tmp_path, monkeypatch, caplog):
    """A provider that fails during inference is replaced by CPU only after the run,
    so the step re-checks then and records it in the artifact."""
    import json

    from video_grouper.pipeline.steps import ball_detect

    bd = _gpu_build(monkeypatch)
    monkeypatch.setattr(ball_detect, "execution_status", bd.execution_status)
    sess = _ProvidersSession(["CUDAExecutionProvider", "CPUExecutionProvider"])

    def fake_detect(*a, **k):
        k["on_progress"](1, 0.5)
        sess.providers = ["CPUExecutionProvider"]  # what ORT's run() fallback does
        return {0: []}, {
            "src_w": 8,
            "src_h": 8,
            "fps": 20.0,
            "n_frames": 1,
            "seconds_per_detected_frame": 0.5,
        }

    monkeypatch.setattr(ball_detect, "detect_video_candidates", fake_detect)
    out = tmp_path / "detections.json"
    info = {"source": "path", "path": "m.onnx"}
    with caplog.at_level("WARNING", logger=ball_detect.__name__):
        ball_detect._run_detection_with_session(
            "game.mp4",
            str(out),
            sess,
            np.zeros((10, 2)),
            ball_detect.BallDetectStepConfig(model_path="m.onnx"),
            info,
            True,
        )
    ex = json.loads(out.read_text())["model"]["execution"]
    assert ex["gpu_fallback"] is True and ex["providers"] == ["CPUExecutionProvider"]
    assert any("GTX 1060" in r.message for r in caplog.records)


# --- node placement (profiling trace) --------------------------------------------


def _trace(tmp_path, kernels):
    """Write an ORT-style profile; ``kernels`` = (provider, op, microseconds)."""
    import json

    path = tmp_path / "placement_2026.json"
    events = [{"cat": "Session", "name": "session_initialization", "dur": 5}]
    for i, (provider, op, dur) in enumerate(kernels):
        events.append({"cat": "Node", "name": f"n{i}_fence_before", "dur": 0})
        events.append(
            {
                "cat": "Node",
                "name": f"n{i}_kernel_time",
                "dur": dur,
                "args": {"provider": provider, "op_name": op},
            }
        )
    path.write_text(json.dumps(events))
    return path


class _ProfiledSession(_ProvidersSession):
    def __init__(self, providers, trace=""):
        super().__init__(providers)
        self.trace = str(trace)
        self.ended = 0

    def end_profiling(self):
        self.ended += 1
        trace, self.trace = self.trace, ""
        return trace


CUDA, CPU, DML = "CUDAExecutionProvider", "CPUExecutionProvider", "DmlExecutionProvider"


def _placement(nodes, cpu_compute):
    gpu = sum(n for p, n in nodes.items() if p != CPU)
    return {
        "nodes": nodes,
        "kernel_us": dict.fromkeys(nodes, 1),
        "cpu_compute_nodes": cpu_compute,
        "cpu_compute_share": cpu_compute / (cpu_compute + gpu)
        if cpu_compute + gpu
        else 0.0,
    }


def test_node_placement_counts_providers_and_deletes_the_trace(tmp_path):
    import video_grouper.inference.ball_detector as bd

    trace = _trace(
        tmp_path,
        [(CUDA, "Conv", 900), (CUDA, "MemcpyToHost", 50), (CPU, "Shape", 50)],
    )
    sess = _ProfiledSession([CUDA, CPU], trace)
    assert bd.node_placement(sess) == {
        "nodes": {CUDA: 2, CPU: 1},
        "kernel_us": {CUDA: 950, CPU: 50},
        "cpu_compute_nodes": 0,
        "cpu_compute_share": 0.0,
    }
    assert not trace.exists()
    assert bd.node_placement(sess) is None  # already read: profiling has ended


def test_node_placement_none_for_a_session_without_profiling():
    import video_grouper.inference.ball_detector as bd

    assert bd.node_placement(object()) is None
    assert bd.node_placement(_ProfiledSession([CPU])) is None


def test_placement_options_and_discard(tmp_path, monkeypatch):
    import video_grouper.inference.ball_detector as bd

    monkeypatch.setattr(bd.tempfile, "tempdir", str(tmp_path))
    opts = bd.placement_session_options()
    folder = Path(opts.profile_file_prefix).parent
    assert opts.enable_profiling and folder.is_dir()
    bd.discard_placement_trace(opts)
    assert not folder.exists()
    bd.discard_placement_trace(None)


def test_placement_options_none_without_a_temp_folder(monkeypatch):
    """No temporary folder must not stop detection: it runs without the check."""
    import video_grouper.inference.ball_detector as bd

    def no_space(**k):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(bd.tempfile, "mkdtemp", no_space)
    assert bd.placement_session_options() is None


def test_registered_gpu_running_every_node_on_cpu_is_a_fallback(monkeypatch):
    """The case get_providers() cannot see: CUDA stays listed, nothing runs on it."""
    bd = _gpu_build(monkeypatch)
    placement = _placement({CPU: 40}, 12)
    st = bd.execution_status(_ProvidersSession([CUDA, CPU]), placement=placement)
    assert st["gpu_fallback"] is True
    assert st["placement"] == placement
    assert "12 of the model's compute nodes ran on the CPU" in st["warning"]


def test_gpu_with_most_compute_on_cpu_is_a_fallback(monkeypatch):
    bd = _gpu_build(monkeypatch)
    placement = _placement({CUDA: 2, CPU: 30}, 20)  # copies on CUDA, Convs on CPU
    st = bd.execution_status(_ProvidersSession([CUDA, CPU]), placement=placement)
    assert st["gpu_fallback"] is True


def test_gpu_with_shape_work_on_cpu_is_not_a_fallback(monkeypatch):
    """Shape and copy nodes on the CPU are normal; one fused DirectML node holding
    the whole model counts as the model's compute."""
    bd = _gpu_build(monkeypatch, available=(DML, CPU))
    placement = _placement({DML: 1, CPU: 9}, 0)
    st = bd.execution_status(_ProvidersSession([DML, CPU]), placement=placement)
    assert st["gpu_fallback"] is False and "warning" not in st


def test_gpu_running_the_model_is_not_a_fallback(monkeypatch):
    bd = _gpu_build(monkeypatch)
    placement = _placement({CUDA: 156}, 0)  # the GTX 1060 run of hn4
    st = bd.execution_status(_ProvidersSession([CUDA, CPU]), placement=placement)
    assert st["gpu_fallback"] is False and "warning" not in st


def test_cpu_requested_with_placement_is_not_a_fallback(monkeypatch):
    bd = _gpu_build(monkeypatch)
    st = bd.execution_status(
        _ProvidersSession([CPU]), use_gpu=False, placement=_placement({CPU: 4}, 4)
    )
    assert st["gpu_fallback"] is False


def _fake_detect_with(progress_calls, info_spf=8.7, during=None):
    def fake_detect(*a, **k):
        for n, sec in progress_calls:
            k["on_progress"](n, sec)
            if during is not None:
                during(n)
        return {0: [], 4: []}, {
            "src_w": 8,
            "src_h": 8,
            "fps": 20.0,
            "n_frames": 8,
            "seconds_per_detected_frame": info_spf,
        }

    return fake_detect


def _run_detect(ball_detect, tmp_path, sess, on_status, info=None):
    out = tmp_path / "detections.json"
    ball_detect._run_detection_with_session(
        "game.mp4",
        str(out),
        sess,
        np.zeros((10, 2)),
        ball_detect.BallDetectStepConfig(model_path="m.onnx"),
        {"source": "path"} if info is None else info,
        True,
        on_status,
    )
    return out


def test_detect_reports_placement_after_the_first_frame(tmp_path, monkeypatch):
    """The first-frame check reads the profiling trace and reports before the run
    ends; the final status carries the measured speed."""
    import json

    from video_grouper.pipeline.steps import ball_detect

    bd = _gpu_build(monkeypatch)
    monkeypatch.setattr(ball_detect, "execution_status", bd.execution_status)
    trace = _trace(tmp_path, [(CPU, "Conv", 100)] * 3)
    sess = _ProfiledSession([CUDA, CPU], trace)
    seen = []

    def during(n):
        assert len(seen) == 1  # reported mid-run, not only at the end

    monkeypatch.setattr(
        ball_detect,
        "detect_video_candidates",
        _fake_detect_with([(1, 23.0), (100, 9.1)], during=during),
    )
    out = _run_detect(ball_detect, tmp_path, sess, seen.append)
    first, final = seen  # the unchanged status at frame 100 is not re-sent
    assert first["gpu_fallback"] and first["seconds_per_detected_frame"] == 23.0
    assert first["placement"]["nodes"] == {CPU: 3}
    ex = json.loads(out.read_text())["model"]["execution"]
    assert ex["gpu_fallback"] is True and ex["seconds_per_detected_frame"] == 8.7
    assert ex["placement"]["cpu_compute_share"] == 1.0
    assert final == ex
    assert sess.ended == 2  # the finally-block call finds profiling already ended


def test_detect_reports_a_provider_lost_mid_run(tmp_path, monkeypatch):
    """A GPU provider that fails after the first frame is reported at the next
    progress check, not only when the whole video is done."""
    from video_grouper.pipeline.steps import ball_detect

    bd = _gpu_build(monkeypatch)
    monkeypatch.setattr(ball_detect, "execution_status", bd.execution_status)
    sess = _ProfiledSession([CUDA, CPU], _trace(tmp_path, [(CUDA, "Conv", 9)]))
    seen = []

    def during(n):
        if n == 1:
            sess.providers = [CPU]  # what ORT's run() fallback does

    monkeypatch.setattr(
        ball_detect,
        "detect_video_candidates",
        _fake_detect_with([(1, 1.0), (100, 1.2), (200, 5.0)], during=during),
    )
    _run_detect(ball_detect, tmp_path, sess, seen.append)
    assert [s["gpu_fallback"] for s in seen] == [False, True, True]
    assert seen[1]["seconds_per_detected_frame"] == 1.2


def test_detect_ends_profiling_when_detection_fails(tmp_path, monkeypatch):
    from video_grouper.pipeline.steps import ball_detect

    trace = _trace(tmp_path, [(CPU, "Conv", 1)])
    sess = _ProfiledSession([CPU], trace)

    def boom(*a, **k):
        raise RuntimeError("decode failed")

    monkeypatch.setattr(ball_detect, "detect_video_candidates", boom)
    with pytest.raises(RuntimeError):
        ball_detect._run_detection_with_session(
            "game.mp4",
            str(tmp_path / "d.json"),
            sess,
            np.zeros((10, 2)),
            ball_detect.BallDetectStepConfig(model_path="m.onnx"),
        )
    assert not trace.exists() and sess.ended == 1


def _step_setup(tmp_path, monkeypatch, ball_detect, fake_run, fake_open=None):
    import json

    async def default_open(self, ctx, opts=None, use_gpu=True):
        return object(), {"source": "path", "path": "m.onnx"}

    monkeypatch.setattr(ball_detect, "_alerted", set())
    monkeypatch.setattr(ball_detect, "_run_detection_with_session", fake_run)
    monkeypatch.setattr(
        ball_detect.BallDetectStep, "_open_model", fake_open or default_open
    )
    poly = tmp_path / "field.json"
    poly.write_text(json.dumps({"polygon": [[0, 0], [1, 0], [1, 1]]}))
    return poly


async def _run_step(ball_detect, tmp_path, poly, game, notify):
    from video_grouper.pipeline.base import StepContext
    from video_grouper.pipeline.manifest import PipelineManifest

    group = tmp_path / game
    group.mkdir()
    m = PipelineManifest.load_or_init(group, str(group / "in.mp4"), "out.mp4")
    m.put("field_polygon_path", str(poly))
    ctx = StepContext(
        group_dir=group, team_name=None, storage_path=tmp_path, notify=notify
    )
    step = ball_detect.BallDetectStep(
        ball_detect.BallDetectStepConfig(model_path="m.onnx")
    )
    return await step.run(m, ctx)


async def _until(cond):
    """Yield to the loop until ``cond()`` holds: the alert is sent from a task the
    detection thread schedules on it."""
    for _ in range(10_000):
        if cond():
            return
        await asyncio.sleep(0)
    raise AssertionError("condition not reached")


_FALLBACK = {
    "providers": [CPU],
    "requested_gpu": [CUDA],
    "gpu_fallback": True,
    "warning": "Ball detection asked for CUDAExecutionProvider but is on CPU.",
}


def _fallback_run(video, out, session, polygon, cfg, info, use_gpu, on_status):
    on_status(dict(_FALLBACK, seconds_per_detected_frame=23.0))
    on_status(dict(_FALLBACK, seconds_per_detected_frame=8.7))
    return 1


@pytest.mark.asyncio
async def test_step_records_and_alerts_once_per_cause(tmp_path, monkeypatch):
    import json

    from video_grouper.pipeline.steps import ball_detect

    poly = _step_setup(tmp_path, monkeypatch, ball_detect, _fallback_run)
    sent = []

    async def notify(title, message):
        sent.append((title, message))
        return True

    assert await _run_step(ball_detect, tmp_path, poly, "game_a", notify)
    await _until(lambda: len(sent) == 1)
    assert await _run_step(ball_detect, tmp_path, poly, "game_b", notify)
    for _ in range(100):
        await asyncio.sleep(0)
    assert len(sent) == 1  # one alert for one cause, across both games
    assert sent[0][0] == "Ball detection is running on the CPU"
    assert sent[0][1].startswith("game_a: Ball detection asked for")
    report = json.loads((tmp_path / "ball_detect_execution.json").read_text())
    assert report["recording"] == "game_b"
    assert report["seconds_per_detected_frame"] == 8.7


@pytest.mark.asyncio
async def test_failed_alert_is_tried_again_next_run(tmp_path, monkeypatch):
    from video_grouper.pipeline.steps import ball_detect

    def one_status(video, out, session, polygon, cfg, info, use_gpu, on_status):
        on_status(dict(_FALLBACK))
        return 1

    poly = _step_setup(tmp_path, monkeypatch, ball_detect, one_status)
    results = [False, True]
    sent = []

    async def notify(title, message):
        sent.append(message)
        return results.pop(0)

    assert await _run_step(ball_detect, tmp_path, poly, "game_a", notify)
    await _until(lambda: len(sent) == 1 and not ball_detect._alerted)
    assert await _run_step(ball_detect, tmp_path, poly, "game_b", notify)
    await _until(lambda: len(sent) == 2)
    assert [m.split(":")[0] for m in sent] == ["game_a", "game_b"]


@pytest.mark.asyncio
async def test_step_removes_the_trace_folder_when_the_model_fails_to_load(
    tmp_path, monkeypatch
):
    import video_grouper.inference.ball_detector as bd
    from video_grouper.pipeline.steps import ball_detect

    monkeypatch.setattr(bd.tempfile, "tempdir", str(tmp_path / "tmp"))
    (tmp_path / "tmp").mkdir()
    folders = []

    async def failing_open(self, ctx, opts=None, use_gpu=True):
        folders.append(Path(opts.profile_file_prefix).parent)
        raise RuntimeError("licence denied")

    poly = _step_setup(tmp_path, monkeypatch, ball_detect, _fallback_run, failing_open)
    with pytest.raises(RuntimeError, match="licence denied"):
        await _run_step(ball_detect, tmp_path, poly, "game_a", None)
    assert folders and not folders[0].exists()


@pytest.mark.asyncio
async def test_cpu_device_is_not_profiled(tmp_path, monkeypatch):
    from video_grouper.pipeline.steps import ball_detect

    seen = []

    async def open_model(self, ctx, opts=None, use_gpu=True):
        seen.append(opts)
        return object(), {"source": "path", "path": "m.onnx"}

    def run(video, out, session, polygon, cfg, info, use_gpu, on_status):
        seen.append(use_gpu)
        return 0

    poly = _step_setup(tmp_path, monkeypatch, ball_detect, run, open_model)
    from video_grouper.pipeline.base import StepContext
    from video_grouper.pipeline.manifest import PipelineManifest

    group = tmp_path / "g"
    group.mkdir()
    m = PipelineManifest.load_or_init(group, str(group / "in.mp4"), "out.mp4")
    m.put("field_polygon_path", str(poly))
    step = ball_detect.BallDetectStep(
        ball_detect.BallDetectStepConfig(model_path="m.onnx", device="cpu")
    )
    assert await step.run(m, StepContext(group, None, tmp_path))
    assert seen == [None, False]


def test_detect_reports_a_fallback_seen_before_the_run_raised(tmp_path, monkeypatch):
    """ONNX Runtime moved the session to the CPU, then the run failed before the
    first progress report: the fallback is still reported, and the run's own
    error is the one raised."""
    from video_grouper.pipeline.steps import ball_detect

    bd = _gpu_build(monkeypatch)
    monkeypatch.setattr(ball_detect, "execution_status", bd.execution_status)
    sess = _ProfiledSession([CUDA, CPU])

    def reset_then_fail(*a, **k):
        sess.providers = [CPU]
        raise RuntimeError("decode failed")

    monkeypatch.setattr(ball_detect, "detect_video_candidates", reset_then_fail)
    seen: list = []
    with pytest.raises(RuntimeError, match="decode failed"):
        _run_detect(ball_detect, tmp_path, sess, seen.append)
    assert [s["gpu_fallback"] for s in seen] == [True]


def test_detect_does_not_report_a_failed_run_on_the_gpu(tmp_path, monkeypatch):
    from video_grouper.pipeline.steps import ball_detect

    bd = _gpu_build(monkeypatch)
    monkeypatch.setattr(ball_detect, "execution_status", bd.execution_status)
    sess = _ProfiledSession([CUDA, CPU])

    def fail(*a, **k):
        raise RuntimeError("decode failed")

    monkeypatch.setattr(ball_detect, "detect_video_candidates", fail)
    seen: list = []
    with pytest.raises(RuntimeError, match="decode failed"):
        _run_detect(ball_detect, tmp_path, sess, seen.append)
    assert seen == []


def test_the_placement_rule_is_a_node_count(monkeypatch):
    """The threshold counts nodes, not work (``providers.MAX_CPU_COMPUTE_SHARE``):
    both known edges are pinned here so a change to the rule is deliberate."""
    bd = _gpu_build(monkeypatch, available=(DML, CPU))
    session = _ProvidersSession([DML, CPU])
    # Most of the work in CPU operators the count leaves out (say GridSample),
    # beside one GPU node: not flagged.
    heavy_uncounted_cpu = _placement({DML: 1, CPU: 6}, 0)
    assert (
        bd.execution_status(session, placement=heavy_uncounted_cpu)["gpu_fallback"]
        is False
    )
    # Two small CPU convolutions beside one large fused GPU partition: flagged.
    small_cpu_beside_fused_gpu = _placement({DML: 1, CPU: 2}, 2)
    assert (
        bd.execution_status(session, placement=small_cpu_beside_fused_gpu)[
            "gpu_fallback"
        ]
        is True
    )
    # Exactly half is not more than half.
    assert (
        bd.execution_status(session, placement=_placement({DML: 2, CPU: 2}, 2))[
            "gpu_fallback"
        ]
        is False
    )


def test_detect_reads_the_placement_before_a_failed_run_is_reported(
    tmp_path, monkeypatch
):
    """CUDA stays registered, the first frame's nodes ran on the CPU, then the
    run raised before any progress report: the trace is read, not discarded,
    and the fallback is reported."""
    from video_grouper.pipeline.steps import ball_detect

    bd = _gpu_build(monkeypatch)
    monkeypatch.setattr(ball_detect, "execution_status", bd.execution_status)
    trace = _trace(tmp_path, [(CPU, "Conv", 100)] * 3)
    sess = _ProfiledSession([CUDA, CPU], trace)

    def fail(*a, **k):
        raise RuntimeError("decode failed")

    monkeypatch.setattr(ball_detect, "detect_video_candidates", fail)
    seen: list = []
    with pytest.raises(RuntimeError, match="decode failed"):
        _run_detect(ball_detect, tmp_path, sess, seen.append)
    assert [s["gpu_fallback"] for s in seen] == [True]
    assert seen[0]["placement"]["cpu_compute_nodes"] == 3
    assert not trace.exists()
