"""gpu_stage_bench: it measures the product loop without changing what it detects,
and its drop-in comparison holds the gate steward's bar."""

import json
import sys
from types import SimpleNamespace

import pytest

from tests.test_ball_detect_decode import moving_ball_video  # noqa: F401 - fixture
from tests.test_detector_seam import FIELD, TemporalSession
from training.tools import gpu_stage_bench as bench
from video_grouper.inference import ball_detector

KW = {
    "stride": 4,
    "tile_w": 64,
    "overlap": 8,
    "target_width": 480,
    "far_margin": 8,
    "top_k": 5,
}


@pytest.fixture
def mock_ffmpeg():
    """Use the real PyAV decoder."""


@pytest.fixture
def no_nvidia_smi(monkeypatch):
    monkeypatch.setattr(bench.shutil, "which", lambda _name: None)


@pytest.fixture
def fake_psutil(monkeypatch):
    """psutil is not in the default environment; the sampler's arithmetic is
    what is tested here."""

    class NoSuchProcess(Exception):
        pass

    clock = {"cpu": 0.0}

    class Process:
        def __init__(self, pid):
            self.pid = pid

        def children(self, recursive=False):
            return []

        def cpu_times(self):
            clock["cpu"] += 0.5
            return SimpleNamespace(user=clock["cpu"], system=0.0)

        def memory_info(self):
            return SimpleNamespace(rss=2**30)

    fake = SimpleNamespace(
        Process=Process,
        NoSuchProcess=NoSuchProcess,
        AccessDenied=PermissionError,
        cpu_percent=lambda _interval=None: 25.0,
        virtual_memory=lambda: SimpleNamespace(available=8 * 2**30, total=16 * 2**30),
    )
    monkeypatch.setitem(sys.modules, "psutil", fake)
    monkeypatch.setattr(bench, "SAMPLE_SECONDS", 0.05)
    return fake


@pytest.mark.parametrize("decode_threads", [0, 4], ids=["inline", "threaded"])
def test_bench_detects_exactly_what_the_product_detects(
    moving_ball_video,  # noqa: F811
    decode_threads,
):
    expected, _ = ball_detector.detect_video_candidates(
        moving_ball_video, TemporalSession(), FIELD, decode_threads=decode_threads, **KW
    )
    session = TemporalSession()
    calls = []
    real_run = session.run
    session.run = lambda *a, **k: calls.append(1) or real_run(*a, **k)

    cands, report = bench.run_detect_bench(
        moving_ball_video, session, FIELD, decode_threads=decode_threads, **KW
    )

    assert json.dumps(cands) == json.dumps(expected)
    assert report["candidates_sha256"] == bench.candidates_sha256(expected)
    assert report["frames_read"] == 17
    assert report["detected_frames"] == len(expected) == 5
    assert report["session_runs"]["count"] == len(calls) > 0
    per = report["per_detected_frame_s"]
    parts = per["inference"] + per["detect_other"] + per["outside_detect"]
    assert parts == pytest.approx(per["total"], abs=1e-3)
    assert min(per["inference"], per["detect_other"], per["outside_detect"]) >= 0
    assert report["decode"] == ("threaded" if decode_threads else "inline")
    work = per["decode_thread_work"]
    assert (work is not None and work > 0) if decode_threads else work is None


def test_sampler_refuses_to_run_without_psutil(monkeypatch):
    monkeypatch.setitem(sys.modules, "psutil", None)
    with pytest.raises(SystemExit, match="psutil"):
        bench.LoadSampler()


def test_sampler_reports_cores_rss_and_ram(fake_psutil, no_nvidia_smi):
    import time

    with bench.LoadSampler() as s:
        time.sleep(0.3)
    load = s.report()
    assert load["cores_used"]["median"] > 0
    assert load["process_rss_gb"]["max"] == 1.0
    assert load["ram_available_gb"]["median"] == 8.0
    assert load["gpu_util_pct"] is None


def test_bench_stops_after_max_frames_and_restores_the_frame_sources(
    moving_ball_video,  # noqa: F811
):
    originals = (ball_detector.decoded_frames, ball_detector.inline_frames)
    cands, report = bench.run_detect_bench(
        moving_ball_video,
        TemporalSession(),
        FIELD,
        max_frames=9,
        decode_threads=4,
        **KW,
    )
    assert report["frames_read"] == 9
    assert sorted(cands) == [0, 4, 8]
    assert (ball_detector.decoded_frames, ball_detector.inline_frames) == originals


def _parts():
    return (
        ball_detector.create_detector,
        ball_detector.decoded_frames,
        ball_detector.inline_frames,
    )


def test_everything_restored_after_an_error():
    originals = _parts()
    with pytest.raises(ValueError), bench.instrumented(None):
        assert all(a is not b for a, b in zip(_parts(), originals, strict=True))
        raise ValueError
    assert _parts() == originals


def _old_serial_loop(video_path, sess, polygon, **kw):
    """The detection loop before #278 (the gate's pinned code): decode and
    convert every frame inside the loop; no frame sources, no decode_threads."""
    import av

    cands = {}
    with av.open(str(video_path)) as container:
        vs = container.streams.video[0]
        config = ball_detector.DetectorConfig(
            polygon, vs.codec_context.width, vs.codec_context.height, **kw
        )
        detector = ball_detector.create_detector(sess, config)
        try:
            for idx, frame in enumerate(container.decode(video=0)):
                rows = detector.detect(
                    ball_detector.DetectorFrame(
                        frame.to_ndarray(format="bgr24"), idx, frame.time
                    )
                )
                if config.sampled(idx):
                    cands[idx] = rows
        finally:
            detector.close()
    return cands, {"n_frames": idx + 1}


def test_bench_times_code_from_before_the_decode_thread(
    moving_ball_video,  # noqa: F811
    monkeypatch,
):
    monkeypatch.setattr(ball_detector, "detect_video_candidates", _old_serial_loop)
    monkeypatch.delattr(ball_detector, "decoded_frames")
    monkeypatch.delattr(ball_detector, "inline_frames")
    expected, _ = _old_serial_loop(moving_ball_video, TemporalSession(), FIELD, **KW)

    cands, report = bench.run_detect_bench(
        moving_ball_video, TemporalSession(), FIELD, **KW
    )

    assert json.dumps(cands) == json.dumps(expected)
    assert report["decode"] == "inline"
    assert report["frames_read"] == 17
    per = report["per_detected_frame_s"]
    assert per["outside_detect"] > 0  # the serial decode and conversion
    assert per["decode_thread_work"] is None
    with pytest.raises(SystemExit, match="no frame source"):
        bench.run_detect_bench(
            moving_ball_video, TemporalSession(), FIELD, max_frames=9, **KW
        )


def test_timed_session_times_runs_and_passes_everything_else_through():
    inner = SimpleNamespace(run=lambda *_a, **_k: ["out"], get_inputs=lambda: ["in"])
    timed = bench.TimedSession(inner)
    assert timed.run(None, {}) == ["out"]
    assert timed.get_inputs() == ["in"]
    assert len(timed.run_seconds) == 1


def test_open_session_refuses_a_gpu_run_that_fell_back_to_the_cpu(
    monkeypatch, tmp_path
):
    fake = SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])
    monkeypatch.setattr(ball_detector, "create_session", lambda *_a, **_k: fake)
    with pytest.raises(SystemExit, match="refusing"):
        bench.open_session(tmp_path / "m.onnx", cpu=False, cuda_options={})
    assert bench.open_session(tmp_path / "m.onnx", cpu=True, cuda_options={})[0] is fake


def test_parse_nvsmi_line():
    s = bench.parse_nvsmi_line("87, 5123, 8192, 1890, 180.5, 66\n")
    assert s == {
        "utilization.gpu": 87.0,
        "memory.used": 5123.0,
        "memory.total": 8192.0,
        "clocks.sm": 1890.0,
        "power.draw": 180.5,
        "temperature.gpu": 66.0,
    }
    assert (
        bench.parse_nvsmi_line("87, [N/A], 8192, 1890, 180.5, 66")["memory.used"]
        is None
    )
    assert bench.parse_nvsmi_line("garbage") is None


def test_summarize_skips_missing_values():
    assert bench.summarize([None, 1.0, 3.0, 2.0])["median"] == 2.0
    assert bench.summarize([None]) is None


# --- compare: the drop-in bar ---------------------------------------------------

BAR = {"floor": 0.05, "pos_tol": 0.5, "max_score_diff": 1e-3}
BASE = {
    "0": [[100.0, 200.0, 0.9, 8.0], [500.0, 300.0, 0.3, 9.0], [700.0, 50.0, 0.02, 4.0]],
    "4": [],
}


def _variant(**changes):
    v = json.loads(json.dumps(BASE))
    for key, rows in changes.items():
        v[key] = rows
    return v


def test_compare_identical_passes():
    r = bench.compare_candidates(BASE, _variant(), **BAR)
    assert r["pass"] and r["frames_differing"] == 0


def test_compare_ignores_rows_below_the_floor_and_small_differences():
    v = _variant(
        **{
            "0": [
                [100.2, 200.0, 0.9005, 8.0],
                [500.0, 300.0, 0.3, 9.0],
                [10.0, 10.0, 0.04, 1.0],
            ]
        }
    )
    r = bench.compare_candidates(BASE, v, **BAR)
    assert r["pass"], r
    assert r["max_paired_score_diff"] == pytest.approx(0.0005)


@pytest.mark.parametrize(
    "rows, why",
    [
        ([[100.0, 200.0, 0.9, 8.0], [500.0, 300.0, 0.302, 9.0]], "score differs"),
        ([[100.0, 200.0, 0.9, 8.0]], "no partner"),
        (
            [[100.0, 200.0, 0.9, 8.0], [500.0, 300.0, 0.3, 9.0], [9.0, 9.0, 0.06, 1.0]],
            "no partner",
        ),
        ([[100.0, 200.0, 0.9, 8.0], [501.0, 300.0, 0.3, 9.0]], "no partner"),
        ([[100.0, 200.0, 0.2, 8.0], [500.0, 300.0, 0.95, 9.0]], "top-1 differs"),
    ],
    ids=["score", "row-lost", "row-gained", "row-moved", "top1-swapped"],
)
def test_compare_fails_each_kind_of_difference(rows, why):
    r = bench.compare_candidates(BASE, _variant(**{"0": rows}), **BAR)
    assert not r["pass"]
    assert any(why in p for p in r["differences"]["0"])


def test_compare_pairs_one_to_one():
    a = {"0": [[100.0, 100.0, 0.5, 1.0], [100.3, 100.0, 0.5, 1.0]]}
    b = {"0": [[100.1, 100.0, 0.5, 1.0]]}
    assert not bench.compare_candidates(a, b, **BAR)["pass"]


def test_compare_fails_a_frame_missing_on_one_side():
    v = _variant()
    del v["4"]
    r = bench.compare_candidates(BASE, v, **BAR)
    assert not r["pass"] and "4" in r["differences"]


def test_compare_cli_exits_1_on_a_difference(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps(BASE))
    b.write_text(json.dumps(_variant(**{"0": []})))
    with pytest.raises(SystemExit) as e:
        bench.main(["compare", str(a), str(b), "--out", str(tmp_path / "r.json")])
    assert e.value.code == 1
    bench.main(["compare", str(a), str(a)])


# --- profile -------------------------------------------------------------------


def test_profile_records_the_command_and_propagates_its_exit_code(
    tmp_path, no_nvidia_smi, fake_psutil
):
    out = tmp_path / "p.json"
    bench.main(
        [
            "profile",
            "--out",
            str(out),
            "--",
            sys.executable,
            "-c",
            "import time; time.sleep(0.4)",
        ]
    )
    report = json.loads(out.read_text())
    assert report["exit_code"] == 0
    assert report["command"][-1] == "import time; time.sleep(0.4)"
    assert report["load"]["gpu_util_pct"] is None
    assert report["load"]["process_rss_gb"]["max"] == 1.0

    with pytest.raises(SystemExit) as e:
        bench.main(
            [
                "profile",
                "--out",
                str(out),
                "--",
                sys.executable,
                "-c",
                "raise SystemExit(3)",
            ]
        )
    assert e.value.code == 3
    assert json.loads(out.read_text())["exit_code"] == 3
