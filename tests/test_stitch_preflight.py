"""Guard independent stitch validation and clock-exact native sampling."""

import json
from fractions import Fraction

import av
import numpy as np
import pytest

from video_grouper.inference import stitch_fit
from video_grouper.pipeline.base import StepContext
from video_grouper.pipeline.manifest import PipelineManifest
from video_grouper.pipeline.steps import stitch_preflight
from video_grouper.pipeline.steps.stitch_preflight import (
    StitchPreflightConfig,
    StitchPreflightStep,
    _extract_samples,
)


@pytest.fixture(autouse=True)
def mock_file_system():  # noqa: PT004
    yield None


@pytest.fixture(autouse=True)
def mock_ffmpeg():  # noqa: PT004
    yield None


def _trial():
    windows, images = [], {}
    for index in range(6):
        frame = 100 + 80 * index
        name = f"crossing-{frame}"
        role = "check" if index % 3 == 2 else "fit"
        ids = [
            ("seam", frame),
            ("seam", frame + 4),
            ("off_seam", frame),
            ("background", frame - 12),
        ]
        for ordinal, (kind, t) in enumerate(ids):
            key = f"{name}-{ordinal}"
            windows.append(
                {
                    "id": key,
                    "kind": kind,
                    "role": role if kind == "seam" else None,
                    "window_id": name if kind == "seam" else f"{name}-{kind}",
                    "frame": t,
                    "time_s": t / 20,
                    "control_of": name if kind != "seam" else None,
                    "seam_x": 4160 if kind == "off_seam" else 3840,
                    "origin_xy": [3710, 240],
                    "foreground_box": [3770, 260, 3920, 380],
                }
            )
            images[key] = np.zeros((170, 290, 3), dtype=np.uint8)
    return windows, images


@pytest.mark.parametrize("scenario", ["accept", "holdout_failed", "off_seam_echo"])
def test_preflight_requires_independent_holdout_and_controls(monkeypatch, scenario):
    samples, images = _trial()

    def measure(rows, *_):
        return [
            {
                "window": row["window_id"],
                "y": 270 if row["id"].endswith("-0") else 350,
                "dx": 21
                if row.get("role") == "check" and scenario == "holdout_failed"
                else 10,
                "dy": -6,
            }
            for row in rows
            if row["kind"] == "seam" or scenario == "off_seam_echo"
        ]

    monkeypatch.setattr(stitch_fit, "_measure", measure)
    result = stitch_fit.assess_windows(samples, images, start=0, end=600, seam_x=3840)
    report = result["evidence"]["fit_report"]
    assert set(report["fit_windows"]).isdisjoint(report["check_windows"])
    assert len(report["fit_windows"]) == 4 and len(report["check_windows"]) == 2
    if scenario == "accept":
        assert result["decision"] == "applied" and len(result["windows"]) == 6
        assert [w["start"] for w in result["windows"]] == [100, 180, 260, 340, 420, 500]
        assert all(w["end"] - w["start"] == 5 for w in result["windows"])
        assert all(w["map"]["rows"] == [270, 351] for w in result["windows"])
        assert report["row_groups"][0]["held_out"]["rmse_px"] < 1e-6
    else:
        assert result["decision"] == "abstained" and result["windows"] == []
        if scenario == "off_seam_echo":
            assert report["off_seam_matches"] > 0
        else:
            assert report["row_groups"][0]["status"] == "holdout_failed"


def test_seek_uses_decoded_anchors_with_variable_frame_timing(tmp_path, monkeypatch):
    monkeypatch.setattr(stitch_preflight, "NATIVE_SIZE", (64, 48))
    movie_path = tmp_path / "clock.mp4"
    with av.open(str(movie_path), "w") as movie:
        video = movie.add_stream("libx264", rate=20)
        video.width, video.height, video.pix_fmt = 64, 48, "yuv420p"
        time_base = Fraction(1, 1000)
        video.codec_context.time_base = time_base
        for i in range(12):
            frame = av.VideoFrame.from_ndarray(
                np.full((48, 64, 3), i * 10, dtype=np.uint8), format="rgb24"
            )
            frame.pts, frame.time_base = 100 + i * 51 + (i % 3) * 8, time_base
            for packet in video.encode(frame):
                movie.mux(packet)
        for packet in video.encode():
            movie.mux(packet)
    with av.open(str(movie_path)) as movie:
        pts = [frame.pts for frame in movie.decode(video=0)]
    samples = [
        {
            "frame": index,
            "id": f"seam-{index}",
            "kind": "seam",
            "window_id": "one",
            "bounds": [2, 5, 11, 26],
        }
        for index in (2, 6)
    ]
    anchors = {i: pts[i] for i in (0, 4, 8)}
    with av.open(str(movie_path)) as movie:
        video = movie.streams.video[0]
        crops, clock = _extract_samples(movie, video, samples, anchors, movie_path)
    assert clock == dict(enumerate(pts[2:7], start=2))
    assert all(img.shape == (21, 9, 3) for img in crops.values())
    assert crops["seam-6"].mean() - crops["seam-2"].mean() > 38
    anchors[4] += 1
    with (
        av.open(str(movie_path)) as movie,
        pytest.raises(ValueError, match="clock_mismatch"),
    ):
        _extract_samples(movie, movie.streams.video[0], samples, anchors, movie_path)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("enabled", "reason"),
    [(False, "automatic_preflight_disabled"), (True, "missing_preflight_artifacts")],
)
async def test_missing_evidence_records_an_abstention_and_unbinds_stale_map(
    tmp_path, enabled, reason
):
    source = tmp_path / "input.mp4"
    manifest = PipelineManifest.load_or_init(
        tmp_path, str(source), str(tmp_path / "render.mp4")
    )
    manifest.put("render_stitch_path", str(tmp_path / "stale-stitch-profile.json"))
    ctx = StepContext(group_dir=tmp_path, team_name=None, storage_path=tmp_path)
    assert await StitchPreflightStep(StitchPreflightConfig(enabled=enabled)).run(
        manifest, ctx
    )
    assert manifest.get("render_stitch_path") is None
    receipt = json.loads((tmp_path / "stitch-preflight-report.json").read_bytes())
    assert receipt == {"status": "abstained", "reason": reason}
