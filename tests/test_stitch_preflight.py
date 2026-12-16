"""Guard independent stitch validation and clock-exact native sampling."""

import json
from contextlib import nullcontext
from fractions import Fraction
from hashlib import sha256
from types import SimpleNamespace

import av
import numpy as np
import pytest

from video_grouper.inference import stitch_fit
from video_grouper.inference.world_geometry import polygon_sha256
from video_grouper.pipeline.base import StepContext, StepSpec
from video_grouper.pipeline.manifest import PipelineManifest
from video_grouper.pipeline.runner import fingerprint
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


@pytest.mark.parametrize("phase", [0, 2])
def test_seek_uses_decoded_anchors_with_variable_frame_timing(
    tmp_path, monkeypatch, phase
):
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
        tick = movie.streams.video[0].time_base
    clocks = {i: pts[i] for i in range(phase, len(pts), 4)}
    assert stitch_preflight._full_source_clock(
        movie_path, None, "unused", tick, len(pts), clocks
    ) == (pts, "native_decode")
    first, last = phase + 2, phase + 6
    samples = [
        {
            "frame": index,
            "id": f"seam-{index}",
            "kind": "seam",
            "window_id": "one",
            "bounds": [2, 5, 11, 26],
        }
        for index in (first, last)
    ]
    anchors = {i: pts[i] for i in range(phase, 12, 4)}
    with av.open(str(movie_path)) as movie:
        video = movie.streams.video[0]
        crops, clock = _extract_samples(movie, video, samples, anchors, movie_path)
    assert clock == dict(enumerate(pts[first : last + 1], start=first))
    assert [sample["time_s"] for sample in samples] == [
        float((pts[index] - pts[phase]) * tick) for index in (first, last)
    ]
    assert all(img.shape == (21, 9, 3) for img in crops.values())
    assert crops[f"seam-{last}"].mean() - crops[f"seam-{first}"].mean() > 38
    anchors[phase + 4] += 1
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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scenario", "reason"),
    [
        ("reviewed", "insufficient_independent_crossing_evidence"),
        ("off_grid", "insufficient_independent_crossing_evidence"),
        ("wrong_phase", "incomplete_person_observation_clock"),
        ("invalid_phase", "incomplete_person_observation_clock"),
        ("boolean_phase", "incomplete_person_observation_clock"),
        ("missing_anchor", "incomplete_person_observation_clock"),
        ("rounded_polygon", "missing_source_bound_person_observations"),
        ("incorrect_digest", "reviewed_play_source_sha256_mismatch"),
        ("wrong_source", "person_observation_source_sha256_mismatch"),
        ("outside_clip", "invalid_reviewed_play_range"),
        ("outside_group", "reviewed_play_path_outside_group"),
        ("unvalidated_phases", "no_validated_active_play"),
    ],
)
async def test_reviewed_excerpt_supplies_source_bound_play_range(
    tmp_path, monkeypatch, scenario, reason
):
    group = tmp_path / "group"
    group.mkdir()
    source = group / "input.mp4"
    source.write_bytes(b"verified native source")
    digest = sha256(source.read_bytes()).hexdigest()
    if scenario == "wrong_source":
        source.write_bytes(b"different native source")
    width, height = stitch_preflight.NATIVE_SIZE
    tick = Fraction(1, 150_000)
    movie = SimpleNamespace(
        metadata={"camera_type": "reolink"},
        streams=SimpleNamespace(
            video=[
                SimpleNamespace(
                    width=width, height=height, time_base=tick, start_time=0
                )
            ]
        ),
    )
    monkeypatch.setattr(av, "open", lambda _: nullcontext(movie))
    polygon = np.tile([123.456789, 987.654321], (10, 1))
    field = group / "field_polygon.json"
    field.write_text(json.dumps({"polygon": polygon.tolist()}), encoding="utf-8")
    bound_polygon = (
        polygon.astype(np.float32) if scenario == "rounded_polygon" else polygon
    )
    phase = {
        "off_grid": 2,
        "wrong_phase": 3,
        "invalid_phase": 4,
        "boolean_phase": True,
        "missing_anchor": 2,
    }.get(scenario)
    anchors = list(range(2 if phase is not None else 0, 100, 4))
    if scenario == "missing_anchor":
        anchors.pop()
    detections = group / "detections.json"
    detections.write_text(
        json.dumps(
            {
                "schema": "candidates/2",
                "src_w": width,
                "src_h": height,
                "stride": 4,
                "n_frames": 100,
                "input_binding": {
                    "video_sha256": digest,
                    "polygon_sha256": polygon_sha256(bound_polygon),
                },
                "people": {g: [] for g in anchors},
                "people_pts": {g: 7500 * g for g in anchors},
                "time_base": [tick.numerator, tick.denominator],
            }
            | ({"sample_phase": phase} if phase is not None else {})
        ),
        encoding="utf-8",
    )
    excerpt = (tmp_path if scenario == "outside_group" else group) / "play.json"
    excerpt.write_text(
        json.dumps(
            {
                "schema": "reviewed-stitch-play/1",
                "input_sha256": "0" * 64 if scenario == "incorrect_digest" else digest,
                "range": [5, 101 if scenario == "outside_clip" else 90],
            }
        ),
        encoding="utf-8",
    )
    manifest = PipelineManifest.load_or_init(
        group, str(source), str(group / "render.mp4")
    )
    manifest.put("field_polygon_path", str(field))
    manifest.put("detections_path", str(detections))
    config = StitchPreflightConfig(enabled=True, reviewed_play_path=str(excerpt))
    if scenario == "unvalidated_phases":
        phases = group / "phases.json"
        phases.write_text('{"ok": false}', encoding="utf-8")
        manifest.put("phases_path", str(phases))
        config = StitchPreflightConfig(enabled=True)
    ctx = StepContext(group_dir=group, team_name=None, storage_path=tmp_path)
    assert await StitchPreflightStep(config).run(manifest, ctx)
    report = json.loads((group / "stitch-preflight-report.json").read_bytes())
    assert report["status"] == "abstained" and report["reason"] == reason
    assert manifest.get("render_stitch_path") is None
    if scenario in {"reviewed", "off_grid"}:
        assert report["reviewed_play"] == {
            "sha256": sha256(excerpt.read_bytes()).hexdigest(),
            "input_sha256": digest,
            "range": [5, 90],
        }
        assert report["halves"] == [{"range": [5, 90], "selected_windows": 0}]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scenario", "reason"),
    [
        ("common", None),
        ("second_half_failed_controls", None),
        ("conflict", "distinct_validated_stitch_maps"),
        ("no_clock", "full_source_clock_unavailable"),
        ("incomplete_clock", "full_source_clock_mismatch"),
        ("wrong_clock_source", "full_source_clock_mismatch"),
        ("wrong_crossing_pts", "full_source_clock_mismatch"),
    ],
)
async def test_automatic_stitch_is_whole_source_or_abstains(
    tmp_path, monkeypatch, scenario, reason
):
    from video_grouper.inference import stitch_scout

    source = tmp_path / "native.mp4"
    source.write_bytes(b"Reolink native source")
    digest = sha256(source.read_bytes()).hexdigest()
    width, height = stitch_preflight.NATIVE_SIZE
    tick = Fraction(1, 90000)
    source_pts = [135 + i * 4500 + i % 3 for i in range(48)]
    clock_pts = source_pts.copy()
    if scenario == "incomplete_clock":
        clock_pts.pop()
    if scenario == "wrong_crossing_pts":
        clock_pts[9] += 1
    video = SimpleNamespace(width=width, height=height, time_base=tick, start_time=135)
    movie = SimpleNamespace(
        streams=SimpleNamespace(video=[video]), metadata={"camera_type": "reolink"}
    )
    monkeypatch.setattr(av, "open", lambda _: nullcontext(movie))
    monkeypatch.setattr(
        stitch_preflight,
        "_read_observations",
        lambda *_: (digest, {}, {i: source_pts[i] for i in range(0, 48, 4)}),
    )
    monkeypatch.setattr(
        stitch_preflight, "_active_ranges", lambda *_: [(4, 18), (25, 44)]
    )
    monkeypatch.setattr(stitch_scout, "find_crossings", lambda *_, **__: [])
    monkeypatch.setattr(
        stitch_scout,
        "select_crossings",
        lambda *_args, **_kwargs: [
            (SimpleNamespace(frame=i), None, None) for i in range(6)
        ],
    )
    monkeypatch.setattr(stitch_scout, "samples_for", lambda *_: [])
    monkeypatch.setattr(
        stitch_preflight,
        "_extract_samples",
        lambda *_: ({}, {9: source_pts[9], 31: source_pts[31]}),
    )

    def assess(_samples, _crops, *, start, **_):
        if start == 25 and scenario == "second_half_failed_controls":
            return {"evidence": {"fit_report": {"off_seam_matches": 4}}, "windows": []}
        dx = 12 if start == 25 and scenario == "conflict" else 9.8125
        row_map = {
            "seam_x": 3837,
            "half_width": 78,
            "join_width": 3,
            "rows": [188, 424],
            "edge_taper": [16, 16],
            "right_minus_left_px": [[188, dx, -5.7115], [423, dx, -5.7115]],
        }
        fit = {"status": "supported_local_proposal", "map": row_map}
        return {
            "evidence": {"fit_report": {"row_groups": [fit], "off_seam_matches": 0}},
            "windows": [{"start": start + 3, "end": start + 8, "map": row_map}],
        }

    def missing_clock(*_):
        raise OSError("Cannot read the native clock")

    monkeypatch.setattr(stitch_fit, "assess_windows", assess)
    monkeypatch.setattr(stitch_preflight, "_decode_source_pts", missing_clock)
    manifest = PipelineManifest.load_or_init(tmp_path, str(source), "render.mp4")
    for key, value in (
        ("detections_path", {"n_frames": len(source_pts)}),
        ("field_polygon_path", {"polygon": [[123, 456]] * 10}),
        ("phases_path", {}),
    ):
        path = tmp_path / f"{key}.json"
        path.write_text(json.dumps(value), encoding="utf-8")
        manifest.put(key, str(path))
    if scenario != "no_clock":
        path = tmp_path / "render-motion.json"
        path.write_text(
            json.dumps(
                {
                    "format": "render_motion/1",
                    "input_sha256": "0" * 64
                    if scenario == "wrong_clock_source"
                    else digest,
                    "source_size": [width, height],
                    "time_base": [tick.numerator, tick.denominator],
                    "safe_inset": [0, 0],
                    "frames": [
                        {"pts": pts, "sampling_affine": [[1, 0, 0], [0, 1, 0]]}
                        for pts in clock_pts
                    ],
                }
            ),
            encoding="utf-8",
        )
        manifest.put("render_motion_path", str(path))
    ctx = StepContext(group_dir=tmp_path, team_name=None, storage_path=tmp_path)
    assert await StitchPreflightStep(StitchPreflightConfig(enabled=True)).run(
        manifest, ctx
    )
    report = json.loads((tmp_path / "stitch-preflight-report.json").read_bytes())
    assert report["halves"][0]["validated_crossing_ranges"] == [[7, 12]]
    if scenario == "second_half_failed_controls":
        assert report["halves"][1]["fit_report"]["off_seam_matches"] == 4
        assert report["halves"][1]["validated_crossing_ranges"] == []
    if reason is not None:
        assert report["status"] == "abstained" and report["reason"] == reason
        assert manifest.get("render_stitch_path") is None
        assert not (tmp_path / "stitch-preflight-profile.json").exists()
        return

    assert report["status"] == "validated" and report["reason"] is None
    assert report["application"] == {
        "scope": "whole_source",
        "clock_source": "render_motion",
        "start_frame": 0,
        "end_frame_exclusive": len(source_pts),
        "first_pts": source_pts[0],
        "last_pts": source_pts[-1],
    }
    assert manifest.get("render_stitch_path") == str(
        tmp_path / "stitch-preflight-profile.json"
    )
    profile = json.loads((tmp_path / "stitch-preflight-profile.json").read_bytes())
    assert profile["coverage"] == "whole_source"
    assert profile["input_sha256"] == digest
    (window,) = profile["windows"]
    assert (window["start_frame"], window["ramp_frames"], window["pts"]) == (
        0,
        0,
        source_pts,
    )
    assert window["map"]["rows"] == [188, 424]


@pytest.mark.parametrize(
    ("config", "enabled"),
    [
        ({"enabled": True}, True),
        ({"enabled": False}, False),
        ({"enabled": "True"}, True),
        ({"enabled": "False"}, False),
        ({"enabled": "off"}, False),
        ({"enabled": "invalid"}, False),
        ({}, False),
    ],
)
def test_only_enabled_stitch_preflight_invalidates_crossing_only_cache(config, enabled):
    spec = StepSpec("stitch_preflight", "stitch_preflight", config)
    expected = {"type": spec.type, "config": config}
    if enabled:
        expected["revision"] = "whole_source"
    serialized = json.dumps(expected, sort_keys=True, separators=(",", ":"))
    assert fingerprint(spec) == "sha256:" + sha256(serialized.encode()).hexdigest()
