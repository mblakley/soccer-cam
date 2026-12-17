"""Guard one stitch map per recording and clock-exact native sampling.

A recording has a single stitch map. Match phases and halves play no part in
finding it: every seam crossing in the recording is evidence for the same map.
"""

import json
from contextlib import nullcontext
from fractions import Fraction
from hashlib import sha256
from types import SimpleNamespace

import av
import cv2
import numpy as np
import pytest

from video_grouper.inference import stitch_fit, stitch_match, stitch_scout
from video_grouper.inference.stitch_geometry import StitchGeometry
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


SIZE = (7680, 2160)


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


def _echoes(rows, delta_for):
    """Two spread-out moving features per sample, at the given displacement."""
    return [
        stitch_match._Match(
            row["id"],
            row["window_id"],
            (x, y),
            delta_for(row),
            0.9,
            np.zeros(1),
            True,
        )
        for row in rows
        for x, y in ((3830, 280), (3840, 340))
    ]


@pytest.mark.parametrize(
    ("scenario", "reason"),
    [
        ("quiet_controls", None),
        # A badge beside a sponsor mark repeats inside one shirt. It says
        # nothing about the seam because it is a different displacement.
        ("kit_repeats_at_another_displacement", None),
        ("same_displacement_off_seam", "displacement_also_found_away_from_seam"),
        ("holdout_failed", "crossings_disagree_on_one_map"),
        ("one_control", "insufficient_seam_controls"),
    ],
)
def test_map_needs_independent_holdout_and_its_own_displacement_at_the_seam(
    monkeypatch, scenario, reason
):
    samples, images = _trial()
    if scenario == "one_control":
        samples = [
            row
            for row in samples
            if row["kind"] != "off_seam" or row["control_of"] == "crossing-100"
        ]
    off_seam = {
        "kit_repeats_at_another_displacement": (19, 2),
        "same_displacement_off_seam": (10, -6),
    }.get(scenario, (30, 12))

    def measure(rows, *_):
        return [
            {
                "window": row["window_id"],
                "x": 3840,
                "y": 270 if row["id"].endswith("-0") else 350,
                "dx": 21
                if row["role"] == "check" and scenario == "holdout_failed"
                else 10,
                "dy": -6,
            }
            for row in rows
        ]

    monkeypatch.setattr(stitch_fit, "_measure", measure)
    monkeypatch.setattr(
        stitch_match,
        "_candidates",
        lambda rows, *_: _echoes(
            rows, lambda row: off_seam if row["kind"] == "off_seam" else (10, -6)
        ),
    )
    row_map, refused, report = stitch_fit.assess_recording(
        samples, images, start=0, end=600, seam_x=3840, size=SIZE
    )
    assert refused == reason
    assert set(report["fit_windows"]).isdisjoint(report["check_windows"])
    assert len(report["fit_windows"]) == 4 and len(report["check_windows"]) == 2
    if reason is not None:
        assert row_map is None
        return
    assert row_map["rows"] == [270, 351]
    assert [anchor[1:] for anchor in row_map["right_minus_left_px"]] == [[10, -6]] * 2
    assert report["fit"]["held_out"]["rmse_px"] < 1e-6
    assert len(report["displacement_controls"]["check"]["matching_windows"]) == 2
    assert report["displacement_controls"]["off_seam"]["matching_windows"] == []


@pytest.mark.parametrize(
    ("at_seam", "off_seam", "reason"),
    [
        (4, 1, None),
        (4, 2, "displacement_also_found_away_from_seam"),
        (2, 0, None),
        (1, 0, "displacement_not_repeated_at_the_seam"),
        (0, 0, "displacement_not_repeated_at_the_seam"),
    ],
)
def test_displacement_must_be_three_times_as_common_at_the_seam(
    monkeypatch, at_seam, off_seam, reason
):
    samples, images = _trial()
    rates = {
        "check": {"matching_windows": ["w"] * at_seam, "windows": 6},
        "off_seam": {"matching_windows": ["w"] * off_seam, "windows": 6},
    }
    row_map = {"rows": [270, 351]}
    monkeypatch.setattr(stitch_fit, "_measure", lambda *_: [])
    monkeypatch.setattr(
        stitch_fit,
        "fit_matches",
        lambda *_, **__: {"status": "supported", "map": row_map},
    )
    monkeypatch.setattr(stitch_fit, "_control_rates", lambda *_: rates)
    found, refused, _ = stitch_fit.assess_recording(
        samples, images, start=0, end=600, seam_x=3840, size=SIZE
    )
    assert refused == reason and (found is None) == (reason is not None)


@pytest.mark.parametrize("doubled_off_seam", [False, True])
def test_real_matcher_tells_a_seam_echo_from_one_that_is_everywhere(doubled_off_seam):
    """Paint one textured moving figure per sample and double it at (10, -6)."""
    samples, images = _trial()
    rng = np.random.default_rng(7)
    for row in samples:
        image = rng.integers(88, 92, (170, 290, 3), dtype=np.uint8)
        seam = row["seam_x"] = 3840 if row["kind"] != "off_seam" else 4160
        row["origin_xy"] = [seam - 130, 240]
        row["foreground_box"] = [seam - 60, 250, seam + 60, 400]
        if row["kind"] != "background":
            # Each crossing shows different clothes; frames of one share them.
            key = int(row["window_id"].split("-")[1]) + (row["kind"] == "off_seam")
            coarse = np.random.default_rng(key).integers(
                0, 255, (25, 5, 3), dtype=np.uint8
            )
            figure = cv2.resize(coarse, (20, 100), interpolation=cv2.INTER_CUBIC)
            x, y = 114, 30
            image[y : y + 100, x : x + 20] = figure
            if row["kind"] == "seam" or doubled_off_seam:
                image[y - 6 : y + 94, x + 20 : x + 30] = figure[:, 10:]
        images[row["id"]] = image
    row_map, reason, report = stitch_fit.assess_recording(
        samples, images, start=0, end=600, seam_x=3840, size=SIZE
    )
    if doubled_off_seam:
        assert row_map is None
        assert reason == "displacement_also_found_away_from_seam"
        return
    assert reason is None, report
    for _, dx, dy in row_map["right_minus_left_px"]:
        assert (dx, dy) == pytest.approx((10, -6), abs=0.5)


def _band(prefix, count, rows, delta):
    return [
        {"window": f"{prefix}{i}", "y": y, "dx": delta[0], "dy": delta[1]}
        for i in range(count)
        for y in rows
    ]


def test_separate_row_bands_share_one_map():
    far, near = (200, 240, 280), (600, 650, 700)
    train = _band("f", 4, far, (10, -6)) + _band("n", 4, near, (10.5, -6))
    check = _band("cf", 2, far, (10, -6)) + _band("cn", 2, near, (10.5, -6))
    fit = stitch_fit.fit_matches(train, check)
    assert fit["status"] == "supported" and fit["map"]["rows"] == [200, 701]
    assert len(fit["row_groups"]) == 2

    # A stray match in unsupported rows cannot stretch the map.
    stray = [{"window": "stray", "y": 1400, "dx": 30, "dy": 9}]
    assert stitch_fit.fit_matches(train + stray, check)["map"] == fit["map"]

    # Contradicting evidence between the bands refuses the map, whether it is
    # held out or too sparse to count as a band of its own.
    middle = _band("cm", 4, (430, 440), (28, 9))
    assert stitch_fit.fit_matches(train, check + middle)["status"] == "holdout_failed"
    middle = _band("m", 9, (430, 440), (28, 9))
    assert stitch_fit.fit_matches(train + middle, check)["status"] == "holdout_failed"

    # Bands that cannot share one map refuse it instead of yielding two.
    other = _band("cn", 2, near, (24, 4))
    refused = stitch_fit.fit_matches(train, _band("cf", 2, far, (10, -6)) + other)
    assert refused["status"] == "holdout_failed" and "map" not in refused


@pytest.mark.parametrize("phase", [0, 2])
def test_seek_uses_decoded_anchors_with_variable_frame_timing(tmp_path, phase):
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
        movie_path, None, "unused", (64, 48), tick, len(pts), clocks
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
        geometry = SimpleNamespace(
            width=64,
            height=48,
            crop=lambda bgr, b: bgr[b[1] : b[3], b[0] : b[2]].copy(),
        )
        crops, clock = _extract_samples(
            movie, video, samples, anchors, movie_path, geometry
        )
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
        _extract_samples(
            movie, movie.streams.video[0], samples, anchors, movie_path, geometry
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("enabled", "status", "reason"),
    [
        (False, "not_applicable", "automatic_preflight_disabled"),
        (True, "abstained", "missing_preflight_artifacts"),
    ],
)
async def test_missing_evidence_records_a_reason_and_unbinds_stale_map(
    tmp_path, monkeypatch, enabled, status, reason
):
    movie = SimpleNamespace(
        streams=SimpleNamespace(
            video=[SimpleNamespace(width=4096, height=1800, time_base=Fraction(1))]
        ),
    )
    monkeypatch.setattr(av, "open", lambda _: nullcontext(movie))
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
    assert receipt == {"status": status, "reason": reason}


@pytest.mark.asyncio
async def test_a_crop_outside_the_picture_never_costs_the_render(tmp_path, monkeypatch):
    def analyze(*_):
        StitchGeometry(3840, 1080).crop(
            np.zeros((1080, 3840, 3), np.uint8), (0, 9000, 200, 9200)
        )

    monkeypatch.setattr(stitch_preflight, "_analyze", analyze)
    manifest = PipelineManifest.load_or_init(
        tmp_path, str(tmp_path / "input.mp4"), str(tmp_path / "render.mp4")
    )
    ctx = StepContext(group_dir=tmp_path, team_name=None, storage_path=tmp_path)
    step = StitchPreflightStep(StitchPreflightConfig(enabled=True))
    assert await step.run(manifest, ctx)
    receipt = json.loads((tmp_path / "stitch-preflight-report.json").read_bytes())
    assert receipt == {
        "status": "abstained",
        "reason": "unusable_calibration_evidence",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scenario", "reason"),
    [
        ("sampled", "too_few_usable_crossings"),
        ("off_grid", "too_few_usable_crossings"),
        ("wrong_phase", "incomplete_person_observation_clock"),
        ("invalid_phase", "incomplete_person_observation_clock"),
        ("boolean_phase", "incomplete_person_observation_clock"),
        ("missing_anchor", "incomplete_person_observation_clock"),
        ("rounded_polygon", "missing_source_bound_person_observations"),
        ("wrong_source", "person_observation_source_sha256_mismatch"),
    ],
)
async def test_person_observations_are_bound_to_the_whole_recording(
    tmp_path, monkeypatch, scenario, reason
):
    group = tmp_path / "group"
    group.mkdir()
    source = group / "input.mp4"
    source.write_bytes(b"verified native source")
    digest = sha256(source.read_bytes()).hexdigest()
    if scenario == "wrong_source":
        source.write_bytes(b"different native source")
    width, height = SIZE
    tick = Fraction(1, 150_000)
    movie = SimpleNamespace(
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
    if scenario == "wrong_source":
        monkeypatch.setattr(
            stitch_scout,
            "select_crossings",
            lambda *_args, **_kwargs: [
                (SimpleNamespace(frame=i), None, None) for i in range(6)
            ],
        )
    manifest = PipelineManifest.load_or_init(
        group, str(source), str(group / "render.mp4")
    )
    manifest.put("field_polygon_path", str(field))
    manifest.put("detections_path", str(detections))
    config = StitchPreflightConfig(enabled=True)
    ctx = StepContext(group_dir=group, team_name=None, storage_path=tmp_path)
    assert await StitchPreflightStep(config).run(manifest, ctx)
    report = json.loads((group / "stitch-preflight-report.json").read_bytes())
    assert report["status"] == "abstained" and report["reason"] == reason
    assert manifest.get("render_stitch_path") is None
    if reason == "too_few_usable_crossings":
        assert report["range"] == [anchors[0], anchors[-1] + 1]
        assert report["crossing_centers"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scenario", "reason"),
    [
        ("no_phases", None),
        ("rejected_phases", None),
        ("validated_phases", None),
        ("no_supported_map", "crossings_disagree_on_one_map"),
        ("no_clock", "full_source_clock_unavailable"),
        ("incomplete_clock", "full_source_clock_mismatch"),
        ("wrong_clock_source", "full_source_clock_mismatch"),
        ("wrong_crossing_pts", "full_source_clock_mismatch"),
        # The map corrects at most 11.35 px, so a 12 px floor leaves it unused.
        ("below_floor", "within_alignment_floor"),
        # A map exactly at the floor is not applied either.
        ("at_floor", "within_alignment_floor"),
    ],
)
async def test_one_map_is_fitted_to_every_crossing_in_the_recording(
    tmp_path, monkeypatch, scenario, reason
):
    source = tmp_path / "native.mp4"
    source.write_bytes(b"Reolink native source")
    digest = sha256(source.read_bytes()).hexdigest()
    width, height = SIZE
    tick = Fraction(1, 90000)
    source_pts = [135 + i * 4500 + i % 3 for i in range(48)]
    clock_pts = source_pts.copy()
    if scenario == "incomplete_clock":
        clock_pts.pop()
    if scenario == "wrong_crossing_pts":
        clock_pts[9] += 1
    video = SimpleNamespace(width=width, height=height, time_base=tick, start_time=135)
    movie = SimpleNamespace(streams=SimpleNamespace(video=[video]))
    monkeypatch.setattr(av, "open", lambda _: nullcontext(movie))
    monkeypatch.setattr(
        stitch_preflight,
        "_read_observations",
        lambda *_: (
            digest,
            {i: np.zeros((0, 4)) for i in range(0, 48, 4)},
            {i: source_pts[i] for i in range(0, 48, 4)},
        ),
    )
    searched = []

    def find(_rows, _polygon, start, end, **_):
        searched.append((start, end))
        return []

    # Crossings before kickoff, at halftime and after the end all count.
    centers = [1, 9, 20, 23, 31, 46]
    monkeypatch.setattr(stitch_scout, "find_crossings", find)
    monkeypatch.setattr(
        stitch_scout,
        "select_crossings",
        lambda *_args, **_kwargs: [
            (SimpleNamespace(frame=i), None, None) for i in centers
        ],
    )
    monkeypatch.setattr(stitch_scout, "samples_for", lambda *_: [])
    monkeypatch.setattr(
        stitch_preflight,
        "_extract_samples",
        lambda *_: ({}, {9: source_pts[9], 31: source_pts[31]}),
    )

    row_map = {
        "seam_x": 3837,
        "half_width": 78,
        "join_width": 3,
        "rows": [188, 424],
        "edge_taper": [16, 16],
        "right_minus_left_px": [[188, 9.8125, -5.7115], [423, 9.8125, -5.7115]],
    }
    assessed = []

    def assess(_samples, _crops, *, start, end, seam_x, size):
        assessed.append((start, end))
        if scenario == "no_supported_map":
            return None, reason, {"fit": {"status": "holdout_failed"}}
        fit = {"status": "supported", "map": row_map}
        return row_map, None, {"echo_column": seam_x - 1.5, "fit": fit}

    def missing_clock(*_):
        raise OSError("Cannot read the native clock")

    monkeypatch.setattr(stitch_fit, "assess_recording", assess)
    monkeypatch.setattr(stitch_preflight, "_decode_source_pts", missing_clock)
    manifest = PipelineManifest.load_or_init(tmp_path, str(source), "render.mp4")
    times = {"kickoff": 0.5, "halftime": 0.9, "second_half": 1.2, "end": 2.0}
    for key, value in (
        ("detections_path", {"n_frames": len(source_pts)}),
        ("field_polygon_path", {"polygon": [[123, 456]] * 10}),
        *(
            [("phases_path", {"ok": scenario == "validated_phases", "times": times})]
            if scenario != "no_phases"
            else []
        ),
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
    largest = float(np.hypot(9.8125, 5.7115))
    floor = {"below_floor": 12.0, "at_floor": largest}.get(scenario, 1.5)
    config = StitchPreflightConfig(enabled=True, alignment_floor_px=floor)
    assert await StitchPreflightStep(config).run(manifest, ctx)
    report = json.loads((tmp_path / "stitch-preflight-report.json").read_bytes())
    assert assessed == [(0, 45)] and set(searched) == {(0, 45)}
    if scenario in ("below_floor", "at_floor"):
        assert report["alignment_floor"] == {
            "largest_offset_px": round(largest, 4),
            "floor_px": floor,
        }
    assert report["crossing_centers"] == centers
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
def test_only_enabled_stitch_preflight_invalidates_older_results(config, enabled):
    spec = StepSpec("stitch_preflight", "stitch_preflight", config)
    expected = {"type": spec.type, "config": config}
    if enabled:
        expected["revision"] = "recording_map_alignment_floor"
    serialized = json.dumps(expected, sort_keys=True, separators=(",", ":"))
    assert fingerprint(spec) == "sha256:" + sha256(serialized.encode()).hexdigest()


def _map(anchors, rows=(100, 500), seam=3838.5):
    return {"seam_x": seam, "rows": list(rows), "right_minus_left_px": anchors}


@pytest.mark.parametrize(
    ("anchors", "polygon", "largest"),
    [
        # One offset everywhere.
        ([[100, 1.2, 0.9], [499, 1.2, 0.9]], None, 1.5),
        # The worst row counts, not the typical one.
        ([[100, 0.1, 0.0], [499, 0.1, 3.0]], None, float(np.hypot(0.1, 3.0))),
        # Only field rows at the join count: here 200 to 300.
        (
            [[100, 0.0, 0.0], [499, 0.0, 4.0]],
            [[3000, 200], [4600, 200], [4600, 300], [3000, 300]],
            4.0 * 200 / 399,
        ),
        # A field outline that misses the join leaves the map's own rows.
        (
            [[100, 0.0, 0.0], [499, 0.0, 4.0]],
            [[0, 200], [100, 200], [100, 300], [0, 300]],
            4.0,
        ),
    ],
)
def test_largest_offset_is_the_worst_field_row_at_the_join(anchors, polygon, largest):
    outline = np.asarray(polygon or [[0, 0], [10, 0], [10, 10], [0, 10]], float)
    found = stitch_preflight.largest_offset(_map(anchors), outline)
    assert found == pytest.approx(largest, abs=1e-6)


def test_the_floor_defaults_to_one_and_a_half_pixels_and_is_never_negative():
    assert StitchPreflightConfig().alignment_floor_px == 1.5
    with pytest.raises(ValueError):
        StitchPreflightConfig(alignment_floor_px=-1)
