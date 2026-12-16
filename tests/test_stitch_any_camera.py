"""Stitch calibration works from pixels and people, never from the camera's name.

Every recording is measured on one 7680-wide scale. "Nothing to correct" needs
positive evidence; missing or unclear evidence stays an abstention.
"""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from video_grouper.inference import stitch_aligned, stitch_scan, stitch_scout
from video_grouper.inference.stitch_geometry import StitchGeometry
from video_grouper.pipeline.steps import stitch_preflight
from video_grouper.pipeline.steps.render_stitch import StitchMap, _Rejoin


@pytest.fixture(autouse=True)
def mock_file_system():  # noqa: PT004
    yield None


@pytest.fixture(autouse=True)
def mock_ffmpeg():  # noqa: PT004
    yield None


def test_every_size_is_measured_at_one_width_and_mapped_back():
    reolink, dahua = StitchGeometry(7680, 2160), StitchGeometry(4096, 1800)
    assert (reolink.size, reolink.expected_seam) == ((7680, 2160), 3838.5)
    assert (dahua.size, dahua.expected_seam) == ((7680, 3375), 3840)

    row_map = {
        "seam_x": 3838.5,
        "half_width": 78,
        "join_width": 3,
        "rows": [600, 1500],
        "edge_taper": [16, 16],
        "right_minus_left_px": [[600, 15, -6], [1499, 7.5, -3]],
    }
    assert reolink.source_map(row_map) is row_map
    native = dahua.source_map(row_map)
    k = 7680 / 4096
    assert native["seam_x"] == pytest.approx(3838.5 / k)
    assert native["rows"] == [320, 800]
    assert native["right_minus_left_px"] == [[320, 8, -3.2], [799, 4.0039, -1.6016]]
    _Rejoin(StitchMap.model_validate(native), 4096, 1800)


def test_a_crop_lands_where_resizing_the_whole_frame_would_put_it():
    noise = np.random.default_rng(1).integers(0, 255, (180, 409, 3), dtype=np.uint8)
    image = cv2.GaussianBlur(noise, (0, 0), 2)
    geometry = StitchGeometry(409, 180)
    whole = cv2.resize(image, geometry.size, interpolation=cv2.INTER_CUBIC)
    for box in ((0, 0, 300, 200), (3000, 1000, 3229, 1400), (7400, 3100, 7680, 3380)):
        x0, y0, x1, y1 = box
        difference = cv2.absdiff(geometry.crop(image, box), whole[y0:y1, x0:x1])
        assert difference.mean() < 0.6


@pytest.mark.parametrize(
    ("stride", "phase", "accepted"),
    [(1, 0, True), (2, 1, True), (4, 3, True), (5, 4, True), (5, 5, False)],
)
def test_the_person_clock_uses_the_stride_the_detector_recorded(
    stride, phase, accepted
):
    from fractions import Fraction

    from video_grouper.inference.world_geometry import polygon_sha256

    polygon = np.tile([12.5, 98.25], (10, 1))
    frames = range(phase, 60, stride)
    detections = {
        "schema": "candidates/2",
        "src_w": 4096,
        "src_h": 1800,
        "stride": stride,
        "sample_phase": phase,
        "n_frames": 60,
        "input_binding": {
            "video_sha256": "a" * 64,
            "polygon_sha256": polygon_sha256(polygon),
        },
        "people": {str(i): [] for i in frames},
        "people_pts": {str(i): 40 * i for i in frames},
        "time_base": [1, 1000],
    }

    def read():
        return stitch_preflight._read_observations(
            detections, polygon, Fraction(1, 1000), (4096, 1800)
        )

    if accepted:
        assert list(read()[2]) == list(frames)
    else:
        with pytest.raises(ValueError, match="incomplete_person_observation_clock"):
            read()


class _FakeRecording:
    geometry = StitchGeometry(4096, 1800)

    def __init__(self, fits, elsewhere=None, aligned=False):
        self.fits, self.elsewhere, self.aligned = fits, elsewhere, aligned
        self.asked_alignment = False

    def crossings(self, column):
        return [column]

    def fit(self, column, crossings):
        assert crossings == [column]
        return self.fits[column]

    def scan(self):
        return self.elsewhere, {"people": 100}

    def alignment(self, column, crossings):
        self.asked_alignment = True
        return self.aligned, {"jump_windows": [20, 20]}


_ENOUGH, _FEW = list(range(6)), [1, 2]
_NOTHING = (_ENOUGH, None, "insufficient_independent_crossing_evidence", {})


@pytest.mark.parametrize(
    ("recording", "found", "status", "reason"),
    [
        (_FakeRecording({3840: (_ENOUGH, {"map": 1}, None, {})}), True, None, None),
        (
            _FakeRecording(
                {3840: _NOTHING, 2500: (_ENOUGH, {"map": 2}, None, {})}, 2500
            ),
            True,
            None,
            None,
        ),
        (
            _FakeRecording({3840: _NOTHING}, aligned=True),
            False,
            "not_applicable",
            "no_stitch_misalignment_found",
        ),
        # Unclear evidence is never reported as aligned.
        (
            _FakeRecording({3840: _NOTHING}),
            False,
            "abstained",
            "insufficient_independent_crossing_evidence",
        ),
        (
            _FakeRecording(
                {3840: (_FEW, None, "too_few_usable_crossings", None)}, aligned=True
            ),
            False,
            "abstained",
            "too_few_usable_crossings",
        ),
        (
            _FakeRecording(
                {
                    3840: _NOTHING,
                    2500: (_ENOUGH, None, "crossings_disagree_on_one_map", {}),
                },
                2500,
                aligned=True,
            ),
            False,
            "abstained",
            "crossings_disagree_on_one_map",
        ),
    ],
)
def test_only_positive_evidence_reports_nothing_to_correct(
    recording, found, status, reason
):
    report = {"status": "abstained"}
    row_map = stitch_preflight._find_map(recording, report)
    assert (row_map is not None) == found
    if not found:
        assert (report["status"], report["reason"]) == (status, reason)


def _walkers(count, kind, *, shift=(0, 0), blend=1, column=200):
    """People in different clothes walking across a join with a known offset."""
    samples, frames = [], {}
    for person in range(count):
        rng = np.random.default_rng(1000 * (kind == "elsewhere") + person)
        cloth = cv2.resize(
            rng.integers(0, 255, (34, 16, 3), dtype=np.uint8),
            (80, 170),
            interpolation=cv2.INTER_CUBIC,
        )
        cloth = cv2.cvtColor(cloth, cv2.COLOR_BGR2GRAY)
        direction = 1 if person % 2 else -1
        for ordinal, step in enumerate(range(-12, 13)):
            scene = np.full((240, 401), 110, dtype=np.uint8)
            x = column - 40 + direction * step * 6
            scene[35:205, x : x + 80] = cloth
            moved = cv2.warpAffine(
                scene, np.float32([[1, 0, shift[0]], [0, 1, shift[1]]]), (401, 240)
            )
            right = np.clip((np.arange(401) - column + blend) / (2 * blend), 0, 1)
            image = np.rint(scene * (1 - right) + moved * right).astype(np.uint8)
            key = f"{kind}-{person}-{ordinal}"
            samples.append(
                {
                    "id": key,
                    "window_id": f"{kind}-{person}",
                    "kind": kind,
                    "frame": ordinal,
                    "column": column,
                    "box": [x, 35, x + 80, 205],
                }
            )
            frames[key] = image
    return samples, frames


@pytest.mark.parametrize(
    ("people", "shift", "blend", "aligned"),
    [
        (14, (0, 0), 1, True),
        (14, (3, -2), 1, False),
        (14, (3, -2), 40, False),
        (14, (7, -5), 1, False),
        (14, (7, -5), 40, False),
        # Too few people passing is unclear, however well they line up.
        (8, (0, 0), 1, False),
    ],
)
def test_alignment_needs_enough_people_and_neither_a_jump_nor_lost_detail(
    people, shift, blend, aligned
):
    seam, seam_frames = _walkers(people, "passing", shift=shift, blend=blend)
    away, away_frames = _walkers(14, "elsewhere")
    result, report = stitch_aligned.assess_alignment(
        seam + away, seam_frames | away_frames
    )
    assert result == aligned, report


@pytest.mark.parametrize("seam", [2300, None])
def test_the_scan_names_a_misaligned_column_and_never_invents_one(seam):
    """The same people with and without a join; kit repeats inside each of them."""
    size = (4000, 700)
    samples, frames = [], {}
    for person in range(60):
        rng = np.random.default_rng(person)
        x = 300 + (person * 211) % 3300 if person % 4 else 2255 + person % 30
        cloth = cv2.resize(
            rng.integers(0, 255, (30, 6, 3), dtype=np.uint8),
            (60, 160),
            interpolation=cv2.INTER_CUBIC,
        )
        # Two equal badges, a different distance apart on every person.
        badge = rng.integers(0, 255, (14, 14, 3), dtype=np.uint8)
        gap = 16 + person % 14
        cloth[40:54, 5:19] = cloth[40:54, 5 + gap : 19 + gap] = badge
        ground = rng.integers(86, 94, (*size[::-1], 3), dtype=np.uint8)
        scene = ground.copy()
        scene[200:360, x : x + 60] = cloth
        if seam is not None:
            moved = np.roll(scene, (-6, 10), axis=(0, 1))
            right = np.clip((np.arange(size[0]) - seam + 40) / 80, 0, 1)[None, :, None]
            scene = np.rint(scene * (1 - right) + moved * right).astype(np.uint8)
        for kind, image, frame in (
            ("person", scene, person * 50),
            ("background", ground, person * 50 + 12),
        ):
            x0, x1 = x - 40, x + 101
            key = f"{person}-{kind}"
            samples.append(
                {
                    "id": key,
                    "window_id": f"scan-{person}",
                    "frame": frame,
                    "time_s": frame / 25,
                    "kind": kind,
                    "seam_x": x + 30.0,
                    "origin_xy": [x0, 176],
                    "foreground_box": [x, 200, x + 60, 360],
                    "width": x1 - x0,
                    "height": 208,
                }
            )
            frames[key] = image[176:384, x0:x1].copy()
    column, evidence = stitch_scan.propose_column(samples, frames)
    if seam is None:
        assert column is None, evidence
    else:
        assert column == pytest.approx(seam, abs=32), evidence


def test_crossings_are_found_at_any_column_and_stride():
    polygon = np.float32([[0, 0], [7680, 0], [7680, 3000], [0, 3000]])
    for stride in (4, 5, 8):
        rows = {
            g: np.array([[900 + 4.0 * g, 1000, 960 + 4.0 * g, 1200]])
            for g in range(0, 400, stride)
        }
        found = stitch_scout.find_crossings(
            rows, polygon, 0, 397, seam_x=1800, stride=stride
        )
        assert found and all(abs(c.box[[0, 2]].mean() - 1800) < 22 for c in found)


def test_a_rotated_recording_has_its_own_reason(tmp_path, monkeypatch):
    import asyncio
    import json

    from video_grouper.pipeline.base import StepContext
    from video_grouper.pipeline.manifest import PipelineManifest
    from video_grouper.utils.video_rotation import refuse_rotated

    def analyze(*_):
        refuse_rotated(SimpleNamespace(rotation=180), "upside-down.mp4")

    monkeypatch.setattr(stitch_preflight, "_analyze", analyze)
    manifest = PipelineManifest.load_or_init(tmp_path, "in.mp4", "out.mp4")
    step = stitch_preflight.StitchPreflightStep(
        stitch_preflight.StitchPreflightConfig(enabled=True)
    )
    ctx = StepContext(group_dir=tmp_path, team_name=None, storage_path=tmp_path)
    assert asyncio.run(step.run(manifest, ctx))
    report = json.loads((tmp_path / "stitch-preflight-report.json").read_bytes())
    assert report == {
        "status": "abstained",
        "reason": "rotated_recording_not_supported",
    }
