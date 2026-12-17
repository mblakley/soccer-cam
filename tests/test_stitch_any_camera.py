"""Stitch calibration works from pixels and people, never from the camera's name.

Every recording is measured on one 7680-wide scale. "Nothing to correct" needs
positive evidence; missing or unclear evidence stays an abstention.
"""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from video_grouper.inference import (
    stitch_aligned,
    stitch_join,
    stitch_scan,
    stitch_scout,
)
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
    assert (dahua.size, dahua.expected_seam) == ((7680, 3375), 3839.5)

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
    assert dahua.to_working(native["seam_x"]) == pytest.approx(3838.5)
    assert native["rows"] == [320, 800]
    top, bottom = native["right_minus_left_px"]
    assert top == pytest.approx([320, 8, -3.2], abs=0.01)
    assert bottom == pytest.approx([799, 4, -1.6], abs=0.01)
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
    def __init__(self, fits, *, size=(7680, 2160), join=None, scan=None, verdict=None):
        self.geometry = StitchGeometry(*size)
        self.fits, self.sharp, self.elsewhere = fits, join, scan
        self.verdict = verdict

    def join(self):
        return self.sharp, {}

    def crossings(self, column):
        return [column]

    def fit(self, column, crossings):
        assert crossings == [column]
        return self.fits[column]

    def scan(self):
        return self.elsewhere, {"people": 100}

    def alignment(self, column, crossings):
        assert crossings == [column]
        return self.verdict, {"people": [20, 20]}


_ENOUGH, _FEW = list(range(6)), [1, 2]
_NOTHING = (_ENOUGH, None, "insufficient_independent_crossing_evidence", {})
_REFUSED = (_ENOUGH, None, "crossings_disagree_on_one_map", {})
_DAHUA = (4096, 1800)


def _mapped(name, echo_column=None):
    return _ENOUGH, {"map": name}, None, {"echo_column": echo_column}


@pytest.mark.parametrize(
    ("recording", "row_map", "status", "reason"),
    [
        (_FakeRecording({3838.5: _mapped("known")}), "known", "abstained", None),
        (
            _FakeRecording(
                {3839.5: _NOTHING, 2500: _mapped("scan")}, size=_DAHUA, scan=2500
            ),
            "scan",
            "abstained",
            None,
        ),
        (
            _FakeRecording({3838.5: _NOTHING}, verdict="aligned"),
            None,
            "not_applicable",
            "no_stitch_misalignment_found",
        ),
        (
            _FakeRecording({3838.5: _NOTHING}, verdict="too_small_to_see"),
            None,
            "not_applicable",
            "stitch_misalignment_too_small_to_see",
        ),
        # Unclear evidence is never reported as aligned.
        (
            _FakeRecording({3838.5: _NOTHING}),
            None,
            "abstained",
            "insufficient_independent_crossing_evidence",
        ),
        (
            _FakeRecording(
                {3838.5: (_FEW, None, "too_few_usable_crossings", None)},
                verdict="aligned",
            ),
            None,
            "abstained",
            "too_few_usable_crossings",
        ),
        (
            _FakeRecording(
                {3839.5: _NOTHING, 2500: _REFUSED},
                size=_DAHUA,
                scan=2500,
                verdict="aligned",
            ),
            None,
            "abstained",
            "crossings_disagree_on_one_map",
        ),
        # A known join is never moved to another column.
        (
            _FakeRecording({3838.5: _REFUSED, 2500: _mapped("scan")}, scan=2500),
            None,
            "abstained",
            "crossings_disagree_on_one_map",
        ),
        # A blended join found near a guess is fitted again where it really is.
        (
            _FakeRecording(
                {3839.5: _mapped("guess", 3825.0), 3825.0: _mapped("real")},
                size=_DAHUA,
            ),
            "real",
            "abstained",
            None,
        ),
        # Nothing is called aligned at a join that was not located.
        (
            _FakeRecording({3839.5: _NOTHING}, size=_DAHUA, verdict="aligned"),
            None,
            "abstained",
            "stitch_join_not_found",
        ),
        # A sharp join is measured where it is and never fitted.
        (
            _FakeRecording({}, size=_DAHUA, join=2038.5),
            None,
            "abstained",
            "sharp_join_not_shown_to_be_aligned",
        ),
        (
            _FakeRecording({}, size=_DAHUA, join=2038.5, verdict="too_small_to_see"),
            None,
            "not_applicable",
            "stitch_misalignment_too_small_to_see",
        ),
    ],
)
def test_only_positive_evidence_reports_nothing_to_correct(
    recording, row_map, status, reason
):
    report = {"status": "abstained"}
    found = stitch_preflight._find_map(recording, report)
    assert (found and found["map"]) == row_map
    assert (report["status"], report["reason"]) == (status, reason)
    if recording.sharp:
        assert report["seam_x"] == pytest.approx(2039 * 1.875 - 0.5)


@pytest.mark.parametrize("kind", ["cut", "blend", "single_lens"])
def test_a_sharp_join_is_told_from_posts_and_codec_blocks(kind):
    columns = np.arange(800)
    share = {
        "cut": (columns > 383).astype(float),
        "blend": np.clip((columns - 343) / 80, 0, 1),
        "single_lens": np.zeros(800),
    }[kind]
    contrasts = []
    for frame in range(12):
        noise = np.random.default_rng(frame).integers(60, 190, (2, 400, 800))
        left, right = (
            cv2.GaussianBlur(half.astype(np.float32), (0, 0), 1.5) for half in noise
        )
        image = left * (1 - share) + right * share
        image += 2.0 * (columns // 8 % 2)  # block edges
        image[60:200, 600:606] = 235  # a post
        contrasts.append(stitch_join.column_contrast(image.clip(0, 255)))
    column, evidence = stitch_join.find_join(contrasts)
    assert column == (383.5 if kind == "cut" else None), evidence


def _walkers(
    count, kind, *, shift=(0, 0), blend=1, column=200, shift_at=None, cells=(34, 16)
):
    """People in different clothes walking across a join with a known offset."""
    samples, frames = [], {}
    for person in range(count):
        if shift_at is not None:
            shift = shift_at(person)
        rng = np.random.default_rng(1000 * (kind == "elsewhere") + person)
        cloth = cv2.resize(
            rng.integers(0, 255, (*cells, 3), dtype=np.uint8),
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
                    "bounds": [0, person * 40, 401, person * 40 + 240],
                    "box": [x, 35, x + 80, 205],
                }
            )
            frames[key] = image
    return samples, frames


@pytest.mark.parametrize(
    ("people", "shift", "blend", "verdict"),
    [
        (27, (0, 0), 1, "aligned"),
        (27, (3, -2), 1, None),
        (27, (3, -2), 40, None),
        (27, (7, -5), 1, None),
        (27, (7, -5), 40, None),
        # Too few people passing is unclear, however well they line up.
        (8, (0, 0), 1, None),
        (20, (0, 0), 1, None),
        (27, (0, 0.9), 1, "too_small_to_see"),
        # Under the limit as read, but the reading may be low.
        (27, (0, 1.6), 1, None),
    ],
)
def test_alignment_needs_enough_people_and_neither_a_jump_nor_lost_detail(
    people, shift, blend, verdict
):
    seam, seam_frames = _walkers(people, "passing", shift=shift, blend=blend)
    away, away_frames = _walkers(14, "elsewhere")
    result, report = stitch_aligned.assess_alignment(
        seam + away, seam_frames | away_frames, (0, 1400)
    )
    assert result == verdict, report


def test_an_offset_visible_at_some_rows_is_never_too_small_to_see():
    """Most rows are under the limit, and so is the typical person."""
    seam, seam_frames = _walkers(
        27, "passing", shift_at=lambda person: (0, 0.9 if person < 18 else 1.4)
    )
    away, away_frames = _walkers(14, "elsewhere")
    result, report = stitch_aligned.assess_alignment(
        seam + away, seam_frames | away_frames, (0, 1400)
    )
    assert result is None, report
    assert [row["unseen"] for row in report["by_rows"]] == [True, True, False]


@pytest.mark.parametrize("shift", [(16, 0), (28, 0), (20, 10), (0, 40)])
def test_a_cut_too_large_to_track_is_never_too_small_to_see(shift):
    """Fine cloth, where every tracker stays behind and reads the same small jump."""
    cells = (56, 27)
    seam, seam_frames = _walkers(27, "passing", shift=shift, cells=cells)
    away, away_frames = _walkers(14, "elsewhere", cells=cells)
    result, report = stitch_aligned.assess_alignment(
        seam + away, seam_frames | away_frames, (0, 1400)
    )
    assert result is None, report


def test_people_on_one_touchline_do_not_speak_for_the_whole_join():
    seam, seam_frames = _walkers(27, "passing")
    away, away_frames = _walkers(14, "elsewhere")
    result, report = stitch_aligned.assess_alignment(
        seam + away, seam_frames | away_frames, (0, 9000)
    )
    assert result is None and report["pitch_rows_covered"] < 0.1, report
    assert "by_rows" not in report


def test_rows_are_judged_by_the_length_of_the_offset_and_never_cancel_out():
    away, heights = np.zeros((20, 2)), np.arange(27)
    opposite = np.repeat([[0, 0.6], [0, 0], [0, -0.6]], 9, axis=0)
    unseen, rows = stitch_aligned._unseen(opposite, heights, away)
    assert unseen and [row["offset"] for row in rows] == [True, False, True]
    diagonal = np.full((27, 2), 0.95)
    assert not stitch_aligned._unseen(diagonal, heights, away)[0]


class _FakeMovie:
    """Frames that are brighter from source column 1016 on."""

    start = 0

    def seek(self, pts, **_):
        self.start = pts

    def decode(self, video):
        image = np.random.default_rng(0).integers(0, 60, (540, 2048, 3), np.uint8)
        image[:, 1016:] += 120
        for pts in range(self.start, 400):
            yield SimpleNamespace(
                pts=pts,
                time_base=video.time_base,
                rotation=0,
                to_ndarray=lambda format: image if format == "bgr24" else image[..., 0],
            )


def test_a_join_is_located_and_its_column_reaches_the_measurement(monkeypatch):
    """The real recording class, from decoded frames to the samples it measures."""
    frames = range(0, 400, 4)
    people = {g: np.array([[700 + 1.6 * g, 200, 716 + 1.6 * g, 260]]) for g in frames}
    recording = stitch_preflight._Recording(
        _FakeMovie(),
        SimpleNamespace(time_base=1),
        "a.mp4",
        StitchGeometry(2048, 540),
        np.array([[0, 100], [2048, 100], [2048, 500], [0, 500]], dtype=float),
        people,
        {g: g for g in frames},
    )
    assert recording.join()[0] == 1015.5
    seen = {}

    def assess(samples, crops, pitch):
        seen.update(samples=samples, crops=crops, pitch=pitch)
        return None, {}

    monkeypatch.setattr(stitch_aligned, "assess_alignment", assess)
    column = recording.geometry.to_working(1015.5)
    recording.alignment(column, recording.crossings(column))
    assert seen["pitch"] == pytest.approx((375, 1875))
    assert {row["kind"] for row in seen["samples"]} == {"passing", "elsewhere"}
    for row in seen["samples"]:
        x0, y0, x1, y1 = row["bounds"]
        crop = seen["crops"][row["id"]]
        assert crop.shape == (y1 - y0, x1 - x0)
        if row["kind"] == "passing":
            level = crop.mean(axis=0)
            halfway = (level[:150].mean() + level[-150:].mean()) / 2
            step = np.flatnonzero(level > halfway)[0] - 0.5
            assert step == pytest.approx(row["column"], abs=1)


@pytest.mark.parametrize("edges", [(380, 392), (100, 101)])
def test_a_tall_post_or_a_border_is_not_a_join(edges):
    contrasts = []
    for frame in range(12):
        image = np.random.default_rng(frame).integers(100, 140, (400, 800))
        image[40:330, edges[0] : edges[1]] = 0
        image[:, :30] = 0
        contrasts.append(stitch_join.column_contrast(image))
    assert stitch_join.find_join(contrasts)[0] is None
    assert stitch_join.find_join([])[0] is None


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
