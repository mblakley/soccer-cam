"""Guard: every PyAV decode entry point must be classified for display rotation.

Some games are rotated: the file stores upside-down pixels plus a display-matrix tag
(``game.json`` ``video_rotation`` = -180). cv2 applies the tag; PyAV does not. A PyAV decode of
such a game that skips rotation puts every detection, label and polygon in the wrong frame while
every hash still matches (DECISIONS 2026-06-26 and 2026-12-06; CLAUDE.md "Rotated games").

This test fails when a file that calls ``av.open(`` is not listed below, so a new decode path
cannot land without someone stating how it treats rotation. Statuses:

- ``handles``    frames come back upright: the file or game.json rotation is applied
                 (``iter_frames_from_segments`` / ``apply_display_rotation`` /
                 ``frame_rotation``); the file must reference it.
- ``refuses``    product step that cannot honour a tag: calls ``refuse_rotated`` so a tagged
                 file stops with RotatedVideoError instead of producing wrong output.
- ``autodetect`` orientation is voted from in-field players, not read from the tag.
- ``no-pixels``  opens the file for size, duration, audio or a remux only.

There is no "known gap" status: a path that decodes pixels either handles or refuses.
The one helper is ``video_grouper/utils/video_rotation.py``.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCAN = ("video_grouper", "training")
OPEN_RE = re.compile(r"\bav\.open\(")
HANDLER_MARKERS = (
    "iter_frames_from_segments",
    "apply_display_rotation",
    "resolve_video_rotation",
    "video_rotation",
    "frame_rotation",
)

DECODE_PATHS: dict[str, str] = {
    # handles
    "video_grouper/utils/video_rotation.py": "handles",
    "training/data_prep/segment_decode.py": "handles",
    "training/data_prep/warped_dataset.py": "handles",
    "training/data_prep/heatmap_dataset.py": "handles",
    "training/data_prep/extract_frames.py": "handles",
    "training/data_prep/tile_laptop.py": "handles",
    "training/data_prep/warped_pack.py": "handles",
    "training/experiments/perspective_warp.py": "handles",
    "training/cli/build_viewport_label_queue.py": "handles",
    "training/cli/dump_game_candidates.py": "handles",
    "training/cli/inject_set_candidates.py": "handles",
    "training/cli/render_camera_path.py": "handles",
    "training/cli/clip_render.py": "handles",
    "training/cli/generate_field_outline_labels.py": "handles",
    "training/field_edit_v2.py": "handles",
    # refuses
    "video_grouper/inference/ball_detector.py": "refuses",
    "video_grouper/pipeline/steps/field_detect.py": "refuses",
    "video_grouper/pipeline/steps/fanout.py": "refuses",
    "video_grouper/pipeline/steps/motion_analysis.py": "refuses",
    "video_grouper/pipeline/steps/render.py": "no-pixels",
    "video_grouper/pipeline/steps/render_video.py": "refuses",
    "video_grouper/pipeline/steps/stitch_correct.py": "refuses",
    "training/experiments/tile_gate/build_dataset.py": "refuses",
    "training/experiments/tile_gate/infer_games.py": "refuses",
    "training/experiments/hare/film_output.py": "refuses",
    "training/experiments/hare/product_step.py": "no-pixels",
    "training/experiments/hare/product_players.py": "refuses",
    "training/experiments/hare/film_cpu.py": "refuses",
    "training/experiments/hare/clip_film.py": "refuses",
    "training/experiments/hare/moment_films.py": "refuses",
    "training/experiments/hare/compare_film.py": "refuses",
    "video_grouper/pipeline/steps/stitch_preflight.py": "refuses",
    "video_grouper/web/stitch_calibration.py": "refuses",
    # refuses-inline: runs against a pinned older product checkout that has no refuse_rotated
    "training/worker/fop/bseg_run.py": "refuses-inline",
    # autodetect
    "video_grouper/inference/phase_detector.py": "autodetect",
    "training/data_prep/phase_detect.py": "autodetect",
    "training/experiments/hare/shake_cost.py": "refuses",
    # no-pixels
    "video_grouper/task_processors/phase_game_start.py": "no-pixels",
    "video_grouper/task_processors/video_processor.py": "no-pixels",
    "video_grouper/utils/youtube_upload.py": "no-pixels",
    "video_grouper/utils/ffmpeg_utils.py": "no-pixels",
    "video_grouper/pipeline/steps/plan_camera.py": "no-pixels",
    "training/cli/concat_video_parts.py": "no-pixels",
    "training/experiments/hare/mark_groups.py": "no-pixels",
    "training/experiments/hare/game_table.py": "no-pixels",
    # reads packet times; refuses a rotated game by its game.json
    "training/experiments/hare/release_check.py": "no-pixels",
}
VALID = {"handles", "refuses", "refuses-inline", "autodetect", "no-pixels"}


def _decoders() -> set[str]:
    found = set()
    for top in SCAN:
        for p in (ROOT / top).rglob("*.py"):
            for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                s = line.lstrip()
                if not s.startswith("#") and OPEN_RE.search(line):
                    found.add(p.relative_to(ROOT).as_posix())
                    break
    return found


def test_every_av_decode_path_is_classified():
    unlisted = sorted(_decoders() - DECODE_PATHS.keys())
    assert not unlisted, (
        f"New PyAV decode path(s) {unlisted}: PyAV ignores the display-rotation tag that some "
        "games carry. Decode through training.data_prep.segment_decode.iter_frames_from_segments "
        "(or video_grouper.utils.video_rotation.apply_display_rotation), or call refuse_rotated "
        "rotated inputs, then add the file to DECODE_PATHS in this test. See CLAUDE.md 'Rotated games'."
    )


def test_decode_path_table_is_current():
    stale = sorted(set(DECODE_PATHS) - _decoders())
    assert not stale, f"No longer call av.open(; remove from DECODE_PATHS: {stale}"
    bad = {k: v for k, v in DECODE_PATHS.items() if v not in VALID}
    assert not bad, f"unknown status: {bad}"


def test_no_decoder_reads_the_stale_needs_flip_flag():
    """cv2 decoders (training tasks) never call av.open, so the table above cannot see them: the
    registry's needs_flip is wrong both ways (DECISIONS 2026-12-06). Rotation comes from
    game.json video_rotation through video_grouper.utils.video_rotation."""
    allowed = {
        "training/data_prep/game_registry.py",  # writes the legacy field
        "training/pipeline/registry.py",  # stores it
        "training/pipeline/migrate.py",
        "training/data_prep/mass_tile.py",  # log line only
    }
    offenders = []
    for p in (ROOT / "training").rglob("*.py"):
        rel = p.relative_to(ROOT).as_posix()
        if rel in allowed:
            continue
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if not s.startswith("#") and re.search(
                r"""get\(["']needs_flip|\[["']needs_flip["']\]|flip\s*=\s*needs_flip|if needs_flip""",
                s,
            ):
                offenders.append(f"{rel}: {s}")
    assert not offenders, "stale flip logic; use video_rotation: " + "; ".join(
        offenders
    )


def test_handles_entries_really_reference_rotation():
    for rel, status in DECODE_PATHS.items():
        if status not in ("handles", "refuses", "refuses-inline"):
            continue
        text = (ROOT / rel).read_text(encoding="utf-8", errors="ignore")
        if status == "refuses-inline":
            # Files run against a pinned older checkout can't import the helper: they must read
            # the stream's rotation themselves and have a fail/raise path.
            assert ".rotation" in text and ("fail(" in text or "raise " in text), (
                f"{rel} is marked 'refuses-inline' but does not read the stream rotation "
                "and fail on it"
            )
            continue
        if rel == "training/experiments/hare/film_cpu.py":
            # The runner owns the container. SingleDecode checks every decoded
            # frame before calibration, tracking, or output can consume it.
            assert "SingleDecode(" in text and ".decode(" not in text
            text = (ROOT / "training/experiments/hare/single_decode.py").read_text(
                encoding="utf-8"
            )
            assert "refuse_rotated(frame," in text
        markers = ("refuse_rotated",) if status == "refuses" else HANDLER_MARKERS
        assert any(m in text for m in markers), (
            f"{rel} is marked '{status}' but references no rotation helper"
        )


def test_render_decodes_only_through_its_rotation_check():
    """render.py opens its source through render_video and must decode packets
    with native_frames, which refuses a rotation tag."""
    text = (ROOT / "video_grouper/pipeline/steps/render.py").read_text(encoding="utf-8")
    assert "native_frames(" in text
    other = [line for line in text.splitlines() if ".decode(" in line]
    assert all("AudioFrame" in line for line in other), other
