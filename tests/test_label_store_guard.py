"""Guard: ball labels are read and written in one place (``training/docs/LABELS.md``).

``training/data_prep/game_sidecars.py`` owns the game file (``ball_labels.jsonl``) and the labelling
sets' answers: a person's rows only unless a caller names other sources, last row per frame wins,
and no row is written without ``src``. A second parser drifts from those rules silently.

This test fails when a file names a label file, or reads a label row's verdict field, and is not
listed below. Statuses:

- ``owner``        the shared module.
- ``reader``       reads labels through the shared module; the file must call it.
- ``trainer``      a reader that builds training data: it must require ``--holdout``.
- ``trainer-of-derived`` trains on data derived from labels: it must require ``--holdout``.
- ``writer``       appends to game files through ``append_label_rows``.
- ``inbox``        the labelling server: writes and serves one set's own answers.
- ``other-store``  its ``labels.json`` or verdicts are not ball labels in either store.
- ``names-only``   mentions a label file without opening it.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCAN = ("video_grouper", "training")
# a label file by name, or a ball-label verdict read off a row
LABEL_RE = re.compile(
    r"""ball_labels|labels\.json|\.get\(["']a["']\)|\[["']a["']\]"""
    r"""|(?:get\(["']action["']\)|\[["']action["']\])\s*(?:==|!=|in )\s*[("']"""
)
SHARED_CALLS = re.compile(
    r"\b(label_verdicts|load_human_labels|load_human_ball_sizes|read_set_answers"
    r"|set_ball_positions|read_label_rows)\("
)

LABEL_PATHS: dict[str, str] = {
    "training/data_prep/game_sidecars.py": "owner",
    "training/annotation_server.py": "inbox",
    "training/cli/merge_label_sets.py": "writer",
    "training/cli/b_arm_score.py": "reader",
    "training/cli/b_candidate_crops.py": "trainer",
    "training/cli/build_human_crops.py": "trainer",
    "training/cli/build_viewport_label_queue.py": "reader",
    "training/cli/eval_detector.py": "reader",
    "training/cli/far_upscale_measure.py": "reader",
    "training/cli/plan_camera_path.py": "reader",
    "training/cli/render_camera_path.py": "reader",
    "training/cli/replay_fullgame.py": "reader",
    "training/experiments/compose_verdict.py": "reader",
    "training/experiments/hare/b_candidates.py": "reader",
    "training/experiments/hare/build_clips.py": "trainer",
    # turns the shared reader's rows into tuples; opens no label file
    "training/experiments/hare/common.py": "names-only",
    # checks that a game folder has its label file and hands the folder on
    "training/experiments/hare/count_ways.py": "names-only",
    # scores marks against finds; writes no label or training sample
    "training/experiments/hare/field_path.py": "reader",
    "training/experiments/hare/field_score.py": "reader",
    "training/experiments/hare/film_score.py": "reader",
    "training/experiments/hare/motion_gate.py": "reader",
    "training/experiments/hare/follow.py": "trainer",
    # keeps one answered swipe set for judging; opens no far_label set and no game file
    "training/experiments/hare/judged_spots.py": "other-store",
    "training/experiments/hare/label_frames.py": "reader",
    "training/experiments/hare/label_sets.py": "reader",
    "training/experiments/hare/loop_dev.py": "reader",
    "training/experiments/hare/mine_finds.py": "trainer",
    # judges the times a camera is away by a set's answers; writes no label
    "training/experiments/hare/moments_seen.py": "reader",
    "training/experiments/hare/near_feet.py": "reader",
    "training/experiments/hare/panel_test.py": "reader",
    "training/experiments/hare/reference_labels.py": "trainer",
    # reads swipe answers beside a game's marks; writes its own files, never the game's
    "training/experiments/hare/swipe_answers.py": "trainer",
    "training/experiments/hare/tubes.py": "reader",
    # swipe answers say what one marked spot is; they are never written as ball labels
    "training/experiments/hare/review_picks.py": "other-store",
    # names a set's labels.json only to refuse overwriting an answered set
    "training/cli/build_label_review_set.py": "names-only",
    "training/train_v4_heatmap.py": "trainer",
    "training/world_model/clip_eval.py": "reader",
    # the labels.json of a candidate-crop store, derived by b_candidate_crops
    "training/cli/b_verifier.py": "trainer-of-derived",
    # a counter named total_ball_labels; its rows come from its own game manifest
    "training/cli/candidate_chooser.py": "trainer-of-derived",
    # tracking-lab tile feedback ("mark_ball"), a different record
    "training/annotation/tracking_lab.py": "other-store",
    "training/experiments/confidence_threshold_sweep.py": "other-store",
}
VALID = {
    "owner",
    "reader",
    "trainer",
    "trainer-of-derived",
    "writer",
    "inbox",
    "other-store",
    "names-only",
}


def _touches_labels() -> set[str]:
    found = set()
    for top in SCAN:
        for p in (ROOT / top).rglob("*.py"):
            for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not line.lstrip().startswith("#") and LABEL_RE.search(line):
                    found.add(p.relative_to(ROOT).as_posix())
                    break
    return found


def test_every_file_that_touches_ball_labels_is_classified():
    unlisted = sorted(_touches_labels() - LABEL_PATHS.keys())
    assert not unlisted, (
        f"{unlisted} name a ball-label file or read a label verdict. Read through "
        "training.data_prep.game_sidecars (label_verdicts, load_human_labels, "
        "read_set_answers, set_ball_positions) and append with append_label_rows; then add "
        "the file to LABEL_PATHS in this test. See training/docs/LABELS.md."
    )


def test_label_path_table_is_current():
    stale = sorted(set(LABEL_PATHS) - _touches_labels())
    assert not stale, f"No longer touch labels; remove from LABEL_PATHS: {stale}"
    assert not {k: v for k, v in LABEL_PATHS.items() if v not in VALID}


def test_readers_and_writers_go_through_the_shared_module():
    for rel, status in LABEL_PATHS.items():
        text = (ROOT / rel).read_text(encoding="utf-8")
        if status.startswith("trainer"):
            assert "add_holdout_args(" in text, f"{rel} must require a hold-out list"
        if status in ("reader", "trainer"):
            assert SHARED_CALLS.search(text), f"{rel} does not call the shared reader"
            assert not re.search(
                r"""(ball_labels|labels_path)[^\n]*read_text""", text
            ), f"{rel} opens the label file itself"
        if status == "writer":
            assert "append_label_rows(" in text
            assert not re.search(r"""open\([^)\n]*LABELS_FILE[^)\n]*["'][wa]""", text)
