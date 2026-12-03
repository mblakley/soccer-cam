"""In-house field-boundary keypoint model.

The model emits a 10-point field-boundary polygon from a panoramic frame:
points 0-4 trace the near sideline left->right (0 and 4 are the near
corners) and points 5-9 trace the far boundary right->left, plus a
per-point score. The exported ``.onnx`` is what
:mod:`video_grouper.inference.field_detector` runs.

Training labels are human-set field polygons only (see
``training/cli/generate_field_outline_labels.py``); this package holds the
dataset, augmentation, model, training, evaluation and export tooling.
"""

from __future__ import annotations

import re

# Model input geometry. Mirrored from
# ``video_grouper.inference.field_detector`` (INPUT_W / INPUT_H) but
# duplicated here so importing this package does not pull in onnxruntime.
INPUT_W = 768
INPUT_H = 384

NUM_KEYPOINTS = 10
# Index ranges within the 10-point polygon.
NEAR_RANGE = (0, 5)  # points 0-4: near sideline, left -> right
FAR_RANGE = (5, 10)  # points 5-9: far boundary, right -> left

# Runtime acceptance gate: a point counts as detected when its score is at
# least KPT_SCORE_MIN, and a polygon is trusted when at least
# MIN_CONFIDENT_KPTS of the 10 points are detected.
KPT_SCORE_MIN = 0.5
MIN_CONFIDENT_KPTS = 6

# The only label sources the training set may contain: polygons a person set
# or confirmed in the field editors. Loading anything else is a hard error.
HUMAN_LABEL_SOURCES = frozenset({"human", "human_field_edit"})

# Negative frames: footage with no pitch in view (camera at home or being set
# up), chosen from recordings a person reviewed. They carry no coordinates and
# all-zero scores, so they only teach the score head to say "no field".
NO_FIELD_LABEL_SOURCE = "no_field"

# Bumped whenever the on-disk label JSON schema changes.
LABEL_SCHEMA_VERSION = 2


def slugify(text: str) -> str:
    """Lowercase, drop punctuation, collapse whitespace/dashes to ``_``.

    ``"Chili Vortex"`` -> ``"chili_vortex"``;
    ``"Grace & Truth (home)"`` -> ``"grace_truth_home"``.
    """
    text = text.strip().lower()
    text = re.sub(r"[^\w\s-]", "", text)  # drop punctuation, parens, &
    text = re.sub(r"[\s_-]+", "_", text)  # whitespace / dashes -> _
    return text.strip("_")


def team_from_name(my_team_name: str | None) -> str | None:
    """Map a match_info ``my_team_name`` to ``"flash"``/``"heat"``.

    Returns ``None`` for anything unrecognized so the caller can flag the
    game for manual classification rather than silently misfiling it.
    """
    if not my_team_name:
        return None
    name = my_team_name.lower()
    if "flash" in name or "ecnl-rl rochester" in name:
        return "flash"
    if "guzzetta" in name or "heat" in name:
        return "heat"
    return None


def make_game_id(team: str, date: str, opponent: str, location: str) -> str:
    """Build a ``{team}__{date}_vs_{opponent}_{location}`` id.

    Follows the repo game-naming convention (see CLAUDE.md). ``date`` is the
    ``YYYY.MM.DD`` prefix; opponent and location are slugified. The location
    here is the venue name (e.g. ``davis_park``), which doubles as the
    field-placement key the dataset splitter clusters on.
    """
    parts = [f"{team}__{date}"]
    if opponent:
        parts.append(f"vs_{slugify(opponent)}")
    if location:
        parts.append(slugify(location))
    return "_".join(parts)
