"""Guards for the selector arm of the release gate (human-only selector trained on B's candidates).

Pure rules plus small hashing helpers, used by ``build_selector_labels`` (which records what a label
file was built from), ``kill_test_selector`` (which refuses label files that do not match), and the
gate runners in ``training/gate/`` (training-set allowlist, fold split, recipe rule, completion record).

Every check returns a list of problems (empty = ok); callers hard-fail on any problem.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

# The release gate's three holdout games. They are read by the gate's scoring only: never by
# selector training, its folds, or the recipe choice.
GATE_GAME_IDS = (
    "heat__2026.05.31_vs_Spencerport_gold_2_away",
    "heat__2026.07.12_vs_Niagara_Falls_Soccer_Club_away",
    "heat__2026.07.06_vs_Chili_Vortex_away",
)
# Tokens that identify a gate game in a game id, a game directory name or a file path.
GATE_GAME_TOKENS = (
    "2026.05.31_vs_spencerport",
    "2026.05.31 - vs spencerport",
    "2026.07.12_vs_niagara",
    "2026.07.12 - vs niagara",
    "2026.07.06_vs_chili",
    "2026.07.06 - vs chili",
)

LABELS_SCHEMA = "selector_labels/1"
RECIPE_MARGIN = (3, 100)  # the current recipe must beat the knockout by MORE than 0.03


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dump_sha256(path: str | Path) -> str:
    """Fingerprint of a candidate dump: the pickle's sha256, or for a ``dump_game_candidates``
    directory the sha256 over its meta.json and part files (name + content hash, sorted)."""
    p = Path(path)
    if not p.is_dir():
        return sha256_file(p)
    parts = [p / "meta.json", *sorted(p.glob("part_*.pkl"))]
    rows = [f"{q.name}:{sha256_file(q)}" for q in parts]
    return hashlib.sha256("\n".join(rows).encode()).hexdigest()


def frames_digest(frames: Iterable[int]) -> str:
    """Order-independent digest of a set of frame indices (to prove two arms scored the same frames)."""
    s = ",".join(str(g) for g in sorted({int(g) for g in frames}))
    return hashlib.sha256(s.encode()).hexdigest()


def is_gate_game(*names: str) -> bool:
    """True if any of the given game ids / directory names / paths names a gate game."""
    for n in names:
        low = str(n).lower()
        if any(g.lower() == low or g.lower() in low for g in GATE_GAME_IDS):
            return True
        if any(t in low for t in GATE_GAME_TOKENS):
            return True
    return False


def check_label_payload(
    payload: dict,
    dump_path: str | Path,
    *,
    human_only: bool,
    dump_hash: str | None = None,
) -> list[str]:
    """A selector label file must name its game, be bound to the dump it is used with, and (for the
    gate's selector) be built from person-made labels only."""
    probs: list[str] = []
    if payload.get("schema") != LABELS_SCHEMA:
        probs.append(f"schema {payload.get('schema')!r} != {LABELS_SCHEMA!r}")
    gid = payload.get("game_id")
    if not gid:
        probs.append("no game_id (label file predates input binding: rebuild it)")
    rec = payload.get("dump_sha256")
    if not rec:
        probs.append("no dump_sha256 (label file predates input binding: rebuild it)")
    else:
        cur = dump_hash if dump_hash is not None else dump_sha256(dump_path)
        if rec != cur:
            probs.append(
                f"built from dump {rec[:12]} but {dump_path} is {cur[:12]} (stale)"
            )
    if human_only and (payload.get("params") or {}).get("human_only") is not True:
        probs.append("params.human_only is not true")
    if is_gate_game(str(gid or ""), str(payload.get("game_dir", "")), str(dump_path)):
        probs.append(f"gate game {gid or payload.get('game_dir')} (never trained on)")
    return probs


def check_allowlist(
    allowlist: list[str], expected_size: int | None = None
) -> list[str]:
    probs = []
    if len(set(allowlist)) != len(allowlist):
        probs.append("allowlist has duplicates")
    if expected_size is not None and len(set(allowlist)) != expected_size:
        probs.append(
            f"allowlist has {len(set(allowlist))} games, expected {expected_size}"
        )
    gate = [g for g in allowlist if is_gate_game(g)]
    if gate:
        probs.append(f"allowlist contains gate games {gate}")
    return probs


def check_training_set(
    game_ids: list[str], allowlist: list[str], exclude: str | None
) -> list[str]:
    """The games a selector is trained on must be exactly the allowlist (full fit) or the allowlist
    minus one held-out game (a fold: n-1 / 1), each once, and never a gate game."""
    probs = check_allowlist(allowlist)
    if len(set(game_ids)) != len(game_ids):
        probs.append(f"training set has duplicates: {sorted(game_ids)}")
    if exclude is not None and exclude not in allowlist:
        probs.append(f"fold hold-out {exclude} is not an allowlisted game")
    want = set(allowlist) - ({exclude} if exclude else set())
    got = set(game_ids)
    if got != want:
        probs.append(
            f"training set != allowlist{' minus ' + exclude if exclude else ''}: "
            f"missing {sorted(want - got)}, extra {sorted(got - want)}"
        )
    if exclude is not None and exclude in got:
        probs.append(f"fold hold-out {exclude} is in its own training set")
    gate = [g for g in game_ids if is_gate_game(g)]
    if gate:
        probs.append(f"training set contains gate games {gate}")
    return probs


def strictly_better(
    k_a: int, n_a: int, k_b: int, n_b: int, margin=RECIPE_MARGIN
) -> bool:
    """k_a/n_a - k_b/n_b > num/den, in exact integer arithmetic (no float rounding at the edge)."""
    num, den = margin
    if n_a <= 0 or n_b <= 0:
        raise ValueError("strictly_better needs n_a > 0 and n_b > 0")
    return den * (k_a * n_b - k_b * n_a) > num * n_a * n_b


def check_human_coverage(
    ef: Iterable[int],
    human_frames: Iterable[int],
    play_ranges: list[tuple[int, int]],
) -> list[int]:
    """Human-labelled frames inside active play AND inside the dump's frame span that the dump does
    not contain exactly (sorted). The human-only selector labels require every such frame to be on
    the dump grid (no snapping to a nearby frame). Frames outside the span are not in the dump by
    design (``eval_detector --gt-frames-only --also-novis`` adds not-visible frames only within the
    ball labels' span) and are not supervised."""
    grid = {int(g) for g in ef}
    if not grid:
        return sorted({int(x) for x in human_frames})
    lo, hi = min(grid), max(grid)

    def in_play(g: int) -> bool:
        return any(lo <= g < hi for lo, hi in play_ranges) if play_ranges else True

    return sorted(
        g
        for g in {int(x) for x in human_frames}
        if lo <= g <= hi and in_play(g) and g not in grid
    )


def rows_without_size(cands: dict) -> int:
    """Candidate rows with no blob size. The product's candidates carry a size per row; a training
    dump without sizes would train the selector's size features on values it never sees in use."""
    return sum(1 for rows in cands.values() for r in rows if len(r) < 4 or r[3] is None)


def write_json_atomic(path: str | Path, obj) -> None:
    p = Path(path)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    tmp.replace(p)
