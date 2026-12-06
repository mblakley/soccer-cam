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


def read_dump(path: str | Path) -> tuple[dict, str]:
    """Load a candidate-dump pickle and its sha256 from ONE read of its bytes, so the hash always
    describes the candidates actually used (a dump replaced in between cannot slip through).
    Directory dumps are refused: the gate's selector is trained from pickles only."""
    p = Path(path)
    if p.is_dir():
        raise SystemExit(
            f"{p}: a directory dump cannot be bound; use a --dump-cands pickle"
        )
    raw = p.read_bytes()
    import pickle

    return pickle.loads(raw), hashlib.sha256(raw).hexdigest()


def label_rows_digest(rows: Iterable[tuple[int, float, float]]) -> str:
    """Digest of scored label rows (frame, x, y): two arms scored the same labels iff equal."""
    # repr() of a float round-trips exactly, so any coordinate change changes the digest
    s = ";".join(f"{int(g)},{float(x)!r},{float(y)!r}" for g, x, y in sorted(set(rows)))
    return hashlib.sha256(s.encode()).hexdigest()


def balls_digest(balls: dict) -> str:
    """Digest of a dump's embedded GT balls {frame: (x, y)}: a game's person-made ball labels
    identify it (frames and coordinates), so this proves which game a dump was built on."""
    return label_rows_digest(
        (int(g), float(xy[0]), float(xy[1])) for g, xy in balls.items()
    )


def dump_identity(dump: dict, payload: dict) -> str | None:
    """The game a dump holds: its recorded ``game_id`` (None = unproven). Every dump a guarded
    reader accepts carries a current exclusion record, and every such dump names its game, so
    the earlier proof for dumps without one (their GT balls) is gone. ``payload`` is kept so
    callers state which label file the dump is checked against."""
    del payload
    return dump.get("game_id") or None


# The 12 training games of EXP-BALL-73 / EXP-BALL-78 (reolink, field polygon, person-made ball
# labels, not held out): the only allowlist a guarded selector training accepts.
TRAINING_ALLOWLIST = (
    "heat__2026.05.07_vs_Pittsford_Mustangs_away_18.28",
    "heat__2026.05.27_vs_Chili_Vortex_away",
    "heat__2026.05.28_vs_Fairport_away",
    "heat__2026.05.30_vs_Fairport_away",
    "heat__2026.05.30_vs_Western_NY_Flash_away",
    "heat__2026.06.01_vs_Pittsford_Mustangs_away",
    "heat__2026.06.04_vs_Irondequoit_away",
    "heat__2026.06.07_vs_BU15_-_Flaitz_away",
    "heat__2026.06.07_vs_Lakefront_SC_home",
    "flash__2026.03.21_vs_Cuyahoga_Valley_SA_home",
    "flash__2026.05.09_vs_Cleveland_Force_SC_White_home",
    "flash__2026.05.10_vs_Upper_90_FC_home",
)


def human_labels_digest(balls: dict, novis) -> str:
    """Digest of a game's person-made labels as loaded (src == "human"): balls (frame, x, y) and
    not-visible frames. A label file records it; any later edit of the labels makes it stale."""
    b = label_rows_digest(
        (int(g), float(xy[0]), float(xy[1])) for g, xy in balls.items()
    )
    n = ",".join(str(int(g)) for g in sorted(set(novis)))
    return hashlib.sha256(f"{b}|{n}".encode()).hexdigest()


def current_human_labels_digest(game_dir: str | Path) -> str:
    """``human_labels_digest`` of the game's current ball_labels.jsonl (read once)."""
    from training.data_prep import reference_label_dataset as dd

    gd = Path(game_dir)
    gj = json.loads((gd / "game.json").read_text(encoding="utf-8", errors="ignore"))
    hb, hn = dd.load_human_labels(
        gd / "ball_labels.jsonl", dd.seg_offsets(gj["segments"]), src="human"
    )
    return human_labels_digest(hb, hn)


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
    dump_game_id: str | None = None,
    labels_digest: str | None = None,
) -> list[str]:
    """A selector label file must name its game, be bound to the dump it is used with, and (for the
    gate's selector) be built from person-made labels only, name the same game as the dump itself
    (``dump_game_id``, written into the dump by eval_detector), and supervise at least one frame."""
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
    if human_only:
        if labels_digest is None:
            probs.append(
                "current person-made labels not given (cannot check the label file)"
            )
        elif payload.get("human_labels_sha256") != labels_digest:
            probs.append(
                "the game's person-made labels changed since the build (rebuild it)"
            )
        # built against the CURRENT excluded-targets list, applied (DECISIONS 2026-12-05 (g))
        from training.data_prep import reference_label_dataset as dd

        try:
            dd.require_exclusion_record(
                (payload.get("params") or {}).get("excluded_targets"),
                f"label file for {dump_path}",
            )
        except dd.ExcludedTargetError as e:
            probs.append(f"excluded-targets list: {e}")
        if (payload.get("params") or {}).get("human_only") is not True:
            probs.append("params.human_only is not true")
        # built under the current lineage, gold only on its own frame: a cache from before a
        # lineage bump is rebuilt here, not refused later by the trainer (Codex round 3 #6)
        params = payload.get("params") or {}
        if params.get("provenance") != dd.CLEAN:
            probs.append(f"lineage {params.get('provenance')!r}, not {dd.CLEAN}")
        if params.get("gold_tol") != 0:
            probs.append(f"gold_tol {params.get('gold_tol')!r}, not 0")
        if not dump_game_id:
            probs.append(f"{dump_path} names no game (rebuild the dump)")
        elif dump_game_id != gid:
            probs.append(f"label file names {gid} but its dump is {dump_game_id}")
        if not payload.get("labels"):
            probs.append("no labelled frames (this game would contribute nothing)")
    if is_gate_game(str(dump_game_id or "")):
        probs.append(f"dump of gate game {dump_game_id} (never trained on)")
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
    if sorted(allowlist) != sorted(TRAINING_ALLOWLIST):
        probs.append("allowlist is not the 12-game training allowlist (selector_guard)")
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
    ball_frames: Iterable[int],
    novis_frames: Iterable[int],
    play_ranges: list[tuple[int, int]],
) -> list[int]:
    """Person-labelled frames in active play that the dump does not contain exactly (sorted).

    Every in-play ball frame and every in-play not-visible frame must be on the dump grid
    exactly (no snapping to a nearby frame), wherever it lies: ``eval_detector --gt-frames-only
    --also-novis`` with an explicit span dumps all of them. The frames come from the labels, not
    from the dump, so a truncated dump cannot hide missing frames at either end."""
    grid = {int(g) for g in ef}
    balls = {int(g) for g in ball_frames}

    def in_play(g: int) -> bool:
        return any(lo <= g < hi for lo, hi in play_ranges) if play_ranges else True

    need = balls | {int(g) for g in novis_frames}
    return sorted(g for g in need if in_play(g) and g not in grid)


def out_of_play_grid(
    ef: Iterable[int], play_ranges: list[tuple[int, int]]
) -> list[int]:
    """Grid frames outside active play (sorted). A selector dump holds in-play frames only:
    an out-of-play frame feeds its in-play neighbours' window features in the trainer
    (Codex round 4 (8): coverage accepted a cached grid with extra out-of-play frames)."""
    if not play_ranges:
        return []
    return sorted(
        int(g) for g in ef if not any(lo <= int(g) < hi for lo, hi in play_ranges)
    )


def proposals_production(
    jsonl: str | Path, device: str, decoder: str, weights_sha256: str
) -> tuple[dict, list[str]]:
    """What a ``propose`` run recorded about how it produced ``jsonl`` (its ``.meta.json``),
    and why that is not the declared production (empty: it is). The device is the one the
    model was observed on after its first prediction (``producer.device``, e.g. "cuda:0"),
    never the wrapper's own constant: a run that silently fell back to the CPU is refused.
    Returns ``{"observed_device", "meta_sha256"}`` to bind into the completion record."""
    mp = Path(str(jsonl) + ".meta.json")
    if not mp.exists():
        return {}, [f"{mp.name} missing: no record of how the proposals were made"]
    mb = mp.read_bytes()
    meta = json.loads(mb)
    prod, args = meta.get("producer") or {}, meta.get("args") or {}
    seen = prod.get("device")
    probs = []
    if not isinstance(seen, str) or not seen.startswith(device):
        probs.append(f"made on device {seen!r}, not {device}")
    if decoder == "software" and args.get("no_hwaccel") is not True:
        probs.append("not made with the software decoder (--no-hwaccel)")
    if prod.get("weights_sha256") != weights_sha256:
        probs.append("made with other weights")
    if meta.get("complete") is not True:
        probs.append("its meta does not record a complete run")
    elif meta.get("jsonl_sha256") != sha256_file(jsonl):
        probs.append("its bytes are not the ones its meta records")
    return {
        "observed_device": seen,
        "meta_sha256": hashlib.sha256(mb).hexdigest(),
    }, probs


def write_json_atomic(path: str | Path, obj) -> None:
    p = Path(path)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    tmp.replace(p)
