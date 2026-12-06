"""Build the reference_labeling ``games`` list for :func:`build_heatmap_crops` — per-frame **ball** labels
to train our homegrown ball *detector* (not a viewport model; the viewport is produced downstream by
the existing tracker consuming our detector's detections).

**Reference_model signal (validated with Mark, 2026-06-30).** The label each frame is the ball position from
the **existing tracker** (``world_model.reranker.track_ball``) run over AutoCam's per-frame detection
candidates, anchored by the human GT, and **snapped to the real detection the tracker is following**
(the actual ball pixel that frame — we train a detector, so the target must be the ball, not a
Kalman-smoothed estimate). Frames with no detection backing the track (coasted / guessed) are
dropped; ``not_visible`` human frames are emitted with no ball.

Why this and not AutoCam's viewport or a raw argmax: measured on 1,880 human far-GT balls (the frames
AutoCam loses), the existing tracker over AutoCam detections lands within **R15 m 0.77** of the GT
(median 2.1 m) vs AutoCam's own viewport at **0.15** (median 41 m), and the ball is in the detection
candidate set 0.97 of the time. So the detections are good and the existing tracker turns them into a
ball track that beats AutoCam — the reference_labeling just needs our detector to reproduce those
detections. Human ``ball`` frames override (anchoring through AutoCam's failures, so far balls are
trained from GT); every human label is kept, the dense tracked frames are subsampled.

Inputs per game come from the per-video JSONL store on F: (canonical per DECISIONS.md 2026-06-26):
``autocam_detections.jsonl`` (``{seg,f,x,y,conf}``, one row/candidate), ``game.json``
(``field_polygon``, ``segments[].global_offset``, ``video_rotation``) and optional ``ball_labels.jsonl``
(``{seg,f,a,p}``, ``a in {ball,not_visible,out_of_play}``). All coordinates are source px on the same
global-frame axis (``global = segment.global_offset + f``). ``field_edges`` / ``curve_depth`` remain
for the far-vs-near *evaluation* split (report where we beat AutoCam), not the reference_model.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Segment / global-frame mapping
# ---------------------------------------------------------------------------


def seg_offsets(segments: list[dict]) -> dict[str, int]:
    """``{segment_name: global_offset}`` from ``game.json`` ``segments`` (global = offset + f).
    A segment name listed twice hard-fails: its rows would map to one offset silently."""
    names = [s["seg"] for s in segments]
    if len(set(names)) != len(names):
        dup = sorted({n for n in names if names.count(n) > 1})
        raise SystemExit(
            f"game.json lists segment(s) {dup[:3]} more than once; refusing"
        )
    return {s["seg"]: int(s["global_offset"]) for s in segments}


def active_play_ranges(segments, game_state) -> list[tuple[int, int]]:
    """Global-frame ``[(lo, hi), ...]`` for the actual halves (``first_half``/``second_half``) from
    ``game.json`` ``game_state``. Used to drop warm-up / halftime / pre- & post-game frames, where
    AutoCam tracks players (not a game ball) — the dominant reference-model-label noise. Returns ``[]`` when
    no phases are known (caller then keeps all frames).
    """
    offs = seg_offsets(segments)
    out: list[tuple[int, int]] = []
    for ph in game_state or []:
        if ph.get("phase") in ("first_half", "second_half"):
            s, e = ph.get("start"), ph.get("end")
            if s and e and s[0] in offs and e[0] in offs:
                out.append((offs[s[0]] + int(s[1]), offs[e[0]] + int(e[1])))
    return out


# ---------------------------------------------------------------------------
# Sidecar loaders (JSONL next to the video on F:)
# ---------------------------------------------------------------------------


def _text(src, encoding: str | None = None):
    """``src`` opened as text: a path, or an already-open text stream (a build parsing the
    bytes it hashed passes ``io.StringIO`` of them)."""
    if isinstance(src, str | Path):
        return open(src, encoding=encoding)
    return src


def _read_text(read, path):
    """``path`` as a text stream: through ``read`` (a build's store_versions.ReadOnce reader,
    the bytes it hashed) when given, else the path itself."""
    import io  # noqa: PLC0415

    if read is None:
        return path
    return io.StringIO(read(path).decode("utf-8"), newline=None)


def load_detections(jsonl_path, offsets: dict[str, int]) -> dict[int, list[tuple]]:
    """Parse ``autocam_detections.jsonl`` into ``{global_frame: [(x, y, conf), ...]}``.

    One row per candidate; rows are grouped by frame. ``offsets`` maps the per-segment ``f`` to the
    global decode index. Lines without ``x/y`` or with an unknown ``seg`` are skipped.
    """
    out: dict[int, list[tuple]] = defaultdict(list)
    with _text(jsonl_path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith('{"_meta') or '"_meta"' in line[:12]:
                continue
            try:
                o = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "x" not in o or "y" not in o or o.get("seg") not in offsets:
                continue
            if "src" in o or "verdict" in o:
                # a linked-labels file (clean_label_proposals link) is not a detection log;
                # it enters a build only through load_confirmed_labels (--direct-labels)
                raise ExcludedTargetError(
                    f"{jsonl_path}: row {o.get('seg')} f{o.get('f')} carries src/verdict, so it "
                    "is a linked-labels file, not reference detections; use --direct-labels"
                )
            g = offsets[o["seg"]] + int(o["f"])
            out[g].append((float(o["x"]), float(o["y"]), float(o.get("conf", 0.0))))
    # keep each frame's candidates conf-sorted (high first)
    for g in out:
        out[g].sort(key=lambda c: c[2], reverse=True)
    return dict(out)


def load_viewport(
    jsonl_path, offsets: dict[str, int]
) -> dict[int, tuple[float, float]]:
    """Parse ``autocam_viewport.jsonl`` into ``{global_frame: (x, y)}`` (AutoCam's selected ball)."""
    out: dict[int, tuple[float, float]] = {}
    with open(jsonl_path) as fh:
        for line in fh:
            line = line.strip()
            if not line or '"_meta"' in line[:12]:
                continue
            try:
                o = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "x" not in o or "y" not in o or o.get("seg") not in offsets:
                continue
            out[offsets[o["seg"]] + int(o["f"])] = (float(o["x"]), float(o["y"]))
    return out


# The producer record ``clean_label_proposals link`` writes as a linked file's first line. Files
# from the linker before it checked each verdict's ``source`` carry none and are refused.
LINKED_SCHEMA = "linked_labels/2"


def linked_meta(game_id: str, verdict_source_checked: bool) -> dict:
    """The ``_meta`` first line of a linked-labels file."""
    return {
        "_meta": {
            "schema": LINKED_SCHEMA,
            "producer": "clean_label_proposals link",
            "game_id": game_id,
            "verdict_source_checked": verdict_source_checked,
        }
    }


def load_confirmed_labels(
    jsonl_path,
    offsets: dict[str, int],
    exclusions: TargetExclusions | None = None,
    game_id: str | None = None,
    empty_ok: bool = False,
) -> dict[int, list[tuple]]:
    """Linked labels (``clean_label_proposals link --verdicts``) for a ``--direct-labels`` build:
    ``{global_frame: [(x, y, 1.0)]}``. Every row must be backed by a recorded person verdict
    (``src`` ``human`` and ``verdict`` ``{set, ts}``); any other row (``src`` ``auto``: link
    run without ``--verdicts``), an unknown segment or a malformed line hard-fails. No model
    output becomes a training target unseen (DECISIONS 2026-12-05 (g)).

    The first line must be the linker's producer record (:func:`linked_meta`): this schema,
    ``verdict_source_checked`` true, and ``game_id`` matching when given. A file made before the
    linker checked each verdict's ``source`` has none and must be re-linked."""
    out: dict[int, list[tuple]] = {}
    meta_seen = False
    with _text(jsonl_path, "utf-8") as fh:
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                o = json.loads(line)
            except json.JSONDecodeError as e:
                raise ExcludedTargetError(
                    f"{jsonl_path}: line {n} is not a JSON row"
                ) from e
            if not isinstance(o, dict):
                raise ExcludedTargetError(
                    f"{jsonl_path}: line {n} is not a JSON object"
                )
            if not meta_seen:
                m = o.get("_meta")
                if (
                    isinstance(m, dict)
                    and m.get("schema") == LINKED_SCHEMA
                    and m.get("verdict_source_checked") is not True
                ):
                    raise ExcludedTargetError(
                        f"{jsonl_path}: linked WITHOUT --verdicts (no person's verdict applied: "
                        "its labels are for a review set, not training); re-run link --verdicts"
                    )
                if not isinstance(m, dict) or m.get("schema") != LINKED_SCHEMA:
                    raise ExcludedTargetError(
                        f"{jsonl_path}: no {LINKED_SCHEMA} producer record with "
                        "verdict_source_checked (made before the linker checked each verdict's "
                        "source); re-run clean_label_proposals link --verdicts"
                    )
                if game_id is not None and m.get("game_id") != game_id:
                    raise ExcludedTargetError(
                        f"{jsonl_path}: linked labels of {m.get('game_id')!r}, not {game_id!r}"
                    )
                meta_seen = True
                continue
            if "_meta" in o:
                raise ExcludedTargetError(
                    f"{jsonl_path}: line {n}: a second _meta line"
                )
            v = o.get("verdict")
            if isinstance(v, dict) and not _is_iso_time(v.get("ts")):
                raise ExcludedTargetError(
                    f"{jsonl_path}: line {n}: verdict time {v.get('ts')!r} is not an ISO time"
                )
            if (
                o.get("src") != "human"
                or not isinstance(v, dict)
                or not v.get("set")
                or not v.get("ts")
            ):
                raise ExcludedTargetError(
                    f"{jsonl_path}: line {n} has no recorded person verdict (src "
                    f"{o.get('src')!r}); refusing to train on an unconfirmed label"
                )
            if o.get("seg") not in offsets:
                raise ExcludedTargetError(
                    f"{jsonl_path}: line {n} names segment {o.get('seg')!r}, not in game.json"
                )
            if exclusions is not None and exclusions.is_listed_time(game_id, v["ts"]):
                raise ExcludedTargetError(
                    f"{jsonl_path}: line {n} rests on a listed verdict ({v['set']} {v['ts']}); "
                    "re-run link --verdicts with the current list"
                )
            g = offsets[o["seg"]] + int(o["f"])
            out[g] = [(float(o["x"]), float(o["y"]), 1.0)]
    # a file with no lines at all supplies no target. Only a caller that says so (``empty_ok``:
    # detr_arms for a validation game) may pass one: for a training game an empty file is a
    # forgotten link, never silently "no linked labels"
    if not meta_seen and not empty_ok:
        raise ExcludedTargetError(
            f"{jsonl_path}: empty, with no {LINKED_SCHEMA} producer record; re-run link "
            "--verdicts (an empty file is accepted only for a validation game)"
        )
    return out


def _is_iso_time(v) -> bool:
    """``v`` is a verdict time as the labeler writes it (``datetime.now(UTC).isoformat()``): an
    ISO-8601 date AND time with a UTC offset of zero. A date alone, a time with no offset (which
    would never compare equal to a listed verdict's time) or another offset is refused. On the
    server's 109 review sets every person's verdict time is of this form (2026-12-06)."""
    if not isinstance(v, str) or "T" not in v:
        return False
    import datetime as _dt

    try:
        t = _dt.datetime.fromisoformat(v)
    except ValueError:
        return False
    return t.tzinfo is not None and t.utcoffset() == _dt.timedelta(0)


def frame_of(row: dict, where: str) -> int:
    """A verdict's ``frame_idx``: an integer, never a float, a bool or a string (the labeler
    writes JSON integers; every one of the server's 8,011 set rows is one, 2026-12-06)."""
    f = row.get("frame_idx")
    if not isinstance(f, int) or isinstance(f, bool):
        raise ExcludedTargetError(f"{where}: frame_idx {f!r} is not an integer frame")
    return f


def human_labels_digest(balls: dict, novis: set) -> str:
    """sha256 of a game's person labels as :func:`load_human_labels` returns them: binds a
    cached artifact built from them, so a later label edit makes it stale."""
    body = {  # exact values (no rounding): any change to a label changes the digest
        "balls": sorted([int(g), float(x), float(y)] for g, (x, y) in balls.items()),
        "novis": sorted(int(g) for g in novis),
    }
    return hashlib.sha256(json.dumps(body, separators=(",", ":")).encode()).hexdigest()


def load_game_person_labels(
    game_dir, gj: dict, exclusions: TargetExclusions | None = None
) -> tuple[dict[int, tuple[float, float]], set[int]]:
    """A game's person labels (``ball_labels.jsonl`` beside ``game.json``) through
    :func:`load_human_labels`: a person's rows only, the exclusion list applied, nothing on a
    listed frame. A game with no file has no labels, unless the list names rows of it (drift:
    refused). Pass ``exclusions`` to write its :meth:`TargetExclusions.summary` into the output."""
    ex = exclusions if exclusions is not None else TargetExclusions()
    p = Path(game_dir) / "ball_labels.jsonl"
    if not p.exists():
        ex.require_no_entries(gj["game_id"])
        return {}, set()
    return load_human_labels(
        p,
        seg_offsets(gj["segments"]),
        src="human",
        exclusions=ex,
        game_id=gj["game_id"],
    )


def load_human_labels(
    jsonl_path,
    offsets: dict[str, int],
    *,
    src: str | None = None,
    exclusions: TargetExclusions | None = None,
    game_id: str | None = None,
) -> tuple[dict[int, tuple[float, float]], set[int]]:
    """Parse ``ball_labels.jsonl`` into ``({global_frame: (x, y)} balls, {global_frame} not_visible)``.

    ``a == "ball"`` with a point ``p`` is a positive far/normal label; ``a in {not_visible,
    out_of_play}`` marks a frame with no findable ball (forces removal of any AutoCam pick there).
    Only a person's rows are labels: every row whose ``src`` is not ``human`` is dropped, whatever
    the caller passes (``ball_labels.jsonl`` also holds the reference tool's positions as
    ``src: "autocam"``, saved by the labeller from its hints; EXP-PROV-3). The drops are logged and
    counted per game. ``src`` may only be ``None`` or ``"human"`` (kept for existing callers).

    The committed exclusion list (DECISIONS 2026-12-05 (g)) is always applied: listed rows are
    dropped and logged, and drift hard-fails (:class:`TargetExclusions`). Builders pass their own
    ``exclusions`` to record its summary in their output; ``game_id``, when given, is
    cross-checked against the list.
    """
    if src not in (None, "human"):
        raise ValueError(
            f"load_human_labels: src {src!r}; only a person's rows are labels"
        )
    exclusions = exclusions if exclusions is not None else default_exclusions()
    exclusions.start_game(offsets, game_id)
    n_other = 0
    try:
        balls: dict[int, tuple[float, float]] = {}
        novis: set[int] = set()
        # a path, or an already-open text stream (so a caller can hash the bytes it parses).
        # Strict: an undecodable byte or a malformed row is a hard failure, never a silent skip
        # (training targets and evaluation truth; an excluded row could hide in a mangled line)
        with (
            open(jsonl_path, encoding="utf-8")
            if isinstance(jsonl_path, str | Path)
            else jsonl_path
        ) as fh:
            for n, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    o = json.loads(line)
                except json.JSONDecodeError as e:
                    raise ExcludedTargetError(
                        f"{jsonl_path}: line {n} is not a JSON row ({e}); refusing to load labels "
                        "with an unreadable row"
                    ) from e
                if "_meta" in o or o.get("seg") not in offsets:
                    continue
                if exclusions.drop(o):
                    continue
                if o.get("src") != "human":
                    n_other += 1
                    continue
                g = offsets[o["seg"]] + int(o["f"])
                a = o.get("a")
                if a == "ball" and o.get("p") is not None:
                    balls[g] = (float(o["p"][0]), float(o["p"][1]))
                elif a in ("not_visible", "out_of_play"):
                    novis.add(g)
        if n_other:
            key = game_id or "?"
            exclusions.non_human_label_rows[key] = (
                exclusions.non_human_label_rows.get(key, 0) + n_other
            )
            print(
                f"NOT A PERSON'S LABEL {key}: {n_other} ball_labels row(s) with src other "
                "than human dropped",
                flush=True,
            )
        exclusions.finish_game()
        # nothing on a listed frame is a label: with the listed verdict gone, another row on
        # that frame (an older verdict it replaced) must not become a target or truth
        listed = exclusions.listed_frames(offsets)
        gone = sorted((set(balls) | novis) & listed)
        if gone:
            key = game_id or "?"
            exclusions.listed_frame_labels[key] = exclusions.listed_frame_labels.get(
                key, 0
            ) + len(gone)
            for g in gone:
                print(
                    f"EXCLUDED FRAME {key} g{g} (a label on a listed frame)", flush=True
                )
                balls.pop(g, None)
                novis.discard(g)
    finally:
        exclusions._in_game = False
    return balls, novis


# ---------------------------------------------------------------------------
# Field-relative far classification (curve-following depth from the polygon)
# ---------------------------------------------------------------------------


def field_edges(polygon) -> tuple[np.ndarray, np.ndarray]:
    """Split the 10-point field polygon into ``(far_edge, near_edge)``, each ``(5, 2)`` sorted by x.

    The polygon is a perimeter loop: points 0-4 are one touchline, 5-9 the other. The **far**
    touchline is the one higher in the (corrected, upright) frame — smaller mean image-y — so this
    is correct regardless of the polygon's point ordering and on the flipped early-Dahua games
    (``video_rotation`` makes every frame upright before this runs, putting far at the top).
    """
    poly = np.asarray(polygon, dtype=np.float64)
    a, b = poly[:5], poly[5:10]
    far, near = (a, b) if a[:, 1].mean() <= b[:, 1].mean() else (b, a)
    return far[np.argsort(far[:, 0])], near[np.argsort(near[:, 0])]


def curve_depth(
    x: float, y: float, far_edge: np.ndarray, near_edge: np.ndarray
) -> float:
    """Field depth following the touchline curves: 0 = on the far touchline, 1 = on the near one.

    Interpolates the far- and near-edge curves at the ball's ``x`` (so the iso-depth boundary is a
    curve **parallel to the far touchline**, hugging the fisheye bow — not a flat horizontal line)
    and returns the ball's normalized position between them.
    """
    yf = float(np.interp(x, far_edge[:, 0], far_edge[:, 1]))
    yn = float(np.interp(x, near_edge[:, 0], near_edge[:, 1]))
    span = yn - yf
    if abs(span) < 1.0:
        return 0.5
    return float(np.clip((y - yf) / span, 0.0, 1.0))


def far_frac_from_squish(
    far_edge: np.ndarray,
    near_edge: np.ndarray,
    *,
    size_frac: float = 0.55,
    cap: float = 0.45,
) -> tuple[float, float]:
    """Derive **how much** of the field counts as far from the polygon's foreshortening (squish).

    The far touchline is squished to ``sq = W_far / W_near`` of the near touchline's pixel length —
    that ratio *is* the perspective, and apparent ball size scales with the local field width. A ball
    is "far" once its apparent size drops below ``size_frac`` × the near-edge size; with apparent size
    ~ linear in curve-depth, that boundary is at depth ``(size_frac - sq) / (1 - sq)``. So a
    **less-squished** (close) field gets ``far_frac ≈ 0`` (trust AutoCam almost everywhere) and a
    **more-squished** (distant) field reserves a larger far band for the human GT — self-calibrating
    per game from the polygon, and it leans the AutoCam signal toward the clean close games.

    Returns ``(far_frac, sq)``. ``size_frac`` is the one physical knob ("a ball smaller than this
    fraction of the near-edge ball is far"); ``cap`` bounds the reserve.
    """
    w_far = float(far_edge[:, 0].max() - far_edge[:, 0].min())
    w_near = float(near_edge[:, 0].max() - near_edge[:, 0].min())
    if w_near <= 1.0:
        return 0.0, 1.0
    sq = w_far / w_near
    if sq >= size_frac:
        return 0.0, sq
    return float(min(cap, (size_frac - sq) / max(1e-3, 1.0 - sq))), sq


# ---------------------------------------------------------------------------
# Viewport-gated candidate selection (the non-far reference_model)
# ---------------------------------------------------------------------------


def select_reference_model(
    detections: dict[int, list[tuple]],
    viewport: dict[int, tuple[float, float]],
    geom,
    *,
    gate_mult: float = 4.0,
    gate_floor_px: float = 50.0,
    support_margin_px: float = 50.0,
    fallback_ball_px: float = 14.0,
) -> dict[int, tuple[float, float]]:
    """For each frame with a viewport, pick the in-field detection candidate nearest the viewport
    (within a depth-scaled gate). Returns ``{global_frame: (x, y)}`` — AutoCam's selection recovered
    at the precise, de-lagged raw-detection location. Frames with no supporting candidate (AutoCam
    parked / lost) are omitted.
    """
    have_geom = geom is not None and getattr(geom, "valid", False)
    reference_model: dict[int, tuple[float, float]] = {}
    for g, vp in viewport.items():
        cands = detections.get(g)
        if not cands:
            continue
        if have_geom:
            exp = float(geom.expected_ball_diameter_px(np.asarray(vp))[0])
        else:
            exp = fallback_ball_px
        gate = max(gate_mult * exp, gate_floor_px)
        best = None
        best_d = gate
        for cx, cy, _conf in cands:
            d = math.hypot(cx - vp[0], cy - vp[1])
            if d > best_d:
                continue
            if have_geom and not bool(
                geom.is_in_support(np.asarray((cx, cy)), margin_px=support_margin_px)[0]
            ):
                continue
            best, best_d = (cx, cy), d
        if best is not None:
            reference_model[g] = best
    return reference_model


def split_far(
    stream: dict[int, tuple[float, float]],
    far_edge: np.ndarray,
    near_edge: np.ndarray,
    *,
    far_frac: float = 0.22,
) -> tuple[dict[int, tuple[float, float]], set[int]]:
    """Partition a reference_model stream into ``(non_far, far_frames)`` by curve-following field depth.

    A frame is *far* when its ball sits within ``far_frac`` of the way from the far touchline (the
    curved far-edge) toward the near one — the regime where AutoCam loses the ball and human GT must
    own it. The boundary follows the touchline curve, not a flat row.
    """
    non_far: dict[int, tuple[float, float]] = {}
    far_frames: set[int] = set()
    for g, (x, y) in stream.items():
        if curve_depth(x, y, far_edge, near_edge) < far_frac:
            far_frames.add(g)
        else:
            non_far[g] = (x, y)
    return non_far, far_frames


# ---------------------------------------------------------------------------
# Filters on the single-point reference_model stream
# ---------------------------------------------------------------------------


def drop_frozen_runs(
    stream: dict[int, tuple[float, float]],
    *,
    vel_px: float = 1.5,
    min_run: int = 20,
) -> tuple[dict[int, tuple[float, float]], int]:
    """Drop sustained-frozen runs (AutoCam holding a stale position when lost). A run is
    ``>= min_run`` consecutive frames each moving ``< vel_px`` from the previous. Brief dead-ball
    pauses survive; only sustained holds are removed. Operates on the dense series."""
    frames = sorted(stream)
    if not frames:
        return dict(stream), 0
    slow = {frames[0]: False}
    for i in range(1, len(frames)):
        f, pf = frames[i], frames[i - 1]
        d = math.hypot(stream[f][0] - stream[pf][0], stream[f][1] - stream[pf][1])
        slow[f] = (f - pf) <= 4 and d < vel_px
    drop: set[int] = set()
    i, n = 0, len(frames)
    while i < n:
        if slow[frames[i]]:
            j = i
            while j < n and slow[frames[j]]:
                j += 1
            if (j - i) >= min_run:
                drop.update(frames[i:j])
            i = j
        else:
            i += 1
    return {f: xy for f, xy in stream.items() if f not in drop}, len(drop)


def subsample(
    stream: dict[int, tuple[float, float]],
    *,
    base_stride: int = 4,
    dense_stride: int = 2,
    turn_deg: float = 45.0,
    turn_window: int = 10,
) -> dict[int, tuple[float, float]]:
    """Thin the dense stream: keep every ``base_stride``-th frame (by sorted **index**, since the
    reference_model frames are already stride-4 in source units), densify to ``dense_stride`` within
    ``turn_window`` frames of a > ``turn_deg`` heading change (the most appearance-varied frames).
    Raise ``base_stride`` to thin further (the crop-count / balance lever)."""
    frames = sorted(stream)
    if not frames:
        return {}
    head: dict[int, float | None] = {frames[0]: None}
    for i in range(1, len(frames)):
        f, pf = frames[i], frames[i - 1]
        dx, dy = stream[f][0] - stream[pf][0], stream[f][1] - stream[pf][1]
        head[f] = math.atan2(dy, dx) if (dx or dy) else head[pf]
    turn_frames: set[int] = set()
    for i in range(1, len(frames)):
        a, b = head[frames[i - 1]], head[frames[i]]
        if a is None or b is None:
            continue
        d = abs(math.degrees(b - a))
        d = min(d, 360 - d)
        if d > turn_deg:
            turn_frames.update(frames[max(0, i - turn_window) : i + turn_window])
    out: dict[int, tuple[float, float]] = {}
    for idx, f in enumerate(frames):
        stride = dense_stride if f in turn_frames else base_stride
        if idx % stride == 0:
            out[f] = stream[f]
    return out


def _assert_no_eval_leak(labels: dict, game_id: str, exclude: dict) -> None:
    """Fail loudly if any excluded (held-out eval) frame survived into the training labels."""
    if game_id in exclude.get("game_ids", set()):
        raise AssertionError(
            f"{game_id} is a held-out eval game and must not be in training"
        )
    for lo, hi in exclude.get("frame_ranges", {}).get(game_id, []):
        leaked = [f for f in labels if lo <= f <= hi]
        if leaked:
            raise AssertionError(
                f"{game_id}: {len(leaked)} labels in held-out range {lo}..{hi} (e.g. {leaked[:5]})"
            )


# ---------------------------------------------------------------------------
# Excluded targets: labels that must never train any model (DECISIONS 2026-12-05, EXP-PROV-1)
# ---------------------------------------------------------------------------

EXCLUDED_TARGETS_PATH = Path(__file__).with_name("excluded_targets.json")
# the far-label sets known to have no resolvable game (DECISIONS round 9): left out whole
IDENTITY_LESS_SETS_PATH = Path(__file__).with_name("identity_less_sets.json")


def identity_less_sets(path=None) -> dict:
    """``{"sets": [names], "sha256": file digest}`` of the pinned identity-less far-label sets.
    A builder leaves exactly these out when their game cannot be resolved; any other such set
    fails the build (a new set cannot silently vanish from training)."""
    import hashlib  # noqa: PLC0415

    blob = Path(path or IDENTITY_LESS_SETS_PATH).read_bytes()
    return {
        "sets": sorted(json.loads(blob)["sets"]),
        "sha256": hashlib.sha256(blob).hexdigest(),
    }


def leave_out_unresolved(set_name: str, err: Exception, pinned: dict) -> str:
    """The reason a set whose game cannot be resolved is left out, if it is a pinned
    identity-less set; otherwise re-raise ``err`` (hard fail)."""
    if set_name not in pinned["sets"]:
        raise UnresolvedGameError(
            f"{err} It is not one of the pinned identity-less sets "
            f"({IDENTITY_LESS_SETS_PATH.name}); give its clip a game.json or pin it."
        ) from err
    return "game unresolvable (a pinned identity-less set)"


_ENTRY_KEYS = ("game_id", "set", "seg", "f", "a", "src", "ts")


def _same_time(click_ts, entry_ts) -> bool:
    """Two ISO verdict times (a click's ``submitted_at``, a row's ``ts``) are the same instant.
    Integer ``ts`` values are bulk write times, never a verdict's, so they never match."""
    from datetime import datetime  # noqa: PLC0415

    if not (isinstance(click_ts, str) and isinstance(entry_ts, str)):
        return False
    if click_ts == entry_ts:
        return True
    try:
        return datetime.fromisoformat(click_ts) == datetime.fromisoformat(entry_ts)
    except ValueError:
        return False


class ExcludedTargetError(SystemExit):
    """The exclusion could not be applied exactly. A ``SystemExit`` so every CLI that builds
    training targets exits non-zero."""


class UnresolvedGameError(ExcludedTargetError):
    """A far-label set whose game cannot be resolved (no game.json with a game_id beside its
    clip). Its clicks cannot be checked against the exclusion list or the held-out games: a
    builder either leaves the whole set out, recording that it did, or fails."""


class TargetExclusions:
    """The committed list of ``ball_labels.jsonl`` rows that must never become a training target
    or evaluation truth (``excluded_targets.json``). The per-game stores are canonical and
    append-only, so the rows stay on disk and :func:`load_human_labels` drops them, explicitly,
    for every caller:

    * each dropped row is logged; builders record :meth:`summary` (the list's sha256 + per-game
      counts) in their output, and consumers check it with :func:`require_exclusion_record`;
    * hard-fails if the list is missing or unparseable, if a listed row is not found in a game
      being loaded (the data drifted), if an entry's matching rows differ from each other, if a
      row matches two entries, or if a listed segment is loaded under another ``game_id``.

    A game's entries are the ones whose ``seg`` (a recording's unique file name) is among the
    game's segments. A row matches an entry on ``seg`` + ``f`` + ``a`` + ``src``, and for
    ``a == "ball"`` its point within ``match_px`` of the entry's ``(x, y)``. The review-set name is
    NOT part of the match: one click is sometimes saved under two set names (same time stamp,
    same point), and every copy is the same target. Copies within ``match_px`` of each other are
    dropped together and counted as duplicates; copies further apart hard-fail."""

    def __init__(self, path: Path | str | None = None):
        p = Path(path) if path else EXCLUDED_TARGETS_PATH
        try:
            raw = p.read_bytes()
            doc = json.loads(raw.decode("utf-8"))
            self.match_px = float(doc["_meta"]["match_px"])
            if not (math.isfinite(self.match_px) and self.match_px > 0):
                raise ValueError(
                    f"match_px {self.match_px} is not a finite positive number"
                )
            entries = list(doc["targets"])
            for r in entries:
                missing = [k for k in _ENTRY_KEYS if k not in r]
                if r.get("a") == "ball":
                    missing += [k for k in ("x", "y") if r.get(k) is None]
                if missing:
                    raise ValueError(f"entry {r} lacks {missing}")
                if r.get("a") == "ball" and not all(
                    math.isfinite(float(r[k])) and float(r[k]) >= 0 for k in ("x", "y")
                ):
                    raise ValueError(f"entry {r} has a non-finite or negative point")
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise ExcludedTargetError(
                f"exclusion list {p} is missing or unparseable ({e}); refusing to build "
                "training targets without it"
            ) from e
        self.path = p
        self.sha256 = hashlib.sha256(raw).hexdigest()
        self.n_targets = len(entries)
        self._entries = list(enumerate(entries))
        self._active: list[tuple[int, dict]] = []
        self._seen: dict[int, list] = {}
        self.excluded: dict[str, int] = {}  # targets (entries) applied, per game
        self.rows_dropped: dict[str, int] = {}  # rows dropped, duplicates included
        self.duplicates: dict[str, int] = {}  # extra copies of one target
        self.final_dropped: dict[
            str, int
        ] = {}  # final labels on listed frames, dropped
        self.set_clicks_dropped: dict[str, int] = {}  # far-label set copies, dropped
        self.applied = False  # True once any data went through it
        self._in_game = False  # one game's rows at a time (not for use across threads)
        self.time_copies: dict[str, int] = {}  # rows dropped by a listed verdict's time
        self.non_human_dropped: dict[
            str, int
        ] = {}  # set rows that are not a person's verdict
        self._copy_frames: set[tuple] = set()  # (seg, f) of those rows
        # ball_labels rows whose src is not human (the labeller saved the reference tool's hints)
        self.non_human_label_rows: dict[str, int] = {}
        # a person's rows on a listed frame other than the listed row itself (load_human_labels)
        self.listed_frame_labels: dict[str, int] = {}

    def start_game(self, offsets: dict[str, int], game_id: str | None = None) -> None:
        """Before reading one game's rows: its entries are those on its segments. Also every
        entry filed under ``game_id`` must be on one of them (else the data drifted)."""
        if self._in_game:
            raise ExcludedTargetError(
                "TargetExclusions: a game is already being loaded; one at a time"
            )
        self.applied = True
        segs = set(offsets)
        self._active = [(i, r) for i, r in self._entries if r["seg"] in segs]
        if game_id is not None:
            wrong = {r["game_id"] for _i, r in self._active} - {game_id}
            if wrong:
                raise ExcludedTargetError(
                    f"{game_id}: its segments carry exclusion entries filed under {sorted(wrong)}; "
                    "the game identity and the list disagree"
                )
            lost = [r for _i, r in self._entries if r["game_id"] == game_id]
            lost = [r for r in lost if r["seg"] not in segs]
            if lost:
                raise ExcludedTargetError(
                    f"{game_id}: {len(lost)} exclusion entr(ies) name segments the game does not "
                    f"have (data drift), e.g. {lost[0]['seg']}; refusing"
                )
        # entry index -> the matched rows' points (None for a non-ball entry)
        self._seen = {i: [] for i, _r in self._active}
        self._time_hits: dict[str, int] = defaultdict(int)
        self._in_game = True

    def drop(self, row: dict) -> bool:
        """True if ``row`` (one parsed ``ball_labels.jsonl`` object) is on the list: log it."""
        hits = []
        for i, r in self._active:
            if (
                row.get("seg") != r["seg"]
                or row.get("a") != r["a"]
                or row.get("src") != r["src"]
                or int(row.get("f", -1)) != int(r["f"])
            ):
                continue
            p = None
            if r["a"] == "ball":
                p = row.get("p")
                if (
                    p is None
                    or math.hypot(p[0] - r["x"], p[1] - r["y"]) > self.match_px
                ):
                    continue
            hits.append((i, r, p))
        if not hits:
            # the same verdict saved under another seg/f (a set whose frames map elsewhere):
            # its verdict time names it. Only real verdict times (ISO strings) match.
            t = row.get("ts")
            same = [
                r
                for _i, r in self._active
                if isinstance(r["ts"], str)
                and isinstance(t, str)
                and _same_time(t, r["ts"])
            ]
            if same:
                r = same[0]
                self._time_hits[r["game_id"]] += 1
                self._copy_frames.add((row.get("seg"), int(row.get("f", -1))))
                print(
                    f"EXCLUDED TARGET TIME COPY {r['game_id']} {row.get('seg')} f{row.get('f')} "
                    f"{row.get('a')} = listed {r['seg']} f{r['f']} (row set {row.get('set')}; "
                    f"{self.path.name} {self.sha256[:16]})",
                    flush=True,
                )
                return True
        if len(hits) > 1:
            raise ExcludedTargetError(
                f"a ball_labels row ({row.get('seg')} f{row.get('f')} {row.get('a')}) matches "
                f"{len(hits)} exclusion entries; the list is ambiguous, refusing"
            )
        for i, r, p in hits:
            dup = " DUPLICATE" if self._seen[i] else ""
            self._seen[i].append(p)
            print(
                f"EXCLUDED TARGET{dup} {r['game_id']} {r['seg']} f{r['f']} {r['a']} "
                f"(row set {row.get('set')}; {self.path.name} {self.sha256[:16]})",
                flush=True,
            )
        return bool(hits)

    def finish_game(self) -> None:
        """After a game's rows were read: every entry on its segments matched at least one row,
        and an entry's copies (one click saved twice) agree within ``match_px``."""
        self._in_game = False
        missing = [r for i, r in self._active if not self._seen[i]]
        if missing:
            raise ExcludedTargetError(
                f"{len(missing)} exclusion entr(ies) not found (the data drifted): "
                f"{[(r['game_id'], r['seg'], r['f'], r['a']) for r in missing[:5]]}; refusing"
            )
        differ = []
        for i, r in self._active:
            pts = [p for p in self._seen[i] if p is not None]
            if any(
                math.hypot(p[0] - q[0], p[1] - q[1]) > self.match_px
                for p in pts
                for q in pts
            ):
                differ.append((r["game_id"], r["seg"], r["f"], pts))
        if differ:
            raise ExcludedTargetError(
                f"{len(differ)} exclusion entr(ies) match rows that differ from each other "
                f"(ambiguous): {differ[:5]}; refusing"
            )
        # per game, overwritten (not added) so a game loaded twice is counted once
        tgt: dict[str, int] = defaultdict(int)
        rows: dict[str, int] = defaultdict(int)
        for i, r in self._active:
            tgt[r["game_id"]] += 1
            rows[r["game_id"]] += len(self._seen[i])
        for g in tgt:
            self.excluded[g] = tgt[g]
            self.rows_dropped[g] = rows[g]
            self.duplicates[g] = rows[g] - tgt[g]
            self.time_copies[g] = self._time_hits.get(g, 0)
        self._active = []

    def require_no_entries(self, game_id: str) -> None:
        """A game loaded without its ``ball_labels.jsonl``: its listed rows cannot be found."""
        self.applied = True
        n = sum(r["game_id"] == game_id for _i, r in self._entries)
        if n:
            raise ExcludedTargetError(
                f"{game_id}: {n} exclusion entr(ies) but no ball_labels.jsonl was loaded "
                "(data drift); refusing"
            )

    def listed_frames(self, offsets: dict[str, int]) -> set[int]:
        """Global frames (under ``offsets``) of every entry on these segments. A builder drops
        ANY final label there: with the listed verdict gone, a linked or reference-track pick on
        that frame (or one a listed ``not_visible`` used to suppress) must not become a target."""
        self.applied = True
        return {
            offsets[r["seg"]] + int(r["f"])
            for _i, r in self._entries
            if r["seg"] in offsets
        } | {offsets[s] + f for s, f in self._copy_frames if s in offsets}

    def drop_final_labels(
        self, game_id: str, offsets: dict[str, int], labels: dict
    ) -> dict:
        """``labels`` ({global_frame: ...}) without the listed frames; logged and counted."""
        listed = self.listed_frames(offsets)
        gone = sorted(f for f in labels if f in listed)
        for f in gone:
            print(f"EXCLUDED FRAME {game_id} g{f} (final label dropped)", flush=True)
        self.final_dropped[game_id] = len(gone)
        return {f: v for f, v in labels.items() if f not in listed}

    def set_identity(self, set_dir: Path, manifest: dict, read=None) -> tuple[str, str]:
        """A far-label set's ``(name, game_id)``, both read from inside its files, never from
        the directory name: the name is the manifest's ``set``; the game is the ``game_id`` of
        the ``game.json`` beside the manifest's ``clip`` (in the clip's directory, or in the
        clip itself when it is a recording directory). Hard-fails if the manifest names another
        set, or the game cannot be resolved, so no set's clicks pass through unchecked.
        ``read``: reads the game.json (a build's store_versions.ReadOnce: the bytes it hashed)."""
        name = manifest.get("set")
        if not name or name != Path(set_dir).name:
            raise ExcludedTargetError(
                f"{set_dir}: manifest names set {name!r}, not the directory's; refusing to "
                "read its clicks without a verified identity"
            )
        clip = str(manifest.get("clip") or "")
        gj = set_game_json_path(manifest)
        game_id = None
        if gj is not None and gj.is_file():
            try:
                raw = read(gj) if read is not None else gj.read_bytes()
                game_id = json.loads(raw.decode("utf-8")).get("game_id")
            except (OSError, ValueError) as e:
                raise ExcludedTargetError(f"{set_dir}: {gj} unreadable ({e})") from e
        if not game_id:
            raise UnresolvedGameError(
                f"{set_dir}: its game cannot be resolved (clip {clip!r} has no game.json with "
                "a game_id); refusing to read its clicks unchecked against the exclusion list. "
                "Leave the set out of this build."
            )
        return str(name), str(game_id)

    def filter_set_clicks(
        self, set_name: str, game_id: str, clicks: list[dict], frame_map=None
    ) -> list[dict]:
        """For a reader of far-label review sets (``labels.json``, which bypass
        ``load_human_labels``), with ``(set_name, game_id)`` from :meth:`set_identity`: a set
        on the list hard-fails; in any other set of a listed game, a ``ball`` click within
        ``match_px`` of a listed point is the same click saved again, so it is dropped (logged,
        counted). A verdict of any action on a listed frame is dropped too: ``frame_map``
        (:func:`set_frame_map`) maps the set's ``frame_idx`` to ``seg``/``f``, required for a
        set of a listed game. The mapping is not the only rule, because some listed rows name
        another segment than the set's clip (2026-12-06: two Cleveland ``__seg12`` copies
        are caught only by point and time); every rule drops, none keeps.

        Only a person's verdicts are clicks: a row whose ``source`` is not ``human`` (a hint the
        labeller pre-filled from the reference tool, never confirmed) is dropped, logged and
        counted. Two verdicts on one frame hard-fail. In a set of a listed game every person's
        click must carry its ``submitted_at``: without it, a copy of a listed verdict could not
        be told apart, so the set is refused."""
        self.applied = True
        if set_name in self.sets:
            raise ExcludedTargetError(
                f"review set {set_name} is on the exclusion list; refusing to read it"
            )
        human = [c for c in clicks if c.get("source") == "human"]
        if len(human) != len(clicks):
            n_other = len(clicks) - len(human)
            self.non_human_dropped[game_id] = (
                self.non_human_dropped.get(game_id, 0) + n_other
            )
            print(
                f"NOT A PERSON'S VERDICT {game_id} set {set_name}: {n_other} row(s) with "
                "source other than human dropped",
                flush=True,
            )
        clicks = human
        # a reference row beside a person's verdict on one frame is just dropped above.
        # Frames compare as integers (consumers int() them: 10 and "10" are one frame)
        frames = [frame_of(c, f"review set {set_name}") for c in clicks]
        if len(set(frames)) != len(frames):
            dup = sorted({f for f in frames if frames.count(f) > 1}, key=str)
            raise ExcludedTargetError(
                f"review set {set_name}: {len(dup)} frame(s) carry two verdicts "
                f"(e.g. frame_idx {dup[0]}); refusing an ambiguous set"
            )
        if any(r["game_id"] == game_id for _i, r in self._entries):
            untimed = [c for c in clicks if not _is_iso_time(c.get("submitted_at"))]
            if untimed:
                raise ExcludedTargetError(
                    f"review set {set_name} of listed game {game_id}: {len(untimed)} click(s) "
                    f"have no submitted_at (e.g. frame_idx {untimed[0].get('frame_idx')}); a "
                    "copy of a listed verdict could not be recognised, refusing"
                )
        game = game_id
        listed_frames = {
            (r["seg"], int(r["f"])) for _i, r in self._entries if r["game_id"] == game
        }
        if frame_map is CALLER_APPLIES_FRAME_RULE:
            import sys  # noqa: PLC0415

            g = sys._getframe(1).f_globals
            spec = g.get("__spec__")
            # by its import name: run as ``python -m``, render_gate's __name__ is __main__
            caller = spec.name if spec is not None else g.get("__name__")
            if caller != "training.cli.render_gate":
                raise ExcludedTargetError(
                    f"review set {set_name}: CALLER_APPLIES_FRAME_RULE is render_gate's "
                    f"truth reader's alone (it applies the frame rule itself); {caller} "
                    "must pass set_frame_map"
                )
        if listed_frames and frame_map is None:
            raise ExcludedTargetError(
                f"review set {set_name} of listed game {game_id}: read without its frame "
                "mapping (set_frame_map); its verdicts cannot be checked against listed "
                "frames, refusing"
            )
        pts = [
            (r["x"], r["y"])
            for _i, r in self._entries
            if r["game_id"] == game and r["a"] == "ball"
        ]
        # ISO verdict times only: an integer ts is a bulk write time, not a verdict's
        times = [
            r["ts"]
            for _i, r in self._entries
            if r["game_id"] == game and isinstance(r["ts"], str)
        ]
        kept, n = [], 0
        for c in clicks:
            if (c.get("x") is None) != (c.get("y") is None):
                raise ExcludedTargetError(
                    f"review set {set_name}: frame {c.get('frame_idx')} has only one coordinate "
                    f"({c.get('x')!r}, {c.get('y')!r}); refusing"
                )
            if c.get("x") is not None:
                try:
                    finite = math.isfinite(float(c["x"])) and math.isfinite(
                        float(c["y"])
                    )
                except (KeyError, TypeError, ValueError):
                    finite = False
                if not finite:
                    raise ExcludedTargetError(
                        f"review set {set_name}: frame {c.get('frame_idx')} has a point that "
                        f"is not a finite number ({c.get('x')!r}, {c.get('y')!r}); refusing"
                    )
            at_point = (
                c.get("action") == "ball"
                and c.get("x") is not None
                and any(
                    math.hypot(float(c["x"]) - x, float(c["y"]) - y) <= self.match_px
                    for x, y in pts
                )
            )
            # a listed verdict of any action (not_visible has no point) copied here: same time
            at_time = any(_same_time(c.get("submitted_at"), t) for t in times)
            # any verdict on a listed frame, whatever its action, point or time
            at_frame = False
            if listed_frames and frame_map is not CALLER_APPLIES_FRAME_RULE:
                sf = frame_map(int(c["frame_idx"]))
                if sf is None:  # a frame with no place on the game's segments
                    raise ExcludedTargetError(
                        f"review set {set_name} of listed game {game_id}: frame_idx "
                        f"{c['frame_idx']} has no place on the game's segments (clip of "
                        "no known kind, or past its segment); it cannot be checked against "
                        "listed frames, refusing"
                    )
                at_frame = sf in listed_frames
            if at_point or at_time or at_frame:
                n += 1
                print(
                    f"EXCLUDED TARGET DUPLICATE {game} set {set_name} "
                    f"frame_idx {c.get('frame_idx')} {c.get('action')} "
                    f"({self.path.name} {self.sha256[:16]})",
                    flush=True,
                )
                continue
            kept.append(c)
        if n:
            self.set_clicks_dropped[game] = self.set_clicks_dropped.get(game, 0) + n
        return kept

    def is_listed_time(self, game_id: str | None, ts) -> bool:
        """``ts`` is the verdict time of a listed row of ``game_id``."""
        self.applied = True
        return any(
            r["game_id"] == game_id and _same_time(ts, r["ts"])
            for _i, r in self._entries
        )

    @property
    def sets(self) -> set[str]:
        """Review-set names the list draws from (whole sets have no surviving record)."""
        return {r["set"] for _i, r in self._entries}

    def summary(self) -> dict:
        """For the build's output manifest."""
        return {
            "list": self.path.name,
            "sha256": self.sha256,
            "n_targets": self.n_targets,
            "match_px": self.match_px,
            "per_game": dict(sorted(self.excluded.items())),
            "total": sum(self.excluded.values()),
            "rows_dropped_per_game": dict(sorted(self.rows_dropped.items())),
            "duplicate_rows_per_game": {
                g: n for g, n in sorted(self.duplicates.items()) if n
            },
            "non_human_label_rows_dropped_per_game": {
                g: n for g, n in sorted(self.non_human_label_rows.items()) if n
            },
            "listed_frame_labels_dropped_per_game": {
                g: n for g, n in sorted(self.listed_frame_labels.items()) if n
            },
            "non_human_set_rows_dropped_per_game": {
                g: n for g, n in sorted(self.non_human_dropped.items()) if n
            },
            "time_copies_per_game": {
                g: n for g, n in sorted(self.time_copies.items()) if n
            },
            "final_labels_dropped_per_game": {
                g: n for g, n in sorted(self.final_dropped.items()) if n
            },
            "set_clicks_dropped_per_game": {
                g: n for g, n in sorted(self.set_clicks_dropped.items()) if n
            },
            # False = the list was loaded but no data went through it: consumers refuse that
            "applied": self.applied,
        }


_DEFAULT_EXCLUSIONS: TargetExclusions | None = None


def default_exclusions() -> TargetExclusions:
    """The committed list, loaded once per process (``load_human_labels`` applies it to every
    caller that does not pass its own :class:`TargetExclusions`)."""
    global _DEFAULT_EXCLUSIONS
    cur = _DEFAULT_EXCLUSIONS
    # reloaded whenever the file's bytes change, so a long-lived process never checks
    # records against a list that has since been revised
    if (
        cur is None
        or cur.path != EXCLUDED_TARGETS_PATH
        or hashlib.sha256(EXCLUDED_TARGETS_PATH.read_bytes()).hexdigest() != cur.sha256
    ):
        _DEFAULT_EXCLUSIONS = cur = TargetExclusions()
    return cur


def require_exclusion_record(record: dict | None, what: str) -> None:
    """For a consumer of built targets (a store, tiles, selector labels): hard-fail unless
    ``record`` (the builder's :meth:`TargetExclusions.summary`) names the CURRENT list."""
    now = default_exclusions()
    if not record:
        raise ExcludedTargetError(
            f"{what}: no exclusion record; it was built before the exclusion list "
            "(DECISIONS 2026-12-05 (g)). Rebuild it."
        )
    if record.get("sha256") != now.sha256 or record.get("n_targets") != now.n_targets:
        raise ExcludedTargetError(
            f"{what}: built against exclusion list {str(record.get('sha256'))[:16]} "
            f"({record.get('n_targets')} entries), current is {now.sha256[:16]} "
            f"({now.n_targets}). Rebuild it."
        )
    if not isinstance(record.get("per_game"), dict):
        raise ExcludedTargetError(
            f"{what}: its exclusion record has no per-game counts. Rebuild it."
        )
    if record.get("applied") is not True:
        raise ExcludedTargetError(
            f"{what}: its exclusion record names the current list but says no data went "
            "through it. Rebuild it."
        )


LEGACY_REFILTER_HELP = (
    "evaluation only: accept a candidate dump made before exclusion records by re-applying "
    "the current list to its truth (every listed ball point within match_px dropped; logged "
    "LEGACY with per-game counts). Never accepted by a training builder."
)


def dump_truth(dump: dict, what: str, legacy_refilter: bool = False) -> dict:
    """The truth ``balls`` of an ``eval_detector --dump-cands`` pickle, once its record is
    shown to name the current exclusion list (DECISIONS 2026-12-05 (g)). A dump with no record
    (made before records) is refused: rebuild it. Evaluation and replay tools may pass
    ``legacy_refilter`` (their ``--legacy-refilter`` flag, Orchestrator 2026-12-05): the dump
    has no game identity, so its truth is re-filtered against EVERY listed ball point (copies
    and time copies of a listed verdict carry its point), and the drops are printed as a
    ``LEGACY`` JSON record, per listed game. A stabilized legacy dump is refused even then:
    its truth was shifted off the raw pixels the list holds. Training builders never pass it."""
    rec = dump.get("excluded_targets")
    if rec is not None or not legacy_refilter:
        require_exclusion_record(rec, what)
        return dump["balls"]
    if dump.get("stabilize"):
        raise ExcludedTargetError(
            f"{what}: a stabilized dump with no exclusion record; its truth is shifted off the "
            "listed raw-pixel points, so it cannot be re-filtered. Rebuild it."
        )
    ex = default_exclusions()
    ex.applied = True
    pts = [(r["game_id"], r["x"], r["y"]) for _i, r in ex._entries if r["a"] == "ball"]
    keep: dict = {}
    dropped: dict[str, int] = defaultdict(int)
    for g, xy in dump["balls"].items():
        hit = [
            gid
            for gid, x, y in pts
            if math.hypot(float(xy[0]) - x, float(xy[1]) - y) <= ex.match_px
        ]
        if hit:
            dropped[hit[0]] += 1
        else:
            keep[g] = xy
    record = {
        "dump": what,
        "list": ex.path.name,
        "sha256": ex.sha256,
        "truth_in": len(dump["balls"]),
        "truth_kept": len(keep),
        "dropped_per_game": dict(sorted(dropped.items())),
    }
    print("LEGACY " + json.dumps({"legacy_refilter": record}), flush=True)
    return keep


STORE_KINDS = {
    "mining": lambda r: "mine_x" in r,
    "human crops": lambda r: str(r.get("file", "")).startswith("human_"),
}


def store_items_sha256(items, step: str) -> str:
    """sha256 of the store's item records of one kind (``STORE_KINDS``), order-independent:
    what a round's record names as the state it left, so a swapped item is seen even when the
    count is unchanged."""
    keep = sorted(json.dumps(r, sort_keys=True) for r in items if STORE_KINDS[step](r))
    return hashlib.sha256("\n".join(keep).encode("utf-8")).hexdigest()


def require_store_exclusions(index, what: str) -> None:
    """For the heatmap trainer, on the EXACT index it trains on (a pinned ``index_vN.json``
    included): the build, every mining round and every human-crop append must each carry a
    record of the current list. Items those steps added without a record are refused. Each
    round's record names the count of items it added (``items_added``), and those counts must
    sum to the store's items of that kind: a round appended without its own record cannot hide
    behind an earlier one."""
    if not isinstance(index, dict):
        raise ExcludedTargetError(
            f"{what}: a bare-list index has no exclusion record. Rebuild it."
        )
    require_exclusion_record(
        (index.get("summary") or {}).get("excluded_targets"), f"{what} (build)"
    )
    items = index.get("items") or []
    for key, step in (
        ("mining_excluded_targets", "mining"),
        ("human_crops_excluded_targets", "human crops"),
    ):
        added = sum(1 for r in items if STORE_KINDS[step](r))
        rounds = index.get(key)
        if rounds is None:
            if added:
                raise ExcludedTargetError(
                    f"{what}: has {step} items but no record of the exclusion list for them. "
                    "Rebuild it."
                )
            continue
        if not isinstance(rounds, list) or not rounds:
            raise ExcludedTargetError(
                f"{what}: {key} must be a non-empty list of records"
            )
        for n, rec in enumerate(rounds):
            require_exclusion_record(rec, f"{what} ({step} round {n + 1})")
            # a human-crops round made by an older builder may hold hint-centred negatives
            if step == "human crops" and rec.get("lineage") != CLEAN:
                raise ExcludedTargetError(
                    f"{what} (human crops round {n + 1}): recorded before lineage {CLEAN} "
                    "(its negatives may be centred on a model's hint). Rebuild the store."
                )
        counts = [rec.get("items_added") for rec in rounds]
        if not all(
            isinstance(c, int) and not isinstance(c, bool) and c >= 0 for c in counts
        ):
            raise ExcludedTargetError(
                f"{what}: a {step} round's record has no items_added count (a non-negative integer). Rebuild it."
            )
        if sum(counts) != added:
            raise ExcludedTargetError(
                f"{what}: the {step} rounds' records account for {sum(counts)} items, the "
                f"store holds {added}; a round was appended without its record. Rebuild it."
            )
        # the last round names the items it left: any item swapped since is refused
        if rounds[-1].get("items_after_sha256") != store_items_sha256(items, step):
            raise ExcludedTargetError(
                f"{what}: the {step} items are not the ones its last round recorded (changed "
                "since, or recorded before item hashes were). Rebuild it."
            )


# ---------------------------------------------------------------------------
# Reference_model track = the EXISTING tracker over AutoCam detections + human GT override
# ---------------------------------------------------------------------------


def reference_model_track(
    detections: dict[int, list[tuple]],
    polygon,
    *,
    geom=None,
    human_balls: dict[int, tuple[float, float]] | None = None,
    human_novis: set[int] | None = None,
    conf_floor: float = 0.06,
    backing_px: float = 45.0,
) -> dict[int, tuple[float, float]]:
    """Per-frame ball labels for reference_labeling = the **existing** tracker (``world_model.track_ball``)
    run over AutoCam's per-frame detection candidates, anchored by the human GT, kept only where a
    real detection backs the track (so coasted / guessed frames are dropped).

    This is the validated reference_model signal: the existing tracker over AutoCam detections lands within
    R15 m of the human far-GT **0.77** of the time (median 2.1 m) vs AutoCam's own viewport at 0.15
    (median 41 m). Human ``ball`` frames override (anchoring the track through AutoCam's failures);
    ``not_visible`` frames are emitted as empty (no ball). Needs a **valid** field geometry (the
    meters-smooth tracker); returns ``{}`` for neutral geometry.
    """
    from training.world_model.geometry import build_field_geometry
    from training.world_model.reranker import track_ball
    from training.world_model.tbd import Candidate

    human_balls = human_balls or {}
    human_novis = human_novis or set()
    if geom is None and polygon is not None:
        geom = build_field_geometry(np.asarray(polygon, dtype=np.float64))
    if geom is None or not getattr(geom, "valid", False):
        return {}

    gframes = sorted(set(detections) | set(human_balls))
    frames: list[list] = []
    for g in gframes:
        if g in human_balls:
            frames.append(
                [Candidate(x=human_balls[g][0], y=human_balls[g][1], score=1.0)]
            )
        elif g in human_novis:
            frames.append([])
        else:
            frames.append(
                [
                    Candidate(x=x, y=y, score=max(c, 1e-3))
                    for (x, y, c) in detections.get(g, [])
                    if c >= conf_floor
                ]
            )
    # frame_gaps[t] = gap INTO frame t (from t-1) — track_ball scales its smoothness budget and
    # teleport gate by it, so this MUST be the backward difference (gaps[0] unused).
    gaps = [4] + [gframes[i] - gframes[i - 1] for i in range(1, len(gframes))]
    track = track_ball(frames, geom, frame_gaps=gaps)

    out: dict[int, tuple[float, float]] = {}
    b2 = backing_px * backing_px
    for i, g in enumerate(gframes):
        if g in human_novis:
            continue
        if g in human_balls:
            out[g] = human_balls[g]
            continue
        if i not in track:
            continue
        tx, ty = track[i]
        # snap the label to the REAL detection the tracker is following (the actual ball pixel that
        # frame), not the Kalman-smoothed position — we train a ball DETECTOR, so the target must be
        # the ball, not a smoothed estimate. Drop the frame if no detection backs the track (coasted).
        cands = detections.get(g, [])
        if not cands:
            continue
        cx, cy, _ = min(cands, key=lambda c: (c[0] - tx) ** 2 + (c[1] - ty) ** 2)
        # the snapped detection must be IN-FIELD — the marathon's raw detections include off-field
        # false positives (sky/trees/nets), and the tracker can coast onto one; an off-field label is
        # garbage. Drop it if the backing detection is off the field polygon.
        if (cx - tx) ** 2 + (cy - ty) ** 2 <= b2 and bool(
            geom.is_in_support(np.asarray((cx, cy)), margin_px=50.0)[0]
        ):
            out[g] = (cx, cy)
    return out


# ---------------------------------------------------------------------------
# Top-level builder
# ---------------------------------------------------------------------------


# Provenance of built supervision (DECISIONS 2026-12-05 (g), overnight decisions). CLEAN = every
# target is a person's label (human rows, or linked labels each carrying a person's verdict).
# NON_CLEAN = the reference tool's track supplied targets; only an explicit flag builds it, and
# every trainer on a selectable path refuses it.
# CLEAN carries the lineage it was built under. An artifact recorded under an older one is
# refused by every verifier (require_clean) until it is rebuilt (DECISIONS 2026-12-05 (g),
# rebuilt lazily by the consuming step's owner). prov5: linked files carry the linker's
# producer record, selector gold snaps to its own frame (gold_tol 0), set verdicts need an
# integer frame and an aware UTC time. prov6: human-crop negatives come only from not_visible
# verdicts on all three frames of the crop, never centred on a hint (prov5 stores may hold
# hint-centred negatives: EXP-PROV-4). prov7 (round 13): far-label frames on the one shared
# FrameBasis; from 572d6bd7 to round 11 the heatmap base build could cut a segment set's labels
# from another segment's frames, so prov6 stores and labels are rebuilt, never trusted on
# "none were built".
CLEAN = "CLEAN:prov7"

# The games no training or validation split may contain, by canonical game ID (the
# registry's), never by a token in a set, clip or directory name: a name can be anything.
# The ball gate's three games (EXP-BALL-75/-79), and Irondequoit 06.15, the other eval-only
# game (held out by name tokens until review round 9).
GATE_GAMES = (
    "heat__2026.05.31_vs_Spencerport_gold_2_away",
    "heat__2026.07.12_vs_Niagara_Falls_Soccer_Club_away",
    "heat__2026.07.06_vs_Chili_Vortex_away",
)
HELD_OUT_GAMES = (*GATE_GAMES, "heat__2026.06.15_vs_Irondequoit_away")


def held_out_digest() -> str:
    """sha256 of the sorted :data:`HELD_OUT_GAMES`: recorded by every store and published
    run, so one built while a game now held out was still trainable is refused."""
    import hashlib  # noqa: PLC0415

    return hashlib.sha256(json.dumps(sorted(HELD_OUT_GAMES)).encode()).hexdigest()


def require_held_out_record(value, what: str) -> None:
    """Hard-fail unless ``value`` is :func:`held_out_digest` of the CURRENT list: weights,
    checkpoints and stores built under an older held-out list (before Irondequoit 06.15 was
    held out) are never trained from or seeded from (Review gate round 10)."""
    if value != held_out_digest():
        raise ExcludedTargetError(
            f"{what}: built under held-out list {str(value)[:16]!r}, not the current "
            f"{held_out_digest()[:16]} ({', '.join(HELD_OUT_GAMES)}); rebuild it"
        )


def set_game_json_path(manifest: dict) -> Path | None:
    """The game.json that names a far-label set's game: beside its manifest's absolute
    ``clip`` (or inside the clip when that is a recording directory)."""
    cp = Path(str(manifest.get("clip") or ""))
    if not cp.is_absolute():
        return None
    return (cp if cp.is_dir() else cp.parent) / "game.json"


# ``filter_set_clicks(..., frame_map=CALLER_APPLIES_FRAME_RULE)``: the caller drops verdicts on
# listed frames itself, after this call, from its own verified seg/f mapping (render_gate's
# truth sets: game.json offsets checked row by row, a frame-less manifest refused). The filter
# then applies only the name, point and time rules, so what it drops is a copy.
CALLER_APPLIES_FRAME_RULE = object()


def set_frame_map(manifest: dict, read=None):
    """``frame_idx -> (seg, f)`` for a far-label set, through the one shared basis
    (:class:`training.data_prep.segment_decode.FrameBasis`: the clip's kind, game.json's
    segments, the manifest's own seg/f checked against both). ``read``: a build's ReadOnce
    reader. game.json is loaded on first use (only a set of a listed game is mapped); a
    clip of no known kind maps every frame to None, which the filter refuses."""
    from training.data_prep.segment_decode import FrameBasis  # noqa: PLC0415

    clip = str(manifest.get("clip") or "")
    if not clip:
        raise ExcludedTargetError("a far-label set with no clip has no frame mapping")
    basis: list = []

    def to_segf(fi: int):
        if not basis:
            gjp = set_game_json_path(manifest)
            if gjp is None:
                raise ExcludedTargetError(f"{clip}: no game.json, so no frame mapping")
            raw = read(gjp) if read is not None else gjp.read_bytes()
            segs = json.loads(raw.decode("utf-8")).get("segments")
            try:
                basis.append(FrameBasis(clip, segs, manifest.get("frames")))
            except SystemExit as e:
                raise ExcludedTargetError(str(e)) from e
        return basis[0].to_segf(fi)

    return to_segf


def require_not_held_out(game_id: str, what: str) -> None:
    """Hard-fail if ``game_id`` is one of :data:`HELD_OUT_GAMES`."""
    if game_id in HELD_OUT_GAMES:
        raise ExcludedTargetError(
            f"{what}: game {game_id} is held out of all training (HELD_OUT_GAMES); refusing"
        )


NON_CLEAN = "NON_CLEAN"
_OLDER_CLEAN = ("CLEAN", "CLEAN:prov5", "CLEAN:prov6")
ALLOW_REFERENCE_TRACK_HELP = (
    "supervise from the reference tool's track (positions no person confirmed). The output is "
    "marked provenance NON_CLEAN and every trainer on a selectable path refuses it "
    "(DECISIONS 2026-12-05 (g))"
)


class ProvenanceError(RuntimeError):
    """Built supervision that is not a person's labels reached a selectable path."""


def require_clean(prov, what: str) -> None:
    """For a trainer on a selectable path: refuse anything but CLEAN supervision (a missing
    record is refused too: it was built before provenance was recorded)."""
    if prov in _OLDER_CLEAN:
        raise ProvenanceError(
            f"{what}: provenance {prov!r} was recorded before lineage {CLEAN!r} (person-only "
            "negatives, linked producer records, exact-frame selector gold, strict verdict "
            "times); rebuild it"
        )
    if prov != CLEAN:
        raise ProvenanceError(
            f"{what}: provenance {prov!r}; a selectable model trains only on CLEAN "
            "supervision (human labels only, DECISIONS 2026-12-05). Rebuild without "
            "--allow-reference-track"
        )


def build_reference_label_games(
    game_configs: list[dict],
    *,
    exclude: dict | None = None,
    base_stride: int = 4,
    dense_stride: int = 2,
    conf_floor: float = 0.06,
    backing_px: float = 45.0,
    max_per_game: int | None = None,
    report: bool = True,
    direct: bool | None = None,
    exclusions: TargetExclusions | None = None,
    allow_reference_track: bool = False,
    blobs=None,
) -> list[dict]:
    """Turn per-game configs into the ``games`` list consumed by ``build_heatmap_crops``.

    ``blobs``: the build's sealed store_versions.ReadOnce: each game's detections and human
    labels are parsed from the bytes hashed before the build, never reopened.

    Each ``game_config``: ``{game_id, video, segments, polygon, detections, human_labels?, split?,
    camera?, team?, target_width?, video_rotation?}`` (``detections``/``human_labels`` are sidecar
    paths). The per-frame reference_model = :func:`reference_model_track` (existing tracker over AutoCam detections,
    human-GT-anchored, detection-backed); human ``ball`` frames are kept in full, the rest are
    subsampled. Output game: ``{game_id, video, polygon, labels:{frame:(x,y)}, split, ...}``.

    The committed exclusion list is always applied to the human labels (``exclusions``, or the
    default list); pass your own :class:`TargetExclusions` to record its :meth:`summary` in the
    build's output manifest.

    By default only a person's labels supervise (``direct``: linked labels that each carry a
    person's verdict, plus ``src == "human"`` rows); every game is marked provenance CLEAN.
    The reference tool's track (``direct=False``) needs ``allow_reference_track=True`` and
    marks every game NON_CLEAN.
    """
    if direct is None:
        direct = not allow_reference_track
    if not direct and not allow_reference_track:
        raise ProvenanceError(
            "reference-track supervision needs allow_reference_track=True "
            "(--allow-reference-track); its output is NON_CLEAN"
        )
    prov = CLEAN if direct else NON_CLEAN
    # each large source is parsed once and its bytes dropped (not held for the whole build)
    read = blobs.take if blobs is not None else None
    exclusions = exclusions if exclusions is not None else TargetExclusions()
    exclude = exclude or {"game_ids": set(), "frame_ranges": {}}
    games: list[dict] = []
    for gc in game_configs:
        gid = gc["game_id"]
        if gid in exclude.get("game_ids", set()):
            if report:
                print(f"{gid}: SKIP (held-out eval game)")
            continue

        offsets = seg_offsets(gc["segments"])
        polygon = gc.get("polygon")
        detections = (
            load_confirmed_labels(
                _read_text(read, gc["detections"]),
                offsets,
                exclusions,
                gid,
                empty_ok=bool(gc.get("linked_empty_ok")),
            )
            if direct
            else load_detections(_read_text(read, gc["detections"]), offsets)
        )
        human_balls: dict[int, tuple[float, float]] = {}
        human_novis: set[int] = set()
        human_src = gc.get("human_src")
        if prov == CLEAN:
            if human_src not in (None, "human"):
                raise ProvenanceError(
                    f"{gid}: human_src {human_src!r} in a CLEAN build; only src human rows "
                    "are a person's labels"
                )
            human_src = "human"
        if gc.get("human_labels"):
            human_balls, human_novis = load_human_labels(
                _read_text(read, gc["human_labels"]),
                offsets,
                src=human_src,
                exclusions=exclusions,
                game_id=gid,
            )
        else:
            exclusions.require_no_entries(gid)

        if direct:
            # ``detections`` are ALREADY-LINKED labels (one per frame, e.g. clean_label_proposals
            # link): take them as-is — no second whole-game tracker pass (its smoother would move
            # a burst's picks across bursts thousands of frames apart) — human GT overrides.
            track = {
                g: (c[0][0], c[0][1])
                for g, c in detections.items()
                if c and g not in human_novis
            }
            track.update(human_balls)
        else:
            track = reference_model_track(
                detections,
                polygon,
                human_balls=human_balls,
                human_novis=human_novis,
                conf_floor=conf_floor,
                backing_px=backing_px,
            )
        if not track:
            if report:
                print(f"{gid}: 0 reference_model labels (neutral geometry?) — skipped")
            continue

        # strip held-out eval frames before subsampling
        for lo, hi in exclude.get("frame_ranges", {}).get(gid, []):
            track = {f: xy for f, xy in track.items() if not (lo <= f <= hi)}

        # keep every human GT label; subsample the (dense) tracked frames
        human_frames = set(human_balls)
        auto = {f: xy for f, xy in track.items() if f not in human_frames}
        # restrict AutoCam labels to the actual halves — drop warm-up / halftime / pre-&-post-game
        # where AutoCam tracks players, not a game ball (human far-GT is exempt: it's in-play & clean)
        ranges = active_play_ranges(gc["segments"], gc.get("game_state"))
        if ranges:
            n_before = len(auto)
            auto = {
                f: xy
                for f, xy in auto.items()
                if any(lo <= f <= hi for lo, hi in ranges)
            }
            if report:
                print(
                    f"  {gid}: active-play filter {n_before} -> {len(auto)} auto labels"
                )
        kept = (
            dict(auto)  # direct labels are already sparse: never thin them
            if direct
            else subsample(auto, base_stride=base_stride, dense_stride=dense_stride)
        )
        # hard per-game cap (uniform over the game) — bounds crop count / build time for a fast
        # first run; the turn-densification means base_stride alone doesn't reliably thin.
        if max_per_game and len(kept) > max_per_game:
            ks = sorted(kept)
            picks = {ks[int(i * len(ks) / max_per_game)] for i in range(max_per_game)}
            kept = {f: xy for f, xy in kept.items() if f in picks}
        labels = dict(kept)
        labels.update({f: track[f] for f in human_frames if f in track})
        # whatever the label's source, nothing is a target on a listed frame
        labels = exclusions.drop_final_labels(gid, offsets, labels)

        _assert_no_eval_leak(labels, gid, exclude)
        if not labels:
            if report:
                print(f"{gid}: 0 labels — skipped")
            continue

        out = {
            "game_id": gid,
            "provenance": prov,
            "video": gc["video"],
            "game_dir": gc.get("game_dir"),
            # the game.json parsed from the bytes the build hashed (the decoder's segments)
            "game_json": gc.get("game_json"),
            "polygon": polygon,
            "labels": labels,
            "split": gc.get("split", "train"),
        }
        if gc.get("target_width"):
            out["target_width"] = gc["target_width"]
        if gc.get("video_rotation"):
            out["video_rotation"] = gc["video_rotation"]
        games.append(out)
        if report:
            print(
                f"{gid} [{gc.get('camera', '?')}/{gc.get('team', '?')}]: "
                f"track {len(track)} (human {len(human_balls)}) -> "
                f"subsample {len(kept)} + human = {len(labels)} labels"
            )
    return games
