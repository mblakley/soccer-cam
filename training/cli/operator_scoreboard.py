"""W1 operator scoreboard — score arms (campaths + AutoCam) against human GT views.

The EXP-72 session scorer promoted to committed code (EXP-OP-01 pre-registration):
per viewport-label set, every arm (named campaths + the AutoCam reference "AC") is
scored against the SAME GT views in every cell. The table is subset (ALL / original
/ ext-div) x range band (near/mid/far by expected ball diameter at the GT focal
point through the game polygon) x arm: capture@300/600, |dcx| median + p90, n; plus
the framing metrics on the AMENDED pre-registered units (EXP-OP-02):
velocity/reversal on gap-64 events with >= 5 frames only; the HEADLINE hold
fidelity on gap-40 clusters (n >= 4, GT swing < 200 px, no arm-swing
conditioning), with the old whole-event hold kept as a ``hold_wholeevent``
diagnostic; and paired flip reads champion-vs-AC. ``--referee`` runs the
dual-rule (referee v3 @ ac1f42c port) per subset x band for every named arm vs
AC on the capture@600 dicts. ``--fixture-exp72`` hard-fails unless the EXP-72
cells reproduce; ``--null-calibration`` banks split-half null bands for the
framing metrics on their amended units.

``--composite`` (repeatable, paired with --game-dir order) adds the COMPOSITE
REFERENCE cells (DECISIONS 2026-07-26 (w)): against a ``composite_reference/1``
jsonl (``build_composite_reference.py``), per band x arm the **MATCH** column
(tier-``ac`` frames: proximity to the standard), the **BEAT** column
(GT-override frames — by construction the AC-failure moments) and **overall**,
each scored as capture@600 + planned-view containment (the ``score_plan``
rectangle convention: half_w = src_w * (hfov/180)/2, half_h = half_w *
(1080/1920), edges inclusive). Composite cells are a NEW instrument type:
``--null-calibration`` banks split-half bands for the MATCH-column metrics per
set, and records the (possibly power-limited) BEAT column's power floors.

CPU-only, no torch; all inputs come from args (no server paths).

    python -m training.cli.operator_scoreboard \
        --set-dir D:/training_data/viewport_label/pittsford_dahua_gt \
        --game-dir "F:/Heat_2012s/2026.06.25 - vs Pittsford (home)" \
        --campath champ=G:/ballresearch/geodet/campath_pittsford.pkl \
        --fps 20 --out G:/ballresearch/geodet/scoreboard_pittsford.json \
        --fixture-exp72
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import NoReturn

import numpy as np

from training.cli.build_viewport_label_queue import load_cams
from training.data_prep import reference_label_dataset as dd
from training.world_model import operator_metrics as om
from video_grouper.inference.world_geometry import build_field_geometry

GAP = om.DEFAULT_GAP
CAPTURE_RADII = (300, 600)
PAIR_RADIUS = 600.0
BAND_ORDER = ("all", "near", "mid", "far")

# EXP-72 correctness fixture (hard-fail gate, CLAUDE.md rule 8): the committed
# scorer must reproduce these cells from the same inputs before any new read.
FIXTURE_EXP72 = {
    "champion": {"capture@600": (0.542, 0.001), "median": (450.0, 1.0)},
    "AC": {"capture@600": (0.759, 0.001), "median": (207.0, 1.0)},
}


def _fail(msg: str) -> NoReturn:
    raise SystemExit(f"operator_scoreboard: {msg}")


def _finite(x: float | None) -> float | None:
    """Non-finite floats -> None (JSON-safe; inf hold ratios stay visible as null)."""
    return x if x is None or math.isfinite(x) else None


def _json_safe(obj):
    """Recursively make a report JSON-serializable: numpy scalars -> python,
    non-finite floats -> None, tuples -> lists."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.floating | float):
        return _finite(float(obj))
    if isinstance(obj, np.integer | int) and not isinstance(obj, bool):
        return int(obj)
    return obj


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_labels(set_dir: Path) -> dict[int, dict]:
    """``labels.json`` rows with ``action == "view"`` and a focal ``fx`` — the GT
    views every arm is scored against. Hard-fails on a missing file or an empty
    usable set (rule 8: no warnings in automated chains)."""
    p = set_dir / "labels.json"
    if not p.exists():
        _fail(f"missing labels.json in {set_dir}")
    rows = json.loads(p.read_text(encoding="utf-8"))
    labels = {
        int(r["frame_idx"]): r
        for r in rows
        if r.get("action") == "view" and r.get("fx") is not None
    }
    if not labels:
        _fail(
            f"{set_dir}: 0 usable labels (action=='view' with fx) -- nothing to score"
        )
    return labels


def load_kinds(set_dir: Path) -> dict[int, str]:
    """``manifest.json`` frame kinds (``ext-div`` marks the extension subset)."""
    p = set_dir / "manifest.json"
    if not p.exists():
        _fail(f"missing manifest.json in {set_dir}")
    man = json.loads(p.read_text(encoding="utf-8"))
    return {int(f["frame_idx"]): f.get("kind", "?") for f in man["frames"]}


def assign_bands(labels: dict[int, dict], gj: dict) -> tuple[dict[int, str], str]:
    """Range band per labeled frame from the game polygon FieldGeometry at
    ``(fx, fy)``. Returns ``({} , note)`` (band = 'all' only) when the labels have
    no fy, the game has no polygon, or the polygon fits no valid geometry — the
    note says so and goes in the report."""
    poly = gj.get("field_polygon")
    fy_frames = sorted(f for f, r in labels.items() if r.get("fy") is not None)
    if poly is None:
        return {}, "all-only: game.json has no field_polygon"
    if not fy_frames:
        return {}, "all-only: labels have no fy"
    geom = build_field_geometry(np.asarray(poly, dtype=np.float64))
    if not geom.valid:
        return {}, "all-only: field polygon fits no valid geometry (neutral fallback)"
    pts = np.asarray([[labels[f]["fx"], labels[f]["fy"]] for f in fy_frames], float)
    dias = geom.expected_ball_diameter_px(pts)
    return {f: om.band_of(d) for f, d in zip(fy_frames, dias, strict=True)}, "geometry"


def load_ac_reference(
    game_dir: Path, gj: dict
) -> tuple[dict[int, tuple[float, float]], dict]:
    """The AC arm's viewport ``{g: (x, y)}`` through the (x) source policy.

    Delegates to the composite builder's :func:`load_ac_source`:
    a USABLE fresh aim wins; a 7680-wide legacy ``autocam_viewport.jsonl`` is
    QUARANTINED and admitted only through the verified trim-aware remap
    (EXP-OP-15) — the pre-(x) behavior silently scored the legacy file's
    broken timeline as the "AC" arm (EXP-OP-14's 0.278-match row). Hard-fails
    when no source exists or verification fails (rule 8). Returns
    ``(viewport, meta)`` — meta names the source and carries the remap record."""
    from training.cli.build_composite_reference import load_ac_source, pick_ac_source

    src = pick_ac_source(game_dir)
    if src is None:
        _fail(f"no AC reference source in {game_dir} (no usable aim, no viewport)")
    offs = dd.seg_offsets(gj["segments"])
    src_w = int(gj["segments"][0].get("w") or 0)
    ac, fmt, remap_meta = load_ac_source(src, offs, src_w, gj, game_dir)
    meta: dict = {"source": src.name, "format": fmt}
    if remap_meta is not None:
        meta["legacy_remap"] = remap_meta
    return ac, meta


def load_arms(
    labels: dict[int, dict],
    campaths: list[tuple[str, str]],
    game_dir: Path,
) -> tuple[dict[str, dict[int, float]], dict[str, dict], dict]:
    """Per-arm ``{labeled_frame: cx}`` for every named campath + the AutoCam
    reference "AC", plus per-arm coverage records.

    A campath shorter than the max label frame is NOT silently skipped: coverage
    (covered/labeled, campath length, max label frame) is computed, recorded, and
    printed — the covered n is what appears in every table cell. An arm covering
    ZERO labeled frames hard-fails."""
    gj_path = game_dir / "game.json"
    if not gj_path.exists():
        _fail(f"missing game.json in {game_dir}")
    gj = json.loads(gj_path.read_text(encoding="utf-8", errors="ignore"))
    vps, ac_meta = load_ac_reference(game_dir, gj)

    max_f = max(labels)
    arms: dict[str, dict[int, float]] = {}
    coverage: dict[str, dict] = {}
    for name, path in campaths:
        cams, g0 = load_cams(path)
        # the padded head [0, g_start) of a camera_path/1 artifact is a constant
        # fill, not a planned camera — those frames count as UNCOVERED
        cx = {f: float(cams[f][0]) for f in labels if g0 <= f < len(cams)}
        cov = {
            "n_labeled": len(labels),
            "n_covered": len(cx),
            "campath_len": len(cams),
            "g_start": g0,
            "max_label_frame": max_f,
            "short": len(cams) <= max_f,
        }
        if not cx:
            _fail(f"arm {name}: campath covers 0 of {len(labels)} labeled frames")
        if cov["short"]:
            print(
                f"NOTE arm {name}: campath length {len(cams)} <= max label frame "
                f"{max_f} -- covers {len(cx)}/{len(labels)} labeled frames "
                "(coverage n is reported per cell, not silently skipped)"
            )
        arms[name] = cx
        coverage[name] = cov
    ac = {f: float(vps[f][0]) for f in labels if f in vps}
    if not ac:
        _fail(f"arm AC: {ac_meta['source']} covers 0 of {len(labels)} labeled frames")
    arms["AC"] = ac
    coverage["AC"] = {"n_labeled": len(labels), "n_covered": len(ac), **ac_meta}
    return arms, coverage, gj


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def build_subsets(
    labels: dict[int, dict], kinds: dict[int, str]
) -> dict[str, list[int]]:
    """ALL always; original (kind != 'ext-div') and ext-div only when present."""
    frames = sorted(labels)
    subsets = {"ALL": frames}
    ext = [f for f in frames if kinds.get(f) == "ext-div"]
    if ext:
        subsets["original"] = [f for f in frames if kinds.get(f) != "ext-div"]
        subsets["ext-div"] = ext
    return subsets


def _deltas(
    arm_cx: dict[int, float], labels: dict[int, dict], frames: list[int]
) -> list[tuple[int, float]]:
    """The EXP-72 per-arm read: ``[(f, |cx - fx|)]`` over labeled frames where
    the arm has a cx at f."""
    return [(f, abs(arm_cx[f] - float(labels[f]["fx"]))) for f in frames if f in arm_cx]


def build_cells(
    labels: dict[int, dict],
    arms: dict[str, dict[int, float]],
    subsets: dict[str, list[int]],
    band_by_frame: dict[int, str],
) -> tuple[dict, dict]:
    """Subset x band x arm capture cells + the raw deltas (for cross-set pooling)."""
    bands = ["all"] + [b for b in BAND_ORDER[1:] if b in set(band_by_frame.values())]
    cells: dict = {}
    raw: dict[tuple[str, str, str], list[tuple[int, float]]] = {}
    for sname, sframes in subsets.items():
        cells[sname] = {}
        for bname in bands:
            bframes = (
                sframes
                if bname == "all"
                else [f for f in sframes if band_by_frame.get(f) == bname]
            )
            row: dict = {"n_labeled": len(bframes), "arms": {}}
            for aname, cx in arms.items():
                ds = _deltas(cx, labels, bframes)
                row["arms"][aname] = om.capture_stats(ds, CAPTURE_RADII)
                raw[(sname, bname, aname)] = ds
            cells[sname][bname] = row
    return cells, raw


def build_framing(
    labels: dict[int, dict],
    arms: dict[str, dict[int, float]],
    fps: float,
) -> tuple[dict, dict]:
    """Framing metrics on the AMENDED pre-registered units (EXP-OP-02), pooled
    per arm.

    - pan-velocity median/p90 (vs GT's) and reversal rate (GT-derived threshold)
      on :func:`om.framing_events` — gap-64 events with >= 5 frames only.
    - HEADLINE hold fidelity on :func:`om.hold_fidelity_amended` — gap-40
      clusters, n >= 4, GT swing < 200 px, no arm-swing conditioning.
    - the old whole-event hold ((h)'s <= 400 px on gap-64 segments) is kept as
      the ``hold_wholeevent`` DIAGNOSTIC row.

    Non-computable on this instrument is STATED, not silently skipped, per the
    pre-registration."""
    gt_fx = {f: float(r["fx"]) for f, r in labels.items()}
    frames_sorted = sorted(labels)
    segments = om.segment_series(frames_sorted, gap=GAP)
    fevents = om.framing_events(frames_sorted, gap=GAP)
    hclusters = om.hold_clusters(gt_fx)
    ctx: dict = {
        "segments": segments,
        "framing_events": fevents,
        "hold_clusters": hclusters,
        "gt_fx": gt_fx,
        "v_thresh": None,
    }
    out: dict = {
        "n_segments": len(segments),
        "n_framing_events": len(fevents),
        "n_hold_clusters": len(hclusters),
        "framing_event_unit": {"gap": GAP, "min_frames": om.FRAMING_MIN_FRAMES},
        "hold_unit": {
            "gap": om.HOLD_GAP,
            "min_frames": om.HOLD_MIN_FRAMES,
            "gt_swing_max": om.HOLD_GT_SWING_MAX_PX,
        },
    }
    gt_vels = [v for ev in fevents for v in om.pan_velocity(gt_fx, ev, fps)]
    vel_ok = bool(gt_vels)
    if not vel_ok:
        out["computable"] = False
        out["note"] = (
            "velocity/reversal not computable: no framing event "
            f"(gap {GAP}, >= {om.FRAMING_MIN_FRAMES} frames) has 2+ GT frames"
        )
    else:
        v_thresh = om.gt_velocity_threshold(gt_vels)
        ctx["v_thresh"] = v_thresh

    def _pool(cx: dict[int, float]) -> dict:
        vels = [v for ev in fevents for v in om.pan_velocity(cx, ev, fps)]
        flips, minutes = 0, 0.0
        for ev in fevents:
            rr = om.reversal_rate(cx, ev, fps, ctx["v_thresh"])
            flips += rr["flips"]
            minutes += rr["minutes"]
        return {
            "velocity": om.velocity_summary(vels),
            "reversal": {
                "flips": flips,
                "minutes": minutes,
                "rate": (flips / minutes) if minutes > 0 else None,
            },
        }

    if vel_ok:
        out["computable"] = True
        out["gt"] = {**_pool(gt_fx), "v_thresh": ctx["v_thresh"]}
    out["arms"] = {}
    for aname, cx in arms.items():
        block: dict = _pool(cx) if vel_ok else {}
        rows, med, n = om.hold_fidelity_amended(cx, gt_fx)
        block["hold"] = {
            "n_clusters": n,
            "median_ratio": _finite(med),
            "rows": [
                [cl[0], cl[-1], gsw, asw, _finite(ratio)]
                for cl, gsw, asw, ratio in rows
            ],
        }
        wrows, wmed = om.hold_fidelity(cx, gt_fx, segments)
        block["hold_wholeevent"] = {
            "n_segments": len(wrows),
            "median_ratio": _finite(wmed),
            "rows": [
                [seg[0], seg[-1], gsw, asw, _finite(ratio)]
                for seg, gsw, asw, ratio in wrows
            ],
        }
        out["arms"][aname] = block
    return out, ctx


def build_pair_flips(
    labels: dict[int, dict],
    arms: dict[str, dict[int, float]],
    subsets: dict[str, list[int]],
    champ_names: list[str],
) -> dict:
    """Paired champion-vs-AC flip reads per subset: event + frame counts of
    a-captured-b-didn't (@600) and the reverse, on common frames."""
    out: dict = {}
    for sname, sframes in subsets.items():
        out[sname] = {}
        for name in champ_names:
            caps = {}
            for arm in (name, "AC"):
                cx = arms[arm]
                caps[arm] = {
                    f: abs(cx[f] - float(labels[f]["fx"])) <= PAIR_RADIUS
                    for f in sframes
                    if f in cx
                }
            out[sname][f"{name}_vs_AC"] = om.pair_flip_read(
                caps[name], caps["AC"], gap=GAP
            )
    return out


def build_referee(
    labels: dict[int, dict],
    arms: dict[str, dict[int, float]],
    subsets: dict[str, list[int]],
    band_by_frame: dict[int, str],
    champ_names: list[str],
) -> dict:
    """Dual-rule reads (referee v3 @ ac1f42c port, :func:`om.dual_rule_read`) per
    subset x band ('all' always included): every named arm vs AC on the
    capture@600 frame dicts, over the frames both arms cover."""
    bands = ["all"] + [b for b in BAND_ORDER[1:] if b in set(band_by_frame.values())]
    out: dict = {}
    for sname, sframes in subsets.items():
        out[sname] = {}
        for bname in bands:
            bframes = (
                sframes
                if bname == "all"
                else [f for f in sframes if band_by_frame.get(f) == bname]
            )
            reads = {}
            for name in champ_names:
                caps = {}
                for arm in (name, "AC"):
                    cx = arms[arm]
                    caps[arm] = {
                        f: abs(cx[f] - float(labels[f]["fx"])) <= PAIR_RADIUS
                        for f in bframes
                        if f in cx
                    }
                reads[f"{name}_vs_AC"] = om.dual_rule_read(
                    caps[name], caps["AC"], gap=GAP
                )
            out[sname][bname] = reads
    return out


# ---------------------------------------------------------------------------
# Composite-reference cells (DECISIONS 2026-07-26 (w))
# ---------------------------------------------------------------------------


def load_composite(path: Path) -> tuple[list[dict], dict]:
    """``composite_reference/1`` rows + the ``_meta`` provenance line.

    Hard-fails (rule 8) on a missing file, an unparsable line, a wrong meta
    schema, an unknown tier, or zero rows."""
    if not path.exists():
        _fail(f"missing composite reference: {path}")
    rows: list[dict] = []
    meta: dict = {}
    for i, ln in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        ln = ln.strip()
        if not ln:
            continue
        try:
            o = json.loads(ln)
        except json.JSONDecodeError:
            _fail(f"{path}:{i}: unparsable composite line")
        if "_meta" in o:
            meta = o["_meta"]
            if meta.get("schema") != "composite_reference/1":
                _fail(f"{path}: _meta schema is not composite_reference/1")
            continue
        if o.get("tier") not in ("ball", "view", "ac"):
            _fail(f"{path}:{i}: unknown composite tier {o.get('tier')!r}")
        rows.append(o)
    if not rows:
        _fail(f"{path}: zero composite rows")
    return rows, meta


def load_plan_arms(
    campaths: list[tuple[str, str]], game_dir: Path
) -> tuple[dict[str, dict[int, tuple[float, float | None, float | None]]], int]:
    """Full per-frame PLANNED VIEWS for composite scoring.

    Campath arms carry ``{g: (cx, cy, hfov)}`` over ``[g_start, len)`` (the
    constant-pad head counts as uncovered, matching :func:`load_arms`); the AC
    viewport arm carries ``(x, y, None)`` — with no planned hfov its
    containment is reported None, never faked. ``src_w`` comes from game.json
    ``segments[0].w`` (hard-fail if absent: containment needs it)."""
    gj = json.loads(
        (game_dir / "game.json").read_text(encoding="utf-8", errors="ignore")
    )
    src_w = int(gj["segments"][0].get("w") or 0)
    if src_w <= 0:
        _fail(
            f"{game_dir}/game.json segments[0] has no source width 'w' -- "
            "planned-view containment needs it"
        )
    plans: dict[str, dict[int, tuple[float, float | None, float | None]]] = {}
    for name, path in campaths:
        cams, g0 = load_cams(path)
        plans[name] = {
            g: (float(cams[g][0]), float(cams[g][1]), float(cams[g][2]))
            for g in range(g0, len(cams))
        }
    vps, _ac_meta = load_ac_reference(game_dir, gj)
    plans["AC"] = {g: (float(x), float(y), None) for g, (x, y) in vps.items()}
    return plans, src_w


def assign_composite_bands(
    comp_rows: list[dict], gj: dict
) -> tuple[dict[int, str], str]:
    """Range band per composite frame from the game polygon FieldGeometry at
    the reference point ``(x, y)`` — the :func:`assign_bands` convention.
    Rows without y stay band-less ('all' only)."""
    poly = gj.get("field_polygon")
    pts_rows = [r for r in comp_rows if r.get("y") is not None]
    if poly is None:
        return {}, "all-only: game.json has no field_polygon"
    if not pts_rows:
        return {}, "all-only: composite rows have no y"
    geom = build_field_geometry(np.asarray(poly, dtype=np.float64))
    if not geom.valid:
        return {}, "all-only: field polygon fits no valid geometry (neutral fallback)"
    pts = np.asarray([[float(r["x"]), float(r["y"])] for r in pts_rows], float)
    dias = geom.expected_ball_diameter_px(pts)
    return {
        int(r["g"]): om.band_of(d) for r, d in zip(pts_rows, dias, strict=True)
    }, "geometry"


def build_composite_cells(
    comp_rows: list[dict],
    refs: dict[int, tuple[float, float | None]],
    tier: dict[int, str],
    plans: dict[str, dict[int, tuple[float, float | None, float | None]]],
    gj: dict,
    src_w: int,
) -> dict:
    """The (w) two-column read per band x arm: **MATCH** (tier-``ac`` frames:
    dense proximity to the standard), **BEAT** (GT-override frames: by
    construction the AC-failure moments) and **overall** — each cell
    capture@600 + planned-view containment
    (:func:`om.capture_contain_stats`)."""
    band_by, note = assign_composite_bands(comp_rows, gj)
    bands = ["all"] + [b for b in BAND_ORDER[1:] if b in set(band_by.values())]
    frames = sorted(refs)
    cells: dict = {}
    for bname in bands:
        bframes = (
            frames if bname == "all" else [g for g in frames if band_by.get(g) == bname]
        )
        m = [g for g in bframes if tier[g] == "ac"]
        bt = [g for g in bframes if tier[g] != "ac"]
        row: dict = {"n_match": len(m), "n_beat": len(bt), "arms": {}}
        for aname, aplans in plans.items():
            row["arms"][aname] = {
                "match": om.capture_contain_stats(refs, aplans, src_w, m),
                "beat": om.capture_contain_stats(refs, aplans, src_w, bt),
                "overall": om.capture_contain_stats(refs, aplans, src_w, bframes),
            }
        cells[bname] = row
    return {
        "n_rows": len(frames),
        "n_match": sum(1 for g in frames if tier[g] == "ac"),
        "n_beat": sum(1 for g in frames if tier[g] != "ac"),
        "n_corroborated": sum(1 for r in comp_rows if r.get("corroborated")),
        "src_w": src_w,
        "banding": "geometry" if band_by else "all-only",
        "banding_note": note,
        "cells": cells,
    }


def score_set(
    set_dir: str,
    game_dir: str,
    campaths: list[tuple[str, str]],
    fps: float,
    *,
    with_referee: bool = False,
    composite: str | None = None,
) -> tuple[dict, dict, dict]:
    """Score one viewport-label set. Returns (report block, raw deltas for
    pooling, context for null calibration)."""
    sd, gd = Path(set_dir), Path(game_dir)
    labels = load_labels(sd)
    kinds = load_kinds(sd)
    arms, coverage, gj = load_arms(labels, campaths, gd)
    band_by_frame, banding_note = assign_bands(labels, gj)
    subsets = build_subsets(labels, kinds)
    cells, raw = build_cells(labels, arms, subsets, band_by_frame)
    framing, ctx = build_framing(labels, arms, fps)
    champ_names = [n for n, _ in campaths]
    block = {
        "set_dir": str(sd),
        "game_dir": str(gd),
        "n_labels": len(labels),
        "banding": "geometry" if band_by_frame else "all-only",
        "banding_note": banding_note,
        "coverage": coverage,
        "cells": cells,
        "framing": framing,
        "pair_flips": build_pair_flips(labels, arms, subsets, champ_names),
    }
    if with_referee:
        block["referee"] = build_referee(
            labels, arms, subsets, band_by_frame, champ_names
        )
    if composite is not None:
        comp_rows, comp_meta = load_composite(Path(composite))
        refs = {
            int(r["g"]): (float(r["x"]), None if r.get("y") is None else float(r["y"]))
            for r in comp_rows
        }
        tier = {int(r["g"]): str(r["tier"]) for r in comp_rows}
        plans, src_w = load_plan_arms(campaths, gd)
        block["composite"] = {
            "path": str(composite),
            "ac_source": comp_meta.get("ac_source"),
            **build_composite_cells(comp_rows, refs, tier, plans, gj, src_w),
        }
        ctx["composite"] = {
            "refs": refs,
            "tier": tier,
            "plans": plans,
            "src_w": src_w,
        }
    ctx["labels"] = labels
    ctx["arms"] = arms
    return block, raw, ctx


def pool_cells(raw_by_set: list[dict]) -> dict:
    """Pool raw deltas across sets into one (subset, band, arm) cell table."""
    pooled_raw: dict[tuple[str, str, str], list[tuple[int, float]]] = {}
    for raw in raw_by_set:
        for (sname, bname, aname), ds in raw.items():
            pooled_raw.setdefault((sname, bname, aname), []).extend(ds)
    cells: dict = {}
    for (sname, bname, aname), ds in pooled_raw.items():
        row = cells.setdefault(sname, {}).setdefault(bname, {"arms": {}})
        row["arms"][aname] = om.capture_stats(ds, CAPTURE_RADII)
    return cells


# ---------------------------------------------------------------------------
# Null calibration (instrument admission, DECISIONS (g))
# ---------------------------------------------------------------------------


def run_null_calibration(ctx: dict, champ: str, fps: float, seed: int) -> dict:
    """Split-half null bands for each framing metric on the champion arm of one
    instrument (set), on the AMENDED pre-registered units (EXP-OP-02): 300 reps;
    velocity/reversal split over the framing events (gap-64, >= 5 frames only);
    hold split over the amended hold clusters (gap-40, n >= 4, GT swing < 200).
    A band that cannot be computed records its power floor EXPLICITLY (n_events
    + reason) in the report — never a silent absence."""
    fevents, hclusters = ctx["framing_events"], ctx["hold_clusters"]
    gt_fx, v_thresh = ctx["gt_fx"], ctx["v_thresh"]
    cx = ctx["arms"][champ]

    def _vels(frames: list[int]) -> list[float]:
        return [
            v
            for ev in om.framing_events(frames, gap=GAP)
            for v in om.pan_velocity(cx, ev, fps)
        ]

    def m_vel_median(frames: list[int]) -> float | None:
        return om.velocity_summary(_vels(frames))["median"]

    def m_vel_p90(frames: list[int]) -> float | None:
        return om.velocity_summary(_vels(frames))["p90"]

    def m_reversal(frames: list[int]) -> float | None:
        flips, minutes = 0, 0.0
        for ev in om.framing_events(frames, gap=GAP):
            rr = om.reversal_rate(cx, ev, fps, v_thresh)
            flips += rr["flips"]
            minutes += rr["minutes"]
        return (flips / minutes) if minutes > 0 else None

    def m_hold(frames: list[int]) -> float | None:
        gt_half = {f: gt_fx[f] for f in frames if f in gt_fx}
        _rows, med, _n = om.hold_fidelity_amended(cx, gt_half)
        return med

    metrics: dict = {
        "pan_velocity_median": (m_vel_median, fevents),
        "pan_velocity_p90": (m_vel_p90, fevents),
        "reversal_rate": (m_reversal if v_thresh is not None else None, fevents),
        "hold_fidelity_median_ratio": (m_hold, hclusters),
    }
    out: dict = {
        "arm": champ,
        "reps": 300,
        "seed": seed,
        "units": {
            "velocity_reversal": (
                f"framing_events(gap={GAP}, min_frames={om.FRAMING_MIN_FRAMES})"
            ),
            "hold": (
                f"hold_clusters(gap={om.HOLD_GAP}, min_frames={om.HOLD_MIN_FRAMES}, "
                f"gt_swing<{om.HOLD_GT_SWING_MAX_PX:g})"
            ),
        },
    }
    for mname, (fn, events) in metrics.items():
        if fn is None:
            out[mname] = {
                "band": None,
                "power_floor": {
                    "n_events": len(events),
                    "reason": "no GT velocity threshold (framing not computable)",
                },
            }
            continue
        res = om.split_half_null(events, cx, fn, reps=300, seed=seed)
        out[mname] = _null_entry(res)
    return out


def _null_entry(res: dict) -> dict:
    """Report entry from a split-half result: the band, or an EXPLICIT power
    floor (n_events + reason) — never a silent absence."""
    entry: dict = {"n_events": res["n_events"], "reps_valid": res["reps_valid"]}
    if res["band"] is None:
        entry["band"] = None
        entry["power_floor"] = {"n_events": res["n_events"], "reason": res["reason"]}
    else:
        entry["band"] = [res["band"][0], res["band"][1]]
    return entry


def run_null_calibration_composite(comp_ctx: dict, champ: str, seed: int) -> dict:
    """Split-half null bands for the NEW composite instrument (standing rule:
    admission before the first live read).

    On the champion arm, per column: MATCH (tier-``ac`` frames) capture@600 +
    containment — the dense, powered side — and the BEAT column (GT-override
    frames), which may be power-limited: a band that cannot be computed
    records its power floor EXPLICITLY, as the framing nulls do. Events are
    gap-64 (``DEFAULT_GAP``) clusters of each column's frames."""
    refs: dict[int, tuple[float, float | None]] = comp_ctx["refs"]
    tier: dict[int, str] = comp_ctx["tier"]
    plans = comp_ctx["plans"][champ]
    src_w = comp_ctx["src_w"]
    values = {g: p[0] for g, p in plans.items() if g in refs}

    def m_cap(fs: list[int]) -> float | None:
        if not fs:
            return None
        return float(
            np.mean(
                [
                    abs(values[g] - refs[g][0]) <= om.COMPOSITE_CAPTURE_RADIUS_PX
                    for g in fs
                ]
            )
        )

    def m_contain(fs: list[int]) -> float | None:
        vals = []
        for g in fs:
            ry, py, ph = refs[g][1], plans[g][1], plans[g][2]
            if ry is None or py is None or ph is None:
                continue
            vals.append(
                om.planned_view_contains(refs[g][0], ry, plans[g][0], py, ph, src_w)
            )
        if not vals:
            return None
        return float(np.mean(vals))

    out: dict = {
        "arm": champ,
        "reps": 300,
        "seed": seed,
        # EXP-OP-16 amendment: dense MATCH frames use fixed time blocks — the
        # gap-64 event unit collapses them into ONE event; sparse BEAT frames
        # keep the event unit.
        "unit": (
            f"MATCH: block_events({om.COMPOSITE_MATCH_NULL_BLOCK_FRAMES} fr); "
            f"BEAT: cluster_events(gap={GAP})"
        ),
    }
    frames = sorted(refs)
    for col in ("match", "beat"):
        col_frames = [g for g in frames if (tier[g] == "ac") == (col == "match")]
        events = (
            om.block_events(col_frames, om.COMPOSITE_MATCH_NULL_BLOCK_FRAMES)
            if col == "match"
            else om.cluster_events(col_frames, gap=GAP)
        )
        for mname, fn in (
            (f"{col}_capture600", m_cap),
            (f"{col}_containment", m_contain),
        ):
            res = om.split_half_null(events, values, fn, reps=300, seed=seed)
            out[mname] = _null_entry(res)
    return out


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def _fmt(x, spec: str = ".3f") -> str:
    return "-" if x is None else format(x, spec)


def print_table(report: dict) -> None:
    hdr = (
        f"{'subset':10s} {'band':5s} {'arm':10s} {'n_lab':>6s} {'n':>6s} "
        f"{'cap@300':>8s} {'cap@600':>8s} {'med|dx|':>8s} {'p90|dx|':>8s}"
    )
    for set_name, blk in report["sets"].items():
        note = "" if blk["banding"] == "geometry" else f" -- {blk['banding_note']}"
        print(f"\n=== SET {set_name} (banding: {blk['banding']}{note}) ===")
        print(hdr)
        for sname, by_band in blk["cells"].items():
            for bname, row in by_band.items():
                for aname, st in row["arms"].items():
                    print(
                        f"{sname:10s} {bname:5s} {aname:10s} "
                        f"{row['n_labeled']:6d} {st['n']:6d} "
                        f"{_fmt(st['capture'][300]):>8s} {_fmt(st['capture'][600]):>8s} "
                        f"{_fmt(st['median'], '.1f'):>8s} {_fmt(st['p90'], '.1f'):>8s}"
                    )
        fr = blk["framing"]
        print(
            f"framing units: {fr['n_framing_events']} framing events "
            f"(gap {GAP}, >={om.FRAMING_MIN_FRAMES} fr), "
            f"{fr['n_hold_clusters']} hold clusters "
            f"(gap {om.HOLD_GAP}, n>={om.HOLD_MIN_FRAMES}, "
            f"GT swing <{om.HOLD_GT_SWING_MAX_PX:g}px), "
            f"{fr['n_segments']} gap-{GAP} segments"
        )
        if not fr.get("computable"):
            print(f"  {fr['note']}")
        else:
            gt = fr["gt"]
            print(
                f"  GT vel med/p90 "
                f"{_fmt(gt['velocity']['median'], '.1f')}/{_fmt(gt['velocity']['p90'], '.1f')} px/s, "
                f"v_thresh {gt['v_thresh']:.1f}, GT reversal rate "
                f"{_fmt(gt['reversal']['rate'], '.2f')}/min"
            )
        for aname, ab in fr["arms"].items():
            hold = ab["hold"]
            whole = ab["hold_wholeevent"]
            vel_part = ""
            if "velocity" in ab:
                vel_part = (
                    f"vel med/p90 "
                    f"{_fmt(ab['velocity']['median'], '.1f')}/{_fmt(ab['velocity']['p90'], '.1f')} px/s, "
                    f"reversal {ab['reversal']['flips']} flips / "
                    f"{ab['reversal']['minutes']:.2f} min = "
                    f"{_fmt(ab['reversal']['rate'], '.2f')}/min, "
                )
            print(
                f"  {aname:10s} {vel_part}hold(amended) median ratio "
                f"{_fmt(hold['median_ratio'], '.2f')} (n={hold['n_clusters']}), "
                f"hold_wholeevent {_fmt(whole['median_ratio'], '.2f')} "
                f"(n={whole['n_segments']})"
            )
        for sname, pairs in blk["pair_flips"].items():
            for pname, pf in pairs.items():
                print(
                    f"pair {sname:10s} {pname}: a-only {pf['a_only_events']} ev / "
                    f"{pf['a_only_frames']} fr, b-only {pf['b_only_events']} ev / "
                    f"{pf['b_only_frames']} fr (common n={pf['n_common']})"
                )
        for sname, by_band in blk.get("referee", {}).items():
            for bname, reads in by_band.items():
                for pname, r in reads.items():
                    aname = pname.removesuffix("_vs_AC")
                    tag = "DECISIVE" if r["decisive"] else "zero"
                    winner = "none"
                    if r["decisive"] and r["direction"] == "a":
                        winner = aname
                    elif r["decisive"] and r["direction"] == "b":
                        winner = "AC"
                    print(
                        f"pair {aname} vs AC [{sname}/{bname}]: {tag} "
                        f"(ev{r['ea']}v{r['eb']}, p={r['p_sign']:.2f}; "
                        f"d={r['d_obs']:+.3f}, pm={r['p_mag']:.3f}) -> {winner}"
                    )
        comp = blk.get("composite")
        if comp:
            print(
                f"composite [{comp['banding']}]: {comp['n_rows']} rows -- "
                f"match {comp['n_match']} (corroborated {comp['n_corroborated']}), "
                f"beat {comp['n_beat']} (ref: {comp.get('ac_source') or comp['path']})"
            )
            print(
                f"{'band':5s} {'arm':10s} {'column':8s} {'n':>6s} {'cap600':>8s} "
                f"{'n_cont':>7s} {'contain':>8s}"
            )
            for bname, row in comp["cells"].items():
                for aname, cols in row["arms"].items():
                    for col in ("match", "beat", "overall"):
                        st = cols[col]
                        print(
                            f"{bname:5s} {aname:10s} {col:8s} {st['n']:6d} "
                            f"{_fmt(st['cap600']):>8s} {st['n_contain']:7d} "
                            f"{_fmt(st['contain']):>8s}"
                        )
    if "pooled" in report:
        print("\n=== POOLED (all sets) ===")
        print(hdr)
        for sname, by_band in report["pooled"].items():
            for bname, row in by_band.items():
                for aname, st in row["arms"].items():
                    print(
                        f"{sname:10s} {bname:5s} {aname:10s} {'-':>6s} {st['n']:6d} "
                        f"{_fmt(st['capture'][300]):>8s} {_fmt(st['capture'][600]):>8s} "
                        f"{_fmt(st['median'], '.1f'):>8s} {_fmt(st['p90'], '.1f'):>8s}"
                    )


def run_fixture(pooled: dict, champ: str) -> None:
    """Hard-fail correctness gate: the ALL-subset cells must reproduce EXP-72."""
    cell = pooled.get("ALL", {}).get("all", {}).get("arms", {})
    checks = []
    for arm_key, arm in (("champion", champ), ("AC", "AC")):
        st = cell.get(arm)
        want = FIXTURE_EXP72[arm_key]
        got600 = None if st is None else st["capture"][600]
        gotmed = None if st is None else st["median"]
        checks.append((arm, "capture@600", got600, *want["capture@600"]))
        checks.append((arm, "median|dx|", gotmed, *want["median"]))
    bad = [c for c in checks if c[2] is None or abs(c[2] - c[3]) > c[4]]
    if bad:
        print("FIXTURE EXP-72 MISMATCH -- actual cells:")
        for arm in (champ, "AC"):
            st = cell.get(arm)
            print(f"  {arm}: {json.dumps(_json_safe(st))}")
        for arm, metric, got, expected, tol in bad:
            print(
                f"  FAIL {arm} {metric}: got "
                f"{'-' if got is None else format(got, '.4f')} "
                f"want {expected} +/- {tol}"
            )
        raise SystemExit(1)
    ch, ac = cell[champ], cell["AC"]
    print(
        f"FIXTURE EXP-72 OK: {champ} capture@600 {ch['capture'][600]:.3f} "
        f"median {ch['median']:.0f}px (n={ch['n']}); "
        f"AC capture@600 {ac['capture'][600]:.3f} median {ac['median']:.0f}px "
        f"(n={ac['n']})"
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--set-dir",
        action="append",
        required=True,
        help="viewport label set dir (labels.json + manifest.json); repeatable",
    )
    ap.add_argument(
        "--game-dir",
        action="append",
        required=True,
        help="game dir with game.json + autocam_viewport.jsonl, matching "
        "--set-dir order; repeatable",
    )
    ap.add_argument(
        "--campath",
        action="append",
        required=True,
        metavar="NAME=PATH",
        help="arm NAME=PATH (camera_path/1 JSON or the load_cams pickle); "
        "repeatable; the FIRST one is the champion",
    )
    ap.add_argument(
        "--composite",
        action="append",
        help="composite_reference/1 jsonl (build_composite_reference output), "
        "paired with --game-dir order; adds the (w) MATCH/BEAT/overall cells "
        "(capture@600 + planned-view containment) per band x arm",
    )
    ap.add_argument("--out", required=True, help="JSON report path")
    ap.add_argument(
        "--fixture-exp72",
        action="store_true",
        help="hard-fail unless the pooled ALL cells reproduce the EXP-72 numbers",
    )
    ap.add_argument(
        "--null-calibration",
        action="store_true",
        help="bank split-half null bands (300 reps) for each framing metric x "
        "instrument on the champion arm (amended units: framing events >= 5 "
        "frames for velocity/reversal, gap-40 clusters for hold)",
    )
    ap.add_argument(
        "--referee",
        action="store_true",
        help="dual-rule reads (referee v3 @ ac1f42c port) per subset x band: "
        "every named arm vs AC on the capture@600 dicts",
    )
    ap.add_argument("--seed", type=int, default=72)
    ap.add_argument("--fps", type=float, default=30.0)
    args = ap.parse_args(argv)

    if len(args.set_dir) != len(args.game_dir):
        _fail(
            f"--set-dir count ({len(args.set_dir)}) != --game-dir count "
            f"({len(args.game_dir)}) -- they pair by order"
        )
    composites: list[str | None] = list(args.composite or [])
    if composites and len(composites) != len(args.game_dir):
        _fail(
            f"--composite count ({len(composites)}) != --game-dir count "
            f"({len(args.game_dir)}) -- they pair by order"
        )
    if not composites:
        composites = [None] * len(args.game_dir)
    campaths: list[tuple[str, str]] = []
    for spec in args.campath:
        if "=" not in spec:
            _fail(f"--campath must be NAME=PATH: {spec!r}")
        name, path = spec.split("=", 1)
        if name == "AC":
            _fail("arm name 'AC' is reserved for the AutoCam reference")
        campaths.append((name, path))
    champ = campaths[0][0]

    report: dict = {
        "schema": "operator_scoreboard/1",
        "fps": args.fps,
        "gap": GAP,
        "capture_radii": list(CAPTURE_RADII),
        "pair_radius": PAIR_RADIUS,
        "arms": [n for n, _ in campaths] + ["AC"],
        "champion_arm": champ,
        "sets": {},
    }
    raw_by_set: list[dict] = []
    ctx_by_set: dict[str, dict] = {}
    for set_dir, game_dir, comp in zip(
        args.set_dir, args.game_dir, composites, strict=True
    ):
        set_name = Path(set_dir).name
        block, raw, ctx = score_set(
            set_dir,
            game_dir,
            campaths,
            args.fps,
            with_referee=args.referee,
            composite=comp,
        )
        report["sets"][set_name] = block
        raw_by_set.append(raw)
        ctx_by_set[set_name] = ctx
    report["pooled"] = pool_cells(raw_by_set)

    if args.null_calibration:
        report["null_calibration"] = {}
        for set_name, ctx in ctx_by_set.items():
            nc = run_null_calibration(ctx, champ, args.fps, args.seed)
            report["null_calibration"][set_name] = nc
            for mname, entry in nc.items():
                if (
                    isinstance(entry, dict)
                    and "power_floor" in entry
                    and entry.get("band") is None
                ):
                    print(
                        f"NULL-CAL {set_name}/{mname}: band NOT computable -- "
                        f"power floor recorded ({entry['power_floor']})"
                    )
            if "composite" in ctx:
                ncc = run_null_calibration_composite(ctx["composite"], champ, args.seed)
                report.setdefault("null_calibration_composite", {})[set_name] = ncc
                for mname, entry in ncc.items():
                    if (
                        isinstance(entry, dict)
                        and "power_floor" in entry
                        and entry.get("band") is None
                    ):
                        print(
                            f"NULL-CAL-COMPOSITE {set_name}/{mname}: band NOT "
                            f"computable -- power floor recorded "
                            f"({entry['power_floor']})"
                        )

    print_table(report)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(_json_safe(report), indent=1))
    print(f"\nWROTE {args.out}")

    if args.fixture_exp72:
        run_fixture(report["pooled"], champ)


if __name__ == "__main__":
    main()
