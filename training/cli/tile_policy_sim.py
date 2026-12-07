"""Tracked tiles and near-tile routing for a tiled box detector, replayed over full-frame dumps.

A tiled box detector (``detr_detector``: the field band cut into 560 px tiles, 64 px overlap)
can run on any subset of its tiles. Detection inside a tile does not depend on the other tiles,
so running a subset yields the full-frame candidates that lie inside it (up to the cross-tile
merge and per-frame top-k, which can hide a weaker duplicate). This tool replays a causal tile
policy over a saved full-frame dump on the CPU, scores the production tracker (``track_ball``)
on the candidates the policy would have produced against human GT in meters (the same gates
and radii as ``roi_tracking_sim`` / ``eval_detector``), and reports the cost in tiles.

**Tracked tiles** (EXP-BALL-75). The policy keeps up to ``k`` ball hypotheses. Each hypothesis
is the last confident detection (score >= ``conf``), its velocity, and the time since that
detection, ``dt``. Between sweeps only the tiles within ``R(dt) = r0 + v * dt`` meters of the
hypothesis' predicted position run (meters converted to source px through the expected ball
size there). A full sweep (every tile) runs when no hypothesis has been confirmed for more
than ``t_sweep`` seconds, and at least every ``p_sweep`` seconds. With no hypothesis at all,
sweeps repeat every ``backoff`` seconds and nothing runs in between.

**Near-tile routing.** A tile whose expected ball diameter at its centre is at least
``near_px`` takes its candidates from a second, cheaper dump (``--cheap``) at a cost of
``cheap_cost`` tiles instead of 1. Tracking and routing combine: a routed tile in a window or
a sweep costs ``cheap_cost``.

Candidate sources (``--cands`` and ``--cheap``):

* ``props:<file.jsonl>``: ``clean_label_proposals`` rows (``_frame`` markers and
  ``{seg, f, x, y, conf, d}`` rows, segment-local ``f``).
* ``dump:<dir>``: a ``dump_game_candidates`` directory.
* ``det:<detections.json>@<g_offset>``: a ``ball_detect`` artifact (clip-local frames), any
  number of them, comma-separated.

    python -m training.cli.tile_policy_sim --game-dir <dir> --cands props:B_grid.jsonl \
        --cheap dump:spc_hn4s4 --out rows.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import io
import itertools
import json
import math
import os
import pickle
import sys
from pathlib import Path

import numpy as np

from training.cli.roi_tracking_sim import RADII, gate, score
from training.cli.selector_guard import label_rows_digest

BALL_M = 0.22  # ball diameter in meters, turns expected ball px into px per meter
GAME_FRAMES = 105_138  # a 90-minute game at 19.47 fps


def iris_xe_seconds(cost: np.ndarray) -> float:
    """Mean end-to-end seconds per detected frame on the Iris Xe laptop (EXP-DEV-4's best
    stack: OpenVINO GPU fp16, static batch 4, pre-processing on the GPU). A frame's tiles
    run in batches of 4, so its count rounds up to a multiple of 4. Fit to the measured
    12 / 16 / 60 tiles = 0.85 / 1.09-1.21 / 3.64-4.03 s; a frame that runs no tile still
    decodes (0.13 s)."""
    n4 = 4 * np.ceil(np.ceil(cost - 1e-9) / 4.0)
    return float(np.where(n4 > 0, 0.08 + 0.064 * n4, 0.13).mean())


INPUT_SHA256: dict[
    str, str
] = {}  # every input file this run read -> sha256 of its bytes
LOWRES_META: dict = {}  # the proposal dump's producer record (clean_label_proposals)
PROPS_BLOB: dict[str, bytes] = {}  # props dumps' bytes, held until their grid check
KEEP_PROPS = False  # set for decision runs (--expect-grid)
DET_META: dict[str, dict] = {}  # det: parts' offset, frame count, stride, model
SCHEMA = "tile_policy_sim/2"  # integer counts; untracked truth frames count as misses
RUN_RECORD: dict = {}  # what this run read, written beside --out when the run finishes
# the setting columns of a grid row (all others are measurements)
SETTING_KEYS = (
    "policy", "conf", "r0", "v", "t_sweep", "p_sweep", "backoff", "k", "switch_margin",
    "gap_slow", "v_slow", "backfill", "backfill_k",
    "lr_mode", "lr_P", "lr_conf", "lr_pfull", "lr_cost", "lr_propose_only",
    "near_px", "cheap_cost", "cheap_scale", "sweep_cheap", "graded_m",
)  # fmt: skip
ROUTE_KEYS = ("near_px", "cheap_cost", "cheap_scale", "sweep_cheap", "graded_m")


def load_source(spec: str, seg_off: dict[str, int]) -> tuple[dict[int, list], int]:
    """``{global frame: [(x, y, score, size), ...]}`` and the stride."""
    kind, _, arg = spec.partition(":")
    out: dict[int, list] = {}
    if kind == "props":
        # a ``_frame`` marker (global frame, written after its rows) records every
        # detected frame, including those with no candidate. Rows with no marker are a frame
        # cut off mid-write: that frame is NOT detected (the caller's coverage check refuses
        # it if it is needed). Hashed from the same bytes it is parsed from.
        blob = Path(arg).read_bytes()
        INPUT_SHA256[arg] = hashlib.sha256(blob).hexdigest()
        if KEEP_PROPS:
            PROPS_BLOB[arg] = (
                blob  # for the frame-grid check (cleared after the checks)
            )
        rows: dict[int, list] = {}
        marked: set[int] = set()
        for line in blob.decode("utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if "_frame" in r:
                marked.add(int(r["_frame"]))
                continue
            g = seg_off[r["seg"]] + int(r["f"])
            rows.setdefault(g, []).append((r["x"], r["y"], r["conf"], r.get("d")))
        cut = sorted(set(rows) - marked)
        if cut:
            print(
                f"{arg}: {len(cut)} frame(s) have rows but no _frame marker (cut off "
                f"mid-write), not counted as detected: {cut[:5]}",
                flush=True,
            )
        out = {g: rows.get(g, []) for g in marked}
    elif kind == "dump":
        d = Path(arg)
        mb = (d / "meta.json").read_bytes()
        INPUT_SHA256[str(d / "meta.json")] = hashlib.sha256(mb).hexdigest()
        meta = json.loads(mb)
        for p in meta["parts"]:
            pb = (d / p).read_bytes()
            INPUT_SHA256[str(d / p)] = hashlib.sha256(pb).hexdigest()
            out.update(pickle.loads(pb))
    elif kind == "det":
        for part in arg.split(","):
            path, _, off = part.rpartition("@")
            db = Path(path).read_bytes()
            INPUT_SHA256[path] = hashlib.sha256(db).hexdigest()
            det = json.loads(db)
            # what produced it and what it covers, checked in decision runs (grid_check)
            DET_META[path] = {
                "offset": int(off),
                "n_frames": det.get("n_frames"),
                "stride": det.get("stride"),
                "model": det.get("model"),
            }
            for f, rows in det["frames"].items():
                out[int(f) + int(off)] = [tuple(r) for r in rows]
    else:
        raise SystemExit(f"unknown source kind {kind!r}")
    ef = sorted(out)
    stride = int(np.median(np.diff(ef))) if len(ef) > 1 else 1
    return out, stride


class Tiles:
    """The product tile grid, with each candidate's tile membership and each tile's depth."""

    def __init__(self, polygon, src_w: int, src_h: int, geom):
        from video_grouper.inference.detr_detector import (  # noqa: PLC0415
            TILE,
            field_band_rect,
            tile_origins,
        )

        self.size = TILE
        self.org = np.asarray(
            tile_origins(field_band_rect(polygon, src_w, src_h)), float
        )
        self.n = len(self.org)
        c = self.org + TILE / 2.0
        d = geom.expected_ball_diameter_px(c)
        self.ball_px = np.where(np.isfinite(d), d, 0.0)

    def member(self, x: float, y: float) -> np.ndarray:
        o = self.org
        return (
            (x >= o[:, 0])
            & (x < o[:, 0] + self.size)
            & (y >= o[:, 1])
            & (y < o[:, 1] + self.size)
        )

    def near_disk(self, p, r: float) -> np.ndarray:
        """Tiles that intersect the disk of radius ``r`` px around ``p``."""
        o = self.org
        cx = np.clip(p[0], o[:, 0], o[:, 0] + self.size)
        cy = np.clip(p[1], o[:, 1], o[:, 1] + self.size)
        return (cx - p[0]) ** 2 + (cy - p[1]) ** 2 <= r * r


def px_per_m(geom, p) -> float:
    d = float(geom.expected_ball_diameter_px(np.asarray([p], float))[0])
    return (d if np.isfinite(d) and d > 0 else 8.0) / BALL_M


def graded_route(m: float, tiles: Tiles, scale_px: list[float]) -> dict:
    """Each tile takes the largest source tile that keeps its expected ball >= ``m`` px at
    the 512 model input; source j > 0 is ``scale_px[j - 1]``, 0 the product's 560."""
    tsrc = np.zeros(tiles.n, int)
    tpx = np.full(tiles.n, float(tiles.size))
    for j, px in enumerate(scale_px, start=1):
        ok = (tiles.ball_px * 512.0 / px >= m) & (px > tpx)
        tsrc[ok], tpx[ok] = j, px
    return {
        "graded_m": m,
        "graded_tiles": {
            str(int(px)): int((tpx == px).sum()) for px in sorted(set(tpx))
        },
        "tile_src": tsrc,
        "tile_cost": (tiles.size / tpx) ** 2,
    }


LOWRES_TILES = 4  # the low-resolution whole-band pass, costed as one row of 4 tiles
PROPOSAL_M = (
    3.0  # full-detail tiles within this many meters of a low-resolution proposal
)


def depth_fn(polygon: np.ndarray):
    """Field depth of an image point, 0 at the far touchline and 1 at the near one: the
    planner's ``_depth01`` (mean y of the near and far polygon edges)."""
    y_near = float(np.mean(polygon[0:5, 1]))
    y_far = float(np.mean(polygon[5:10, 1]))
    span = max(y_near - y_far, 1e-6)
    return lambda xy: float(np.clip((float(xy[1]) - y_far) / span, 0.0, 1.0))


DEPTH_BANDS = (("near", 2 / 3, 1.01), ("mid", 1 / 3, 2 / 3), ("far", -0.01, 1 / 3))
SIZE_BINS = ((0, 3), (3, 5), (5, 8), (8, 12), (12, 1e9))


def _spec_paths(spec: str) -> list[str]:
    """The files a ``load_source`` spec read, in order (the keys of INPUT_SHA256)."""
    kind, _, arg = spec.partition(":")
    if kind == "det":
        return [part.rpartition("@")[0] for part in arg.split(",")]
    if kind == "dump":
        d = Path(arg)
        meta = json.loads((d / "meta.json").read_bytes())
        return [str(d / "meta.json")] + [str(d / p) for p in meta["parts"]]
    return [arg]


def load_truth(gd: Path, gj: dict, seg_off: dict[str, int]):
    """Scoring truth: a person's ball labels only (game files also hold model-sourced rows;
    Spencerport has 82 model-sourced ball rows, which must never score), through the
    exclusion list (DECISIONS 2026-12-05 (g)), hashed from the bytes parsed. Returns
    ``(balls, exclusions)``; refuses a game with none."""
    from training.data_prep import label_sets as dd  # noqa: PLC0415

    lb = gd / "ball_labels.jsonl"
    lbb = lb.read_bytes()
    INPUT_SHA256[str(lb)] = hashlib.sha256(lbb).hexdigest()
    ex = dd.TargetExclusions()
    INPUT_SHA256[str(ex.path)] = ex.sha256
    balls, _ = dd.load_human_labels(
        io.StringIO(lbb.decode("utf-8")),
        seg_off,
        src="human",
        exclusions=ex,
        game_id=gj["game_id"],
    )
    balls = ex.drop_final_labels(gj["game_id"], seg_off, balls)
    if not balls:
        raise SystemExit(f"{lb}: no human ball labels")
    return balls, ex


def grid_check(spec, raw, gj, seg_off, a, shas=None) -> dict:
    """Decision runs (``--expect-grid``): the source must cover exactly the declared frame set
    (``propose --frames active --stride N``: every Nth frame of the in-play halves, past each
    kickoff guard) and, if ``shas`` (comma-separated, one per file read) is given, be those
    exact files. A props dump is checked row by row (markers, counts, segments); another
    source's frames outside the in-play halves (warm-up, half-time) are dropped, logged.
    Returns the source restricted to the grid."""
    from training.cli.clean_label_proposals import (  # noqa: PLC0415
        active_grid,
        check_proposal_rows,
        in_play_ranges,
    )

    if shas is not None:
        got = [INPUT_SHA256[p] for p in _spec_paths(spec)]
        want = shas.split(",")
        if got != want:
            raise SystemExit(
                f"{spec}: files are not the expected ones ({got} != {want})"
            )
    grid = active_grid(gj, a.expect_grid, a.ko_guard_s, a.grid_anchor)
    kind, _, path = spec.partition(":")
    if kind == "props":
        try:
            check_proposal_rows(
                PROPS_BLOB[path],
                grid,
                seg_off,
                {s["seg"]: int(s["frames"]) for s in gj["segments"]},
            )
        except SystemExit as e:
            raise SystemExit(f"{path}: not the declared frame grid: {e}") from None
        return raw
    if kind == "det":
        # each part is one half's gate clip: its @offset, decoded frame count and stride must
        # be that clip's (the first frame of the kickoff's segment; the segments to half-time)
        from training.cli.render_gate import segments_for  # noqa: PLC0415

        # in half order: part i is half i+1's clip, so with --expect-cands-sha (also in half
        # order) each file is bound to its own half -- never a set comparison, which would let
        # two equal-length halves swap offsets and score each half against the other's labels
        clips = []
        for lo0, hi in in_play_ranges(gj, 0.0):
            segs = segments_for(gj["segments"], lo0, hi)
            clips.append(
                (int(segs[0]["global_offset"]), sum(int(s["frames"]) for s in segs))
            )
        parts = [DET_META[p] for p in _spec_paths(spec)]
        if len(parts) != len(clips):
            raise SystemExit(
                f"{spec}: {len(parts)} parts, the game has {len(clips)} halves"
            )
        for k, (m, (off, n)) in enumerate(zip(parts, clips, strict=True), start=1):
            if (m["offset"], m["n_frames"], m["stride"]) != (off, n, a.expect_grid):
                raise SystemExit(
                    f"{spec}: part {k} is @{m['offset']} with {m['n_frames']} frames at "
                    f"stride {m['stride']}; half {k}'s clip is @{off} with {n} frames at "
                    f"stride {a.expect_grid}"
                )
        RUN_RECORD.setdefault("det_parts", {})[spec] = parts
    rng = in_play_ranges(gj, a.ko_guard_s)
    inside = {f: v for f, v in raw.items() if any(lo <= f <= hi for lo, hi in rng)}
    if set(inside) != set(grid):
        raise SystemExit(
            f"{spec}: {len(inside)} in-play frames, not the declared grid of {len(grid)} "
            f"(missing {len(set(grid) - set(inside))}, extra {len(set(inside) - set(grid))})"
        )
    print(f"{spec}: {len(raw) - len(inside)} frames outside the in-play halves dropped")
    return inside


def lowres_args_problem(largs: dict, a) -> str | None:
    """Why a low-res candidate dump's recorded propose arguments are not the decision run's:
    the gate's stride-4 grid at its phase, the kickoff guard, no bursts or frame cap, and full
    fp32 (``--no-tf32``: the dump measures the tile-picker as it ships, an fp32 export, and K1
    and the policy thresholds cut near its scores; EXP-BALL-81 amendment, 2026-12-06)."""
    want = {
        "frames": "active",
        "stride": a.expect_grid,
        "burst": 1,
        "max_frames": None,
        "grid_anchor": a.grid_anchor,
        "no_tf32": True,
    }
    bad = {k: largs.get(k) for k, v in want.items() if largs.get(k) != v}
    if bad or float(largs.get("ko_guard_s", -1)) != a.ko_guard_s:
        return f"dumped with {bad or largs.get('ko_guard_s')}, not {want}"
    return None


BOUND_ARGS = ("expect_cands_sha", "expect_grid", "ko_guard_s", "grid_anchor")


def prior_inputs_problem(prior: dict, a, game_json_sha: str) -> str | None:
    """Why an earlier stage's inputs record is not this run's input set: the same game.json
    bytes, gate-chain candidate files, grid, phase and kickoff guard, and, if that stage read
    low-res candidates, the same checkpoint (EXP-BALL-81 review round 4)."""
    pa = prior.get("args") or {}
    bad = {k: pa.get(k) for k in BOUND_ARGS if pa.get(k) != getattr(a, k, None)}
    if pa.get("expect_lowres_weights_sha") not in (None, a.expect_lowres_weights_sha):
        bad["expect_lowres_weights_sha"] = pa.get("expect_lowres_weights_sha")
    if game_json_sha not in (prior.get("inputs_sha256") or {}).values():
        bad["game.json"] = "other bytes"
    return f"run on other inputs: {bad}" if bad else None


def read_policy_rows(
    paths: list[str], game_id: str, a=None, game_json_sha: str | None = None
) -> list[dict]:
    """Rows of finished grid outputs only: each file needs its ``.complete.json`` naming the
    bytes read, and every row must be of this game. With ``a``, the file's inputs record must
    also be this run's input set (``prior_inputs_problem``)."""
    rows: list[dict] = []
    for p in paths:
        if a is not None:
            prior = json.loads(Path(p + ".inputs.json").read_text(encoding="utf-8"))
            problem = prior_inputs_problem(prior, a, str(game_json_sha))
            if problem:
                raise SystemExit(f"{p}: {problem}")
        rec = json.loads(Path(p + ".complete.json").read_text(encoding="utf-8"))
        blob = Path(p).read_bytes()
        INPUT_SHA256[p] = hashlib.sha256(blob).hexdigest()
        if not rec.get("complete") or rec.get("out_sha256") != INPUT_SHA256[p]:
            raise SystemExit(f"{p}: not a finished run's output (completion record)")
        if rec.get("schema") != SCHEMA:
            raise SystemExit(
                f"{p}: written by {rec.get('schema') or 'an older version'}, not {SCHEMA} "
                "(no integer counts; old tracker-R denominator): re-run the grid"
            )
        for ln in blob.decode("utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                if r.get("measure"):
                    continue
                if r.get("game") != game_id:
                    raise SystemExit(f"{p}: a row of {r.get('game')}, not {game_id}")
                rows.append(r)
    return rows


def _share_ok(h: int, n: int, ref_h: int, ref_n: int, margin_pts: int) -> bool:
    """h/n >= ref_h/ref_n - margin/100, exactly (integers; inclusive). n == 0 refuses."""
    if n == 0 or ref_n == 0:
        raise SystemExit("an empty band: the rule cannot be evaluated")
    return 100 * h * ref_n >= (100 * ref_h - margin_pts * ref_n) * n


def tracker_qualifying(rows: list[dict], n_max: int) -> tuple[dict, list[dict]]:
    """EXP-BALL-75's tracker step, on integer counts: the full-frame row (no routing) and the
    ``n_max`` cheapest tracked rows whose tracker R10 and R15 on all GT and on far GT are each
    within 3 points of full frame (inclusive). Cheapest = lowest unrounded ``iris_s_raw``, ties
    by ``tiles_raw`` then the row's settings as sorted JSON."""
    # several finished runs each carry the same full-frame row; identical copies are one row
    full = list(
        {
            json.dumps(r, sort_keys=True): r
            for r in rows
            if r["policy"] == "full" and not any(k in r for k in ROUTE_KEYS)
        }.values()
    )
    if len(full) != 1:
        raise SystemExit(f"{len(full)} full-frame rows; exactly one is needed")
    f = full[0]
    ok = [
        r
        for r in rows
        if r["policy"] == "tracked"
        and all(
            _share_ok(
                r[f"{b}_track_h{k}"],
                r[f"{b}_track_n"],
                f[f"{b}_track_h{k}"],
                f[f"{b}_track_n"],
                3,
            )
            for b in ("all", "far")
            for k in (10, 15)
        )
    ]

    def settings(r: dict) -> str:
        return json.dumps(
            {k: v for k, v in r.items() if k in SETTING_KEYS}, sort_keys=True
        )

    # ties: tiles, then the setting itself as sorted JSON (never the measured values)
    ok.sort(key=lambda r: (r["iris_s_raw"], r["tiles_raw"], settings(r)))
    # one entry per setting: the same setting from two runs is one candidate
    uniq: dict[str, dict] = {}
    for r in ok:
        uniq.setdefault(settings(r), r)
    return f, list(uniq.values())[:n_max]


def recall_by_size(sources, balls, geom, depth, out=None) -> None:
    """Measurement (i): each source's candidate recall against the ball's diameter at the
    model input, by depth band. ``sources``: [(tile_px, {frame: rows})] for B (512 input) or
    [(tile_px, {frame: rows}, input_px, name)]. Rows carry integer hit counts (``h_ceil_R*``)
    and ``n`` for decisions; the shares are for display."""
    import collections  # noqa: PLC0415

    for src in sources:
        tile_px, rows_by_f = src[0], src[1]
        input_px = src[2] if len(src) > 2 else 512.0
        name = src[3] if len(src) > 3 else "B"
        fr = np.asarray(sorted(rows_by_f))
        stride = int(np.median(np.diff(fr))) if len(fr) > 1 else 1
        acc: dict = collections.defaultdict(list)
        for g, gt in balls.items():
            j = int(np.searchsorted(fr, g))
            f = min(
                (int(fr[k]) for k in (j - 1, j) if 0 <= k < len(fr)),
                key=lambda h: abs(h - g),
            )
            if abs(f - g) > stride:
                continue
            gw = geom.image_to_world(np.asarray([gt], float))[0]
            size = float(geom.expected_ball_diameter_px(np.asarray([gt], float))[0])
            inp = size * input_px / tile_px
            rows = rows_by_f[f]
            if rows:
                cw = geom.image_to_world(
                    np.asarray([(r[0], r[1]) for r in rows], float)
                )
                dist = np.linalg.norm(cw - gw, axis=1)
                conf = np.asarray([r[2] for r in rows])
                ceil = float(dist.min())
                hi = conf >= 0.25
                top1 = (
                    float(dist[np.argmax(np.where(hi, conf, -1))]) if hi.any() else 1e9
                )
            else:
                ceil = top1 = 1e9
            d = depth(gt)
            band = next(b for b, lo, hi_ in DEPTH_BANDS if lo <= d < hi_)
            sb = next(
                f"{lo}+" if hi_ > 1e8 else f"{lo}-{hi_}"
                for lo, hi_ in SIZE_BINS
                if lo <= inp < hi_
            )
            for key in (("all", "all"), (band, "all"), ("all", sb), (band, sb)):
                acc[key].append((ceil, top1, inp))
        for (band, sb), v in sorted(acc.items()):
            e = np.asarray(v)
            row = {
                "measure": "recall_by_input_size",
                "source": name,
                "tile_px": tile_px,
                "input_px_model": input_px,
                "band": band,
                "input_px": sb,
                "n": len(e),
                "input_px_median": round(float(np.median(e[:, 2])), 2),
                **{
                    f"ceil_R{r}": round(float((e[:, 0] <= r).mean()), 3)
                    for r in (1, 3, 5)
                },
                "top1_c25_R5": round(float((e[:, 1] <= 5).mean()), 3),
                **{f"h_ceil_R{r}": int((e[:, 0] <= r).sum()) for r in (1, 3, 5)},
                "h_top1_c25_R5": int((e[:, 1] <= 5).sum()),
            }
            print(json.dumps(row), flush=True)
            if out:
                with open(out, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row) + "\n")


def route_for(params: dict, tiles: Tiles, scale_px: list[float]) -> dict | None:
    """Rebuild a row's routing (graded scales or near-tile routing) from its params."""
    if params.get("graded_m") is not None:
        if not scale_px:
            raise SystemExit("a graded policy needs --scale-dumps")
        return graded_route(params["graded_m"], tiles, scale_px)
    if params.get("near_px") is not None:
        keys = ("near_px", "cheap_cost", "cheap_scale", "sweep_cheap")
        return {k: params[k] for k in keys}
    return None


def run_policy(ef, frames, cheap, tiles, geom, fps, *, pol, route, lowres=None):
    """Replay one causal policy over the dump's frames ``ef``.

    Returns per frame: visible candidates, cost in tiles, sweep flag, (selected, routed) tile
    masks, and whether the frame was detected at all (adaptive stride skips frames; backfill
    detects some of them afterwards)."""
    import copy  # noqa: PLC0415

    graded = route is not None and "tile_src" in route
    if graded:
        # graded scales: tile i takes its candidates from source tile_src[i] (0 = frames,
        # j > 0 = cheap[j - 1]) at cost tile_cost[i]
        srcs = [frames, *cheap]
        tsrc, tcost = route["tile_src"], route["tile_cost"]
        near = tsrc > 0
    else:
        near = tiles.ball_px >= route["near_px"] if route else np.zeros(tiles.n, bool)
    full = pol is None
    n = len(ef)
    none = np.zeros(tiles.n, bool)
    vis_all: list[list] = [[] for _ in range(n)]
    cost = np.zeros(n)
    sweeps = np.zeros(n, bool)
    det = np.zeros(n, bool)
    bfill = np.zeros(n, bool)  # detected by backfill (pays a re-decode on top)
    masks: list[tuple] = [(none, none, False)] * n
    st = {"hyps": [], "since_sweep": math.inf, "since_full": math.inf, "prev": None}
    lr_mode = None if full else pol.get("lr_mode")

    def advance(f):
        prev = st["prev"]
        dt = 0.0 if prev is None else (f - prev) / fps
        if (
            prev is not None and f - prev > 64
        ):  # gap in the dump (half-time): start over
            st["hyps"], st["since_sweep"], st["since_full"] = [], math.inf, math.inf
        st["prev"] = f
        st["since_sweep"] += dt
        st["since_full"] += dt
        for h in st["hyps"]:
            h["dt"] += dt

    def predict(h):
        h["pred"] = h["pos"] + h["vel"] * min(h["dt"], 1.0)
        h["r"] = (pol["r0"] + pol["v"] * h["dt"]) * px_per_m(geom, h["pred"])

    def select(i, windows_only=False):
        """Pick frame i's tiles, record its candidates and cost; returns (vis, sweep)."""
        f = ef[i]
        hyps = st["hyps"]
        if full:
            sel = np.ones(tiles.n, bool)
        elif windows_only or (
            hyps
            and min(h["dt"] for h in hyps) <= pol["t_sweep"]
            and st["since_sweep"] < pol["p_sweep"]
        ):
            sel = np.zeros(tiles.n, bool)
            for h in hyps:
                predict(h)
                sel |= tiles.near_disk(h["pred"], h["r"])
        elif not hyps:
            sel = (
                np.ones(tiles.n, bool) if st["since_sweep"] >= pol["backoff"] else none
            )
        else:
            sel = np.ones(tiles.n, bool)
        seed = bool(sel.all())  # a sweep: new hypotheses may be seeded on this frame
        lr_used = False
        lr_ran = False  # the proposal pass ran (and is paid for) on this frame
        if lr_mode and not windows_only:
            # low-resolution proposal pass: it stands in for a sweep (and in every_frame
            # mode runs on every frame); a real full sweep only every lr_pfull seconds
            if seed and st["since_full"] >= pol["lr_pfull"]:
                # a real full sweep; in every_frame mode the proposal pass still runs on
                # this frame (first frame, after a gap), so it is still paid for
                lr_ran = lr_mode == "every_frame"
            elif seed or lr_mode == "every_frame":
                lr_ran = True
                lr_used = True
                sel = np.zeros(tiles.n, bool)
                for h in hyps:
                    predict(h)
                    sel |= tiles.near_disk(h["pred"], h["r"])
                props = sorted(
                    (c for c in (lowres or {}).get(f, []) if c.score >= pol["lr_conf"]),
                    key=lambda c: -c.score,
                )[: pol["lr_P"]]
                for c in props:
                    p = np.asarray([c.x, c.y], float)
                    sel |= tiles.near_disk(p, PROPOSAL_M * px_per_m(geom, p))
        sweep = bool(sel.all())
        if sweep:
            st["since_full"] = 0.0
        if seed:
            st["since_sweep"] = 0.0
        # sweep_cheap: every sweep runs on the cheap source (e.g. B at half resolution),
        # windows on the full-detail one
        routed = (
            np.ones(tiles.n, bool)
            if sweep and route and route.get("sweep_cheap")
            else near
        )
        pairs = (
            [(sv.get(f, []), sel & (tsrc == k)) for k, sv in enumerate(srcs)]
            if graded
            else [(frames.get(f, []), sel & ~routed), (cheap.get(f, []), sel & routed)]
        )
        vis = []
        for src, mask in pairs:
            if mask.any():
                vis += [c for c in src if (tiles.member(c.x, c.y) & mask).any()]
        if lr_used and not pol.get("lr_propose_only"):
            # the low-resolution pass's own candidates, where no full-detail tile ran
            vis += [
                c
                for c in (lowres or {}).get(f, [])
                if not (tiles.member(c.x, c.y) & sel).any()
            ]
        vis_all[i], sweeps[i], det[i] = vis, sweep, True
        masks[i] = (sel, routed, lr_used)
        if graded:
            cost[i] = float(tcost[sel].sum())
        elif route:
            cost[i] = float(np.where(routed, route["cheap_cost"], 1.0)[sel].sum())
        else:
            cost[i] = float(sel.sum())
        # the proposal pass's cost comes from the command line only (checked in main)
        cost[i] += pol["lr_cost"] if lr_ran else 0.0
        return vis, seed

    def update(vis, sweep):
        """Confirm hypotheses from this frame's candidates; returns whether any confirmed."""
        used: set[int] = set()
        for h in st["hyps"]:
            if "pred" not in h or sweep:
                predict(h)
            loc = [
                c
                for c in vis
                if id(c) not in used
                and (c.x - h["pred"][0]) ** 2 + (c.y - h["pred"][1]) ** 2 <= h["r"] ** 2
            ]
            best = max(loc, key=lambda c: c.score, default=None)
            if best is not None and best.score >= pol["conf"]:
                used.add(id(best))
                p = np.asarray([best.x, best.y], float)
                if h["dt"] > 0:
                    h["vel"] = 0.5 * h["vel"] + 0.5 * (p - h["pos"]) / h["dt"]
                h["pos"], h["dt"], h["score"] = p, 0.0, best.score
            h.pop("pred", None)
        if sweep:
            # a hypothesis unconfirmed past t_sweep is dropped at a sweep; the strongest
            # free candidates seed new ones, or replace the weakest by switch_margin
            st["hyps"] = [h for h in st["hyps"] if h["dt"] <= pol["t_sweep"]]
            hyps = st["hyps"]
            for c in sorted(vis, key=lambda c: -c.score):
                if c.score < pol["conf"] or id(c) in used:
                    continue
                new = {
                    "pos": np.asarray([c.x, c.y], float),
                    "vel": np.zeros(2),
                    "dt": 0.0,
                    "score": c.score,
                }
                if len(hyps) < pol["k"]:
                    hyps.append(new)
                    used.add(id(c))
                    continue
                wi = min(range(len(hyps)), key=lambda j: hyps[j]["score"])
                if c.score > hyps[wi]["score"] + pol["switch_margin"]:
                    hyps[wi] = new
                    used.add(id(c))
                else:
                    break
        return any(h["dt"] == 0.0 for h in st["hyps"])

    def backfill(skipped, snap):
        """Detect skipped frames after a miss, from the last confirmed state ``snap``."""
        order = pol.get("backfill")
        if order == "seq":
            for i in skipped:
                advance(ef[i])
                bfill[i] = True
                if not update(*select(i, windows_only=True)):
                    break
                snap = copy.deepcopy(st)
            return snap
        lo, hi = 0, len(skipped) - 1  # bisection
        while lo <= hi:
            mid = (lo + hi) // 2
            st.clear()
            st.update(copy.deepcopy(snap))
            advance(ef[skipped[mid]])
            bfill[skipped[mid]] = True
            if update(*select(skipped[mid], windows_only=True)):
                snap, lo = copy.deepcopy(st), mid + 1
            else:
                hi = mid - 1
        return snap

    adaptive = not full and pol.get("gap_slow")
    next_due = -math.inf
    last_det, last_ok, snap = None, False, None
    for i, f in enumerate(ef):
        if adaptive and f < next_due:
            continue  # adaptive stride: not detected (yet)
        advance(f)
        vis, sweep = select(i)
        if full:
            continue
        ok = update(vis, sweep)
        k_back = pol.get("backfill_k", 0)
        if not ok and last_ok and pol.get("backfill") and last_det is not None:
            skipped = [
                j for j in range(last_det + 1, i) if not det[j] and ef[j] >= f - k_back
            ]
            if skipped:
                # rewind to the last confirmed frame, backfill, then re-apply this
                # frame's candidates (already detected: no new tiles)
                st.clear()
                st.update(copy.deepcopy(snap))
                snap = backfill(skipped, snap)
                st.clear()
                st.update(copy.deepcopy(snap))
                advance(f)
                ok = update(vis, sweep)
        last_det, last_ok = i, ok
        if ok:
            snap = copy.deepcopy(st)
        if adaptive:
            # the next detection is gap_slow frames on when a hypothesis was confirmed on
            # this frame and the ball is slow; otherwise the next frame of the dump
            slow = [
                float(np.linalg.norm(h["vel"])) / px_per_m(geom, h["pos"])
                for h in st["hyps"]
                if h["dt"] == 0.0
            ]
            next_due = (
                f + pol["gap_slow"] if slow and min(slow) < pol["v_slow"] else f + 1
            )
    return vis_all, cost, sweeps, masks, det, bfill


def in_play_labels(balls: dict, clips: list[dict]) -> list:
    """The labels a fold replay scores: every ball label inside a clip's in-play range and
    inside that clip. The product's view at a frame with no candidate is the nearest command's,
    so a label between the kickoff and the first candidate counts (round-8 review 2: a global
    bound on the dump's first and last frames dropped it)."""
    return [
        (g, xy)
        for g, xy in sorted(balls.items())
        if any(
            c["play"][0] <= g <= c["play"][1]
            and int(c["g_offset"]) <= g < int(c["g_offset"]) + int(c["n_frames"])
            for c in clips
        )
    ]


def check_clip_records(clips: list[dict], gj: dict) -> None:
    """Each clip record must be the one game.json defines (offset, segments, frame count, play
    range): a record that was wrong when pinned would score the wrong view."""
    from training.cli.render_gate import half_clip_metas  # noqa: PLC0415

    want = {m["half"]: m for m in half_clip_metas(gj)}
    for c in clips:
        w = want.get(int(c["half"]))
        got = {k: c.get(k) for k in (w or {})}
        if w is None or got != w:
            raise SystemExit(
                f"half {c['half']} clip record {got} is not game.json's {w}"
            )


def inframe(
    a,
    gj,
    geom,
    tiles,
    ef,
    frames,
    cheap_by_scale,
    raw,
    cheap_rows,
    balls,
    policies,
    scales,
    lowres,
    lowres_raw,
    excluded=None,
):
    """The product chain's in-frame share for each policy: the policy's tiles filter the raw
    dump rows, ``ball_select`` and ``plan_camera`` run on them per half clip (defaults, the
    given selector), and each labelled ball counts as in frame when it falls inside the
    render step's own per-frame view (``render_gate``)."""
    from training.cli import render_gate as rg  # noqa: PLC0415
    from video_grouper.inference.field_geometry import (  # noqa: PLC0415
        field_lateral_yaw_extent,
    )
    from video_grouper.pipeline.steps.ball_select import (  # noqa: PLC0415
        BallSelectStepConfig,
        _run_selection,
    )
    from video_grouper.pipeline.steps.plan_camera import (  # noqa: PLC0415
        PlanCameraStepConfig,
        _plan,
    )
    from video_grouper.pipeline.steps.render import (  # noqa: PLC0415
        RenderStepConfig,
        _command_for,
        _frame_view,
        _load_commands,
        _project_maps,
        _resolve_geometry,
    )

    src_w, src_h = int(gj["segments"][0]["w"]), int(gj["segments"][0]["h"])
    depth = depth_fn(np.asarray(gj["field_polygon"], float))
    if a.score_map:
        smb = Path(a.score_map).read_bytes()
        INPUT_SHA256[a.score_map] = hashlib.sha256(smb).hexdigest()
        sm = json.loads(smb)
        # the gate's B_cal file ({"breakpoints": [[raw, cal], ...], ...}) or a bare list
        bp = np.asarray(sm["breakpoints"] if isinstance(sm, dict) else sm, float)

        def smap(v):
            return min(1.0, float(np.interp(v, bp[:, 0], bp[:, 1])))
    else:

        def smap(v):
            return v

    work = Path(a.inframe_work)
    work.mkdir(parents=True, exist_ok=True)
    poly_path = work / "field_polygon.json"
    poly_path.write_text(json.dumps({"polygon": gj["field_polygon"]}))
    clips = []
    for p in a.clip_meta:  # read once, hashed from the bytes parsed, this game's only
        cb = Path(p).read_bytes()
        INPUT_SHA256[p] = hashlib.sha256(cb).hexdigest()
        clips.append(json.loads(cb))
        if clips[-1].get("game_id", gj["game_id"]) != gj["game_id"]:
            raise SystemExit(f"{p}: a clip of {clips[-1].get('game_id')}")
    if sorted(int(c["half"]) for c in clips) != [1, 2]:
        raise SystemExit("--clip-meta needs exactly one clip per half (1 and 2)")
    check_clip_records(clips, gj)
    # the selector: hashed here; _run_selection loads the same path
    sel_bytes = Path(a.selector).read_bytes()  # hashed, and the bytes ball_select reads
    INPUT_SHA256[a.selector] = hashlib.sha256(sel_bytes).hexdigest()
    cfg = RenderStepConfig()
    out_w, out_h = cfg.render_output_width, cfg.render_output_height
    polygon = np.asarray(gj["field_polygon"], dtype=np.float32)
    rgeom = _resolve_geometry(src_w, src_h, cfg, polygon)
    yaw_min, yaw_max = field_lateral_yaw_extent(polygon, src_w, rgeom.src_hfov_deg)
    half = rgeom.src_hfov_deg / 2.0
    yaw_min = max(yaw_min - cfg.render_yaw_padding_deg, -half)
    yaw_max = min(yaw_max + cfg.render_yaw_padding_deg, half)
    in_play = in_play_labels(balls, clips)
    label_sets = {
        "human": [
            {"frame_idx": g, "action": "ball", "x": xy[0], "y": xy[1]}
            for g, xy in in_play
        ]
    }
    if a.truth_parsed is not None:  # read and hashed once, in main
        label_sets["truth"] = a.truth_parsed
    stride = int(np.median(np.diff(ef)))
    for pi, params in enumerate(policies):
        if params.get("lr_mode"):
            # the command line is the only authority on the proposal pass's cost and use
            for k, v in (
                ("lr_cost", a.lr_cost),
                ("lr_propose_only", bool(a.lr_propose_only)),
            ):
                if k in params and params[k] != v:
                    raise SystemExit(
                        f"policy row {pi}: {k}={params[k]} but the command line says {v}"
                    )
            params = params | {
                "lr_cost": a.lr_cost,
                "lr_propose_only": bool(a.lr_propose_only),
            }
        scale_srcs, scale_raw, scale_px = scales
        route = route_for(params, tiles, scale_px)
        if route and "tile_src" in route:
            cheap = scale_srcs
        else:
            cheap = cheap_by_scale.get(route and route["cheap_scale"], {})
        pol = None if params["policy"] == "full" else params
        _, cost, _, masks, det, _ = run_policy(
            ef, frames, cheap, tiles, geom, a.fps, pol=pol, route=route, lowres=lowres
        )
        out_frames: dict[int, list] = {}
        for f, (sel, routed, lr_used), d in zip(ef, masks, det, strict=True):
            if not d:
                continue
            keep = []
            if lr_used and not params.get("lr_propose_only"):
                # the low-resolution pass's rows where no full-detail tile ran (B: mapped)
                keep += [
                    [r[0], r[1], smap(r[2]), *r[3:]]
                    for r in lowres_raw.get(f, [])
                    if not (tiles.member(r[0], r[1]) & sel).any()
                ]
            if route and "tile_src" in route:
                srcs = [
                    (sv.get(f, []), sel & (route["tile_src"] == j), None)
                    for j, sv in enumerate([raw, *scale_raw])
                ]
            else:
                sc = route["cheap_scale"] if route else 1.0
                srcs = [
                    (raw.get(f, []), sel & ~routed, None),
                    (cheap_rows.get(f, []), sel & routed, sc),
                ]
            for src, mask, k in srcs:
                if mask.any():
                    # the full-detail model's scores go through --score-map (None);
                    # the cheap model's are scaled by its cheap_scale
                    keep += [
                        [r[0], r[1], smap(r[2]) if k is None else r[2] * k, *r[3:]]
                        for r in src
                        if (tiles.member(r[0], r[1]) & mask).any()
                    ]
            out_frames[f] = keep
        paths = {}
        for c in clips:
            d = work / f"p{pi}_h{c['half']}"
            d.mkdir(exist_ok=True)
            off, n = int(c["g_offset"]), int(c["n_frames"])
            art = {
                "schema": "candidates/2",
                "stride": stride,
                "src_w": src_w,
                "src_h": src_h,
                "fps": a.fps,
                "n_frames": n,
                "frames": {
                    str(g - off): rows
                    for g, rows in out_frames.items()
                    if off <= g < off + n
                },
            }
            traj, cam = d / "trajectory.json", d / "camera_path.json"
            _run_selection(
                art,
                str(poly_path),
                str(traj),
                BallSelectStepConfig(),
                io.BytesIO(sel_bytes),
            )
            _plan(
                str(traj),
                str(poly_path),
                str(cam),
                src_w,
                src_h,
                a.fps,
                PlanCameraStepConfig(),
            )
            paths[(off, n)] = _load_commands(str(cam))

        def view_for(g: int):
            for (off, n), (commands, g0) in paths.items():
                if off <= g < off + n:
                    params_, yaw = _frame_view(
                        _command_for(commands, g0, g - off),
                        rgeom,
                        cfg,
                        yaw_min,
                        yaw_max,
                        src_w,
                        src_h,
                        out_w,
                        out_h,
                    )
                    return _project_maps(rgeom, cfg, params_, yaw)
            raise SystemExit(f"frame {g} is in no clip")

        dcost = cost[np.asarray(det, bool)]
        row = {
            "game": gj["game_id"],
            "stride": stride,
            **params,
            "tiles": round(float(cost.mean()), 2),
            "excluded_targets": excluded,
            # the same cost fields as the grid rows: K3 and Adopt read them from this row
            "iris_s_raw": float(iris_xe_seconds(dcost)),
            "tiles_raw": float(dcost.mean()),
        }
        for name, rows in label_sets.items():
            res = rg.score_rows(rows, view_for)
            row[f"inframe_{name}"] = (
                None if res["in_frame"] is None else round(res["in_frame"], 4)
            )
            row[f"n_{name}"] = res["scored"]
            # integer counts and the exact scored frames, so arms compare on counts over an
            # identical frame set (training.cli.selector_guard)
            row[f"k_{name}"] = res["counts"]["in"]
            scored = {int(f["g"]) for f in res["frames"]}
            row[f"frames_sha256_{name}"] = label_rows_digest(
                (int(r["frame_idx"]), float(r["x"]), float(r["y"]))
                for r in rows
                if int(r["frame_idx"]) in scored
            )
            row[f"h_{name}"] = res["counts"]["in"]
            for b, lo, hi in DEPTH_BANDS:
                sub = [
                    r
                    for r in rows
                    if r.get("x") is not None
                    and lo <= depth((float(r["x"]), float(r["y"]))) < hi
                ]
                rb = rg.score_rows(sub, view_for)
                row[f"inframe_{name}_{b}"] = (
                    None if rb["in_frame"] is None else round(rb["in_frame"], 4)
                )
                row[f"n_{name}_{b}"] = rb["scored"]
                row[f"h_{name}_{b}"] = rb["counts"]["in"]
        print(json.dumps(row), flush=True)
        if a.out:
            with open(a.out, "a") as fh:
                fh.write(json.dumps(row) + "\n")


def _main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--game-dir", required=True)
    ap.add_argument("--cands", required=True, help="the full-detail model's dump")
    ap.add_argument("--cheap", default=None, help="the cheap model's dump (routing)")
    ap.add_argument("--fps", type=float, default=19.47)
    ap.add_argument("--confs", type=float, nargs="+", default=[0.25, 0.4])
    ap.add_argument("--r0s", type=float, nargs="+", default=[3.0, 6.0])
    ap.add_argument("--vs", type=float, nargs="+", default=[10.0, 25.0])
    ap.add_argument("--t-sweeps", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    ap.add_argument("--p-sweeps", type=float, nargs="+", default=[2.0, 5.0, 1e9])
    ap.add_argument("--backoffs", type=float, nargs="+", default=[0.0, 1.0])
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 2])
    ap.add_argument(
        "--gap-slows",
        type=int,
        nargs="+",
        default=[0],
        help="adaptive stride: frames to the next detection while the ball is confirmed "
        "and slow (0 = off)",
    )
    ap.add_argument("--v-slows", type=float, nargs="+", default=[3.0, 8.0])
    ap.add_argument(
        "--backfills",
        nargs="+",
        default=["none"],
        choices=("none", "seq", "bis"),
        help="after a miss, detect skipped frames: sequential or bisection",
    )
    ap.add_argument("--backfill-ks", type=int, nargs="+", default=[4, 8, 12])
    ap.add_argument("--switch-margin", type=float, default=0.15)
    ap.add_argument("--near-pxs", type=float, nargs="*", default=[])
    ap.add_argument("--cheap-cost", type=float, default=0.25)
    ap.add_argument(
        "--cheap-scales",
        type=float,
        nargs="+",
        default=[1.0],
        help="multiply the cheap model's scores (the two models' scores differ in scale)",
    )
    ap.add_argument("--cheap-tol", type=int, default=2, help="max frame offset to pair")
    ap.add_argument(
        "--sweep-cheap",
        action="store_true",
        help="sweeps run every tile on the cheap source; windows use --cands "
        "(--near-pxs then routes window tiles too; use a huge value to route none)",
    )
    ap.add_argument(
        "--scale-dumps",
        nargs="*",
        default=[],
        help="graded scales: <source tile px>=<source spec>, e.g. 1120=props:t1120.jsonl",
    )
    ap.add_argument(
        "--min-input-pxs",
        type=float,
        nargs="*",
        default=[],
        help="graded scales: each tile takes the largest source tile that keeps the expected "
        "ball at least this many px at the 512 model input",
    )
    ap.add_argument(
        "--lowres",
        default=None,
        help="low-resolution whole-band pass's dump (proposal arm), e.g. B at 1680 px tiles",
    )
    ap.add_argument(
        "--expect-lowres-weights-sha",
        default=None,
        help="sha256 of the train-yolox checkpoint that must have produced --lowres",
    )
    ap.add_argument(
        "--lr-modes", nargs="*", default=[], choices=("replace_sweeps", "every_frame")
    )
    ap.add_argument("--lr-ps", type=int, nargs="+", default=[1, 3, 6])
    ap.add_argument(
        "--lr-cost",
        type=float,
        default=None,
        help="the proposal pass's cost in B-tile units (required with --lr-modes)",
    )
    ap.add_argument(
        "--lr-propose-only",
        action="store_true",
        help="the proposal pass only chooses tiles; its own candidates never reach the tracker "
        "or the selector (keeps a selector trained on the full-detail model's candidates valid)",
    )
    ap.add_argument("--lr-confs", type=float, nargs="+", default=[0.1, 0.25])
    ap.add_argument("--lr-pfulls", type=float, nargs="+", default=[10.0, 1e9])
    ap.add_argument(
        "--policies-from",
        nargs="+",
        default=None,
        help="finished grid outputs of this tool (each with its .complete.json): the base grid "
        "is the --policies-n cheapest tracked settings that pass the tracker step of the adopt "
        "rule against the full-frame row, instead of the --confs ... --ks product",
    )
    ap.add_argument("--policies-n", type=int, default=10)
    ap.add_argument(
        "--expect-grid",
        type=int,
        default=None,
        help="decision runs: every props dump must hold exactly `propose --frames active "
        "--stride N` frames of this game (no --range)",
    )
    ap.add_argument("--ko-guard-s", type=float, default=15.0)
    ap.add_argument(
        "--grid-anchor",
        choices=("kickoff", "segment", "clip"),
        default="segment",
        help="the declared grid's phase per half (segment = B's gate-chain detections)",
    )
    ap.add_argument(
        "--expect-cands-sha",
        default=None,
        help="sha256 of each file the --cands spec reads, comma-separated in order "
        "(required with --expect-grid)",
    )
    ap.add_argument("--no-tracking", action="store_true", help="routing rows only")
    ap.add_argument("--stride-sub", type=int, default=1, help="keep every n-th frame")
    ap.add_argument("--gt-pad", type=int, default=100)
    ap.add_argument("--range", type=int, nargs=2, default=None, help="global g lo hi")
    ap.add_argument("--out", default=None)
    ap.add_argument(
        "--shard",
        default="0/1",
        help="i/n: run only grid rows with index %% n == i (full-frame rows on shard 0)",
    )
    ap.add_argument(
        "--inframe-policies",
        nargs="+",
        default=None,
        help="finished grid outputs of this tool (each with its .complete.json): the full-frame "
        "row plus the --inframe-n cheapest tracker-qualifying settings go through the product "
        "chain",
    )
    ap.add_argument("--inframe-n", type=int, default=40)
    ap.add_argument(
        "--inframe-full",
        action="store_true",
        help="in frame for the full-frame policy only (every tile, no routing): no grid "
        "output, no tracker step (a selector's fold score, b_arm choose)",
    )
    ap.add_argument(
        "--inframe-settings",
        default=None,
        help="a `decide` record: replay exactly its settings (full frame, adopted) in frame, "
        "with no tracker step (the confirmation games)",
    )
    ap.add_argument(
        "--selector", default=None, help="ball_select selector .npz (required in frame)"
    )
    ap.add_argument(
        "--clip-meta", nargs="*", default=[], help="gate_clip.json per half"
    )
    ap.add_argument(
        "--truth-labels", default=None, help="render_gate truth labels.json"
    )
    ap.add_argument("--inframe-work", default=None)
    ap.add_argument(
        "--recall-by-size",
        action="store_true",
        help="measurement (i): recall against the ball's input diameter per --cands (560) and "
        "--scale-dumps source, by depth band; no policy replay",
    )
    ap.add_argument(
        "--score-map",
        default=None,
        help="json [[raw, mapped], ...] (monotone): the full-detail model's scores before "
        "ball_select in --inframe-policies",
    )
    a = ap.parse_args()
    stale = [
        p
        for p in (a.out, f"{a.out}.complete.json", f"{a.out}.inputs.json")
        if a.out and Path(p).exists()
    ]
    if stale:
        raise SystemExit(
            f"{stale} exist(s): rows are appended and records describe a run, so old "
            "files would mix runs; remove them or choose a new --out"
        )
    if a.lowres and not a.expect_lowres_weights_sha:
        raise SystemExit(
            "--lowres needs --expect-lowres-weights-sha (the plan's checkpoint)"
        )
    if a.lowres and not a.expect_grid:
        raise SystemExit("--lowres needs --expect-grid (the declared frame set)")
    global KEEP_PROPS
    KEEP_PROPS = bool(a.expect_grid)
    if a.expect_grid and a.cheap:
        # --cheap pairs frames within --cheap-tol; a decision run needs every source on the
        # declared grid exactly (routing there uses --scale-dumps)
        raise SystemExit("--expect-grid takes no --cheap dump; use --scale-dumps")
    if a.expect_grid and (a.range or not a.expect_cands_sha):
        raise SystemExit("--expect-grid needs --expect-cands-sha and no --range")
    if (a.lr_modes or a.lr_propose_only) and a.lr_cost is None:
        raise SystemExit("--lr-modes / --lr-propose-only need an explicit --lr-cost")
    if (a.inframe_policies or a.inframe_settings or a.inframe_full) and not a.selector:
        raise SystemExit("in-frame scoring needs --selector (no default selector)")
    if sum(map(bool, (a.inframe_policies, a.inframe_settings, a.inframe_full))) > 1:
        raise SystemExit(
            "one of --inframe-policies, --inframe-settings or --inframe-full, not several"
        )
    if (
        (a.lr_cost is not None or a.lr_propose_only)
        and not a.lr_modes
        and not (a.inframe_policies or a.inframe_settings or a.inframe_full)
    ):
        raise SystemExit("--lr-cost / --lr-propose-only need --lr-modes (and --lowres)")

    from training.data_prep import label_sets as dd  # noqa: PLC0415
    from video_grouper.inference.world_geometry import (  # noqa: PLC0415
        build_field_geometry,
    )

    gd = Path(a.game_dir)
    gjb = (gd / "game.json").read_bytes()  # read once; hashed from the bytes parsed
    INPUT_SHA256[str(gd / "game.json")] = hashlib.sha256(gjb).hexdigest()
    gj = json.loads(gjb.decode("utf-8", errors="ignore"))
    poly = np.asarray(gj["field_polygon"], float)
    geom = build_field_geometry(poly)
    seg_off = dd.seg_offsets(gj["segments"])
    src_w, src_h = int(gj["segments"][0]["w"]), int(gj["segments"][0]["h"])
    tiles = Tiles(poly, src_w, src_h, geom)
    depth = depth_fn(poly)
    balls, ex = load_truth(gd, gj, seg_off)

    raw, stride = load_source(a.cands, seg_off)
    if (
        a.expect_grid
    ):  # decision runs: B's dump is the declared one, on the declared grid
        raw = grid_check(a.cands, raw, gj, seg_off, a, a.expect_cands_sha)
    if a.range:
        raw = {f: v for f, v in raw.items() if a.range[0] <= f <= a.range[1]}
    ef = sorted(raw)[:: a.stride_sub]
    stride *= a.stride_sub
    frames = gate({f: raw[f] for f in ef}, geom)
    cheap_raw: dict = {}
    if a.cheap:
        craw, _ = load_source(a.cheap, seg_off)
        if a.expect_grid:
            craw = grid_check(a.cheap, craw, gj, seg_off, a)
        # the two dumps may sit on frame grids offset by a frame or two: pair each frame
        # with the cheap dump's nearest frame within --cheap-tol
        cf = np.asarray(sorted(craw))
        pair = {}
        for f in ef:
            j = int(np.searchsorted(cf, f))
            near = min(
                (int(cf[i]) for i in (j - 1, j) if 0 <= i < len(cf)),
                key=lambda g: abs(g - f),
            )
            if abs(near - f) > a.cheap_tol:
                raise SystemExit(f"cheap dump has no frame within {a.cheap_tol} of {f}")
            pair[f] = craw[near]
        cheap_raw = pair
    lo, hi = ef[0], ef[-1]
    balls = {g: xy for g, xy in balls.items() if lo <= g <= hi}
    gtf = np.asarray(sorted(balls))

    def near_gt(f):
        j = int(np.searchsorted(gtf, f))
        return any(
            0 <= k < len(gtf) and abs(gtf[k] - f) <= a.gt_pad for k in (j - 1, j)
        )

    keep = [i for i, f in enumerate(ef) if near_gt(f)]
    print(
        f"{gj['game_id']}: {len(ef)} frames (stride {stride}), {tiles.n} tiles, "
        f"near tiles by px {[int((tiles.ball_px >= p).sum()) for p in a.near_pxs]}, "
        f"{len(balls)} GT, {len(keep)} frames scored",
        flush=True,
    )

    def proposal_hits(params):
        """Low-resolution arm: share of labels with one of the frame's top-P proposals
        (conf >= lr_conf) within PROPOSAL_M, by depth band."""
        if not params.get("lr_mode"):
            return {}
        efa = np.asarray(ef)
        hit: dict = {b: [] for b, _, _ in DEPTH_BANDS}
        for g, gt in balls.items():
            j = int(np.searchsorted(efa, g))
            f = min(
                (int(efa[k]) for k in (j - 1, j) if 0 <= k < len(efa)),
                key=lambda h: abs(h - g),
            )
            if abs(f - g) > stride:
                continue
            props = sorted(
                (c for c in lowres.get(f, []) if c.score >= params["lr_conf"]),
                key=lambda c: -c.score,
            )[: params["lr_P"]]
            ok = False
            if props:
                gw = geom.image_to_world(np.asarray([gt], float))[0]
                pw = geom.image_to_world(np.asarray([(c.x, c.y) for c in props], float))
                ok = bool((np.linalg.norm(pw - gw, axis=1) <= PROPOSAL_M).any())
            d = depth(gt)
            hit[next(b for b, lo, hi in DEPTH_BANDS if lo <= d < hi)].append(ok)
        return (
            {
                f"prop_hit_{b}": round(float(np.mean(v)), 3) if v else None
                for b, v in hit.items()
            }
            | {f"prop_h_{b}": int(sum(v)) for b, v in hit.items()}
            | {f"prop_n_{b}": len(v) for b, v in hit.items()}
        )

    def evaluate(params, vis, cost, sweeps, det, bf):
        # undetected frames (adaptive stride) are dropped; a GT frame is scored at the
        # nearest detected frame within the largest gap
        idx = [i for i in keep if det[i]]
        sub_ef = [ef[i] for i in idx]
        gaps = [stride] + [sub_ef[i] - sub_ef[i - 1] for i in range(1, len(sub_ef))]
        tol = max(stride, int(params.get("gap_slow") or 0))
        res = score(sub_ef, [vis[i] for i in idx], tol, gaps, geom, balls, depth=depth)
        dcost, dfrac = cost[det], float(det.mean())
        per_game = GAME_FRAMES / stride / 3600
        hours = max(
            iris_xe_seconds(dcost) * dfrac * per_game,
            0.13 * GAME_FRAMES / 4 / 3600,  # decoding every frame is the floor
        )
        bf_frac = float(bf.mean())
        row = {
            "game": gj["game_id"],
            "stride": stride,
            **params,
            "det_frac": round(dfrac, 4),
            "tiles": round(float(dcost.mean()), 2),
            "tiles_frac": round(float(dcost.mean()) / tiles.n, 4),
            "sweep_frac": round(float(sweeps[det].mean()), 4),
            "iris_s": round(iris_xe_seconds(dcost), 3),
            # unrounded, for the adopt rule's "cheapest" (ties broken in tracker_qualifying)
            "iris_s_raw": float(iris_xe_seconds(dcost)),
            "tiles_raw": float(dcost.mean()),
            "iris_h": round(hours, 2),
            # GTX 1060: 48 ms per tile, linear (B's gate chain: 2.87 s for 60 tiles);
            # a lower bound for small tile counts
            "gtx_h": round(0.048 * float(dcost.mean()) * dfrac * per_game, 2),
            # NPUs (EXP-DEV-3 per tile: X Elite 32-39 ms, Snapdragon 8 Gen 3 phone 29 ms),
            # inference x 1.15 for pre/post as in the earlier tables; decode not included
            **{
                k: round(ms / 1000 * 1.15 * float(dcost.mean()) * dfrac * per_game, 2)
                for k, ms in (("xelite_h_lo", 32), ("xelite_h_hi", 39), ("sd8g3_h", 29))
            },
            "bf_frac": round(bf_frac, 4),
            # backfilled frames also pay a re-decode/buffer cost, not measured yet
            "iris_h_bf02": round(hours + 0.2 * bf_frac * per_game, 2),
            **{
                f"{b}_{k}_R{r}": res[b][k][f"R{r}"]
                for b in (
                    "all",
                    "near",
                    "far",
                    "depth_near",
                    "depth_mid",
                    "depth_far",
                )
                for k in ("track", "ceiling")
                for r in RADII
            },
            # integer hit counts and denominators: every decision uses these
            **{
                f"{b}_{k}_h{r}": res[b][k][f"h{r}"]
                for b in ("all", "near", "far", "depth_near", "depth_mid", "depth_far")
                for k in ("track", "ceiling")
                for r in RADII
            },
            **{
                f"{b}_track_n": res[b]["track"]["n"]
                for b in ("all", "near", "far", "depth_near", "depth_mid", "depth_far")
            },
            "n_all": res["all"]["track"]["n"],
            "n_far": res["far"]["track"]["n"],
            **{
                f"n_{b}": res[f"depth_{b}"]["track"]["n"]
                for b in ("near", "mid", "far")
            },
            **proposal_hits(params),
        }
        print(json.dumps(row), flush=True)
        if a.out:
            with open(a.out, "a") as fh:
                fh.write(json.dumps(row) + "\n")

    cheap_by_scale = {
        sc: gate(
            {
                f: [(r[0], r[1], r[2] * sc, *r[3:]) for r in rows]
                for f, rows in cheap_raw.items()
            },
            geom,
        )
        for sc in (a.cheap_scales if cheap_raw else [])
    }
    routes = [None] + [
        {
            "near_px": p,
            "cheap_cost": a.cheap_cost,
            "cheap_scale": sc,
            "sweep_cheap": a.sweep_cheap,
        }
        for p in a.near_pxs
        for sc in a.cheap_scales
    ]
    scale_srcs: list = []
    scale_raw: list = []
    scale_px: list[float] = []
    for spec in a.scale_dumps:
        px, _, src = spec.partition("=")
        sraw, _ = load_source(src, seg_off)
        if a.expect_grid:
            sraw = grid_check(src, sraw, gj, seg_off, a)
        missing = [f for f in ef if f not in sraw]
        if missing:
            raise SystemExit(f"{src} lacks {len(missing)} of the {len(ef)} frames")
        scale_raw.append({f: sraw[f] for f in ef})
        scale_srcs.append(gate(scale_raw[-1], geom))
        scale_px.append(float(px))
    routes += [graded_route(m, tiles, scale_px) for m in a.min_input_pxs if scale_srcs]

    def src_for(route):
        if route and "tile_src" in route:
            return scale_srcs
        return cheap_by_scale.get(route and route["cheap_scale"], {})

    def shown(route):
        return {k: v for k, v in (route or {}).items() if not isinstance(v, np.ndarray)}

    lowres, lowres_raw = {}, {}
    if a.lowres:
        # the proposal model's dump must be complete and say what produced it
        kind, _, lpath = a.lowres.partition(":")
        if kind != "props":
            raise SystemExit(
                "--lowres must be a props: dump from clean_label_proposals"
            )
        lmeta = json.loads(Path(lpath + ".meta.json").read_text(encoding="utf-8"))
        if not lmeta.get("complete"):
            raise SystemExit(f"{lpath}: its dump never finished (no completion record)")
        if lmeta.get("legacy_resumed") or not lmeta.get("producer"):
            raise SystemExit(f"{lpath}: no producer record (a legacy dump was resumed)")
        prod = lmeta["producer"]
        if lmeta.get("labeler") != "yolox" or (
            prod.get("weights_sha256") != a.expect_lowres_weights_sha
        ):
            raise SystemExit(
                f"{lpath}: produced by {lmeta.get('labeler')} "
                f"{str(prod.get('weights_sha256'))[:16]}, not the expected checkpoint"
            )
        if prod.get("partial_checkpoint"):
            raise SystemExit(
                f"{lpath}: produced by a partial (smoke / capped) checkpoint"
            )
        if lmeta.get("game_id") != gj["game_id"]:
            raise SystemExit(
                f"{lpath}: dump of {lmeta.get('game_id')}, not {gj['game_id']}"
            )
        problem = lowres_args_problem(lmeta.get("args", {}), a)
        if problem:
            raise SystemExit(f"{lpath}: {problem}")
        if lmeta.get("game_json_sha256") != INPUT_SHA256[str(gd / "game.json")]:
            raise SystemExit(f"{lpath}: dumped against another game.json")
        lraw, _ = load_source(a.lowres, seg_off)
        if INPUT_SHA256[lpath] != lmeta["jsonl_sha256"]:
            raise SystemExit(f"{lpath}: changed since its dump finished")
        lraw = grid_check(a.lowres, lraw, gj, seg_off, a)
        LOWRES_META.update(lmeta)
        missing = [f for f in ef if f not in lraw]
        if missing:
            raise SystemExit(f"{a.lowres} lacks {len(missing)} of the {len(ef)} frames")
        lowres_raw = {f: lraw[f] for f in ef}
        lowres = gate(lowres_raw, geom)

    PROPS_BLOB.clear()  # every grid check is done
    a.truth_parsed, pols = None, []
    truth_record = None
    if a.truth_labels:
        from training.cli.render_gate import read_truth_set, validate_truth_rows

        tdir = Path(a.truth_labels).parent
        if (
            Path(a.truth_labels).name != "labels.json"
            or not (tdir / "manifest.json").exists()
        ):
            raise SystemExit(
                f"{a.truth_labels}: not a truth set's labels.json; refusing"
            )
        if not Path(a.truth_labels).is_file():
            raise SystemExit(
                f"{a.truth_labels}: no labels yet (nobody has labelled this set)"
            )
        a.truth_parsed, truth_record, truth_manifest = read_truth_set(
            tdir, gj["game_id"], gj["segments"], gj=gj
        )
        INPUT_SHA256[str(tdir / "manifest.json")] = truth_record[
            "truth_manifest_sha256"
        ]
        INPUT_SHA256[a.truth_labels] = truth_record["truth_labels_sha256"]
        # one verdict per sampled frame, as render_gate score counts them, validated against
        # the manifest read_truth_set parsed from the bytes it hashed (one read)
        a.truth_parsed, tsum = validate_truth_rows(a.truth_parsed, truth_manifest)
        print(f"truth rows: {tsum}", flush=True)
    if a.inframe_settings:
        # the confirmation games: exactly the decision's frozen settings (full frame and the
        # adopted one), replayed as they are -- no tracker step, no re-selection
        db = Path(a.inframe_settings).read_bytes()
        INPUT_SHA256[a.inframe_settings] = hashlib.sha256(db).hexdigest()
        dec = json.loads(db)
        pols = dec.get("settings") or []
        if dec.get("schema") != DECISION_SCHEMA or not dec.get("adopted"):
            raise SystemExit(f"{a.inframe_settings}: not an adopting decision record")
        if [p.get("policy") for p in pols] != ["full", "tracked"]:
            raise SystemExit(f"{a.inframe_settings}: settings must be [full, adopted]")
        if any(set(p) - set(SETTING_KEYS) for p in pols):
            raise SystemExit(
                f"{a.inframe_settings}: a setting carries non-setting keys"
            )
    if a.inframe_full:
        pols = [{"policy": "full"}]
    if a.inframe_policies:
        # the full-frame row plus the --inframe-n cheapest tracker-qualifying settings, chosen
        # here by the rule (EXP-BALL-75), never hand-picked
        # B-only settings and proposal settings are shortlisted separately, --inframe-n each,
        # so K3 always has its B-only reference among the scored settings
        rows_ = read_policy_rows(
            a.inframe_policies, gj["game_id"], a, INPUT_SHA256[str(gd / "game.json")]
        )
        full_row, qual = tracker_qualifying(
            [r for r in rows_ if not r.get("lr_mode")], a.inframe_n
        )
        _, qual_lr = tracker_qualifying(
            [r for r in rows_ if r.get("lr_mode") or r["policy"] == "full"], a.inframe_n
        )
        RUN_RECORD["inframe_shortlist_lr_n"] = len(qual_lr)
        if a.lowres and not qual_lr:
            raise SystemExit("no proposal setting passes the tracker step")
        qual = qual + qual_lr
        pols = [
            {k: v for k, v in r.items() if k in SETTING_KEYS} for r in [full_row, *qual]
        ]
        RUN_RECORD["inframe_shortlist_n"] = len(qual)
        if not qual:
            raise SystemExit("no tracked setting passes the tracker step")

    # what every row in --out was computed from (each input hashed from the bytes parsed);
    # written in main() once the run has finished, beside the completion record
    RUN_RECORD.update(
        {
            "game_id": gj["game_id"],
            "args": {k: v for k, v in vars(a).items() if k != "truth_parsed"},
            "inputs_sha256": INPUT_SHA256,
            "lowres_producer": LOWRES_META or None,
            # what the exclusion list dropped from this game's truth (per-game record)
            "exclusions": ex.summary(),
            # the truth set's bytes and the list record it was read under (load_truth_set)
            "truth": truth_record,
        }
    )

    if a.recall_by_size:
        recall_by_size(
            [(float(tiles.size), {f: raw[f] for f in ef})]
            + [(px, sr) for px, sr in zip(scale_px, scale_raw, strict=True)]
            # the proposal model (YOLOX, 640 input) on its own tiles
            + (
                [
                    (
                        float(LOWRES_META["args"]["tile"]),
                        lowres_raw,
                        float(LOWRES_META["producer"]["input"]),
                        "yolox",
                    )
                ]
                if lowres_raw
                else []
            ),
            balls,
            geom,
            depth,
            a.out,
        )
        return a

    if a.inframe_policies or a.inframe_settings or a.inframe_full:
        inframe(
            a,
            gj,
            geom,
            tiles,
            ef,
            frames,
            cheap_by_scale,
            {f: raw[f] for f in ef},
            cheap_raw,
            balls,
            pols,
            (scale_srcs, scale_raw, scale_px),
            lowres,
            lowres_raw,
            excluded={**ex.summary(), "truth": truth_record},
        )
        return a
    shard_i, shard_n = (int(v) for v in a.shard.split("/"))
    for route in routes if shard_i == 0 else []:
        vis, cost, sw, _, det, bf = run_policy(
            ef,
            frames,
            src_for(route),
            tiles,
            geom,
            a.fps,
            pol=None,
            route=route,
        )
        evaluate({"policy": "full", **shown(route)}, vis, cost, sw, det, bf)
    if a.no_tracking:
        return a
    adapt = (
        [(0, 0.0, "none", 0)]
        if a.gap_slows == [0]
        else [
            (g, vs, bf_mode, bk)
            for g in a.gap_slows
            for vs in a.v_slows
            for bf_mode in a.backfills
            for bk in ([0] if bf_mode == "none" else a.backfill_ks)
        ]
    )
    base_keys = ("conf", "r0", "v", "t_sweep", "p_sweep", "backoff", "k")
    if a.policies_from:
        _, qual = tracker_qualifying(
            read_policy_rows(
                a.policies_from, gj["game_id"], a, INPUT_SHA256[str(gd / "game.json")]
            ),
            a.policies_n,
        )
        if not qual:
            raise SystemExit(
                "--policies-from: no tracked setting passes the tracker step"
            )
        RUN_RECORD["policies_shortlist_n"] = len(qual)
        # rows that differ only in adaptive-stride or proposal settings share one base
        seen_b: dict[str, tuple] = {}
        for r in qual:
            route = route_for(r, tiles, scale_px)
            base = {k: r[k] for k in base_keys}
            key = json.dumps([shown(route), base], sort_keys=True, default=str)
            seen_b.setdefault(key, (route, base))
        bases = list(seen_b.values())
    else:
        bases = [
            (route, dict(zip(base_keys, g, strict=True)))
            for route in routes
            for g in itertools.product(
                a.confs, a.r0s, a.vs, a.t_sweeps, a.p_sweeps, a.backoffs, a.ks
            )
            if g[4] > g[3]  # p_sweep above t_sweep
        ]
    lr_variants = [None] + [
        {"lr_mode": m, "lr_P": pp, "lr_conf": c, "lr_pfull": pf}
        | {"lr_cost": a.lr_cost, "lr_propose_only": bool(a.lr_propose_only)}
        for m in a.lr_modes
        for pp in a.lr_ps
        for c in a.lr_confs
        for pf in a.lr_pfulls
    ]
    if a.lr_modes:
        if not lowres:
            raise SystemExit("--lr-modes needs --lowres")
        lr_variants = lr_variants[1:]  # the plain rows come from the tracked run
    grid = list(itertools.product(bases, adapt, lr_variants))
    for (route, base), (gs, vs, bfm, bk), lr in grid[shard_i::shard_n]:
        pol = {**base, "switch_margin": a.switch_margin}
        if gs:
            pol |= {"gap_slow": gs, "v_slow": vs}
        if bfm != "none":
            pol |= {"backfill": bfm, "backfill_k": bk}
        if lr:
            pol |= lr
        vis, cost, sw, _, det, bf = run_policy(
            ef,
            frames,
            src_for(route),
            tiles,
            geom,
            a.fps,
            pol=pol,
            route=route,
            lowres=lowres,
        )
        evaluate({"policy": "tracked", **pol, **shown(route)}, vis, cost, sw, det, bf)
    return a


DECISION_SCHEMA = "tile_policy_decision/1"


def _finished(path: str) -> tuple[list[dict], dict]:
    """A finished run's rows and its inputs record: the completion record must name these
    bytes and this tool's schema (a decision never reads a partial or foreign file)."""
    rec = json.loads(Path(path + ".complete.json").read_text(encoding="utf-8"))
    blob = Path(path).read_bytes()
    if (
        not rec.get("complete")
        or rec.get("out_sha256") != hashlib.sha256(blob).hexdigest()
    ):
        raise SystemExit(f"{path}: not a finished run's output (completion record)")
    if rec.get("schema") != SCHEMA:
        raise SystemExit(f"{path}: schema {rec.get('schema')}, not {SCHEMA}")
    inputs = json.loads(Path(path + ".inputs.json").read_text(encoding="utf-8"))
    rows = [json.loads(ln) for ln in blob.decode("utf-8").splitlines() if ln.strip()]
    return rows, inputs


def _same_inputs(recs: dict[str, dict], keys: tuple[str, ...]) -> None:
    """Every stage was run on the same game and the same pinned inputs."""
    for k in ("game_id",):
        vals = {name: r.get(k) for name, r in recs.items()}
        if len(set(map(str, vals.values()))) != 1:
            raise SystemExit(f"the stages differ in {k}: {vals}")
    for k in keys:
        vals = {name: (r.get("args") or {}).get(k) for name, r in recs.items()}
        if len(set(map(str, vals.values()))) != 1 or None in vals.values():
            raise SystemExit(f"the stages differ in (or lack) {k}: {vals}")


def _bands_ok(r: dict, ref: dict, margin: int, name: str = "human") -> bool:
    return all(
        _share_ok(r[f"h_{name}{b}"], r[f"n_{name}{b}"], ref[f"h_{name}{b}"],
                  ref[f"n_{name}{b}"], margin)
        for b in ("", "_near", "_mid", "_far")
    )  # fmt: skip


def _settings_of(r: dict) -> dict:
    return {k: v for k, v in r.items() if k in SETTING_KEYS}


def _cheapest_first(rows: list[dict]) -> list[dict]:
    return sorted(
        rows,
        key=lambda r: (
            r["iris_s_raw"],
            r["tiles_raw"],
            json.dumps(_settings_of(r), sort_keys=True),
        ),
    )


def decide(ceilings: str, proposals: str, inframe_rows: str, selector_sha: str) -> dict:
    """The frozen decision rules of EXP-BALL-81, applied to the three finished stages. Every
    rule that cannot be evaluated (a row missing, an empty band) stops it."""
    ceil_rows, ceil_in = _finished(ceilings)
    prop_rows, prop_in = _finished(proposals)
    inf_rows, inf_in = _finished(inframe_rows)
    _same_inputs(
        {"ceilings": ceil_in, "proposals": prop_in, "inframe": inf_in},
        ("expect_cands_sha", "expect_lowres_weights_sha", "expect_grid", "ko_guard_s"),
    )
    sel = (inf_in.get("args") or {}).get("selector")
    if (inf_in.get("inputs_sha256") or {}).get(sel) != selector_sha:
        raise SystemExit(f"the in-frame step's selector {sel} is not the pinned one")
    out: dict = {
        "schema": DECISION_SCHEMA,
        "game_id": inf_in["game_id"],
        "adopted": None,
    }
    # K1 (strict): YOLOX's far-band ceiling R5 vs B's 560 tiles', all input sizes
    pick = {}
    for src, tile in (("B", 560.0), ("yolox", 560.0)):
        hit = [r for r in ceil_rows if r.get("measure") == "recall_by_input_size"
               and r["source"] == src and r["band"] == "far" and r["input_px"] == "all"
               and float(r["tile_px"]) == tile]  # fmt: skip
        if len(hit) != 1:
            raise SystemExit(
                f"K1: {len(hit)} far/all ceiling rows for {src}; exactly one"
            )
        pick[src] = hit[0]
    b, y = pick["B"], pick["yolox"]
    if b["n"] == 0 or y["n"] == 0:
        raise SystemExit("K1: an empty far band")
    if b["n"] != y["n"]:
        # K1 compares the two sources on the same labels: a truth frame one source's grid
        # misses would leave the two shares over different label sets
        raise SystemExit(
            f"K1: far-band label counts differ (B {b['n']}, yolox {y['n']})"
        )
    k1_stop = (
        100 * y["h_ceil_R5"] * b["n"] < (100 * b["h_ceil_R5"] - 10 * b["n"]) * y["n"]
    )
    out["K1"] = {"stop": k1_stop, "B": [b["h_ceil_R5"], b["n"]],
                 "yolox": [y["h_ceil_R5"], y["n"]]}  # fmt: skip
    if k1_stop:
        return out | {"stopped_by": "K1"}
    # K2 (inclusive): some proposal setting's far-band hit rate reaches 0.80
    props = [r for r in prop_rows if r.get("lr_mode")]
    if not props or any("prop_n_far" not in r for r in props):
        raise SystemExit(
            "K2: the proposal stage has no proposal rows with far-band counts"
        )
    if any(r["prop_n_far"] == 0 for r in props):
        raise SystemExit("K2: an empty far band")
    k2 = [r for r in props if 100 * r["prop_h_far"] >= 80 * r["prop_n_far"]]
    out["K2"] = {"stop": not k2, "passing": len(k2), "of": len(props)}
    if not k2:
        return out | {"stopped_by": "K2"}
    # K3 (strict) and Adopt, on the in-frame rows (in-frame share with B_selB, Mark's labels)
    full = [r for r in inf_rows if r["policy"] == "full"]
    if len(full) != 1:
        raise SystemExit(f"{len(full)} full-frame in-frame rows; exactly one")
    full = full[0]
    b_only = [r for r in inf_rows if r["policy"] == "tracked" and not r.get("lr_mode")]
    prop_only = [r for r in inf_rows if r.get("lr_mode") and r.get("lr_propose_only")]
    ref = next((r for r in _cheapest_first(b_only) if _bands_ok(r, full, 2)), None)
    if ref is None:
        # defined stop: no B-only setting holds the in-frame share, so there is no
        # reference for "cheaper than B alone"
        return out | {"K3": {"stop": True, "reference": None}, "stopped_by": "K3"}
    cheaper = [r for r in prop_only if r["iris_s_raw"] < ref["iris_s_raw"]]
    out["K3"] = {"stop": not cheaper, "reference": _settings_of(ref),
                 "reference_iris_s_raw": ref["iris_s_raw"]}  # fmt: skip
    if not cheaper:
        return out | {"stopped_by": "K3"}
    adopted = next((r for r in _cheapest_first(cheaper) if _bands_ok(r, full, 2)), None)
    if adopted is None:
        return out | {
            "stopped_by": "adopt (no proposal setting holds the in-frame share)"
        }
    return out | {
        "adopted": _settings_of(adopted),
        "adopted_iris_s_raw": adopted["iris_s_raw"],
        # replayed exactly on the confirmation games (--inframe-settings)
        "settings": [_settings_of(full), _settings_of(adopted)],
    }


NOT_ADOPTED = (
    3  # decide stopped by K1/K2/K3, or confirm found the setting does not hold
)


def confirm(decision: str, inframe_rows: str) -> dict:
    """A confirmation game: the frozen adopted setting must hold the in-frame share within
    2 points of that game's full frame, overall and in every band. No re-tuning."""
    db = Path(decision).read_bytes()
    dec = json.loads(db)
    rows, rec = _finished(inframe_rows)
    if (rec.get("inputs_sha256") or {}).get(
        (rec.get("args") or {}).get("inframe_settings")
    ) != hashlib.sha256(db).hexdigest():
        raise SystemExit(f"{inframe_rows} was not replayed from {decision}")
    full = [r for r in rows if r["policy"] == "full"]
    ad = [r for r in rows if r["policy"] == "tracked"]
    if len(full) != 1 or len(ad) != 1 or _settings_of(ad[0]) != dec["adopted"]:
        raise SystemExit(f"{inframe_rows}: not exactly [full, the adopted setting]")
    ok = _bands_ok(ad[0], full[0], 2)
    return {"game_id": rec["game_id"], "confirmed": ok}


def _cmd_decide(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(prog="tile_policy_sim decide|confirm")
    ap.add_argument("mode", choices=("decide", "confirm"))
    ap.add_argument("--ceilings")
    ap.add_argument("--proposals")
    ap.add_argument("--inframe-rows", required=True)
    ap.add_argument("--expect-selector-sha")
    ap.add_argument("--decision", help="decide: the record to write; confirm: to read")
    a = ap.parse_args(argv)
    if a.mode == "decide":
        if not (a.ceilings and a.proposals and a.expect_selector_sha and a.decision):
            raise SystemExit(
                "decide needs --ceilings --proposals --expect-selector-sha --decision"
            )
        if Path(a.decision).exists():
            raise SystemExit(f"{a.decision} exists")
        res = decide(a.ceilings, a.proposals, a.inframe_rows, a.expect_selector_sha)
        tmp = Path(a.decision + ".tmp")
        tmp.write_text(json.dumps(res, indent=1))
        os.replace(tmp, a.decision)
    else:
        if not a.decision:
            raise SystemExit("confirm needs --decision")
        res = confirm(a.decision, a.inframe_rows)
    print(json.dumps(res))
    # the experiment's answer is the exit code, never a JSON field a chain must parse:
    # 0 = adopted / confirmed, NOT_ADOPTED (3) = stopped by a rule or not confirmed;
    # 1 and 2 stay errors (a refusal, bad arguments)
    if not (res.get("adopted") if a.mode == "decide" else res.get("confirmed")):
        sys.exit(NOT_ADOPTED)


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] in ("decide", "confirm"):
        _cmd_decide(sys.argv[1:])
        return
    a = _main()
    if a.out and not Path(a.out).exists():
        raise SystemExit(f"{a.out}: the run wrote no rows")
    if a.out:
        # inputs record, then the completion record, written last: the rows are a finished run
        tmp = Path(a.out + ".inputs.json.tmp")
        tmp.write_text(json.dumps(RUN_RECORD, indent=1))
        os.replace(tmp, a.out + ".inputs.json")
        blob = Path(a.out).read_bytes()
        tmp = Path(a.out + ".complete.json.tmp")
        tmp.write_text(
            json.dumps(
                {
                    "complete": True,
                    "schema": SCHEMA,
                    "out_sha256": hashlib.sha256(blob).hexdigest(),
                }
            )
        )
        os.replace(tmp, a.out + ".complete.json")


if __name__ == "__main__":
    main()
