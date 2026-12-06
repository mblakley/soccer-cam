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


def recall_by_size(sources, balls, geom, depth, out=None) -> None:
    """Measurement (i): each source's candidate recall against the ball's diameter at the
    512 model input, by depth band. ``sources``: [(tile_px, {frame: rows})]."""
    import collections  # noqa: PLC0415

    for tile_px, rows_by_f in sources:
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
            inp = size * 512.0 / tile_px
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
                "tile_px": tile_px,
                "band": band,
                "input_px": sb,
                "n": len(e),
                "input_px_median": round(float(np.median(e[:, 2])), 2),
                **{
                    f"ceil_R{r}": round(float((e[:, 0] <= r).mean()), 3)
                    for r in (1, 3, 5)
                },
                "top1_c25_R5": round(float((e[:, 1] <= 5).mean()), 3),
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
        if lr_mode and not windows_only:
            # low-resolution proposal pass: it stands in for a sweep (and in every_frame
            # mode runs on every frame); a real full sweep only every lr_pfull seconds
            if seed and st["since_full"] >= pol["lr_pfull"]:
                pass
            elif seed or lr_mode == "every_frame":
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
        cost[i] += pol.get("lr_cost", LOWRES_TILES) if lr_used else 0.0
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
    clips = [json.loads(Path(p).read_text(encoding="utf-8")) for p in a.clip_meta]
    cfg = RenderStepConfig()
    out_w, out_h = cfg.render_output_width, cfg.render_output_height
    polygon = np.asarray(gj["field_polygon"], dtype=np.float32)
    rgeom = _resolve_geometry(src_w, src_h, cfg, polygon)
    yaw_min, yaw_max = field_lateral_yaw_extent(polygon, src_w, rgeom.src_hfov_deg)
    half = rgeom.src_hfov_deg / 2.0
    yaw_min = max(yaw_min - cfg.render_yaw_padding_deg, -half)
    yaw_max = min(yaw_max + cfg.render_yaw_padding_deg, half)
    in_play = [
        (g, xy)
        for g, xy in sorted(balls.items())
        if ef[0] <= g <= ef[-1]
        and any(c["play"][0] <= g <= c["play"][1] for c in clips)
    ]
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
                art, str(poly_path), str(traj), BallSelectStepConfig(), a.selector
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

        row = {
            "game": gj["game_id"],
            "stride": stride,
            **params,
            "tiles": round(float(cost.mean()), 2),
            "excluded_targets": excluded,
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
        help=f"the proposal pass's cost in B-tile units (default {LOWRES_TILES})",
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
        default=None,
        help="jsonl of tracked rows (this tool's output): use their settings as the base "
        "grid instead of the --confs ... --ks product",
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
        default=None,
        help="jsonl of policy rows (this tool's output) to score through the product chain",
    )
    ap.add_argument("--selector", default=None, help="ball_select selector .npz")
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
    if (a.lr_cost is not None or a.lr_propose_only) and not a.lr_modes:
        raise SystemExit("--lr-cost / --lr-propose-only need --lr-modes (and --lowres)")

    from training.data_prep import reference_label_dataset as dd  # noqa: PLC0415
    from video_grouper.inference.world_geometry import (  # noqa: PLC0415
        build_field_geometry,
    )

    gd = Path(a.game_dir)
    gj = json.loads((gd / "game.json").read_text(encoding="utf-8", errors="ignore"))
    poly = np.asarray(gj["field_polygon"], float)
    geom = build_field_geometry(poly)
    seg_off = dd.seg_offsets(gj["segments"])
    src_w, src_h = int(gj["segments"][0]["w"]), int(gj["segments"][0]["h"])
    tiles = Tiles(poly, src_w, src_h, geom)
    depth = depth_fn(poly)
    # truth = a person's labels only: game files also hold model-sourced rows (Spencerport has
    # 82 ``src: autocam`` ball rows), which must never score. Hashed from the bytes parsed.
    lb = gd / "ball_labels.jsonl"
    lbb = lb.read_bytes()
    INPUT_SHA256[str(lb)] = hashlib.sha256(lbb).hexdigest()
    # evaluation truth obeys the exclusion ruling too (DECISIONS 2026-12-05 (g)): the loader drops
    # the listed rows; the list is hashed from the bytes it parsed (TargetExclusions)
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

    raw, stride = load_source(a.cands, seg_off)
    if a.range:
        raw = {f: v for f, v in raw.items() if a.range[0] <= f <= a.range[1]}
    ef = sorted(raw)[:: a.stride_sub]
    stride *= a.stride_sub
    frames = gate({f: raw[f] for f in ef}, geom)
    cheap_raw: dict = {}
    if a.cheap:
        craw, _ = load_source(a.cheap, seg_off)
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
        return {
            f"prop_hit_{b}": round(float(np.mean(v)), 3) if v else None
            for b, v in hit.items()
        }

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
        lraw, _ = load_source(a.lowres, seg_off)
        if INPUT_SHA256[lpath] != lmeta["jsonl_sha256"]:
            raise SystemExit(f"{lpath}: changed since its dump finished")
        LOWRES_META.update(lmeta)
        missing = [f for f in ef if f not in lraw]
        if missing:
            raise SystemExit(f"{a.lowres} lacks {len(missing)} of the {len(ef)} frames")
        lowres_raw = {f: lraw[f] for f in ef}
        lowres = gate(lowres_raw, geom)

    a.truth_parsed, pols = None, []
    n_truth_dropped = None
    if a.truth_labels:
        from training.cli.render_gate import (
            require_truth_manifest,
            validate_truth_rows,
        )

        man = Path(a.truth_labels).with_name("manifest.json")
        if not man.exists():
            raise SystemExit(f"{a.truth_labels}: no manifest.json beside it; refusing")
        mb = man.read_bytes()
        INPUT_SHA256[str(man)] = hashlib.sha256(mb).hexdigest()
        require_truth_manifest(json.loads(mb), gj["game_id"], man.parent)
        tb = Path(a.truth_labels).read_bytes()
        INPUT_SHA256[a.truth_labels] = hashlib.sha256(tb).hexdigest()
        # one verdict per manifest frame, as render_gate score counts them
        truth, tsum = validate_truth_rows(json.loads(tb), json.loads(mb))
        print(f"truth rows: {tsum}", flush=True)
        tballs = {
            int(r["frame_idx"]): (float(r["x"]), float(r["y"]))
            for r in truth
            if r.get("action") == "ball" and r.get("x") is not None
        }
        # the list's frames, as for the human truth (TargetExclusions.drop_final_labels)
        ex_t = set(tballs) & ex.listed_frames(seg_off)
        a.truth_parsed = [
            r
            for r in truth
            if not (r.get("action") == "ball" and int(r["frame_idx"]) in ex_t)
        ]
        n_truth_dropped = len(ex_t)
        print(f"excluded targets: {len(ex_t)} dropped from --truth-labels", flush=True)
    if a.inframe_policies:
        pb = Path(a.inframe_policies).read_bytes()
        INPUT_SHA256[a.inframe_policies] = hashlib.sha256(pb).hexdigest()
        pols = [json.loads(ln) for ln in pb.decode("utf-8").splitlines() if ln.strip()]
        if not pols:
            raise SystemExit(f"{a.inframe_policies}: no policies")

    if a.out:
        # what every row in --out was computed from (each input hashed from the bytes parsed)
        Path(a.out + ".inputs.json").write_text(
            json.dumps(
                {
                    "game_id": gj["game_id"],
                    "args": {k: v for k, v in vars(a).items() if k != "truth_parsed"},
                    "inputs_sha256": INPUT_SHA256,
                    "lowres_producer": LOWRES_META or None,
                    # what the exclusion list dropped from this game's truth (per-game record)
                    "exclusions": ex.summary(),
                },
                indent=1,
            )
        )

    if a.recall_by_size:
        recall_by_size(
            [(float(tiles.size), {f: raw[f] for f in ef})]
            + [(px, sr) for px, sr in zip(scale_px, scale_raw, strict=True)],
            balls,
            geom,
            depth,
            a.out,
        )
        return a

    if a.inframe_policies:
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
            excluded={**ex.summary(), "truth_labels_dropped": n_truth_dropped},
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
        rows = [json.loads(line) for line in open(a.policies_from, encoding="utf-8")]
        bases = [
            (route_for(r, tiles, scale_px), {k: r[k] for k in base_keys})
            for r in rows
            if r.get("policy") == "tracked"
        ]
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
        | ({"lr_cost": a.lr_cost} if a.lr_cost is not None else {})
        | ({"lr_propose_only": True} if a.lr_propose_only else {})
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


def main() -> None:
    a = _main()
    if a.out and Path(a.out).exists():
        # completion record, written last: the rows in --out are a finished run
        blob = Path(a.out).read_bytes()
        tmp = Path(a.out + ".complete.json.tmp")
        tmp.write_text(
            json.dumps(
                {"complete": True, "out_sha256": hashlib.sha256(blob).hexdigest()}
            )
        )
        os.replace(tmp, a.out + ".complete.json")


if __name__ == "__main__":
    main()
