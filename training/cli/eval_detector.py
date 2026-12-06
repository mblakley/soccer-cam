"""Held-out eval: OUR detector -> peaks -> the EXISTING tracker -> vs human GT in meters.

The real bar (Mark): beat AutoCam on far balls. On the frames AutoCam loses, its own viewport sits
~0.15 R15m from the true ball while the tracker over *good* detections hits 0.77 — so the question is
only whether our reference_labeled detector produces detections that good. This runs our ``HeatmapNet`` over
the held-out game's field band (tiled to fit the 1060), extracts peaks, maps them back to source px,
tracks them with ``world_model.reranker.track_ball``, and scores the track against the human GT in
meters (R5/10/15), split far vs near by apparent ball size, head-to-head with the AutoCam viewport.

    python -m training.cli.eval_detector --ckpt G:/ballresearch/reference_label/runs/hm_reolink/best.pt \
        --game-dir "F:/Heat_2013s/2026.05.31 - vs Spencerport gold 2 (away)" --base 24
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from training.data_prep import reference_label_dataset as dd


def _blob_diam(gray: np.ndarray, hx: int, hy: int, win: int = 61) -> float:
    """Observed apparent blob diameter — delegates to the PRODUCT implementation
    (``video_grouper.inference.ball_detector.blob_diameter``) so the runtime,
    eval CLIs, and dumps all measure size identically. Kept under the old name
    for the existing call sites."""
    from video_grouper.inference.ball_detector import blob_diameter

    return blob_diameter(gray, hx, hy, win)


def _pad8(a: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Pad an ``(C, H, W)`` stack so H, W are multiples of 8 (the net's 3 downsamples)."""
    _, h, w = a.shape
    ph, pw = (-h) % 8, (-w) % 8
    if ph or pw:
        a = np.pad(a, ((0, 0), (0, ph), (0, pw)), mode="constant")
    return a, h, w


def infer_band(model, dev, stack: np.ndarray, tile_w: int, overlap: int) -> np.ndarray:
    """Run the fully-conv detector over a wide field band in horizontal tiles; stitch the sigmoid
    heatmaps by max in the overlaps. ``stack`` is ``(3, bh, bw)`` float32 in [0, 1]. Returns ``(bh, bw)``.
    """
    import torch

    _, bh, bw = stack.shape
    hm = np.zeros((bh, bw), np.float32)
    x0 = 0
    while x0 < bw:
        x1 = min(x0 + tile_w, bw)
        tile = stack[:, :, x0:x1]
        padded, th, tw = _pad8(tile)
        with torch.no_grad():
            t = torch.from_numpy(padded[None]).to(dev)
            out = torch.sigmoid(model(t))[0, 0, :th, :tw].cpu().numpy()
        hm[:, x0:x1] = np.maximum(hm[:, x0:x1], out)
        if x1 >= bw:
            break
        x0 = x1 - overlap
    return hm


def _hits(errs, radii):
    if not errs:
        return {f"R{r}m": None for r in radii} | {"n": 0, "median_m": None}
    return {
        f"R{r}m": round(float(np.mean([e <= r for e in errs])), 3) for r in radii
    } | {"n": len(errs), "median_m": round(float(np.median(errs)), 1)}


def proposals_problems(path, blob: bytes, game_id) -> list[str]:
    """Why a clean_label_proposals dump may not be consumed (empty: it may): its
    ``.meta.json`` completion record is missing, unfinished, a resumed legacy file with no
    producer, of another game, or names other bytes than ``blob``."""
    import hashlib

    mp = Path(str(path) + ".meta.json")
    if not mp.exists():
        return [f"no {mp.name} (no completion record)"]
    m = json.loads(mp.read_text(encoding="utf-8"))
    probs = []
    if not m.get("complete"):
        probs.append("its dump never finished (complete is not true)")
    if m.get("legacy_resumed") or not m.get("producer"):
        probs.append("no producer record (a legacy dump was resumed)")
    if m.get("game_id") != game_id:
        probs.append(f"proposals of {m.get('game_id')}, not {game_id}")
    if m.get("jsonl_sha256") != hashlib.sha256(blob).hexdigest():
        probs.append("its bytes are not the ones its completion record names")
    return probs


def cands_jsonl_held_out(path, game_id: str, blob: bytes) -> str | None:
    """The held-out record a ``--cands-jsonl`` dump carries: certified by its proposals'
    producer (``clean_label_proposals.proposals_held_out_record``); this evaluator's own
    checkpoint loading is unchanged."""
    from training.cli.clean_label_proposals import (  # noqa: PLC0415
        proposals_held_out_record,
    )

    return proposals_held_out_record(path, game_id, blob)


def _load_cands_jsonl(args, offs, eval_frames, geom, Candidate, blob: bytes):
    """Pre-computed candidates (any detector) -> ``frames_cands`` on the eval grid, through the
    SAME in-field and size gates as the checkpoint path. Only frames the detector actually ran on
    (``_frame`` rows) enter the grid. Returns ``(frames_cands, stab, shifts, warp)``."""
    rows: dict[int, list] = {}
    ran: set[int] = set()
    # the proposals' own completion record: finished, made by a named producer (not a resumed
    # legacy file), of this game, and exactly these bytes (read once by main, then parsed here)
    for prob in proposals_problems(
        args.cands_jsonl,
        blob,
        json.loads(
            (Path(args.game_dir) / "game.json").read_text(
                encoding="utf-8", errors="ignore"
            )
        ).get("game_id"),
    ):
        raise SystemExit(f"--cands-jsonl {args.cands_jsonl}: {prob}")
    for ln in blob.decode("utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if "_frame" in r:
            ran.add(int(r["_frame"]))
        elif r.get("seg") in offs:
            rows.setdefault(offs[r["seg"]] + int(r["f"]), []).append(r)
    grid = set(eval_frames)
    frames_cands: dict[int, list] = {}
    for g in sorted(ran & grid):
        cands = []
        for r in sorted(rows.get(g, []), key=lambda r: -float(r["conf"]))[: args.top_k]:
            sx, sy, sc = float(r["x"]), float(r["y"]), float(r["conf"])
            if sc < args.thr:
                continue
            if not args.no_infield_gate and not bool(
                geom.is_in_support(
                    np.asarray([(sx, sy)], float), margin_px=args.infield_margin
                )[0]
            ):
                continue
            observed = float(r["d"]) if r.get("d") is not None else None
            if not args.no_size_gate and observed is not None:
                expected = float(
                    geom.expected_ball_diameter_px(np.asarray([(sx, sy)], float))[0]
                )
                if expected > 0 and observed > args.size_max_ratio * expected:
                    continue
            cands.append(Candidate(x=sx, y=sy, score=sc, size_px=observed))
        frames_cands[g] = cands
    missing = len(grid) - len(frames_cands)
    print(
        f"candidates from {args.cands_jsonl}: {len(frames_cands)} grid frames "
        f"({missing} grid frames the detector did not run on)",
        flush=True,
    )
    return frames_cands, None, {}, None


def load_checked_checkpoint(ckpt, expect_sha256: str, base=None, device="cpu"):
    """Load ``ckpt`` from bytes read once and checked against ``expect_sha256`` (exit
    otherwise): torch.load reads the checked bytes from memory (io.BytesIO), so no file can
    be swapped between the hash and the load, and nothing is written to disk."""
    import hashlib
    import io

    from training.models.heatmap_net import load_detector_checkpoint

    src = Path(ckpt).resolve()
    blob = src.read_bytes()
    got = hashlib.sha256(blob).hexdigest()
    if got != expect_sha256.lower():
        raise SystemExit(
            f"{src}: sha256 {got[:12]}, not the expected {expect_sha256[:12]}; refusing"
        )
    return load_detector_checkpoint(io.BytesIO(blob), base=base, device=device)


def gt_eval_frames(
    balls, novis, lo, hi, span_lo, span_hi, also_novis, play=None
) -> list[int]:
    """``--gt-frames-only`` frames: every GT ball frame, plus with ``also_novis`` every person's
    not-visible verdict in the requested span. An explicit span (``span_lo``/``span_hi``) takes
    every verdict inside it -- one before the first or after the last ball click is still a
    person's label, and the human-only selector build requires it on the grid; with no span,
    the GT span ``lo..hi``. ``play`` (half ranges, ``lo <= g < hi``) keeps only in-play
    verdicts: an out-of-play frame on the grid would feed a neighbouring in-play frame's window
    features in the selector trainer. It applies to ball frames too (Codex round 4 (8): a
    halftime ball click survived the filter)."""
    frames = {g for g in balls if play is None or any(a <= g < b for a, b in play)}
    if also_novis:
        if span_lo is not None or span_hi is not None:
            nlo = span_lo if span_lo is not None else -(10**12)
            nhi = span_hi if span_hi is not None else 10**12
        else:
            nlo, nhi = lo, hi
        frames |= {
            g
            for g in novis
            if nlo <= g <= nhi and (play is None or any(a <= g < b for a, b in play))
        }
    return sorted(frames)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--ckpt",
        default=None,
        help="HeatmapNet checkpoint (or give --cands-jsonl for any other detector)",
    )
    ap.add_argument(
        "--expect-ckpt-sha",
        default=None,
        help="required with --ckpt: the checkpoint's sha256. Its bytes are read once, checked, and the "
        "model loads exactly those bytes from memory, so a file replaced after the caller "
        "hashed it is refused, never loaded",
    )
    ap.add_argument(
        "--require-cuda",
        action="store_true",
        help="with --ckpt: refuse to run the detector on the CPU (a gate item's GPU step)",
    )
    ap.add_argument(
        "--cands-jsonl",
        default=None,
        help="score PRE-COMPUTED candidates instead of running a checkpoint: rows "
        "{seg,f,x,y,conf[,d]} (d = detector box diameter, source px, feeds the size "
        "gate) plus {_frame: g} rows for every frame the detector ran on. Same "
        "gates, tracker and scoring as the checkpoint path (architecture comparisons)",
    )
    ap.add_argument(
        "--json-out", default=None, help="also write the band summaries as JSON"
    )
    ap.add_argument(
        "--gt-frames-only",
        action="store_true",
        help="run the detector on the GT frames only (detector-tier dumps for the event "
        "referee over wide windows); tracker metrics are then not meaningful",
    )
    ap.add_argument(
        "--also-novis",
        action="store_true",
        help="with --gt-frames-only, also run the detector on the human not_visible / "
        "out_of_play frames in the span (dumped, not scored): selector training needs "
        "'no ball' frames as well as ball frames",
    )
    ap.add_argument("--game-dir", required=True)
    ap.add_argument(
        "--base",
        type=int,
        default=None,
        help="expected base width; inferred from the checkpoint, mismatch = error",
    )
    ap.add_argument(
        "--stride",
        type=int,
        default=4,
        help="eval every Nth source frame (match dumps)",
    )
    ap.add_argument("--radii", type=float, nargs="+", default=[5, 10, 15])
    ap.add_argument("--top-k", type=int, default=24)
    ap.add_argument("--thr", type=float, default=0.1)
    ap.add_argument(
        "--far-size-px", type=float, default=8.0, help="apparent ball < this = far"
    )
    ap.add_argument(
        "--min-distance",
        type=int,
        default=3,
        help="peak NMS radius in band px (bigger = merge nearby peaks)",
    )
    ap.add_argument(
        "--target-width",
        type=int,
        default=None,
        help="isotropic band target width (cross-camera ball-size normalization) — "
        "MUST match the width the checkpoint's store was built with (e.g. a "
        "--normalize store: reolink 5120 / dahua 3900). Default None = native.",
    )
    ap.add_argument(
        "--no-infield-gate",
        action="store_true",
        help="disable in-field candidate gating (default: gate — the reference_model was in-field "
        "filtered, so ungated eval peaks flood the tracker with off-field distractors)",
    )
    ap.add_argument(
        "--infield-margin",
        type=float,
        default=120.0,
        help="in-field gate margin in source px (covers lines/throw-ins/airborne)",
    )
    ap.add_argument(
        "--no-size-gate",
        action="store_true",
        help="disable size-consistency gate (default: gate — reject candidates whose observed blob is "
        "geometrically too big for the perspective-expected ball size at that field location)",
    )
    ap.add_argument(
        "--size-max-ratio",
        type=float,
        default=3.0,
        help="reject a candidate if observed diameter > this * expected ball diameter (a real ball is "
        "never this oversized; a player at a far-field spot is ~5x)",
    )
    ap.add_argument(
        "--size-win", type=int, default=61, help="blob-measure window (band px)"
    )
    ap.add_argument("--tile-w", type=int, default=2560)
    ap.add_argument("--overlap", type=int, default=256)
    ap.add_argument("--no-hwaccel", action="store_true")
    ap.add_argument(
        "--max-frames", type=int, default=6000, help="cap the eval span (frames)"
    )
    ap.add_argument(
        "--span-lo",
        type=int,
        default=None,
        help="only use GT at global frames >= this (target a specific GT cluster)",
    )
    ap.add_argument(
        "--span-hi",
        type=int,
        default=None,
        help="only use GT at global frames <= this",
    )
    ap.add_argument(
        "--dump-cands",
        default=None,
        help="also pickle raw candidates (+observed size) + GT here for cli/sweep_tracker",
    )
    ap.add_argument(
        "--geo-scale",
        type=float,
        default=1.0,
        help="multiply the gray3geo expected-size plane — offline form of the #19 "
        "scale self-check, for certifying size-conditioned arms against a game "
        "whose polygon ruler is off (FAIR-badpoly = 2.54; DECISIONS 07-24 (m))",
    )
    ap.add_argument(
        "--mask-line-margin-balls",
        type=float,
        default=0.0,
        help="widen the detection mask on the near touchline and end lines by this many "
        "ball diameters (EXP-MASK-1); 0 = today's mask",
    )
    ap.add_argument(
        "--mask-clip-far-wedge",
        action="store_true",
        help="extend the end lines under the far-margin lift instead of rotating them (EXP-MASK-1)",
    )
    ap.add_argument(
        "--stabilize",
        action="store_true",
        help="wind-align bands to the first decoded frame before inference; OUR "
        "metrics + the dump score against shift-corrected GT (AutoCam reference "
        "rows keep raw GT — they ran on raw frames). EXP-BALL-57.",
    )
    args = ap.parse_args()
    if (args.ckpt is None) == (args.cands_jsonl is None):
        raise SystemExit("give exactly one of --ckpt / --cands-jsonl")
    if args.ckpt is not None and not args.expect_ckpt_sha:
        # a checkpoint is loaded only from bytes checked against a digest the caller pinned:
        # a bare path load would score whatever file sits there at load time (round-6 review)
        raise SystemExit("--ckpt needs --expect-ckpt-sha <sha256 of the checkpoint>")
    if args.cands_jsonl is not None and args.stabilize:
        raise SystemExit("--stabilize needs the checkpoint path (decoded bands)")

    import cv2
    import torch

    if args.require_cuda and not torch.cuda.is_available():
        # checked before any work: a gate item's GPU step never falls back to hours on the CPU
        raise SystemExit(
            "PRECONDITION FAILED: --require-cuda and no CUDA device is visible"
        )

    from training.data_prep.heatmap_dataset import (
        _dewarp_mask_gray,
        _native_iso_warp,
    )
    from training.data_prep.warped_dataset import (
        resolve_video_rotation,
    )
    from training.world_model.eval import extract_peaks
    from training.world_model.geometry import build_field_geometry
    from training.world_model.reranker import track_ball
    from training.world_model.tbd import Candidate
    from video_grouper.inference.iso_warp import BandStabilizer, detection_mask_polygon

    vdir = Path(args.game_dir)
    gj = json.loads((vdir / "game.json").read_text(encoding="utf-8", errors="ignore"))
    poly = gj["field_polygon"]
    geom = build_field_geometry(np.asarray(poly, float))
    if not geom.valid:
        raise SystemExit(
            "held-out game geometry is neutral — need a valid homography for meters"
        )
    offs = dd.seg_offsets(gj["segments"])
    # src=human: ball_labels.jsonl also holds model-sourced rows (e.g. 82 on Spencerport
    # 05.31), which are not ground truth
    # the exclusion list (DECISIONS 2026-12-05 (g)) applies to truth too; recorded in --json-out
    excl = dd.TargetExclusions()
    balls, novis = dd.load_human_labels(
        vdir / "ball_labels.jsonl",
        offs,
        src="human",
        exclusions=excl,
        game_id=gj["game_id"],
    )
    # truth follows the targets' rule: nothing on a listed frame counts (DECISIONS 2026-12-05
    # (g) correction; tile_policy_sim does the same)
    balls = excl.drop_final_labels(gj["game_id"], offs, balls)
    novis = {f for f in novis if f not in excl.listed_frames(offs)}
    vps = (
        dd.load_viewport(vdir / "autocam_viewport.jsonl", offs)
        if (vdir / "autocam_viewport.jsonl").exists()
        else {}
    )
    if not balls:
        raise SystemExit("no human GT (ball_labels.jsonl) in the held-out game")
    if args.span_lo is not None or args.span_hi is not None:
        slo = args.span_lo if args.span_lo is not None else -(10**12)
        shi = args.span_hi if args.span_hi is not None else 10**12
        balls = {f: xy for f, xy in balls.items() if slo <= f <= shi}
        if not balls:
            raise SystemExit("no GT in the requested --span-lo/--span-hi window")
    from training.data_prep.segment_decode import game_recording  # noqa: PLC0415

    # this game's own recording (game.json's combined_video refused outside its folder): the
    # pickles it feeds are stamped with this game's id
    video = str(game_recording(vdir, gj, f"{vdir / 'game.json'} combined_video"))

    # eval span = around the GT (contiguous, capped) so the tracker has continuity
    total_gt = len(balls)
    lo, hi = min(balls), max(balls)
    if hi - lo > args.max_frames:
        # An EXPLICIT span states operator intent — silently re-truncating it to
        # the first max_frames re-creates the first-window trap one layer down
        # (the "SPC-FULL" 0..1e9 dumps scored exactly the SPC-134 window; the
        # coverage guard only warned, and chains don't read warnings).
        if args.span_lo is not None or args.span_hi is not None:
            raise SystemExit(
                f"--span-lo/--span-hi selects GT spanning {hi - lo} frames but "
                f"--max-frames is {args.max_frames}; raise --max-frames to cover "
                "the requested span (refusing to silently truncate an explicit span)"
            )
        hi = lo + args.max_frames
        balls = {f: xy for f, xy in balls.items() if lo <= f <= hi}
    # INSTRUMENT GUARD (EXP-BALL-71): a span that keeps a small fraction of the
    # game's label pool is a broken instrument, not a smaller one — Iron ran a
    # month at 88/576 GT and Fairport anchored on 4/208 before this existed.
    if len(balls) < 0.5 * total_gt:
        print(
            f"WARNING [instrument]: eval span keeps {len(balls)}/{total_gt} GT "
            f"({len(balls) / total_gt:.0%}) of this game's label pool — state an "
            "explicit --span-lo/--span-hi (densest window) or justify the subset. "
            "See EXP-BALL-71.",
            flush=True,
        )
    eval_frames = list(range(lo - 2 if lo >= 2 else 0, hi + 1, args.stride))
    if args.gt_frames_only:
        # detector-tier instrument (the referee's ceiling/argmax): exactly the GT frames, so a
        # costly detector covers a wide window; tracker rows below are NOT meaningful here
        play = None
        if args.also_novis and (args.span_lo is not None or args.span_hi is not None):
            # the selector dumps: verdicts only in the person-set halves (refuses a game whose
            # halves are not human-set or do not both resolve)
            from training.cli.clean_label_proposals import (
                in_play_ranges,  # noqa: PLC0415
            )

            play = in_play_ranges(gj, 0.0)
        eval_frames = gt_eval_frames(
            balls, novis, lo, hi, args.span_lo, args.span_hi, args.also_novis, play
        )
    print(
        f"{gj['game_id']}: {len(balls)} GT balls in span {lo}..{hi}, "
        f"{len(eval_frames)} eval frames (stride {args.stride})",
        flush=True,
    )

    import time

    t_det = time.time()
    ckpt_held_out = None
    if args.cands_jsonl is not None:
        # candidates from a jsonl: certified through their producer record, else None
        jsonl_blob = Path(
            args.cands_jsonl
        ).read_bytes()  # one read: certified and parsed
        ckpt_held_out = cands_jsonl_held_out(
            args.cands_jsonl, gj["game_id"], jsonl_blob
        )
        frames_cands, stab, shifts, warp = _load_cands_jsonl(
            args, offs, eval_frames, geom, Candidate, jsonl_blob
        )
    else:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        # prelude + net (raw frames in, logits out); geometry inferred from the ckpt,
        # encoding from its metadata — an explicit --base mismatch is a hard error.
        model, _meta = load_checked_checkpoint(
            args.ckpt, args.expect_ckpt_sha, base=args.base, device=dev
        )
        ckpt_held_out = _meta.get("held_out_games_sha256")

        vrot = resolve_video_rotation(video, gj.get("video_rotation"))
        from training.data_prep.segment_decode import iter_frames_from_segments

        game_dir = Path(
            vdir
        )  # the segments are this game's own (never the video's parent)
        segments = gj["segments"]
        want = set(eval_frames)
        # Stream the 3-frame band ({f-2,f-1,f}) for each eval frame from the RAW per-segment clips instead
        # of decoding the whole combined video (which scored ~1500 stride-frames by grinding all ~13k
        # frames). Frame-exact, corruption-isolated, memory-light (one frame at a time).
        band_globals: set[int] = set()
        for f in want:
            band_globals.update((max(0, f - 2), max(0, f - 1), f))

        frames_cands: dict[int, list] = {}
        band_gray: dict[int, np.ndarray] = {}
        warp = None
        mask = None
        geo_plane = None  # gray3geo: per-game geometry plane (band px expected size)
        stab = BandStabilizer() if args.stabilize else None
        shifts: dict[int, tuple[float, float]] = {}
        for f, img in iter_frames_from_segments(
            game_dir,
            segments,
            band_globals,
            vrot,
            hwaccel=not args.no_hwaccel,
            strict=True,
        ):
            if warp is None:
                sh, sw = img.shape[:2]
                far_poly = detection_mask_polygon(
                    poly, 400.0, args.mask_line_margin_balls, args.mask_clip_far_wedge
                )
                warp = _native_iso_warp(far_poly, sw, sh, args.target_width)
                mpoly = warp.points(far_poly).astype(np.int32)
                mask = np.zeros(warp.shape, np.uint8)
                cv2.fillPoly(mask, [mpoly], 255)
                if _meta["encoding"] == "gray3geo":
                    from video_grouper.inference.ball_detector import band_geo_plane

                    geo_plane = band_geo_plane(np.asarray(poly, float), warp)
                    if args.geo_scale != 1.0:
                        geo_plane = np.clip(geo_plane * args.geo_scale, 0.0, 1.0)
            band_gray[f] = _dewarp_mask_gray(img, warp, mask, stab)
            if stab is not None:
                shifts[f] = stab.last
            if f in want:
                g0 = band_gray[f]
                g1 = band_gray.get(f - 1, g0)
                g2 = band_gray.get(f - 2, g1)
                stack = np.stack((g2, g1, g0), 0).astype(np.float32) / 255.0
                if geo_plane is not None:
                    stack = np.concatenate([stack, geo_plane[None]], axis=0)
                hm = infer_band(model, dev, stack, args.tile_w, args.overlap)
                cands = []
                for hx, hy, sc in extract_peaks(
                    hm,
                    top_k=args.top_k,
                    threshold=args.thr,
                    min_distance=args.min_distance,
                ):
                    sx = hx / warp.scale
                    sy = hy / warp.scale_y + warp.y_top
                    if not args.no_infield_gate and not bool(
                        geom.is_in_support(
                            np.asarray([(sx, sy)], float), margin_px=args.infield_margin
                        )[0]
                    ):
                        continue
                    observed = (
                        _blob_diam(g0, int(hx), int(hy), args.size_win)
                        / max(warp.diameter_scale, 1e-6)
                    )  # observed apparent diameter, source px (for the size gate + the dump)
                    if not args.no_size_gate:
                        expected = float(
                            geom.expected_ball_diameter_px(
                                np.asarray([(sx, sy)], float)
                            )[0]
                        )
                        if expected > 0 and observed > args.size_max_ratio * expected:
                            continue  # too big for its field location — a player/structure, not the ball
                    cands.append(Candidate(x=sx, y=sy, score=sc, size_px=observed))
                frames_cands[f] = cands
            for k in [k for k in band_gray if k < f - 2]:
                del band_gray[k]
        print(f"ran detector on {len(frames_cands)} frames", flush=True)
    det_s = time.time() - t_det

    # existing tracker over OUR detector's candidates. frame_gaps[t] = gap INTO t (backward diff).
    ef = sorted(frames_cands)
    gaps = [args.stride] + [ef[i] - ef[i - 1] for i in range(1, len(ef))]
    track = track_ball([frames_cands[f] for f in ef], geom, frame_gaps=gaps)
    fidx = {f: i for i, f in enumerate(ef)}

    def _reg_gt(g, gt):
        """GT (raw-frame source px) -> anchor-registered coords via the nearest
        decoded eval frame's wind shift (wind moves slowly vs the stride)."""
        if stab is None or warp is None or not ef:
            return (float(gt[0]), float(gt[1]))
        nf = min(ef, key=lambda f: abs(f - g))
        sdx, sdy = shifts.get(nf, (0.0, 0.0))
        return (float(gt[0]) - sdx / warp.scale, float(gt[1]) - sdy / warp.scale_y)

    if args.dump_cands:
        # Cache raw candidates (+ observed size) + GT so cli/sweep_tracker can replay track_ball
        # under many configs in seconds — decode is the 40-min cost; tracking is milliseconds.
        import pickle

        dump = {
            "polygon": poly,
            "ef": ef,
            "gaps": gaps,
            "cands": {
                f: [(c.x, c.y, c.score, c.size_px) for c in frames_cands[f]] for f in ef
            },
            # stabilized runs: candidates are anchor-registered, so ship GT in the
            # same space — sweep_tracker replays unchanged either way
            "balls": {g: _reg_gt(g, gt) for g, gt in balls.items()}
            if stab is not None
            else balls,
            "far_size_px": args.far_size_px,
            "stride": args.stride,
            # the truth above went through this exclusion list; consumers check it
            # (dd.dump_truth)
            "game_id": gj["game_id"],
            "excluded_targets": excl.summary(),
            # the producing checkpoint's held-out record (build_selector_labels checks it)
            "ckpt_held_out_games_sha256": ckpt_held_out,
        }
        if stab is not None:
            dump["stabilize"] = True
        with open(args.dump_cands, "wb") as fh:
            pickle.dump(dump, fh)
        print(
            f"dumped {sum(len(v) for v in dump['cands'].values())} candidates / "
            f"{len(ef)} frames -> {args.dump_cands}",
            flush=True,
        )

    # Reference: AutoCam's OWN detections through OUR tracker (same frames/gaps). This isolates
    # detection from selection: if it beats OUR-detector->tracker on far, our detector is the gap;
    # if it also loses on far, selection (the tracker) is the gap, not the detector.
    ac_track = {}
    ac_path = vdir / "autocam_detections.jsonl"
    if ac_path.exists():
        ac_dets = dd.load_detections(ac_path, offs)
        ac_cands = [
            [Candidate(x=x, y=y, score=cf) for (x, y, cf) in ac_dets.get(f, [])]
            for f in ef
        ]
        ac_track = track_ball(ac_cands, geom, frame_gaps=gaps)

    # Per-ball rows: (apparent_size_px, our_err, autocam_viewport_err|None, our_candidate_ceiling|None).
    # The goal is a head-to-head: match AutoCam on near+medium, beat it on far. That only reads cleanly
    # if BOTH our track AND AutoCam's viewport are split by the SAME size gate — so score them together
    # per ball and split afterward, rather than reporting AutoCam as a single blended number.
    rows = []
    for g, gt in balls.items():
        near = min(ef, key=lambda f: abs(f - g)) if ef else None
        if near is None or abs(near - g) > args.stride or fidx[near] not in track:
            continue
        # OUR metrics score in the (possibly) anchor-registered space the detector
        # ran in; the AutoCam references ran on raw frames and keep raw GT.
        gw = geom.image_to_world(np.asarray([_reg_gt(g, gt)], float))[0]
        gw_raw = geom.image_to_world(np.asarray([gt], float))[0]
        tw = geom.image_to_world(np.asarray([track[fidx[near]]], float))[0]
        our = float(np.linalg.norm(tw - gw))
        size = float(geom.expected_ball_diameter_px(np.asarray(gt))[0])
        vpe = None
        if g in vps:
            vw = geom.image_to_world(np.asarray([vps[g]], float))[0]
            vpe = float(np.linalg.norm(vw - gw_raw))
        cands = frames_cands.get(near, [])
        ce = (
            min(
                float(
                    np.linalg.norm(
                        geom.image_to_world(np.asarray([(c.x, c.y)], float))[0] - gw
                    )
                )
                for c in cands
            )
            if cands
            else None
        )
        ace = None
        if fidx[near] in ac_track:
            aw = geom.image_to_world(np.asarray([ac_track[fidx[near]]], float))[0]
            ace = float(np.linalg.norm(aw - gw_raw))
        top = max(cands, key=lambda c: c.score) if cands else None
        am = (
            float(
                np.linalg.norm(
                    geom.image_to_world(np.asarray([(top.x, top.y)], float))[0] - gw
                )
            )
            if top is not None
            else 1e9  # no candidate = argmax miss
        )
        rows.append((size, our, vpe, ce, ace, am))

    def _col(rws, i):
        return [r[i] for r in rws if r[i] is not None]

    far_rows = [r for r in rows if r[0] < args.far_size_px]
    near_rows = [r for r in rows if r[0] >= args.far_size_px]
    print(
        f"\n=== HELD-OUT EVAL: {gj['game_id']} "
        f"(n={len(rows)} GT balls; far = apparent <{args.far_size_px}px) ==="
    )
    print("  goal: OUR ~= AutoCam on NEAR+MED, and OUR beats AutoCam on FAR\n")

    def _band(title, rws):
        if not rws:
            return
        print(f"  [{title}]  n={len(rws)}")
        print(f"    OUR detector -> tracker : {_hits(_col(rws, 1), args.radii)}")
        if any(r[2] is not None for r in rws):
            print(f"    AutoCam viewport        : {_hits(_col(rws, 2), args.radii)}")
        if any(r[4] is not None for r in rws):
            print(f"    AutoCam dets -> OUR trk : {_hits(_col(rws, 4), args.radii)}")
        if any(r[3] is not None for r in rws):
            print(f"    OUR candidate ceiling   : {_hits(_col(rws, 3), args.radii)}")
        print(f"    OUR top-1 (argmax)      : {_hits(_col(rws, 5), args.radii)}")

    _band("ALL", rows)
    _band("NEAR+MED", near_rows)
    _band("FAR", far_rows)
    n_frames = len(frames_cands)
    print(
        f"\n  tracked GT {len(rows)}/{len(balls)} (coverage); detector stage "
        f"{det_s:.0f}s over {n_frames} frames",
        flush=True,
    )
    if args.json_out:
        summary = {
            "game_id": gj["game_id"],
            "source": args.ckpt or args.cands_jsonl,
            "span": [lo, hi],
            "stride": args.stride,
            "gt_in_span": len(balls),
            "gt_tracked": len(rows),
            "gt_frames_only": bool(args.gt_frames_only),
            "det_seconds": round(det_s, 1),
            "det_frames": n_frames,
            "excluded_targets": excl.summary(),
        }
        for title, rws in (("all", rows), ("near_med", near_rows), ("far", far_rows)):
            summary[title] = {
                "tracker": _hits(_col(rws, 1), args.radii),
                "ceiling": _hits(_col(rws, 3), args.radii),
                "argmax": _hits(_col(rws, 5), args.radii),
            }
        Path(args.json_out).write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
