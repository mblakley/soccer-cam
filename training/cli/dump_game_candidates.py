"""Full-game candidate dumps: the marathon artifact behind selection-level work.

Runs the (frozen) detector over a game's ACTIVE-PLAY span at ``--stride`` and writes
per-frame candidates in resumable CHUNKS. Consumers: full-game tracker replay
(``replay_fullgame``), camera-path planning (``plan_camera_path``) and selection-level
work at the volume the learned selector requires (EXP-BALL-24 re-open conditions).

The sampled grid is aligned to ``global % stride == 0`` so dumps taken at different
strides (multiples of each other) share frames exactly.

Output layout (``--out`` directory):
  meta.json                     game, ckpt, params, ranges, chunk list
  part_<start>_<end>.pkl        {global: [(x, y, score), ...]} for that span

Chunks that already exist are SKIPPED — kill/resume safe at chunk granularity.

    # RESEARCH_DIR = your research scratch directory
    python -m training.cli.dump_game_candidates \
      --ckpt $RESEARCH_DIR/runs/hm_reolink_hn2/best.pt \
      --game-dir "F:/Heat_2012s/2026.05.27 - vs Chili Vortex (away)" \
      --out G:/ballresearch/selector/fullgame/chili
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from training.data_prep import store_versions as sv


def sample_grid(
    ranges: list[tuple[int, int]], stride: int, total_frames: int
) -> list[int]:
    """Stride-aligned (``g % stride == 0``) frame grid over active-play ranges
    (whole game when no ranges are known)."""
    if not ranges:
        ranges = [(0, total_frames)]
    out: list[int] = []
    for lo, hi in ranges:
        start = ((max(lo, 0) + stride - 1) // stride) * stride
        out.extend(range(start, min(hi, total_frames), stride))
    return sorted(set(out))


def load_fullgame_candidates(fullgame_dir: Path) -> tuple[list[int], dict, dict]:
    """Load a ``dump_game_candidates`` artifact -> (ef, cands, meta). Candidate rows are
    padded to the 4-tuple shape ``(x, y, score, size_px)`` (size unknown -> None).

    Handles BOTH row formats: legacy 3-tuples ``(x, y, score)`` and current
    4-tuples ``(x, y, score, size_px)`` — newer dumps carry the observed blob
    diameter (candidates/2 schema). The 3-only unpack silently skipped
    heat__2026.05.07 in every multi-game eval and aborted the Pittsford
    camera-path plan (2026-07-23) before this fix.
    """
    meta = json.loads((fullgame_dir / "meta.json").read_text(encoding="utf-8"))
    cands: dict[int, list[tuple]] = {}
    for p in sorted(fullgame_dir.glob("part_*.pkl")):
        with open(p, "rb") as fh:
            for g, rows in pickle.load(fh).items():
                cands[int(g)] = [
                    (r[0], r[1], r[2], r[3] if len(r) > 3 else None) for r in rows
                ]
    return sorted(cands), cands, meta


def chunk_spans(grid: list[int], chunk: int) -> list[tuple[int, int, list[int]]]:
    """Split the grid into ``chunk``-sized pieces -> (start, end, frames) tuples."""
    return [
        (part[0], part[-1], part)
        for part in (grid[i : i + chunk] for i in range(0, len(grid), chunk))
        if part
    ]


def require_resumable_out(out: Path, run_id: dict) -> None:
    """Resume into ``out`` only a run of this game, checkpoint and parameters (its meta.json):
    parts another run left there are never skipped as done and recorded as this game's."""
    if not any(out.glob("part_*.pkl")):
        return
    mp = out / "meta.json"
    prev = json.loads(mp.read_text(encoding="utf-8")) if mp.is_file() else {}
    if {k: prev.get(k) for k in run_id} != run_id:
        raise SystemExit(
            f"{out}: holds parts of another run (game, checkpoint or parameters differ, "
            "or no meta.json); use a new --out"
        )


def part_digest(part: Path) -> str:
    import hashlib  # noqa: PLC0415

    return hashlib.sha256(part.read_bytes()).hexdigest()


def require_written_part(part: Path, written: dict) -> str:
    """A part on disk is this run's only if its digest is the one recorded when this run wrote
    it (``meta.json`` ``written``): a part copied in from another game or run, even with the
    right name, is refused, never skipped as done and certified."""
    got = part_digest(part)
    if written.get(part.name) != got:
        raise SystemExit(
            f"{part}: not the bytes this run wrote (recorded "
            f"{written.get(part.name)!r}, found {got}); use a new --out"
        )
    return got


def require_own_parts(out: Path, own: set[str]) -> list[Path]:
    """The parts this run's spans name, refusing any other part in ``out``."""
    parts = sorted(out.glob("part_*.pkl"))
    extra = sorted(p.name for p in parts if p.name not in own)
    if extra:
        raise SystemExit(f"{out}: parts outside this run's spans {extra}; refusing")
    return parts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--game-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--base",
        type=int,
        default=None,
        help="expected base width; inferred from the checkpoint, mismatch = error",
    )
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=1500)
    ap.add_argument("--top-k", type=int, default=24)
    ap.add_argument("--thr", type=float, default=0.1)
    ap.add_argument("--min-distance", type=int, default=3)
    ap.add_argument("--tile-w", type=int, default=2560)
    ap.add_argument(
        "--angular-norm-width",
        type=int,
        default=None,
        help="normalize the warped band to this width (constant px-per-degree "
        "across cameras: a Dahua 4096 px pano at 7680 shows the detector "
        "training-scale balls; coordinates map back through warp.scale)",
    )
    ap.add_argument("--overlap", type=int, default=256)
    ap.add_argument(
        "--boundary-margin",
        type=float,
        default=0.0,
        help="uniform px tolerance around ALL field boundaries (end lines behind "
        "goals + dome above the far line) so out-of-play exits stay detectable "
        "and the OOB/aerial physics can engage. 0 = legacy far-touchline margin only",
    )
    ap.add_argument(
        "--start-g",
        type=int,
        default=None,
        help="limit the dump to global frames >= this",
    )
    ap.add_argument(
        "--end-g", type=int, default=None, help="limit the dump to global frames < this"
    )
    ap.add_argument("--no-hwaccel", action="store_true")
    ap.add_argument(
        "--stabilize",
        action="store_true",
        help="wind-align bands before inference (anchor = each chunk's first "
        "decoded frame); candidate coords are mapped BACK through the per-frame "
        "shift, so the dump contract stays raw-frame source px (EXP-BALL-57)",
    )
    args = ap.parse_args()

    import cv2
    import torch

    from training.cli.eval_detector import infer_band
    from training.data_prep import game_sidecars as dd
    from training.data_prep.heatmap_dataset import (
        _dewarp_mask_gray,
        _far_margin_polygon,
        _native_iso_warp,
    )
    from training.data_prep.segment_decode import iter_frames_from_segments
    from training.data_prep.warped_dataset import resolve_video_rotation
    from training.models.heatmap_net import load_detector_checkpoint
    from training.world_model.eval import extract_peaks
    from video_grouper.inference.ball_detector import blob_diameter
    from video_grouper.inference.iso_warp import BandStabilizer, expand_polygon

    gd = Path(args.game_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    gj_bytes = (gd / "game.json").read_bytes()  # one read: hashed and parsed
    gj = json.loads(gj_bytes.decode("utf-8", errors="ignore"))
    if not gj.get("field_polygon"):
        raise SystemExit(f"{gd.name}: no field polygon — cannot dewarp")
    ranges = dd.active_play_ranges(gj["segments"], gj.get("game_state"))
    total = int(gj.get("total_frames") or 0)
    grid = sample_grid(ranges, args.stride, total)
    if args.start_g is not None or args.end_g is not None:
        lo = args.start_g if args.start_g is not None else -(10**12)
        hi = args.end_g if args.end_g is not None else 10**12
        grid = [g for g in grid if lo <= g < hi]  # window for fast per-clip iteration
    spans = chunk_spans(grid, args.chunk)
    print(
        f"{gd.name}: {len(grid)} frames (stride {args.stride}, "
        f"{'active-play' if ranges else 'FULL GAME (no phases)'}), "
        f"{len(spans)} chunks",
        flush=True,
    )

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    # prelude + net (raw frames in, logits out); geometry inferred from the ckpt,
    # encoding from its metadata — an explicit --base mismatch is a hard error.
    import io  # noqa: PLC0415

    # one read: the bytes hashed into the resume identity are the bytes loaded
    ckpt_blob = Path(args.ckpt).read_bytes()
    model, _meta = load_detector_checkpoint(
        io.BytesIO(ckpt_blob), base=args.base, device=dev
    )

    from training.data_prep.segment_decode import (  # noqa: PLC0415
        game_probe_clip,
        open_recording,
    )

    probe_path = game_probe_clip(gd, gj, f"{gd / 'game.json'} recording")
    vrot = resolve_video_rotation(str(probe_path), gj.get("video_rotation"))
    with open_recording(probe_path, gd) as probe:
        vs = probe.streams.video[0]
        sw, sh = vs.codec_context.width, vs.codec_context.height
    far_poly = expand_polygon(
        _far_margin_polygon(gj["field_polygon"], 400.0), args.boundary_margin
    )
    warp = _native_iso_warp(far_poly, sw, sh, args.angular_norm_width)
    bh, bw = warp.shape
    mpoly = warp.points(far_poly).astype(np.int32)
    mask = np.zeros((bh, bw), np.uint8)
    cv2.fillPoly(mask, [mpoly], 255)
    geo_plane = None  # gray3geo: per-game geometry plane (band px expected size)
    if _meta["encoding"] == "gray3geo":
        from video_grouper.inference.ball_detector import (
            band_geo_plane,  # noqa: PLC0415
        )

        geo_plane = band_geo_plane(np.asarray(gj["field_polygon"], float), warp)

    # resuming into --out: only a run of this game, checkpoint and parameters (its meta.json),
    # never parts another run left there; at the end only this run's spans are recorded
    # the checkpoint by its bytes (a file replaced at the same path is another run), and
    # every argument that changes what is dumped
    run_id = {
        "game_id": gj["game_id"],
        "ckpt": str(args.ckpt),
        "ckpt_sha256": __import__("hashlib").sha256(ckpt_blob).hexdigest(),
        # the game as dumped: game.json (offsets, field polygon, phases) by digest, and each
        # segment recording and the probe recording (it sets the warp size) by content, through
        # the store ledger (store_versions.video_identity: full sha256 once, sampled on reuse;
        # round 14). A change between runs refuses the resume, so parts cut under one polygon
        # or recording never mix with another's
        "game_json_sha256": __import__("hashlib").sha256(gj_bytes).hexdigest(),
        "segments": {
            s["seg"]: sv.video_identity(gd / f"{s['seg']}.mp4")["sha256"]
            if (gd / f"{s['seg']}.mp4").is_file()
            else None
            for s in gj["segments"]
        },
        "probe": [probe_path.name, sv.video_identity(probe_path)["sha256"]],
        "params": {
            k: v
            for k, v in sorted(vars(args).items())
            if k not in ("out", "no_hwaccel", "ckpt")
        },
    }
    require_resumable_out(out, run_id)
    own = {f"part_{s:07d}_{e:07d}.pkl" for s, e, _w in spans}
    mp = out / "meta.json"
    written = (
        dict(json.loads(mp.read_text(encoding="utf-8")).get("written") or {})
        if any(out.glob("part_*.pkl"))
        else {}
    )

    def save_progress() -> None:
        # this run's identity and each part's digest as written: a resumed run checks both
        mp.write_text(
            json.dumps({**run_id, "complete": False, "written": written}, indent=2)
        )

    save_progress()
    for start, end, frames_want in spans:
        part = out / f"part_{start:07d}_{end:07d}.pkl"
        if part.exists():
            require_written_part(part, written)
            print(
                f"  chunk {start}-{end}: exists (digest checked), skipping", flush=True
            )
            continue
        need: set[int] = set()
        for g in frames_want:
            need.update(k for k in (g, g - 1, g - 2) if k >= 0)
        warped: dict[int, np.ndarray] = {}
        cands: dict[int, list[tuple[float, float, float]]] = {}
        wanted = set(frames_want)
        stab = BandStabilizer() if args.stabilize else None
        # strict (round 13): a missing or short segment stops the run, never a short part
        for idx, img in iter_frames_from_segments(
            gd,
            gj["segments"],
            sorted(need),
            vrot,
            hwaccel=not args.no_hwaccel,
            strict=True,
        ):
            warped[idx] = _dewarp_mask_gray(img, warp, mask, stab)
            if idx in wanted:
                seq = [warped.get(idx - 2), warped.get(idx - 1), warped.get(idx)]
                seq = [s for s in seq if s is not None]
                grays = seq if len(seq) == 3 else [seq[0]] * (3 - len(seq)) + seq
                stack = np.stack(grays, 0).astype(np.float32) / 255.0
                if geo_plane is not None:
                    stack = np.concatenate([stack, geo_plane[None]], axis=0)
                hm = infer_band(model, dev, stack, args.tile_w, args.overlap)
                peaks = extract_peaks(
                    hm,
                    top_k=args.top_k,
                    threshold=args.thr,
                    min_distance=args.min_distance,
                )
                # aligned-band peak -> raw-band (+ wind shift) -> SOURCE px:
                # the dump contract is positions on the frame as recorded.
                sdx, sdy = stab.last if stab is not None else (0.0, 0.0)
                # 4th element = observed blob diameter, SOURCE px (the
                # eval_detector convention) — fullgame dumps previously carried
                # no sizes, keeping size_cont_w dormant (EXP-BALL-32/47).
                cands[idx] = [
                    (
                        round((float(hx) + sdx) / warp.scale, 1),
                        round((float(hy) + sdy) / warp.scale_y + warp.y_top, 1),
                        round(float(sc), 4),
                        round(
                            blob_diameter(grays[-1], int(hx), int(hy))
                            / max(warp.diameter_scale, 1e-6),
                            1,
                        ),
                    )
                    for (hx, hy, sc) in peaks
                ]
            for _k in [k for k in warped if k < idx - 2]:
                del warped[_k]
        tmp = part.with_suffix(".tmp")
        blob = pickle.dumps(cands)
        with open(tmp, "wb") as fh:
            fh.write(blob)
        import hashlib  # noqa: PLC0415

        # recorded before the part appears: an interrupt between the two leaves a .tmp and a
        # recorded digest (the chunk is redone), never an unrecorded part
        written[part.name] = hashlib.sha256(blob).hexdigest()
        save_progress()
        tmp.rename(part)
        print(f"  chunk {start}-{end}: {len(cands)} frames dumped", flush=True)

    parts = require_own_parts(out, own)
    # meta.json is written before the chunks too (resume identity), then completed here
    meta = {
        "schema": "fullgame_candidates/1",
        # the dump's own game, and each part's digest: a consumer binds parts to this game
        # (build_selector_labels.load_fullgame_candidates)
        "game_id": gj["game_id"],
        # each part's digest as this run wrote it, checked against the bytes on disk now
        "part_sha256": {p.name: require_written_part(p, written) for p in parts},
        "game_dir": str(gd),
        "ckpt": str(args.ckpt),
        "ckpt_sha256": run_id["ckpt_sha256"],
        # the checkpoint's held-out record (build_selector_labels checks it)
        "ckpt_held_out_games_sha256": _meta.get("held_out_games_sha256"),
        "params": run_id["params"],
        # the rest of the resume identity (round 13): a re-run into this --out matches it
        "game_json_sha256": run_id["game_json_sha256"],
        "segments": run_id["segments"],
        "probe": run_id["probe"],
        "written": written,
        "ranges": ranges,
        "n_frames": len(grid),
        "parts": sorted(p.name for p in out.glob("part_*.pkl")),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"{gd.name}: DONE ({len(meta['parts'])} parts)", flush=True)


if __name__ == "__main__":
    main()
