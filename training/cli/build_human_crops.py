r"""Emit detector-training crops from HUMAN far-label labels and append them to a crop store.

The far-label tool (``cli/build_far_label_queue`` + ``far-label.html``) produces a person's
verdicts on the frames the reference tool struggles with. This turns those verdicts into training
crops (``plan_crops``). No crop is ever centred on a model's hint (``hint_x``/``hint_y``):

  * ``ball`` with a point -> POSITIVE crop centred on the person's point.
  * ``not_visible``       -> NEGATIVE crop, only when the person marked ``not_visible`` on all
                             three frames of the crop (f-2, f-1, f): centred on the person's point
                             if given, otherwise on a random point inside the field polygon.
  * ``none``, ``obscured``, ``out_of_play`` and a ``ball`` without a point make no crop; they are
    counted per action in the round's record (DECISIONS 2026-12-05 (g)).

A set adds all of its crops or none: its frames are decoded strictly, its crops are written
under temporary names and renamed only when every planned crop exists, and a set already in the
store is never written again. A set that adds nothing is named in the round's ``sets_skipped``.
The three gate games are held out by their canonical game IDs (``detr_arms.GATE_GAMES``).

Held-out games MUST be excluded (``--exclude`` regex) so the eval isn't leaked. Decodes each set's
clip from its manifest (self-contained coord system) and writes crops in the ``HeatmapCropDataset``
format ({file, x, y|null, split}) so the existing trainer consumes them unchanged.

    python -m training.cli.build_human_crops --out <crop store dir> --far-label-dir <far-label dir>
"""

from __future__ import annotations

import argparse
import json
import os
import re
import zlib
from pathlib import Path

import numpy as np

# a set whose clip is smaller is a stub or non-game footage (house/camera tests), never trained on
MIN_CLIP_BYTES = 200 * 1024 * 1024

# Only verdicts that assert "no game ball in this crop" make a negative: ``not_visible`` (no game
# ball visible in the frame). ``none`` leaves the ball unjudged (only decoys marked);
# ``obscured`` marks a HIDDEN ball, present at its point; ``out_of_play`` allows a ball on the
# field during a stoppage. None of these is a verified negative (DECISIONS 2026-12-05 (g)).
NEGATIVE_ACTIONS = ("not_visible",)


def point_in_polygon(x: float, y: float, p) -> bool:
    """Even-odd rule: is ``(x, y)`` inside the polygon ``p`` (N x 2)?"""
    inside = False
    n = len(p)
    for i in range(n):
        (x1, y1), (x2, y2) = p[i], p[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def random_point_in_polygon(poly, rng) -> tuple[float, float]:
    """A uniformly random point inside ``poly`` (source pixels), by rejection sampling."""
    p = np.asarray(poly, float)
    lo, hi = p.min(axis=0), p.max(axis=0)
    for _ in range(10_000):
        x, y = rng.uniform(lo[0], hi[0]), rng.uniform(lo[1], hi[1])
        if point_in_polygon(x, y, p):
            return float(x), float(y)
    raise SystemExit(
        f"no point found inside the field polygon {p.tolist()} (degenerate polygon?)"
    )


def plan_crops(labels, poly, rng) -> tuple[dict[int, tuple[float, float, bool]], dict]:
    """What to emit per labelled frame: ``{frame: (source_x, source_y, is_positive)}``, and the
    count of verdicts skipped per action. A crop is centred ONLY on a person's point or on a
    random point inside the field polygon: never on a hint (a model's position). A positive is
    a ``ball`` verdict with the person's point; a negative is a ``NEGATIVE_ACTIONS`` verdict,
    at the person's point if they gave one, else at a random in-field point. A crop stacks
    frames f-2, f-1 and f, so a negative needs a ``NEGATIVE_ACTIONS`` verdict on all three: a
    ball visible in an earlier frame would otherwise be inside a "no ball" input."""
    want: dict[int, tuple[float, float, bool]] = {}
    skipped: dict[str, int] = {}
    novis = {int(r["frame_idx"]) for r in labels if r.get("action") in NEGATIVE_ACTIONS}
    for r in labels:
        fi = int(r["frame_idx"])
        a = r.get("action")
        has_pt = r.get("x") is not None and r.get("y") is not None
        if a == "ball" and has_pt:
            want[fi] = (float(r["x"]), float(r["y"]), True)
        elif a in NEGATIVE_ACTIONS and not {fi - 1, fi - 2} <= novis:
            key = f"{a} without the two frames before it"
            skipped[key] = skipped.get(key, 0) + 1
        elif a in NEGATIVE_ACTIONS:
            cx, cy = (
                (float(r["x"]), float(r["y"]))
                if has_pt
                else random_point_in_polygon(poly, rng)
            )
            want[fi] = (cx, cy, False)
        else:
            key = f"{a}" if a != "ball" else "ball without a point"
            skipped[key] = skipped.get(key, 0) + 1
    return want, skipped


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--far-label-dir", default="D:/training_data/far_label")
    ap.add_argument(
        "--out", required=True, help="crop store to augment (crops/ + index.json)"
    )
    ap.add_argument(
        "--exclude",
        default=r"spc|0615|irondequoit|Spencerport|2026\.05\.31|2026\.06\.15",
        help="regex of far-label set names to SKIP, in addition to the gate games (always held "
        "out by game ID)",
    )
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--far-margin", type=float, default=400.0)
    ap.add_argument("--no-hwaccel", action="store_true")
    ap.add_argument(
        "--stabilize",
        action="store_true",
        help="wind-align bands to each set's first decoded frame; label coords "
        "corrected by the per-frame shift (EXP-BALL-57)",
    )
    args = ap.parse_args()

    import cv2

    from training.cli.detr_arms import GATE_GAMES
    from training.data_prep.heatmap_dataset import (
        _dewarp_mask_gray,
        _far_margin_polygon,
        _native_iso_warp,
    )
    from training.data_prep.segment_decode import (
        iter_frames_from_segments,
        segment_frame_counts,
    )
    from training.data_prep.warped_dataset import resolve_video_rotation
    from video_grouper.inference.iso_warp import BandStabilizer

    out = Path(args.out)
    crops = out / "crops"
    crops.mkdir(parents=True, exist_ok=True)
    # index.json is {"summary": {...}, "items": [...]}; keep the summary, append to items.
    idx_obj = json.loads((out / "index.json").read_text())
    from training.data_prep import reference_label_dataset as dd

    # the store as it stands must pass the trainer's check: an append never certifies an
    # earlier item that changed since its round recorded it
    dd.require_store_exclusions(idx_obj, f"store {out} (before human crops)")
    items = idx_obj["items"]
    in_store = {it.get("file") for it in items}
    if not (out / "index.orig_prehuman.json").exists():
        (out / "index.orig_prehuman.json").write_text(json.dumps(idx_obj))

    # the exclusion list applies to these clicks too (they bypass load_human_labels);
    # its record is appended to the index and checked by the trainer (DECISIONS 2026-12-05 (g))
    targets = dd.TargetExclusions()
    excl = re.compile(args.exclude)
    half = args.crop // 2
    fld = Path(args.far_label_dir)
    totals = {"pos": 0, "neg": 0}
    skipped_actions: dict[str, int] = {}
    sets_skipped: dict[str, str] = {}  # recorded in the round, never only logged
    for sd in sorted(fld.iterdir()):
        if not sd.is_dir() or excl.search(sd.name):
            continue
        man, lab = sd / "manifest.json", sd / "labels.json"
        if not (man.exists() and lab.exists()):
            continue
        m = json.loads(man.read_text())
        labels = [r for r in json.loads(lab.read_text()) if r.get("source") == "human"]
        if not labels:
            continue
        clip = m["clip"]
        clip_p = Path(clip)
        if not clip_p.exists():
            sets_skipped[sd.name] = f"clip missing: {clip}"
            print(f"  SKIP {sd.name}: clip missing", flush=True)
            continue
        # Never train on stubs: house/camera-test recordings are tiny (~50MB) vs real game
        # clips (0.7GB+ per segment). Directory clips are raw .dav recordings, not decodable here.
        if clip_p.is_dir():
            sets_skipped[sd.name] = f"clip is a directory (raw recording): {clip}"
            print(
                f"  SKIP {sd.name}: clip is a directory (raw recording): {clip}",
                flush=True,
            )
            continue
        if clip_p.stat().st_size < MIN_CLIP_BYTES:
            mb = clip_p.stat().st_size // (1024 * 1024)
            sets_skipped[sd.name] = f"clip {mb}MB < 200MB (stub or non-game footage)"
            print(
                f"  SKIP {sd.name}: clip {mb}MB < 200MB — stub/non-game footage: {clip}",
                flush=True,
            )
            continue
        # every set that contributes crops: its game from inside its files, its clicks checked
        # against the exclusion list (unresolvable game = hard fail)
        set_name, game_id = targets.set_identity(sd, m)
        if (
            game_id in GATE_GAMES
        ):  # held out by its canonical ID, whatever the set is named
            sets_skipped[sd.name] = f"gate game {game_id} (held out)"
            continue
        labels = targets.filter_set_clicks(set_name, game_id, labels)
        if not labels:
            continue
        poly = m["polygon"]
        # the set's own seed: a rebuild places its random negatives identically
        rng = np.random.default_rng(zlib.crc32(sd.name.encode("utf-8")))
        try:
            want, skipped = plan_crops(labels, poly, rng)
        except SystemExit as e:  # e.g. a degenerate field polygon: the set adds nothing
            sets_skipped[sd.name] = f"{e}"
            print(f"  SKIP {sd.name}: {e}", flush=True)
            continue
        # a frame already in the store is never written again (its indexed file stays as it
        # is); one stored under the other verdict means its label changed: refused, rebuild
        stem = f"human_{sd.name}_f"
        stored = {
            int(fn[len(stem) : len(stem) + 6]): fn
            for fn in in_store
            if fn and fn.startswith(stem)
        }
        planned = {
            f: f"{stem}{f:06d}_{'hpos' if p else 'hneg'}.npy"
            for f, (_x, _y, p) in want.items()
        }
        changed = sorted(f for f in planned if f in stored and stored[f] != planned[f])
        if changed:
            raise SystemExit(
                f"{sd.name}: frame(s) {changed[:5]} are in the store under another verdict "
                "(their label changed); rebuild the store"
            )
        want = {f: v for f, v in want.items() if f not in stored}
        planned = {f: planned[f] for f in want}
        if not want:
            if stored:
                sets_skipped[sd.name] = "already in the store"
            else:  # judged, and nothing makes a crop by rule: its verdicts count
                for k, v in skipped.items():
                    skipped_actions[k] = skipped_actions.get(k, 0) + v
            continue

        # Pull the 3-frame band ({f-2, f-1, f}) for each label from the RAW per-segment clips instead
        # of the re-encoded/VFR/corruption-prone combined video. A "combined.mp4" set uses global
        # frame indices (mapped via game.json segments); a single-clip set's frame_idx is local to
        # that one clip. Corruption-isolated per segment; a missing frame just drops that one label.
        clip_p2 = Path(clip)
        game_dir = clip_p2.parent
        gjp = game_dir / "game.json"
        if clip_p2.name == "combined.mp4" and gjp.exists():
            segments = json.loads(gjp.read_text())["segments"]
        else:
            seg = {"seg": clip_p2.stem, "global_offset": 0}
            n_frames = segment_frame_counts(game_dir, [seg]).get(clip_p2.stem)
            if n_frames is None:
                sets_skipped[sd.name] = f"clip {clip} unreadable"
                continue
            segments = [{**seg, "frames": n_frames}]
        vrot = resolve_video_rotation(clip, m.get("video_rotation"))
        band_globals: set[int] = set()
        for f in want:
            band_globals.update((max(0, f - 2), max(0, f - 1), f))
        # STREAM the band frames (ascending): warp each as it arrives, emit a label's
        # crop once its window [f-2, f] is in hand, evict older band frames. Never
        # holds the full-res frame set (a dense far-label set OOMs the 16 GB box).
        far_poly = _far_margin_polygon(poly, args.far_margin)
        warp = mask = None
        bh = bw = 0
        band_gray: dict[int, np.ndarray] = {}
        stab = BandStabilizer() if args.stabilize else None
        n = 0
        set_items: list[dict] = []
        set_totals = {"pos": 0, "neg": 0}
        outside = 0  # positives whose point falls outside the crop window
        part = f".part{os.getpid()}"
        try:
            # strict: a frame that is not decoded fails the whole set, never shortens it
            for f, img in iter_frames_from_segments(
                game_dir,
                segments,
                band_globals,
                vrot,
                hwaccel=not args.no_hwaccel,
                strict=True,
            ):
                if warp is None:
                    sh_, sw_ = img.shape[:2]
                    warp = _native_iso_warp(far_poly, sw_, sh_, None)
                    bh, bw = warp.shape
                    mpoly = warp.points(far_poly).astype(np.int32)
                    mask = np.zeros((bh, bw), np.uint8)
                    cv2.fillPoly(mask, [mpoly], 255)
                band_gray[f] = _dewarp_mask_gray(img, warp, mask, stab)
                if f in want:
                    sx, sy, is_pos = want[f]
                    bx, by = warp.points([(sx, sy)])[0]
                    if stab is not None:
                        bx, by = bx - stab.last[0], by - stab.last[1]
                    x0 = int(np.clip(round(bx) - half, 0, max(0, bw - args.crop)))
                    y0 = int(np.clip(round(by) - half, 0, max(0, bh - args.crop)))
                    lx, ly = bx - x0, by - y0
                    if is_pos and not (0 <= lx < args.crop and 0 <= ly < args.crop):
                        outside += 1
                        continue
                    g0 = band_gray[f]
                    g1 = band_gray.get(f - 1, g0)
                    g2 = band_gray.get(f - 2, g1)
                    stack = np.zeros((3, args.crop, args.crop), np.uint8)
                    for i, gr in enumerate((g2, g1, g0)):
                        patch = gr[y0 : y0 + args.crop, x0 : x0 + args.crop]
                        stack[i, : patch.shape[0], : patch.shape[1]] = patch
                    fn = planned[f]
                    # a temporary name until the whole set exists (never an indexed file)
                    np.save(crops / (fn[:-4] + part + ".npy"), stack)
                    set_items.append(
                        {
                            "file": fn,
                            "x": round(float(lx), 1) if is_pos else None,
                            "y": round(float(ly), 1) if is_pos else None,
                            "split": "train",
                        }
                    )
                    n += 1
                    set_totals["pos" if is_pos else "neg"] += 1
                for _k in [k for k in band_gray if k < f - 2]:
                    del band_gray[_k]
            if n + outside != len(want):
                raise RuntimeError(
                    f"{len(want) - n - outside} planned crop(s) not made"
                )
        except Exception as e:  # noqa: BLE001
            # the whole set or none of it: only its temporary files exist, and they go
            for it in set_items:
                (crops / (it["file"][:-4] + part + ".npy")).unlink(missing_ok=True)
            sets_skipped[sd.name] = f"extract error: {e!r}"
            print(f"  SKIP {sd.name} (all of it): extract error: {e!r}", flush=True)
            continue
        for it in set_items:
            os.replace(crops / (it["file"][:-4] + part + ".npy"), crops / it["file"])
        items.extend(set_items)
        in_store.update(it["file"] for it in set_items)
        for k in totals:
            totals[k] += set_totals[k]
        if outside:
            skipped["ball outside its crop"] = outside
        # verdicts that made no crop, counted once, for the set whose crops are committed
        for k, v in skipped.items():
            skipped_actions[k] = skipped_actions.get(k, 0) + v
        print(f"  {sd.name}: +{n} crops (raw-segment)", flush=True)

    from training.data_prep.store_versions import freeze_index

    v0, s0 = freeze_index(out)
    idx_obj["items"] = items
    idx_obj.setdefault("summary", {})
    idx_obj["summary"]["samples"] = len(items)
    idx_obj["summary"]["human_pos"] = totals["pos"]
    idx_obj["summary"]["human_neg"] = totals["neg"]
    idx_obj["summary"]["human_verdicts_skipped_per_action"] = skipped_actions
    idx_obj.setdefault("human_crops_excluded_targets", []).append(
        {
            **targets.summary(),
            "items_added": totals["pos"] + totals["neg"],
            "lineage": dd.CLEAN,
            "negative_actions": list(NEGATIVE_ACTIONS),
            "negative_needs_frames": [-2, -1, 0],
            "verdicts_skipped_per_action": skipped_actions,
            "sets_skipped": sets_skipped,
            "items_after_sha256": dd.store_items_sha256(items, "human crops"),
        }
    )
    tmp = out / f"index.json.part{os.getpid()}"
    tmp.write_text(json.dumps(idx_obj))
    os.replace(tmp, out / "index.json")
    v1, s1 = freeze_index(out)
    print(f"STORE VERSIONED: pre=v{v0}({s0}) -> post=v{v1}({s1})", flush=True)
    print(
        f"\nHUMAN CROPS appended: +{totals['pos']} positives, +{totals['neg']} negatives "
        f"(store now {len(items)} crops) -> {out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
