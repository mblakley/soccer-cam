r"""Detector-training crops from HUMAN far-label verdicts, added while a crop store is built.

The far-label tool (``cli/build_far_label_queue`` + ``far-label.html``) produces a person's
verdicts on the frames the reference tool struggles with. This turns those verdicts into training
crops (``plan_crops``). No crop is ever centred on a model's hint (``hint_x``/``hint_y``):

  * ``ball`` with a point -> POSITIVE crop centred on the person's point.
  * ``not_visible``       -> NEGATIVE crop, only when the person marked ``not_visible`` on all
                             three frames of the crop (f-2, f-1, f): centred on the person's point
                             if given, otherwise on a random point inside the field polygon.
  * ``none``, ``obscured``, ``out_of_play`` and a ``ball`` without a point make no crop; they are
    counted per action in the round's record (DECISIONS 2026-12-05 (g)).

No store is ever appended to (DECISIONS 2026-12-05 (g), round 8): ``add_human_crops`` runs on a
store being built, from the whole of the current verdicts, and the build publishes it as a new
directory. A set adds all of its crops or none: its frames are decoded strictly, its crops are
written under temporary names and renamed only when every planned crop exists. A set that adds
nothing is named in the round's ``sets_skipped``. The three gate games are held out by their
canonical game IDs (``reference_label_dataset.HELD_OUT_GAMES``), never by name.

    python -m training.train_v4_heatmap --out <new store> --human-crops-from <far-label dir> ...
"""

from __future__ import annotations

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


# held-out games go by canonical ID (dd.HELD_OUT_GAMES); this only narrows a build by set
# name, and holds nothing out
DEFAULT_EXCLUDE = None


def main() -> None:
    raise SystemExit(
        "build_human_crops no longer appends to a store (DECISIONS 2026-12-05 (g), round 8): "
        "human crops are added while a store is built, into a new directory: "
        "train_v4_heatmap --out <new store> --human-crops-from <far-label dir>"
    )


def add_human_crops(
    store,
    far_label_dir,
    *,
    crop: int = 256,
    far_margin: float = 400.0,
    exclude: str | None = DEFAULT_EXCLUDE,
    hwaccel: bool = True,
    stabilize: bool = False,
    blobs=None,
) -> dict:
    """Add every far-label set's human crops to ``store``, a store being BUILT (its staging
    directory, never a published one): the whole of the current verdicts, once. ``exclude``:
    a regex of set names to skip, beside the gate games (always held out by game ID).
    ``stabilize``: wind-align bands to each set's first decoded frame (EXP-BALL-57). Returns
    the round record written into the index."""
    import cv2

    from training.data_prep import reference_label_dataset as dd
    from training.data_prep import store_versions as sv
    from training.data_prep.heatmap_dataset import (
        _dewarp_mask_gray,
        _far_margin_polygon,
        _native_iso_warp,
    )
    from training.data_prep.segment_decode import (
        decode_rotation,
        iter_frames_from_segments,
        own_clip_segment,
    )
    from video_grouper.inference.iso_warp import BandStabilizer

    out = Path(store)
    if (out / sv.STORE_RECORD).exists():
        raise SystemExit(
            f"{out}: a published store is never changed; human crops are added while a store "
            "is built"
        )
    crops = out / "crops"
    crops.mkdir(parents=True, exist_ok=True)
    idx_obj = json.loads((out / "index.json").read_text())
    dd.require_store_exclusions(idx_obj, f"store {out} (before human crops)")
    items = idx_obj["items"]
    if idx_obj.get("human_crops_excluded_targets") or any(
        str(it.get("file", "")).startswith("human_") for it in items
    ):
        raise SystemExit(
            f"{out}: already holds human crops; they are added once, by the build"
        )

    # the exclusion list applies to these clicks too (they bypass load_human_labels);
    # its record goes into the index and is checked by the trainer (DECISIONS 2026-12-05 (g))
    targets = dd.TargetExclusions()
    excl = re.compile(exclude) if exclude else None
    half = crop // 2
    fld = Path(far_label_dir)
    totals = {"pos": 0, "neg": 0}
    skipped_actions: dict[str, int] = {}
    sets_skipped: dict[str, str] = {}  # recorded in the round, never only logged
    # a set that should have added crops and could not: the build refuses to publish
    sets_failed: dict[str, str] = {}
    sets_used: list[str] = []  # the sets whose crops were committed: the build's inputs
    skipped_per_set: dict[str, dict] = {}  # per set, its verdicts that made no crop
    pinned = dd.identity_less_sets()
    from training.data_prep import store_versions as sv  # noqa: PLC0415

    # a store build's sealed ReadOnce: every manifest, labels.json and game.json parsed here
    # is the bytes it hashed before the build
    read = sv.reader(blobs)
    for sd in sorted(fld.iterdir()):
        man, lab = sd / "manifest.json", sd / "labels.json"
        if not sd.is_dir():
            continue
        if not man.exists():
            if lab.exists():  # a person's labels with no manifest: named, not ignored
                sets_skipped[sd.name] = "no manifest.json"
            continue  # otherwise not a set
        m = json.loads(read(man).decode("utf-8"))
        # its game from inside its files, before anything else (the name regex, its labels):
        # a held-out game is skipped by canonical ID whatever the set is called (even with
        # its clip gone), and a set whose game is unresolvable is left out whole only when
        # pinned (any other fails here, whatever else would have skipped it)
        try:
            set_name, game_id = targets.set_identity(sd, m, read)
        except dd.UnresolvedGameError as e:
            sets_skipped[sd.name] = dd.leave_out_unresolved(sd.name, e, pinned)
            continue
        if game_id in dd.HELD_OUT_GAMES:
            sets_skipped[sd.name] = f"held-out game {game_id}"
            continue
        if excl is not None and excl.search(sd.name):
            sets_skipped[sd.name] = f"excluded by name ({excl.pattern})"
            continue
        if not lab.exists():
            sets_skipped[sd.name] = "no labels.json"
            continue
        labels = [
            r
            for r in json.loads(read(lab).decode("utf-8"))
            if r.get("source") == "human"
        ]
        if not labels:
            sets_skipped[sd.name] = "no human verdicts"
            continue
        clip = m["clip"]
        clip_p = Path(clip)
        if not clip_p.exists():  # it has verdicts and should add crops: a failure
            sets_failed[sd.name] = f"clip missing: {clip}"
            print(f"  SKIP {sd.name}: clip missing", flush=True)
            continue
        # Never train on stubs: house/camera-test recordings are tiny (~50MB) vs real game
        # clips (0.7GB+ per segment). A folder clip is the game folder itself: its frames are
        # game-wide and decode from its segments through the shared map (round 14)
        if not clip_p.is_dir() and clip_p.stat().st_size < MIN_CLIP_BYTES:
            mb = clip_p.stat().st_size // (1024 * 1024)
            sets_skipped[sd.name] = f"clip {mb}MB < 200MB (stub or non-game footage)"
            print(
                f"  SKIP {sd.name}: clip {mb}MB < 200MB — stub/non-game footage: {clip}",
                flush=True,
            )
            continue
        # its clicks checked against the exclusion list
        labels = targets.filter_set_clicks(
            set_name, game_id, labels, dd.set_frame_map(m, read)
        )
        if not labels:
            sets_skipped[sd.name] = "every human verdict is on the exclusion list"
            continue
        poly = m["polygon"]
        # the set's own seed: a rebuild places its random negatives identically
        rng = np.random.default_rng(zlib.crc32(sd.name.encode("utf-8")))
        try:
            want, skipped = plan_crops(labels, poly, rng)
        except SystemExit as e:  # e.g. a degenerate field polygon: the set adds nothing
            sets_failed[sd.name] = f"{e}"
            print(f"  SKIP {sd.name}: {e}", flush=True)
            continue
        stem = f"human_{sd.name}_f"
        planned = {
            f: f"{stem}{f:06d}_{'hpos' if p else 'hneg'}.npy"
            for f, (_x, _y, p) in want.items()
        }
        if not want:  # judged, and nothing makes a crop by rule: its verdicts count
            for k, v in skipped.items():
                skipped_actions[k] = skipped_actions.get(k, 0) + v
            skipped_per_set[sd.name] = dict(skipped)
            sets_skipped[sd.name] = "no verdict makes a crop by rule"
            continue

        # Pull the 3-frame band ({f-2, f-1, f}) for each label from the RAW per-segment clips instead
        # of the re-encoded/VFR/corruption-prone combined video. A "combined.mp4" set uses global
        # frame indices (mapped via game.json segments); a single-clip set's frame_idx is local to
        # that one clip. Corruption-isolated per segment; a missing frame just drops that one label.
        clip_p2 = Path(clip)
        # a folder clip is the game folder itself (clean_label_proposals, render_gate sets)
        game_dir = clip_p2 if clip_p2.is_dir() else clip_p2.parent
        from training.data_prep.segment_decode import (
            require_in_game_dir,  # noqa: PLC0415
        )

        # the clip is in the folder whose game.json named its game (links resolved)
        if not clip_p2.is_dir():
            require_in_game_dir(clip_p2, game_dir, f"{sd.name} clip")
        gjp = game_dir / "game.json"
        gjson = json.loads(read(gjp).decode("utf-8")) if gjp.exists() else {}
        # the one shared basis (FrameBasis); a manifest seg/f that disagrees is refused
        from training.data_prep.segment_decode import (  # noqa: PLC0415
            FrameBasis,
            require_known_basis,
        )

        try:
            basis = FrameBasis(clip_p2, gjson.get("segments"), m.get("frames"))
            require_known_basis(sd.name, clip_p2, gjson, basis)
        except SystemExit as e:
            sets_failed[sd.name] = str(e)
            continue
        # decoded through the shared map (round 14): a game or segment set from game.json's
        # segments at its game-wide frames (strict counts), an own clip from its own file
        if basis.kind == "own_clip":
            segments = [own_clip_segment(clip_p2)]
            off = 0
        else:
            segments = gjson["segments"]
            off = basis.offs[basis.seg_id] if basis.kind == "segment" else 0
            off_seg = [
                f
                for f in want
                for b in (f, max(0, f - 2))
                if basis.to_global(b) is None
            ]
            if off_seg:
                sets_failed[sd.name] = (
                    f"frame_idx {sorted(off_seg)[:3]} has no place on {game_id}'s segments"
                )
                continue
        # explicit, else the game.json read above (never reopened)
        # explicit (0 included) else game.json; never twice for combined_rotated (round 15)
        vrot = decode_rotation(m.get("video_rotation"), gjson, segments)
        band_globals: set[int] = set()
        for f in want:
            band_globals.update(off + b for b in (max(0, f - 2), max(0, f - 1), f))
        # STREAM the band frames (ascending): warp each as it arrives, emit a label's
        # crop once its window [f-2, f] is in hand, evict older band frames. Never
        # holds the full-res frame set (a dense far-label set OOMs the 16 GB box).
        far_poly = _far_margin_polygon(poly, far_margin)
        warp = mask = None
        bh = bw = 0
        band_gray: dict[int, np.ndarray] = {}
        stab = BandStabilizer() if stabilize else None
        n = 0
        set_items: list[dict] = []
        set_totals = {"pos": 0, "neg": 0}
        part = f".part{os.getpid()}"
        try:
            # strict: a frame that is not decoded fails the whole set, never shortens it
            for g_, img in iter_frames_from_segments(
                game_dir,
                segments,
                band_globals,
                vrot,
                hwaccel=hwaccel,
                strict=True,
            ):
                f = g_ - off  # the set's own frame_idx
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
                    x0 = int(np.clip(round(bx) - half, 0, max(0, bw - crop)))
                    y0 = int(np.clip(round(by) - half, 0, max(0, bh - crop)))
                    lx, ly = bx - x0, by - y0
                    if is_pos and not (0 <= lx < crop and 0 <= ly < crop):
                        raise RuntimeError(
                            f"frame {f}: the person's ball point falls outside its crop"
                        )
                    g0 = band_gray[f]
                    g1 = band_gray.get(f - 1, g0)
                    g2 = band_gray.get(f - 2, g1)
                    stack = np.zeros((3, crop, crop), np.uint8)
                    for i, gr in enumerate((g2, g1, g0)):
                        patch = gr[y0 : y0 + crop, x0 : x0 + crop]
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
            if n != len(want):
                raise RuntimeError(f"{len(want) - n} planned crop(s) not made")
        except Exception as e:  # noqa: BLE001
            # the whole set or none of it: only its temporary files exist, and they go
            for it in set_items:
                (crops / (it["file"][:-4] + part + ".npy")).unlink(missing_ok=True)
            sets_failed[sd.name] = f"extract error: {e!r}"
            print(f"  SKIP {sd.name} (all of it): extract error: {e!r}", flush=True)
            continue
        for it in set_items:
            os.replace(crops / (it["file"][:-4] + part + ".npy"), crops / it["file"])
        items.extend(set_items)
        sets_used.append(str(sd))
        for k in totals:
            totals[k] += set_totals[k]
        # verdicts that made no crop, counted once, for the set whose crops are committed
        for k, v in skipped.items():
            skipped_actions[k] = skipped_actions.get(k, 0) + v
        skipped_per_set[sd.name] = dict(skipped)
        print(f"  {sd.name}: +{n} crops (raw-segment)", flush=True)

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
            "verdicts_skipped_per_set": skipped_per_set,
            "sets_skipped": sets_skipped,
            "sets_failed": sets_failed,
            "sets_used": sets_used,
            "identity_less_sets_sha256": pinned["sha256"],
            "items_after_sha256": dd.store_items_sha256(items, "human crops"),
        }
    )
    tmp = out / f"index.json.part{os.getpid()}"
    tmp.write_text(json.dumps(idx_obj))
    os.replace(tmp, out / "index.json")
    print(
        f"\nHUMAN CROPS added: +{totals['pos']} positives, +{totals['neg']} negatives "
        f"(store now {len(items)} crops); {len(sets_failed)} set(s) failed",
        flush=True,
    )
    return idx_obj["human_crops_excluded_targets"][-1]


if __name__ == "__main__":
    main()
