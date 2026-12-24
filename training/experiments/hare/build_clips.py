"""Build the hare's stage-one crop dataset from human ball labels (see PLAN.md, stage one).

For each game in the spec (``{"seed", "games": [{"game_id", "role", "game_dir", "labels"?}]}``):

- refuse a training game that is held out, a gate game or shares a gate venue, and a gate game as
  test (``common.refuse_role``), before any decode;
- read ``game.json`` (segments, field polygon, ``video_rotation``) and ``ball_labels.jsonl`` from
  ``game_dir``; human rows only;
- ``train``: every frame of every dense clip is a positive sample (human label or interpolated),
  plus, with ``"labels": "all"``, every other human ball label;
  ``test``: every human ball label (``"labels": "all"``, the default) or only those in dense clips
  (``"labels": "clips"``), positions exactly as labelled;
- per positive, with probability ``neg_per_pos``, an empty sample: a window on the same frame at a
  random field position that holds no known ball position of frames t-R..t+R;
- each sample stores the ``store`` x ``store`` window (positives: centred on the ball, kept inside
  the frame) of frames t-R..t+R as colour JPEGs.

A training game may name a ``"checked"`` file (``review_picks checked``): wrong finds a person looked
at become empty samples taught only inside the picture that was checked (label ``checked``, or
``screened`` where an AI assistant looked instead of a person); frames the person skipped are
left out; spare balls are never taught as background near the time they were seen.

Frames are decoded from the raw segment clips beside ``game.json`` (``<seg>.mp4``) with the game's
display rotation applied (``segment_decode.iter_frames_from_clip``), one segment and one frame at a
time: each decoded frame is cut into every window that needs it and dropped, and a sample is written
as soon as its last frame is cut. With ``--stage`` each segment is copied to a local folder first and
deleted after.

Output under ``--out``: ``<game>/samples/<i>.npz`` (``f0`` .. ``f{2R}`` JPEG bytes, BGR, frame
t-R first), ``<game>/samples.jsonl``, ``<game>/DONE``, ``manifest.json``. A game with ``DONE`` from
the same code and spec is skipped on a re-run; any other game folder is rebuilt from scratch.

``--holdout`` (``training/holdouts/hare.json``) is required. A held game is refused as a training
game; no training sample, reference find or mined claim comes from a held frame or within
``common.HELD_CLEAR`` frames of one; test games are read whole (they are never trained on). The
list and each game's held frames are recorded in ``manifest.json``, which ``train`` checks.

Usage: python -m training.experiments.hare.build_clips --spec S.json --out DIR
       --holdout training/holdouts/hare.json [--stage DIR] [--plan-only] [--smoke N]
"""

import argparse
import json
import platform
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from training.data_prep.game_sidecars import (
    KNOWN_WRONG,
    HoldOut,
    held_global_frames,
    label_verdicts,
)
from training.data_prep.holdout_args import add_holdout_args
from training.data_prep.segment_decode import iter_frames_from_clip
from training.experiments.hare.common import (
    HELD_CLEAR,
    NON_BALL,
    active_ranges,
    code_hashes,
    dense_clips,
    depth_band,
    git_sha,
    in_ranges,
    interpolate,
    keep_active,
    load_hare_holdout,
    near_held,
    negative_window,
    refuse_role,
    sha256_bytes,
    store_window,
    verdict_tuples,
)
from training.experiments.tile_gate.common import jpeg, save_npz, sha256_json


def reference_positives(finds, segs, verdicts, clear: int = HELD_CLEAR, held=()):
    """``(seg, f, x, y)`` for each ``[t, x, y, score]`` find with no human verdict, of any kind,
    and no ``held`` global frame within ``clear`` frames: a person's answer stands."""
    out = []
    for t, x, y, _score in finds:
        if near_held(held, t, clear):
            continue
        for s in segs:
            f = t - int(s["global_offset"])
            if 0 <= f < int(s["frames"]):
                near = range(f - clear, f + clear + 1)
                if not any((s["seg"], k) in verdicts for k in near):
                    out.append((s["seg"], f, float(x), float(y)))
                break
    return out


def mined_windows(empties, segs, known, store, radius, rng, copies: int = 1):
    """``(seg, f, x, y)``: ``copies`` windows, each shifted a little, for each wrong claim, kept
    when they hold no labelled ball on any of the frames the sample covers."""
    out = []
    for e in empties:
        for s in segs:
            f = int(e["t"]) - int(s["global_offset"])
            if 0 <= f < int(s["frames"]):
                for _ in range(copies):
                    x = float(e["x"]) + float(rng.uniform(-40, 40))
                    y = float(e["y"]) + float(rng.uniform(-40, 40))
                    half = store / 2
                    holds = any(
                        abs(kx - x) <= half and abs(ky - y) <= half
                        for d in range(-radius, radius + 1)
                        if (s["seg"], f + d) in known
                        for kx, ky in [known[(s["seg"], f + d)]]
                    )
                    if not holds:
                        out.append((s["seg"], f, x, y))
                break
    return out


SPARE_PX = 40  # taught as neither ball nor background this close to a spare ball
SPARE_FRAMES = 60  # and this long before and after it was seen


def read_checked(path, gid: str, gj_sha: str) -> dict:
    doc = json.loads(Path(path).read_bytes())
    if doc["schema"] != "hare_checked/1" or doc["game"] != gid:
        raise SystemExit(f"refused: {path} is not {gid}'s checked finds")
    if doc["game_json_sha256"] != gj_sha:
        raise SystemExit(f"refused: {gid} game.json changed since the finds")
    return doc


def checked_windows(doc, segs, ball_at, size, store, rng, copies: int):
    """``(seg, f, x, y, window, taught, label)``: ``copies`` windows around each wrong find, each shifted a
    little. ``taught`` is the checked picture in window px; a picture that also holds the marked
    ball is left to the ball's own sample."""
    w, h = size
    side = int(doc["side"])
    out = []
    for e in doc["not_ball"]:
        for s in segs:
            f = int(e["t"]) - int(s["global_offset"])
            if 0 <= f < int(s["frames"]):
                break
        else:
            continue
        px, py = store_window(e["x"], e["y"], w, h, side)
        ball = ball_at.get((s["seg"], f))
        if ball and px <= ball[0] < px + side and py <= ball[1] < py + side:
            continue
        for _ in range(copies):
            shift = rng.uniform(-40, 40, 2)
            x0, y0 = store_window(e["x"] + shift[0], e["y"] + shift[1], w, h, store)
            taught = [
                max(0, px - x0),
                max(0, py - y0),
                min(store, px + side - x0),
                min(store, py + side - y0),
            ]
            label = "screened" if e.get("by") == "assistant" else "checked"
            out.append((s["seg"], f, e["x"], e["y"], [x0, y0], taught, label))
    return out


def plan_game(g: dict, spec: dict, smoke: int, holdout: HoldOut):
    """(game.json, label bytes, segments, samples) for one game; samples carry no pixels."""
    gid, role = g["game_id"], g["role"]
    gdir = Path(g["game_dir"])
    gj_bytes = (gdir / "game.json").read_bytes()
    labels = gdir / "ball_labels.jsonl"
    # a training game with only reference finds may have no human labels yet
    optional = role == "train" and g.get("reference") and not labels.exists()
    lab_bytes = b"" if optional else labels.read_bytes()
    sources = [] if optional else [labels]
    if g.get("answers"):
        # a person's answers from labeler sets, in ball_labels.jsonl form; the game's own file
        # comes after and wins. Training only, so that the test samples do not move.
        if role != "train":
            raise SystemExit(f"refused: {gid} answers are for training games only")
        lab_bytes = Path(g["answers"]).read_bytes() + b"\n" + lab_bytes
        sources.insert(0, Path(g["answers"]))
    gj = json.loads(gj_bytes)
    if gj.get("game_id") != gid:
        raise SystemExit(f"refused: game.json is for {gj.get('game_id')}, not {gid}")
    segs = sorted(gj["segments"], key=lambda s: int(s["global_offset"]))
    sizes = {(int(s["w"]), int(s["h"])) for s in segs}
    if len(sizes) != 1:
        raise SystemExit(f"refused: {gid} segments differ in size {sizes}")
    (w, h) = sizes.pop()
    offs = {s["seg"]: int(s["global_offset"]) for s in segs}
    n_total = max(int(s["global_offset"]) + int(s["frames"]) for s in segs)
    polygon = gj["field_polygon"]
    store, radius = int(spec["store"]), int(spec["radius"])
    margin = int(spec["neg_margin"])
    rng = np.random.default_rng(int(sha256_json([gid, spec["seed"]])[:12], 16))
    # only training is held out: a held game or set stays usable for testing
    used = holdout if role == "train" else None
    held = held_global_frames(used, gid, segs) if used else set()
    clear = max(radius, HELD_CLEAR)
    read = {}
    for path in sources:
        read |= label_verdicts(path, holdout=used, game_id=gid)
    halves = active_ranges(gj)
    verdicts = keep_active(verdict_tuples(read), offs, halves)
    checked = None
    if g.get("checked"):
        if role != "train":
            raise SystemExit(
                f"refused: {gid} checked finds are for training games only"
            )
        checked = read_checked(g["checked"], gid, sha256_bytes(gj_bytes))
    left_out = set(checked["leave_out"]) if checked else set()
    verdicts = {k: v for k, v in verdicts.items() if offs[k[0]] + k[1] not in left_out}
    clips = dense_clips(verdicts)

    # positives: (seg, f, x, y, label kind, clip id); "known" = positions near each frame
    pos, known, skipped = [], {}, {"non_ball_verdict": 0, "outside_video": 0}
    if role == "train":
        for ci, clip in enumerate(clips[:smoke] if smoke else clips):
            track = interpolate(clip["labels"])
            seg = clip["seg"]
            for f, (x, y, kind) in sorted(track.items()):
                known[(seg, f)] = (x, y)
                v = verdicts.get((seg, f))
                if v is not None and v[0] in NON_BALL:
                    skipped["non_ball_verdict"] += 1
                    continue
                pos.append((seg, f, x, y, kind, ci))
        if g.get("labels") == "all":  # also the human labels that are in no dense clip
            for (seg, f), v in sorted(verdicts.items()):
                if v[0] == "ball" and (seg, f) not in known:
                    known[(seg, f)] = v[1]
                    pos.append((seg, f, v[1][0], v[1][1], "human", None))
        if g.get("reference"):
            doc = json.loads(Path(g["reference"]).read_bytes())
            if doc["schema"] != "hare_reference/1" or doc["game"] != gid:
                raise SystemExit(f"refused: {g['reference']} is not {gid}'s finds")
            if doc["game_json_sha256"] != sha256_bytes(gj_bytes):
                raise SystemExit(f"refused: {gid} game.json changed since the finds")
            for seg, f, x, y in reference_positives(
                doc["finds"], segs, verdicts, held=held
            ):
                pos.append((seg, f, x, y, "reference", None))
    else:
        mode = g.get("labels", "all")
        if mode not in ("all", "clips"):
            raise SystemExit(f"refused: {gid} labels {mode!r} (all or clips)")
        in_clip = {
            (c["seg"], lab[0]): ci for ci, c in enumerate(clips) for lab in c["labels"]
        }
        frames = sorted(
            k
            for k, v in verdicts.items()
            if v[0] == "ball" and (mode == "all" or k in in_clip)
        )
        if smoke:
            frames = frames[:smoke]
        for seg, f in frames:
            x, y = verdicts[(seg, f)][1]
            known[(seg, f)] = (x, y)
            pos.append((seg, f, x, y, "human", in_clip.get((seg, f))))

    samples = []
    for seg, f, x, y, kind, ci in pos:
        if seg not in offs:
            raise SystemExit(f"refused: {gid} label segment {seg} not in game.json")
        t = offs[seg] + f
        # reference finds come from the whole recording
        if not in_ranges(t, halves):
            skipped["outside_play"] = skipped.get("outside_play", 0) + 1
            continue
        if t in left_out:
            skipped["left_out"] = skipped.get("left_out", 0) + 1
            continue
        # interpolation between two free labels can cross a held frame
        if near_held(held, t, clear):
            skipped["held"] = skipped.get("held", 0) + 1
            continue
        if t - radius < 0 or t + radius >= n_total:
            skipped["outside_video"] += 1
            continue
        x0, y0 = store_window(x, y, w, h, store)
        row = verdicts.get((seg, f), (None, None, {}))[2]
        base = {
            "game": gid,
            "role": role,
            "clip": ci,
            "t": t,
            "seg": seg,
            "f": f,
            "frame_wh": [w, h],
            "band": depth_band(y, polygon),
        }
        samples.append(
            base
            | {
                "kind": "ball",
                "window": [x0, y0],
                "ball_store": [round(x - x0, 2), round(y - y0, 2)],
                "label": kind,
                "d_px": float(row["d_px"])
                if row.get("size_source") == "human" and row.get("d_px")
                else None,
            }
        )
        # no empty crops beside a reference find: other balls in that frame are unknown
        if kind != "reference" and rng.random() < float(spec["neg_per_pos"]):
            avoid = [
                known[(seg, f + d)]
                for d in range(-radius, radius + 1)
                if (seg, f + d) in known
            ]
            win = negative_window(rng, polygon, avoid, w, h, store, margin)
            if win is None:
                skipped["no_empty_window"] = skipped.get("no_empty_window", 0) + 1
                continue
            samples.append(
                base
                | {
                    "kind": "empty",
                    "window": list(win),
                    "ball_store": None,
                    "label": None,
                    "d_px": None,
                }
            )
    if g.get("mined"):
        if role != "train":
            raise SystemExit(f"refused: {gid} mined claims are for training games only")
        doc = json.loads(Path(g["mined"]).read_bytes())
        if doc["schema"] != "hare_mined/1" or doc["game"] != gid:
            raise SystemExit(f"refused: {g['mined']} is not {gid}'s wrong claims")
        if doc["game_json_sha256"] != sha256_bytes(gj_bytes):
            raise SystemExit(f"refused: {gid} game.json changed since the claims")
        copies = int(g.get("mined_copies", 3))
        # every labelled ball of the game, not only those in the clips this sample set uses
        every = {
            k: v[1] for k, v in verdicts.items() if v[0] == "ball" and v[1] is not None
        }
        kept = mined_windows(
            [
                e
                for e in doc["empties"]
                if in_ranges(int(e["t"]), halves)
                and not near_held(held, int(e["t"]), clear)
            ],
            segs,
            every | known,
            store,
            radius,
            rng,
            copies,
        )
        skipped["mined_dropped"] = copies * len(doc["empties"]) - len(kept)
        for seg, f, x, y in kept:
            samples.append(
                {
                    "game": gid,
                    "role": role,
                    "clip": None,
                    "t": offs[seg] + f,
                    "seg": seg,
                    "f": f,
                    "frame_wh": [w, h],
                    "band": depth_band(y, polygon),
                    "kind": "empty",
                    "window": list(store_window(x, y, w, h, store)),
                    "ball_store": None,
                    "label": "mined",
                    "d_px": None,
                }
            )
    if checked:
        copies = int(g.get("checked_copies", 3))
        usable = [
            e
            for e in checked["not_ball"]
            if in_ranges(int(e["t"]), halves)
            and not near_held(held, int(e["t"]), clear)
            and int(e["t"]) not in left_out
            and radius <= int(e["t"]) < n_total - radius
        ]
        every = {k: v[1] for k, v in verdicts.items() if v[0] == "ball"} | known
        rows = checked_windows(
            checked | {"not_ball": usable}, segs, every, (w, h), store, rng, copies
        )
        skipped["checked_dropped"] = copies * len(checked["not_ball"]) - len(rows)
        for seg, f, x, y, window, taught, label in rows:
            samples.append(
                {
                    "game": gid,
                    "role": role,
                    "clip": None,
                    "t": offs[seg] + f,
                    "seg": seg,
                    "f": f,
                    "frame_wh": [w, h],
                    "band": depth_band(y, polygon),
                    "kind": "empty",
                    "window": window,
                    "ball_store": None,
                    "label": label,
                    "d_px": None,
                    "taught": taught,
                }
            )
        for s in samples:
            x0, y0 = s["window"]
            near = [
                [round(b["x"] - x0, 1), round(b["y"] - y0, 1), SPARE_PX]
                for b in checked["spare"]
                if abs(int(b["t"]) - s["t"]) <= SPARE_FRAMES
                and -SPARE_PX < b["x"] - x0 < store + SPARE_PX
                and -SPARE_PX < b["y"] - y0 < store + SPARE_PX
            ]
            if near:
                s["ignore"] = near
    for i, s in enumerate(samples):
        s["i"] = i
    info = {
        "clips": len(clips),
        "clips_used": len(clips[:smoke] if smoke else clips)
        if role == "train"
        else None,
        "positives": sum(s["kind"] == "ball" for s in samples),
        "empties": sum(s["kind"] == "empty" for s in samples),
        "skipped": skipped,
        "rotation": int(gj.get("video_rotation", 0) or 0),
        "src_size": [w, h],
        "held_frames": sorted(held),
        "checked_sha256": sha256_bytes(Path(g["checked"]).read_bytes())
        if checked
        else None,
    }
    return gj, gj_bytes, lab_bytes, segs, samples, info


def unreadable_last_frame_samples(
    samples, saved: set, pending: dict, radius: int, last_frames: set
) -> set:
    """Indices of unsaved samples whose only missing frames are the last frame of a segment.

    The decoder never emits the final frame of some clips (5979 frames out of 5980 packets,
    even decoding straight through), so a window that reaches back across a segment boundary
    cannot be cut. Those samples are dropped and counted. A frame missing anywhere else is a
    decode failure and still aborts the build."""
    drop = set()
    for s in samples:
        i = s["i"]
        if i in saved:
            continue
        have = pending.get(i, {})
        missing = [s["t"] - radius + k for k in range(2 * radius + 1) if k not in have]
        if not missing or any(m not in last_frames for m in missing):
            return set()
        drop.add(i)
    return drop


def decode_game(g, segs, samples, spec, gdir: Path, stage: Path | None, hwaccel: bool):
    """Cut every sample's windows from the decoded frames, one frame at a time; returns stats."""
    radius, store = int(spec["radius"]), int(spec["store"])
    vrot = int(
        json.loads((Path(g["game_dir"]) / "game.json").read_bytes()).get(
            "video_rotation", 0
        )
        or 0
    )
    need: dict[int, list[int]] = {}
    for s in samples:
        for d in range(-radius, radius + 1):
            need.setdefault(s["t"] + d, []).append(s["i"])
    pending: dict[int, dict[int, np.ndarray]] = {}
    done = 0
    saved: set[int] = set()
    peak_pending = 0
    t0 = time.time()
    n_dec = 0
    for s in segs:
        lo, hi = int(s["global_offset"]), int(s["global_offset"]) + int(s["frames"])
        local = {g_ - lo: g_ for g_ in need if lo <= g_ < hi}
        if not local:
            continue
        clip = Path(g["game_dir"]) / f"{s['seg']}.mp4"
        src = clip
        if stage is not None:
            size = clip.stat().st_size
            free = shutil.disk_usage(stage).free
            if free < size + (2 << 30):
                raise SystemExit(
                    f"refused: {stage} has {free >> 20} MiB free, needs {size >> 20} + 2048"
                )
            src = stage / clip.name
            shutil.copy2(clip, src)
            if src.stat().st_size != size:
                raise SystemExit(f"staging {clip}: size mismatch")
        ts = time.time()
        try:
            for g_, img in iter_frames_from_clip(src, local, vrot, hwaccel=hwaccel):
                if img.shape[:2] != (int(s["h"]), int(s["w"])):
                    raise SystemExit(
                        f"{clip.name}: frame {img.shape} != game.json size"
                    )
                n_dec += 1
                for i in need[g_]:
                    x0, y0 = samples[i]["window"]
                    cut = img[y0 : y0 + store, x0 : x0 + store]
                    pending.setdefault(i, {})[g_ - samples[i]["t"] + radius] = jpeg(
                        np.ascontiguousarray(cut)
                    )
                    if len(pending[i]) == 2 * radius + 1:
                        save_npz(
                            gdir / "samples" / f"{i}.npz",
                            {f"f{k}": v for k, v in sorted(pending.pop(i).items())},
                        )
                        done += 1
                        saved.add(i)
                peak_pending = max(peak_pending, len(pending))
                del img
        finally:
            if src != clip:
                src.unlink(missing_ok=True)
        print(
            f"{g['game_id']} {s['seg']}: {len(local)} frames wanted, samples {done}/{len(samples)}, "
            f"{time.time() - ts:.0f}s",
            flush=True,
        )
    dropped = 0
    if done != len(samples):
        last_frames = {int(x["global_offset"]) + int(x["frames"]) - 1 for x in segs}
        drop = unreadable_last_frame_samples(
            samples, saved, pending, radius, last_frames
        )
        if drop:
            samples[:] = [x for x in samples if x["i"] not in drop]
            dropped = len(drop)
            done = len(samples)
            print(
                f"{g['game_id']}: dropped {dropped} sample(s) that need a segment's undecodable last frame",
                flush=True,
            )
    if done != len(samples):
        raise SystemExit(
            f"{g['game_id']}: only {done} of {len(samples)} samples got all their frames "
            f"({len(pending)} incomplete): a segment failed to decode or is shorter than game.json"
        )
    return {
        "frames_decoded": n_dec,
        "peak_pending_samples": peak_pending,
        "seconds": round(time.time() - t0),
        "dropped_unreadable_last_frame": dropped,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--stage", default="", help="local folder for one segment at a time"
    )
    ap.add_argument("--hwaccel", action="store_true", help="CUDA decode (default CPU)")
    ap.add_argument(
        "--plan-only", action="store_true", help="count samples, decode nothing"
    )
    ap.add_argument(
        "--kb-per-crop", type=float, default=0.0, help="plan-only: size estimate"
    )
    ap.add_argument(
        "--smoke", type=int, default=0, help="first N clips (train) / labels (test)"
    )
    add_holdout_args(ap)
    a = ap.parse_args()
    holdout = load_hare_holdout(a)
    spec = json.loads(Path(a.spec).read_bytes())
    spec.setdefault("store", 512)
    spec.setdefault("radius", 4)
    spec.setdefault("neg_per_pos", 0.5)
    spec.setdefault("neg_margin", 64)
    for g in spec["games"]:  # every refusal before any decode
        refuse_role(g["game_id"], g["role"], holdout.games)
    code = code_hashes()
    sha = git_sha()
    if not (a.smoke or a.plan_only) and sha.endswith("-dirty"):
        raise SystemExit(
            "refused: uncommitted changes in the hare code (full builds run committed code)"
        )
    identity = sha256_json(
        [
            code,
            spec,
            a.smoke,
            sorted(holdout.sets),
            sorted(holdout.games),
            sha256_bytes(KNOWN_WRONG.read_bytes()),
        ]
    )
    out = Path(a.out).resolve()
    if not a.plan_only:
        if len(out.parts) < 3:
            raise SystemExit(f"refused: output {out} is too close to a drive root")
        out.mkdir(parents=True, exist_ok=True)
    stage = Path(a.stage).resolve() if a.stage else None
    if stage is not None and not a.plan_only:
        stage.mkdir(parents=True, exist_ok=True)
    import av  # noqa: PLC0415

    manifest = {
        "schema": "hare_clips/1",
        "smoke": a.smoke,
        "git": sha,
        "code_sha256": code,
        "spec": spec,
        "spec_sha256": sha256_json(spec),
        "build_identity": identity,
        "holdout": holdout.record() | {"clear": max(int(spec["radius"]), HELD_CLEAR)},
        "python": sys.version,
        "platform": platform.platform(),
        "av": av.__version__,
        "cv2": cv2.__version__,
        "numpy": np.__version__,
        "games": {},
    }
    per_frame = 2 * int(spec["radius"]) + 1
    for g in spec["games"]:
        gid = g["game_id"]
        gj, gj_bytes, lab_bytes, segs, samples, info = plan_game(
            g, spec, a.smoke, holdout
        )
        game_identity = sha256_json(
            [identity, info["held_frames"], info["checked_sha256"]]
        )
        segs_used = sorted({s["seg"] for s in samples})
        seg_bytes = sum(
            (Path(g["game_dir"]) / f"{s}.mp4").stat().st_size for s in segs_used
        )
        info |= {
            "role": g["role"],
            "segments_used": len(segs_used),
            "segment_gib": round(seg_bytes / 2**30, 2),
            "crops": len(samples) * per_frame,
        }
        if a.plan_only:
            est = (
                f", ~{len(samples) * per_frame * a.kb_per_crop / 2**20:.2f} GiB"
                if a.kb_per_crop
                else ""
            )
            shown = info | {"held_frames": len(info["held_frames"])}
            print(f"{gid}: {json.dumps(shown)}{est}", flush=True)
            continue
        gdir = out / gid
        if (gdir / "DONE").exists():
            done = json.loads((gdir / "DONE").read_bytes())
            if done.get("build_identity") != game_identity:
                raise SystemExit(
                    f"refused: {gid} was built by different code/spec; use a new --out"
                )
            manifest["games"][gid] = done
            continue
        if gdir.exists():
            shutil.rmtree(gdir)
        (gdir / "samples").mkdir(parents=True)
        stats = decode_game(g, segs, samples, spec, gdir, stage, a.hwaccel)
        with open(gdir / "samples.jsonl", "w") as fh:
            for s in samples:
                fh.write(json.dumps(s) + "\n")
        nbytes = sum(p.stat().st_size for p in (gdir / "samples").iterdir())
        done = (
            info
            | stats
            | {
                "game_id": gid,
                "game_dir": g["game_dir"],
                "game_json_sha256": sha256_bytes(gj_bytes),
                "ball_labels_sha256": sha256_bytes(lab_bytes),
                "polygon_sha256": sha256_json(gj["field_polygon"]),
                "samples_jsonl_sha256": sha256_bytes(
                    (gdir / "samples.jsonl").read_bytes()
                ),
                "samples": len(samples),
                # counted again: decoding can drop a sample, and these must match what was written
                "positives": sum(x["kind"] == "ball" for x in samples),
                "empties": sum(x["kind"] == "empty" for x in samples),
                "crops": len(samples) * per_frame,
                "bytes": nbytes,
                "kb_per_crop": round(
                    nbytes / max(1, len(samples) * per_frame) / 1024, 1
                ),
                "build_identity": game_identity,
            }
        )
        (gdir / "DONE").write_text(json.dumps(done, indent=1))
        manifest["games"][gid] = done
        shown = done | {"held_frames": len(done["held_frames"])}
        print(f"{gid}: {json.dumps(shown)}", flush=True)
    if not a.plan_only:
        (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print("done", flush=True)


if __name__ == "__main__":
    main()
