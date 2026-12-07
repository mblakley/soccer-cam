"""B's gate arm, chosen on training games before any gate-game score exists (pre-declared
EXP-BALL-79, 2026-12-05). Selector v7 was fitted to heatmap-scale scores, so it cannot run on B's
raw scores. Two arms:
  B_cal  - B's scores mapped onto the current model's (hn4) scale by quantile matching of the
           per-frame top-1 score over the same active play; selector v7.
  B_selB - B's raw scores; the selector trained only on human labels on B's candidates (EXP-BALL-78).
Steps:
  plan    (CPU) - the fit games' human-set active play (in_play_ranges, no kickoff trim: the
                  gate's own truth window; amendment 7).
  detect  (GPU) - B proposes on that active play at stride 4, the gate chains' own density
                  (EXP-BALL-79 amendment 7; was 8), bound to B's checkpoint.
  choose  (CPU) - two folds (leave one fit game out): fit the calibration / train the selector
                  without the held-out game, score both arms' in-frame share on it (product
                  ball_select + plan_camera + render view, tile_policy_sim, person-made labels
                  only), plus hn4+v7 (regression check of this dense path) and B raw+v7. Then the
                  full fits used on the gate.
                  AMENDED 2026-12-05 (Mark): the gate arm is B_selB regardless of the comparison,
                  because the release model must be clean end to end and v7 was not trained on clean
                  labels. B_cal is still fitted, gated and scored, for information only; the
                  original rule's pick (B_selB only if it beats B_cal by more than 0.03) is recorded.
                  RECIPE RULE 2026-12-05: B_selB is built in two recipes, the current one and a
                  window knockout (cont_p1/m1/p2/m2 dropped in training and at inference). The gate
                  uses the knockout unless the current recipe beats it by MORE than 0.03 pooled fold
                  in-frame, compared on integer counts over an identical frame set (asserted).
                  Everything is staged under b_arm/runs/<run id>/. The gate selector and score map
                  are validated, then replaced atomically, and a completion record (run id + hashes)
                  is written last; gate items run `verify` before reading them.
  verify  (CPU) - exit 0 only if the completion record matches the published files.
Never reads a release-gate game.

Runs on the GPU server from the gate repo checkout: python training/gate/b_arm.py <step>"""

import hashlib
import json
import math
import os
import pickle
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

GATE = Path(r"G:\pipeline_work\test\gate")
# the checkout this file is in (training/gate/<this>.py): the code that runs is the code
# the queue item pinned, never a separate copy
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from training.cli import selector_guard as sg  # noqa: E402
from training.data_prep import reference_label_dataset as dd  # noqa: E402

PY = r"G:\pipeline_work\test\cleanlab\repo\.venv\Scripts\python.exe"
CKPT = GATE / "B_final" / "checkpoint_best_ema.pth"
# B's checkpoint, pinned by digest in the code (Codex exclusion round 7 #3: an item that read
# whatever digest it found let a replacement with a valid published.json through): B_conv's
# checkpoint_best_ema.pth, detr_arms.PRE_PUBLICATION_WEIGHTS
B_CKPT_SHA256 = "dd4b2c01f09d0cb96e673b935769ecec846a9ee04a2ca5f83754f74697cba839"
V7 = r"G:\ballresearch\selector\selector_v7.npz"
OUT = GATE / "b_arm"
# one fixed decoder and device for every dump an arm is compared on, recorded with the dump (decode
# pixels and precision paths can flip detections near the floor; review 2026-12-06)
DEVICE = "cuda"
DECODER = "software"
# EXP-BALL-79 amendment 4 (2026-12-06, before any choose result): B_cal and hn4_v7 are information
# only (the pick is B_selB by amendment 2026-12-05) and both read hn4's whole-game dumps, which
# record no decoder or device, so they are not comparable with B's fixed software decode on cuda.
# Dropped from this round: no hn4 dump is read, no score map is fitted or published. Re-run with
# hn4 re-dumped under the fixed decoder/device (hn4_frames refuses anything else).
HN4_ARMS = False
LOG = OUT / "b_arm.log"
SELB_RUN = REPO / "training" / "gate" / "selB_run.py"
SEL_GATE = GATE / "selB" / "selector_humanonly_B.npz"
MAP_GATE = GATE / "B_cal" / "score_map.json"
CHOICE = OUT / "choice.json"
COMPLETE = GATE / "selB" / "selector_humanonly_B.complete.json"
FIT = {
    "heat__2026.05.30_vs_Fairport_away": Path(
        r"F:\Heat_2012s\2026.05.30 - vs Fairport (away)"
    ),
    "heat__2026.06.07_vs_BU15_-_Flaitz_away": Path(
        r"F:\Heat_2012s\2026.06.07 - vs BU15 - Flaitz (away)"
    ),
}
# EXP-BALL-79 amendment 7 (2026-12-06, before any 008c output): the fold detection and the
# recipe choice run at the gate chains' density (ball_detect detect_frame_interval=4), not 8.
# The stride is in the plan and the detect record, so stride-8 outputs are refused, not reused.
STRIDE = 4
# ... and on the gate's exact frames: every frame ball_detect samples on each half's gate clip
# (clip frame index % STRIDE == 0 over the whole clip), pre-kickoff and post-whistle frames
# included, so ball_select and plan_camera see in the fold what they see in the live chain
# (round-7 review 2: phase and trim; round-8 review 2: the pre-kickoff frames). The fold's
# in-frame score is still over the in-play labels only.
KO_GUARD_S = 0.0
GRID_ANCHOR = "clip"
KO = (
    "window",
)  # kill_test_selector feature family: cont_p1, cont_m1, cont_p2, cont_m2
ENV = {
    "PYTHONPATH": str(REPO),
    "PYTHONIOENCODING": "utf-8",
    "PYTHONUTF8": "1",
    "SystemRoot": r"C:\Windows",
    "PATH": r"C:\Windows\System32;C:\Windows",
    "HF_HOME": r"G:\pipeline_work\test\cleanlab\hf",
}


def log(m):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {m}\n")
    print(m, flush=True)


def fail(m, code=1):
    log(m)
    sys.exit(code)


def check_fit_games():
    for gid, gdir in FIT.items():
        gj = json.loads(
            (gdir / "game.json").read_text(encoding="utf-8", errors="ignore")
        )
        if sg.is_gate_game(gid, str(gdir), str(gj.get("game_id", ""))):
            fail(f"ABORT {gid} is a release-gate game")
        if gj.get("game_id") != gid:
            fail(f"ABORT {gdir} holds {gj.get('game_id')}, not {gid}")


def run(args, name, env=None, logdir=None):
    log(f"RUN {name}")
    t0 = time.time()
    lf = (logdir or OUT) / f"{name}.log"
    with open(lf, "w", encoding="utf-8") as fh:
        r = subprocess.run(
            [PY, "-u", "-m", *args],
            cwd=REPO,
            env={**ENV, **(env or {})},
            stdout=fh,
            stderr=subprocess.STDOUT,
        )
    log(f"EXIT {r.returncode} {name} after {int(time.time() - t0)}s")
    if r.returncode != 0:
        fail(f"ABORT {name} (see {lf})", 3 if r.returncode == 3 else 1)
    return lf.read_text(encoding="utf-8")


def hn4_frames(gdir):
    """hn4's whole-game candidates for the game in ``gdir``: exactly the part files its
    meta.json lists, and only when that meta names this game's directory (a part file has no
    game identity of its own). Feeds B_cal's score map, a selectable arm."""
    d = gdir / "cand_hn4"
    mp = d / "meta.json"
    if not mp.exists():
        fail(f"PRECONDITION FAILED: {mp} missing (hn4 dump with no record)", 3)
    meta = json.loads(mp.read_text(encoding="utf-8"))
    if meta.get("schema") != "fullgame_candidates/1":
        fail(f"ABORT {mp}: schema {meta.get('schema')!r}")
    if os.path.normcase(
        os.path.normpath(str(meta.get("game_dir", "")))
    ) != os.path.normcase(os.path.normpath(str(gdir))):
        fail(f"ABORT {mp}: a dump of {meta.get('game_dir')!r}, not {gdir}")
    got = {"decoder": meta.get("decoder"), "device": meta.get("device")}
    if got != {"decoder": DECODER, "device": DEVICE}:
        fail(
            f"PRECONDITION FAILED: {mp} records decoder/device {got}, not {DECODER}/{DEVICE}; "
            "its candidates are not comparable with B's (re-dump it with both fixed and recorded)",
            3,
        )
    parts = meta.get("parts") or []
    on_disk = sorted(p.name for p in d.glob("part_*.pkl"))
    if sorted(parts) != on_disk:
        fail(f"ABORT {d}: its part files are not the ones its meta.json lists")
    out = {}
    for name in parts:
        with open(d / name, "rb") as fh:
            out.update(pickle.load(fh))
    return out


def plan():
    from training.cli.clean_label_proposals import in_play_ranges
    from training.data_prep import reference_label_dataset as dd

    check_fit_games()
    for gid, gdir in FIT.items():
        gj = json.loads(
            (gdir / "game.json").read_text(encoding="utf-8", errors="ignore")
        )
        if gj["game_id"] != gid:
            fail(f"ABORT {gdir}: game_id {gj['game_id']} != {gid}")
        from training.cli.clean_label_proposals import active_grid

        ranges = in_play_ranges(gj, KO_GUARD_S)
        balls, _ = dd.load_human_labels(
            gdir / "ball_labels.jsonl", dd.seg_offsets(gj["segments"]), src="human"
        )
        n = sum(1 for g in balls if any(lo <= g <= hi for lo, hi in ranges))
        grid = active_grid(gj, STRIDE, KO_GUARD_S, GRID_ANCHOR)
        if HN4_ARMS:
            hs = set(hn4_frames(gdir))
            near = sum(1 for g in grid if any(g + d in hs for d in (0, -1, 1, -2, 2)))
            cover = (
                f"hn4 frame within 2 of {near}/{len(grid)} ({near >= 0.98 * len(grid)})"
            )
        else:
            cover = "hn4 not read (amendment 4)"
        sg.write_json_atomic(
            OUT / f"plan_{gid}.json",
            {
                "game_id": gid,
                "ranges": ranges,
                "labels_in_play": n,
                "stride": STRIDE,
                "ko_guard_s": KO_GUARD_S,
                "grid_anchor": GRID_ANCHOR,
                "frames": len(grid),
                "grid_sha256": hashlib.sha256(json.dumps(grid).encode()).hexdigest(),
                # the hn4 dump B_cal's map is fitted against, bound by content
                "hn4_dump_sha256": (
                    sg.dump_sha256(gdir / "cand_hn4") if HN4_ARMS else None
                ),
            },
        )
        log(
            f"PLAN {gid}: active play {ranges}, {len(grid)} frames at stride {STRIDE}, {n} human ball "
            f"labels in play, {cover}"
        )
        if not cover:
            fail(
                f"PRECONDITION FAILED: {gid} hn4 dump covers < 98% of its active play",
                3,
            )


def ckpt_sha() -> str:
    """B's checkpoint digest, refused (exit 3) unless it is the pinned one."""
    if not CKPT.exists():
        fail(f"PRECONDITION FAILED: missing {CKPT}", 3)
    got = sg.sha256_file(CKPT)
    if got != B_CKPT_SHA256:
        fail(
            f"PRECONDITION FAILED: {CKPT} is {got[:12]}, not B's pinned checkpoint "
            f"{B_CKPT_SHA256[:12]}",
            3,
        )
    return got


def detect_record(gid, ck, plan_sha):
    return {
        "game_id": gid,
        "checkpoint_sha256": ck,
        "plan_sha256": plan_sha,
        "stride": STRIDE,
        "ko_guard_s": KO_GUARD_S,
        "grid_anchor": GRID_ANCHOR,
        "tile": 560,
        "decoder": DECODER,
        "device": DEVICE,
    }


def detect_done_problems(gid, want) -> list[str]:
    """Why game ``gid``'s detect output is not complete and current (empty: it is)."""
    done = OUT / f"B_{gid}.done.json"
    out = OUT / f"B_{gid}.jsonl"
    have = json.loads(done.read_text(encoding="utf-8"))
    probs = []
    produced = ("jsonl_sha256", "observed_device", "meta_sha256")
    if {k: v for k, v in have.items() if k not in produced} != want:
        probs.append("its completion record names other inputs")
    if not out.exists() or have.get("jsonl_sha256") != sg.sha256_file(out):
        probs.append("its proposals are not the bytes its completion record names")
        return probs
    # the device propose observed, never this wrapper's constant (Codex round 3 #5)
    seen, bad = sg.proposals_production(out, DEVICE, DECODER, want["checkpoint_sha256"])
    probs += bad
    if {k: have.get(k) for k in seen} != seen:
        probs.append("its proposals' production record changed")
    return probs


def detect():
    if not CKPT.exists():
        fail(f"PRECONDITION FAILED: missing {CKPT}", 3)
    ck = ckpt_sha()
    plan()
    for gid, gdir in FIT.items():
        out = OUT / f"B_{gid}.jsonl"
        rec = OUT / f"B_{gid}.inputs.json"
        done = OUT / f"B_{gid}.done.json"
        want = detect_record(gid, ck, sg.sha256_file(OUT / f"plan_{gid}.json"))
        if rec.exists():
            if json.loads(rec.read_text(encoding="utf-8")) != want:
                fail(f"ABORT {gid}: existing proposals were made with other inputs")
        elif out.exists():
            fail(f"ABORT {gid}: {out.name} exists with no input record")
        else:
            sg.write_json_atomic(rec, want)
        if done.exists() and not detect_done_problems(gid, want):
            log(f"detect {gid}: complete and current, kept")
            continue
        run(
            [
                "training.cli.clean_label_proposals",
                "propose",
                "--labeler",
                "rfdetr",
                "--variant",
                "Small",
                "--weights",
                str(CKPT),
                "--expect-weights-sha",
                ck,
                "--no-hwaccel",
                "--no-tf32",
                "--game-dir",
                str(gdir),
                "--frames",
                "active",
                "--ko-guard-s",
                str(KO_GUARD_S),
                "--grid-anchor",
                GRID_ANCHOR,
                "--stride",
                str(STRIDE),
                "--floor",
                "0.05",
                "--tile",
                "560",
                "--out",
                str(out),
            ],
            f"props_{gid}",
        )
        # written only after propose exited 0: a refused, failed or interrupted re-run leaves
        # the previous record where it was (and choose then refuses it if it no longer matches);
        # it binds the active-play plan the proposals cover
        if done.exists():
            done.replace(
                done.with_name(
                    f"{done.name}.superseded_{time.strftime('%Y%m%d_%H%M%S')}"
                )
            )
        seen, bad = sg.proposals_production(out, DEVICE, DECODER, ck)
        if bad:
            fail(f"ABORT {gid}: proposals not made as declared: " + "; ".join(bad))
        sg.write_json_atomic(
            done,
            {**want, "jsonl_sha256": sg.sha256_file(out), **seen},
        )
    log("DONE detect")


# every argument propose records (``args`` in its meta), as detect's command line gives it:
# an imported dump must have been made with exactly these, and an argument not listed here is
# refused rather than ignored (round-9 review 2: top_k was missing, and --top-k 1 drops the true
# ball when it ranks second). game_dir and weights are paths on the producing machine; the game
# and the weights are bound by content instead (game_json_sha256, frames_sha256, the producer's
# weights_sha256 and expect_weights_sha).
DETECT_ARGS = {
    "cmd": "propose",
    "labeler": "rfdetr",
    "variant": "Small",
    "frames": "active",
    "burst": 1,
    "burst_step": 4,
    "grid_anchor": GRID_ANCHOR,
    "ko_guard_s": KO_GUARD_S,
    "target_frames": 0,
    "gt_frames_only": False,
    "span_lo": 0,
    "span_hi": 10**9,
    "allow_partial_checkpoint": False,
    "stride": STRIDE,
    "max_frames": None,
    "tile": 560,
    "overlap": 64,
    "scale": 1.0,
    "batch": 8,
    "floor": 0.05,
    "top_k": 20,
    "no_hwaccel": True,
    # full fp32 on any GPU: the server's Pascal card computes in fp32; an Ampere card would
    # otherwise use TF32 (rfdetr sets matmul precision "high"; cuDNN allows TF32 by default)
    "no_tf32": True,
    "device": None,
    "allow_legacy_resume": False,
    "verify_with": [],
    "verify_top": 6,
    "verify_crop": 160,
    "verify_size": 640,
    "verify_radius": 15.0,
    "verify_floor": 0.1,
}
# recorded paths on the producing machine (bound by content, above)
DETECT_PATH_ARGS = ("game_dir", "weights", "expect_weights_sha")


def import_detect(src_dir: str, device_name: str, games: list[str] | None = None):
    """Adopt B's fit-game proposals made by ``detect``'s propose on another machine (EXP-BALL-79
    operational amendment, 2026-12-06). ``games`` (default: both fit games) are imported, each
    with ``device_name`` recorded as its producing GPU; a game not named is left as it is, so
    the two folds can come from two GPUs, one import each (amendment 2026-12-06 ~21:25: one GPU
    per fold, never two GPUs on one game's dump). For each imported game, ``<src_dir>/B_<gid>.jsonl`` and its ``.meta.json`` must be a complete
    propose run with detect's arguments, on this machine's game.json and this plan's frames, from
    B's pinned checkpoint, on a cuda device. They are then copied in and recorded exactly as a
    detect run here records them (inputs, completion record), plus the producing GPU, so detect
    keeps them and choose reads them unchanged."""
    from training.cli.clean_label_proposals import (  # noqa: PLC0415
        active_grid,
        segment_identities,
    )

    if not device_name.strip():
        fail("import-detect needs the producing GPU's name")
    games = list(FIT) if games is None else games
    unknown = [g for g in games if g not in FIT]
    if unknown or not games or len(set(games)) != len(games):
        fail(
            f"import-detect: {games} is not a list of distinct fit games {sorted(FIT)}"
        )
    ck = ckpt_sha()
    plan()
    src = Path(src_dir)
    staged = []
    for gid in games:
        gdir = FIT[gid]
        jl, mp = src / f"B_{gid}.jsonl", src / f"B_{gid}.jsonl.meta.json"
        if not jl.exists() or not mp.exists():
            fail(f"PRECONDITION FAILED: {jl} or its meta missing", 3)
        meta = json.loads(mp.read_text(encoding="utf-8"))
        args = meta.get("args") or {}
        gj_bytes = (gdir / "game.json").read_bytes()
        gj = json.loads(gj_bytes.decode("utf-8", errors="ignore"))
        grid = active_grid(gj, STRIDE, KO_GUARD_S, GRID_ANCHOR)
        probs = [
            f"{k}={args.get(k, '(absent)')!r}, detect uses {v!r}"
            for k, v in DETECT_ARGS.items()
            if k not in args or args[k] != v
        ]
        probs += [
            f"argument {k}={args[k]!r} is not one detect sets"
            for k in args
            if k not in DETECT_ARGS and k not in DETECT_PATH_ARGS
        ]
        if args.get("expect_weights_sha") != ck:
            probs.append("not run against B's pinned checkpoint digest")
        if meta.get("game_id") != gid:
            probs.append(f"game {meta.get('game_id')}")
        if meta.get("game_json_sha256") != hashlib.sha256(gj_bytes).hexdigest():
            probs.append("made on another game.json")
        if (
            meta.get("frames_sha256")
            != hashlib.sha256(json.dumps(grid).encode()).hexdigest()
        ):
            probs.append("made on other frames than this plan's grid")
        # the recordings it decoded are this machine's, by content (round-9 review 3: a stale
        # or re-encoded copy with the same names, sizes and frame counts would otherwise pass)
        here = segment_identities(gdir, gj["segments"])
        theirs = meta.get("segments") or {}
        if theirs != here:
            diff = sorted(
                k for k in set(here) | set(theirs) if theirs.get(k) != here.get(k)
            )
            probs.append(f"made from other recordings of segments {diff[:5]}")
        if meta.get("legacy_resumed"):
            probs.append("a legacy resume")
        _, bad = sg.proposals_production(jl, DEVICE, DECODER, ck)
        probs += bad
        if probs:
            fail(f"PRECONDITION FAILED: import {jl.name}: " + "; ".join(probs), 3)
        staged.append((gid, jl, mp))
    for gid, jl, mp in staged:
        out = OUT / f"B_{gid}.jsonl"
        for f in (
            out,
            Path(str(out) + ".meta.json"),
            OUT / f"B_{gid}.inputs.json",
            OUT / f"B_{gid}.done.json",
        ):
            if f.exists():
                f.replace(
                    f.with_name(f"{f.name}.superseded_{time.strftime('%Y%m%d_%H%M%S')}")
                )
        shutil.copyfile(jl, out)
        shutil.copyfile(mp, Path(str(out) + ".meta.json"))
        want = detect_record(gid, ck, sg.sha256_file(OUT / f"plan_{gid}.json"))
        seen, bad = sg.proposals_production(out, DEVICE, DECODER, ck)
        if bad:
            fail(f"ABORT {gid}: the copy does not verify: " + "; ".join(bad))
        sg.write_json_atomic(OUT / f"B_{gid}.inputs.json", want)
        sg.write_json_atomic(
            OUT / f"B_{gid}.done.json",
            {**want, "jsonl_sha256": sg.sha256_file(out), **seen},
        )
        # the producing GPU, beside the records detect compares (not inside them)
        sg.write_json_atomic(
            OUT / f"B_{gid}.produced_on.json",
            {"gpu": device_name, "observed_device": seen["observed_device"]},
        )
        log(f"IMPORT {gid}: {out.name} from {src} (made on {device_name})")
    log("DONE import-detect")


def top1_b(gid):
    p = json.loads((OUT / f"plan_{gid}.json").read_text())
    best: dict = {}
    for ln in open(OUT / f"B_{gid}.jsonl", encoding="utf-8"):
        r = json.loads(ln)
        if "_frame" in r:
            best.setdefault(int(r["_frame"]), 0.0)
    gj = json.loads(
        (FIT[gid] / "game.json").read_text(encoding="utf-8", errors="ignore")
    )
    off = {s["seg"]: int(s["global_offset"]) for s in gj["segments"]}
    for ln in open(OUT / f"B_{gid}.jsonl", encoding="utf-8"):
        r = json.loads(ln)
        if "conf" in r:
            g = off[r["seg"]] + int(r["f"])
            best[g] = max(best.get(g, 0.0), float(r["conf"]))
    frames = set(best)
    if p.get("hn4_dump_sha256") != sg.dump_sha256(FIT[gid] / "cand_hn4"):
        fail(f"ABORT {gid}: hn4's dump changed since plan_{gid}.json was written")
    hf = hn4_frames(FIT[gid])
    # hn4's dump is stride 4 on its own grid; pair each B frame with hn4's nearest frame (<= 2 apart)
    b, h = [], []
    for g in sorted(frames):
        m = next((g + d for d in (0, -1, 1, -2, 2) if g + d in hf), None)
        if m is not None:
            b.append(best[g])
            h.append(max(r[2] for r in hf[m]) if hf[m] else 0.0)
    if len(b) < 0.9 * len(frames):
        fail(f"ABORT {gid}: only {len(b)} of {len(frames)} B frames are in hn4's dump")
    if p["game_id"] != gid:
        fail(f"ABORT plan_{gid}.json names {p['game_id']}")
    return np.asarray(b, float), np.asarray(h, float)


def fit_map(gids):
    """Quantile matching of B's per-frame top-1 score to hn4's on the same frames; 21 monotone
    breakpoints [[raw, cal], ...] with (0, 0) and (1, 1) ends."""
    pairs = [top1_b(g) for g in gids]
    b = np.concatenate([p[0] for p in pairs])
    h = np.concatenate([p[1] for p in pairs])
    qs = np.linspace(0.0, 1.0, 21)
    bq, hq = np.quantile(b, qs), np.quantile(h, qs)
    pts = [[0.0, 0.0]]
    for x, y in zip(bq, hq, strict=True):
        if x > pts[-1][0] + 1e-6 and x < 1.0:
            pts.append([float(x), float(max(y, pts[-1][1]))])
    pts.append([1.0, float(max(1.0, pts[-1][1]))])
    return {
        "method": "quantile match of per-frame top-1, B -> hn4, nearest frame <= 2 apart",
        "fit_games": list(gids),
        "n_frames": int(len(b)),
        "breakpoints": pts,
    }


def apply_map(src, dst, m):
    xs, ys = (np.asarray(v, float) for v in zip(*m["breakpoints"], strict=True))
    with open(dst, "w", encoding="utf-8") as f:
        for ln in open(src, encoding="utf-8"):
            r = json.loads(ln)
            if "conf" in r:
                r["conf"] = float(min(1.0, np.interp(float(r["conf"]), xs, ys)))
            f.write(json.dumps(r) + "\n")


def clips(run_dir, gid):
    """The fold game's half-clip records exactly as game.json defines them
    (render_gate.half_clip_metas: untrimmed half, its segments, offset and frame count), which
    tile_policy_sim checks for equality. The kickoff trim belongs to the frame grid (the plan's
    ranges), not to the clip's identity; each trimmed range must lie inside its half."""
    from training.cli.render_gate import half_clip_metas

    gj = json.loads(
        (FIT[gid] / "game.json").read_text(encoding="utf-8", errors="ignore")
    )
    metas = half_clip_metas(gj)
    p = json.loads((OUT / f"plan_{gid}.json").read_text())
    if len(metas) != len(p["ranges"]):
        fail(
            f"ABORT clips {gid}: {len(metas)} halves in game.json, plan has {len(p['ranges'])}"
        )
    out = []
    for m, (lo, hi) in zip(metas, p["ranges"], strict=True):
        if not m["play"][0] <= lo <= hi <= m["play"][1]:
            fail(
                f"ABORT clips {gid}: plan range {lo}..{hi} is outside half {m['play']}"
            )
        c = run_dir / f"clip_{gid}_h{m['half']}.json"
        c.write_text(json.dumps(m))
        out.append(str(c))
    return out


def inframe(run_dir, gid, cands, selector, tag, cands_sha=None):
    """(k, n, scored-frames digest) of one arm on one fold game, from tile_policy_sim's integers."""
    # B's proposals (props:) are checked to be exactly the gate's frame grid (stride, phase,
    # no trim) and to be the bytes hashed here; hn4's dump is stride 4 on its own grid, the
    # same density
    extra: list[str] = []
    if cands.startswith("props:"):
        extra = [
            "--expect-grid",
            str(STRIDE),
            "--ko-guard-s",
            str(KO_GUARD_S),
            "--grid-anchor",
            GRID_ANCHOR,
            "--expect-cands-sha",
            cands_sha or sg.sha256_file(Path(cands.partition(":")[2])),
        ]
    txt = run(
        [
            "training.cli.tile_policy_sim",
            "--game-dir",
            str(FIT[gid]),
            "--cands",
            cands,
            "--inframe-full",
            "--selector",
            selector,
            "--clip-meta",
            *clips(run_dir, gid),
            "--inframe-work",
            str(run_dir / f"work_{tag}_{gid}"),
            *extra,
        ],
        f"inframe_{tag}_{gid}",
        env={"CUDA_VISIBLE_DEVICES": ""},
        logdir=run_dir,
    )
    row = json.loads([ln for ln in txt.splitlines() if ln.startswith("{")][-1])
    if row.get("game") != gid:
        fail(f"ABORT {tag}: tile_policy_sim scored {row.get('game')}, not {gid}")
    from training.data_prep import reference_label_dataset as dd

    ex = row.get("excluded_targets") or {}
    try:
        dd.require_exclusion_record(ex, f"tile_policy_sim row {tag} {gid}")
    except dd.ExcludedTargetError as e:
        fail(f"ABORT {tag} {gid}: truth was not filtered by the current list ({e})")
    log(
        f"INFRAME {tag} {gid}: excluded rows dropped from truth "
        f"{ex.get('rows_dropped_per_game')}, final labels dropped "
        f"{ex.get('final_labels_dropped_per_game')}"
    )
    k, n, dig = int(row["k_human"]), int(row["n_human"]), row["frames_sha256_human"]
    log(f"INFRAME {tag} {gid}: {k}/{n} frames {dig[:12]}")
    if n <= 0:
        fail(f"ABORT {tag} {gid}: no scored frames")
    return k, n, dig


def wilson(k, n, z=1.96):
    if not n:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 4), round(c + h, 4))


def selb(exclude, npz, eval_gid, knockouts=()):
    args = [str(SELB_RUN), "train", "--out", str(npz), "--eval-game", eval_gid]
    if exclude:
        args += ["--exclude", exclude]
    if knockouts:
        args += ["--knockouts", *knockouts]
    log(
        f"RUN selB train exclude={exclude} knockouts={list(knockouts) or 'none'} -> {npz}"
    )
    r = subprocess.run(
        [PY, "-u", *args], cwd=REPO, env={**ENV, "CUDA_VISIBLE_DEVICES": ""}
    )
    if r.returncode != 0:
        fail(
            f"ABORT selB train exclude={exclude} (exit {r.returncode})",
            3 if r.returncode == 3 else 1,
        )


def check_detect_inputs(ck):
    """B's fit-game proposals must be complete (detect finished) and from the current checkpoint."""
    for gid in FIT:
        done = OUT / f"B_{gid}.done.json"
        out = OUT / f"B_{gid}.jsonl"
        if not done.exists() or not out.exists():
            fail(
                f"PRECONDITION FAILED: B_{gid}.jsonl has no completion record (detect unfinished)",
                3,
            )
        plan_f = OUT / f"plan_{gid}.json"
        if not plan_f.exists():
            fail(f"PRECONDITION FAILED: {plan_f} missing", 3)
        # the same check detect keeps a finished game by: inputs (checkpoint, active-play
        # plan), the proposal bytes, and the device and decoder propose observed
        probs = detect_done_problems(
            gid, detect_record(gid, ck, sg.sha256_file(plan_f))
        )
        if probs:
            fail(
                f"PRECONDITION FAILED: B_{gid}.jsonl: "
                + "; ".join(probs)
                + " (rerun detect)",
                3,
            )


def publish(src: Path, dst: Path, run_id: str) -> None:
    """Copy next to the destination, then atomically replace it."""
    tmp = dst.with_name(f"{dst.name}.{run_id}.tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def choose():
    """One publication only: refuses while another choose holds the lock, and once a completion
    record exists (a rerun is a deliberate operator act: move the record aside first)."""
    OUT.mkdir(parents=True, exist_ok=True)
    lock = OUT / "choose.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        fail(
            f"PRECONDITION FAILED: {lock} exists (another choose is running, or one died: check)",
            3,
        )
    os.write(fd, f"{os.getpid()} {time.strftime('%Y-%m-%d %H:%M:%S')}".encode())
    os.close(fd)
    try:
        _choose()
    finally:
        lock.unlink()


def _choose():
    if COMPLETE.exists():
        r = json.loads(COMPLETE.read_text(encoding="utf-8"))
        fail(
            f"PRECONDITION FAILED: run {r.get('run_id')} is already published ({COMPLETE}); "
            "move the record aside deliberately to choose again",
            3,
        )
    check_fit_games()
    if not CKPT.exists():
        fail(f"PRECONDITION FAILED: missing {CKPT}", 3)
    ck = ckpt_sha()
    check_detect_inputs(ck)
    # each fold's proposals, hashed once: every arm is scored on exactly these bytes
    # (tile_policy_sim --expect-cands-sha), and they are re-checked before anything is
    # published, so an import landing mid-choose refuses the run (per-GPU import review r1)
    pins = {k: sg.sha256_file(OUT / f"B_{k}.jsonl") for k in FIT}
    run_id = f"{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"
    run_dir = OUT / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    log(f"CHOOSE run {run_id} -> {run_dir}")
    arms = ("B_selB", "B_selB_window_ko", "B_raw_v7") + (
        ("B_cal", "hn4_v7") if HN4_ARMS else ()
    )
    res = {a: [0, 0] for a in arms}
    folds = {}
    for k in FIT:
        rest = [g for g in FIT if g != k]
        if HN4_ARMS:
            m = fit_map(rest)
            sg.write_json_atomic(run_dir / f"map_fold_{k}.json", m)
            cal = run_dir / f"Bcal_fold_{k}.jsonl"
            apply_map(OUT / f"B_{k}.jsonl", cal, m)
        npz = run_dir / f"selB_fold_{k}.npz"
        selb(k, npz, rest[0])
        npz_ko = run_dir / f"selB_window_ko_fold_{k}.npz"
        selb(k, npz_ko, rest[0], KO)
        b = f"props:{OUT / f'B_{k}.jsonl'}"
        rows = {
            "B_selB": inframe(run_dir, k, b, str(npz), "selB", pins[k]),
            "B_selB_window_ko": inframe(run_dir, k, b, str(npz_ko), "selBko", pins[k]),
            "B_raw_v7": inframe(run_dir, k, b, V7, "Braw", pins[k]),
        }
        if HN4_ARMS:
            rows["B_cal"] = inframe(run_dir, k, f"props:{cal}", V7, "Bcal")
            rows["hn4_v7"] = inframe(
                run_dir, k, f"dump:{FIT[k] / 'cand_hn4'}", V7, "hn4"
            )
        # the recipe rule compares the two recipes on the SAME frames (same candidates, same labels)
        if rows["B_selB"][1:] != rows["B_selB_window_ko"][1:]:
            fail(
                f"ABORT fold {k}: the two B_selB recipes scored different frame sets "
                f"{rows['B_selB'][1:]} vs {rows['B_selB_window_ko'][1:]}"
            )
        folds[k] = {
            a: {"k": r[0], "n": r[1], "frames_sha256": r[2]} for a, r in rows.items()
        }
        for a, (kk, n, _d) in rows.items():
            res[a][0] += kk
            res[a][1] += n
    pooled = {
        a: {
            "k": k,
            "n": n,
            "in_frame": round(k / n, 4) if n else None,
            "wilson95": wilson(k, n),
        }
        for a, (k, n) in res.items()
    }
    for a, v in pooled.items():
        log(
            f"POOLED {a}: {v['k']}/{v['n']} = {v['in_frame']} (Wilson 95% {v['wilson95']})"
        )
    s, w = pooled["B_selB"], pooled["B_selB_window_ko"]
    if HN4_ARMS:
        c = pooled["B_cal"]
        rule_sel = sg.strictly_better(s["k"], s["n"], c["k"], c["n"])
        rule_pick = "B_selB" if rule_sel else "B_cal"
        rule_why = f"B_selB {s['k']}/{s['n']} vs B_cal {c['k']}/{c['n']}: " + (
            "B_selB ahead by more than 0.03"
            if rule_sel
            else "not ahead by more than 0.03, B_cal"
        )
    else:
        rule_pick = None
        rule_why = "not scored: B_cal dropped by amendment 4 (hn4 dumps record no decoder/device)"
    # Amendment (Mark 2026-12-05, before any result): clean end to end for signing -> B_selB
    pick = "B_selB"
    why = (
        "B_selB by the 2026-12-05 amendment (Mark: the release model must be clean end to end for "
        f"signing; v7 was not trained on clean labels). The original rule would have picked "
        f"{rule_pick} ({rule_why}); recorded for information only."
    )
    # recipe rule (fixed 2026-12-05 before any fold result): knockout unless current > ko + 0.03
    cur_wins = sg.strictly_better(s["k"], s["n"], w["k"], w["n"])
    recipe = "current" if cur_wins else "window_ko"
    recipe_why = (
        f"current {s['k']}/{s['n']} vs window_ko {w['k']}/{w['n']} on identical frames: "
        + (
            "current ahead by more than 0.03, current recipe"
            if cur_wins
            else "current not ahead by more than 0.03, window knockout (consistent between training and use; wins ties)"
        )
    )
    log(f"B_selB RECIPE: {recipe}. {recipe_why}")
    if HN4_ARMS:
        sg.write_json_atomic(run_dir / "score_map.json", fit_map(list(FIT)))
    first = list(FIT)[0]
    selb(None, run_dir / "selector_humanonly_B_current.npz", first)
    selb(None, run_dir / "selector_humanonly_B_window_ko.npz", first, KO)
    src = run_dir / f"selector_humanonly_B_{recipe}.npz"
    choice = {
        "run_id": run_id,
        "primary": pick,
        "why": why,
        "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "rule": "B_selB (amended 2026-12-05, Mark: clean end to end); B_cal scored for information only",
        "original_rule": "B_selB only if its pooled held-out in-frame beats B_cal by more than 0.03",
        "original_rule_pick": rule_pick,
        "original_rule_why": rule_why,
        "selB_recipe": recipe,
        "selB_recipe_why": recipe_why,
        "selB_recipe_rule": "window knockout unless the current recipe beats it by > 0.03 pooled fold "
        "in-frame (integer counts, identical frames)",
        "checkpoint_sha256": ck,
        "pooled": pooled,
        "folds": folds,
        "fold_proposals_sha256": pins,
        "score_map": str(MAP_GATE) if HN4_ARMS else None,
        "selector": str(SEL_GATE),
        "selector_source": str(src),
    }
    sg.write_json_atomic(run_dir / "choice.json", choice)
    now = {k: sg.sha256_file(OUT / f"B_{k}.jsonl") for k in FIT}
    if now != pins:
        fail(
            "ABORT the fold proposals changed during choose, nothing published: "
            + ", ".join(k for k in FIT if now[k] != pins[k])
        )
    # validate the staged files the way their consumers load them, before anything is published
    staged_probs = score_map_problems(run_dir / "score_map.json") if HN4_ARMS else []
    if not staged_probs:
        try:
            from video_grouper.inference.ball_selector import load_selector

            load_selector(src)
        except Exception as e:  # noqa: BLE001 - any loader failure stops publication
            staged_probs.append(f"product loader rejects {src}: {e}")
    if staged_probs:
        fail(
            "ABORT staged outputs invalid, nothing published: "
            + "; ".join(staged_probs)
        )
    # publish: every staged file first, the completion record last
    SEL_GATE.parent.mkdir(exist_ok=True)
    publish(src, SEL_GATE, run_id)
    if HN4_ARMS:
        MAP_GATE.parent.mkdir(exist_ok=True)
        publish(run_dir / "score_map.json", MAP_GATE, run_id)
    publish(run_dir / "choice.json", CHOICE, run_id)
    record = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "selector": str(SEL_GATE),
        "selector_sha256": sg.sha256_file(SEL_GATE),
        "selector_source": str(src),
        "score_map": str(MAP_GATE) if HN4_ARMS else None,
        "score_map_sha256": sg.sha256_file(MAP_GATE) if HN4_ARMS else None,
        "choice": str(CHOICE),
        "choice_sha256": sg.sha256_file(CHOICE),
        "recipe": recipe,
        "checkpoint_sha256": ck,
        # the label lineage the selector was trained under (the trainer requires dd.CLEAN)
        "lineage": dd.CLEAN,
        # the exclusion list its labels went through: a list change that does not bump the
        # lineage still makes this publication stale (Codex round 4 (2))
        "excluded_targets_sha256": dd.default_exclusions().sha256,
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    sg.write_json_atomic(COMPLETE, record)
    problems = verify_problems()
    if problems:
        # no completion record may stand for files that do not verify: set it aside (kept for
        # the post-mortem), so nothing consumes this run and a fresh choose is possible
        COMPLETE.replace(COMPLETE.with_name(f"{COMPLETE.name}.failed_{run_id}"))
        fail("ABORT published files do not verify: " + "; ".join(problems))
    log(
        f"B GATE ARM: {pick} (frozen, run {run_id}). {why} hn4+v7 "
        f"{pooled['hn4_v7']['in_frame'] if HN4_ARMS else 'not scored'}, "
        f"B raw+v7 {pooled['B_raw_v7']['in_frame']}"
    )


def score_map_problems(path: Path) -> list[str]:
    """Read ``path`` the way tile_policy_sim / gate_run read it (``breakpoints`` -> float array)
    and check it is a usable monotone map with (0, 0) and (1, 1) ends."""
    import numpy as np

    try:
        bp = np.asarray(
            json.loads(path.read_text(encoding="utf-8"))["breakpoints"], float
        )
    except Exception as e:  # noqa: BLE001 - any read failure is a problem
        return [f"{path}: unreadable score map ({e})"]
    if bp.ndim != 2 or bp.shape[1] != 2 or len(bp) < 2:
        return [f"{path}: breakpoints are not [[raw, cal], ...]"]
    if not np.all(np.isfinite(bp)):
        return [f"{path}: non-finite breakpoint"]
    if np.any(np.diff(bp[:, 0]) < 0) or np.any(np.diff(bp[:, 1]) < 0):
        return [f"{path}: breakpoints not monotone"]
    if tuple(bp[0]) != (0.0, 0.0) or tuple(bp[-1]) != (1.0, 1.0):
        return [f"{path}: breakpoints do not run (0, 0) .. (1, 1)"]
    return []


def verify_problems() -> list[str]:
    """The published selector, score map and choice must all be the files of ONE run (the
    completion record's), identical to that run's staged copies, and the checkpoint unchanged."""
    if not COMPLETE.exists():
        return [f"no completion record {COMPLETE}"]
    r = json.loads(COMPLETE.read_text(encoding="utf-8"))
    probs = []
    from training.data_prep import reference_label_dataset as dd

    if r.get("lineage") != dd.CLEAN:
        # trained before a lineage bump: its labels may hold what the bump excludes
        probs.append(f"published under lineage {r.get('lineage')!r}, not {dd.CLEAN}")
    if r.get("excluded_targets_sha256") != dd.default_exclusions().sha256:
        probs.append("published under another exclusion list than the current one")
    run_dir = Path(r.get("run_dir", ""))
    if not run_dir.is_dir() or run_dir.name != r.get("run_id"):
        probs.append(f"run dir {r.get('run_dir')} missing or not run {r.get('run_id')}")
    staged = {
        "selector": Path(r.get("selector_source", "")),
        "score_map": run_dir / "score_map.json",
        "choice": run_dir / "choice.json",
    }
    if staged["selector"].parent != run_dir:
        probs.append(
            f"selector source {staged['selector']} is not in run {r.get('run_id')}"
        )
    has_map = r.get("score_map") is not None
    if has_map != HN4_ARMS:
        probs.append(
            f"the record {'names' if has_map else 'names no'} score map, but B_cal is "
            f"{'in' if HN4_ARMS else 'out of'} this round (amendment 4)"
        )
    for key, path in (
        ("selector", SEL_GATE),
        *((("score_map", MAP_GATE),) if has_map else ()),
        ("choice", CHOICE),
    ):
        want = r.get(f"{key}_sha256")
        for p in (path, staged[key]):
            if not p.exists():
                probs.append(f"{p} missing")
            elif sg.sha256_file(p) != want:
                probs.append(f"{p} does not match run {r.get('run_id')}")
    if CHOICE.exists():
        c = json.loads(CHOICE.read_text(encoding="utf-8"))
        if c.get("run_id") != r.get("run_id") or c.get("selB_recipe") != r.get(
            "recipe"
        ):
            probs.append(
                f"choice.json is run {c.get('run_id')} / {c.get('selB_recipe')}, not the record's"
            )
        if c.get("selector_source") != r.get("selector_source"):
            probs.append("choice.json names another selector source")
    if not CKPT.exists():
        probs.append(f"{CKPT} missing")
    elif sg.sha256_file(CKPT) != r.get("checkpoint_sha256") or (
        r.get("checkpoint_sha256") != B_CKPT_SHA256
    ):
        probs.append("B's checkpoint changed since the run")
    if not probs and has_map:
        probs += score_map_problems(MAP_GATE)
    if not probs:
        try:
            from video_grouper.inference.ball_selector import load_selector

            load_selector(SEL_GATE)
        except Exception as e:  # noqa: BLE001 - any loader failure is a verify failure
            probs.append(f"product loader rejects {SEL_GATE}: {e}")
    return probs


def verify():
    probs = verify_problems()
    if probs:
        fail("PRECONDITION FAILED: B arm outputs: " + "; ".join(probs), 3)
    r = json.loads(COMPLETE.read_text(encoding="utf-8"))
    log(
        f"VERIFY ok: run {r['run_id']} selector {r['selector_sha256'][:12]} ({r['recipe']})"
    )


def sanity():
    """hn4+v7 on the dense path, before any GPU is spent (the regression row of choose)."""
    plan()
    run_dir = OUT / "runs" / f"sanity_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=False)
    for k in FIT:
        inframe(run_dir, k, f"dump:{FIT[k] / 'cand_hn4'}", V7, "hn4")
    log("DONE sanity")


if __name__ == "__main__":
    if sys.argv[1] == "import-detect":
        import_detect(sys.argv[2], " ".join(sys.argv[3:]))
        sys.exit(0)
    if (
        sys.argv[1] == "import-detect-game"
    ):  # import-detect-game <src_dir> <game_id> <GPU name>
        import_detect(sys.argv[2], " ".join(sys.argv[4:]), games=[sys.argv[3]])
        sys.exit(0)
    {
        "plan": plan,
        "detect": detect,
        "choose": choose,
        "sanity": sanity,
        "verify": verify,
    }[sys.argv[1]]()
