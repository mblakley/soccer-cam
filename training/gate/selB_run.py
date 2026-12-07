"""EXP-BALL-78 runner: a selector trained only on human labels, on one arm's candidates.

--arm B (default): B's gate checkpoint (gate/B_final) as the detector.
  props (GPU): B's candidates on every human-labelled frame (balls and not-visible) of the 12
               training games, at chain 2's tile geometry; human-only selector labels, each bound
               to its dump (dump_sha256), its game (the dump's own game_id, and its GT balls equal
               to the game's person-made labels) and params.human_only.
  train (CPU): kill_test_selector on exactly the 12 allowlisted games, or 11 of them for a fold
               (--exclude), refusing any label file that is stale, unbound or not human-only, with
               blob sizes dropped as the product's ball_select does (--size-unknown); then export,
               and validate the export with the product loader. --eval-game is a training game's
               dump, a diagnostic only.
--arm A: arm A's selector (EXP-BALL-73), rebuilt the same guarded way.
  rebuild (GPU, then CPU): fresh dumps of A's candidates (eval_detector --ckpt, the producer A's
               selector was built with), each bound to A's checkpoint and carrying the current
               exclusion record (dumps made before the list are moved aside, never reused);
               guarded labels; the published recipe (window knockout) trained with --size-unknown
               under selA/runs/<id>, validated, and published selector_humanonly_A.npz atomically
               (the previous file kept as .superseded_<time>) with a completion record.
A dump without a current exclusion record (DECISIONS 2026-12-05 (g)) is never used: props moves
it aside (.superseded_<time>) and makes it again.
Never touches a release-gate game. Hard-fails on any step error.

Runs on the GPU server from the gate repo checkout: python training/gate/selB_run.py props"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

GATE = Path(r"G:\pipeline_work\test\gate")
# the checkout this file is in (training/gate/<this>.py): the code that runs is the code
# the queue item pinned, never a separate copy
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from training.cli import selector_guard as sg  # noqa: E402
from training.data_prep import reference_label_dataset as dd  # noqa: E402

PY = r"G:\pipeline_work\test\cleanlab\repo\.venv\Scripts\python.exe"
ARMS = {
    "B": (GATE / "B_final" / "checkpoint_best_ema.pth", GATE / "selB"),
    "A": (
        Path(r"G:\pipeline_work\test\cleanlab\arms\A_heatmap\best.pt"),
        GATE / "selA",
    ),
}
CKPT, OUT = ARMS["B"]
# B's checkpoint, pinned by digest in the code (Codex exclusion round 7 #3: an item that read
# whatever digest it found let a replacement with a valid published.json through): B_conv's
# checkpoint_best_ema.pth, detr_arms.PRE_PUBLICATION_WEIGHTS
B_CKPT_SHA256 = "dd4b2c01f09d0cb96e673b935769ecec846a9ee04a2ca5f83754f74697cba839"
# A's checkpoint, pinned the same way (round-6 review: 051a hashed best.pt, then framecounts ran
# for minutes, then the rebuild re-hashed whatever file was there and published under its digest).
# Each arm's checkpoint must be exactly its pinned bytes, and the producer loads those bytes.
A_CKPT_SHA256 = "9fdedd300f09499dbc0ec2001fa93159591012782376871b4eef41008242b307"
# Every arm's proposals come from one fixed decoder and device, recorded in its production record:
# NVDEC vs software decode differ in pixels and CUDA vs CPU in precision paths, so detections near
# the floor can flip between them (review 2026-12-06). Software decode has no fallback to slip into.
DEVICE = "cuda"
DECODER = "software"
LOG = OUT / "selB.log"
A_RECIPE = [
    "window"
]  # the recipe of the published A selector (selector_humanonly_A.npz)


def set_arm(arm: str) -> None:
    global CKPT, OUT, LOG
    CKPT, OUT = ARMS[arm]
    LOG = OUT / f"sel{arm}_guarded.log" if arm == "A" else OUT / "selB.log"


# The 12 training games of EXP-BALL-73 (reolink, field polygon, person-made ball labels, not held
# out). Discovery must find exactly these; anything else aborts.
ALLOWLIST = sg.TRAINING_ALLOWLIST
HOLD = (
    "2026.05.31_vs_Spencerport",
    "2026.06.15_vs_Irondequoit",
    "West_Seneca_Sc_away_14.40",
    "2026.06.06_vs_Fairport",
    "2026.06.06_vs_Lakefront",
    "2026.07.",
)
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


def run(args, name, env=None, logdir=None):
    log(f"RUN {name}")
    t0 = time.time()
    with open((logdir or OUT) / f"{name}.log", "w", encoding="utf-8") as fh:
        r = subprocess.run(
            [PY, "-u", "-m", *args],
            cwd=REPO,
            env={**ENV, **(env or {})},
            stdout=fh,
            stderr=subprocess.STDOUT,
        )
    log(f"EXIT {r.returncode} {name} after {int(time.time() - t0)}s")
    if r.returncode != 0:
        fail(f"ABORT {name}", 3 if r.returncode == 3 else 1)


def games():
    probs = sg.check_allowlist(list(ALLOWLIST), expected_size=12)
    if probs:
        fail("ABORT allowlist: " + "; ".join(probs))
    out = []
    for root in (Path(r"F:\Heat_2012s"), Path(r"F:\Flash_2013s")):
        for d in sorted(root.iterdir()):
            gp, bp = d / "game.json", d / "ball_labels.jsonl"
            if not (gp.exists() and bp.exists()):
                continue
            gj = json.loads(gp.read_text(encoding="utf-8", errors="ignore"))
            gid = gj.get("game_id", "")
            if (
                gj.get("camera") != "reolink"
                or any(h in gid for h in HOLD)
                or sg.is_gate_game(gid, str(d))
                or not gj.get("field_polygon")
            ):
                continue
            n = sum(
                1
                for ln in bp.read_text(encoding="utf-8", errors="ignore").splitlines()
                if '"src": "human"' in ln and '"a": "ball"' in ln
            )
            if n:
                out.append((gid, d, n))
    found = [g[0] for g in out]
    probs = sg.check_training_set(found, list(ALLOWLIST), None)
    if probs:
        fail("ABORT discovered games != the 12-game allowlist: " + "; ".join(probs))
    return out


FRAMECOUNTS = "framecounts.json"


def framecounts() -> None:
    """Fail-closed pre-step for every item that decodes the 12 games (008b, 008c, 051a):
    each segment's clip must hold exactly the frames game.json declares (strict decoding
    refuses a mismatch mid-run; this finds it before any GPU time). Counted by demuxing only
    (segment_decode.segment_frame_counts), every time: no cache (Codex round 4: a cache keyed
    on size and mtime trusts a rewritten clip). The record binds each game.json's bytes and
    what was counted. Exit 3 on any mismatch or missing clip."""
    from training.data_prep.segment_decode import segment_frame_counts

    rec, bad = {}, []
    for gid, d, _n in games():  # exactly the 12 allowlisted games, or abort
        gb = (Path(d) / "game.json").read_bytes()
        segs = json.loads(gb)["segments"]
        counts = segment_frame_counts(d, segs)
        log(f"framecounts {gid}: counted {len(segs)} segments")
        for sgm in segs:
            if counts.get(sgm["seg"]) != int(sgm["frames"]):
                bad.append(
                    (gid, sgm["seg"], int(sgm["frames"]), counts.get(sgm["seg"]))
                )
        rec[gid] = {
            "game_dir": str(d),
            "game_json_sha256": hashlib.sha256(gb).hexdigest(),
            "demuxed": counts,
            "counted": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
    sg.write_json_atomic(GATE / FRAMECOUNTS, rec)
    if bad:
        for gid, seg, declared, got in bad:
            log(
                f"MISMATCH {gid} {seg}: game.json declares {declared}, clip holds {got}"
            )
        fail(f"PRECONDITION FAILED: {len(bad)} segment(s) do not hold their frames", 3)
    log(
        f"framecounts ok: {sum(len(r['demuxed']) for r in rec.values())} segments, 12 games"
    )


def ckpt_sha():
    """The current arm's PINNED checkpoint digest, after checking the file holds exactly it. The
    value returned is the constant, never a digest of whatever file is there: every record and the
    producer's --expect-ckpt-sha carry the pin, so a later swap is refused at load."""
    arm = next((k for k, (ck, _o) in ARMS.items() if ck == CKPT), None)
    if arm is None:
        fail(f"PRECONDITION FAILED: {CKPT} is no arm's checkpoint", 3)
    if not CKPT.exists():
        fail(f"PRECONDITION FAILED: missing {CKPT}", 3)
    pin = {"B": B_CKPT_SHA256, "A": A_CKPT_SHA256}[arm]
    got = sg.sha256_file(CKPT)
    if got != pin:
        fail(
            f"PRECONDITION FAILED: {CKPT} is {got[:12]}, not {arm}'s pinned checkpoint "
            f"{pin[:12]}",
            3,
        )
    return pin


def supersede(path: Path) -> None:
    """Move an output aside (never delete it); logged."""
    dst = path.with_name(f"{path.name}.superseded_{time.strftime('%Y%m%d_%H%M%S')}")
    path.replace(dst)
    log(f"SUPERSEDED {path.name} -> {dst.name}")


def dump_problems(dump: Path, gid: str) -> list[str]:
    """A candidate dump is usable only if it names this game and its truth went through the
    CURRENT exclusion list (its excluded_targets record)."""
    from training.data_prep import reference_label_dataset as dd

    pre, _h = sg.read_dump(dump)
    probs = []
    if pre.get("game_id") != gid:
        probs.append(f"names game {pre.get('game_id')!r}, not {gid}")
    try:
        dd.require_exclusion_record(pre.get("excluded_targets"), str(dump))
    except dd.ExcludedTargetError as e:
        probs.append(str(e))
    return probs


# fields a completion record adds to the inputs it was made with
PRODUCED = ("dump_sha256", "props_jsonl_sha256", "observed_device", "meta_sha256")


def done_path(gid: str) -> Path:
    """A game's completion record: written only after its dump was produced and checked."""
    return OUT / f"props_{gid}.done.json"


def produced_problems(gid: str, dump: Path, want: dict | None = None) -> list[str]:
    """Why ``dump`` is not the dump its producer recorded (empty: it is). Binds the dump's bytes
    (and B's proposals' bytes) to the inputs they were made with, so a swapped pickle of the
    same game, from another checkpoint or run, is refused."""
    dp = done_path(gid)
    if not dump.exists():
        return [f"{dump.name} missing"]
    if not dp.exists():
        return [
            f"no completion record {dp.name} (the dump was never recorded as produced)"
        ]
    rec = json.loads(dp.read_text(encoding="utf-8"))
    bound = {k: v for k, v in rec.items() if k not in PRODUCED}
    probs = []
    if want is not None and bound != want:
        probs.append("its completion record names other inputs")
    if bound.get("game_id") != gid:
        probs.append(f"its completion record is for {bound.get('game_id')!r}")
    if bound.get("checkpoint_sha256") != ckpt_sha():
        probs.append("made with another checkpoint")
    if rec.get("dump_sha256") != sg.dump_sha256(dump):
        probs.append("its bytes are not the ones its completion record names")
    if "props_jsonl_sha256" in rec:
        pj = OUT / f"props_{gid}.jsonl"
        if not pj.exists() or sg.sha256_file(pj) != rec["props_jsonl_sha256"]:
            probs.append("the proposals it was made from changed")
        else:
            # B: the device propose observed, not this wrapper's constant (Codex round 3 #5)
            seen, bad = sg.proposals_production(
                pj, DEVICE, DECODER, bound.get("checkpoint_sha256", "")
            )
            probs += bad
            if {k: rec.get(k) for k in seen} != seen:
                probs.append("its proposals' production record changed")
    return probs + dump_problems(dump, gid)


def coverage_problems(gid: str, d, dump: Path) -> list[str]:
    """Why ``dump`` cannot give this game's human-only labels: an in-play person label off its
    grid (the builder's own rule, sg.check_human_coverage over the strict halves). A dump that
    is otherwise current but made under an older frame rule is rebuilt here, not kept for the
    builder to refuse (Codex round 3 #8)."""
    from training.cli.clean_label_proposals import in_play_ranges

    gj = json.loads(
        (Path(d) / "game.json").read_text(encoding="utf-8", errors="ignore")
    )
    hb, hn = dd.load_human_labels(
        Path(d) / "ball_labels.jsonl",
        dd.seg_offsets(gj["segments"]),
        src="human",
        exclusions=dd.TargetExclusions(),
        game_id=gid,
    )
    pre, _h = sg.read_dump(dump)
    play = in_play_ranges(gj, 0.0)
    probs = []
    missing = sg.check_human_coverage(pre["ef"], hb, hn, play)
    if missing:
        probs.append(
            f"{len(missing)} in-play person labels off its grid (first {missing[:3]})"
        )
    extra = sg.out_of_play_grid(pre["ef"], play)
    if extra:
        probs.append(f"{len(extra)} grid frames out of play (first {extra[:3]})")
    return probs


def record_produced(gid: str, dump: Path, want: dict, props_jsonl: Path | None = None):
    rec = {**want, "dump_sha256": sg.dump_sha256(dump)}
    if props_jsonl is not None:
        seen, bad = sg.proposals_production(
            props_jsonl, DEVICE, DECODER, want["checkpoint_sha256"]
        )
        if bad:
            fail(f"ABORT {gid}: proposals not made as declared: " + "; ".join(bad))
        rec["props_jsonl_sha256"] = sg.sha256_file(props_jsonl)
        rec |= seen
    sg.write_json_atomic(done_path(gid), rec)


def supersede_dump(gid: str, dump: Path) -> None:
    for f in (dump, done_path(gid)):
        if f.exists():
            supersede(f)


def props_argv(ck: str, d, p: Path) -> list[str]:
    """B's propose command for one training game: candidates on every human-labelled frame."""
    return [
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
        "--game-dir",
        str(d),
        "--frames",
        "gt",
        "--floor",
        "0.05",
        "--tile",
        "560",
        "--out",
        str(p),
    ]


# every argument propose records for props_argv's command run elsewhere, plus --no-tf32 (an
# Ampere-or-later card would otherwise compute in TF32; the server's Pascal card has none):
# an imported run must have exactly these, and an argument not listed is refused, not ignored.
# game_dir and weights are the producing machine's paths, bound by content instead.
PROPS_IMPORT_ARGS = {
    "cmd": "propose",
    "labeler": "rfdetr",
    "frames": "gt",
    "burst": 1,
    "grid_anchor": "kickoff",
    "burst_step": 4,
    "ko_guard_s": 15.0,
    "target_frames": 0,
    "gt_frames_only": False,
    "span_lo": 0,
    "span_hi": 10**9,
    "allow_partial_checkpoint": False,
    "variant": "Small",
    "stride": 20,
    "max_frames": None,
    "tile": 560,
    "overlap": 64,
    "scale": 1.0,
    "batch": 8,
    "floor": 0.05,
    "top_k": 20,
    "no_hwaccel": True,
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
PROPS_PATH_ARGS = ("game_dir", "weights", "expect_weights_sha")


def produced_on_path(gid: str) -> Path:
    return OUT / f"props_{gid}.produced_on.json"


def imported_props_ok(gid: str, p: Path, ck: str) -> bool:
    """Whether ``p`` is an import (import_props) that still verifies. An import record whose
    proposals no longer verify is refused, never re-proposed over (propose would resume a file
    another machine made)."""
    po = produced_on_path(gid)
    if not po.exists():
        return False
    rec = json.loads(po.read_text(encoding="utf-8"))
    _seen, bad = sg.proposals_production(p, DEVICE, DECODER, ck)
    if not p.exists() or rec.get("jsonl_sha256") != sg.sha256_file(p) or bad:
        fail(
            f"ABORT {gid}: the imported proposals do not verify: {bad or 'bytes changed'}"
        )
    return True


def import_props(src_dir: str, device_name: str) -> None:
    """Adopt B's training-game proposals (008b: ``props_argv`` plus --no-tf32) made on another
    GPU (EXP-BALL-79 amendment 2026-12-06 ~21:25). Every one of the 12 games must be in
    ``src_dir`` as ``props_<gid>.jsonl`` + ``.meta.json``: a complete propose run with exactly
    PROPS_IMPORT_ARGS, from B's pinned checkpoint on a cuda device with the software decoder, on
    this machine's game.json, human-labelled frames and recordings (by content). All are checked
    before any is copied in; a refusal copies nothing (exit 3). Each is recorded as a fresh
    ``props`` input record plus ``props_<gid>.produced_on.json`` (the GPU); ``props`` then makes
    the dumps and labels from them here, on the CPU, as for its own proposals."""
    from training.cli import clean_label_proposals as clp  # noqa: PLC0415

    if not device_name.strip():
        fail("import-props needs the producing GPU's name")
    gs = games()
    ck = ckpt_sha()
    src = Path(src_dir)
    staged = []
    for gid, d, _n in gs:
        jl, mp = src / f"props_{gid}.jsonl", src / f"props_{gid}.jsonl.meta.json"
        if not jl.exists() or not mp.exists():
            fail(f"PRECONDITION FAILED: {jl} or its meta missing", 3)
        meta = json.loads(mp.read_text(encoding="utf-8"))
        args = meta.get("args") or {}
        probs = [
            f"{k}={args.get(k, '(absent)')!r}, the import requires {v!r}"
            for k, v in PROPS_IMPORT_ARGS.items()
            if k not in args or args[k] != v
        ]
        probs += [
            f"argument {k}={args[k]!r} is not one the import allows"
            for k in args
            if k not in PROPS_IMPORT_ARGS and k not in PROPS_PATH_ARGS
        ]
        if args.get("expect_weights_sha") != ck:
            probs.append("not run against B's pinned checkpoint digest")
        if meta.get("game_id") != gid:
            probs.append(f"game {meta.get('game_id')}")
        gdir = Path(d)
        gb = (gdir / "game.json").read_bytes()
        if meta.get("game_json_sha256") != hashlib.sha256(gb).hexdigest():
            probs.append("made on another game.json")
        segs = json.loads(gb.decode("utf-8", errors="ignore"))["segments"]
        balls, novis = clp.human_gt(gdir, dd.seg_offsets(segs))
        frames = sorted(set(balls) | set(novis))
        if (
            meta.get("frames_sha256")
            != hashlib.sha256(json.dumps(frames).encode()).hexdigest()
        ):
            probs.append(
                "made on other frames than this machine's human-labelled frames"
            )
        here = clp.segment_identities(gdir, segs)
        theirs = meta.get("segments") or {}
        if theirs != here:
            diff = sorted(
                k for k in set(here) | set(theirs) if theirs.get(k) != here.get(k)
            )
            probs.append(f"made from other recordings of segments {diff[:5]}")
        if meta.get("legacy_resumed"):
            probs.append("a legacy resume")
        _seen, bad = sg.proposals_production(jl, DEVICE, DECODER, ck)
        probs += bad
        if probs:
            fail(f"PRECONDITION FAILED: import {jl.name}: " + "; ".join(probs), 3)
        staged.append((gid, jl, mp))
    for gid, jl, mp in staged:
        p = OUT / f"props_{gid}.jsonl"
        for f in (
            p,
            Path(str(p) + ".meta.json"),
            OUT / f"props_{gid}.inputs.json",
            OUT / f"cands_{gid}.pkl",
            done_path(gid),
            produced_on_path(gid),
        ):
            if f.exists():
                supersede(f)
        shutil.copyfile(jl, p)
        shutil.copyfile(mp, Path(str(p) + ".meta.json"))
        seen, bad = sg.proposals_production(p, DEVICE, DECODER, ck)
        if bad:
            fail(f"ABORT {gid}: the copy does not verify: " + "; ".join(bad))
        sg.write_json_atomic(OUT / f"props_{gid}.inputs.json", props_want(gid, ck))
        sg.write_json_atomic(
            produced_on_path(gid),
            {
                "gpu": device_name,
                "observed_device": seen["observed_device"],
                "jsonl_sha256": sg.sha256_file(p),
            },
        )
        log(f"IMPORT {gid}: {p.name} from {src} (made on {device_name})")
    log("DONE import-props")


def props_want(gid: str, ck: str) -> dict:
    return {
        "game_id": gid,
        "checkpoint_sha256": ck,
        "tile": 560,
        "floor": 0.05,
        "decoder": DECODER,
        "device": DEVICE,
    }


def props():
    gs = games()
    ck = ckpt_sha()
    log(
        f"props: {len(gs)} training games, {sum(g[2] for g in gs)} human ball labels, "
        f"checkpoint {ck[:12]}: {[g[0] for g in gs]}"
    )
    for gid, d, _n in gs:
        p = OUT / f"props_{gid}.jsonl"
        dump = OUT / f"cands_{gid}.pkl"
        rec = OUT / f"props_{gid}.inputs.json"
        want = props_want(gid, ck)
        if rec.exists():
            have = json.loads(rec.read_text(encoding="utf-8"))
            if have != want:
                # proposals resume from what is already written: never mix two checkpoints
                fail(
                    f"ABORT {gid}: existing proposals were made with {have}, not {want}"
                )
        elif p.exists() or dump.exists():
            fail(f"ABORT {gid}: {p.name}/{dump.name} exist with no input record")
        else:
            sg.write_json_atomic(rec, want)
        if dump.exists():
            why = produced_problems(gid, dump, want) or coverage_problems(gid, d, dump)
            if why:
                log(f"dump {gid}: not reusable ({'; '.join(why)})")
                supersede_dump(gid, dump)
        if not dump.exists():
            if imported_props_ok(gid, p, ck):
                # made on another GPU and imported (import_props): no propose here
                log(f"props {gid}: imported proposals, verified, kept")
            else:
                # propose resumes from the frames it already wrote, so an interrupted run
                # continues
                run(props_argv(ck, d, p), f"props_{gid}")
            tmp = dump.with_name(dump.name + ".tmp")
            run(
                [
                    "training.cli.eval_detector",
                    "--cands-jsonl",
                    str(p),
                    "--game-dir",
                    str(d),
                    "--gt-frames-only",
                    "--also-novis",
                    "--stride",
                    "1",
                    "--dump-cands",
                    str(tmp),
                    "--no-infield-gate",
                    "--no-size-gate",
                    "--span-lo",
                    "0",
                    "--span-hi",
                    "1000000000",
                    "--max-frames",
                    "1000000000",
                ],
                f"dump_{gid}",
                env={"CUDA_VISIBLE_DEVICES": ""},
            )
            tmp.replace(dump)
            probs = dump_problems(dump, gid)
            if probs:
                fail(f"ABORT {gid}: the new dump is not usable: " + "; ".join(probs))
            record_produced(gid, dump, want, props_jsonl=p)
        probs = produced_problems(gid, dump, want)
        if probs:
            fail(f"ABORT {gid}: " + "; ".join(probs))
        ensure_labels(gid, d, dump)
    log("DONE props")


def props_a() -> None:
    """Arm A's candidates, made fresh by A's own producer (eval_detector --ckpt on every
    human-labelled frame), each bound to A's checkpoint and the current exclusion list. Dumps
    from before (no input record, or a stale exclusion record) are moved aside, never reused."""
    gs = games()
    ck = ckpt_sha()
    log(f"props A: {len(gs)} training games, checkpoint {ck[:12]}")
    for gid, d, _n in gs:
        dump = OUT / f"cands_{gid}.pkl"
        rec = OUT / f"props_{gid}.inputs.json"
        want = {
            "game_id": gid,
            "checkpoint_sha256": ck,
            "producer": "eval_detector --ckpt",
            "decoder": DECODER,
            "device": DEVICE,
        }
        have = json.loads(rec.read_text(encoding="utf-8")) if rec.exists() else None
        why = []
        if dump.exists():
            if have is None:
                why = ["no input record"]
            elif have != want:
                why = ["made with other inputs"]
            else:
                why = produced_problems(gid, dump, want) or coverage_problems(
                    gid, d, dump
                )
        if why:
            log(f"dump {gid}: not reusable ({'; '.join(why)})")
            supersede_dump(gid, dump)
            if rec.exists():
                supersede(rec)
        if not dump.exists():
            sg.write_json_atomic(rec, want)
            tmp = dump.with_name(dump.name + ".tmp")
            run(
                [
                    "training.cli.eval_detector",
                    "--ckpt",
                    str(CKPT),
                    # the model loads the bytes ckpt_sha() checked, from memory
                    "--expect-ckpt-sha",
                    ck,
                    *(["--require-cuda"] if DEVICE == "cuda" else []),
                    "--no-hwaccel",
                    "--game-dir",
                    str(d),
                    "--gt-frames-only",
                    "--also-novis",
                    "--dump-cands",
                    str(tmp),
                    "--no-infield-gate",
                    "--no-size-gate",
                    "--span-lo",
                    "0",
                    "--span-hi",
                    "1000000000",
                    "--max-frames",
                    "1000000000",
                ],
                f"dump_{gid}",
            )
            tmp.replace(dump)
            probs = dump_problems(dump, gid)
            if probs:
                fail(f"ABORT {gid}: the new dump is not usable: " + "; ".join(probs))
            record_produced(gid, dump, want)
        probs = produced_problems(gid, dump, want)
        if probs:
            fail(f"ABORT {gid}: " + "; ".join(probs))
        ensure_labels(gid, d, dump)
    log("DONE props A")


def build_labels(gid, d, dump, out: Path, logdir: Path | None = None) -> None:
    """The guarded human-only label builder, with the one recipe every label file is made by."""
    run(
        [
            "training.cli.build_selector_labels",
            "--dump",
            str(dump),
            "--game-dir",
            str(d),
            "--out",
            str(out),
            "--human-only",
            "--gold-weight",
            "20.0",
        ],
        f"labels_{gid}",
        env={"CUDA_VISIBLE_DEVICES": ""},
        **({"logdir": logdir} if logdir else {}),
    )


def check_labels_rederived(gid, d, dump, lab: Path, workdir: Path) -> tuple[Path, str]:
    """Codex V5: the trainer trusts a label file's targets once its digests match. Rebuild the
    targets from the dump and the person-made labels into ``workdir`` and require the label
    table to be identical, so an edited target (a candidate turned into a target) is refused.
    Returns the rebuilt file and the sha256 of its bytes: the trainer is given THAT file (this
    step made it, in the run's own dir) and must record exactly those bytes, so a label file
    replaced after the comparison is never what it trains on."""
    again = workdir / f"rederived_{gid}.json"
    if again.exists():
        again.replace(
            again.with_name(f"{again.name}.superseded_{time.strftime('%H%M%S')}")
        )
    build_labels(gid, d, dump, again, logdir=workdir)
    have = json.loads(lab.read_text(encoding="utf-8")).get("labels")
    wb = again.read_bytes()  # one read: the bytes compared are the bytes bound
    want = json.loads(wb).get("labels")
    if have != want:
        fail(
            f"ABORT {gid}: {lab.name}'s targets are not the ones its dump and person-made "
            f"labels give (rebuilt in {again})"
        )
    return again, hashlib.sha256(wb).hexdigest()


def ensure_labels(gid, d, dump) -> None:
    """(Re)build a game's human-only selector labels with the guarded builder unless the existing
    file is already bound to this dump, this game and human-only labels."""
    lab = OUT / f"sel_labels_{gid}_humanonly.json"

    def problems():
        payload = json.loads(lab.read_text(encoding="utf-8"))
        pre, h = sg.read_dump(dump)
        return sg.check_label_payload(
            payload,
            dump,
            human_only=True,
            dump_hash=h,
            dump_game_id=sg.dump_identity(pre, payload),
            labels_digest=sg.current_human_labels_digest(d),
        )

    stale = problems() if lab.exists() else ["missing"]
    if stale:
        log(f"labels {gid}: (re)build ({'; '.join(stale)})")
        if lab.exists():
            lab.replace(
                lab.with_name(f"{lab.name}.superseded_{time.strftime('%Y%m%d_%H%M%S')}")
            )
        build_labels(gid, d, dump, lab)
        probs = problems()
        if probs:
            fail(f"ABORT labels {gid}: " + "; ".join(probs))


def a_selector() -> Path:
    """A's published selector, the file 052's gate_run reads (OUT is A's dir under --arm A)."""
    return OUT / "selector_humanonly_A.npz"


A_STAGED_NAME = "selector_humanonly_A_window_ko.npz"


def a_complete() -> Path:
    """A's completion record, beside A's published selector."""
    return ARMS["A"][1] / "selector_humanonly_A.complete.json"


def rebuild_a() -> None:
    """One locked rebuild of A's selector; the completion record is withdrawn before the
    published file changes and written only after it verifies."""
    lock = OUT / "rebuild.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        fail(
            f"PRECONDITION FAILED: {lock} exists (another rebuild is running, or one died)",
            3,
        )
    os.write(fd, f"{os.getpid()} {time.strftime('%Y-%m-%d %H:%M:%S')}".encode())
    os.close(fd)
    try:
        _rebuild_a()
    finally:
        lock.unlink()


def verify_a_problems() -> list[str]:
    """A's published selector must be the one its completion record names, from a run whose
    staged export it equals, trained on the current checkpoint, and loadable by the product."""
    if not a_complete().exists():
        return [f"no completion record {a_complete()}"]
    r = json.loads(a_complete().read_text(encoding="utf-8"))
    dst, staged = Path(r.get("selector", "")), Path(r.get("selector_source", ""))
    probs = []
    if r.get("lineage") != dd.CLEAN:
        # trained before a lineage bump: its labels may hold what the bump excludes
        probs.append(f"published under lineage {r.get('lineage')!r}, not {dd.CLEAN}")
    if r.get("excluded_targets_sha256") != dd.default_exclusions().sha256:
        probs.append("published under another exclusion list than the current one")
    # only the canonical files count: 052's gate_run reads a_selector(), and the staged export
    # must be this run's own (a record naming any two matching files proves nothing)
    run_id = str(r.get("run_id") or "")
    if dst != a_selector():
        probs.append(f"the record names {dst}, not the published {a_selector()}")
    if not run_id or staged != OUT / "runs" / run_id / A_STAGED_NAME:
        probs.append(
            f"the record's staged export {staged} is not runs/{run_id}/{A_STAGED_NAME}"
        )
    if probs:
        return probs
    for p in (dst, staged):
        if not p.exists():
            probs.append(f"{p} missing")
        elif sg.sha256_file(p) != r.get("selector_sha256"):
            probs.append(f"{p} does not match run {r.get('run_id')}")
    if staged.parent.name != r.get("run_id"):
        probs.append(f"{staged} is not in run {r.get('run_id')}")
    if r.get("checkpoint_sha256") != ckpt_sha():
        probs.append("A's checkpoint changed since the run")
    if not probs:
        try:
            validate_export(dst, A_RECIPE)
        except SystemExit as e:
            probs.append(str(e))
    return probs


def _rebuild_a() -> None:
    props_a()
    run_id = f"{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"
    run_dir = OUT / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    staged = run_dir / A_STAGED_NAME
    train(
        argparse.Namespace(
            out=str(staged), exclude=None, eval_game=ALLOWLIST[0], knockouts=A_RECIPE
        )
    )
    dst = a_selector()
    # withdraw the old record first: no record may name a file that is about to change
    if a_complete().exists():
        a_complete().replace(
            a_complete().with_name(f"{a_complete().name}.superseded_{run_id}")
        )
    if dst.exists():
        shutil.copyfile(dst, dst.with_name(f"{dst.name}.superseded_{run_id}"))
    tmp = dst.with_name(f"{dst.name}.{run_id}.tmp")
    shutil.copyfile(staged, tmp)
    os.replace(tmp, dst)
    if sg.sha256_file(dst) != sg.sha256_file(staged):
        fail(f"ABORT {dst} does not match the staged export")
    sg.write_json_atomic(
        a_complete(),
        {
            "run_id": run_id,
            "selector": str(dst),
            "selector_sha256": sg.sha256_file(dst),
            "selector_source": str(staged),
            "recipe": "window_ko",
            "size_unknown": True,
            "checkpoint_sha256": ckpt_sha(),
            # the label lineage A's selector was trained under (the trainer requires dd.CLEAN)
            "lineage": dd.CLEAN,
            # the exclusion list its labels went through: a list change that does not bump the
            # lineage still makes this publication stale (Codex round 4 (2))
            "excluded_targets_sha256": dd.default_exclusions().sha256,
            "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
    )
    probs = verify_a_problems()
    if probs:
        a_complete().replace(
            a_complete().with_name(f"{a_complete().name}.failed_{run_id}")
        )
        fail("ABORT A's published selector does not verify: " + "; ".join(probs))
    log(f"PUBLISHED {dst} from run {run_id}")


def validate_export(npz: Path, knockouts) -> None:
    """Load the export with the product's loader and check its feature mask is the recipe's."""
    import numpy as np

    from training.world_model.selector_features import feature_mask
    from video_grouper.inference.ball_selector import load_selector

    net = load_selector(npz)
    want = np.asarray(feature_mask(list(knockouts)), bool)
    keep = np.asarray(net.keep, bool)
    if (
        len(keep) < len(want)
        or not np.array_equal(keep[: len(want)], want)
        or keep[len(want) :].any()
    ):
        fail(
            f"ABORT {npz}: exported keep mask does not match knockouts {list(knockouts)}"
        )


def train(a):
    gs = games()
    ck = ckpt_sha()
    out = Path(a.out)
    if out.exists():
        fail(f"ABORT {out} exists: every training writes a fresh path")
    if a.exclude is not None and a.exclude not in ALLOWLIST:
        fail(f"ABORT --exclude {a.exclude} is not an allowlisted game")
    if a.eval_game not in ALLOWLIST or a.eval_game == a.exclude:
        fail(f"ABORT --eval-game {a.eval_game} must be a training game of this run")
    pairs = []
    expect: dict[
        str, tuple[str, str]
    ] = {}  # game -> (dump sha256, labels sha256) checked
    out.parent.mkdir(parents=True, exist_ok=True)
    for gid, gdir, _n in gs:
        if gid == a.exclude:
            continue
        dump, lab = OUT / f"cands_{gid}.pkl", OUT / f"sel_labels_{gid}_humanonly.json"
        rec = OUT / f"props_{gid}.inputs.json"
        if not (dump.exists() and lab.exists() and rec.exists()):
            fail(
                f"PRECONDITION FAILED: {dump.name} / {lab.name} / {rec.name} missing (run props)",
                3,
            )
        if json.loads(rec.read_text(encoding="utf-8")).get("checkpoint_sha256") != ck:
            fail(f"ABORT {gid}: candidates were made with another checkpoint")
        probs = produced_problems(gid, dump)
        if probs:
            fail(f"ABORT {gid}: {dump.name}: " + "; ".join(probs))
        lab_run, lab_sha = check_labels_rederived(gid, gdir, dump, lab, out.parent)
        # the dump's bytes as its completion record names them (produced_problems checked)
        expect[gid] = (
            json.loads(done_path(gid).read_text(encoding="utf-8"))["dump_sha256"],
            lab_sha,
        )
        pairs.append(f"{dump};{lab_run}")
    out.parent.mkdir(parents=True, exist_ok=True)
    allow = out.with_name(out.stem + ".allowlist.json")
    sg.write_json_atomic(allow, {"games": list(ALLOWLIST)})
    pt = out.with_suffix(".pt")
    env = {"CUDA_VISIBLE_DEVICES": ""}
    ko = ["--knockouts", *a.knockouts] if a.knockouts else []
    fold = ["--exclude-game", a.exclude] if a.exclude else []
    run(
        [
            "training.cli.kill_test_selector",
            "--train",
            *pairs,
            "--eval",
            str(OUT / f"cands_{a.eval_game}.pkl"),
            "--save-net",
            str(pt),
            "--require-human-only",
            # the product's ball_select passes no blob size to the selector by default
            # (select_use_blob_size=False): train on what it will see
            "--size-unknown",
            "--allowlist",
            str(allow),
            *fold,
            *ko,
        ],
        f"train_{out.stem}",
        env,
        logdir=out.parent,
    )
    tmp = out.with_name(out.stem + ".tmp.npz")
    run(
        ["training.cli.export_ball_selector", "--pt", str(pt), "--out", str(tmp)],
        f"export_{out.stem}",
        env,
        logdir=out.parent,
    )
    validate_export(tmp, a.knockouts)
    # the trainer's own record of the bytes it trained on (one read each), not a re-hash here
    inputs = json.loads(Path(str(pt) + ".inputs.json").read_text(encoding="utf-8"))
    if sorted(inputs["games"]) != sorted(g for g in ALLOWLIST if g != a.exclude):
        fail(f"ABORT {out}: trained on {sorted(inputs['games'])}, not the fold's games")
    labels = {g: v["labels_sha256"] for g, v in inputs["games"].items()}
    dumps = {g: v["dump_sha256"] for g, v in inputs["games"].items()}
    # what the trainer read must be the bytes checked here: a file replaced between the check
    # and the trainer's read is refused (Codex round 3 V5)
    got = {g: (dumps[g], labels[g]) for g in labels}
    if got != expect:
        bad = sorted(g for g in set(got) | set(expect) if got.get(g) != expect.get(g))
        fail(f"ABORT {out}: the trainer read other bytes than were checked for {bad}")
    tmp.replace(out)
    sg.write_json_atomic(
        out.with_name(out.stem + ".record.json"),
        {
            "npz_sha256": sg.sha256_file(out),
            "checkpoint_sha256": ck,
            "excluded": a.exclude,
            "knockouts": list(a.knockouts),
            "games": sorted(labels),
            "labels_sha256": labels,
            "dumps_sha256": dumps,
            "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
    )
    log(f"DONE train {out} (excluded {a.exclude}, knockouts {a.knockouts or 'none'})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "mode",
        choices=("props", "train", "rebuild", "verify", "framecounts", "import-props"),
    )
    ap.add_argument("--src", help="import-props: the directory of imported proposals")
    ap.add_argument("--gpu", help="import-props: the producing GPU's name")
    ap.add_argument("--arm", choices=("A", "B"), default="B")
    ap.add_argument("--exclude", default=None)
    ap.add_argument("--out", default=None, help="train: a fresh .npz path (required)")
    ap.add_argument("--eval-game", default=None)
    # feature families dropped in training AND at inference (the exported keep mask); 'window' =
    # cont_p1/m1/p2/m2, which on labelled-frame-only dumps measure the next LABELLED frame
    # (2026-12-05, recipe rule in EXP-BALL-79)
    ap.add_argument("--knockouts", nargs="*", default=[])
    a = ap.parse_args()
    set_arm(a.arm)
    if a.mode == "framecounts":
        framecounts()
    elif a.mode == "import-props":
        if a.arm != "B" or not a.src or not a.gpu:
            ap.error("import-props is arm B's and needs --src and --gpu")
        import_props(a.src, a.gpu)
    elif a.mode == "props":
        props() if a.arm == "B" else props_a()
    elif a.mode == "verify":
        if a.arm != "A":
            ap.error("verify here is arm A's (arm B: b_arm.py verify)")
        probs = verify_a_problems()
        if probs:
            fail("PRECONDITION FAILED: A's selector: " + "; ".join(probs), 3)
        log(
            f"VERIFY ok: {json.loads(a_complete().read_text(encoding='utf-8'))['run_id']}"
        )
    elif a.mode == "rebuild":
        if a.arm != "A":
            ap.error("rebuild is arm A's (arm B is chosen and published by b_arm.py)")
        rebuild_a()
    else:
        if not a.out or not a.eval_game:
            ap.error("train needs --out and --eval-game")
        train(a)
