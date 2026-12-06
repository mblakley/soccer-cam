"""EXP-BALL-78 runner: a selector trained only on human labels, on B's candidates.

Same recipe as EXP-BALL-73 (arm A), with B's gate checkpoint (gate/B_final) as the detector.
  props (GPU): B's candidates on every human-labelled frame (balls and not-visible) of the 12
               training games, at chain 2's tile geometry; human-only selector labels, each bound
               to its dump (dump_sha256) and game id.
  train (CPU): kill_test_selector on exactly the 12 allowlisted games, or 11 of them for a fold
               (--exclude), refusing any label file that is stale, unbound or not human-only; then
               export, and validate the export with the product loader. --eval-game is a training
               game's dump, a diagnostic only.
Never touches a release-gate game. Hard-fails on any step error.

Runs on the GPU server from the gate repo checkout: python training/gate/selB_run.py props"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

GATE = Path(r"G:\pipeline_work\test\gate")
REPO = GATE / "repo"
sys.path.insert(0, str(REPO))

from training.cli import selector_guard as sg  # noqa: E402

PY = r"G:\pipeline_work\test\cleanlab\repo\.venv\Scripts\python.exe"
CKPT = GATE / "B_final" / "checkpoint_best_ema.pth"
OUT = GATE / "selB"
LOG = OUT / "selB.log"
# The 12 training games of EXP-BALL-73 (reolink, field polygon, person-made ball labels, not held
# out). Discovery must find exactly these; anything else aborts.
ALLOWLIST = (
    "heat__2026.05.07_vs_Pittsford_Mustangs_away_18.28",
    "heat__2026.05.27_vs_Chili_Vortex_away",
    "heat__2026.05.28_vs_Fairport_away",
    "heat__2026.05.30_vs_Fairport_away",
    "heat__2026.05.30_vs_Western_NY_Flash_away",
    "heat__2026.06.01_vs_Pittsford_Mustangs_away",
    "heat__2026.06.04_vs_Irondequoit_away",
    "heat__2026.06.07_vs_BU15_-_Flaitz_away",
    "heat__2026.06.07_vs_Lakefront_SC_home",
    "flash__2026.03.21_vs_Cuyahoga_Valley_SA_home",
    "flash__2026.05.09_vs_Cleveland_Force_SC_White_home",
    "flash__2026.05.10_vs_Upper_90_FC_home",
)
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


def ckpt_sha():
    if not CKPT.exists():
        fail(f"PRECONDITION FAILED: missing {CKPT}", 3)
    return sg.sha256_file(CKPT)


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
        lab = OUT / f"sel_labels_{gid}_humanonly.json"
        rec = OUT / f"props_{gid}.inputs.json"
        want = {"game_id": gid, "checkpoint_sha256": ck, "tile": 560, "floor": 0.05}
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
        if not dump.exists():
            # propose resumes from the frames it already wrote, so an interrupted run continues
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
                ],
                f"props_{gid}",
            )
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
        stale = (
            sg.check_label_payload(
                json.loads(lab.read_text(encoding="utf-8")), dump, human_only=True
            )
            if lab.exists()
            else ["missing"]
        )
        if stale:
            log(f"labels {gid}: (re)build ({'; '.join(stale)})")
            run(
                [
                    "training.cli.build_selector_labels",
                    "--dump",
                    str(dump),
                    "--game-dir",
                    str(d),
                    "--out",
                    str(lab),
                    "--human-only",
                    "--gold-weight",
                    "20.0",
                ],
                f"labels_{gid}",
                env={"CUDA_VISIBLE_DEVICES": ""},
            )
            probs = sg.check_label_payload(
                json.loads(lab.read_text(encoding="utf-8")), dump, human_only=True
            )
            if probs:
                fail(f"ABORT labels {gid}: " + "; ".join(probs))
    log("DONE props")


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
    pairs, labels, dumps = [], {}, {}
    for gid, _d, _n in gs:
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
        pairs.append(f"{dump};{lab}")
        labels[gid], dumps[gid] = sg.sha256_file(lab), sg.dump_sha256(dump)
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
    ap.add_argument("mode", choices=("props", "train"))
    ap.add_argument("--exclude", default=None)
    ap.add_argument("--out", default=None, help="train: a fresh .npz path (required)")
    ap.add_argument("--eval-game", default=None)
    # feature families dropped in training AND at inference (the exported keep mask); 'window' =
    # cont_p1/m1/p2/m2, which on labelled-frame-only dumps measure the next LABELLED frame
    # (2026-12-05, recipe rule in EXP-BALL-79)
    ap.add_argument("--knockouts", nargs="*", default=[])
    a = ap.parse_args()
    if a.mode == "props":
        props()
    else:
        if not a.out or not a.eval_game:
            ap.error("train needs --out and --eval-game")
        train(a)
