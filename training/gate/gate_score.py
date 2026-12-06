"""Release-gate scoring (CPU). Every 10 min: score each model x game whose chain is complete and
bound (chain_inputs.json) and whose truth set has 200 labels; log SCORE and POOLED lines.

Every score is bound to its inputs (training/cli/gate_verdict.py): the truth manifest and labels,
each half's detections, detector, selector, camera path and step settings. On every pass the
inputs are recomputed; a score whose inputs changed is moved to scores/stale/<ts>/ (never
deleted) and re-scored. A verdict needs exactly one valid score per approved holdout, read from
inside each file. Only a selectable arm (B_selB; A_selA is information-only, DECISIONS round-12 block) can get PASS_<model>: a JSON flag with
the per-game k/n, the fingerprints and this scorer's sha256, written when the pooled in-frame
share over exactly the three validated holdouts is >= 0.90 (DECISIONS 2026-12-04, confirmed by
Mark 2026-12-05). The flag is the ACCURACY gate only. The Wilson 95% interval and the
information-only arms are logged for information. Runs until B and B_selB are scored."""

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

# the checkout this file is in: its own gate_verdict, never another copy
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.cli import gate_verdict as gv  # noqa: E402

GATE = Path(r"G:\pipeline_work\test\gate")
# the checkout this file is in (training/gate/<this>.py): the code that runs is the code
# the queue item pinned, never a separate copy
REPO = Path(__file__).resolve().parents[2]
PY = r"G:\pipeline_work\test\cleanlab\repo\.venv\Scripts\python.exe"
LOG = GATE / "gate_score.log"
CLIPS, CHAIN, SCORES = GATE / "clips", GATE / "chain", GATE / "scores"
FL = Path(r"D:\training_data\far_label")
MODELS = (
    "B",
    "B_cal",
    "B_selB",
    "C",
    "champion",
    "A_v7",
    "A_selA",
    "B_heur",
    "B_selB_z100",
    "B_selB_z110",
    "B_selB_z120",
)
# Only these arms can pass (write PASS_<model>, which also skips arm A's gate run): the release
# model must be clean end to end (Mark 2026-12-05), and selector v7 was not trained on clean labels.
# Every other model is scored for information only: B (raw + v7, known-invalid), B_cal (v7),
# champion (the current model + v7, the baseline; Niagara and Chili only), A_v7 (v7), C (v7;
# fallback, re-arm if needed), B_heur (no learned selector) and B_selB_z* (zoom_scale curve).
# A_selA is information-only until A is retrained (DECISIONS, round-12 block, 2026-12-06)
SELECTABLE = ("B_selB",)
INFO_ONLY = tuple(m for m in MODELS if m not in SELECTABLE)
GAMES = [
    (
        "heat__2026.05.31_vs_Spencerport_gold_2_away",
        r"F:\Heat_2012s\2026.05.31 - vs Spencerport gold 2 (away)",
    ),
    (
        "heat__2026.07.12_vs_Niagara_Falls_Soccer_Club_away",
        r"F:\Heat_2012s\2026.07.12 - vs Niagara Falls Soccer Club (away)",
    ),
    (
        "heat__2026.07.06_vs_Chili_Vortex_away",
        r"F:\Heat_2012s\2026.07.06 - vs Chili Vortex (away)",
    ),
]
assert tuple(g for g, _ in GAMES) == gv.GAME_IDS and SELECTABLE == gv.SELECTABLE
GDIR = dict(GAMES)
INPUTS_FOR = gv.gate_inputs_for(CHAIN, CLIPS, FL, GDIR)
SCORER_SHA = gv.sha256_json(
    {
        "gate_score": gv.sha256_file(__file__),
        "gate_verdict": gv.sha256_file(gv.__file__),
    }
)
ENV = {
    **os.environ,
    "PYTHONPATH": str(REPO),
    "PYTHONIOENCODING": "utf-8",
    "PYTHONUTF8": "1",
    "CUDA_VISIBLE_DEVICES": "",
}
SCORES.mkdir(parents=True, exist_ok=True)


def log(m):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {m}\n")


def truth_state(gid):
    """The game's truth record, read exactly as render_gate score reads it (load_truth_set
    with the game's segments). Scored when ``release_truth_problem`` is None: the 200-frame
    sample with a verdict on every frame (DECISIONS 2026-12-04; not-visible and out-of-play
    are reported, not scored). No labels yet, or none with a ball point yet: ``{}`` (wait).
    Any other refusal: None (held, never scored)."""
    from training.cli.render_gate import load_truth_set  # noqa: PLC0415

    gj = json.loads(
        (Path(GDIR[gid]) / "game.json").read_text(encoding="utf-8", errors="ignore")
    )
    try:
        return load_truth_set(FL / gv.truth_set_name(gid), gid, gj["segments"], gj=gj)[
            1
        ]
    except SystemExit as e:
        if "no labels.json" in str(e) or "none scorable" in str(e):
            return {}
        once(("badtruth", gid, str(e)), f"HOLD truth {gid}: {e}")
        return None


def truth_labels_sha(gid):
    p = FL / gv.truth_set_name(gid) / "labels.json"
    return gv.sha256_file(p) if p.exists() else None


def parked(failed: Path, gid, cur) -> bool:
    """A failed score is not retried while both what it was started on are unchanged: the
    truth labels (read BEFORE the score started, so a correction saved mid-score re-opens it)
    and the chain fingerprint ``cur`` (a re-run chain re-opens it). Codex round 4 (7)."""
    try:
        rec = json.loads(failed.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        rec = {}
    if (
        rec.get("truth_labels_sha256") == truth_labels_sha(gid)
        and rec.get("inputs") == cur
    ):
        return True
    failed.replace(
        failed.with_name(f"{failed.name}.superseded_{time.strftime('%Y%m%d_%H%M%S')}")
    )
    log(f"RETRY {failed.name}: its truth or chain changed since it failed")
    return False


def chain_wds(model, gid):
    wds = gv.half_dirs(CHAIN, model, gid)  # both halves, by name
    return wds if all((w / "camera_path.json").exists() for w in wds) else None


def gpu_queue_running():
    r = subprocess.run(
        ["powershell", "-NoProfile", "-Command", "(Get-ScheduledTask gpu_queue).State"],
        capture_output=True,
        text=True,
    )
    return r.stdout.strip() == "Running"


log(f"START scorer (sha {SCORER_SHA[:12]}; verdict module {gv.__file__})")
said = set()


def once(key, msg):
    """Log a line once per distinct state, so a 10-min loop does not repeat itself."""
    if key not in said:
        said.add(key)
        log(msg)


def set_aside(names, why):
    d = SCORES / "stale" / time.strftime("%Y%m%d_%H%M%S")
    d.mkdir(parents=True, exist_ok=True)
    for name in names:
        os.replace(SCORES / name, d / name)
        log(f"STALE {name} -> {d.name}: {why}")


def score_one(model, gid, cur):
    started_on = truth_labels_sha(gid)  # before the score reads anything
    out = SCORES / gv.score_filename(model, gid)
    tmp = SCORES / (out.name + ".tmp")
    wds = gv.half_dirs(CHAIN, model, gid)
    lf = GATE / "logs" / f"score_{model}_{gid}.log"
    lf.parent.mkdir(exist_ok=True)
    with open(lf, "w", encoding="utf-8") as fh:
        r = subprocess.run(
            [
                PY,
                "-u",
                "-m",
                "training.cli.render_gate",
                "score",
                "--game-dir",
                GDIR[gid],
                "--truth-dir",
                str(FL / gv.truth_set_name(gid)),
                "--work-dir",
                *map(str, wds),
                "--model",
                model,
                "--out",
                str(tmp),
            ],
            cwd=REPO,
            env=ENV,
            stdout=fh,
            stderr=subprocess.STDOUT,
        )
    if r.returncode != 0:
        log(
            f"FAIL score {model} {gid} rc={r.returncode} (see {lf}); not retried until its "
            "truth changes"
        )
        out.with_suffix(".failed").write_text(
            json.dumps(
                {"rc": r.returncode, "truth_labels_sha256": started_on, "inputs": cur}
            )
        )
        tmp.unlink(missing_ok=True)
        return False
    after = INPUTS_FOR(model, gid)
    if after != cur:
        log(
            f"RESCORE {model} {gid}: inputs changed while scoring ({gv.describe_mismatch(cur, after or {})})"
        )
        tmp.unlink(missing_ok=True)
        return False
    rec = json.loads(tmp.read_text(encoding="utf-8"))
    if rec.get("model") != model or rec.get("game_id") != gid:
        log(
            f"FAIL score {model} {gid}: output names {rec.get('model')}/{rec.get('game_id')}"
        )
        tmp.unlink(missing_ok=True)
        return False
    # the child's own fingerprint is kept, never overwritten: it must be the one this parent
    # computed before and after scoring, or the score was made from other inputs (round-7
    # review V2)
    if rec.get("inputs") != cur:
        log(
            f"FAIL score {model} {gid}: the scorer's fingerprint is not the parent's "
            f"({gv.describe_mismatch(cur, rec.get('inputs') or {})})"
        )
        tmp.unlink(missing_ok=True)
        return False
    rec["scorer_sha256"] = SCORER_SHA
    tmp.write_text(json.dumps(rec, indent=1))
    os.replace(tmp, out)
    log("SCORE " + lf.read_text(encoding="utf-8").strip().splitlines()[-1])
    return True


def wilson(k, n, z=1.96):
    p = k / n
    mid, half = (
        p + z * z / (2 * n),
        z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)),
    )
    return (mid - half) / (1 + z * z / n), (mid + half) / (1 + z * z / n)


done = {}
while True:
    for model in MODELS:
        sel, v, cur = gv.evaluate(model, SCORES, INPUTS_FOR)
        if sel.stale:
            set_aside(sel.stale, "inputs changed or unbound; re-scoring")
            sel, v, cur = gv.evaluate(model, SCORES, INPUTS_FOR)
        new = False
        for gid in gv.GAME_IDS:
            if gid in sel.valid or cur[gid] is None:
                continue
            out = SCORES / gv.score_filename(model, gid)
            if out.with_suffix(".failed").exists() and parked(
                out.with_suffix(".failed"), gid, cur[gid]
            ):
                continue
            if out.exists():
                once(
                    ("problem", model, gid, tuple(sel.problems)),
                    f"HOLD {model} {gid}: an invalid score is in place; not overwriting it: {sel.problems}",
                )
                continue
            from training.cli.render_gate import release_truth_problem  # noqa: PLC0415

            rec = truth_state(gid)
            if rec is None:
                continue  # refused truth rows: logged (HOLD), never scored
            why = release_truth_problem(rec) if rec else "no ball point labelled yet"
            if why:
                once(
                    ("wait", model, gid, why),
                    f"WAIT labels {gid}: {why} ({model} chain ready and bound)",
                )
                continue
            new = score_one(model, gid, cur[gid]) or new
        if new:
            sel, v, cur = gv.evaluate(model, SCORES, INPUTS_FOR)
        if v["n"]:
            lo, hi = wilson(v["k"], v["n"])
            once(
                ("pooled", model, v["k"], v["n"], len(v["games"])),
                f"POOLED {model}: {v['k']}/{v['n']} = {v['k'] / v['n']:.3f} in frame over {len(v['games'])} valid "
                f"holdouts (Wilson 95% {lo:.3f}-{hi:.3f}, information only)",
            )
        if v["complete"]:
            once(
                ("verdict", model, v["k"], v["n"], v["passes"]),
                f"VERDICT {model}: {'PASS' if v['passes'] else 'no pass'} ({'; '.join(v['reasons']) or 'pooled >= 0.90'})",
            )
        elif sel.problems:
            once(
                ("noverdict", model, tuple(sel.problems)),
                f"NO VERDICT {model}: {'; '.join(sel.problems)}",
            )
        flag = GATE / f"PASS_{model}"
        if v["passes"]:
            ok, why = (
                gv.check_flag_file(flag, SCORES, INPUTS_FOR)
                if flag.exists()
                else (False, "absent")
            )
            if not ok:
                body = gv.flag_payload(
                    v, cur, SCORER_SHA, time.strftime("%Y-%m-%d %H:%M:%S")
                )
                tmpf = GATE / f"PASS_{model}.tmp"
                tmpf.write_text(json.dumps(body, indent=1))
                if flag.exists():
                    os.replace(
                        flag,
                        GATE
                        / f"PASS_{model}.superseded_{time.strftime('%Y%m%d_%H%M%S')}",
                    )
                os.replace(tmpf, flag)
                log(
                    f"PASS {model} clears the ACCURACY gate: pooled {v['k']}/{v['n']} over the three holdouts "
                    f"(was: {why}). Release also needs the shipping configuration and Mark's review."
                )
        elif flag.exists():
            once(
                ("badflag", model, v["k"], v["n"]),
                f"FLAG {flag.name} is not backed by a passing verdict now; "
                "gate_run re-validates it and will ignore it",
            )
        done[model] = v["complete"]
    # never exits on its own (Codex round 4 (5): it exited once B and B_selB had verdicts
    # while 052 was held, and A's later chains had no scorer); stopped deliberately when the
    # gate is over
    time.sleep(600)
