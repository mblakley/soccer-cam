r"""Release-gate chains for ONE model, run as an item of the standing GPU queue
(the gpuq queue folder). Usage: gate_run.py {B|champion|C|B_cal|B_selB|B_heur|B_selB_zoom|A}. Active-play halves only,
product defaults, Spencerport first. Scoring is the separate CPU task gate_score.py, which writes
PASS_<model> (JSON) when a selectable arm's pooled in-frame point estimate over exactly the three
validated holdouts reaches 0.90. Arm A is skipped only when such a flag re-validates now (see
training/cli/gate_verdict.py). Every chain records its inputs and outputs in chain_inputs.json; a
finished chain is reused only if they still match (a legacy chain without the record is adopted
once, logged), and a mismatch hard-fails. Every output stays on disk. Every step hard-fails."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(r"G:/pipeline_work/test/gate/repo")))
from training.cli import gate_verdict as gv  # noqa: E402

GATE = Path(r"G:\pipeline_work\test\gate")
REPO = GATE / "repo"
PY = r"G:\pipeline_work\test\cleanlab\repo\.venv\Scripts\python.exe"
# export needs the onnx package, which the chain venv lacks (ORT-CUDA lives in the chain venv)
PY_EXPORT = r"G:\v4bench\wt\.venv\Scripts\python.exe"
LOG = GATE / "gate_run.log"
CLIPS = GATE / "clips"
CHAIN = GATE / "chain"
SCORES = GATE / "scores"
MODELS = GATE / "models"
FL = Path(r"D:\training_data\far_label")
V7 = r"G:\ballresearch\selector\selector_v7.npz"
SEL_A = str(GATE / "selA" / "selector_humanonly_A.npz")
# hn4 is not exported here: its ONNX (models/hn4.onnx) already exists and export() requires it.
CKPT = {
    "A": r"G:\pipeline_work\test\cleanlab\arms\A_heatmap\best.pt",
}
GAMES = [  # Spencerport first: its labels can be finished first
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
# onnxruntime's CUDA provider needs CUDA 12 + cuDNN 9 DLLs on PATH; without them it silently falls
# back to CPU (8.7 s per detected frame measured). The chain venv's torch\lib carries both
# (cuDNN 9.10, measured working on the 1060: 0.95 s/tile vs 1.75 s on CPU).
TORCH_LIB = r"G:\pipeline_work\test\cleanlab\repo\.venv\Lib\site-packages\torch\lib"
ENV = {
    **os.environ,
    "PYTHONPATH": str(REPO),
    "PYTHONIOENCODING": "utf-8",
    "PYTHONUTF8": "1",
    "PATH": TORCH_LIB + os.pathsep + os.environ.get("PATH", ""),
}


_CUDA_OK = set()


def require_cuda(onnx):
    if onnx in _CUDA_OK:
        return
    code = (
        "import onnxruntime as o; s = o.InferenceSession(r'%s', providers=['CUDAExecutionProvider', "
        "'CPUExecutionProvider']); p = s.get_providers(); print(p); raise SystemExit(p[0] != 'CUDAExecutionProvider')"
        % onnx
    )
    r = subprocess.run([PY, "-c", code], env=ENV, capture_output=True, text=True)
    log(f"CUDA check: {r.stdout.strip()} rc={r.returncode}")
    if r.returncode != 0:
        log(
            "ABORT onnxruntime CUDA provider did not load; refusing to run the chain on CPU"
        )
        sys.exit(1)
    _CUDA_OK.add(onnx)


for d in (CLIPS, CHAIN, SCORES, MODELS):
    d.mkdir(parents=True, exist_ok=True)


def log(m):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {m}\n")


def run(args, name, out=None, py=PY):
    log(f"RUN {name}")
    t0 = time.time()
    lf = GATE / "logs" / f"{name}.log"
    lf.parent.mkdir(exist_ok=True)
    with open(lf, "w", encoding="utf-8") as fh:
        r = subprocess.run(
            [py, "-u", "-m", *args],
            cwd=REPO,
            env=ENV,
            stdout=fh,
            stderr=subprocess.STDOUT,
        )
    log(f"EXIT {r.returncode} {name} after {int(time.time() - t0) // 60} min")
    if r.returncode != 0:
        log(f"ABORT {name} (see {lf})")
        sys.exit(1)
    return lf


def state(task):
    r = subprocess.run(
        ["powershell", "-NoProfile", "-Command", f"(Get-ScheduledTask {task}).State"],
        capture_output=True,
        text=True,
    )
    return r.stdout.strip()


def selA_gpu_done():
    lp = GATE / "selA" / "selA.log"
    t = lp.read_text(encoding="utf-8") if lp.exists() else ""
    return (
        "RUN train_selector" in t
        or "DONE" in t
        or "ABORT" in t
        or state("gate_selA") != "Running"
    )


def n_labels(gid):
    p = FL / f"{gid}__render_gate_truth" / "labels.json"
    return len(json.loads(p.read_text(encoding="utf-8"))) if p.exists() else 0


def export(name):
    onnx = MODELS / f"{name}.onnx"
    if not onnx.exists() and name not in CKPT:
        log(
            f"PRECONDITION FAILED: {onnx} missing and no checkpoint is configured to export it"
        )
        sys.exit(3)
    if not onnx.exists():
        run(
            [
                "training.cli.export_ball_detector",
                "--ckpt",
                CKPT[name],
                "--out",
                str(onnx),
            ],
            f"export_{name}",
            py=PY_EXPORT,
        )
    return str(onnx)


def chain_inputs(
    model, gid, gdir, clip, onnx, selector, start_from, score_map, zoom, sources=None
):
    """Everything a half's chain depends on, by content (gate_verdict.check_chain compares it)."""
    gj = json.loads(
        (Path(gdir) / "game.json").read_text(encoding="utf-8", errors="ignore")
    )
    src = CHAIN / start_from / clip.stem if start_from else None
    upstream = {}
    if src is not None:
        p = src / gv.CHAIN_INPUTS
        if not p.exists():
            log(
                f"ABORT {model} {clip.stem}: source chain {start_from} is not bound ({p} missing)"
            )
            sys.exit(1)
        upstream = json.loads(p.read_text(encoding="utf-8"))
    return {
        "model": model,
        "game_id": gid,
        "clip": {"name": clip.name, "sha256": gv.sha256_file(clip)},
        "gate_clip_sha256": gv.sha256_file(CLIPS / f"{clip.stem}.json"),
        "polygon_sha256": gv.sha256_json(gj["field_polygon"]),
        # the detector that produced the candidates: this chain's, or its source chain's
        "detector_onnx_sha256": (
            upstream["inputs"]["detector_onnx_sha256"]
            if src is not None
            else gv.sha256_file(onnx)
        ),
        "start_from": start_from,
        "source_outputs": upstream.get("outputs") if src is not None else None,
        "score_map_sha256": gv.sha256_or_none(score_map),
        "selector_path": selector,
        "selector_sha256": gv.sha256_or_none(selector),
        "zoom": zoom,
        "configs": gv.step_configs(zoom),
        # the published files the frozen copies were made from (gate_verdict.score_inputs
        # requires them to still hold the same bytes)
        **(sources or {}),
    }


# what the queue item's verify established, re-established here (verified_outputs); every chain
# must then hash exactly these files (a file replaced between the item's verify and the chain
# is refused, not silently used)
EXPECT: dict[str, str] = {}


def verified_outputs(arm: str) -> dict:
    """Re-run the arm's verify (the same check its queue item ran) now, in this process's
    lifetime, and return its completion record: the sha256s every chain must hash."""
    if arm == "B":
        cmd = [PY, "-u", str(REPO / "training" / "gate" / "b_arm.py"), "verify"]
        rec = GATE / "selB" / "selector_humanonly_B.complete.json"
    else:
        cmd = [
            PY,
            "-u",
            str(REPO / "training" / "gate" / "selB_run.py"),
            "verify",
            "--arm",
            "A",
        ]
        rec = GATE / "selA" / "selector_humanonly_A.complete.json"
    r = subprocess.run(cmd, cwd=REPO, env=ENV, capture_output=True, text=True)
    if r.returncode != 0:
        log(
            f"PRECONDITION FAILED: {arm}'s published outputs do not verify: {r.stdout[-600:]}"
        )
        sys.exit(3)
    return json.loads(rec.read_text(encoding="utf-8"))


def frozen(path, wd: Path):
    """A private copy of a published file in this chain's own dir, made from ONE read: the
    bytes hashed are the bytes copied, and the product is given the copy, so a published file
    replaced after its hash cannot reach the chain (Codex round 3 #5b)."""
    if path is None:
        return None
    import hashlib

    b = Path(path).read_bytes()
    h = hashlib.sha256(b).hexdigest()
    dst = wd / "frozen" / f"{h[:16]}_{Path(path).name}"
    if dst.exists():
        if gv.sha256_file(dst) != h:
            log(f"ABORT {dst}: a frozen input changed")
            sys.exit(1)
        return str(dst)
    dst.parent.mkdir(exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    tmp.write_bytes(b)
    os.replace(tmp, dst)
    return str(dst)


def require_source(start_from: str, stem: str) -> None:
    """A chain that starts from another arm's outputs needs that arm's chain FINISHED and
    bound: its chain_inputs.json present and its outputs still the ones it recorded. A source
    still running, unfinished or replaced is a precondition failure (exit 3), never copied
    (Codex round 3 #4: 014c could re-plan B_selB trajectories before 014 finished)."""
    src = CHAIN / start_from / stem
    rec_p = src / gv.CHAIN_INPUTS
    gid = stem.rsplit("__h", 1)[0]
    if not (src / "camera_path.json").exists() or not rec_p.exists():
        log(
            f"PRECONDITION FAILED: {start_from} {stem} is unfinished; its chain must finish first"
        )
        sys.exit(3)
    rec = json.loads(rec_p.read_text(encoding="utf-8"))
    ins = rec.get("inputs") or {}
    if (ins.get("model"), ins.get("game_id")) != (start_from, gid):
        # the record must be of that arm on this game (Codex round 4 (4))
        log(
            f"PRECONDITION FAILED: {src} holds a chain of {ins.get('model')} on "
            f"{ins.get('game_id')}, not {start_from} on {gid}"
        )
        sys.exit(3)
    now = {f: gv.sha256_or_none(src / f) for f in gv.OUTPUTS}
    if rec.get("outputs") != now:
        log(
            f"PRECONDITION FAILED: {start_from} {stem}'s outputs changed since its chain ran"
        )
        sys.exit(3)


def chain(model, onnx, selector, gid, gdir, start_from=None, score_map=None, zoom=None):
    """Product chain to plan_camera on each half clip. ``start_from`` = a model whose
    detections to reuse (selector swap: ball_select + plan_camera only). ``selector`` None = no
    learned selector (ball_select's heuristic; B.onnx ships none). ``zoom`` = plan_camera's
    zoom_scale, re-planning ``start_from``'s trajectory (plan_camera only)."""
    wds = []
    for clip in sorted(CLIPS.glob(f"{gid}__h*.mp4")):
        wd = CHAIN / model / clip.stem
        wd.mkdir(parents=True, exist_ok=True)
        local = wd / clip.name
        if not local.exists():
            os.link(clip, local)
        (wd / "gate_clip.json").write_text((CLIPS / f"{clip.stem}.json").read_text())
        if start_from:
            require_source(start_from, clip.stem)
        sel_in, map_in = selector, score_map
        if EXPECT:
            # verified published inputs (B_selB, A_selA, B_cal): hashed and used as one copy
            sel_in, map_in = frozen(selector, wd), frozen(score_map, wd)
        sources = (
            {"selector_source": selector, "score_map_source": score_map}
            if EXPECT
            else None
        )
        ins = chain_inputs(
            model, gid, gdir, clip, onnx, sel_in, start_from, map_in, zoom, sources
        )
        off = {k: (ins.get(k), v) for k, v in EXPECT.items() if ins.get(k) != v}
        if off:
            log(
                f"ABORT {model} {clip.stem}: not the verified outputs ({off}); a published "
                "file changed after its verify"
            )
            sys.exit(1)
        if (wd / "camera_path.json").exists():
            state, keys = gv.check_chain(wd, ins)
            if state == "mismatch":
                log(
                    f"ABORT {model} {clip.stem}: finished chain no longer matches its inputs/outputs "
                    f"({', '.join(keys[:8])}); refusing to reuse it. Set the dir aside to re-run it."
                )
                sys.exit(1)
            if state == "adopt":
                gv.write_chain_record(wd, ins)
                log(
                    f"ADOPT legacy chain {model} {clip.stem}: no chain_inputs.json; recorded its current "
                    "inputs and outputs once"
                )
            else:
                log(
                    f"REUSE {model} {clip.stem}: inputs and outputs match chain_inputs.json"
                )
            wds.append(wd)
            continue
        args = [
            "training.cli.run_pipeline_chain",
            "--input",
            str(local),
            "--polygon-from-game-json",
            str(Path(gdir) / "game.json"),
            "--detector-onnx",
            onnx,
            "--work-dir",
            str(wd),
            "--stop-after",
            "plan_camera",
        ]
        if sel_in is not None:
            args += ["--selector-npz", sel_in]
        if zoom is not None:
            # field-of-view price curve (information only): same trajectory, wider/narrower view
            for f in ("detections.json", "trajectory.json"):
                (wd / f).write_bytes((CHAIN / start_from / clip.stem / f).read_bytes())
            args += ["--start-at", "plan_camera", "--plan-zoom-scale", str(zoom)]
        elif start_from:
            src = CHAIN / start_from / clip.stem / "detections.json"
            if score_map:
                # B_cal: every candidate's score through the frozen monotone map (EXP-BALL-79)
                import numpy as np

                m = json.loads(Path(map_in).read_text())
                xs, ys = (
                    np.asarray(v, float) for v in zip(*m["breakpoints"], strict=True)
                )
                det = json.loads(src.read_text())
                for rows in det["frames"].values():
                    for r in rows:
                        r[2] = float(min(1.0, np.interp(float(r[2]), xs, ys)))
                (wd / "detections.json").write_text(json.dumps(det))
            else:
                (wd / "detections.json").write_bytes(src.read_bytes())
            args += ["--start-at", "ball_select"]
        if not start_from:
            require_cuda(
                onnx
            )  # only when a detector actually runs; reuse/adoption needs no GPU
        run(args, f"chain_{model}_{clip.stem}")
        gv.write_chain_record(wd, ins)
        wds.append(wd)
    return wds


def run_model(
    model, onnx, selector, start_from=None, score_map=None, zoom=None, games=None
):
    for gid, gdir in games or GAMES:
        if not list(CLIPS.glob(f"{gid}__h*.mp4")):
            run(
                [
                    "training.cli.render_gate",
                    "half-clips",
                    "--game-dir",
                    gdir,
                    "--out-dir",
                    str(CLIPS),
                ],
                f"clips_{gid}",
            )
        chain(model, onnx, selector, gid, gdir, start_from, score_map, zoom)
        log(f"CHAIN DONE {model} {gid}")


which = sys.argv[1]
if len(sys.argv) > 2:
    # optional game filter, e.g. "Spencerport": the early-warning B_selB run on one game (2026-12-05).
    # Same work dirs and files as the full run, which then skips those halves.
    GAMES[:] = [g for g in GAMES if any(k in g[0] for k in sys.argv[2].split(","))]
    if not GAMES:
        log(f"ABORT game filter {sys.argv[2]!r} matches no gate game")
        sys.exit(1)
log(f"START gate chains for {which} on {[g[0] for g in GAMES]}")
if which == "B":
    onnx_b = MODELS / "B.onnx"
    if not onnx_b.exists():
        log(f"ABORT {onnx_b} missing (export item)")
        sys.exit(1)
    run_model("B", str(onnx_b), V7)
elif which == "champion":
    onnx_hn4 = export("hn4")
    # Niagara and Chili only (Orchestrator 2026-12-05, information only; runs last)
    run_model(
        "champion", onnx_hn4, V7, games=[g for g in GAMES if "Spencerport" not in g[0]]
    )
elif which == "C":
    # pre-declared fallback (STATUS 2026-12-05): queued only if B and B_selB both fail the gate
    onnx_c = MODELS / "C.onnx"
    if not onnx_c.exists():
        log(f"PRECONDITION FAILED: {onnx_c} missing")
        sys.exit(3)
    run_model("C", str(onnx_c), V7)
elif which == "B_cal":
    # EXP-BALL-79: B's detections with scores mapped onto hn4's scale, selector v7
    smap = GATE / "B_cal" / "score_map.json"
    for p in (smap, MODELS / "B.onnx"):
        if not p.exists():
            log(f"PRECONDITION FAILED: {p} missing")
            sys.exit(3)
    EXPECT["score_map_sha256"] = verified_outputs("B")["score_map_sha256"]
    run_model("B_cal", str(MODELS / "B.onnx"), V7, start_from="B", score_map=str(smap))
elif which == "B_selB":
    # EXP-BALL-78: B's detections (B's gate chains) re-selected by the human-only selector trained
    # on B's candidates; ball_select + plan_camera only, so no detector runs
    sel_b = GATE / "selB" / "selector_humanonly_B.npz"
    onnx_b = MODELS / "B.onnx"
    for p in (sel_b, onnx_b):
        if not p.exists():
            log(f"PRECONDITION FAILED: {p} missing")
            sys.exit(3)
    EXPECT["selector_sha256"] = verified_outputs("B")["selector_sha256"]
    run_model("B_selB", str(onnx_b), str(sel_b), start_from="B")
elif which == "B_heur":
    # information only (2026-12-05): B's detections, no learned selector (ball_select's heuristic)
    run_model("B_heur", str(MODELS / "B.onnx"), None, start_from="B")
elif which == "B_selB_zoom":
    # information only (2026-12-05): B_selB's trajectories re-planned at zoom_scale 1.0/1.1/1.2
    # (the product's 0.90 is B_selB itself), the field-of-view price curve for Mark
    for z in (1.0, 1.1, 1.2):
        run_model(
            f"B_selB_z{round(z * 100)}",
            str(MODELS / "B.onnx"),
            None,
            start_from="B_selB",
            zoom=z,
        )
elif which == "A":
    # Skip A only on a PASS flag that re-validates now: a selectable arm, the three holdouts,
    # fingerprints equal to the current inputs, and the recomputed verdict still >= 0.90.
    inputs_for = gv.gate_inputs_for(CHAIN, CLIPS, FL)
    valid = []
    for p in sorted(GATE.glob("PASS_*")):
        if p.suffix == ".tmp" or ".superseded_" in p.name:
            continue
        ok, why = gv.check_flag_file(p, SCORES, inputs_for)
        log(f"FLAG {p.name}: {'valid' if ok else 'ignored'}: {why}")
        if ok:
            valid.append(p.name)
    if valid:
        log(f"SKIP A: {valid} re-validated")
        sys.exit(0)
    onnx_a = export("A")
    run_model("A_v7", onnx_a, V7)
    if Path(SEL_A).exists():
        EXPECT["selector_sha256"] = verified_outputs("A")["selector_sha256"]
        run_model("A_selA", onnx_a, SEL_A, start_from="A_v7")
    else:
        log(f"SKIP A_selA: {SEL_A} missing (see selA.log)")
else:
    log(f"ABORT unknown model {which}")
    sys.exit(1)
log(f"DONE gate chains for {which}")
