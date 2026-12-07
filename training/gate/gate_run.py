r"""Release-gate chains for ONE model, run as an item of the standing GPU queue
(the gpuq queue folder). Usage: gate_run.py {B|champion|C|B_cal|B_selB|B_heur|B_selB_zoom|A}. Active-play halves only,
product defaults, Spencerport first. Scoring is the separate CPU task gate_score.py, which writes
PASS_<model> (JSON) when a selectable arm's pooled in-frame point estimate over exactly the three
validated holdouts reaches 0.90. Arm A is skipped only when such a flag re-validates now (see
training/cli/gate_verdict.py). Every chain records its inputs and outputs in chain_inputs.json; a
finished chain is reused only if they still match, and a mismatch hard-fails. A chain with
outputs and no record is exit 3 unless `bind-legacy` bound it (EXP-BALL-79 amendment 6). Every output stays on disk. Every step hard-fails."""

import json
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
# A_selA is information-only and runs on the existing selector exactly as it is, pinned by digest
# (read on the server 2026-12-06): it has no publication record and round 12 forbids rebuilding
# it without retraining A (DECISIONS, round-12 block). Any other bytes: exit 3, never run.
SEL_A_SHA256 = "c2c962f6d604e408178c9499932afaf8005f4951249d6ed903b4251244374590"
# hn4 is not exported here: its ONNX (models/hn4.onnx) already exists and export() requires it.
CKPT = {
    "A": r"G:\pipeline_work\test\cleanlab\arms\A_heatmap\best.pt",
}
# A's checkpoint digest (selB_run.A_CKPT_SHA256): A.onnx is exported only from these bytes
CKPT_SHA256 = {
    "A": "9fdedd300f09499dbc0ec2001fa93159591012782376871b4eef41008242b307",
}
# The detectors used as they are, pinned by digest (measured 2026-12-06 on the server): a chain
# hashes exactly these bytes or aborts (round-6 review: an ONNX was accepted by existence)
ONNX_SHA256 = {
    "B": "0207b0c170c69efb44c5a5179f52cf92db1bb3f7cc86777b816c4f0dadf8ce30",
    "C": "f9e124f863d63a05c1051a379c6ab1e788de7b922875eb580481fed32166c8fd",
    "hn4": "027a9c0857804f159d63bae9034efaf1b2e091a1438015aa6b33484939852d44",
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
    """The detector ONNX for ``name``. A pinned model (ONNX_SHA256) must be exactly its pinned
    bytes. An exported one (CKPT) is made only from its pinned checkpoint bytes
    (--expect-ckpt-sha), and models/<name>.export.json binds the ONNX's digest to that
    checkpoint; an existing ONNX without that record, or whose bytes differ from it, is refused
    (exit 3), never used or overwritten. The digest is kept in ONNX_PIN: every chain detecting
    with this file must hash exactly it."""
    onnx = MODELS / f"{name}.onnx"
    rec_p = MODELS / f"{name}.export.json"
    if name in ONNX_SHA256:
        want = ONNX_SHA256[name]
        got = gv.sha256_file(onnx) if onnx.exists() else None
        if got != want:
            log(f"PRECONDITION FAILED: {onnx} is {got}, not the pinned {want[:12]}")
            sys.exit(3)
        ONNX_PIN[str(onnx)] = want
        return str(onnx)
    if name not in CKPT:
        log(
            f"PRECONDITION FAILED: {name} has no pinned ONNX and no checkpoint to export"
        )
        sys.exit(3)
    ck_pin = CKPT_SHA256[name]
    if not onnx.exists():
        if rec_p.exists():
            log(f"PRECONDITION FAILED: {rec_p} exists but {onnx} does not; refusing")
            sys.exit(3)
        tmp = MODELS / f"{name}.onnx.tmp"
        run(
            [
                "training.cli.export_ball_detector",
                "--ckpt",
                CKPT[name],
                "--expect-ckpt-sha",
                ck_pin,
                "--out",
                str(tmp),
            ],
            f"export_{name}",
            py=PY_EXPORT,
        )
        made = gv.sha256_file(tmp)
        rec_tmp = rec_p.with_name(rec_p.name + ".tmp")
        rec_tmp.write_text(
            json.dumps(
                {"model": name, "checkpoint_sha256": ck_pin, "onnx_sha256": made},
                indent=1,
            ),
            encoding="utf-8",
        )
        os.replace(rec_tmp, rec_p)
        os.replace(tmp, onnx)
    rec = json.loads(rec_p.read_text(encoding="utf-8")) if rec_p.exists() else None
    got = gv.sha256_file(onnx)
    if (
        rec is None
        or rec.get("checkpoint_sha256") != ck_pin
        or rec.get("onnx_sha256") != got
    ):
        log(
            f"PRECONDITION FAILED: {onnx} ({got[:12]}) is not bound by {rec_p.name} to "
            f"{name}'s pinned checkpoint {ck_pin[:12]} (record: {rec}); refusing"
        )
        sys.exit(3)
    ONNX_PIN[str(onnx)] = got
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
    clip_rec = {"name": clip.name, "sha256": gv.sha256_file(clip)}
    gate_clip_sha = gv.sha256_file(CLIPS / f"{clip.stem}.json")
    if src is not None:
        # the source's detections were made from the clip its own record names (for a legacy
        # half, the digest 008f certified): a canonical clip replaced since, even with the
        # same name and frame count, is not that clip (round-8 review 3)
        up = upstream.get("inputs") or {}
        if (up.get("clip"), up.get("gate_clip_sha256")) != (clip_rec, gate_clip_sha):
            log(
                f"PRECONDITION FAILED: {model} {clip.stem}: the clip is not the one "
                f"{start_from}'s detections were made from ({up.get('clip')} vs {clip_rec})"
            )
            sys.exit(3)
    return {
        "model": model,
        "game_id": gid,
        "clip": clip_rec,
        "gate_clip_sha256": gate_clip_sha,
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
HALVES = ("h1", "h2")  # every gate game is scored on both halves
# onnx path -> the digest export() established for it: a chain detecting with it must hash this
ONNX_PIN: dict[str, str] = {}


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
    clips = sorted(CLIPS.glob(f"{gid}__h*.mp4"))
    if [c.name for c in clips] != [f"{gid}__{h}.mp4" for h in HALVES]:
        log(f"ABORT {model} {gid}: half clips {[c.name for c in clips]}, not {HALVES}")
        sys.exit(1)
    for clip in clips:
        wd = CHAIN / model / clip.stem
        wd.mkdir(parents=True, exist_ok=True)
        local = wd / clip.name
        if local.exists() and not os.path.samefile(local, clip):
            # a link to a clip since replaced: the chain would read the old bytes while the
            # record hashes the new ones (round-6 review); set it aside, never delete
            stale = local.with_name(
                local.name + f".superseded_{time.strftime('%H%M%S')}"
            )
            local.rename(stale)
            log(f"{local} was not the current clip; moved to {stale.name}")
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
        if start_from is None:  # this chain detects: with exactly the pinned detector
            pin = ONNX_PIN.get(str(onnx))
            if pin is None or ins["detector_onnx_sha256"] != pin:
                off["detector_onnx_sha256"] = (ins["detector_onnx_sha256"], pin)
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
                # no silent adoption (EXP-BALL-79 amendment 6): a chain with no record is bound
                # only by `gate_run.py bind-legacy`, or set aside and re-run
                log(
                    f"PRECONDITION FAILED: {model} {clip.stem} has outputs but no chain_inputs.json; "
                    "bind it (gate_run.py bind-legacy) or set the dir aside to re-run it"
                )
                sys.exit(3)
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
            # the chain detects with the pinned bytes, read once in the chain's own process
            # (round-7 review (1): it reopened the file by path after this process hashed it)
            # (the launcher replaces the module name; the chain's own arguments follow)
            assert args[0] == "training.cli.run_pipeline_chain", args[0]
            args = ["training.gate.pinned_chain", "--expect-onnx-sha",
                    ONNX_PIN[str(onnx)], *args[1:]]  # fmt: skip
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
        # done means BOTH halves, by name, each with its record and its camera path
        # (round-6 review: a missing half was skipped by a glob and CHAIN DONE still logged)
        missing = [
            h
            for h in HALVES
            if not (CHAIN / model / f"{gid}__{h}" / gv.CHAIN_INPUTS).exists()
            or not (CHAIN / model / f"{gid}__{h}" / "camera_path.json").exists()
        ]
        if missing:
            log(f"ABORT {model} {gid}: halves {missing} have no recorded camera path")
            sys.exit(1)
        log(f"CHAIN DONE {model} {gid}")


def _chain_start(name: str) -> float | None:
    """Epoch of gate_run.log's last "RUN <name>" line: when that chain was started."""
    from datetime import datetime

    start = None
    if LOG.exists():
        for ln in LOG.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.endswith(f"] RUN {name}"):
                start = datetime.strptime(ln[1:20], "%Y-%m-%d %H:%M:%S").timestamp()
    return start


def _chain_exit(name: str) -> float | None:
    """Epoch of gate_run.log's last "EXIT 0 <name>" line: when that chain finished."""
    from datetime import datetime

    end = None
    if LOG.exists():
        for ln in LOG.read_text(encoding="utf-8", errors="ignore").splitlines():
            if f"] EXIT 0 {name} after " in ln:
                end = datetime.strptime(ln[1:20], "%Y-%m-%d %H:%M:%S").timestamp()
    return end


def _log_steps(lf: Path) -> set[str]:
    """The chain steps its log records as ok=True."""
    import re

    ok = set()
    for ln in lf.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = re.match(r"=== (\w+): ok=True", ln)
        if m:
            ok.add(m.group(1))
    return ok


def redetect(
    clip: Path, onnx: Path, polygon_json: Path, frames: list[int], onnx_sha256: str
) -> tuple[dict, float, int]:
    """Amendment 6's resample: the product detector (default BallDetectStepConfig, the given
    model on CUDA, refused otherwise) on exactly ``frames``, decoding the clip sequentially as
    ball_detect does. Returns (rows by frame, the detector's score floor, its top-k): a
    box-query detector keeps its own (detr_detector.SCORE_FLOOR / TOP_K), as it logs."""
    import av

    from training.gate import pinned_chain
    from video_grouper.inference import detr_detector
    from video_grouper.inference.ball_detector import (
        DetectorConfig,
        DetectorFrame,
        create_detector,
    )
    from video_grouper.pipeline.steps.ball_detect import (
        BallDetectStepConfig,
        _load_polygon,
    )

    require_cuda(str(onnx))
    # the detector compared with the snapshots, read once (round-7 review (1))
    sess = pinned_chain.session(onnx, onnx_sha256, use_gpu=True)
    if sess.get_providers()[0] != "CUDAExecutionProvider":
        log(f"ABORT resample: session on {sess.get_providers()}, not CUDA")
        sys.exit(1)
    cfg = BallDetectStepConfig()
    want, out = set(frames), {}
    with av.open(str(clip)) as c:
        vs = c.streams.video[0]
        fps = float(vs.average_rate) if vs.average_rate else 20.0
        det = create_detector(
            sess,
            DetectorConfig(
                _load_polygon(str(polygon_json)),
                vs.codec_context.width,
                vs.codec_context.height,
                stride=cfg.detect_frame_interval,
                top_k=cfg.detect_top_k,
                threshold=cfg.detect_confidence,
                min_distance=cfg.detect_min_distance,
                tile_w=cfg.detect_tile_w,
                overlap=cfg.detect_overlap,
                far_margin=cfg.detect_far_margin,
                boundary_margin=cfg.detect_boundary_margin,
                target_width=cfg.detect_target_width,
                box_format=cfg.box_format,
                ball_class=cfg.ball_class,
            ),
        )
        try:
            for idx, frame in enumerate(c.decode(video=0)):
                if idx in want:
                    ts = frame.time if frame.time is not None else idx / fps
                    out[idx] = det.detect(
                        DetectorFrame(frame.to_ndarray(format="bgr24"), idx, ts)
                    )
                    if len(out) == len(want):
                        break
        finally:
            det.close()
    if isinstance(det, detr_detector.DetrBoxDetector):
        return out, float(detr_detector.SCORE_FLOOR), int(detr_detector.TOP_K)
    return out, float(cfg.detect_confidence), int(cfg.detect_top_k)


def bind_legacy(model: str, snapshots: list[Path]) -> None:
    """EXP-BALL-79 amendment 6: bind each of ``model``'s chains that has outputs and no
    chain_inputs.json, by evidence and a 50-frame re-detection, or refuse it (exit 3 at the
    end; nothing is bound for a refused half). Rules as declared before any comparison."""
    import hashlib

    from video_grouper.pipeline.steps.ball_detect import BallDetectStepConfig

    onnx = MODELS / f"{model}.onnx"
    # the legacy chains detected with the pinned bytes, or nothing is bound (round-7 review 6:
    # 008f compared B with its snapshots and its export twin, never with ONNX_SHA256)
    pin = ONNX_SHA256.get(model)
    got = gv.sha256_file(onnx) if onnx.exists() else None
    if pin is None or got != pin:
        log(
            f"PRECONDITION FAILED: {onnx} is {got}, not the pinned "
            f"{(pin or 'none')[:12]}; nothing bound"
        )
        sys.exit(3)
    heads = {
        json.loads(sp.read_text(encoding="utf-8-sig"))["repo_head"] for sp in snapshots
    }
    for head in heads:
        # the code that made the chains must be the code that resamples and records them
        r = subprocess.run(
            ["git", "-C", str(REPO), "diff", "--quiet", head, "HEAD", "--",
             "video_grouper", "training/cli/run_pipeline_chain.py"],
        )  # fmt: skip
        if r.returncode != 0:
            log(
                f"PRECONDITION FAILED: chain code differs from {head} (or git failed); not bound"
            )
            sys.exit(3)
    # each snapshot on its own, never merged: an input must be in EVERY snapshot with the same
    # bytes; an output must be in the latest (round-6 review: a union let a file first seen in
    # a later snapshot become its own baseline)
    snaps = [
        {
            r["path"]: (str(r["sha256"]).lower(), int(r["size"]))
            for r in json.loads(sp.read_text(encoding="utf-8-sig"))["files"]
        }
        for sp in snapshots
    ]

    def snapshot_problem(f: Path, h: str, size: int, output: bool) -> str | None:
        seen = [s[str(f)] for s in snaps if str(f) in s]
        if (len(seen) != len(snaps)) if not output else (str(f) not in snaps[-1]):
            return f"{f}: not in {'the latest' if output else 'every'} snapshot"
        if any(v != (h, size) for v in seen):
            return f"{f}: differs from a snapshot"
        return None

    twin = MODELS / f"{model}_export" / "rfdetr-small.onnx"
    refused = []
    for gid, gdir in GAMES:
        for h in HALVES:  # every gate game, both halves, by name: none skipped
            clip = CLIPS / f"{gid}__{h}.mp4"
            wd = CHAIN / model / clip.stem
            if (wd / gv.CHAIN_INPUTS).exists():
                # recorded by the chain itself: it must still match its inputs and outputs
                # (round-7 review V2: an existing record was trusted unchecked)
                state, keys = (
                    gv.check_chain(
                        wd,
                        chain_inputs(
                            model, gid, gdir, clip, str(onnx), V7, None, None, None
                        ),
                    )
                    if clip.exists()
                    else ("mismatch", ["clip missing"])
                )
                # and, like a half bound now, its files are the snapshots' and its detector
                # the pinned bytes (round-7 review 6: a self-consistent record skipped both)
                why_rec = (
                    [] if state == "ok" else [f"its record does not match ({keys})"]
                )
                if state == "ok":
                    rec_ins = json.loads(
                        (wd / gv.CHAIN_INPUTS).read_text(encoding="utf-8")
                    )
                    if rec_ins["inputs"].get("detector_onnx_sha256") != pin:
                        why_rec.append("its detector is not the pinned bytes")
                    for f, out in [(f, False) for f in (onnx, clip, CLIPS / f"{clip.stem}.json",
                                   Path(gdir) / "game.json", Path(V7))] + [
                        (wd / n, True) for n in ("field_polygon.json", "detections.json",
                                                 "trajectory.json", "camera_path.json")
                    ]:  # fmt: skip
                        bad = snapshot_problem(
                            f, gv.sha256_file(f), f.stat().st_size, out
                        )
                        if bad:
                            why_rec.append(bad)
                if why_rec:
                    log(f"REFUSED bind {model} {clip.stem}: {'; '.join(why_rec[:6])}")
                    refused.append(clip.stem)
                else:
                    log(
                        f"RECORDED {model} {clip.stem}: its record matches its files and the snapshots"
                    )
                continue
            if not clip.exists() or not (wd / "camera_path.json").exists():
                log(f"REFUSED bind {model} {clip.stem}: no clip or no camera path")
                refused.append(clip.stem)
                continue
            why: list[str] = []
            lf = GATE / "logs" / f"chain_{model}_{clip.stem}.log"
            start = _chain_start(f"chain_{model}_{clip.stem}")
            end = _chain_exit(f"chain_{model}_{clip.stem}")
            ok = _log_steps(lf) if lf.exists() else set()
            if (
                start is None
                or end is None
                or end < start
                or ok != {"ball_detect", "ball_select", "plan_camera"}
            ):
                why.append(
                    f"{lf.name}: RUN at {start}, EXIT 0 at {end}, ok steps {sorted(ok)}"
                )
            det = json.loads((wd / "detections.json").read_text(encoding="utf-8"))
            meta = json.loads((CLIPS / f"{clip.stem}.json").read_text(encoding="utf-8"))
            if (det.get("model") or {}).get("path") != str(onnx):
                why.append(
                    f"detections name {(det.get('model') or {}).get('path')}, not {onnx}"
                )
            if (
                int(det.get("stride", 0))
                != BallDetectStepConfig().detect_frame_interval
            ):
                why.append(f"stride {det.get('stride')}")
            if int(det.get("n_frames", -1)) != int(meta["n_frames"]):
                why.append(f"n_frames {det.get('n_frames')} != clip {meta['n_frames']}")
            why += gv.frame_key_problems(det.get("frames"), int(meta["n_frames"]))
            inputs = [onnx, clip, CLIPS / f"{clip.stem}.json", Path(gdir) / "game.json",
                      Path(V7)]  # fmt: skip
            # written by the chain itself (its field polygon from game.json, as its first
            # step), so a half started after a snapshot cannot be in it: checked as an output
            outputs = [wd / n for n in ("field_polygon.json", "detections.json",
                                        "trajectory.json", "camera_path.json")]  # fmt: skip
            facts = {}
            for f in inputs + outputs:
                st = f.stat()
                h = gv.sha256_file(f)
                facts[str(f)] = {"sha256": h, "size": st.st_size, "mtime": st.st_mtime}
                bad = snapshot_problem(f, h, st.st_size, f in outputs)
                if bad:
                    why.append(bad)
                if start is None or end is None:
                    continue
                if f in outputs:
                    # written by this run of the chain, and not since it finished
                    if not (start <= st.st_mtime <= end + 1):
                        why.append(f"{f}: written outside the chain's run")
                elif st.st_mtime >= start:
                    why.append(f"{f}: modified after the chain started")
            if facts[str(onnx)]["sha256"] != pin:
                why.append(f"{onnx.name} is not the pinned {pin[:12]}")
            if gv.sha256_file(twin) != gv.sha256_file(onnx):
                why.append(f"{onnx.name} differs from the export's own copy {twin}")
            res = {}
            if not why:
                frames = gv.resample_frames(det["frames"].keys())
                fresh, floor, top_k = redetect(
                    local := wd / clip.name,
                    onnx,
                    wd / "field_polygon.json",
                    frames,
                    facts[str(onnx)]["sha256"],
                )
                if (
                    local.stat().st_ino != clip.stat().st_ino
                    and gv.sha256_file(local) != facts[str(clip)]["sha256"]
                ):
                    why.append(f"{local} is not the clip")
                worst = {"xy_px": 0.0, "size_px": 0.0, "score": 0.0}
                for g in frames:
                    okf, d = gv.compare_resample(
                        det["frames"][str(g)], fresh.get(g, []), floor, top_k
                    )
                    if not okf:
                        why.append(f"frame {g}: {d}")
                    for k in worst:
                        worst[k] = max(worst[k], d.get(k, 0.0))
                res = {
                    "frames": frames,
                    "max_diff": worst,
                    "floor": floor,
                    "top_k": top_k,
                }
            if why:
                log(f"REFUSED bind {model} {clip.stem}: {'; '.join(why[:6])}")
                refused.append(clip.stem)
                continue
            ins = chain_inputs(model, gid, gdir, clip, str(onnx), V7, None, None, None)
            # bind exactly the digests compared with the snapshots, and refuse if any file
            # changed while the resample ran (round-7 review (2): a camera path replaced during
            # the re-detection was hashed again and certified)
            now = {str(f): gv.sha256_file(f) for f in inputs + outputs}
            moved = [f for f, h in now.items() if h != facts[f]["sha256"]]
            # and the digests chain_inputs took itself are the ones compared with the snapshots
            for key, f in (
                (ins["clip"]["sha256"], clip),
                (ins["gate_clip_sha256"], CLIPS / f"{clip.stem}.json"),
                (ins["detector_onnx_sha256"], onnx),
                (ins["selector_sha256"], Path(V7)),
            ):
                if key != facts[str(f)]["sha256"]:
                    moved.append(str(f))
            if moved:
                log(
                    f"REFUSED bind {model} {clip.stem}: changed during the resample: {moved}"
                )
                refused.append(clip.stem)
                continue
            rec = {
                "inputs": ins,
                "outputs": {n: facts[str(wd / n)]["sha256"] for n in gv.OUTPUTS},
            }
            rec["bound_by"] = "evidence+resample"
            rec["evidence"] = {
                "rule": "EXP-BALL-79 amendment 6",
                "log_start": start,
                "inputs": facts,
                "snapshots": {
                    str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in snapshots
                },
                "resample": res,
            }
            tmp = wd / (gv.CHAIN_INPUTS + ".tmp")
            tmp.write_text(json.dumps(rec, indent=1, sort_keys=True))
            os.replace(tmp, wd / gv.CHAIN_INPUTS)
            log(
                f"BOUND {model} {clip.stem}: evidence+resample, max diff {res['max_diff']}"
            )
    if refused:
        log(
            f"PRECONDITION FAILED: {len(refused)} half(s) not bound: {refused}; re-run them"
        )
        sys.exit(3)


IMPORT_OUTPUTS = ("field_polygon.json", *gv.OUTPUTS)
# the code a chain's outputs depend on: a half made elsewhere must come from the same
IMPORT_CODE = (
    "video_grouper",
    "training/cli/run_pipeline_chain.py",
    "training/gate/pinned_chain.py",
)


def import_chain(model: str, src: Path, gpu: str) -> None:
    """Place B's gate halves made on another machine (EXP-BALL-79 amendment 8). Each
    ``src/<gid>__<half>/`` holds the chain's outputs and ``produced_on.json``: the GPU, the
    commit whose code ran, and the sha256 of every input it read. A half is placed only if its
    inputs are this server's (clip, gate clip record, game.json, the selector, the pinned
    B.onnx), its code is this checkout's chain code, its detections are B's at the gate's
    stride over the whole clip, and 50 resampled frames re-detected on this server match
    (amendment 6's frames and tolerance). It is recorded like a chain run here
    (chain_inputs.json, ``bound_by`` "import"), so 008f and the later arms take it as
    recorded. A refused half is not placed; exit 3 names it."""
    import hashlib
    import shutil

    from video_grouper.pipeline.steps.ball_detect import BallDetectStepConfig

    onnx = MODELS / f"{model}.onnx"
    pin = ONNX_SHA256.get(model)
    if model != "B" or pin is None or not onnx.exists() or gv.sha256_file(onnx) != pin:
        log(f"PRECONDITION FAILED: import-chain is for B with its pinned {onnx}")
        sys.exit(3)
    games = dict(GAMES)
    refused, placed = [], []
    for hd in sorted(p for p in src.iterdir() if p.is_dir()):
        gid, _, h = hd.name.rpartition("__")
        clip = CLIPS / f"{hd.name}.mp4"
        meta_p = CLIPS / f"{hd.name}.json"
        why: list[str] = []
        if gid not in games or h not in HALVES or not clip.exists():
            log(f"REFUSED import {hd.name}: not a gate half with a clip here")
            refused.append(hd.name)
            continue
        wd = CHAIN / model / hd.name
        if wd.exists():
            log(f"REFUSED import {hd.name}: {wd} exists; set it aside first")
            refused.append(hd.name)
            continue
        po_p = hd / "produced_on.json"
        po = json.loads(po_p.read_text(encoding="utf-8")) if po_p.exists() else {}
        if po.get("gpu") != gpu:
            why.append(f"produced_on gpu {po.get('gpu')!r}, not {gpu!r}")
        code = str(po.get("code_sha") or "")
        r = subprocess.run(
            ["git", "-C", str(REPO), "diff", "--quiet", code, "HEAD", "--", *IMPORT_CODE]
        ) if code else None  # fmt: skip
        if r is None or r.returncode != 0:
            why.append(
                f"chain code at {code or 'none'} differs from HEAD (or git failed)"
            )
        gdir = Path(games[gid])
        here = {
            "clip": gv.sha256_file(clip),
            "gate_clip": gv.sha256_file(meta_p),
            "game_json": gv.sha256_file(gdir / "game.json"),
            "onnx": pin,
            "selector": gv.sha256_file(V7),
        }
        for k, v in here.items():
            if (po.get("inputs") or {}).get(k) != v:
                why.append(f"input {k} {(po.get('inputs') or {}).get(k)} is not {v}")
        missing = [n for n in IMPORT_OUTPUTS if not (hd / n).is_file()]
        if missing:
            why.append(f"outputs missing {missing}")
        # the bundle belongs to this half: the producer named the half and hashed each output
        # it made, so a file from another half (or run) copied in is refused
        if po.get("half") != hd.name:
            why.append(f"produced_on names half {po.get('half')!r}, not {hd.name!r}")
        made = po.get("outputs") or {}
        # each output is read ONCE: those bytes are hashed, checked and published, so a source
        # file changed during the import can never be what is placed (Codex round 3)
        blobs = {n: (hd / n).read_bytes() for n in IMPORT_OUTPUTS if (hd / n).is_file()}
        for n, b in blobs.items():
            if made.get(n) != hashlib.sha256(b).hexdigest():
                why.append(f"{n} is not the file produced_on hashed")
        if why:
            log(f"REFUSED import {hd.name}: {'; '.join(why[:6])}")
            refused.append(hd.name)
            continue
        det = json.loads(blobs["detections.json"].decode("utf-8"))
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        gj = json.loads(
            (gdir / "game.json").read_text(encoding="utf-8", errors="ignore")
        )
        poly = json.loads(blobs["field_polygon.json"].decode("utf-8"))
        if poly.get("polygon") != gj["field_polygon"]:
            why.append("field_polygon.json is not game.json's field polygon")
        # the detector is named by the path the producer resolved, which on another machine
        # can differ (a drive substitution resolves to its real folder). A path other than
        # this server's is accepted only when produced_on's recorded detector sha256 is the
        # pin; the bytes, not the path, decide (2026-12-07, Chili h2)
        det_path = (det.get("model") or {}).get("path")
        if det_path != str(onnx) and (po.get("inputs") or {}).get("onnx") != pin:
            why.append(f"detections name {det_path}")
        if int(det.get("stride", 0)) != BallDetectStepConfig().detect_frame_interval:
            why.append(f"stride {det.get('stride')}")
        if int(det.get("n_frames", -1)) != int(meta["n_frames"]):
            why.append(f"n_frames {det.get('n_frames')} != clip {meta['n_frames']}")
        why += gv.frame_key_problems(det.get("frames"), int(meta["n_frames"]))
        # whole, not just the sampled rows: the chain writes every stride frame of the clip
        # (empty ones included), and plans a camera and trajectory row for every frame
        n = int(meta["n_frames"])
        step = BallDetectStepConfig().detect_frame_interval
        if not why and set(det["frames"]) != {str(i) for i in range(0, n, step)}:
            why.append(f"detections do not hold every {step}th frame of the {n}")
        cam = json.loads(blobs["camera_path.json"].decode("utf-8"))
        if not isinstance(cam, dict) or len(cam.get("frames") or []) != n:
            why.append(f"camera_path does not cover the clip's {n} frames")
        traj = json.loads(blobs["trajectory.json"].decode("utf-8"))
        if not isinstance(traj, list) or len(traj) != n:
            why.append(f"trajectory does not cover the clip's {n} frames")
        if why:
            log(f"REFUSED import {hd.name}: {'; '.join(why[:6])}")
            refused.append(hd.name)
            continue
        # built beside the half's dir and renamed into place whole: a crash leaves only the
        # staging dir, which no consumer reads (they take the half's dir by name) and which a
        # re-run refuses until it is set aside by hand
        stage = wd.with_name(wd.name + ".importing")
        if stage.exists():
            log(
                f"REFUSED import {hd.name}: {stage} is left from an earlier import; set it aside"
            )
            refused.append(hd.name)
            continue
        stage.mkdir(parents=True)
        os.link(clip, stage / clip.name)
        (stage / "gate_clip.json").write_bytes(meta_p.read_bytes())
        for n, b in blobs.items():
            (stage / n).write_bytes(b)
        res = {}
        if not why:
            frames = gv.resample_frames(det["frames"].keys())
            fresh, floor, top_k = redetect(
                clip, onnx, stage / "field_polygon.json", frames, pin
            )
            worst = {"xy_px": 0.0, "size_px": 0.0, "score": 0.0}
            for g in frames:
                okf, d = gv.compare_resample(
                    det["frames"][str(g)], fresh.get(g, []), floor, top_k
                )
                if not okf:
                    why.append(f"frame {g}: {d}")
                for k in worst:
                    worst[k] = max(worst[k], d.get(k, 0.0))
            res = {"frames": frames, "max_diff": worst, "floor": floor, "top_k": top_k}
        # the staged bytes, read back just before publishing, are the ones validated
        why += [
            f"staged {n} is not the file produced_on hashed"
            for n in IMPORT_OUTPUTS
            if gv.sha256_file(stage / n) != made.get(n)
        ]
        if why:
            shutil.rmtree(stage)
            log(f"REFUSED import {hd.name}: {'; '.join(why[:6])}")
            refused.append(hd.name)
            continue
        ins = chain_inputs(model, gid, str(gdir), clip, str(onnx), V7, None, None, None)
        # the record's input digests (hashed now, after the resample) must be the ones checked
        # against produced_on at the start: an input replaced meanwhile is refused (Codex r4)
        now = {
            "clip": ins["clip"]["sha256"],
            "gate_clip": ins["gate_clip_sha256"],
            "staged gate_clip": gv.sha256_file(stage / "gate_clip.json"),
            "game_json": gv.sha256_file(gdir / "game.json"),
            "polygon": ins["polygon_sha256"],
            "onnx": ins["detector_onnx_sha256"],
            "selector": ins["selector_sha256"],
        }
        then = {
            **here,
            "staged gate_clip": here["gate_clip"],
            "polygon": gv.sha256_json(gj["field_polygon"]),
        }
        changed = [k for k in now if now[k] != then[k]]
        if changed:
            shutil.rmtree(stage)
            log(
                f"REFUSED import {hd.name}: inputs changed during the import: {changed}"
            )
            refused.append(hd.name)
            continue
        rec = gv.chain_record(ins, stage)
        rec["bound_by"] = "import"
        rec["evidence"] = {
            "rule": "EXP-BALL-79 amendment 8",
            "detector_path_recorded": det_path,
            "produced_on": po,
            "produced_on_sha256": gv.sha256_file(po_p),
            "resample": res,
        }
        (stage / gv.CHAIN_INPUTS).write_text(json.dumps(rec, indent=1, sort_keys=True))
        os.rename(stage, wd)  # fails if wd appeared meanwhile: never overwritten
        placed.append(hd.name)
        log(f"IMPORTED {model} {hd.name} from {gpu}: max diff {res['max_diff']}")
    if refused or not placed:
        log(f"PRECONDITION FAILED: imported {placed}, refused {refused}")
        sys.exit(3)


which = sys.argv[1]
if which == "bind-legacy":
    # gate_run.py bind-legacy <model> <snapshot.json> [<snapshot.json> ...]
    bind_legacy(sys.argv[2], [Path(p) for p in sys.argv[3:]])
    sys.exit(0)
if which == "import-chain":
    # gate_run.py import-chain <model> <dir of <gid>__<half> dirs> "<GPU name>"
    import_chain(sys.argv[2], Path(sys.argv[3]), sys.argv[4])
    sys.exit(0)
if len(sys.argv) > 2:
    # optional game filter, e.g. "Spencerport": the early-warning B_selB run on one game (2026-12-05).
    # Same work dirs and files as the full run, which then skips those halves.
    GAMES[:] = [g for g in GAMES if any(k in g[0] for k in sys.argv[2].split(","))]
    if not GAMES:
        log(f"ABORT game filter {sys.argv[2]!r} matches no gate game")
        sys.exit(1)
log(f"START gate chains for {which} on {[g[0] for g in GAMES]}")
if which == "B":
    run_model("B", export("B"), V7)
elif which == "champion":
    onnx_hn4 = export("hn4")
    # Niagara and Chili only (Orchestrator 2026-12-05, information only; runs last)
    run_model(
        "champion", onnx_hn4, V7, games=[g for g in GAMES if "Spencerport" not in g[0]]
    )
elif which == "C":
    # pre-declared fallback (STATUS 2026-12-05): queued only if B and B_selB both fail the gate
    run_model("C", export("C"), V7)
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
    # A's selector integrity first, always (Orchestrator ruling, round 8 (a)): it must be the
    # pinned bytes before anything else, even when a valid B PASS then skips A's information
    # run; every A_selA chain later uses a frozen copy of exactly them (EXPECT). Missing or
    # changed bytes are a failure, never a skip (round-7 review V1).
    got = gv.sha256_file(SEL_A) if Path(SEL_A).exists() else None
    if got != SEL_A_SHA256:
        log(
            f"PRECONDITION FAILED: A_selA not run: {SEL_A} is {got}, not the pinned {SEL_A_SHA256[:12]}"
        )
        sys.exit(3)
    # Skip A only on a PASS flag that re-validates now: a selectable arm, the three holdouts,
    # fingerprints equal to the current inputs, and the recomputed verdict still >= 0.90.
    # the clip videos are hashed again here, not trusted from the chain records (round-7
    # review 3): a PASS skips A's hours, so it is re-validated on the bytes
    inputs_for = gv.gate_inputs_for(CHAIN, CLIPS, FL, dict(GAMES), rehash_clips=True)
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
    EXPECT["selector_sha256"] = SEL_A_SHA256
    run_model("A_selA", onnx_a, SEL_A, start_from="A_v7")
else:
    log(f"ABORT unknown model {which}")
    sys.exit(1)
log(f"DONE gate chains for {which}")
