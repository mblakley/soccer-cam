"""Run B (box-query detector) on ONE recording segment through the product ball_detect
step, and write the segment's provenance sidecar. FORTNITE-OP job driver (D:/opstage/bif).

Every check hard-fails (non-zero exit, no sidecar written):
  - a real segment names the detector's training record (a sha256);
  - the repo is at the pinned commit with a clean tree;
  - the input, game.json and ONNX hashes are the ones the server recorded at staging;
  - the ONNX session's first provider is CUDAExecutionProvider (no silent CPU/DirectML);
  - decoded frames == the frame count game.json records for the segment (or the clip);
  - a real segment is upright as decoded: game.json video_rotation and the stream's own
    display rotation are both 0 (the chain decodes with PyAV, which ignores the tag; see
    DECISIONS 2026-06-26), so tag-method games are refused, not detected upside down;
  - the input, game.json and ONNX hash the same after the chain as before it;
  - detections.json is candidates/2 at the requested stride.
The sidecar is written last, atomically, with "complete": true.

Outputs are model candidates: inputs to search and selection only, never training targets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def stream_rotation(p: Path, refuse: bool = False) -> int:
    """The display rotation PyAV reports on the first decoded frame (0 when untagged).

    With ``refuse`` a tagged frame fails the job through the product's own rule
    (video_grouper.utils.video_rotation.refuse_rotated), so this driver and the product agree on
    what counts as rotated. Needs the pinned repo on sys.path.
    """
    import av

    with av.open(str(p)) as c:
        for fr in c.decode(video=0):
            if refuse:
                from video_grouper.utils.video_rotation import (
                    RotatedVideoError,
                    refuse_rotated,
                )

                try:
                    refuse_rotated(fr, p)
                except RotatedVideoError as e:
                    fail(
                        f"{e} (the chain decodes with PyAV, which ignores the display tag)"
                    )
            return int(fr.rotation or 0)
    fail(f"{p}: no video frame decoded")
    return 0


def fail(msg: str) -> None:
    print(f"FAIL: {msg}", flush=True)
    raise SystemExit(3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--pinned-sha", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--input-sha256", required=True)
    ap.add_argument("--game-json", required=True)
    ap.add_argument("--game-json-sha256", required=True)
    ap.add_argument("--segment", required=True, help="segment name in game.json")
    ap.add_argument("--expect-frames", type=int, required=True)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--onnx-sha256", required=True)
    ap.add_argument(
        "--ckpt-sha256", required=True, help="B_final checkpoint, hashed on the server"
    )
    ap.add_argument("--training-record", default=None, help="B's published.json digest")
    ap.add_argument("--in-detector-training", choices=["true", "false"], required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--mode", choices=["calibration", "real"], required=True)
    ap.add_argument("--clip-note", default=None, help="calibration clip provenance")
    a = ap.parse_args()
    # a real segment's sidecar must name the detector's training record (a calibration clip
    # need not: its output is never used)
    if a.mode == "real" and not re.fullmatch(r"[0-9a-f]{64}", a.training_record or ""):
        fail(
            f"--training-record must be a sha256 for a real segment, got {a.training_record!r}"
        )

    repo = Path(a.repo)
    # the guard runs jobs as the console user; the clone belongs to the training account
    git = ["git", "-c", "safe.directory=*", "-C", str(repo)]
    head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output([*git, "status", "--porcelain"], text=True).strip()
    if head != a.pinned_sha or dirty:
        fail(f"repo at {head} dirty={bool(dirty)}; pinned {a.pinned_sha}")

    inp, gjp, onnx = Path(a.input), Path(a.game_json), Path(a.onnx)
    for p, want in (
        (inp, a.input_sha256),
        (gjp, a.game_json_sha256),
        (onnx, a.onnx_sha256),
    ):
        got = sha256(p)
        if got != want.lower():
            fail(f"{p}: sha256 {got} != staged {want}")
    gj = json.loads(gjp.read_text(encoding="utf-8"))
    seg = next((s for s in gj["segments"] if s["seg"] == a.segment), None)
    if seg is None:
        fail(f"segment {a.segment} not in {gjp}")
    if a.mode == "real" and a.expect_frames != seg["frames"]:
        fail(f"--expect-frames {a.expect_frames} != game.json frames {seg['frames']}")
    sys.path.insert(0, str(repo))
    rotation = {
        "game_json": int(gj.get("video_rotation", 0) or 0),
        "stream": stream_rotation(inp, refuse=a.mode == "real"),
    }
    if a.mode == "real" and rotation["game_json"]:
        fail(
            f"rotation {rotation}: game.json records a video_rotation, so this segment would be"
            " detected upside down against its upright polygon"
        )

    # imported from the pinned repo just put on sys.path; ruff versions disagree on how to
    # sort this block (first-party or not), so it is left as written
    # isort: off
    import onnxruntime as ort
    from training.data_prep.reference_label_dataset import held_out_digest

    import video_grouper.pipeline.steps.ball_detect as bd_step
    from video_grouper.pipeline.steps.ball_detect import BallDetectStepConfig

    # isort: on

    seen: dict = {}
    orig = bd_step.create_session

    def checked_session(*args, **kw):
        s = orig(*args, **kw)
        seen["providers"] = s.get_providers()
        if not seen["providers"] or seen["providers"][0] != "CUDAExecutionProvider":
            fail(f"ONNX session providers {seen['providers']}: CUDA did not load")
        return s

    bd_step.create_session = checked_session

    work = Path(a.work_dir)
    if work.exists() and any(work.iterdir()):
        fail(f"{work} is not empty; a killed or earlier run is never resumed into")
    step_cfg = {
        "model_path": str(onnx),
        "detect_frame_interval": a.stride,
        "detect_target_width": None,
    }
    full_cfg = BallDetectStepConfig(**step_cfg).model_dump()

    import training.cli.run_pipeline_chain as chain

    sys.argv = [
        "run_pipeline_chain",
        "--input",
        str(inp),
        "--polygon-from-game-json",
        str(gjp),
        "--detector-onnx",
        str(onnx),
        "--work-dir",
        str(work),
        "--stride",
        str(a.stride),
        "--stop-after",
        "ball_detect",
    ]
    t0 = time.time()
    started = datetime.now().astimezone().isoformat(timespec="seconds")
    chain.main()
    wall = time.time() - t0
    # the chain reopens the input, game.json and ONNX: they must be the bytes checked above
    for p, want in (
        (inp, a.input_sha256),
        (gjp, a.game_json_sha256),
        (onnx, a.onnx_sha256),
    ):
        got = sha256(p)
        if got != want.lower():
            fail(f"{p} changed during the run: sha256 {got} != {want}")
    if "providers" not in seen:
        fail("the ONNX session was never created through the checked path")

    det_path = work / "detections.json"
    det = json.loads(det_path.read_text(encoding="utf-8"))
    if det.get("schema") != "candidates/2" or det.get("stride") != a.stride:
        fail(f"detections schema {det.get('schema')} stride {det.get('stride')}")
    if det.get("n_frames") != a.expect_frames:
        fail(f"decoded {det.get('n_frames')} frames, expected {a.expect_frames}")
    n_det = len(range(0, a.expect_frames, a.stride))
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    ).stdout.strip()

    sidecar = {
        "kind": "candidates (model output): inputs to search and selection only, never training targets",
        "mode": a.mode,
        "game_id": gj["game_id"],
        "game_json_sha256": a.game_json_sha256.lower(),
        "segment": a.segment,
        "global_offset": seg["global_offset"],
        "segment_frames": seg["frames"],
        "input": {
            "name": inp.name,
            "sha256": a.input_sha256.lower(),
            "size": inp.stat().st_size,
            "decoded_frames": det["n_frames"],
            "rotation": rotation,
            "clip_note": a.clip_note,
        },
        "grid": {
            "stride": a.stride,
            "phase": "per input file from local frame 0",
            "global_frame_id": "global_offset + local index",
            "detected_frames": n_det,
        },
        "detector": {
            "onnx": onnx.name,
            "onnx_sha256": a.onnx_sha256.lower(),
            "checkpoint": "gate/B_final/checkpoint_best_ema.pth",
            "checkpoint_sha256": a.ckpt_sha256.lower(),
            "training_record_sha256": a.training_record,
            "in_detector_training": a.in_detector_training == "true",
        },
        "held_out_games_sha256": held_out_digest(),
        "code": {
            "commit": head,
            "clean": True,
            "entry": "training.cli.run_pipeline_chain --stop-after ball_detect",
        },
        "step_config": full_cfg,
        "runtime": {
            "providers": seen["providers"],
            "onnxruntime": ort.__version__,
            "gpu": gpu,
            "host": os.environ.get("COMPUTERNAME"),
            "started": started,
            "wall_s": round(wall, 1),
            "s_per_detected_frame": round(wall / n_det, 3),
        },
        "detections": {"file": det_path.name, "sha256": sha256(det_path)},
        "complete": True,
    }
    tmp = work / "sidecar.json.tmp"
    tmp.write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    os.replace(tmp, work / "sidecar.json")
    print(
        f"OK {a.segment} wall {wall:.0f}s, {wall / n_det:.3f} s/detected frame",
        flush=True,
    )


if __name__ == "__main__":
    main()
