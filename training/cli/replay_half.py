"""Build both EXP-BALL-82 J2 B_selB halves under one approved game manifest."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from training.cli.gate_verdict import frame_key_problems
from training.cli.j2_manifest import (
    CHAIN_REVISION,
    DETECT_OUTPUTS,
    DETECTOR_SHA,
    REPLAY_OUTPUTS,
    GamePin,
    load_pins,
    read_json,
    require_sha,
)
from training.cli.stage_half_clips import fail, sha256_file


def replay(a: argparse.Namespace) -> None:
    staged = Path(a.staged).resolve()
    code = Path(a.chain_code).resolve()
    revision = (code / "REVISION").read_text().strip()
    if revision != CHAIN_REVISION:
        fail(f"{code}: revision {revision}, expected {CHAIN_REVISION}")

    game = staged / "game.json"
    gj = read_json(game)
    gid = gj["game_id"]
    pins = load_pins(Path(a.manifest).resolve(), a.manifest_sha)
    if gid not in pins or gj.get("video_rotation") != 0:
        fail(f"{gid}: replay requires an approved unrotated deciding game")
    pin = pins[gid]
    detected = Path(a.detected).resolve() / pin.gpu
    out = Path(a.out).resolve() / pin.gpu / gid
    if out.exists():
        fail(f"output path already exists: {out}")

    # Refuse an incomplete game or a mixed placement before starting either replay.
    receipts = {
        stem: pin.receipt(detected / stem, stem, "ball_detect") for stem in pin.stems()
    }
    game_sha = sha256_file(game)
    sources_sha = sha256_file(staged / "sources.json")
    for producer, _ in receipts.values():
        inputs = producer["inputs"]
        if (inputs["game_json"], inputs["sources_json"]) != (game_sha, sources_sha):
            fail(f"{gid}: both GPU halves must use this staged game and sources")
    require_sha(staged / "B.onnx", DETECTOR_SHA)

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".j2-replay-", dir=out.parent) as path:
        scratch = Path(path)
        selector = scratch / "selector.npz"
        shutil.copyfile(pin.selector, selector)
        require_sha(selector, pin.selector_sha)
        final = scratch / "final"
        for stem, (producer, producer_sha) in receipts.items():
            replay_half(
                a.python, code, staged, detected / stem, scratch / stem, final / stem,
                selector, pin, stem, producer, producer_sha,
            )  # fmt: skip
        final.rename(out)
    print(f"REPLAYED {gid} -> {out}", flush=True)


def replay_half(
    python: str,
    code: Path,
    staged: Path,
    detected: Path,
    work: Path,
    final: Path,
    selector: Path,
    pin: GamePin,
    stem: str,
    producer: dict,
    producer_sha: str,
) -> None:
    inputs = producer["inputs"]
    clip = staged / f"{stem}.mp4"
    sidecar = staged / f"{stem}.json"
    require_sha(sidecar, inputs["gate_clip"])
    meta = read_json(sidecar)
    guard = {"stride": 4, **{k: meta[k] for k in ("g_offset", "n_frames", "play")}}
    if (
        meta["game_id"] != pin.gid
        or f"{pin.gid}__h{meta['half']}" != stem
        or any(producer["grid"].get(k) != v for k, v in guard.items())
    ):
        fail("GPU producer grid differs from the staged half")

    work.mkdir()
    local_clip = work / clip.name
    os.link(clip, local_clip)
    require_sha(local_clip, inputs["clip"])
    for name in DETECT_OUTPUTS:
        shutil.copyfile(detected / name, work / name)
        require_sha(work / name, producer["outputs"][name])
    detections = read_json(work / "detections.json")
    frames = detections["frames"]
    problems = frame_key_problems(frames, meta["n_frames"])
    if problems:
        fail(f"{stem}: {'; '.join(problems)}")
    if (
        (detections["stride"], detections["n_frames"]) != (4, meta["n_frames"])
        or len(frames) != (meta["n_frames"] + 3) // 4
        or any(int(frame) % 4 for frame in frames)
    ):
        fail(f"{stem}: detections do not match the declared stride-4 half grid")

    cmd = [
        python, "-u", "-m", "training.cli.run_pipeline_chain",
        "--input", str(local_clip), "--polygon-from-game-json", str(staged / "game.json"),
        "--detector-onnx", str(staged / "B.onnx"), "--selector-npz", str(selector),
        "--work-dir", str(work), "--start-at", "ball_select", "--stop-after", "plan_camera",
    ]  # fmt: skip
    env = {
        **os.environ,
        "PYTHONPATH": str(code),
        "PYTHONUTF8": "1",
        "CUDA_VISIBLE_DEVICES": "",
    }
    subprocess.run(cmd, cwd=code, env=env, check=True)

    for name in DETECT_OUTPUTS:
        require_sha(work / name, producer["outputs"][name])
    final.mkdir(parents=True)
    shutil.copyfile(sidecar, final / "gate_clip.json")
    outputs = {}
    for name in REPLAY_OUTPUTS:
        (work / name).rename(final / name)
        outputs[name] = sha256_file(final / name)
    record = {
        **producer,
        "stage": "plan_camera",
        "inputs": {
            **inputs,
            "approval_manifest": pin.manifest_sha,
            "selector": pin.selector_sha,
            "detection_producer": producer_sha,
        },
        "outputs": outputs,
    }
    (final / "produced_on.json").write_text(
        json.dumps(record, indent=1), encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--staged", required=True, help="game's staged input directory")
    ap.add_argument("--detected", required=True, help="root of GPU-namespaced outputs")
    ap.add_argument(
        "--out", required=True, help="replay root on the same volume as --staged"
    )
    ap.add_argument("--chain-code", required=True)
    ap.add_argument(
        "--manifest", required=True, help="approved J2 recipe, selector and placement"
    )
    ap.add_argument(
        "--manifest-sha", required=True, help="independently recorded manifest SHA256"
    )
    ap.add_argument("--python", default=sys.executable)
    replay(ap.parse_args(argv))


if __name__ == "__main__":
    main()
