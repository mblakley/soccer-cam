"""Build an EXP-BALL-82 J2 B_selB half from its verified GPU detections."""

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
from training.cli.stage_half_clips import fail, sha256_file

DETECTOR_SHA = "0207b0c170c69efb44c5a5179f52cf92db1bb3f7cc86777b816c4f0dadf8ce30"
DETECT_OUTPUTS = ("field_polygon.json", "detections.json")
REPLAY_OUTPUTS = (*DETECT_OUTPUTS, "trajectory.json", "camera_path.json")


def read_json(path: Path) -> dict:
    return json.loads(path.read_bytes())


def require_sha(path: Path, expected: str) -> str:
    digest = sha256_file(path)
    if digest != expected:
        fail(f"{path}: SHA256 {digest}, expected {expected}")
    return digest


def replay(a: argparse.Namespace) -> None:
    staged = Path(a.staged).resolve()
    detected = Path(a.detected).resolve()
    code = Path(a.chain_code).resolve()
    out = Path(a.out).resolve()
    if out.exists():
        fail(f"output path already exists: {out}")
    revision = (code / "REVISION").read_text().strip()
    if revision != a.expect_revision:
        fail(f"{code}: revision {revision}, expected {a.expect_revision}")

    producer_path = detected / "produced_on.json"
    producer_sha = sha256_file(producer_path)
    producer = read_json(producer_path)
    if (
        producer["experiment"],
        producer["stage"],
        producer["code_sha"],
        producer["gpu"],
    ) != (
        "EXP-BALL-82 J2",
        "ball_detect",
        revision,
        a.expect_gpu,
    ):
        fail("GPU producer does not match the J2 detection placement and revision")

    inputs = producer["inputs"]
    game = staged / "game.json"
    require_sha(game, inputs["game_json"])
    gj = read_json(game)
    gid = gj["game_id"]
    stem = producer["half"]
    if (
        gj.get("video_rotation") != 0
        or producer["game_id"] != gid
        or stem not in (f"{gid}__h1", f"{gid}__h2")
    ):
        fail("GPU producer must describe one of this unrotated game's halves")
    clip = staged / f"{stem}.mp4"
    sidecar = staged / f"{stem}.json"
    require_sha(sidecar, inputs["gate_clip"])
    meta = read_json(sidecar)
    guard = {
        "stride": 4,
        **{key: meta[key] for key in ("g_offset", "n_frames", "play")},
    }
    if (
        meta["game_id"] != gid
        or f"{gid}__h{meta['half']}" != stem
        or any(producer["grid"].get(k) != v for k, v in guard.items())
    ):
        fail("GPU producer grid differs from the staged half")
    require_sha(staged / "sources.json", inputs["sources_json"])
    onnx = staged / "B.onnx"
    if inputs["onnx"] != DETECTOR_SHA:
        fail("GPU producer used a different detector")
    require_sha(onnx, DETECTOR_SHA)

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".j2-replay-", dir=out.parent) as path:
        work = Path(path)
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
        selector = work / "selector.npz"
        shutil.copyfile(a.selector, selector)
        require_sha(selector, a.selector_sha)

        cmd = [
            a.python, "-u", "-m", "training.cli.run_pipeline_chain",
            "--input", str(local_clip), "--polygon-from-game-json", str(game),
            "--detector-onnx", str(onnx), "--selector-npz", str(selector),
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
        final = work / "final"
        final.mkdir()
        outputs = {}
        for name in REPLAY_OUTPUTS:
            (work / name).rename(final / name)
            outputs[name] = sha256_file(final / name)
        record = {
            **producer,
            "stage": "plan_camera",
            "inputs": {
                **inputs,
                "selector": a.selector_sha,
                "detection_producer": producer_sha,
            },
            "outputs": outputs,
        }
        (final / "produced_on.json").write_text(
            json.dumps(record, indent=1), encoding="utf-8"
        )
        final.rename(out)
    print(f"REPLAYED {stem} -> {out}", flush=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--staged", required=True, help="game's staged input directory")
    ap.add_argument("--detected", required=True, help="GPU detector output for a half")
    ap.add_argument(
        "--out", required=True, help="new directory on the same volume as --staged"
    )
    ap.add_argument("--chain-code", required=True)
    ap.add_argument("--expect-revision", required=True)
    ap.add_argument("--expect-gpu", required=True)
    ap.add_argument(
        "--selector", required=True, help="the approved game-specific selector"
    )
    ap.add_argument("--selector-sha", required=True)
    ap.add_argument("--python", default=sys.executable)
    replay(ap.parse_args(argv))


if __name__ == "__main__":
    main()
