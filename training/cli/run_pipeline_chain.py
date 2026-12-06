"""Run the production homegrown pipeline chain on a video — the E2E harness.

Drives the REGISTERED product steps (ball_detect -> ball_select -> plan_camera ->
render) through a real manifest, exactly as the shipped pipeline runner would:
one path, no harness-only code in the middle. Use it to verify the chain on a
game segment before/after a model or step change.

The input video is COPIED into ``--work-dir`` first (artifacts land next to the
input, and the archive game dirs on F: must stay read-only), following the
pull-local-process-push rule.

    python -m training.cli.run_pipeline_chain \
      --input "F:/Heat_2012s/<game>/<segment>.mp4" \
      --polygon-from-game-json "F:/Heat_2012s/<game>/game.json" \
      --detector-onnx G:/ballresearch/selector/models/ball_detector_hn2.onnx \
      --selector-npz G:/ballresearch/selector/models/selector_v5.npz \
      --work-dir G:/ballresearch/selector/e2e/spc_seg6
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import shutil
import time
from pathlib import Path


def _sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _prepare_manifest(work: Path, src: Path, out_path: Path):
    from video_grouper.pipeline.manifest import PipelineManifest

    src = src.resolve()
    local_in = work / src.name
    if out_path.resolve() in (src, local_in.resolve()):
        raise ValueError("The render output would overwrite the input recording")
    manifest = PipelineManifest.load_or_init(work, str(local_in), str(out_path))
    identity = {"path": str(src), "sha256": _sha256(src)}
    previous = manifest.data.get("chain_input")
    if (
        Path(manifest.data["input_path"]).resolve() != local_in.resolve()
        or (previous is not None and previous != identity)
        or (Path(manifest.path).exists() and not local_in.is_file())
        or (local_in.exists() and _sha256(local_in) != identity["sha256"])
    ):
        raise ValueError(
            "Work directory belongs to a different input or its copy changed"
        )
    if not local_in.exists():
        print(f"copying {src} -> {local_in}", flush=True)
        shutil.copy2(src, local_in)
    manifest.data["chain_input"] = identity
    manifest.data["output_path"] = str(out_path)
    manifest.put("output_path", str(out_path))
    manifest.save()
    return manifest


def _check_detection_timing(detections_path: str | Path | None, accept: bool) -> None:
    """Refuse candidates unless their timing record says nothing was estimated
    (no frame without a timestamp, a real frame rate), unless the operator
    accepts it. A missing artifact or timing record is refused the same way. The
    product step processes damaged camera files and records what it estimated
    (DECISIONS 2026-12-05); an automated chain must not silently consume them."""
    if detections_path is None or not Path(detections_path).is_file():
        problem = "is missing, so its timing cannot be checked"
    else:
        art = json.loads(Path(detections_path).read_text(encoding="utf-8"))
        timing = art.get("timing")
        if not isinstance(timing, dict):
            problem = "has no timing record (made before timing was recorded)"
        elif (
            timing.get("fps_assumed") is False
            and type(timing.get("frames_with_estimated_time")) is int
            and timing["frames_with_estimated_time"] == 0
        ):
            return
        else:
            problem = (
                "has estimated or incomplete timing: frame rate assumed="
                f"{timing.get('fps_assumed')}, frames with estimated time="
                f"{timing.get('frames_with_estimated_time')}"
            )
    if accept:
        print(f"accepting candidates {detections_path}: it {problem}", flush=True)
        return
    raise SystemExit(
        f"candidates {detections_path} {problem}; "
        "pass --accept-estimated-timing to use it"
    )


async def _run(args) -> None:
    import video_grouper.pipeline.register_steps  # noqa: F401
    from video_grouper.pipeline import create_step
    from video_grouper.pipeline.base import StepContext

    work = Path(args.work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    src = Path(args.input)
    local_in = work / src.name
    out_path = work / args.out_name
    manifest = _prepare_manifest(work, src, out_path)

    if args.polygon_from_game_json:
        gj = json.loads(
            Path(args.polygon_from_game_json).read_text(
                encoding="utf-8", errors="ignore"
            )
        )
        polygon = gj["field_polygon"]
    else:
        polygon = json.loads(Path(args.polygon).read_text(encoding="utf-8"))["polygon"]
    field_file = work / "field_polygon.json"
    field_file.write_text(json.dumps({"polygon": polygon}))

    manifest.put("field_polygon_path", str(field_file))
    ctx = StepContext(group_dir=work, team_name=None, storage_path=work)

    chain: list[tuple[str, dict]] = [
        (
            "ball_detect",
            {
                "model_path": args.detector_onnx,
                "detect_frame_interval": args.stride,
                "detect_target_width": args.target_width,
            },
        ),
        (
            "ball_select",
            # no --selector-npz: use the selector shipped inside the model
            {"select_model_path": args.selector_npz} if args.selector_npz else {},
        ),
        (
            "plan_camera",
            {"plan_zoom_scale": args.plan_zoom_scale}
            if args.plan_zoom_scale is not None
            else {},
        ),
        ("render", _render_cfg(args.render_size, args.render_bitrate)),
    ]
    names = [n for n, _ in chain]
    if args.start_at:
        # Reuse the earlier steps' artifacts already in the work dir (the steps
        # write them next to the input under these fixed names).
        chain = chain[names.index(args.start_at) :]
        for key, fname in (
            ("detections_path", "detections.json"),
            ("trajectory_path", "trajectory.json"),
            ("camera_path_path", "camera_path.json"),
        ):
            if manifest.get(key) is None and (local_in.parent / fname).exists():
                manifest.put(key, str(local_in.parent / fname))
        # Every later step works from these candidates: check them before any.
        _check_detection_timing(
            manifest.get("detections_path"), args.accept_estimated_timing
        )
    for name, cfg in chain:
        step = create_step(name, cfg)
        t0 = time.time()
        print(f"=== {name} ===", flush=True)
        ok = await step.run(manifest, ctx)
        print(f"=== {name}: ok={ok} in {time.time() - t0:.0f}s ===", flush=True)
        if not ok:
            raise SystemExit(f"{name} returned False")
        manifest.save()
        if name == "ball_detect":
            _check_detection_timing(
                manifest.get("detections_path"), args.accept_estimated_timing
            )
        if name == args.stop_after:
            print(f"stopped after {name} (artifacts in {work})", flush=True)
            return
    print(f"chain complete -> {out_path}", flush=True)


def _render_cfg(size: str | None, bitrate: str | None = None) -> dict:
    cfg: dict = {}
    if size:
        w, h = (int(v) for v in size.lower().split("x"))
        cfg |= {"render_output_width": w, "render_output_height": h}
    if bitrate:
        cfg["render_video_bitrate"] = bitrate
    return cfg


def main() -> None:
    # The steps report progress via logging (detect: every 100 sampled frames);
    # surface it on stdout so a redirected task log shows liveness.
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="source video (copied to work dir)")
    poly = ap.add_mutually_exclusive_group(required=True)
    poly.add_argument("--polygon", help='json file with {"polygon": [[x,y]...]}')
    poly.add_argument(
        "--polygon-from-game-json", help="game.json to read field_polygon from"
    )
    ap.add_argument("--detector-onnx", required=True)
    ap.add_argument(
        "--selector-npz",
        default=None,
        help="selector .npz; omit to use the one embedded in the detector model",
    )
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out-name", default="broadcast.mp4")
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--target-width", type=int, default=None)
    ap.add_argument(
        "--stop-after",
        choices=["ball_detect", "ball_select", "plan_camera"],
        default=None,
        help="stop after this step (e.g. check the track before rendering)",
    )
    ap.add_argument(
        "--start-at",
        choices=["ball_select", "plan_camera", "render"],
        default=None,
        help="skip earlier steps, reusing their artifacts already in --work-dir",
    )
    ap.add_argument(
        "--plan-zoom-scale",
        type=float,
        default=None,
        help="plan_camera's zoom_scale (view width multiplier); omit for the product default",
    )
    ap.add_argument(
        "--render-size", default=None, help="render output WxH, e.g. 960x540"
    )
    ap.add_argument("--render-bitrate", default=None, help="e.g. 1M (default 8M)")
    ap.add_argument(
        "--accept-estimated-timing",
        action="store_true",
        help="use candidates whose frame times were estimated (a damaged file)",
    )
    args = ap.parse_args()
    asyncio.run(_run(args))


if __name__ == "__main__":
    main()
