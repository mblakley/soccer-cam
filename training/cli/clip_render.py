"""Render one clip through several camera paths and stack them in one video.

Each path is a camera_path/1 artifact over global frames. Every frame of
``[start, end)`` is decoded once from the raw segments (frame-exact, display rotation
applied), each path's view is rendered with the product renderer's own projection
(``_frame_view`` + ``_warp_frame``, cylindrical, cv2 remap), scaled to the panel size,
captioned, and the panels are stacked top to bottom. Output: H.264, one frame per source
frame, at the clip's average frame rate.
"""

import argparse
import json
import time
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import numpy as np

from training.cli.clip_render_motion import load_motion
from training.cli.clip_render_stitch import load_stitch
from training.cli.cohort_measure import RenderedView, clip_command
from video_grouper.pipeline.steps.render import _frame_view, _warp_frame


def load_path(path: Path | bytes):
    art = json.loads(path if isinstance(path, bytes) else path.read_bytes())
    return np.asarray(art["frames"], dtype=float), int(art.get("g_start", 0))


def caption(image, text):
    import cv2  # noqa: PLC0415

    cv2.rectangle(image, (0, 0), (12 + 14 * len(text), 40), (0, 0, 0), -1)
    cv2.putText(
        image,
        text,
        (8, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return image


def main():
    import av  # noqa: PLC0415
    import cv2  # noqa: PLC0415

    from training.data_prep.segment_decode import (
        iter_frames_from_segments,  # noqa: PLC0415
    )

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--game-json", type=Path, required=True)
    p.add_argument("--segments-dir", type=Path, required=True)
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--end", type=int, required=True)
    p.add_argument(
        "--path",
        type=Path,
        action="append",
        required=True,
        help="camera_path/1, top first",
    )
    p.add_argument("--label", action="append", required=True)
    p.add_argument("--panel", default="1280x720")
    p.add_argument("--fps", type=float, required=True)
    p.add_argument("--bitrate", default="10M")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--motion", type=Path, help="Stabilization prepared for this clip")
    p.add_argument(
        "--stitch-profile", type=Path, help="Reviewed native seam correction"
    )
    args = p.parse_args()
    if len(args.path) != len(args.label):
        raise SystemExit("one label per path")
    cv2.setNumThreads(4)
    game_bytes = args.game_json.read_bytes()
    game = json.loads(game_bytes)
    game_sha256 = sha256(game_bytes).hexdigest()
    motion_bytes = args.motion.read_bytes() if args.motion is not None else None
    motion = (
        load_motion(
            motion_bytes,
            game=game,
            game_sha256=game_sha256,
            start=args.start,
            end=args.end,
            segments_dir=args.segments_dir,
        )
        if motion_bytes is not None
        else None
    )
    stitch = load_stitch(
        args.stitch_profile,
        game=game,
        game_sha256=game_sha256,
        start=args.start,
        end=args.end,
        segments_dir=args.segments_dir,
        verified_source_sha256=(
            {segment.name: segment.motion.input_sha256 for segment in motion.segments}
            if motion is not None
            else None
        ),
    )
    inset = motion.safe_inset if motion is not None else (0, 0)
    vrot = int(game.get("video_rotation") or 0)
    width = int(game["segments"][0]["w"])
    height = int(game["segments"][0]["h"])
    polygon = np.asarray(game["field_polygon"], dtype=np.float32).reshape(-1, 2)
    view = RenderedView(polygon, width, height)
    if view.cfg.render_experiment_projection:
        raise ValueError("Full-game release renders require fractional projection")
    out_w, out_h = view.cfg.render_output_width, view.cfg.render_output_height
    pw, ph = (int(v) for v in args.panel.split("x"))
    path_bytes = [p.read_bytes() for p in args.path]
    paths = [load_path(data) for data in path_bytes]
    for (cmds, g0), p in zip(paths, args.path, strict=True):
        if g0 > args.start or g0 + len(cmds) < args.end:
            raise SystemExit(f"{p.name} does not cover [{args.start}, {args.end})")
    wanted = list(range(args.start, args.end))
    rate = Fraction(round(args.fps * 1000), 1000)
    started = time.monotonic()
    warp_s = 0.0
    count = 0
    tmp = args.output.with_suffix(".partial.mp4")
    with av.open(str(tmp), mode="w") as out:
        stream = out.add_stream("h264", rate=rate)
        stream.width, stream.height = pw, ph * len(paths)
        stream.pix_fmt = "yuv420p"
        stream.bit_rate = int(float(args.bitrate.rstrip("M")) * 1_000_000)
        expected = args.start
        for g, image in iter_frames_from_segments(
            args.segments_dir, game["segments"], wanted, vrot, hwaccel=False
        ):
            if g != expected:
                raise SystemExit(f"decode skipped from {expected} to {g}")
            expected += 1
            t = time.monotonic()
            stitch.apply_in_place(image, g)
            sampling = motion.sampling_for(g) if motion is not None else None
            panels = []
            for (cmds, g0), label in zip(paths, args.label, strict=True):
                command = clip_command(cmds[g - g0])
                params, yaw = _frame_view(
                    command,
                    view.geometry,
                    view.cfg,
                    view.yaw_min,
                    view.yaw_max,
                    width,
                    height,
                    out_w,
                    out_h,
                )
                rendered = _warp_frame(
                    image,
                    view.geometry,
                    view.cfg,
                    params,
                    yaw,
                    None,
                    sampling=sampling,
                    inset=inset,
                )
                panel = cv2.resize(rendered, (pw, ph), interpolation=cv2.INTER_AREA)
                panels.append(caption(panel, label))
            warp_s += time.monotonic() - t
            frame = av.VideoFrame.from_ndarray(np.vstack(panels), format="bgr24")
            frame.pts = count
            frame.time_base = 1 / rate
            for packet in stream.encode(frame):
                out.mux(packet)
            count += 1
            if count % 500 == 0:
                print(
                    f"rendered {count}/{len(wanted)} frames, {time.monotonic() - started:.0f} s",
                    flush=True,
                )
        for packet in stream.encode():
            out.mux(packet)
    if count != len(wanted):
        raise SystemExit(f"rendered {count} of {len(wanted)} frames")
    tmp.replace(args.output)
    receipt = {
        "output": args.output.name,
        "frames": count,
        "paths": [p.name for p in args.path],
        "path_sha256": [sha256(data).hexdigest() for data in path_bytes],
        "labels": args.label,
        "seconds": time.monotonic() - started,
        "warp_seconds": warp_s,
        "experiment_projection": view.cfg.render_experiment_projection,
        "stabilization": (
            {
                "strength": motion.strength,
                "sha256": sha256(motion_bytes).hexdigest(),
                "start": motion.start,
                "end": motion.end,
                "source_segments": len(motion.segments),
                "safe_inset": motion.safe_inset,
            }
            if motion is not None and motion_bytes is not None
            else None
        ),
        "stitch": stitch.receipt(),
    }
    args.output.with_suffix(".json").write_text(
        json.dumps(receipt, indent=1), encoding="utf-8"
    )
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
