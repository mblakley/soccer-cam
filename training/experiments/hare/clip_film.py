"""Make a film of the start of a clip from a path that was chosen earlier.

``--work`` is a folder ``clip_path`` left behind: its camera path and field outline are used. The product's
own renderer draws the view, with the clip's stabilization and seam correction if they are given; both name
the video they belong to, and so does the path, so another video is refused. The film is the first
``--seconds`` of the clip, which is not a choice of a good or a bad part. ``--below FILM`` also puts the whole
clip under an earlier film of it, to compare two framings. Runs on the processor only.

    python -m training.experiments.hare.clip_film --clip clip.mp4 --work PATH_DIR --out film.mp4
        [--seconds 60] [--motion render-motion.json] [--stitch reviewed-native-stitch.json]
        [--below earlier-whole.mp4] --require-clean
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from training.experiments.hare import run_version


def cut(whole: Path, out: Path, seconds: float) -> int:
    """Copy the first ``seconds`` without encoding again; returns the number of pictures."""
    import av  # noqa: PLC0415

    kept = 0
    with av.open(str(whole)) as src, av.open(str(out), "w") as dst:
        video = src.streams.video[0]
        to = dst.add_stream_from_template(video)
        for packet in src.demux(video):
            # packets come in decoding order, so any first part of them can be played
            if packet.size == 0:
                break
            if packet.dts is not None and packet.dts * packet.time_base >= seconds:
                break
            packet.stream = to
            dst.mux(packet)
            kept += 1
    return kept


def named(view: np.ndarray, name: str) -> np.ndarray:
    """The picture with ``name`` on a dark ground in its upper left corner."""
    import cv2  # noqa: PLC0415

    if name:
        font, scale = cv2.FONT_HERSHEY_SIMPLEX, view.shape[0] / 720
        (w, h), below = cv2.getTextSize(name, font, scale, 2)
        cv2.rectangle(view, (0, 0), (w + 24, h + below + 20), (0, 0, 0), -1)
        cv2.putText(view, name, (12, h + 12), font, scale, (255, 255, 255), 2, cv2.LINE_AA)  # fmt: skip
    return view


def stack(top: Path, bottom: Path, out: Path, size=(1280, 720), names=("", "")) -> int:
    """Both films in one picture, one above the other; refused if their pictures do not pair up."""
    import av  # noqa: PLC0415

    from video_grouper.utils.video_rotation import refuse_rotated  # noqa: PLC0415

    count, part = 0, out.with_suffix(".partial.mp4")
    with (
        av.open(str(top)) as a,
        av.open(str(bottom)) as b,
        av.open(str(part), "w") as dst,
    ):
        stream = dst.add_stream("libx264", rate=a.streams.video[0].average_rate)
        stream.width, stream.height, stream.pix_fmt = size[0], 2 * size[1], "yuv420p"
        stream.options = {"crf": "20", "preset": "veryfast"}
        for pair in zip(a.decode(video=0), b.decode(video=0), strict=True):
            views = []
            for frame, path, name in zip(pair, (top, bottom), names, strict=True):
                refuse_rotated(frame, path)
                view = frame.reformat(*size, format="rgb24").to_ndarray()
                views.append(named(np.ascontiguousarray(view), name))
            dst.mux(
                stream.encode(av.VideoFrame.from_ndarray(np.vstack(views), "rgb24"))
            )
            count += 1
        dst.mux(stream.encode())
    part.replace(out)
    return count


def main(argv=None):
    from video_grouper.pipeline.steps.render import (  # noqa: PLC0415
        RenderStep,
        RenderStepConfig,
        config_for_camera_path,
    )

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clip", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--motion", type=Path)
    ap.add_argument("--stitch", type=Path)
    ap.add_argument("--below", type=Path, help="an earlier film of the whole clip")
    ap.add_argument("--names", nargs=2, default=("", ""), metavar=("TOP", "BOTTOM"), help="with --below: a name on each half")  # fmt: skip
    ap.add_argument("--require-clean", action="store_true")
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    version = run_version.capture(a)
    with open(a.clip, "rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    receipt = json.loads((a.work / "cpu-receipt.json").read_bytes())
    if receipt["source_sha256"] != sha:
        raise SystemExit("refused: the path is of another video")
    camera = a.work / "clip-framer-camera-path.json"
    config = config_for_camera_path(RenderStepConfig(), json.loads(camera.read_bytes()))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    whole = a.out.with_name(f"{a.out.stem}-whole.mp4")
    tick = time.time()
    RenderStep(config)._render_with_motion(
        a.clip,
        whole,
        str(camera),
        str(a.work / "field_polygon.json"),
        str(a.motion) if a.motion else None,
        a.stitch,
    )
    took = time.time() - tick
    pictures = cut(whole, a.out, a.seconds)
    if a.below:
        run_version.progress("the whole clip is drawn; stacking the two films")
        both = a.out.with_name(f"{a.out.stem}-stacked.mp4")
        stack(a.below, whole, both, names=a.names)
    if a.require_clean:
        run_version.check_unchanged(version)
    done = {
        "source_sha256": sha,
        "path_version": receipt["version"],
        "every": receipt["every"],
        "pictures": pictures,
        "render_seconds": took,
        "version": version,
    }
    a.out.with_suffix(".json").write_text(json.dumps(done))
    print(f"{a.out}: {pictures} pictures, the whole clip drawn in {took:.0f} s")


if __name__ == "__main__":
    main()
