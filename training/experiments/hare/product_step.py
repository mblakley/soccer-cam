"""The product's Hare detect step itself, run over one video made from a game's segments.

The product reads one video and a game here is several segments, so their packets are copied, not re-encoded, into one
file in ``--stage``; ``--frames`` stops after that many. Then ``ball_detect._run_hare_pointer`` of ``--product`` (a clean
checkout of the product branch) runs on it and writes its candidates file, with the decoder it chooses (``--chip off``
sets ``hardware_decode`` off, ``--skip-far`` ``hare_skip_far_crops`` on). The tiles of every look go to ``tiles.json``. ``--choose`` then has the product's clip
framer choose the path, written as ``hare-track-evidence.json``. ``--same-as FILE`` compares the candidates with another
run's and fails on the first difference.

Usage: python product_step.py --product CHECKOUT --game-dir DIR --b-model B.onnx --person-model P.onnx --hare DIR
           --way b-hare2s-prev --stage DIR --out DIR [--frames 2000] [--chip off] [--choose] [--skip-far]
           [--same-as candidates.json]
"""

import argparse
import json
import logging
import subprocess
import sys
import time
from pathlib import Path

SAME = ("frames", "people", "hare_alone_frames", "n_frames")


def one_video(segments: list[Path], out: Path, limit: int | None) -> int:
    """The segments' video packets, one after the other, in ``out``; how many."""
    import av  # noqa: PLC0415

    count, begin, stream, base = 0, 0, None, None
    with av.open(str(out), "w") as made:
        for path in segments:
            if limit is not None and count >= limit:
                break
            with av.open(str(path)) as box:
                video = box.streams.video[0]
                if stream is None:
                    base = video.time_base
                    stream = made.add_stream_from_template(video)
                elif video.time_base != base:
                    raise SystemExit("refused: the segments' clocks differ")
                tick = int(1 / (video.average_rate * base))
                first, end = None, begin
                for packet in box.demux(video):
                    if packet.dts is None:
                        continue
                    if limit is not None and count >= limit:
                        break
                    first = packet.dts if first is None else first
                    packet.pts = packet.pts - first + begin
                    packet.dts = packet.dts - first + begin
                    end = packet.dts + (packet.duration or tick)
                    packet.stream = stream
                    made.mux(packet)
                    count += 1
                begin = end
    return count


def first_difference(mine: dict, other: dict) -> str | None:
    for key in SAME:
        a, b = mine.get(key), other.get(key)
        if isinstance(a, dict) and isinstance(b, dict):
            for look in sorted(set(a) | set(b), key=int):
                if a.get(look) != b.get(look):
                    return f"{key} at {look}: {a.get(look)} against {b.get(look)}"
        elif a != b:
            return f"{key}: {str(a)[:200]} against {str(b)[:200]}"
    a, b = mine["hare"]["tiles_a_look"], other["hare"]["tiles_a_look"]
    return None if a == b else f"tiles_a_look: {a} against {b}"


def path_of(track: dict, finds: dict) -> dict:
    """``{frame: [x, y, source]}`` as ``clip_path.choose`` writes it."""
    path = {}
    for t, xy in zip(track["frames"], track["ball_xy"], strict=True):
        if xy is None:
            continue
        seen = any((r[0] - xy[0]) ** 2 + (r[1] - xy[1]) ** 2 <= 900 for r in finds[str(t)])  # fmt: skip
        path[str(t)] = [float(xy[0]), float(xy[1]), "chosen" if seen else "interp"]
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("product", "game-dir", "b-model", "person-model", "hare", "stage", "out"):  # fmt: skip
        ap.add_argument(f"--{name}", type=Path, required=True)
    ap.add_argument("--way", required=True)
    ap.add_argument("--frames", type=int)
    ap.add_argument("--chip", choices=("on", "off"), default="on")
    ap.add_argument("--choose", action="store_true")
    ap.add_argument("--skip-far", action="store_true")
    ap.add_argument("--same-as", type=Path)
    a = ap.parse_args(argv)
    git = ["git", "-C", str(a.product)]
    commit = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output([*git, "status", "--porcelain"], text=True).strip():
        raise SystemExit("refused: the product checkout is not clean")
    sys.path.insert(0, str(a.product))
    sys.dont_write_bytecode = True
    from video_grouper.inference.runtime_select import (
        select_onnx_runtime,  # noqa: PLC0415  # fmt: skip
    )

    select_onnx_runtime()
    import numpy as np  # noqa: PLC0415

    from video_grouper.inference.detr_detector import DetrBoxDetector  # noqa: PLC0415
    from video_grouper.inference.model_runtime import open_model  # noqa: PLC0415
    from video_grouper.pipeline.steps import ball_detect  # noqa: PLC0415

    if not Path(ball_detect.__file__).resolve().is_relative_to(a.product.resolve()):
        raise SystemExit(f"refused: the product came from {ball_detect.__file__}")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout)  # fmt: skip
    gj = json.loads((a.game_dir / "game.json").read_bytes())
    if int(gj.get("video_rotation", 0) or 0):
        raise SystemExit("refused: a rotated game")
    a.out.mkdir(parents=True, exist_ok=False)
    a.stage.mkdir(parents=True, exist_ok=True)
    segments = sorted(gj["segments"], key=lambda s: int(s["global_offset"]))
    video = a.stage / f"one-{a.frames or 'all'}.mp4"
    want = sum(int(s["frames"]) for s in segments)
    want = min(want, a.frames) if a.frames else want
    if not video.exists():
        part = video.with_suffix(".part.mp4")
        made = one_video([a.game_dir / f"{s['seg']}.mp4" for s in segments], part, a.frames)  # fmt: skip
        if made != want:
            raise SystemExit(f"refused: {made} packets, {want} frames expected")
        part.replace(video)

    tiles: dict[str, list] = {}
    real = DetrBoxDetector.detect_tiles

    def told(self, bgr, origins):
        tiles[str(len(tiles))] = [[int(x), int(y)] for x, y in origins]
        return real(self, bgr, origins)

    DetrBoxDetector.detect_tiles = told
    cfg = ball_detect.BallDetectStepConfig(hare_model_path=str(a.hare), hare_way=a.way, person_model_path=str(a.person_model), hardware_decode=a.chip == "on", **({"hare_skip_far_crops": True} if a.skip_far else {}))  # fmt: skip
    session = open_model(a.b_model, True)
    status: list[dict] = []
    began = time.time()
    polygon = np.asarray(gj["field_polygon"], np.float32)
    art_path = a.out / "candidates.json"
    ball_detect._run_hare_pointer(str(video), str(art_path), session, polygon, cfg, None, True, status.append, None)  # fmt: skip
    art = json.loads(art_path.read_bytes())
    if art["n_frames"] != want:
        raise SystemExit(f"refused: the step read {art['n_frames']} of {want} frames")
    # tiles.json numbers the second reading's calls in order: the looks, in order
    looks = sorted(art["frames"], key=int)
    (a.out / "tiles.json").write_text(json.dumps({"calls": tiles, "looks": looks}))
    receipt = {"product": commit, "way": a.way, "skip_far": a.skip_far, "hare_read_ahead": getattr(cfg, "hare_read_ahead", None), "chip_asked": a.chip == "on", "n_frames": art["n_frames"], "looks": len(looks),
               "tiles_a_look": art["hare"]["tiles_a_look"], "seconds": art["hare"]["seconds"], "status": status,
               "detect_s": round(time.time() - began, 1)}  # fmt: skip
    if a.choose:
        from video_grouper.pipeline.steps.clip_framer import (  # noqa: PLC0415  # fmt: skip
            ClipFramerSettings,
            solve_clip_framer,
        )

        (a.out / "field.json").write_text(json.dumps({"polygon": gj["field_polygon"]}))
        settings = ClipFramerSettings(select_clip_framer=True, select_framer_view="wider")  # fmt: skip
        tick = time.time()
        solve_clip_framer(art, str(a.out / "field.json"), a.out / "trajectory.json", settings)  # fmt: skip
        track = json.loads((a.out / "clip-framer-track.json").read_bytes())
        (a.out / "hare-track-evidence.json").write_text(json.dumps({"variant": "chosen", "final": path_of(track, art["frames"])}))  # fmt: skip
        receipt["choose_s"] = round(time.time() - tick, 1)
    if a.same_as:
        difference = first_difference(art, json.loads(a.same_as.read_bytes()))
        receipt["same_as"] = str(a.same_as)
        receipt["first_difference"] = difference
    (a.out / "receipt.json").write_text(json.dumps(receipt, indent=1, default=str))
    print(json.dumps(receipt, default=str))
    if receipt.get("first_difference"):
        raise SystemExit("different")


if __name__ == "__main__":
    main()
