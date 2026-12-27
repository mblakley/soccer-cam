"""The product's Hare pointer over a game kept as segments, then the product's framer, for the check against the live run.

Everything that finds and chooses is the product's own code, taken from ``--product`` (a clean checkout of the product
branch): ``hare_pointer.run`` with its search, second scoring and tiles, and ``solve_clip_framer``. Only the reading is
this program's: the product reads one video, a game here is several segments, each copied into ``--stage`` and read
with the product's decoder. Writes ``finds.json``, ``people.json`` and the path as ``hare-track-evidence.json``.

Usage: python product_hare.py --product CHECKOUT --game-dir DIR --b-model B.onnx --person-model P.onnx --hare DIR
           --way b-hare2s-prev --stage DIR --out DIR
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path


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
    from video_grouper.inference.hare_search import (  # noqa: PLC0415  # fmt: skip
        HareSearch,
        read_manifest,
    )

    from video_grouper.inference import hare_pointer  # noqa: PLC0415
    from video_grouper.inference.ball_detector import DetectorConfig  # noqa: PLC0415
    from video_grouper.inference.detr_detector import DetrBoxDetector  # noqa: PLC0415
    from video_grouper.inference.model_runtime import open_model  # noqa: PLC0415
    from video_grouper.inference.phase_detector import persons  # noqa: PLC0415
    from video_grouper.pipeline.steps.clip_framer import (  # noqa: PLC0415  # fmt: skip
        ClipFramerSettings,
        solve_clip_framer,
    )
    from video_grouper.pipeline.steps.render_video import (  # noqa: PLC0415  # fmt: skip
        native_frames,
        open_render_source,
    )

    if not Path(hare_pointer.__file__).resolve().is_relative_to(a.product.resolve()):
        raise SystemExit(f"refused: the product came from {hare_pointer.__file__}")
    a.out.mkdir(parents=True, exist_ok=False)
    a.stage.mkdir(parents=True, exist_ok=True)
    gj = json.loads((a.game_dir / "game.json").read_bytes())
    if int(gj.get("video_rotation", 0) or 0):
        raise SystemExit("refused: a rotated game")
    segments = sorted(gj["segments"], key=lambda s: int(s["global_offset"]))
    width, height = int(segments[0]["w"]), int(segments[0]["h"])
    polygon = np.asarray(gj["field_polygon"], np.float32)
    local = []
    for s in segments:
        copy = a.stage / f"{s['seg']}.mp4"
        if not copy.exists():
            shutil.copyfile(a.game_dir / f"{s['seg']}.mp4", copy.with_suffix(".part"))
            copy.with_suffix(".part").replace(copy)
        local.append((int(s["global_offset"]), str(copy)))
    with open_render_source(local[0][1], False) as probe:
        fps = float(probe.streams.video[0].average_rate)

    began, reading_s = time.time(), []

    def frames(wanted):
        tick, last = time.time(), 0
        for offset, path in local:
            with open_render_source(path, False) as box:
                i = offset
                for packet in box.demux(box.streams.video[0]):
                    for frame in native_frames(packet, path):
                        if wanted(i):
                            yield i, frame.to_ndarray(format="bgr24")
                        i += 1
                        if i % 2000 == 0:
                            print(f"reading {len(reading_s) + 1}: frame {i}, {time.time() - began:.0f} s", flush=True)  # fmt: skip
                last = i
        reading_s.append(time.time() - tick)
        return last

    spec, hare_sha256 = read_manifest(a.hare)
    session = open_model(a.b_model, True)
    detector = DetrBoxDetector(session, DetectorConfig(polygon, width, height, stride=hare_pointer.LOOK))  # fmt: skip
    person_session = open_model(a.person_model, True)
    hare_session = open_model(a.hare / "hare.onnx", True)
    providers = [s.get_providers()[0] for s in (session, person_session, hare_session)]
    if set(providers) != {"CUDAExecutionProvider"}:
        raise SystemExit(f"refused: not all models are on the graphics card: {providers}")  # fmt: skip
    found = hare_pointer.run(frames, HareSearch(hare_session, spec, polygon, width, height), lambda bgr: persons(bgr, person_session),
                             detector, json.loads((a.hare / "scorer.json").read_bytes()), fps, a.way)  # fmt: skip
    detector.close()
    finds = {str(t): rows for t, rows in found["frames"].items()}
    people = {str(t): boxes for t, boxes in found["people"].items()}
    (a.out / "finds.json").write_text(json.dumps({"game": gj["game_id"], "frames": finds}))  # fmt: skip
    (a.out / "people.json").write_text(json.dumps(people))

    art = {"src_w": width, "src_h": height, "n_frames": found["decoded"], "fps": fps, "frames": finds, "people": people,
           "hare": {"way": a.way}}  # fmt: skip
    if "alone" in found:
        art["hare_alone_frames"] = {str(t): rows for t, rows in found["alone"].items()}
    (a.out / "field.json").write_text(json.dumps({"polygon": gj["field_polygon"]}))
    settings = ClipFramerSettings(select_clip_framer=True, select_framer_view="wider")
    tick = time.time()
    solve_clip_framer(art, str(a.out / "field.json"), a.out / "trajectory.json", settings)  # fmt: skip
    track = json.loads((a.out / "clip-framer-track.json").read_bytes())
    (a.out / "hare-track-evidence.json").write_text(json.dumps({"variant": "chosen", "final": path_of(track, finds)}))  # fmt: skip
    receipt = {"product": commit, "way": a.way, "hare_sha256": hare_sha256, "looks": len(finds), "frames": found["decoded"],
               "providers": providers, "tiles_a_look": found["tiles_a_look"], "reading_s": reading_s,
               "choose_s": time.time() - tick, "seconds": time.time() - began}  # fmt: skip
    (a.out / "receipt.json").write_text(json.dumps(receipt, indent=1))
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
