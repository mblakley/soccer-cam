"""The product's first reading again over a game already searched: the small model's finds and the players of every look.

``hare_pointer.search_and_players`` of ``--product`` (a clean checkout), with the far-tile player search, over the videos
in order, frames counted on across them, read with the product's decoder. The ball detector's finds of the earlier run
are not touched. Writes ``hare_finds.json``, ``people.json`` and ``receipt.json`` (players a look, before and after).

Usage: python product_players.py --product CHECKOUT --person-model P.onnx --hare DIR --out DIR
           [--before people.json or candidates.json] (--polygon game.json VIDEO [VIDEO ...] | --game-dir DIR --stage DIR)
"""

import argparse
import contextlib
import functools
import json
import logging
import shutil
import subprocess
import sys
import time
from pathlib import Path


def a_look(people: dict) -> float:
    return round(sum(map(len, people.values())) / len(people), 2)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("product", "person-model", "hare", "out"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    for name in ("polygon", "game-dir", "stage", "before"):
        ap.add_argument(f"--{name}", type=Path)
    ap.add_argument("videos", type=Path, nargs="*")
    a = ap.parse_args(argv)
    if a.game_dir:  # a game kept as segments, copied here before it is read
        a.polygon = a.game_dir / "game.json"
        gj = json.loads(a.polygon.read_bytes())
        if int(gj.get("video_rotation", 0) or 0):
            raise SystemExit("refused: a rotated game")
        a.stage.mkdir(parents=True, exist_ok=True)
        a.videos = []
        for s in sorted(gj["segments"], key=lambda s: int(s["global_offset"])):
            copy = a.stage / f"{s['seg']}.mp4"
            if not copy.exists():
                shutil.copyfile(a.game_dir / copy.name, copy.with_suffix(".part"))
                copy.with_suffix(".part").replace(copy)
            a.videos.append(copy)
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
    import av  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    from video_grouper.inference.hare_pointer import TOP, best  # noqa: PLC0415
    from video_grouper.inference.hare_search import (  # noqa: PLC0415  # fmt: skip
        HareSearch,
        read_manifest,
    )

    from video_grouper.inference import hare_pointer  # noqa: PLC0415
    from video_grouper.inference.ball_detector import (  # noqa: PLC0415  # fmt: skip
        chip_decoder,
        decoded_frames,
    )
    from video_grouper.inference.model_runtime import open_model  # noqa: PLC0415
    from video_grouper.inference.person_tiles import (
        TiledPersonDetector,  # noqa: PLC0415
    )
    from video_grouper.utils.video_rotation import refuse_rotated  # noqa: PLC0415

    if not Path(hare_pointer.__file__).resolve().is_relative_to(a.product.resolve()):
        raise SystemExit(f"refused: the product came from {hare_pointer.__file__}")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout)  # fmt: skip
    a.out.mkdir(parents=True, exist_ok=False)
    spec, hare_sha256 = read_manifest(a.hare)
    polygon = np.asarray(
        json.loads(a.polygon.read_bytes())["field_polygon"], np.float32
    )
    with av.open(str(a.videos[0])) as box:
        stream = box.streams.video[0]
        width, height, fps = stream.codec_context.width, stream.codec_context.height, float(stream.average_rate)  # fmt: skip
        for frame in box.decode(stream):
            refuse_rotated(frame, a.videos[0])
            break
    search = HareSearch(open_model(a.hare / "hare.onnx", True), spec, polygon, width, height)  # fmt: skip
    person_session = open_model(a.person_model, True)
    persons = TiledPersonDetector(person_session, polygon, width, height).detect
    decoders, began = [], time.time()

    def frames(wanted):
        count = 0
        for video in a.videos:
            open_video = functools.partial(av.open, str(video))
            chip = chip_decoder(open_video)
            name, convert, open_frames = chip or ("software", None, open_video)
            decoders.append(name)
            with contextlib.closing(
                decoded_frames(
                    open_frames,
                    lambda i, at=count: wanted(at + i),
                    fps,
                    thread_count=0 if chip else 4,
                    queue_frames=8,
                    cpu_resume=open_video if chip else None,
                    **({"to_bgr": convert} if chip else {}),
                )  # fmt: skip
            ) as reader:
                for frame in reader:
                    if frame.bgr is not None:
                        yield count, frame.bgr
                    count += 1
                    if count % 4000 == 0:
                        logging.info("frame %d, %.0f s", count, time.time() - began)
        return count

    finds, people, looks = hare_pointer.search_and_players(frames, search, persons)
    (a.out / "hare_finds.json").write_text(json.dumps({str(t): best(rows, TOP) for t, rows in finds.items()}))  # fmt: skip
    people = {str(t): boxes for t, boxes in people.items()}
    (a.out / "people.json").write_text(json.dumps(people))
    receipt = {"product": commit, "hare_sha256": hare_sha256, "videos": [str(v) for v in a.videos], "decoders": decoders,
               "looks": looks, "players_a_look": a_look(people), "seconds": round(time.time() - began, 1)}  # fmt: skip
    if a.before:
        old = json.loads(a.before.read_bytes())
        old = old.get("people", old)
        receipt |= {"players_a_look_before": a_look(old), "looks_before": len(old), "same_looks": old.keys() == people.keys()}  # fmt: skip
    (a.out / "receipt.json").write_text(json.dumps(receipt, indent=1))
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
