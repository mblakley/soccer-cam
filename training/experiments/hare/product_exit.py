"""A finished Hare run's second reading again, with the exit tile kept (EXP-HARE-EXIT-TILE).

``--saved`` is a folder ``product_step.py`` wrote for the same game: its players and Hare finds stand for the first
reading, so only the second is run, by ``--product``'s own decoder and detector. The saved finds are the 12 best of
each look; they are scored again and each look's tiles compared with the tiles the saved run read (``tiles.json``).
A run without that file is checked by its finds alone: ``other_finds_nothing_added``.

Usage: python product_exit.py --product CHECKOUT --saved DIR --game-dir DIR --b-model B.onnx --person-model P.onnx
           --hare DIR --stage DIR --out DIR
"""

import argparse
import contextlib
import json
import logging
import subprocess
import sys
import time
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path

FLOOR, NEAR_PX, HOLD_S = 0.2, 150.0, 60.0


class ExitTile:
    """Which extra tile a look reads. ``near``: is a place within ``NEAR_PX`` of the outline; ``tile_of``: its tile."""

    def __init__(self, near: Callable, tile_of: Callable, fps: float):
        self.near, self.tile_of, self.fps = near, tile_of, fps
        self.last, self.missed = (
            None,
            0,
        )  # the last find of FLOOR or more: (frame, x, y)

    def before(self, frame: int):
        # the look right after the find reads its tile anyway; the rule begins once that look has found nothing
        if self.last is None or not self.missed:
            return None
        then, x, y = self.last
        if (frame - then) / self.fps > HOLD_S + 1e-6 or not self.near(x, y):
            return None
        return self.tile_of(x, y)

    def after(self, frame: int, finds: list) -> None:
        top = max(finds, key=lambda f: f[2], default=None)
        if top is not None and top[2] >= FLOOR:
            self.last, self.missed = (frame, top[0], top[1]), 0
        else:
            self.missed += 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("product", "saved", "game-dir", "b-model", "person-model", "hare", "stage", "out"):  # fmt: skip
        ap.add_argument(f"--{name}", type=Path, required=True)
    a = ap.parse_args(argv)
    git = ["git", "-C", str(a.product)]
    commit = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output([*git, "status", "--porcelain"], text=True).strip():
        raise SystemExit("refused: the product checkout is not clean")
    # before the product's path: it has a training folder of its own
    from training.experiments.hare.product_step import one_video  # noqa: PLC0415

    sys.path.insert(0, str(a.product))
    sys.dont_write_bytecode = True
    from video_grouper.inference.runtime_select import (
        select_onnx_runtime,  # noqa: PLC0415  # fmt: skip
    )

    select_onnx_runtime()
    import cv2  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    from video_grouper.inference import hare_pointer  # noqa: PLC0415
    from video_grouper.inference.model_runtime import open_model  # noqa: PLC0415
    from video_grouper.pipeline.steps import ball_detect  # noqa: PLC0415

    if not Path(ball_detect.__file__).resolve().is_relative_to(a.product.resolve()):
        raise SystemExit(f"refused: the product came from {ball_detect.__file__}")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout)  # fmt: skip
    saved = json.loads((a.saved / "candidates.json").read_bytes())
    told_tiles = a.saved / "tiles.json"
    read = json.loads(told_tiles.read_bytes()) if told_tiles.exists() else None
    way = saved["hare"]["way"]
    if way != "b-hare2s-prev":
        raise SystemExit(f"refused: the saved run is {way}")
    if sha256((a.hare / "scorer.json").read_bytes()).hexdigest() != saved["hare"]["scorer_sha256"]:  # fmt: skip
        raise SystemExit("refused: another scorer than the saved run's")
    gj = json.loads((a.game_dir / "game.json").read_bytes())
    if int(gj.get("video_rotation", 0) or 0):
        raise SystemExit("refused: a rotated game")
    polygon = np.asarray(gj["field_polygon"], np.float32)
    a.out.mkdir(parents=True, exist_ok=False)
    a.stage.mkdir(parents=True, exist_ok=True)
    segments = sorted(gj["segments"], key=lambda s: int(s["global_offset"]))
    want = sum(int(s["frames"]) for s in segments)
    video = a.stage / "one-all.mp4"
    if not video.exists():
        part = video.with_suffix(".part.mp4")
        made = one_video([a.game_dir / f"{s['seg']}.mp4" for s in segments], part, None)
        if made != want:
            raise SystemExit(f"refused: {made} packets, {want} frames expected")
        part.replace(video)
    finds = {int(t): rows for t, rows in saved["hare_finds_frames"].items()}
    old = {int(t): rows for t, rows in saved["frames"].items()}
    looks = sorted(finds)
    names = [str(t) for t in looks]
    if read and names != read["looks"]:
        raise SystemExit("refused: the saved tiles are of other looks")
    calls: dict[str, list] = {}
    told: dict = {}

    def near(x, y):
        return abs(cv2.pointPolygonTest(polygon, (float(x), float(y)), True)) <= NEAR_PX

    def run(frames, search, persons, detector, weights, fps, name):
        origins, k = detector.origins, hare_pointer.WAYS[name]
        scored = hare_pointer.rescore(finds, search.polygon, weights, fps)

        def tile_of(x, y):
            i = hare_pointer.holding(origins, x, y)
            return None if i is None else tuple(origins[i])

        pointed, differ, before = {}, 0, []
        for n, t in enumerate(looks):
            if not read:
                pointed[t] = {tuple(o) for o in hare_pointer.tiles_of_look(origins, scored[t], [], k)}  # fmt: skip
                continue
            was = {tuple(o) for o in read["calls"][str(n)]}
            mine = hare_pointer.tiles_of_look(origins, scored[t], before, k)
            points = hare_pointer.tiles_of_look(origins, scored[t], [], k)
            if {tuple(o) for o in mine} != was:
                differ += 1
                prev = hare_pointer.best(before, 1)
                drop = tile_of(*prev[0][:2]) if prev and prev[0][2] >= FLOOR else None
                points = [o for o in was if o != drop]
            pointed[t], before = {tuple(o) for o in points}, old[t]
        rows_of, previous, count = {}, [], {"asked": 0, "added": 0, "same_tiles_other_finds": 0, "other_finds_nothing_added": 0, "tiles": 0}  # fmt: skip
        keep = ExitTile(near, tile_of, fps)
        decoded = 0

        def reading():
            nonlocal decoded
            decoded = yield from frames(lambda i: i % hare_pointer.LOOK == 0)

        with contextlib.closing(reading()) as pictures:
            for n, (i, bgr) in enumerate(pictures):
                if n >= len(looks) or i != looks[n]:
                    raise ValueError("the reading's looks are not the saved run's")
                prev = hare_pointer.best(previous, 1)
                want_tiles = set(pointed[i])
                if prev and prev[0][2] >= FLOOR:
                    want_tiles.add(tile_of(*prev[0][:2]))
                extra = keep.before(i)
                added = extra is not None and extra not in want_tiles
                if extra is not None:
                    count["asked"] += 1
                    count["added"] += added
                    want_tiles.add(extra)
                tiles = [o for o in origins if tuple(o) in want_tiles]
                calls[str(n)] = [[int(x), int(y)] for x, y in tiles]
                previous = detector.detect_tiles(bgr, tiles)
                keep.after(i, previous)
                rows_of[i] = hare_pointer.best(previous, hare_pointer.TOP)
                count["tiles"] += len(tiles)
                # the saved rows may hold x, y, score only
                mine = [list(map(float, r))[: len(old[i][0]) if old[i] else 4] for r in rows_of[i]]  # fmt: skip
                other = mine != old[i]
                count["other_finds_nothing_added"] += other and not added
                if other and read and {tuple(o) for o in read["calls"][str(n)]} == want_tiles:  # fmt: skip
                    count["same_tiles_other_finds"] += 1
        if len(rows_of) != len(looks) or decoded != saved["n_frames"]:
            raise ValueError(f"{len(rows_of)} looks and {decoded} frames, not the saved run's")  # fmt: skip
        told.update(count, scoring_differed=differ if read else None, looks=len(looks))
        return {"frames": rows_of, "people": {int(t): boxes for t, boxes in saved["people"].items()},
                "tiles_a_look": count["tiles"] / len(looks), "decoded": decoded, "scored_s": time.monotonic(),
                "hare_finds": finds}  # fmt: skip

    hare_pointer.run = run
    cfg = ball_detect.BallDetectStepConfig(hare_model_path=str(a.hare), hare_way=way, person_model_path=str(a.person_model))  # fmt: skip
    session = open_model(a.b_model, True)
    began = time.time()
    ball_detect._run_hare_pointer(str(video), str(a.out / "candidates.json"), session, polygon, cfg, None, True, lambda _: None, None)  # fmt: skip
    (a.out / "tiles.json").write_text(json.dumps({"calls": calls, "looks": names}))  # fmt: skip
    art = json.loads((a.out / "candidates.json").read_bytes())
    receipt = told | {"product": commit, "rule": "exit-tile", "saved": str(a.saved), "tiles_a_look": art["hare"]["tiles_a_look"],
                      "saved_tiles_a_look": saved["hare"]["tiles_a_look"], "seconds": round(time.time() - began, 1)}  # fmt: skip
    (a.out / "receipt.json").write_text(json.dumps(receipt, indent=1))
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
