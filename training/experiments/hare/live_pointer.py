"""The pointer ways run for real: Detector B on just the tiles a way asks for, look by look, with its requests written down.

The replay (``two_stage_finds.py``) strikes, from Detector B's saved whole-field finds, the tiles a way would not have looked
at. Here the video is decoded and Detector B runs on those tiles only, so what it lists comes from them alone and the next
look's tiles follow from it. The tiles are chosen by the replay's rules and on its grid. The Hare's finds are taken as saved:
it searches the whole field at every look, so they are what it would see live.

``--k K`` the tiles that hold the Hare's best K finds of the look; ``--keep none`` plus the tile of Detector B's best find of
the look before (``b-hareK-prev``); ``keep`` plus the tile of its last place, kept until a new one (``-keep``); ``keepc`` plus
one tile centred on that place (``-keepc``). ``--every-second`` the Hare's finds at every second look only (``-2nd``).

``--path hare-track-evidence.json`` is the second pass of ``-twice``: at the frame between two looks, one tile centred on the
place the first path has there (``clip_path.py --ball-only``); its ``--out`` goes to ``clip_path.py --between``.

The finds are written as ``clip_path.py --finds`` reads them, beside the tiles of every look and the seconds each part took.

Usage: python -m training.experiments.hare.live_pointer --game-dir DIR --hare h1.json h2.json --b-model B.onnx --b-sha256 SHA
           --k 3 --keep none --stage DIR --out finds.json [--every-second] [--path FILE] [--looks N] [--require-clean]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import psutil

from training.experiments.hare import run_version
from training.experiments.hare import two_stage_finds as two
from training.experiments.hare.common import sha256_bytes

FLOOR = 0.2  # two_stage_finds --expect-floor
EVERY = 8
SCHEMA = "hare_live_pointer/1"


def centred(xy, size) -> tuple[int, int]:
    """The corner of a tile with ``xy`` in its middle, or as near that as the picture allows."""
    return tuple(max(0, min(round(v) - two.TILE // 2, side - two.TILE)) for v, side in zip(xy[:2], size, strict=True))  # fmt: skip


def origins_of(grid, hare_rows: list, prev: list, last, keep: str, k: int, size) -> list[tuple]:  # fmt: skip
    """The tiles of one look. ``prev``: the finds of the look before; ``last``: the last place kept."""
    held: set = set()
    for f in two.best(hare_rows, k):
        held |= grid.holding(f[0], f[1], "nearest")
    if keep == "none":
        for f in two.best(prev, 1):
            if f[2] >= FLOOR:
                held |= grid.holding(f[0], f[1], "nearest")
    elif keep == "keep" and last:
        held |= grid.holding(last[0], last[1], "nearest")
    out = [(int(grid.origins[i][0]), int(grid.origins[i][1])) for i in sorted(held)]
    if keep == "keepc" and last:
        out.append(centred(last, size))
    return out


def pointed(looks: list[int], hare: dict, grid, seen, k: int, keep: str, size) -> tuple[dict, dict]:  # fmt: skip
    """``seen(frame, origins)`` gives Detector B's finds of those tiles. Returns the finds and the tiles of every look."""
    finds, tiles, first = {}, {}, two.begins(looks)
    prev, last = [], None
    for t in looks:
        if t in first:
            prev, last = [], None
        origins = origins_of(grid, hare.get(t, []), prev, last, keep, k, size)
        rows = seen(t, origins)
        finds[t], tiles[t], prev = two.best(rows, two.TOP), origins, rows
        if top := [f for f in two.best(rows, 1) if f[2] >= FLOOR]:
            last = top[0]
    return finds, tiles


def pointed_wary(looks: list[int], hare: dict, grid, seen, k: int, size, polygon) -> tuple[dict, dict, dict]:  # fmt: skip
    """``two_stage_finds.run_wary`` with the outline (``-wary-field-kept``), Detector B run as it asks. ``seen`` and the first two
    returns as ``pointed``; the third says what waited. The path still has to be chosen with ``clip_path --wary --wary-field``."""
    tiles: dict = {}

    def detect(t, held, squares):
        origins = [(int(grid.origins[i][0]), int(grid.origins[i][1])) for i in sorted(held)]  # fmt: skip
        tiles[t] = origins + [centred(p, size) for p in squares]
        return seen(t, tiles[t])

    did: dict = {}
    finds = two.run_wary(grid, {}, hare, looks, k, "nearest", FLOOR, did, (polygon, size), detect)[0]  # fmt: skip
    return finds, tiles, did


def between_places(path: dict, looks: list[int], fps: float) -> dict:
    """``{frame between two looks: the place the path has there, or None}``, filled in as ``clip_path.look_between`` does."""
    from training.experiments.hare.game_table import BRIDGE_S  # noqa: PLC0415
    from training.experiments.hare.path_score import fill  # noqa: PLC0415

    seen = sorted(int(t) for t, p in path.items() if p[2] != "interp")
    xy = np.array([path[str(t)][:2] for t in seen], float).reshape(-1, 2)
    places = fill(seen, xy, max(looks) + 1, round(BRIDGE_S * fps))
    have = set(looks)
    return {t + EVERY // 2: None if np.isnan(places[t + EVERY // 2][0]) else (float(places[t + EVERY // 2][0]), float(places[t + EVERY // 2][1])) for t in looks if t + EVERY in have}  # fmt: skip


class Tiles:
    """Detector B on chosen tiles of the frames of a game, decoded in order."""

    def __init__(self, session, game_dir: Path, gj: dict, frames: list[int], stage: Path, log: Path | None = None):  # fmt: skip
        self.log = log
        from training.experiments.hare.field_score import staged_frames  # noqa: PLC0415

        segments = sorted(gj["segments"], key=lambda s: int(s["global_offset"]))
        rotation = int(gj.get("video_rotation", 0) or 0)
        stage.mkdir(parents=True, exist_ok=True)
        self.session, self.gj, self.rotation = session, gj, rotation
        self.pictures = staged_frames(game_dir, segments, set(frames), rotation, stage)
        self.detector, self.seconds = None, {"decode": 0.0, "ball": 0.0}
        self.lowest_free_gb = float("inf")

    def __call__(self, t: int, origins: list[tuple]) -> list:
        from video_grouper.inference.ball_detector import (  # noqa: PLC0415  # fmt: skip
            DetectorConfig,
            DetectorFrame,
        )
        from video_grouper.inference.detr_detector import (
            DetrBoxDetector,  # noqa: PLC0415  # fmt: skip
        )

        self.lowest_free_gb = min(self.lowest_free_gb, psutil.virtual_memory().available / 2**30)  # fmt: skip
        tick = time.time()
        got, image = next(self.pictures)
        if got != t:
            raise SystemExit(f"refused: frame {got} came where {t} was wanted")
        self.seconds["decode"] += time.time() - tick
        height, width = image.shape[:2]
        if self.detector is None:
            polygon = np.asarray(self.gj["field_polygon"], np.float32)
            config = DetectorConfig(polygon, width, height, stride=1, video_rotation=self.rotation)  # fmt: skip
            self.detector = DetrBoxDetector(self.session, config)
            grid = two.Grid(two.field_band_rect(polygon, width, height))
            if {tuple(map(int, o)) for o in grid.origins} != set(map(tuple, self.detector.origins)):  # fmt: skip
                raise SystemExit("refused: the replay's tiles are not the detector's")
        if not origins:
            return []
        tick = time.time()
        xs, ys = [o[0] for o in origins], [o[1] for o in origins]
        rect = max(0, min(xs)), max(0, min(ys)), min(width, max(xs) + two.TILE), min(height, max(ys) + two.TILE)  # fmt: skip
        rows = self.detector._detect_tiles(DetectorFrame(image, t, 0.0), rect, origins)
        self.seconds["ball"] += time.time() - tick
        rows = [list(map(float, r)) for r in rows]
        if self.log:  # each tile by itself, after the answer: what it lists before the tiles' finds are merged and cut
            each = [self.detector._detect_tiles(DetectorFrame(image, t, 0.0), rect, [o]) for o in origins]  # fmt: skip
            with self.log.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"look": t, "tiles": origins, "per_tile": [[list(map(float, r)) for r in e] for e in each], "merged": rows}) + "\n")  # fmt: skip
        return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--game-dir", type=Path, required=True)
    ap.add_argument("--hare", type=Path, nargs="+", required=True)
    ap.add_argument("--b-model", type=Path, required=True)
    ap.add_argument("--b-sha256", required=True)
    ap.add_argument("--stage", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--k", type=int)
    ap.add_argument("--keep", choices=("none", "keep", "keepc", "wary"), default="none")
    ap.add_argument("--every-second", action="store_true")
    ap.add_argument("--path", type=Path, help="the first path: the pass between the looks")  # fmt: skip
    ap.add_argument("--looks", type=int, help="only this many looks, for a trial")
    ap.add_argument("--provider", default="CUDAExecutionProvider")
    ap.add_argument("--fps", type=float, default=20.0)
    ap.add_argument("--require-clean", action="store_true")
    ap.add_argument("--log-tiles", action="store_true", help="beside --out, a line a look: every tile's finds by itself")  # fmt: skip
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    if not a.path and not a.k:
        raise SystemExit("refused: a way needs --k")
    if sha256_bytes(a.b_model.read_bytes()) != a.b_sha256.lower():
        raise SystemExit("refused: the digest of --b-model differs")
    version = run_version.capture(a)
    from training.cli.b_person_rows import _session  # noqa: PLC0415

    session = _session(a.b_model, a.provider)
    if session.get_providers()[0] != a.provider:
        raise SystemExit(f"refused: the model did not load on {a.provider}")
    gj = json.loads((a.game_dir / "game.json").read_bytes())
    size = int(gj["segments"][0]["w"]), int(gj["segments"][0]["h"])
    hare = two.join(a.hare)
    looks = sorted(hare)[: a.looks]
    began = time.time()
    if a.path:
        places = between_places(json.loads(a.path.read_bytes())["final"], looks, a.fps)
        frames = sorted(places)
        tiles_of = Tiles(session, a.game_dir, gj, frames, a.stage)
        tiles = {
            t: [] if places[t] is None else [centred(places[t], size)] for t in frames
        }
        finds = {t: two.best(tiles_of(t, tiles[t]), two.TOP) for t in frames}
    else:
        if a.every_second:
            hare = {t: hare[t] for t in two.every_nth(looks, 2)}
        log = a.out.with_suffix(".tiles.jsonl") if a.log_tiles else None
        if log:
            log.unlink(missing_ok=True)
        tiles_of = Tiles(session, a.game_dir, gj, looks, a.stage, log)
        grid = two.Grid(two.field_band_rect(gj["field_polygon"], *size))  # fmt: skip
        if a.keep == "wary":
            finds, tiles, did = pointed_wary(looks, hare, grid, tiles_of, a.k, size, gj["field_polygon"])  # fmt: skip
            print(f"the kept place: {did}")
        else:
            finds, tiles = pointed(looks, hare, grid, tiles_of, a.k, a.keep, size)
    out = {
        "schema": SCHEMA, "game": gj["game_id"], "k": a.k, "keep": a.keep, "every_second": a.every_second, "between": bool(a.path),
        "looks": len(finds), "tiles_a_look": sum(map(len, tiles.values())) / max(1, len(tiles)), "seconds": time.time() - began,
        "seconds_by_part": tiles_of.seconds, "lowest_free_gb": round(tiles_of.lowest_free_gb, 2), "providers": session.get_providers(), "version": version,
        "frames": {str(t): v for t, v in finds.items()}, "tiles": {str(t): v for t, v in tiles.items()},
    }  # fmt: skip
    if a.require_clean:
        run_version.check_unchanged(version)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix(".partial")
    tmp.write_text(json.dumps(out), encoding="utf-8")
    tmp.replace(a.out)
    print(json.dumps({k: v for k, v in out.items() if k not in ("frames", "tiles", "version")}))  # fmt: skip


if __name__ == "__main__":
    main()
