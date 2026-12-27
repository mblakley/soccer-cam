"""One pointer way run end to end on a stretch of a game, each part timed on its own, for the hours of 90 minutes.

The parts run one after another in one process, so none shares the chip with another. At every look (every 8th frame): the frames
are decoded; the Hare searches the whole field; Detector B looks at the tiles the way asks for (printed); players are searched at
every 4th look; and at the frame between this look and the next the Hare searches one window where the ball is. After the stretch
the path is chosen once over it by ``clip_path.py``. Loading the models and reading up to the stretch are overhead, told apart.

It stops by itself after ``--loop-s`` seconds of looks, or below ``--stop-gb`` of free memory, and says how many looks it made.

Usage: python -m training.experiments.hare.laptop_run --game-dir DIR --hare RUN_DIR --b-model B.onnx --person-model P.onnx
           --first FRAME --last FRAME --k K --keep none|keep|keepc [--every-second] --out NEW_DIR [--loop-s 1500] [--any-chip]
"""

import argparse
import gc
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from video_grouper.inference.runtime_select import select_onnx_runtime

# As the installed service does at its start: the runtime is chosen before anything imports ONNX Runtime, and
# some of the imports below do.
if __name__ == "__main__":
    select_onnx_runtime()

import numpy as np  # noqa: E402
import psutil  # noqa: E402

from training.experiments.hare import live_pointer as pointer  # noqa: E402
from training.experiments.hare import two_stage_finds as two  # noqa: E402

EVERY, PLAYERS_EVERY, BATCH, MARGIN, FLOOR = 8, 4, 8, 200, 0.05
FRAMES, LOOKS = 108_000, 13_500  # 90 minutes at 20 frames a second
CROPS = 300  # of a look over the whole field on the timed game
NOTE_EVERY = 50  # looks between lines of the running record
PARTS = ("decode", "hare", "tiles", "players", "window", "choose")
MODELS = ("hare", "tiles", "players", "window")


def hours(each: dict, way: dict, film_s: float = two.FILM_S) -> float:
    """90 minutes of a way. ``each``: seconds a frame decoded, a look of the Hare, a tile, a search for players, a window, and a
    look and pass of choosing. ``way``: tiles a look; the share of looks the Hare searches (``hare_share``, 1) and its crops at a
    look (``crops``, 300, as timed); choosings in looks of one pass (``passes``, 1; 3 for a second choosing over twice the looks);
    searches for players (``searches``, every 4th look); windows; and hours kept from the reckoning for what is not timed
    (``reread_h``). The film is not timed here and keeps its figure."""
    total = (each["decode"] + film_s) * FRAMES
    total += (
        each["hare"]
        * LOOKS
        * way.get("hare_share", 1.0)
        * way.get("crops", CROPS)
        / CROPS
    )
    total += each["tiles"] * LOOKS * way["tiles_a_look"]
    total += each["players"] * way.get("searches", LOOKS / PLAYERS_EVERY)
    total += each["choose"] * LOOKS * way.get("passes", 1)
    total += each["window"] * way.get("windows", 0)
    return (total + each.get("overhead", 0.0)) / 3600 + way.get("reread_h", 0.0)


class Clock:
    """Seconds and units by part. A model's first run sets the chip up: it is kept apart, as part of loading."""

    def __init__(self):
        self.seconds, self.units = dict.fromkeys(PARTS, 0.0), dict.fromkeys(PARTS, 0)
        self.first: dict = {}

    def add(self, part: str, since: float, units: int = 1) -> None:
        took = time.perf_counter() - since
        if part in MODELS and part not in self.first:
            self.first[part] = took
            return
        self.seconds[part] += took
        self.units[part] += units

    def each(self) -> dict:
        return {p: self.seconds[p] / self.units[p] if self.units[p] else None for p in PARTS}  # fmt: skip


def memory(process=None) -> dict:
    """GB this process holds now and at its most, and GB free on the computer: memory a graphics chip shares with the
    computer (as an integrated chip does) may show only in the last."""
    info = (process or psutil.Process()).memory_info()
    return {"rss_gb": round(info.rss / 2**30, 3), "peak_gb": round(getattr(info, "peak_wset", info.rss) / 2**30, 3),
            "free_gb": round(psutil.virtual_memory().available / 2**30, 3)}  # fmt: skip


def note(path: Path, **row) -> None:
    """One line of what has been timed so far, so that a run that is stopped at any point leaves it behind."""
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def decoded(game_dir: Path, segments: list, first: int, last: int, needed: set, clock: Clock):  # fmt: skip
    """``(global frame, picture)`` of the needed frames, read with the chip's decoder as the product reads. Reading up to
    ``first`` is not counted."""
    from video_grouper.pipeline.steps.render_video import (  # noqa: PLC0415
        hardware_decode_available,
        native_frames,
        open_render_source,
    )

    hardware = hardware_decode_available()
    for s in segments:
        lo = int(s["global_offset"])
        hi = lo + int(s["frames"])
        if hi <= first or lo >= last:
            continue
        path = game_dir / f"{s['seg']}.mp4"
        g = lo
        with open_render_source(str(path), hardware) as box:
            tick = time.perf_counter()
            for packet in box.demux(box.streams.video[0]):
                for frame in native_frames(packet, str(path)):
                    picture = frame.to_ndarray(format="bgr24") if g in needed else None
                    if g >= first:
                        clock.add("decode", tick)
                    if picture is not None:
                        yield g, picture
                    g += 1
                    if g >= last:
                        return
                    tick = time.perf_counter()


def run(a) -> dict:
    began = time.perf_counter()
    from training.experiments.hare.field_score import (  # noqa: PLC0415
        crops_of,
        load_model,
        ranked,
    )
    from training.experiments.hare.follow import HareModel  # noqa: PLC0415
    from video_grouper.inference.ball_detector import (  # noqa: PLC0415
        DetectorConfig,
        DetectorFrame,
        create_session,
    )
    from video_grouper.inference.detr_detector import DetrBoxDetector  # noqa: PLC0415
    from video_grouper.inference.phase_detector import persons  # noqa: PLC0415

    progress = a.out / "progress.jsonl"
    note(progress, mark="imports", **memory())
    detector_session = create_session(a.b_model)
    note(progress, mark="detector", **memory())
    person_session = create_session(a.person_model)
    note(progress, mark="persons", **memory())
    chip = detector_session.get_providers()[0]
    if chip != "DmlExecutionProvider" and not a.any_chip:
        raise SystemExit(f"refused: {chip} is not what a customer without NVIDIA has")
    if person_session.get_providers()[0] != chip:
        raise SystemExit(
            "refused: the person model is not on the same chip as Detector B"
        )
    a.run, a.provider = a.hare, chip
    session, _ = load_model(a)
    gj = json.loads((a.game_dir / "game.json").read_bytes())
    if int(gj.get("video_rotation", 0) or 0):
        raise SystemExit("refused: a rotated game")
    segments = sorted(gj["segments"], key=lambda s: int(s["global_offset"]))
    size = int(segments[0]["w"]), int(segments[0]["h"])
    polygon = np.asarray(gj["field_polygon"], np.float32)
    note(progress, mark="hare", **memory())
    shifts = json.loads((a.hare / "manifest.json").read_bytes())["input"]["offsets"]
    # only as much history as the model looks back over: a longer one compresses 8K frames that nothing reads
    kept = a.frames_kept or max(shifts) - min(shifts)
    model = HareModel(a.hare, session, kept)
    # a session of its own for the single window: one that changes its batch size sets the chip up again every time
    single = HareModel(a.hare, load_model(a)[0], kept)
    single.frames = model.frames
    note(progress, mark="hare window", kept=kept, **memory())
    grid = crops_of(size, model.spec["crop"], polygon, MARGIN)
    tiles = two.Grid(two.field_band_rect(gj["field_polygon"], *size))
    detector = DetrBoxDetector(detector_session, DetectorConfig(polygon, *size, stride=1))  # fmt: skip
    loaded = time.perf_counter() - began

    looks = list(range(-(-a.first // EVERY) * EVERY, a.last, EVERY))
    look_set, between = set(looks), {t + EVERY // 2 for t in looks}
    wanted = {t + o for t in (look_set | between) for o in shifts} | look_set
    clock = Clock()
    pictures, finds, players, asked, place = {}, {}, {}, {}, {}
    prev, last_place, boxes, stopped = [], None, [], None
    start = None
    for g, picture in decoded(a.game_dir, segments, min(wanted), max(wanted) + 1, wanted, clock):  # fmt: skip
        start = start or time.perf_counter()
        model.add(g, picture)
        if g in look_set:
            pictures[g] = picture
        t = g - max(shifts)
        if t in look_set:
            n = looks.index(t)
            rows = []
            if not (a.every_second and n % 2):
                tick = time.perf_counter()
                peaks = model.many(t, grid, BATCH)
                if peaks is not None:
                    rows = ranked([p for p in peaks if p[2] >= FLOOR], polygon, MARGIN)
                    clock.add("hare", tick)
            origins = pointer.origins_of(tiles, rows, prev, last_place, a.keep, a.k, size)  # fmt: skip
            image = pictures.pop(t)
            found = []
            if origins:
                xs, ys = [o[0] for o in origins], [o[1] for o in origins]
                rect = max(0, min(xs)), max(0, min(ys)), min(size[0], max(xs) + two.TILE), min(size[1], max(ys) + two.TILE)  # fmt: skip
                tick = time.perf_counter()
                found = [list(map(float, r)) for r in detector._detect_tiles(DetectorFrame(image, t, 0.0), rect, origins)]  # fmt: skip
                clock.add("tiles", tick, len(origins))
            prev = found
            if top := [f for f in two.best(found, 1) if f[2] >= pointer.FLOOR]:
                last_place = top[0]
            finds[t], asked[t] = two.best(found, two.TOP), origins
            print(f"look {t}: tiles {origins}", flush=True)
            if n % PLAYERS_EVERY == 0:
                tick = time.perf_counter()
                boxes = persons(image, person_session)
                clock.add("players", tick)
            players[t] = (np.asarray(boxes, float).reshape(-1, 4) / [*size, *size]).tolist()  # fmt: skip
            here = last_place or (rows[0] if rows else None)
            if here:
                place[t + EVERY // 2] = here[:2]
        u = g - max(shifts)
        if u in between and u in place:
            tick = time.perf_counter()
            single(u, place[u])
            clock.add("window", tick)
        if t in look_set and len(finds) % NOTE_EVERY == 0:
            note(progress, looks=len(finds), loop_s=round(time.perf_counter() - start, 3), seconds=clock.seconds, units=clock.units, first_runs_s=clock.first, tiles_a_look=sum(map(len, asked.values())) / len(finds), **memory())  # fmt: skip
        if time.perf_counter() - start > a.loop_s:
            stopped = "the time was up"
        elif psutil.virtual_memory().available / 2**30 < a.stop_gb:
            stopped = "the free memory ran low"
        if stopped:
            break
    note(progress, mark="looks done", looks=len(finds), loop_s=round(time.perf_counter() - start, 3), seconds=clock.seconds, units=clock.units, **memory())  # fmt: skip
    detector.close()
    done = sorted(finds)
    if len(done) < 2:
        raise SystemExit("refused: fewer than two looks were made")
    (a.out / "finds.json").write_text(json.dumps({"game": gj["game_id"], "frames": {str(t): finds[t] for t in done}, "tiles": {str(t): asked[t] for t in done}}))  # fmt: skip
    (a.out / "players.json").write_text(json.dumps({"game": gj["game_id"], "width": size[0], "height": size[1], "frames": done, "balls": [[] for _ in done], "player_boxes": [players[t] for t in done]}))  # fmt: skip
    (a.out / "field.json").write_text(json.dumps({"polygon": gj["field_polygon"]}))
    result = {
        "schema": "hare_laptop_run/1", "game": gj["game_id"], "first": done[0], "last": done[-1], "looks": len(done), "stopped": stopped,
        "way": {"k": a.k, "keep": a.keep, "every_second": a.every_second}, "provider": chip,
        "tiles_a_look": sum(len(asked[t]) for t in done) / len(done), "crops_a_look": len(grid),
        "seconds": clock.seconds, "units": clock.units, "overhead_s": loaded,
    }  # fmt: skip
    # the chooser is a program of its own and takes memory of its own: give back the models and the pictures first
    del model, single, session, detector, detector_session, person_session
    pictures.clear()
    image = picture = None
    gc.collect()
    note(progress, mark="freed", **memory())
    result["choose"] = choose(a, done, clock)
    note(progress, mark="chosen", choose=result["choose"], **memory())
    result["memory"], result["frames_kept"] = memory(), kept
    result["seconds"], result["units"] = clock.seconds, clock.units
    result["first_runs_s"] = clock.first
    result["each"] = clock.each() | {"overhead": loaded + sum(clock.first.values())}
    result["total_s"] = time.perf_counter() - began
    return result


def choose(a, done: list, clock: Clock) -> dict:
    """The path over the stretch, once, by the program that chooses it everywhere; its own count of the time."""
    command = [sys.executable, "-m", "training.experiments.hare.clip_path", "--game-dir", str(a.game_dir), "--field", str(a.out / "field.json"),
               "--players", str(a.out / "players.json"), "--finds", str(a.out / "finds.json"), "--every", str(EVERY), "--players-every", str(PLAYERS_EVERY),
               "--crowd", "beside", "--framing", "wide45", "--only", f"{done[0]}:{done[-1] + 1}", "--out", str(a.out / "path")]  # fmt: skip
    peak, began = 0.0, time.perf_counter()
    with tempfile.TemporaryFile("w+") as said:
        child = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=said, text=True)  # fmt: skip
        while child.poll() is None:
            try:
                # a virtual environment's python starts the real one: count the whole tree
                tree = [psutil.Process(child.pid)]
                tree += tree[0].children(recursive=True)
                peak = max(peak, sum(memory(p)["rss_gb"] for p in tree))
            except psutil.Error:
                pass
            if time.perf_counter() - began > a.choose_s:
                for p in [*psutil.Process(child.pid).children(recursive=True), child]:
                    p.kill()
                child.wait()
            else:
                time.sleep(0.2)
        said.seek(0)
        if child.returncode:
            return {"failed": said.read()[-2000:], "peak_gb": peak}
    receipt = json.loads((a.out / "path" / "cpu-receipt.json").read_bytes())
    passes = receipt["choosings"] or 1
    clock.seconds["choose"] += receipt["choose_seconds"]
    clock.units["choose"] += passes * len(done)
    return {"seconds": receipt["choose_seconds"], "passes": passes, "peak_gb": peak}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--game-dir", type=Path, required=True)
    ap.add_argument("--hare", type=Path, required=True)
    ap.add_argument("--b-model", type=Path, required=True)
    ap.add_argument("--person-model", type=Path, required=True)
    ap.add_argument("--first", type=int, required=True)
    ap.add_argument("--last", type=int, required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--keep", choices=("none", "keep", "keepc"), default="none")
    ap.add_argument("--every-second", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--loop-s", type=float, default=1500)
    ap.add_argument("--choose-s", type=float, default=180)
    ap.add_argument("--stop-gb", type=float, default=4)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--any-chip", action="store_true")
    ap.add_argument("--frames-kept", type=int, help="frames of history, if not what the model needs")  # fmt: skip
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=False)
    result = run(a)
    (a.out / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
