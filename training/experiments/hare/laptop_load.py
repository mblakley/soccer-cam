"""How fast are the hare, Detector B's tiles and the film on this computer, each alone and all at once?

A look of the two-stage search is one look of the hare over the whole field and a few tiles of Detector B. The film is
made besides. If the hare runs on the processor and the tiles on the graphics chip, the slower of the two sets the pace
and not their sum, but only if they do not get in each other's way. This measures it, with real pictures of one clip:

- ``hare``: every crop of the field, on the processor. Its pictures are decoded before the time starts.
- ``hare_chip``: the same on the graphics chip.
- ``b6``, ``b12``: every frame decoded on the graphics chip as the search does, 6 or 12 tiles at every 8th.
- ``film``: the product's own film of the clip with a slowly turning camera, again and again.

Every part is a process of its own below normal priority. All parts of a run start together, once each is loaded, and
stop by themselves after ``--seconds``; what hangs is ended. Nothing is installed, no marks are read, nothing is scored,
and the films are deleted. The least free memory of every run is written down, and a run that would start with less than
``--least-gb`` free waits a minute and is then refused. Every result is on disk before the next run starts. Below ``--stop-gb`` everything is ended at once and no further run is started. The hours for 90 minutes are worked out from the pace, not run.

Usage: python -m training.experiments.hare.laptop_load --clip CLIP.mp4 --field FIELD.json --hare RUN_DIR
       --detector-b B.onnx --stage NEW_DIR --out FILE [--seconds 120] [--any-chip] --require-clean
"""

import argparse
import contextlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

RUNS = (
    ("hare",),
    ("hare_chip",),
    ("b6",),
    ("b12",),
    ("film",),
    ("hare", "b6"),
    ("hare", "b6", "film"),
    ("hare", "b12", "film"),
)
EVERY, TILE = 8, 512
FRAMES = 108_000  # 90 minutes at 20 a second
LOADING_S, STOPPING_S, PAUSE_S = 240, 60, 10
MEMORY_S = 60  # so long a run waits for enough free memory


def hours(part: str, done: int, seconds: float) -> float | None:
    """90 minutes at this pace: ``done`` counts looks, or frames for the film."""
    if not done:
        return None
    return FRAMES / (1 if part == "film" else EVERY) * seconds / done / 3600


def tile_corners(polygon, size, n: int) -> list[tuple[int, int]]:
    """``n`` tiles spread along the field's box, inside the picture."""
    xs, ys = [p[0] for p in polygon], [p[1] for p in polygon]
    out = []
    for i in range(n):
        x = min(xs) + (max(xs) - min(xs)) * (i + 0.5) / n - TILE / 2
        y = min(ys) + (max(ys) - min(ys)) * (i % 3 + 0.5) / 3 - TILE / 2
        out.append(
            (
                int(max(0, min(x, size[0] - TILE))),
                int(max(0, min(y, size[1] - TILE))),
            )
        )
    return out


def pictures(clip: Path, hardware: bool):
    """The clip's frames, from the start again when it ends."""
    from video_grouper.pipeline.steps.render_video import (  # noqa: PLC0415
        native_frames,
        open_render_source,
    )

    while True:
        with open_render_source(str(clip), hardware) as box:
            for packet in box.demux(box.streams.video[0]):
                yield from native_frames(packet, str(clip))


class Turn:
    """Says "ready", waits for the common start, and counts until the time is up."""

    def __init__(self, folder: Path, part: str, seconds: float):
        self.folder, self.part, self.seconds, self.done = folder, part, seconds, 0

    def begin(self):
        (self.folder / f"{self.part}.ready").touch()
        while not (self.folder / "go").exists():
            time.sleep(0.02)
        self.start = time.perf_counter()

    def another(self) -> bool:
        return time.perf_counter() - self.start < self.seconds

    def write(self, **more):
        took = time.perf_counter() - self.start
        doc = {"done": self.done, "seconds": took, **more}
        part = self.folder / f"{self.part}.tmp"
        part.write_text(json.dumps(doc))
        part.replace(self.folder / f"{self.part}.json")


def run_hare(a, turn: Turn, polygon):
    import numpy as np  # noqa: PLC0415

    from training.experiments.hare.field_score import (  # noqa: PLC0415
        load_model,
        search_grid,
    )
    from training.experiments.hare.follow import HareModel  # noqa: PLC0415

    a.run, a.provider = a.hare, "CPUExecutionProvider"
    if turn.part == "hare_chip":
        import onnxruntime as ort  # noqa: PLC0415

        chips = ("DmlExecutionProvider", "CUDAExecutionProvider")[: 1 + a.any_chip]
        there = [p for p in chips if p in ort.get_available_providers()]
        if not there:
            raise SystemExit("refused: no graphics chip for the hare here")
        a.provider = there[0]
    session, _ = load_model(a)
    looks = 3
    model = HareModel(a.hare, session, 64)
    shifts = model.spec["offsets"]
    if model.spec.get("ball_px"):
        raise SystemExit("refused: this model needs crops sized to the ball")
    times = [EVERY * (i + 1) for i in range(looks)]
    wanted = {t + o for t in times for o in shifts}
    for t, frame in enumerate(pictures(a.clip, False)):
        if t in wanted:
            model.add(t, frame.to_ndarray(format="bgr24"))
        if t >= max(wanted):
            size = (frame.width, frame.height)
            break
    grid = search_grid(*size, model.spec["crop"], np.asarray(polygon, np.float32), 100)

    def look(t):
        if a.batch:
            found = model.many(t, grid, a.batch)
        else:
            found = [model(t, c) for c in grid]
        if found is None:
            raise SystemExit(f"refused: the pictures of look {t} are not there")

    look(times[0])
    turn.begin()
    while turn.another():
        look(times[turn.done % looks])
        turn.done += 1
    turn.write(crops=len(grid), threads=a.threads, batch=a.batch, provider=a.provider)


def run_tiles(a, turn: Turn, polygon):
    import numpy as np  # noqa: PLC0415

    from video_grouper.inference.ball_detector import (  # noqa: PLC0415
        create_session,
        model_input_channels,
        runs_on_gpu,
    )
    from video_grouper.pipeline.steps.render_video import (  # noqa: PLC0415
        hardware_decode_available,
    )

    session = create_session(a.detector_b)
    if not runs_on_gpu(session):
        raise SystemExit("refused: Detector B does not run on a graphics chip here")
    first = session.get_providers()[0]
    if first != "DmlExecutionProvider" and not a.any_chip:
        raise SystemExit(f"refused: {first} is not what a customer without NVIDIA has")
    n, name = int(turn.part[1:]), session.get_inputs()[0].name
    channels, hardware = model_input_channels(session), hardware_decode_available()
    frames = pictures(a.clip, hardware)
    size = next(frames)
    corners = tile_corners(polygon, (size.width, size.height), n)
    blob = np.zeros((1, channels, TILE, TILE), np.float32)

    def look(grays):
        for x, y in corners:
            for i, g in enumerate(grays):
                blob[0, i] = g[y : y + TILE, x : x + TILE] / np.float32(255)
            session.run(None, {name: blob})

    def next_three():
        grays = []
        for i in range(EVERY):
            frame = next(frames)
            if i >= EVERY - 3:
                rows = np.frombuffer(frame.planes[0], np.uint8)
                rows = rows.reshape(-1, frame.planes[0].line_size)
                grays.append(rows[: frame.height, : frame.width].copy())
        return grays

    look(next_three())
    turn.begin()
    waited = 0.0
    while turn.another():
        tick = time.perf_counter()
        grays = next_three()
        waited += time.perf_counter() - tick
        look(grays)
        turn.done += 1
    turn.write(provider=first, hardware_decode=hardware, decode_seconds=waited)


def run_film(a, turn: Turn, polygon):
    from video_grouper.inference.camera_planner import (  # noqa: PLC0415
        save_camera_path,
    )
    from video_grouper.pipeline.steps import render  # noqa: PLC0415

    frame = next(pictures(a.clip, False))
    w, h = frame.width, frame.height
    ys = [p[1] for p in polygon]
    middle = (min(ys) + max(ys)) / 2
    turning = [
        (w * (0.5 + 0.2 * (abs(i % 1200 - 600) / 300 - 1)), middle, 45.0)
        for i in range(4000)
    ]
    path, field = turn.folder / "camera.json", turn.folder / "field.json"
    save_camera_path(path, turning, g_start=0, src_w=w, src_h=h, fps=20.0)
    field.write_text(json.dumps({"polygon": polygon}))
    command = render._command_for

    def counted(*args):
        turn.done += 1
        return command(*args)

    render._command_for = counted
    config = render.RenderStepConfig()
    turn.begin()

    def stop():
        turn.write(decoder=config.render_decoder, encoder=config.render_encoder)
        os._exit(0)

    timer = threading.Timer(turn.seconds, stop)
    timer.daemon = True
    timer.start()
    while True:
        render._render_video(
            str(a.clip), str(turn.folder / "film.mp4"), str(path), str(field), config
        )


def work(a):
    """One part, in its own process."""
    from video_grouper.inference.runtime_select import (  # noqa: PLC0415
        select_onnx_runtime,
    )

    select_onnx_runtime()  # before anything imports onnxruntime
    polygon = json.loads(a.field.read_bytes())["polygon"]
    turn = Turn(a.stage, a.part, a.seconds)
    {"hare": run_hare, "hare_chip": run_hare, "film": run_film}.get(a.part, run_tiles)(
        a, turn, polygon
    )


class LowMemory(RuntimeError):
    pass


def one_run(a, parts, command) -> dict:
    """Starts the parts, lets them go together, and reads what they wrote."""
    import psutil  # noqa: PLC0415

    def free() -> float:
        return psutil.virtual_memory().available / 1e9

    end = time.monotonic() + MEMORY_S
    while free() < a.least_gb and time.monotonic() < end:
        time.sleep(1)
    if free() < a.least_gb:
        raise SystemExit(f"refused: only {free():.1f} GB of memory are free")
    folder = a.stage / "-".join(parts)
    folder.mkdir()
    least, before, load, pool = free(), free(), [], []
    try:
        for part in parts:
            log = (folder / f"{part}.log").open("w")
            low = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
            pool.append(
                subprocess.Popen(
                    [*command, "--stage", str(folder), "--part", part],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    creationflags=low,
                )
            )

        def wait(done, limit):
            nonlocal least
            end = time.monotonic() + limit
            while not done():
                least = min(least, now := free())
                if now < a.stop_gb:
                    raise LowMemory(f"stopped: only {now:.1f} GB of memory were free")
                load.append(psutil.cpu_percent())
                if any(p.poll() not in (None, 0) for p in pool):
                    raise RuntimeError("a part failed")
                if time.monotonic() > end:
                    raise RuntimeError("a part did not answer in time")
                time.sleep(0.5)

        wait(lambda: all((folder / f"{p}.ready").exists() for p in parts), LOADING_S)
        load.clear()
        (folder / "go").touch()
        wait(
            lambda: all((folder / f"{p}.json").exists() for p in parts),
            a.seconds + STOPPING_S,
        )
        out = {}
        for part in parts:
            doc = json.loads((folder / f"{part}.json").read_bytes())
            pace = doc["seconds"] / doc["done"] if doc["done"] else None
            out[part] = doc | {
                "seconds_each": pace,
                "hours_for_90_minutes": hours(part, doc["done"], doc["seconds"]),
            }
        return {
            "together": list(parts),
            "parts": out,
            "free_gb_before": before,
            "free_gb_least": least,
            "processor_percent": sum(load) / len(load) if load else None,
        }
    except RuntimeError as fault:
        tails = {
            p: (folder / f"{p}.log").read_text(errors="replace")[-600:] for p in parts
        }
        out = {"together": list(parts), "failed": str(fault), "logs": tails}
        return out | {"low_memory": isinstance(fault, LowMemory)}
    finally:
        for p in pool:
            with contextlib.suppress(OSError):
                p.kill()
            p.wait()
        (folder / "film.mp4").unlink(missing_ok=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clip", type=Path, required=True)
    ap.add_argument("--field", type=Path, required=True)
    ap.add_argument("--hare", type=Path, required=True)
    ap.add_argument("--detector-b", type=Path, required=True)
    ap.add_argument("--stage", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--seconds", type=float, default=120)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--least-gb", type=float, default=6)
    ap.add_argument("--stop-gb", type=float, default=4)
    ap.add_argument("--any-chip", action="store_true", help="a trial on an NVIDIA card")
    ap.add_argument("--part", help=argparse.SUPPRESS)
    ap.add_argument("--require-clean", action="store_true")
    a = ap.parse_args(argv)
    if a.part:
        work(a)
        return
    if not a.out or a.out.exists() or a.stage.exists():
        raise SystemExit("refused: --out and --stage must both be new")
    from training.experiments.hare import run_version  # noqa: PLC0415

    version = run_version.capture(a)
    a.stage.mkdir(parents=True)
    command = [sys.executable, "-m", "training.experiments.hare.laptop_load"]
    for name in ("clip", "field", "hare", "detector_b"):
        command += [f"--{name.replace('_', '-')}", str(getattr(a, name).resolve())]
    command += ["--seconds", str(a.seconds), "--threads", str(a.threads)]
    command += ["--batch", str(a.batch)] + (["--any-chip"] if a.any_chip else [])
    rows: list[dict] = []

    def save():
        doc = {"schema": "hare_laptop_load/1", "version": version, "runs": rows}
        part = a.out.with_suffix(".tmp")
        part.write_text(json.dumps(doc, allow_nan=False, indent=1))
        part.replace(a.out)

    save()
    try:
        for parts in RUNS:
            rows.append(one_run(a, parts, command))
            save()
            print(json.dumps(rows[-1]), flush=True)
            if rows[-1].get("low_memory"):
                break
            time.sleep(PAUSE_S)
    finally:
        shutil.rmtree(a.stage, ignore_errors=True)
    if a.require_clean:
        run_version.check_unchanged(version)
    if any("failed" in r for r in rows):
        raise SystemExit("not every run was finished")


if __name__ == "__main__":
    main()
