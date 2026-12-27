"""Short films of the moments at which a way's camera may have lost the ball, for a person to watch.

For each moment of one way (a CSV of stretches: moment, game, way, first, last, seconds, kind) the recording is drawn by
the product's own renderer from four seconds before to four seconds after, with that way's camera above and the strong
path's camera below. The moments both references agree on come first, then the disputed ones, the longest first; the
film's name begins with that place. Nothing is scored or chosen here.

    python -m training.experiments.hare.moment_films --stretches stretches.csv --way WAY --games games.json
        --out FOLDER
    games.json: {name in the CSV: {"folder": game folder, "way": camera path, "strong": camera path}}
"""

import argparse
import csv
import gzip
import json
import shutil
from pathlib import Path

from training.experiments.hare.clip_film import named, stack
from training.experiments.hare.game_table import cut

AROUND_S = 4.0


def ordered(rows, way: str) -> list[dict]:
    """The moments of ``way``: those both references agree on, then the disputed, the longest first."""
    ours = [r for r in rows if r["way"] == way]
    return sorted(ours, key=lambda r: (r["kind"] == "disputed", -float(r["seconds"])))


def window(segments, first: int, last: int, fps: float) -> tuple[dict, int, int]:
    """``(segment, from, to)``, frames of the segment: ``AROUND_S`` before ``first`` to as long after ``last``, kept
    inside the segment that holds ``first``."""
    seg = next(
        s for s in segments if 0 <= first - int(s["global_offset"]) < int(s["frames"])
    )
    offset, around = int(seg["global_offset"]), round(AROUND_S * fps)
    return seg, max(0, first - offset - around), min(int(seg["frames"]), last - offset + around)  # fmt: skip


def labelled(source: Path, out: Path, skip: int, text: str, size=(1280, 720)) -> int:
    """``source`` from its ``skip``-th picture on, smaller, with ``text`` in a corner."""
    import av  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    from video_grouper.utils.video_rotation import refuse_rotated  # noqa: PLC0415

    count = 0
    with av.open(str(source)) as src, av.open(str(out), "w") as dst:
        stream = dst.add_stream("libx264", rate=src.streams.video[0].average_rate)
        stream.width, stream.height, stream.pix_fmt = *size, "yuv420p"
        stream.options = {"crf": "20", "preset": "veryfast"}
        for i, frame in enumerate(src.decode(video=0)):
            if i < skip:
                continue
            refuse_rotated(frame, source)
            view = np.ascontiguousarray(frame.reformat(*size, format="rgb24").to_ndarray())  # fmt: skip
            dst.mux(stream.encode(av.VideoFrame.from_ndarray(named(view, text), "rgb24")))  # fmt: skip
            count += 1
        dst.mux(stream.encode())
    return count


def camera(path: Path) -> dict:
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)


def main(argv=None):
    from video_grouper.pipeline.steps.render import (  # noqa: PLC0415
        RenderStep,
        RenderStepConfig,
        config_for_camera_path,
    )

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stretches", type=Path, required=True)
    ap.add_argument("--way", required=True)
    ap.add_argument("--games", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    with a.stretches.open(newline="") as f:
        moments = ordered(csv.DictReader(f), a.way)
    games = json.loads(a.games.read_bytes())
    cameras, info = {}, {}
    for name, g in games.items():
        info[name] = json.loads((Path(g["folder"]) / "game.json").read_bytes())
        if info[name].get("video_rotation"):
            raise SystemExit(f"refused: {name} is a rotated game")
        cameras[name] = {k: camera(Path(g[k])) for k in ("way", "strong")}
    a.out.mkdir(parents=True, exist_ok=True)
    for place, m in enumerate(moments, 1):
        game = m["game"]
        film = a.out / f"{place:02d}_moment{int(m['moment']):02d}_{game}.mp4"
        if film.exists():
            print(f"kept: {film.name}")
            continue
        gj, fps = info[game], cameras[game]["way"]["fps"]
        segments = sorted(gj["segments"], key=lambda s: int(s["global_offset"]))
        seg, first, last = window(segments, int(m["first"]), int(m["last"]), fps)
        work = a.out / "work"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir()
        clip = work / "recording.mp4"
        start, count = cut(Path(games[game]["folder"]) / f"{seg['seg']}.mp4", clip, first, last)  # fmt: skip
        outline = work / "field_polygon.json"
        outline.write_text(json.dumps({"polygon": gj["field_polygon"]}))
        offset = int(seg["global_offset"])
        label = f"{place}. moment {m['moment']}  {game}  {float(m['at']):.0f} s  {m['kind']}"  # fmt: skip
        halves = []
        for which, text in (("way", label), ("strong", "strong path")):
            doc = cameras[game][which]
            part = work / f"{which}-camera.json"
            part.write_text(json.dumps(doc | {"frames": doc["frames"][offset + start : offset + start + count]}))  # fmt: skip
            drawn = work / f"{which}-drawn.mp4"
            config = config_for_camera_path(RenderStepConfig(), json.loads(part.read_bytes()))  # fmt: skip
            RenderStep(config)._render_with_motion(clip, drawn, str(part), str(outline), None, None)  # fmt: skip
            halves.append(work / f"{which}.mp4")
            labelled(drawn, halves[-1], first - start, text)
        stack(halves[0], halves[1], film)
        shutil.rmtree(work)
        print(f"{film.name}: {(last - first) / fps:.1f} s", flush=True)
    print(f"DONE: {len(moments)} films")


if __name__ == "__main__":
    main()
