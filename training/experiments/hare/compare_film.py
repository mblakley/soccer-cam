"""A short film to judge two framings by eye: the present one above, the other below, each with a label.

The passages are picked from the human marks and the scores of ``clip_view``, by a rule that does not look
at the pictures. Each is ``--seconds`` long and none overlap. In this order: the first mark that is in the
picture now and not in the other framing (the price of it), in the middle of its passage; the play
farthest away; the play nearest; the fastest change of side. Far and near go by the median height of the marked
ball in the recording, the change by how far it moves sideways within 3 s. A passage needs a mark every 2 s on
average. They are shown in the order of the clips and of time.

Usage: python -m training.experiments.hare.compare_film --framing middle22 --out FILM.mp4
       --clip NAME NOW.mp4 OTHER.mp4 MARKS.json VIEW.json [--clip ...] [--seconds 15] --require-clean
"""

import argparse
import json
from pathlib import Path

import numpy as np

from training.experiments.hare import run_version

SCHEMA = "hare_compare_film/1"
CHANGE_S = 3.0


def read_clip(marks: Path, view: Path, framing: str) -> tuple[list[dict], list[int]]:
    """The visible-ball marks in order, and the frames only the present framing shows."""
    rows = json.loads(marks.read_bytes())["samples"]
    balls = [r for r in rows if r["state"] == "ball" and r.get("source_xy")]
    shown = {
        p["framing"]: {s["frame"] for s in p["samples"] if s["in_frame"]}
        for p in json.loads(view.read_bytes())["paths"]
    }
    lost = sorted(shown[None] - shown[framing])
    return sorted(balls, key=lambda r: r["frame"]), lost


def sideways(marks: list[dict], fps: float) -> float:
    """The farthest the marked ball moves sideways within ``CHANGE_S``, in pixels."""
    return max(
        (
            abs(b["source_xy"][0] - a["source_xy"][0])
            for a in marks
            for b in marks
            if 0 < b["frame"] - a["frame"] <= CHANGE_S * fps
        ),
        default=0.0,
    )


def pick(clips: list[dict], seconds: float) -> list[dict]:
    """The four passages. ``clips`` hold name, marks, lost, frames and fps."""
    windows = []
    for c in clips:
        length = round(seconds * c["fps"])
        for start in range(0, c["frames"] - length + 1, round(c["fps"])):
            inside = [m for m in c["marks"] if start <= m["frame"] < start + length]
            if len(inside) >= seconds / 2:
                y = float(np.median([m["source_xy"][1] for m in inside]))
                windows.append(
                    {"clip": c["name"], "start": start, "stop": start + length}
                    | {"y": y, "change": sideways(inside, c["fps"])}
                )
    chosen: list[dict] = []

    def free(w):
        return all(
            w["clip"] != o["clip"] or w["stop"] <= o["start"] or o["stop"] <= w["start"]
            for o in chosen
        )

    for c in clips:
        if c["lost"]:
            length = round(seconds * c["fps"])
            start = min(max(0, c["lost"][0] - length // 2), c["frames"] - length)
            chosen.append(
                {"clip": c["name"], "start": start, "stop": start + length}
                | {"why": "ball lost", "mark": c["lost"][0]}
            )
            break
    for why, worth in (
        ("far play", lambda w: -w["y"]),
        ("near play", lambda w: w["y"]),
        ("fast change", lambda w: w["change"]),
    ):
        left = [w for w in windows if free(w)]
        if not left:
            raise SystemExit(f"refused: no passage left for {why}")
        chosen.append(max(left, key=worth) | {"why": why})
    order = {c["name"]: i for i, c in enumerate(clips)}
    return sorted(chosen, key=lambda w: (order[w["clip"]], w["start"]))


def write(passages, films: dict, labels, out: Path, size=(1280, 720)) -> int:
    """Both films one above the other over the passages. Refuses films that do not pair up."""
    import av  # noqa: PLC0415
    import cv2  # noqa: PLC0415

    from video_grouper.utils.video_rotation import refuse_rotated  # noqa: PLC0415

    def pictures(path, start, stop, label):
        with av.open(str(path)) as src:
            for i, frame in enumerate(src.decode(video=0)):
                if i >= stop:
                    return
                if i < start:
                    continue
                refuse_rotated(frame, path)
                view = frame.reformat(*size, format="rgb24").to_ndarray().copy()
                cv2.rectangle(view, (0, 0), (24 + 19 * len(label), 46), (0, 0, 0), -1)
                font = cv2.FONT_HERSHEY_SIMPLEX
                cv2.putText(view, label, (12, 33), font, 1.0, (255, 255, 255), 2)
                yield view

    count, part = 0, out.with_suffix(".partial.mp4")
    with av.open(str(films[passages[0]["clip"]][0])) as first:
        rate = first.streams.video[0].average_rate
    with av.open(str(part), "w") as dst:
        stream = dst.add_stream("libx264", rate=rate)
        stream.width, stream.height, stream.pix_fmt = size[0], 2 * size[1], "yuv420p"
        stream.options = {"crf": "20", "preset": "veryfast"}
        for w in passages:
            run_version.progress(f"{w['why']} of {w['clip']}")
            sides = [
                pictures(film, w["start"], w["stop"], label)
                for film, label in zip(films[w["clip"]], labels, strict=True)
            ]
            shown = 0
            for views in zip(*sides, strict=True):
                both = av.VideoFrame.from_ndarray(np.vstack(views), "rgb24")
                dst.mux(stream.encode(both))
                shown += 1
            if shown != w["stop"] - w["start"]:
                raise SystemExit(f"refused: the film of {w['clip']} is too short")
            count += shown
        dst.mux(stream.encode())
    part.replace(out)
    return count


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clip", nargs=5, action="append", required=True)
    ap.add_argument("--framing", required=True)
    ap.add_argument("--labels", nargs=2, default=["Today", "New"])
    ap.add_argument("--seconds", type=float, default=15.0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--require-clean", action="store_true")
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    import av  # noqa: PLC0415

    version = run_version.capture(a)
    clips, films = [], {}
    for name, now, other, marks, view in a.clip:
        with av.open(now) as src:
            stream = src.streams.video[0]
            frames, fps = stream.frames, float(stream.average_rate)
        balls, lost = read_clip(Path(marks), Path(view), a.framing)
        clips.append({"name": name, "frames": frames, "fps": fps})
        clips[-1] |= {"marks": balls, "lost": lost}
        films[name] = (Path(now), Path(other))
    passages = pick(clips, a.seconds)
    fps = {c["name"]: c["fps"] for c in clips}
    at = 0.0
    for w in passages:
        length = (w["stop"] - w["start"]) / fps[passages[0]["clip"]]
        w |= {"from_s": w["start"] / fps[w["clip"]], "in_film_s": at}
        at += length
        print(json.dumps(w))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    pictures = write(passages, films, a.labels, a.out)
    if a.require_clean:
        run_version.check_unchanged(version)
    receipt = {"schema": SCHEMA, "version": version, "passages": passages}
    a.out.with_suffix(".json").write_text(
        json.dumps(receipt | {"pictures": pictures}, indent=1)
    )
    print(f"{a.out}: {pictures} pictures")


if __name__ == "__main__":
    main()
