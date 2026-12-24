"""Choose the ball's path over a whole clip with the shared clip framer, from any finder's finds.

The shared framer (``solve_clip_framer``) looks at every find of the whole field at each look and picks
the best path afterwards, over the whole clip. The hare's film follows one small crop and decides as it
goes. This puts the finds of different finders through the same path chooser, so what differs is only the
finder (``--finds``) and how often it looked (``--every``). Players come from ``--players`` and are the
same for every finder.

Writes the files ``path_score`` reads: a receipt, the path, the outline and the clip's marks. A gap the
chooser bridged itself is marked ``interp``, so ``path_score`` treats it as a gap and fills it itself.
No video is decoded and no model runs. The seconds in the receipt are for choosing the path only; the
finder's own seconds are in its finds file.

Finds and players are read from a framer input (``frames`` and ``people`` in pixels), archived rows of a
clip or of half a game (both normalised), or ``clip_finds`` output.

Usage: python -m training.experiments.hare.clip_path --case CASE.json --frame-map MAP.json
       --field field_polygon.json --players ROWS.json --finds ROWS.json --every N --out DIR --require-clean
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from training.experiments.hare import run_version

TOP = 12  # finds a look keeps, as the shared framer does


def read_rows(path) -> tuple[dict, dict]:
    """``({frame: finds}, {frame: player boxes})`` in source pixels; a finder's file has no players."""
    d = json.loads(Path(path).read_bytes())
    if "samples" in d:  # archived rows of a clip
        w, h = d["source_size"]
        frames = [s["native_frame"] for s in d["samples"]]
        balls = [s["ball_candidates"] for s in d["samples"]]
        boxes = [s["player_boxes"] for s in d["samples"]]
    elif "balls" in d:  # archived rows of half a game
        w, h = d["width"], d["height"]
        frames, balls, boxes = d["frames"], d["balls"], d["player_boxes"]
    else:
        people = {int(k): v for k, v in d.get("people", {}).items()}
        return {int(k): v for k, v in d["frames"].items()}, people
    finds = {
        int(t): [[b[0] * w, b[1] * h, b[2], b[3] * h] for b in rows]
        for t, rows in zip(frames, balls, strict=True)
    }
    people = {
        int(t): [[b[0] * w, b[1] * h, b[2] * w, b[3] * h] for b in rows]
        for t, rows in zip(frames, boxes, strict=True)
    }
    return finds, people


def read_case(case, frame_map) -> tuple[dict, dict]:
    """The clip's size, length and speed, and its marks in clip frames."""
    c = json.loads(Path(case).read_bytes())
    m = json.loads(Path(frame_map).read_bytes())
    rows = m["frames"]
    unit = m["time_base"][0] / m["time_base"][1]
    clip = {
        "game_id": c["game_id"],
        "source_sha256": m["source_sha256"],
        "size": tuple(c["source_frame_size"]),
        "n": len(rows),
        "fps": (len(rows) - 1) / ((rows[-1]["pts"] - rows[0]["pts"]) * unit),
    }
    at = {r["g"]: i for i, r in enumerate(rows)}
    marks = [
        {
            "frame": at[r["g"]],
            "state": r["state"],
            "source_xy": [r["x"], r["y"]] if r.get("x") is not None else None,
        }
        for r in c["labels"]
        if r["g"] in at
    ]
    return clip, {
        "provenance": {"source_sha256": clip["source_sha256"]},
        "samples": marks,
    }


def thin(finds: dict, people: dict, every: int) -> tuple[dict, dict]:
    """The looks on every ``every``-th frame that both have, best finds first."""
    grid = sorted(t for t in finds.keys() & people.keys() if t % every == 0)
    steps = set(np.diff(grid).tolist())
    if len(grid) < 2 or max(steps) > 2 * every:
        raise SystemExit(f"refused: no look every {every} frames, but steps {steps}")
    return (
        {str(t): sorted(finds[t], key=lambda r: -r[2])[:TOP] for t in grid},
        {str(t): people[t] for t in grid},
    )


def choose(clip, field, finds, people, out: Path, field_format="11v11") -> dict:
    """Run the shared framer; returns ``{frame: [x, y, source]}``."""
    from video_grouper.pipeline.steps.clip_framer import (  # noqa: PLC0415
        ClipFramerSettings,
        solve_clip_framer,
    )

    art = {
        "src_w": clip["size"][0],
        "src_h": clip["size"][1],
        "n_frames": clip["n"],
        "fps": clip["fps"],
        "frames": finds,
        "people": people,
        "observation_profile": "production",
    }
    settings = ClipFramerSettings(
        select_clip_framer=True, select_framer_field_format=field_format
    )
    solve_clip_framer(art, str(field), out / "trajectory.json", settings)
    track = json.loads((out / "clip-framer-track.json").read_bytes())
    path = {}
    for t, xy in zip(track["frames"], track["ball_xy"], strict=True):
        if xy is None:
            continue
        # the chooser moves a find a little when it smooths; a bridged look has none near it
        seen = any(np.hypot(r[0] - xy[0], r[1] - xy[1]) <= 30 for r in finds[str(t)])
        path[str(t)] = [*map(float, xy), "chosen" if seen else "interp"]
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", type=Path, required=True)
    ap.add_argument("--frame-map", type=Path, required=True)
    ap.add_argument("--field", type=Path, required=True)
    ap.add_argument("--players", type=Path, required=True)
    ap.add_argument("--finds", type=Path, required=True)
    ap.add_argument("--every", type=int, required=True)
    ap.add_argument("--field-format", default="11v11")
    ap.add_argument("--fps", type=float, help="instead of the clip's measured speed")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--require-clean", action="store_true")
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    version = run_version.capture(a)
    clip, marks = read_case(a.case, a.frame_map)
    clip["fps"] = a.fps or clip["fps"]
    named = json.loads(a.finds.read_bytes()).get("source_sha256")
    if named and named != clip["source_sha256"]:
        raise SystemExit("refused: the finds are of another video")
    finds, people = thin(read_rows(a.finds)[0], read_rows(a.players)[1], a.every)
    a.out.mkdir(parents=True)
    tick = time.time()
    path = choose(clip, a.field, finds, people, a.out, a.field_format)
    receipt = {
        "source_sha256": clip["source_sha256"],
        "frame_count": clip["n"],
        "source_seconds": clip["n"] / clip["fps"],
        "source_width": clip["size"][0],
        "source_height": clip["size"][1],
        "looks": len(finds),
        "every": a.every,
        "choose_seconds": time.time() - tick,
        "version": version,
    }
    if a.require_clean:
        run_version.check_unchanged(version)
    for name, doc in (
        ("cpu-receipt.json", receipt),
        ("hare-track-evidence.json", {"variant": "chosen", "final": path}),
        ("field_polygon.json", json.loads(a.field.read_bytes())),
        ("marks.json", marks),
    ):
        (a.out / name).write_text(json.dumps(doc, allow_nan=False))
    sources = [p[2] for p in path.values()]
    print(
        f"{clip['game_id']} every {a.every}: {len(finds)} looks, "
        f"{sources.count('chosen')} on a find, {sources.count('interp')} bridged"
    )


if __name__ == "__main__":
    main()
