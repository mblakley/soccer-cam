"""Is the ``release`` path of the whole-game test what the released version really does? Both on the same minutes.

``make`` copies some minutes out of a recording without encoding and writes what the tools here need beside them.
``product`` runs the released version's own steps, ``ball_detect`` and ``ball_select``, with the settings of its
    homegrown preset. It must import that version: set PYTHONPATH to its checkout and start Python with ``-P``.
``compare`` puts the finds, the players, the path and the camera of both beside each other and applies the rule: the same
    looks; path positions within ``PATH_PX`` at ``SHARE`` of the looks, and in as many pictures pan, tilt and
    lens within ``CAMERA_DEG``. Without ``--ours`` it compares finds and players only. No marks are read.

Usage: run_release_check.ps1 runs the three.
"""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path

import numpy as np

SCHEMA = "hare_release_check/1"
PATH_PX, CAMERA_DEG, SHARE = 2.0, 0.25, 0.99  # fixed before the first run


def write(path: Path, doc) -> None:
    path.write_text(json.dumps(doc, allow_nan=False))


def make(a) -> None:
    import av  # noqa: PLC0415

    from training.experiments.hare.game_table import cut  # noqa: PLC0415

    game = json.loads(a.game_json.read_bytes())
    if game.get("video_rotation"):
        raise SystemExit("refused: a rotated game is not checked")
    seg = next(s for s in game["segments"] if s["seg"] == a.recording.stem)
    a.out.mkdir(parents=True)
    clip = a.out / "clip.mp4"
    last = a.first + round(a.seconds * float(seg["fps"]))
    start, count = cut(a.recording, clip, a.first, last)
    with av.open(str(clip)) as c:
        video = c.streams.video[0]
        unit = video.time_base
        pts = sorted(p.pts for p in c.demux(video) if p.size)
        rate, size = float(video.average_rate), (video.width, video.height)
    if len(pts) != count:
        raise SystemExit(f"refused: {len(pts)} pictures in the copy, not {count}")
    with clip.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    head = {"game_id": game["game_id"], "field_polygon": game["field_polygon"]}
    part = {"seg": "clip", "global_offset": 0, "frames": count, "fps": rate}
    part |= {"w": size[0], "h": size[1]}
    write(a.out / "game.json", head | {"video_rotation": 0, "segments": [part]})
    write(a.out / "field_polygon.json", {"polygon": game["field_polygon"]})
    write(a.out / "case.json", head | {"source_frame_size": size, "labels": []})
    frames = [{"g": i, "pts": p} for i, p in enumerate(pts)]
    unit = [unit.numerator, unit.denominator]
    write(
        a.out / "map.json", {"source_sha256": sha, "time_base": unit, "frames": frames}
    )
    print(f"{count} pictures from {seg['global_offset'] + start} of {game['game_id']}")


def released_steps(model, person_model) -> list:
    """The ball steps of the homegrown preset, with these model files."""
    from video_grouper.pipeline import (  # noqa: PLC0415
        create_step,
        register_steps,  # noqa: F401  registers every step, as the app does when it starts
    )
    from video_grouper.pipeline.presets import get_preset  # noqa: PLC0415

    preset = {kind: cfg for _, kind, cfg in get_preset("homegrown")}
    # the same files that the release downloads and ships, from this machine
    preset["ball_detect"] |= {
        "model_path": str(model),
        "person_model_path": str(person_model),
    }
    return [create_step(kind, preset[kind]) for kind in ("ball_detect", "ball_select")]


def product(a) -> None:
    """The released steps on the clip, as a customer's homegrown pipeline sets them up."""
    import video_grouper  # noqa: PLC0415
    from video_grouper.pipeline.base import StepContext  # noqa: PLC0415
    from video_grouper.pipeline.manifest import PipelineManifest  # noqa: PLC0415

    root = Path(video_grouper.__file__).resolve().parents[1]
    if root != a.checkout.resolve():
        raise SystemExit(f"refused: this is the code of {root}")
    folder = a.clip.parent
    manifest = PipelineManifest.load_or_init(folder, str(a.clip), str(folder / "film"))
    manifest.put("field_polygon_path", str(a.field))
    context = StepContext(group_dir=folder, team_name=None, storage_path=folder)
    for step in released_steps(a.model, a.person_model):
        if not asyncio.run(step.run(manifest, context)):
            raise SystemExit(f"FAILED: {step.name}")
        print(step.name, step.config.model_dump_json(exclude_none=True), flush=True)
    if not manifest.get("clip_framer_track_path"):
        raise SystemExit("refused: the release chose its path in another way")


def apart(ours: dict, theirs: dict) -> dict:
    """Things of one with none of the other within 1 (pixel) on the looks both have; ``{look: [[numbers]]}``."""
    counts = {"ours": 0, "theirs": 0, "only_ours": 0, "only_theirs": 0}
    worst = 0.0
    for t in ours.keys() & theirs.keys():
        a, b = (np.asarray(d[t], float) for d in (ours, theirs))
        counts["ours"] += len(a)
        counts["theirs"] += len(b)
        if not len(a) or not len(b):
            counts["only_ours"] += len(a)
            counts["only_theirs"] += len(b)
            continue
        gap = np.abs(a[:, None] - b[None]).max(axis=2)
        one, two = gap.min(axis=1), gap.min(axis=0)
        counts["only_ours"] += int((one > 1).sum())
        counts["only_theirs"] += int((two > 1).sum())
        worst = max([worst, *one[one <= 1], *two[two <= 1]])
    return counts | {"largest_difference_of_the_same": float(worst)}


def on_field_counts(people: dict, outline, size) -> dict:
    """Players on the field at each look, counted as the path chooser counts them."""
    from video_grouper.inference.experiment_framer import (  # noqa: PLC0415
        infield_player_feet,
    )

    scale = np.array([*size, *size], float)
    boxes = [(np.asarray(b, float).reshape(-1, 4) / scale) for b in people.values()]
    feet = infield_player_feet(boxes, *size, outline)
    return {t: len(f) for t, f in zip(people, feet, strict=True)}


def on_field(people: dict, outline, size) -> dict:
    """The same over all looks; the path chooser charges nothing below twelve."""
    counts = list(on_field_counts(people, outline, size).values())
    return {
        "median": float(np.median(counts)),
        "looks_with_twelve": float(np.mean(np.asarray(counts) >= 12)),
    }


def close(ours: Path, theirs: Path) -> dict:
    """Path and camera of two folders of the shared chooser."""

    def track(folder):
        doc = json.loads((folder / "clip-framer-track.json").read_bytes())
        return dict(zip(doc["frames"], doc["ball_xy"], strict=True))

    clocks = []

    def camera(folder):
        doc = json.loads((folder / "clip-framer-camera-path.json").read_bytes())
        clocks.append(doc)
        return np.asarray(doc["frames"], float) * [
            180 / doc["src_w"],
            180 / doc["src_w"],
            1,
        ]

    a, b = track(ours), track(theirs)
    same = []
    for t in a.keys() & b.keys():
        if a[t] is None or b[t] is None:
            same.append(a[t] is b[t])
        else:
            same.append(np.hypot(a[t][0] - b[t][0], a[t][1] - b[t][1]) <= PATH_PX)
    p, q = camera(ours), camera(theirs)
    if len(p) != len(q):
        raise SystemExit("refused: the cameras cover other pictures")
    gap = np.abs(p - q).max(axis=1)
    out = {
        "looks": [len(a), len(b)],
        "same_looks": sorted(a) == sorted(b),
        "path_the_same": float(np.mean(same)) if same else 0.0,
        "fps": [c["fps"] for c in clocks],
        "camera_the_same": float(np.mean(gap <= CAMERA_DEG)),
        "camera_largest_difference_deg": float(gap.max()),
    }
    out["passes"] = out["same_looks"] and all(
        out[k] >= SHARE for k in ("path_the_same", "camera_the_same")
    )
    return out


def compare(a) -> None:
    from training.experiments.hare import run_version  # noqa: PLC0415
    from training.experiments.hare.clip_path import read_rows  # noqa: PLC0415

    version = run_version.capture(a)
    doc = json.loads((a.product / "detections.json").read_bytes())
    # the chooser takes the twelve best of the release's finds
    theirs = {int(t): [r[:3] for r in rows[:12]] for t, rows in doc["frames"].items()}
    people = {int(t): [b[:4] for b in rows] for t, rows in doc["people"].items()}
    finds, players = read_rows(a.finds)[0], read_rows(a.players)[1]
    # half a game's rows are filled up to twelve with zeros
    ours = {t: [r[:3] for r in rows if r[2] > 0] for t, rows in finds.items()}
    outline = json.loads(a.field.read_bytes())["polygon"]
    size = doc["src_w"], doc["src_h"]
    report = {
        "finds": apart(ours, theirs),
        "players": apart(players, people),
        "players_on_the_field": {
            "ours": on_field(players, outline, size),
            "theirs": on_field(people, outline, size),
        },
    }
    for name, folder in (("path", a.ours), ("path_with_other_players", a.before)):
        if folder:
            report[name] = close(folder, a.product)
    if a.require_clean:
        run_version.check_unchanged(version)
    write(a.out, {"schema": SCHEMA, "version": version, **report})
    print(json.dumps(report, indent=1))
    if a.ours and not report["path"]["passes"]:
        raise SystemExit("FAILED: the release path of the test is not the release's")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="what", required=True)
    m, p, c = (sub.add_parser(k) for k in ("make", "product", "compare"))
    m.add_argument("--game-json", type=Path, required=True)
    m.add_argument("--recording", type=Path, required=True)
    m.add_argument("--first", type=int, default=0)
    m.add_argument("--seconds", type=float, required=True)
    m.add_argument("--out", type=Path, required=True)
    p.add_argument("--checkout", type=Path, required=True)
    p.add_argument("--clip", type=Path, required=True)
    p.add_argument("--field", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--person-model", type=Path, required=True)
    c.add_argument("--product", type=Path, required=True)
    c.add_argument("--finds", type=Path, required=True)
    c.add_argument("--players", type=Path, required=True)
    c.add_argument("--field", type=Path, required=True)
    c.add_argument("--ours", type=Path)
    c.add_argument("--before", type=Path, help="our path with other players")
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--require-clean", action="store_true")
    a = ap.parse_args(argv)
    {"make": make, "product": product, "compare": compare}[a.what](a)


if __name__ == "__main__":
    main()
