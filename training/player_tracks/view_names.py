"""Name track pieces from shirt reads on chosen views only.

Reading every crop and voting (``numbers.vote``) misses most single digits: folds,
stripes and side views are read as "1", "7" or "11" far more often than the true
number. A person reading the same pieces sees a number on large pictures of a player's
back, and those come mostly while the player runs away from the camera. So:

1. :func:`choose_views` picks, per track piece, views at least 90 px tall: every view
   while the player runs away from the camera (over 1 m/s, heading within 60 degrees of
   straight away), and one every 2 s otherwise.
2. ``read`` reads them with the tuned reader (``numbers.load_reader``) on today's
   shirt cut.
3. :func:`name_from_reads` names a piece only when at least 3 confident reads (0.9 or
   more) agree and lead every rival 2 to 1. For a team whose roster is known, a number
   not on it never counts.
4. Adults standing at a touchline (:func:`standing_at_line`) and people mostly off the
   field (:func:`mostly_off_field`) are not players and are left out.

Measured on two whole games, the tuned reader tuned on a third game only (2026-12-25,
see training/docs/EXPERIMENTS.md): named on-field time 62.3% -> 66.7% and, on the game
never used for any choice here, 62.9% -> 65.8%; 0 of 25 pieces without a readable
number got a name.

    python -m training.player_tracks.view_names choose --tracks game-tracks.json \
        --camera camera.json --fps 19.995 --output views.json
    uv run --with torch --with torchvision --with timm --with pytorch-lightning \
        --with nltk python -m training.player_tracks.view_names read --views views.json \
        --game-json game.json --video-dir DIR --weights tuned.pt --fps 19.995 \
        --output reads.json
    python -m training.player_tracks.view_names name --tracks game-tracks.json \
        --camera camera.json --fps 19.995 --reads reads.json --roster-team A \
        --roster roster.csv --output named-tracks.json
"""

import argparse
import csv
import json
import os
from collections import Counter

import numpy as np

MIN_HEIGHT_PX = 90
EVERY_S = 2.0
AWAY_SPEED = 1.0  # m/s
AWAY_COS = 0.5  # heading within 60 degrees of straight away from the camera
WINDOW_S = 1.0  # direction and speed over +-1 s
MAX_RUNNING_VIEWS = 40  # per piece
CONFIDENCE = 0.9
AGREEING = 3
LEAD = 2.0


def outside_by(world, length, width):
    """Metres each field point lies outside the field (negative inside; NaN as far)."""
    out = np.maximum.reduce(
        [-world[:, 0], world[:, 0] - length, -world[:, 1], world[:, 1] - width]
    )
    return np.nan_to_num(out, nan=99.0)


def mostly_off_field(world, length, width, margin=2.0, share=0.5):
    """Feet more than ``margin`` m outside the field for more than ``share`` of a piece."""
    return bool(np.mean(outside_by(world, length, width) > margin) > share)


def standing_at_line(world, seconds, width, min_s=60.0, spread=5.0, line=4.0):
    """An adult at a touchline: a piece of a minute or more that keeps 90% of its
    positions within ``spread`` m of one spot, that spot within ``line`` m of a
    touchline. Keepers stand still too, but in front of a goal, not at a touchline."""
    world = world[np.isfinite(world[:, 0])]
    if seconds < min_s or not len(world):
        return False
    spot = np.median(world, axis=0)
    if np.percentile(np.hypot(*(world - spot).T), 90) >= spread:
        return False
    return bool(spot[1] < line or spot[1] > width - line)


def choose_views(frames, heights, world, camera_xy, fps):
    """Indices of the views to read in one piece (see the module notes): running-away
    views 1 s apart, joined with one view every 2 s regardless of direction.

    ``frames`` are frame numbers, ``heights`` box heights in pixels, ``world`` ground
    points of the feet (NaN where unknown) and ``camera_xy`` the camera's ground point.
    """
    frames = np.asarray(frames)
    window = WINDOW_S * fps
    running, others = [], []
    last_run = last_any = -np.inf
    for i, frame in enumerate(frames):
        if heights[i] < MIN_HEIGHT_PX or not np.isfinite(world[i, 0]):
            continue
        near = np.flatnonzero(
            (np.abs(frames - frame) <= window) & np.isfinite(world[:, 0])
        )
        away = False
        if len(near) >= 3:
            first, end = near[0], near[-1]
            seconds = (frames[end] - frames[first]) / fps
            move = world[end] - world[first]
            dist = np.hypot(*move)
            if seconds > 0 and dist / seconds > AWAY_SPEED:
                out = world[i] - np.asarray(camera_xy, float)
                away = np.dot(move / dist, out / np.hypot(*out)) > AWAY_COS
        if away and frame - last_run >= window and len(running) < MAX_RUNNING_VIEWS:
            running.append(i)
            last_run = frame
        if frame - last_any >= EVERY_S * fps:
            others.append(i)
            last_any = frame
    return sorted(set(running) | set(others))


def name_from_reads(
    reads, roster=None, confidence=CONFIDENCE, count=AGREEING, lead=LEAD
):
    """A piece's number from ``(text, confidence)`` reads of its chosen views, or None.

    ``roster``: the numbers a team wears, when known; others never count. A "2" or "4"
    from a half-hidden "24" supports "24" rather than disputing it."""
    seen = Counter(
        text
        for text, score in reads
        if score >= confidence
        and text.isdigit()
        and len(text) <= 2
        and not text.startswith("0")
        and (roster is None or text in roster)
    )
    if not seen:
        return None
    (best, n), *rest = seen.most_common()
    rival = max((m for text, m in rest if text not in best), default=0)
    return best if n >= count and n >= lead * rival else None


def _world(camera, boxes):
    boxes = np.asarray(boxes, float)
    feet = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]]
    return camera.image_to_world(feet)


def players(tracks, camera, fps, step=4):
    """``(track, ground points)`` of every team track that is a player on the field."""
    for track in tracks:
        if track.get("team") not in ("A", "B"):
            continue
        world = _world(camera, track["boxes"])
        if mostly_off_field(world, camera.length_m, camera.width_m):
            continue
        if standing_at_line(world, len(track["frames"]) * step / fps, camera.width_m):
            continue
        yield track, world


def choose(args):
    from training.player_tracks.camera import FieldCamera

    camera = FieldCamera.load(args.camera)
    tracks = json.loads(args.tracks.read_text(encoding="utf-8"))["tracks"]
    views = []
    for track, world in players(tracks, camera, args.fps, args.step):
        boxes = np.asarray(track["boxes"], float)
        heights = boxes[:, 3] - boxes[:, 1]
        for i in choose_views(
            track["frames"], heights, world, camera.position[:2], args.fps
        ):
            views.append(
                {
                    "track": track["id"],
                    "frame": int(track["frames"][i]),
                    "box": boxes[i].round(1).tolist(),
                }
            )
    args.output.write_text(json.dumps(views), encoding="utf-8")
    print(f"{len(views)} views from {len({v['track'] for v in views})} pieces")


def read(args):
    import av
    import torch

    from training.player_tracks.numbers import load_reader, shirt
    from video_grouper.utils.video_rotation import refuse_rotated

    game = json.loads(args.game_json.read_text(encoding="utf-8-sig"))
    if game.get("video_rotation", 0):
        raise SystemExit("rotated video is not handled here")
    views = json.loads(args.views.read_text(encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    reader = load_reader(args.weights).to(device)
    out, batch = [], []

    def flush():
        if not batch:
            return
        x = np.stack([shirt(crop) for _, crop in batch]).transpose(0, 3, 1, 2)
        x = torch.tensor(x / 127.5 - 1, dtype=torch.float32, device=device)
        with torch.no_grad():
            texts, scores = reader.tokenizer.decode(reader(x).softmax(-1).cpu())
        for (view, _), text, score in zip(batch, texts, scores, strict=True):
            out.append(
                {
                    "track": view["track"],
                    "frame": view["frame"],
                    "text": text,
                    "conf": round(float(score.prod()), 3),
                }
            )
        batch.clear()

    for seg in game["segments"]:
        start, length = seg["global_offset"], seg["frames"]
        mine = {}
        for view in views:
            if start <= view["frame"] < start + length:
                mine.setdefault(view["frame"], []).append(view)
        if not mine:
            continue
        path = os.path.join(args.video_dir, seg["seg"] + ".mp4")
        with av.open(path) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            now, frames = None, None
            for frame_no in sorted(mine):
                local = frame_no - start
                if now is None or local <= now or local - now > 60:
                    container.seek(
                        int(local / args.fps / stream.time_base),
                        stream=stream,
                        backward=True,
                    )
                    frames = container.decode(stream)
                for picture in frames:
                    now = round(float(picture.pts * stream.time_base) * args.fps)
                    if now >= local:
                        break
                refuse_rotated(picture, path)
                image = picture.to_ndarray(format="bgr24")
                for view in mine[frame_no]:
                    x0, y0, x1, y1 = (int(round(v)) for v in view["box"])
                    crop = image[max(0, y0) : y1, max(0, x0) : x1]
                    if crop.size:
                        batch.append((view, crop))
                if len(batch) >= 64:
                    flush()
        flush()
        print(f"{seg['seg']}: {len(out)} reads", flush=True)
    args.output.write_text(json.dumps(out), encoding="utf-8")


def name(args):
    from training.player_tracks.camera import FieldCamera

    camera = FieldCamera.load(args.camera)
    data = json.loads(args.tracks.read_text(encoding="utf-8"))
    roster = None
    if args.roster:
        with open(args.roster, encoding="utf-8-sig") as file:
            roster = frozenset(row["number"].strip() for row in csv.DictReader(file))
    reads = {}
    for row in json.loads(args.reads.read_text(encoding="utf-8")):
        reads.setdefault(row["track"], []).append((row["text"], row["conf"]))
    keep, named = [], 0
    for track, _ in players(data["tracks"], camera, args.fps, args.step):
        if not track.get("number"):
            team_roster = roster if track["team"] == args.roster_team else None
            number = name_from_reads(reads.get(track["id"], []), team_roster)
            if number:
                track = {**track, "number": number, "number_from": "chosen views"}
                named += 1
        keep.append(track)
    data["tracks"] = keep
    args.output.write_text(json.dumps(data), encoding="utf-8")
    print(f"{len(keep)} player pieces, {named} newly named")


def main():
    from pathlib import Path

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("choose", "read", "name"):
        p = sub.add_parser(command)
        p.add_argument("--fps", type=float, required=True)
        p.add_argument("--output", type=Path, required=True)
        if command in ("choose", "name"):
            p.add_argument("--tracks", type=Path, required=True)
            p.add_argument("--camera", type=Path, required=True)
            p.add_argument(
                "--step", type=int, default=4, help="frames between person boxes"
            )
    sub.choices["read"].add_argument("--views", type=Path, required=True)
    sub.choices["read"].add_argument("--game-json", type=Path, required=True)
    sub.choices["read"].add_argument("--video-dir", type=Path, required=True)
    sub.choices["read"].add_argument(
        "--weights", type=Path, help="tuned reader weights"
    )
    sub.choices["name"].add_argument("--reads", type=Path, required=True)
    sub.choices["name"].add_argument(
        "--roster", type=Path, help="CSV with a number column"
    )
    sub.choices["name"].add_argument("--roster-team", choices=("A", "B"))
    args = parser.parse_args()
    if args.command == "name" and bool(args.roster) != bool(args.roster_team):
        parser.error("give --roster and --roster-team together")
    {"choose": choose, "read": read, "name": name}[args.command](args)


if __name__ == "__main__":
    main()
