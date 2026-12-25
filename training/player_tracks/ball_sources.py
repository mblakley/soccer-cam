"""One ``ball_track/1`` structure from two ball-position sources, and their scores.

Sources:

* ``autocam_gui``: the crop box its renderer follows, per frame (``x0 y0 x1 y1`` in
  source pixels, line ``i`` = global frame ``i``), with the smoothed camera target (``f``
  counted from 1) as the fallback. The box is centred on that target: neither is a ball
  detection.
* ``autocam_gui_target``: that camera target alone, from the log the app saves beside
  every render. ``f`` counts frames of the video that was rendered, so a log of a trimmed
  video needs ``--aim-offset`` (the trim, in frames) to reach global frames.
* ``autocam_gui_detections``: the candidates of its ball detector, re-run by us on every
  4th frame (the app saves none). The most confident one, if it reaches
  ``MIN_CONFIDENCE``, counts as measured. The ``static_removed`` variant first drops
  spots that hold a candidate in ``STATIC_SHARE`` or more of the frames: spare balls and
  look-alikes, which otherwise outrank the ball.
* ``segment_track``: our per-segment ``ball-track.json`` (global frames, stride 4).

A frame of a ``ball_track/1`` file is ``{x, y, measured, source}``. ``measured`` means the
source saw the ball there; otherwise the position is filled in or held.

What makes an ``autocam_gui`` box measured (both chosen on Spencerport 2026-05-31):

* it is tight: at most ``TIGHT_BOX_PX`` wide. 99.7% of boxes are 55-135 px wide; the rest
  are spread from 150 to 7095 px, the whole field.
* it is moving: not part of ``HELD_FRAMES`` or more identical boxes in a row. A lost ball
  leaves the box tight but parked, and parked boxes miss the human label by about three
  times as much as moving ones.

    python -m training.player_tracks.ball_sources export --source autocam_gui \
        --ballboxes boxes.txt --aim aim.jsonl --start 0 --end 81800 --output ball.json
    python -m training.player_tracks.ball_sources export --source autocam_gui_detections \
        --detections detections.jsonl --game game.json --output ball.json
    python -m training.player_tracks.ball_sources export --source autocam_gui_target \
        --aim render.mp4.jsonl --aim-offset 1160 --output ball.json
    python -m training.player_tracks.ball_sources export --source segment_track \
        --game game.json --stats stats/ --start 0 --end 81800 --output ball.json
    python -m training.player_tracks.ball_sources score --ballboxes boxes.txt \
        --aim aim.jsonl --game game.json --stats stats/ --labels ball_labels.jsonl \
        --camera camera.json --play 3385:38398 44912:79689 --output scores.json
"""

import argparse
import hashlib
import json
import subprocess
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from training.player_tracks.camera import FieldCamera

SCHEMA = "ball_track/1"
TIGHT_BOX_PX = 150.0
HELD_FRAMES = 5
MIN_CONFIDENCE = 0.3
MEASURED_CONFIDENCE = 0.999
STATIC_CELL_PX = 12.0
STATIC_SHARE = 0.05


def read_ballboxes(path):
    return np.loadtxt(path, ndmin=2)


def read_aim(path, offset=0):
    """``{global frame: (x, y)}``; the file also holds log lines, and counts from 1.

    ``offset`` is the global frame of the logged video's first frame.
    """
    aim = {}
    with open(path, encoding="utf-8-sig") as file:
        for line in file:
            if line.startswith('{"xy"'):
                row = json.loads(line)
                aim[row["f"] - 1 + offset] = tuple(row["xy"])
    return aim


def held(boxes, frames=HELD_FRAMES):
    """True where a box belongs to a run of ``frames`` or more identical boxes."""
    changed = np.any(boxes[1:] != boxes[:-1], axis=1)
    run = np.r_[0, np.cumsum(changed)]
    return np.bincount(run)[run] >= frames


def from_autocam(boxes, aim=None, tight_px=TIGHT_BOX_PX, held_frames=HELD_FRAMES):
    """``{global frame: entry}`` from the ball boxes, the aim standing in for big ones."""
    tight = (boxes[:, 2] - boxes[:, 0]) <= tight_px
    parked = held(boxes, held_frames) if held_frames else np.zeros(len(boxes), bool)
    centre = (boxes[:, :2] + boxes[:, 2:]) / 2
    track = {}
    for frame in range(len(boxes)):
        x, y = centre[frame]
        source = "autocam_gui:box"
        if not tight[frame] and aim and frame in aim:
            x, y = aim[frame]
            source = "autocam_gui:aim"
        track[frame] = {
            "x": float(x),
            "y": float(y),
            "measured": bool(tight[frame] and not parked[frame]),
            "source": source,
        }
    return track


def from_target(aim):
    """``{global frame: entry}`` from the camera target alone.

    ``measured`` only means the log has a position for the frame.
    """
    return {
        frame: {
            "x": float(x),
            "y": float(y),
            "measured": True,
            "source": "autocam_gui:aim",
        }
        for frame, (x, y) in aim.items()
    }


def read_detections(path, game):
    """``{global frame: [candidate row, ...]}``."""
    offsets = {s["seg"]: s["global_offset"] for s in game["segments"]}
    frames = {}
    with open(path, encoding="utf-8-sig") as file:
        for line in file:
            row = json.loads(line)
            frames.setdefault(offsets[row["seg"]] + row["f"], []).append(row)
    return frames


def _cell(row):
    return round(row["x"] / STATIC_CELL_PX), round(row["y"] / STATIC_CELL_PX)


def drop_static(frames, share=STATIC_SHARE):
    """``frames`` without the candidates that sit where one nearly always sits.

    A candidate is static when the 3x3 cells around it hold a candidate in ``share`` or
    more of all the frames.
    """
    hits = {}
    for frame, rows in frames.items():
        for row in rows:
            hits.setdefault(_cell(row), set()).add(frame)
    static = {}

    def is_static(cell):
        if cell not in static:
            x, y = cell
            near = set().union(
                *(hits.get((x + i, y + j), ()) for i in (-1, 0, 1) for j in (-1, 0, 1))
            )
            static[cell] = len(near) >= share * len(frames)
        return static[cell]

    kept = {
        f: [r for r in rows if not is_static(_cell(r))] for f, rows in frames.items()
    }
    return {f: rows for f, rows in kept.items() if rows}


def from_detections(frames, min_confidence=MIN_CONFIDENCE):
    """``{global frame: entry}`` from the most confident candidate of each frame."""
    track = {}
    for frame, rows in frames.items():
        row = max(rows, key=lambda r: r["conf"])
        track[frame] = {
            "x": float(row["x"]),
            "y": float(row["y"]),
            "measured": row["conf"] >= min_confidence,
            "source": "autocam_gui_detections",
        }
    return track


def fill_gaps(first, second):
    """``first``, with ``second`` wherever ``first`` saw no ball and ``second`` did."""
    track = dict(first)
    for frame, entry in second.items():
        if entry["measured"] and not track.get(frame, {}).get("measured"):
            track[frame] = entry
    return track


def from_segment_tracks(paths):
    """``{global frame: entry}`` from ``ball-track.json`` files."""
    track = {}
    for path in paths:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        for frame, xy, confidence in zip(
            data["frames"], data["ball_xy"], data["confidence"], strict=True
        ):
            if xy is None:
                continue
            track[int(frame)] = {
                "x": float(xy[0]),
                "y": float(xy[1]),
                "measured": confidence >= MEASURED_CONFIDENCE,
                "source": "segment_track",
            }
    return track


def segment_track_paths(game, stats):
    """``stats/segNN/ball-track.json`` for each segment of ``game`` that has one."""
    found = {}
    for index, segment in enumerate(game["segments"]):
        path = Path(stats) / f"seg{index:02d}" / "ball-track.json"
        if path.exists():
            found[segment["seg"]] = path
    return found


def payload(track, start, end, provenance):
    """The ``ball_track/1`` document for global frames ``start`` <= f < ``end``."""
    return {
        "schema": SCHEMA,
        "units": "source_px",
        "provenance": provenance,
        "frames": {str(f): track[f] for f in sorted(track) if start <= f < end},
    }


def _label_time(ts):
    """A label's time as a sortable UTC ISO string; some label tools wrote epoch seconds."""
    if isinstance(ts, int | float):
        return datetime.fromtimestamp(ts, UTC).isoformat()
    return ts or ""


def read_labels(path, game):
    """Latest human label per global frame."""
    offsets = {s["seg"]: s["global_offset"] for s in game["segments"]}
    rows = []
    with open(path, encoding="utf-8-sig") as file:
        for line in file:
            row = json.loads(line)
            if "_meta" not in row and row.get("src") == "human":
                rows.append(row)
    rows.sort(key=lambda r: _label_time(r.get("ts")))
    return {offsets[r["seg"]] + r["f"]: (r["a"], r.get("p")) for r in rows}


def score(track, labels, frames, camera, scale):
    """Score one provider over the in-play ``frames`` it is judged on.

    ``scale`` turns the camera's metres into the field's known metres.
    """
    measured = sum(1 for f in frames if f in track and track[f]["measured"])
    balls = [(f, p) for f, (a, p) in sorted(labels.items()) if a == "ball"]
    balls = [(f, p) for f, p in balls if f in frames]
    hidden = [f for f, (a, _) in labels.items() if a == "not_visible" and f in frames]

    truth = np.array([p for _, p in balls], float).reshape(-1, 2)
    found = np.array([f in track and track[f]["measured"] for f, _ in balls], bool)
    guess = np.array(
        [
            (track[f]["x"], track[f]["y"]) if f in track else (np.nan, np.nan)
            for f, _ in balls
        ],
        float,
    ).reshape(-1, 2)
    world = camera.image_to_world(truth) if len(truth) else truth
    pixels = np.hypot(*(guess - truth).T)
    metres = (
        np.hypot(*(camera.image_to_world(guess) - world).T) * scale
        if len(truth)
        else pixels
    )
    far = world[:, 1] > camera.width_m / 2

    def part(mask):
        hit = mask & found
        error_px = pixels[hit]
        error_m = metres[hit]
        error_m = np.where(np.isfinite(error_m), error_m, np.inf)
        total = int(mask.sum())
        return {
            "human_ball_frames": total,
            "measured_frames": int(hit.sum()),
            "measured_share": _share(hit.sum(), total),
            "median_error_px": _median(error_px),
            "median_error_m": _median(error_m),
            "within_1m_of_measured": _share((error_m <= 1).sum(), hit.sum()),
            "within_3m_of_measured": _share((error_m <= 3).sum(), hit.sum()),
            "within_1m_of_all": _share((error_m <= 1).sum(), total),
            "within_3m_of_all": _share((error_m <= 3).sum(), total),
        }

    claims = sum(1 for f in hidden if f in track and track[f]["measured"])
    return {
        "in_play_frames": len(frames),
        "measured_frames": measured,
        "coverage": _share(measured, len(frames)),
        "all": part(np.ones(len(balls), bool)),
        "near_half": part(~far),
        "far_half": part(far),
        "not_visible_frames": len(hidden),
        "not_visible_claims": claims,
        "not_visible_claim_share": _share(claims, len(hidden)),
    }


def _share(part, whole):
    return round(float(part) / float(whole), 4) if whole else None


def _median(values):
    if not len(values):
        return None
    value = float(np.median(values))
    return round(value, 2) if np.isfinite(value) else None


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def code_commit(folder=Path(__file__).resolve().parent):
    """The commit this code is at.

    A code export on a worker has no git history: it names its commit in a ``COMMIT``
    file at the top of the export.
    """
    try:
        found = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=folder, capture_output=True, text=True
        )
    except FileNotFoundError:  # a worker without git installed
        found = None
    if found is not None and found.returncode == 0:
        return found.stdout.strip()
    for parent in (Path(folder), *Path(folder).parents):
        if (parent / "COMMIT").is_file():
            return (parent / "COMMIT").read_text(encoding="utf-8-sig").strip()
    raise RuntimeError(f"{folder} is neither a git checkout nor a code export")


def _provenance(inputs):
    commit = code_commit()
    return {
        "git_commit": commit,
        "inputs": {str(p): _sha256(p) for p in inputs},
        "tight_box_px": TIGHT_BOX_PX,
        "held_frames": HELD_FRAMES,
        "min_detection_confidence": MIN_CONFIDENCE,
        "measured_confidence": MEASURED_CONFIDENCE,
        "static_cell_px": STATIC_CELL_PX,
        "static_share": STATIC_SHARE,
    }


def _write(path, document):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document), encoding="utf-8")


def _export(args):
    if args.source == "autocam_gui":
        aim = read_aim(args.aim, args.aim_offset) if args.aim else None
        track = from_autocam(read_ballboxes(args.ballboxes), aim)
        inputs = [p for p in (args.ballboxes, args.aim) if p]
    elif args.source == "autocam_gui_target":
        track = from_target(read_aim(args.aim, args.aim_offset))
        inputs = [args.aim]
    elif args.source == "autocam_gui_detections":
        game = json.loads(args.game.read_text(encoding="utf-8"))
        frames = read_detections(args.detections, game)
        track = from_detections(drop_static(frames) if args.drop_static else frames)
        inputs = [args.detections, args.game]
    else:
        game = json.loads(args.game.read_text(encoding="utf-8"))
        inputs = list(segment_track_paths(game, args.stats).values())
        track = from_segment_tracks(inputs)
    document = payload(track, args.start, args.end, _provenance(inputs))
    _write(args.output, document)
    measured = Counter(e["measured"] for e in document["frames"].values())
    print(f"{args.output}: {len(document['frames'])} frames, {measured[True]} measured")


def _score(args):
    game = json.loads(args.game.read_text(encoding="utf-8"))
    camera = FieldCamera.load(args.camera)
    scale = args.field_length / camera.length_m if args.field_length else 1.0
    labels = read_labels(args.labels, game)
    # A game never rendered by the other application has our track only.
    boxes = read_ballboxes(args.ballboxes) if args.ballboxes else None
    aim = read_aim(args.aim) if args.aim else None
    detections = read_detections(args.detections, game) if args.detections else None
    ours_paths = segment_track_paths(game, args.stats)
    ours = from_segment_tracks(ours_paths.values())

    play = set()
    for window in args.play:
        first, last = (int(v) for v in window.split(":"))
        play.update(range(first, last + 1))
    ours_segments = {
        f
        for s in game["segments"]
        if s["seg"] in ours_paths
        for f in range(s["global_offset"], s["global_offset"] + s["frames"])
    }
    # Our track samples every 4th frame: compare on exactly those frames.
    grid = {f for f in play & ours_segments if f % 4 == 0}

    providers = {"segment_track": ours}
    if boxes is not None:
        providers["autocam_gui"] = from_autocam(boxes, aim)
        providers["autocam_gui_tight_only"] = from_autocam(boxes, aim, held_frames=0)
    if detections is not None:
        seen = from_detections(detections)
        steady = from_detections(drop_static(detections))
        providers["autocam_gui_detections"] = seen
        providers["autocam_gui_detections_static_removed"] = steady
        providers["segment_track+autocam_gui_detections"] = fill_gaps(ours, seen)
        providers["segment_track+autocam_gui_detections_static_removed"] = fill_gaps(
            ours, steady
        )
    if args.target:
        providers["autocam_gui_target"] = from_target(
            read_aim(args.target, args.target_offset)
        )
    frame_sets = {
        "whole_game": play,
        "our_segments": play & ours_segments,
        "like_for_like_stride4": grid,
    }
    scores = {
        name: {
            key: score(track, labels, frames, camera, scale)
            for key, frames in frame_sets.items()
            # Detections and our track have positions only every 4th frame.
            if name.startswith("autocam_gui")
            and "detections" not in name
            or key == "like_for_like_stride4"
        }
        for name, track in providers.items()
    }
    optional = (args.ballboxes, args.aim, args.detections, args.target)
    inputs = [args.game, args.labels, args.camera] + [p for p in optional if p]
    document = {
        "provenance": _provenance(inputs + list(ours_paths.values())),
        "play": args.play,
        "field_length_m": args.field_length,
        "camera_length_m": camera.length_m,
        "metre_scale": scale,
        "ballbox_lines": None if boxes is None else len(boxes),
        "total_frames": game["total_frames"],
        "human_labels_in_play": dict(
            Counter(a for f, (a, _) in labels.items() if f in play)
        ),
        "target_offset_frames": args.target_offset,
        "our_segments": list(ours_paths),
        "scores": scores,
    }
    _write(args.output, document)
    print(json.dumps({k: document[k] for k in ("human_labels_in_play", "scores")}))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export")
    sources = (
        "autocam_gui",
        "autocam_gui_target",
        "autocam_gui_detections",
        "segment_track",
    )
    export.add_argument("--source", choices=sources, required=True)
    export.add_argument("--start", type=int, default=0)
    export.add_argument("--end", type=int, default=10**9, help="exclusive")
    export.add_argument("--aim-offset", type=int, default=0, help="frames")
    export.add_argument("--drop-static", action="store_true")
    scoring = commands.add_parser("score")
    scoring.add_argument("--labels", type=Path, required=True)
    scoring.add_argument("--camera", type=Path, required=True)
    scoring.add_argument("--play", nargs="+", required=True, help="first:last")
    scoring.add_argument("--target", type=Path, help="render log to score too")
    scoring.add_argument("--target-offset", type=int, default=0, help="frames")
    scoring.add_argument("--field-length", type=float, help="known length, metres")
    for command in (export, scoring):
        command.add_argument("--ballboxes", type=Path)
        command.add_argument("--aim", type=Path)
        command.add_argument("--detections", type=Path)
        command.add_argument("--game", type=Path)
        command.add_argument("--stats", type=Path)
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    (_export if args.command == "export" else _score)(args)


if __name__ == "__main__":
    main()
