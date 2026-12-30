"""Run our ball linker over any set of ball candidates, and score the tracks.

The linker is the one behind each segment's ``ball-track.json``: fixed-response removal,
then ``track_ball`` and ``ball_series`` with the default ``TrackConfig``, one segment at a
time, near-band rows off (the steps of ``plan_clip`` without its camera path). Player feet
are the homegrown detector's in every run. Three candidate sets go through it:

* ``segment_track``: our own candidates, which must reproduce the stored tracks;
* ``autocam_gui_detections_linked``: the ``autocam_gui`` candidates;
* ``fused_linked``: both sets in the same frames.

Both sets are read every 4th frame and the linker counts in seconds, so no constant
differs between them. Each set keeps its ``TOP`` most confident candidates of a frame, as
our own rows do. The two detectors' confidences are not calibrated to each other.

    python -m training.player_tracks.ball_link --candidates candidates.json \
        --detections detections.jsonl --game game.json --stats stats/ \
        --labels ball_labels.jsonl --camera camera.json --field-length 85 \
        --play 3385:38398 44912:79689 --output scores.json
"""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

from training.player_tracks.ball_sources import (
    MEASURED_CONFIDENCE,
    _provenance,
    _write,
    from_segment_tracks,
    read_detections,
    read_labels,
    score,
    segment_track_paths,
)
from training.player_tracks.camera import FieldCamera
from training.world_model.geometry import game_field_size
from video_grouper.inference.experiment_framer import (
    TrackConfig,
    ball_series,
    candidate_rows,
    feet_world,
    remove_fixed,
    track_ball,
)
from video_grouper.inference.world_geometry import build_field_geometry

TOP = 12


def top_rows(candidates, width, height, top=TOP):
    """``(x, y, confidence)`` pixel candidates as the linker's source-px rows."""
    best = sorted(candidates, key=lambda c: -c[2])[:top]
    normal = [[x / width, y / height, conf, 0.0, 0.0] for x, y, conf in best]
    return candidate_rows(normal, width, height)


def link(times, rows, boxes, polygon, size, field, cfg=TrackConfig()):
    """``(ball_xy, confidence)`` per sampled frame of one segment.

    ``rows`` are source-px candidates, ``boxes`` person boxes as fractions of ``size``,
    ``polygon`` the field outline in pixels, ``field`` its ``FieldSize``.
    """
    width, height = size
    geometry = build_field_geometry(
        np.asarray(polygon, np.float32),
        field_length_m=field.length_m,
        field_width_m=field.width_m,
        ball_diameter_m=field.ball_diameter_m,
        image_size=None,
    )
    if not geometry.valid:
        raise ValueError("Invalid field geometry")
    times = np.asarray(times, float)
    rows, _ = remove_fixed(times, rows, height)
    feet = feet_world(boxes, width, height, geometry)
    choice, is_link = track_ball(
        times, rows, geometry, feet, cfg, image_size=(width, height)
    )
    return ball_series(times, rows, choice, is_link, geometry, cfg)


def entries(frames, xy, confidence, source):
    """``{global frame: entry}`` for the frames that have a position."""
    return {
        int(f): {
            "x": float(x),
            "y": float(y),
            "measured": bool(c >= MEASURED_CONFIDENCE),
            "source": source,
        }
        for f, (x, y), c in zip(frames, xy, confidence, strict=True)
        if np.isfinite(x) and np.isfinite(y)
    }


def reproduction(ours, stored):
    """How far a re-linked track is from the stored one, in pixels."""
    both = ours.keys() & stored.keys()
    off = [
        np.hypot(ours[f]["x"] - stored[f]["x"], ours[f]["y"] - stored[f]["y"])
        for f in both
    ]
    return {
        "stored_frames": len(stored),
        "linked_frames": len(ours),
        "shared_frames": len(both),
        "max_offset_px": round(float(max(off, default=0.0)), 3),
        "measured_disagreements": sum(
            ours[f]["measured"] != stored[f]["measured"] for f in both
        ),
    }


def _run(args):
    game = json.loads(args.game.read_text(encoding="utf-8"))
    ours = json.loads(args.candidates.read_text(encoding="utf-8"))
    if ours["schema"] != "candidates/2" or ours["stride"] != 4:
        raise ValueError("expected candidates/2 at stride 4")
    size = width, height = ours["src_w"], ours["src_h"]
    autocam = {
        f: [(r["x"], r["y"], r["conf"]) for r in rows]
        for f, rows in read_detections(args.detections, game).items()
    }
    field = game_field_size(game["game_id"], game)
    stats = segment_track_paths(game, args.stats)
    names = ("segment_track", "autocam_gui_detections_linked", "fused_linked")
    tracks = {name: {} for name in names}
    fps = {}
    for seg, path in stats.items():
        done = json.loads((path.parent / "done.json").read_text(encoding="utf-8"))
        fps[seg] = done["fps"]
        first = done["start"] + -done["start"] % 4
        frames = [f for f in range(first, done["end"], 4) if str(f) in ours["frames"]]
        boxes = [
            [
                [b[0] / width, b[1] / height, b[2] / width, b[3] / height]
                for b in ours["people"].get(str(f), [])
            ]
            for f in frames
        ]
        homegrown = [
            top_rows([c[:3] for c in ours["frames"][str(f)]], *size) for f in frames
        ]
        theirs = [top_rows(autocam.get(f, []), *size) for f in frames]
        sets = (
            homegrown,
            theirs,
            [np.r_[a, b] for a, b in zip(homegrown, theirs, strict=True)],
        )
        for name, rows in zip(names, sets, strict=True):
            xy, confidence = link(
                np.asarray(frames) / done["fps"],
                rows,
                boxes,
                game["field_polygon"],
                size,
                field,
            )
            tracks[name].update(entries(frames, xy, confidence, name))
        print(f"linked {path.parent.name}: {len(frames)} frames", flush=True)

    camera = FieldCamera.load(args.camera)
    scale = args.field_length / camera.length_m if args.field_length else 1.0
    labels = read_labels(args.labels, game)
    play = set()
    for window in args.play:
        first, last = (int(v) for v in window.split(":"))
        play.update(range(first, last + 1))
    covered = {
        f
        for s in game["segments"]
        if s["seg"] in stats
        for f in range(s["global_offset"], s["global_offset"] + s["frames"])
    }
    # The same frames as ball_sources' like-for-like set.
    grid = {f for f in play & covered if f % 4 == 0}
    stored = from_segment_tracks(stats.values())
    inputs = [
        args.candidates,
        args.detections,
        args.game,
        args.labels,
        args.camera,
        *stats.values(),
    ]
    document = {
        "provenance": _provenance(inputs),
        "linker": {
            "track_config": asdict(TrackConfig()),
            "candidates_per_set": TOP,
            "stride_frames": 4,
            "changed_constants": [],
            "segment_fps": fps,
        },
        "play": args.play,
        "field_length_m": args.field_length,
        "metre_scale": scale,
        "reproduction_of_stored_track": reproduction(tracks["segment_track"], stored),
        "human_labels_in_play": dict(
            Counter(a for f, (a, _) in labels.items() if f in play)
        ),
        "scores": {
            name: {"like_for_like_stride4": score(track, labels, grid, camera, scale)}
            for name, track in tracks.items()
        },
    }
    _write(args.output, document)
    if args.tracks_out:
        args.tracks_out.mkdir(parents=True, exist_ok=True)
        for name, track in tracks.items():
            _write(
                args.tracks_out / f"{name}.json",
                {
                    "schema": "ball_track/1",
                    "units": "source_px",
                    "provenance": document["provenance"],
                    "frames": {str(f): track[f] for f in sorted(track)},
                },
            )
    print(json.dumps({k: document[k] for k in document if k != "provenance"}))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--candidates", type=Path, required=True, help="our candidates/2 file"
    )
    parser.add_argument("--detections", type=Path, required=True, help="autocam_gui")
    parser.add_argument("--game", type=Path, required=True)
    parser.add_argument("--stats", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--camera", type=Path, required=True)
    parser.add_argument("--play", nargs="+", required=True, help="first:last")
    parser.add_argument("--field-length", type=float, help="known length, metres")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--tracks-out", type=Path, help="also write each linked track, ball_track/1"
    )
    _run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
