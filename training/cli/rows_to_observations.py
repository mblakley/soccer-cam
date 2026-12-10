"""Split ``b_person_rows`` outputs of one game into observation files the clip framer reads.

The rows files (any number, any order, for one game) are joined by frame. Each run of frames spaced
exactly ``--step`` apart becomes one window and one file,
``<output-dir>/<prefix>-<first>-<last+step>-observations.json``, shaped as
``clip_framer.load_observations`` expects: ``{game, width, height, windows: [{frames,
frame_step_s, balls, player_boxes, field}]}``, with ``frame_step_s = step / fps`` and the field
outline normalised to the frame. Each file also records the digests of the rows files it came from
and their ``run`` records.

    python -m training.cli.rows_to_observations --rows b-1.json b-2.json --fps 20 \
        --output-dir obs --prefix west-seneca
"""

import argparse
import hashlib
import json
from pathlib import Path


def join_rows(docs):
    """One game's rows from several ``b_person_rows`` documents, by frame (a frame twice is an
    error)."""
    first = docs[0]
    keys = ("game", "width", "height", "polygon_px", "game_json_sha256")
    by_frame = {}
    for doc in docs:
        if any(doc[k] != first[k] for k in keys):
            raise ValueError("rows files are not from the same game and outline")
        for g, b, p in zip(
            doc["frames"], doc["balls"], doc["player_boxes"], strict=True
        ):
            if g in by_frame:
                raise ValueError(f"frame {g} appears twice")
            by_frame[g] = (b, p)
    return first, by_frame


def windows(frames, step):
    """Runs of ``frames`` (sorted) spaced exactly ``step`` apart."""
    runs = []
    for g in frames:
        if runs and g - runs[-1][-1] == step:
            runs[-1].append(g)
        else:
            runs.append([g])
    return runs


def observations(head, by_frame, run, fps, step, sources):
    w, h = head["width"], head["height"]
    field = [v for x, y in head["polygon_px"] for v in (x / w, y / h)]
    return {
        "game": head["game"],
        "width": w,
        "height": h,
        "game_json_sha256": head["game_json_sha256"],
        "sources": sources,
        "windows": [
            {
                "frames": run,
                "frame_step_s": step / fps,
                "balls": [by_frame[g][0] for g in run],
                "player_boxes": [by_frame[g][1] for g in run],
                "field": field,
            }
        ],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--rows", type=Path, nargs="+", required=True)
    p.add_argument("--fps", type=float, required=True)
    p.add_argument("--step", type=int, default=4)
    p.add_argument("--min-frames", type=int, default=2)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--prefix", required=True)
    args = p.parse_args()
    raw = [path.read_bytes() for path in args.rows]
    docs = [json.loads(b) for b in raw]
    sources = [
        {
            "file": path.name,
            "sha256": hashlib.sha256(b).hexdigest(),
            "run": d.get("run"),
        }
        for path, b, d in zip(args.rows, raw, docs, strict=True)
    ]
    head, by_frame = join_rows(docs)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    written = skipped = 0
    for run in windows(sorted(by_frame), args.step):
        if len(run) < args.min_frames:
            skipped += 1
            continue
        out = (
            args.output_dir
            / f"{args.prefix}-{run[0]}-{run[-1] + args.step}-observations.json"
        )
        doc = observations(head, by_frame, run, args.fps, args.step, sources)
        out.write_text(json.dumps(doc), encoding="utf-8", newline="\n")
        written += 1
    print(
        json.dumps(
            {"windows": written, "skipped_short": skipped, "frames": len(by_frame)}
        )
    )


if __name__ == "__main__":
    main()
