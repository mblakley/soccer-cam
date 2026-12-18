"""Track one clip from its crops file and write ``tracks.json`` with a summary."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from training.player_tracks.appearance import Kits, kit_features, load_crops
from training.player_tracks.numbers import clean
from training.player_tracks.shape import ExpectedHeight, whole_players
from training.player_tracks.tracking import Settings, track_clip


def load_samples(path, fps, numbers=None, dark_hues=True, cfg=None):
    """``(samples, header, index)``; ``index[frame]`` gives each box's crop row.

    ``cfg`` (tracking :class:`Settings`) picks how boxes inside other boxes are kept.
    """
    data = np.load(path)
    header = json.loads(str(data["header"]))
    rows, colours = data["rows"], data["colours"]
    known = ~np.isnan(colours[:, 0])
    features = np.array([kit_features(crop, dark_hues) for crop in load_crops(path)])
    teams = Kits(features[rows[:, 5] >= 0.5]).assign(features)
    height = ExpectedHeight(rows[rows[:, 5] >= 0.5, 1:], tuple(header["size"]))
    ratio = height.ratio(rows[:, 1:])
    keep = {}
    if cfg is not None and cfg.inner_boxes:
        sure = (rows[:, 5] >= 0.5) & (ratio >= 0.68) & (ratio <= 1.35)
        size = rows[sure, 3:5] - rows[sure, 1:3]
        keep = {
            "aspect": float(np.median(size[:, 0] / size[:, 1])),
            "same": cfg.inner_iou,
            "room": cfg.inner_room,
        }
    reads = {}
    if numbers:
        raw = json.loads(Path(numbers).read_text(encoding="utf-8"))
        reads = {int(i): clean(*read) for i, read in raw.items()}
    samples, index = [], {}
    for frame in range(header["start"], header["end"], header["stride"]):
        pick = np.flatnonzero(rows[:, 0] == frame)
        pick = pick[whole_players(rows[pick, 1:], ratio[pick], **keep)]
        index[frame] = pick
        samples.append(
            (
                frame,
                (frame - header["start"]) / fps,
                rows[pick, 1:],
                [teams[i] for i in pick],
                [np.sqrt(colours[i]) if known[i] else None for i in pick],
                [reads.get(int(i)) for i in pick],
            )
        )
    return samples, header, index


def summary(pieces, joins):
    length = np.array([p.times[-1] - p.times[0] for p in pieces])
    size = np.array([len(p.frames) for p in pieces])
    return {
        "tracks": len(pieces),
        "joins": len(joins),
        "over_10s": int((length >= 10).sum()),
        "over_30s": int((length >= 30).sum()),
        "share_in_10s_tracks": round(
            float(size[length >= 10].sum() / max(size.sum(), 1)), 3
        ),
    }


def track_entry(i, p):
    entry = {
        "id": i,
        "team": p.team(),
        "number": getattr(p, "known", None) or p.number(),
        "frames": [int(f) for f in p.frames],
        "boxes": [[round(float(v), 1) for v in b[:4]] for b in p.boxes],
    }
    corners = [(round(float(b[0]), 1), round(float(b[1]), 1)) for b in p.boxes]
    if list(p.keys) != corners:
        # Boxes changed by splitting: the detector box each came from (None: made up).
        entry["keys"] = [list(k) if k is not None else None for k in p.keys]
    return entry


def as_json(pieces, joins, header, cfg):
    return {
        "schema": "player_tracks/1",
        "clip": header["clip"],
        "model_sha256": header["model_sha256"],
        "settings": asdict(cfg),
        "summary": summary(pieces, joins),
        "joins": joins,
        "tracks": [
            track_entry(i, p)
            for i, p in enumerate(sorted(pieces, key=lambda p: p.frames[0]), 1)
        ],
    }


def settings_from(pairs):
    """Settings with ``NAME=VALUE`` overrides, each parsed to the field's type."""
    cfg = Settings()
    changes = {}
    for pair in pairs:
        name, _, text = pair.partition("=")
        current = getattr(cfg, name)
        if isinstance(current, bool):
            changes[name] = text.lower() in ("1", "true", "yes")
        else:
            changes[name] = type(current)(text)
    return replace(cfg, **changes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crops", type=Path, required=True)
    parser.add_argument("--fps", type=float, required=True)
    parser.add_argument("--numbers", type=Path, help="Output of the numbers step")
    parser.add_argument("--no-join", action="store_true")
    parser.add_argument(
        "--looks",
        action="store_true",
        help="Tell teammates apart by look (needs torch)",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--dark-hues",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="kit colour also from dark coloured pixels (keepers, black kits); on by default",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="Override one tracking setting, e.g. --set lone_clear=false",
    )
    args = parser.parse_args()
    cfg = settings_from(args.set)
    samples, header, _ = load_samples(
        args.crops, args.fps, args.numbers, args.dark_hues, cfg
    )
    looks = None
    if args.looks:
        from training.player_tracks.looks import Looks

        data = np.load(args.crops)
        looks = Looks(data["rows"], load_crops(args.crops))
        looks.load(args.crops.with_suffix(".looks.npz"))
    pieces, joins = track_clip(
        samples, header["polygon"], cfg, join=not args.no_join, looks=looks
    )
    if looks is not None:
        looks.save(args.crops.with_suffix(".looks.npz"))
    result = as_json(pieces, joins, header, cfg)
    args.output.write_text(json.dumps(result), encoding="utf-8")
    print(json.dumps(result["summary"]))


if __name__ == "__main__":
    main()
