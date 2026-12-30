"""Track a clip from its crops file, or a game's clips as one timeline, and write
``tracks.json`` with a summary."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from training.player_tracks.appearance import Kits, kit_features, load_crops
from training.player_tracks.numbers import Reader
from training.player_tracks.shape import (
    ExpectedHeight,
    box_iou,
    inside_share,
    trim_wide,
    whole_players,
)
from training.player_tracks.tracking import Settings, track_clip


def load_samples(path, fps, numbers=None, dark_hues=True, cfg=None, reader=None):
    """``(samples, header, index)``; ``index[frame]`` gives each box's crop row.

    ``cfg`` (tracking :class:`Settings`) picks how boxes inside other boxes are kept.
    """
    data = np.load(path)
    header = json.loads(str(data["header"]))
    rows, colours = data["rows"], data["colours"]
    features = np.array([kit_features(crop, dark_hues) for crop in load_crops(path)])
    kits, teams, scaled = team_kits(features, rows, header, cfg)
    samples, index = clip_samples(
        header,
        rows,
        colours,
        teams,
        scaled,
        lambda frame: (frame - header["start"]) / fps,
        numbers,
        cfg,
        reader,
    )
    return samples, header, index


def team_kits(features, rows, header, cfg):
    """``(kits, team of each row, scaled features)``; adds ``header["kits"]``."""
    kits = Kits(
        features[rows[:, 5] >= 0.5],
        lean_cap=cfg.kit_lean_cap if cfg is not None else 0.0,
    )
    teams = kits.assign(features)
    scaled = None
    if cfg is not None and cfg.piece_kits:
        # Per-box kit features in the kits' own units, for judging whole pieces.
        scaled = features / kits.scale
        header["kits"] = {
            "centres": kits.centres.tolist(),
            "radius": kits.spread(features, cfg.piece_kit_share),
        }
    return kits, teams, scaled


def clip_samples(
    header,
    rows,
    colours,
    teams,
    scaled,
    time_of,
    numbers=None,
    cfg=None,
    reader=None,
    roster_side=None,
):
    """One clip's ``(samples, index)``; ``time_of(frame)`` is the time on the timeline.

    ``reader`` sets which reads count; its roster holds those of boxes of the team
    ``roster_side`` (``"A"`` or ``"B"``).
    """
    known = ~np.isnan(colours[:, 0])
    height = ExpectedHeight(rows[rows[:, 5] >= 0.5, 1:], tuple(header["size"]))
    ratio = height.ratio(rows[:, 1:])
    keep = {}
    if cfg is not None and (cfg.inner_boxes or cfg.split_inner):
        sure = (rows[:, 5] >= 0.5) & (ratio >= 0.68) & (ratio <= 1.35)
        size = rows[sure, 3:5] - rows[sure, 1:3]
        keep = {
            "aspect": float(np.median(size[:, 0] / size[:, 1])),
            "same": cfg.inner_iou,
            "room": cfg.inner_room,
        }
    shape = keep if cfg is not None and cfg.inner_boxes else {}
    reads = {}
    if numbers:
        raw = json.loads(Path(numbers).read_text(encoding="utf-8"))
        scale = cfg is None or not cfg.vote_raw
        reader = reader or Reader()
        for i, read in raw.items():
            mine = (
                bool(roster_side) and (teams[int(i)] or "").lstrip("~") == roster_side
            )
            reads[int(i)] = reader.read(*read, on_roster_team=mine, scale=scale)
    samples, index = [], {}
    for frame in range(header["start"], header["end"], header["stride"]):
        pick = np.flatnonzero(rows[:, 0] == frame)
        everyone = pick
        pick = pick[whole_players(rows[pick, 1:], ratio[pick], **shape)]
        index[frame] = pick
        boxes = rows[pick, 1:]
        if cfg is not None and cfg.split_inner:
            # Columns 5-6: the box's own corner; 7-10: the best full-height box the
            # detector drew inside it with room for a second player, or NaN.
            boxes = np.column_stack(
                [boxes, boxes[:, :2], inner_boxes(rows, ratio, pick, everyone, keep)]
            )
        teams_here = [teams[i] for i in pick]
        colours_here = [np.sqrt(colours[i]) if known[i] else None for i in pick]
        if keep and cfg.inner_trim:
            # Columns 5-6 keep the detector box's corner: scoring and crops use it.
            keyed = (
                boxes if boxes.shape[1] > 5 else np.column_stack([boxes, boxes[:, :2]])
            )
            boxes, changed = trim_wide(
                keyed, range(len(pick)), keep["aspect"], room=keep["room"] or 1.4
            )
            for k in changed:  # the crop shows both players: no team or colour
                teams_here[k], colours_here[k] = None, None
        samples.append(
            (
                frame,
                time_of(frame),
                boxes,
                teams_here,
                colours_here,
                [reads.get(int(i)) for i in pick],
                *([scaled[pick]] if scaled is not None else []),
            )
        )
    return samples, index


def inner_boxes(rows, ratio, kept, everyone, keep):
    """``[len(kept), 4]``: for each kept box, the highest-scoring dropped full-height
    box inside it that leaves room for a second player (NaN where there is none)."""
    out = np.full((len(kept), 4), np.nan)
    dropped = [j for j in everyone if j not in set(kept) and 0.68 <= ratio[j] <= 1.35]
    for n, k in enumerate(kept):
        wide = rows[k, 1:]
        best = None
        for j in dropped:
            inner = rows[j, 1:]
            if inside_share(inner, wide) < 0.75 or box_iou(inner, wide) >= keep["same"]:
                continue
            if wide[2] - wide[0] < (keep["room"] or 1.4) * (inner[2] - inner[0]):
                continue
            if best is None or inner[4] > rows[best, 5]:
                best = j
        if best is not None:
            out[n] = rows[best, 1:5]
    return out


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
    # ``held`` and ``side`` come from holders.one_holder, which has the last word.
    named = hasattr(p, "held")
    entry = {
        "id": i,
        "team": p.side if named else p.team(),
        "number": p.held if named else getattr(p, "known", None) or p.number(),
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


def reading_settings(cfg, reader):
    """Settings that fit how ``reader`` names: under its two-read rule, no single read
    names a track."""
    return replace(cfg, lone_read=0.0, lone_raw=0.0) if reader.sure else cfg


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
    parser.add_argument("--crops", type=Path, help="one clip")
    parser.add_argument("--fps", type=float)
    parser.add_argument("--numbers", type=Path, help="Output of the numbers step")
    parser.add_argument(
        "--reader",
        type=Path,
        help="Reader config JSON: the naming rule and roster the reads are taken by",
    )
    parser.add_argument(
        "--clips",
        type=Path,
        help="JSON list of {crops, fps, numbers}: several clips of one game, "
        "tracked as one timeline",
    )
    parser.add_argument("--no-join", action="store_true")
    parser.add_argument(
        "--looks",
        action="store_true",
        help="Tell teammates apart by look (needs torch)",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--camera",
        type=Path,
        help="Fitted field camera: its curved outline replaces the drawn polygon",
    )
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
    reader = Reader.load(args.reader) if args.reader else Reader()
    cfg = reading_settings(cfg, reader)
    if reader.roster and not args.clips:
        parser.error("a roster needs --clips, which tells the teams' kits apart")
    if bool(args.clips) == bool(args.crops) or bool(args.crops) != bool(args.fps):
        parser.error("give --crops with --fps for one clip, or --clips")
    if args.clips:
        from training.player_tracks import timeline

        if args.numbers:
            parser.error("--clips names each clip's numbers itself")
        result = timeline.track(
            timeline.read_clips(args.clips),
            cfg,
            args.output,
            join=not args.no_join,
            looks=args.looks,
            dark_hues=args.dark_hues,
            camera=args.camera,
            reader=reader,
        )
        print(json.dumps(result["summary"]))
        return
    samples, header, _ = load_samples(
        args.crops, args.fps, args.numbers, args.dark_hues, cfg, reader
    )
    if args.camera:
        from training.player_tracks.camera import FieldCamera

        header["polygon"] = FieldCamera.load(args.camera).outline().round(1).tolist()
    looks = None
    if args.looks:
        from training.player_tracks.looks import Looks

        data = np.load(args.crops)
        looks = Looks(data["rows"], load_crops(args.crops))
        looks.load(args.crops.with_suffix(".looks.npz"))
    pieces, joins = track_clip(
        samples,
        header["polygon"],
        cfg,
        join=not args.no_join,
        looks=looks,
        kits=header.get("kits"),
    )
    if looks is not None:
        looks.save(args.crops.with_suffix(".looks.npz"))
    from training.player_tracks.holders import one_holder

    result = as_json(one_holder(pieces), joins, header, cfg)
    args.output.write_text(json.dumps(result), encoding="utf-8")
    print(json.dumps(result["summary"]))


if __name__ == "__main__":
    main()
