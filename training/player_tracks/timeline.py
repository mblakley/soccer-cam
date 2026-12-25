"""Track a game's recording clips as one timeline.

The camera cuts its recording into files without a gap in play, so a player should keep
one track across them. Each clip keeps its own crops file; rows are stacked in clip order,
kits are found from the whole game, and times run on from clip to clip by global frame.
Crop images are read from their files as they are needed, never all at once.
"""

import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from training.player_tracks.appearance import kit_features, load_crops
from training.player_tracks.holders import one_holder
from training.player_tracks.long_join import join_pieces, splice_gaps
from training.player_tracks.run import as_json, clip_samples, team_kits
from training.player_tracks.tracking import track_clip

REOPEN = 8000  # crops read before the files are mapped afresh, to let the pages go


def read_clips(path):
    """``[{"crops", "fps", "numbers"}]``; relative paths are taken from the list's folder."""
    base = Path(path).resolve().parent
    out = []
    for clip in json.loads(Path(path).read_text(encoding="utf-8-sig")):
        numbers = clip.get("numbers")
        out.append(
            {
                "crops": base / clip["crops"],
                "fps": float(clip["fps"]),
                "numbers": base / numbers if numbers else None,
            }
        )
    return out


class GameCrops:
    """The crops of several clips, indexed by row of the stacked rows.

    Each file is memory-mapped on first use and all maps are dropped every ``reopen``
    reads, so the memory held stays small however many crops are read.
    """

    def __init__(self, paths, counts, reopen=REOPEN):
        self.paths = list(paths)
        self.bases = np.concatenate([[0], np.cumsum(counts)]).astype(int)
        self.reopen, self.reads, self.maps = reopen, 0, {}

    def __len__(self):
        return int(self.bases[-1])

    def __getitem__(self, i):
        i = int(i)
        if not 0 <= i < len(self):
            raise IndexError(i)
        clip = int(np.searchsorted(self.bases, i, side="right")) - 1
        self.reads += 1
        if self.reads % self.reopen == 0:
            self.maps = {}
        if clip not in self.maps:
            self.maps[clip] = load_crops(self.paths[clip])
        return np.array(self.maps[clip][i - self.bases[clip]])


def load_game_samples(clips, cfg, dark_hues=True, reader=None):
    """``(samples, header, rows, crops)`` of the clips in the order they were recorded."""
    loaded = []
    for clip in clips:
        with np.load(clip["crops"]) as data:
            loaded.append(
                (
                    json.loads(str(data["header"])),
                    data["rows"],
                    data["colours"],
                    clip,
                )
            )
    loaded.sort(key=lambda item: item[0]["offset"])
    for (one, *_), (two, *_) in zip(loaded, loaded[1:], strict=False):
        if two["offset"] <= one["offset"] or two["start"] < one["end"]:
            raise ValueError(f"clips overlap: {one['clip']} and {two['clip']}")
        if two["size"] != one["size"]:
            raise ValueError("clips differ in frame size")
    rows = np.concatenate([r for _, r, _, _ in loaded])
    crops = GameCrops(
        [c["crops"] for *_, c in loaded], [len(r) for _, r, _, _ in loaded]
    )
    features = None
    for i in range(len(crops)):
        one = kit_features(crops[i], dark_hues)
        if features is None:
            features = np.empty((len(crops), len(one)))
        features[i] = one
        if i % 100000 == 0:
            log(f"kit features {i}/{len(crops)}")
    # The drawn outline most clips share; an odd one out keeps its own crops' boxes.
    outlines = Counter(json.dumps(h["polygon"]) for h, *_ in loaded)
    header = {
        "clip": [h["clip"] for h, *_ in loaded],
        "model_sha256": loaded[0][0]["model_sha256"],
        "polygon": json.loads(outlines.most_common(1)[0][0]),
        "size": loaded[0][0]["size"],
    }
    kits, teams, scaled = team_kits(features, rows, header, cfg)
    # Which kit letter is the lighter shirt: median brightness of its confident boxes.
    light = {}
    for name in "AB":
        mine = np.array([t == name for t in teams]) & (rows[:, 5] >= 0.5)
        light[name] = float(np.median(features[mine, 2])) if mine.any() else 0.0
    bright = max(light, key=light.get)
    header["kit"] = {n: "white" if n == bright else "black" for n in "AB"}
    header["kit_brightness"] = light
    roster_side = None
    if reader and reader.roster:
        if reader.roster_kit == "colour":
            vivid = {
                name: float(np.median(features[[t == name for t in teams], 3]))
                for name in "AB"
            }
            roster_side = max(vivid, key=vivid.get)
        else:
            roster_side = next(
                n for n, kit in header["kit"].items() if kit == reader.roster_kit
            )
        log(f"roster held to kit {roster_side}")
    if reader and (reader.sure or roster_side):
        header["reader"] = {"sure": reader.sure, "roster_side": roster_side}
    samples, parts, begin, base = [], [], 0.0, 0
    for n, (own, part, colours, clip) in enumerate(loaded):
        if n:
            before = loaded[n - 1]
            begin += (own["offset"] - before[0]["offset"]) / before[3]["fps"]
        count = len(part)
        here, _ = clip_samples(
            own,
            part,
            colours,
            teams[base : base + count],
            scaled[base : base + count] if scaled is not None else None,
            lambda frame, own=own, fps=clip["fps"], begin=begin: (
                begin + (frame - own["offset"]) / fps
            ),
            clip["numbers"],
            cfg,
            reader,
            roster_side,
        )
        samples += here
        parts.append(
            {
                "clip": own["clip"],
                "crops": str(clip["crops"]),
                "offset": own["offset"],
                "start": own["start"],
                "end": own["end"],
                "stride": own["stride"],
                "fps": clip["fps"],
                "begins_s": round(begin, 3),
                "first_row": base,
                "rows": count,
            }
        )
        base += count
    header["clips"] = parts
    log(f"{len(samples)} frames, {len(rows)} boxes, {len(parts)} clips")
    return samples, header, rows, crops


def log(message):
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


def track(
    clips, cfg, output, join=True, looks=False, dark_hues=True, camera=None, reader=None
):
    samples, header, rows, crops = load_game_samples(clips, cfg, dark_hues, reader)
    if camera:
        from training.player_tracks.camera import FieldCamera

        header["polygon"] = FieldCamera.load(camera).outline().round(1).tolist()
    seen, saved = None, Path(output).with_suffix(".looks.npz")
    if looks:
        from training.player_tracks.looks import Looks

        seen = Looks(rows, crops)
        paths = [Path(p["crops"]) for p in header["clips"]]
        for part, path in zip(header["clips"], paths, strict=True):
            own = path.with_suffix(".looks.npz")
            # A cache older than its crops file belongs to an earlier set of crops.
            if own.exists() and own.stat().st_mtime >= path.stat().st_mtime:
                seen.load(own, offset=part["first_row"])
        if saved.exists() and saved.stat().st_mtime >= max(
            p.stat().st_mtime for p in paths
        ):
            seen.load(saved)
        log(f"{len(seen.cache)} looks already made")

        def prepare(pieces, embed=seen.prepare):
            embed(pieces)
            if seen.cache:  # kept now: joining is the long part that follows
                seen.save(saved)
            log(f"{len(seen.cache)} looks ready for {len(pieces)} pieces")

        seen.prepare = prepare
    pieces, joins = track_clip(
        samples,
        header["polygon"],
        cfg,
        join=join,
        looks=seen,
        kits=header.get("kits"),
        joiner=(join_pieces, splice_gaps),
    )
    if seen is not None and seen.cache:
        seen.save(saved)
    named = one_holder(pieces)
    if reader and reader.roster:
        # A box whose own kit was unclear can still have read a number the team,
        # settled only now for the whole piece, does not have.
        for p in named:
            if (
                p.side == header["reader"]["roster_side"]
                and p.held not in reader.roster
            ):
                p.held = None
    result = as_json(named, joins, header, cfg)
    result |= {"kit": header["kit"], "clips": header["clips"]}
    if "reader" in header:
        result["reader"] = header["reader"]
    Path(output).write_text(json.dumps(result), encoding="utf-8")
    log("done")
    return result
