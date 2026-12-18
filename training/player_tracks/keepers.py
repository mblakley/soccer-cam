"""Goalkeepers by position: whoever is deepest at an end for most of the time they are seen.

Shirt colour is only used to rule out players in an outfield kit, such as a defender
standing deep while the keeper is missed. Only people near the middle of the pitch's
width are compared, so someone by the corner flag does not count as deepest.

Run: ``python -m training.player_tracks.keepers --tracks T.json --camera C.json --output K.csv``
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from training.player_tracks.camera import FieldCamera


@dataclass(frozen=True)
class KeeperRules:
    samples: int = 24  # a shorter track is too little to judge
    deepest: float = 0.5  # share of its own samples spent as the deepest person
    off_line_m: float = 25.0  # typical distance from the goal line, at most
    behind_m: float = 1.0  # typically further behind the line than this: a bystander
    off_centre_m: float = 15.0  # from the line between the goals
    outside_m: float = 3.0  # behind the goal line by more than this: not playing


def ground(track, camera):
    """Field position of the feet at every sample of a track."""
    boxes = np.asarray(track["boxes"], float)
    return camera.image_to_world(np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]])


def find_keepers(tracks, camera, rules=KeeperRules()):
    """``[{track, end, samples, deepest, off_line_m}]``, ``end`` being left or right."""
    length, middle = camera.length_m, camera.width_m / 2
    places = {t["id"]: ground(t, camera) for t in tracks}
    people = defaultdict(list)
    for t in tracks:
        for frame, (x, y) in zip(t["frames"], places[t["id"]], strict=True):
            on_field = -rules.outside_m < x < length + rules.outside_m
            if on_field and abs(y - middle) < rules.off_centre_m:
                people[frame].append((x, t["id"]))
    deepest = {
        "left": Counter(min(seen)[1] for seen in people.values()),
        "right": Counter(max(seen)[1] for seen in people.values()),
    }
    found = []
    for t in tracks:
        if t["team"] or len(t["frames"]) < rules.samples:
            continue
        x, y = np.median(places[t["id"]], axis=0)
        for end, off_line in (("left", x), ("right", length - x)):
            share = deepest[end][t["id"]] / len(t["frames"])
            if (
                share >= rules.deepest
                and -rules.behind_m <= off_line <= rules.off_line_m
                and abs(y - middle) <= rules.off_centre_m
            ):
                found.append(
                    {
                        "track": t["id"],
                        "end": end,
                        "samples": len(t["frames"]),
                        "deepest": round(share, 2),
                        "off_line_m": round(float(off_line), 1),
                    }
                )
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracks", type=Path, required=True)
    parser.add_argument("--camera", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tracks = json.loads(args.tracks.read_text(encoding="utf-8"))["tracks"]
    rows = find_keepers(tracks, FieldCamera.load(args.camera))
    with open(args.output, "w", encoding="utf-8", newline="") as stream:
        names = ["track", "end", "samples", "deepest", "off_line_m"]
        writer = csv.DictWriter(stream, names)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} goalkeeper tracks")


if __name__ == "__main__":
    main()
