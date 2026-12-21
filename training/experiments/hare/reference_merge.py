"""Training positions for one game from a second reference model's stored detections, merged
with the positions already kept for it.

The detections are ``{"seg", "f", "x", "y", "conf"}`` lines on every few frames. They pass the same
rule as ``reference_labels.keep`` (confident, linked to the frames around it, moving). A kept one
is dropped when an existing find near in time puts the ball somewhere else. ``--holdout`` is
required: a held game is refused, and no find on or beside a held frame is written.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from training.data_prep.game_sidecars import held_global_frames
from training.data_prep.holdout_args import add_holdout_args
from training.experiments.hare.common import (
    load_hare_holdout,
    near_held,
    refuse_role,
    sha256_bytes,
    unheld,
)
from training.experiments.hare.reference_labels import keep

RULE = SimpleNamespace(
    score=0.6,
    link_score=0.3,
    max_gap=12,
    max_speed=30,
    min_speed=1.0,
    spacing=20,
    cap=10**9,
)


def load_detections(path: Path, offsets: dict, size) -> dict:
    """``{t: [[x, y, conf], ..]}`` with x, y as fractions of the frame."""
    w, h = size
    frames: dict[int, list] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            o = json.loads(line)
            if "seg" not in o or o["seg"] not in offsets:
                continue
            t = offsets[o["seg"]] + int(o["f"])
            frames.setdefault(t, []).append([o["x"] / w, o["y"] / h, o["conf"]])
    return frames


def merge(existing: list, new: list, cap: int, near: int = 8, apart: float = 60.0):
    """``existing`` finds all stay; up to ``cap`` of ``new`` are added, evenly through the game.
    A new find within ``near`` frames of an existing one adds nothing when they agree and is
    wrong or uncertain when they do not, so either way it is left out."""
    times = np.array([e[0] for e in existing])
    fresh = [n for n in new if not len(times) or np.abs(times - n[0]).min() > near]
    conflicts = sum(
        any(
            abs(e[0] - n[0]) <= near and np.hypot(e[1] - n[1], e[2] - n[2]) > apart
            for e in existing
        )
        for n in new
    )
    if len(fresh) > cap:
        fresh = [fresh[i] for i in np.linspace(0, len(fresh) - 1, cap).astype(int)]
    return sorted(existing + fresh), len(fresh), conflicts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--games", required=True, help='JSON [{"game_id", "game_dir"}]')
    ap.add_argument("--detections", required=True, help="file name beside game.json")
    ap.add_argument(
        "--existing", required=True, help="folder of hare_reference/1 files"
    )
    ap.add_argument("--out", required=True, help="folder for the merged files")
    ap.add_argument("--cap", type=int, default=500, help="new positions per game")
    add_holdout_args(ap)
    a = ap.parse_args(argv)
    holdout = load_hare_holdout(a)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for g in json.loads(Path(a.games).read_bytes()):
        gid, gdir = g["game_id"], Path(g["game_dir"])
        refuse_role(gid, "train", holdout.games)
        gj_bytes = (gdir / "game.json").read_bytes()
        gj = json.loads(gj_bytes)
        sizes = {(int(s["w"]), int(s["h"])) for s in gj["segments"]}
        if len(sizes) != 1:
            print(f"{gid}: left out (segments differ in size)", flush=True)
            continue
        size = sizes.pop()
        old_path = Path(a.existing) / f"{gid}.reference.json"
        old = []
        if old_path.exists():
            doc = json.loads(old_path.read_bytes())
            if doc["game_json_sha256"] != sha256_bytes(gj_bytes):
                raise SystemExit(f"refused: {gid} game.json changed since the finds")
            old = doc["finds"]
        offs = {s["seg"]: int(s["global_offset"]) for s in gj["segments"]}
        det = gdir / a.detections
        held = held_global_frames(holdout, gid, gj["segments"])
        new = []
        if det.exists():
            new = keep(unheld(load_detections(det, offs, size), held), size, RULE)
        old = [f for f in old if not near_held(held, f[0])]
        finds, added, conflicts = merge(old, new, a.cap)
        if not finds:
            continue
        (out / f"{gid}.reference.json").write_text(
            json.dumps(
                {
                    "schema": "hare_reference/1",
                    "game": gid,
                    "game_json_sha256": sha256_bytes(gj_bytes),
                    "holdout": holdout.record(),
                    "finds": finds,
                }
            )
        )
        print(
            f"{gid}: {len(old)} existing, {len(new)} passed the rule, {added} added, "
            f"{conflicts} disagreed",
            flush=True,
        )


if __name__ == "__main__":
    main()
