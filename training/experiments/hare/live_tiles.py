"""What a hare that followed live costs in hours, as rows beside those of the count (``two_stage_finds.py --passes``).

``clip_finds.py --watch --whole-from`` ran at every frame and wrote what it did: how many crops it searched and at which looks the
second finder answered. The chosen path's receipt says how often the path was chosen, and what was asked and followed after the game.
From these and the laptop's measured seconds (``two_stage_finds.py``) come the hours for 90 minutes:

- film, players, path and Detector B's tiles as in ``all_hours``; a path chosen at every 4th frame takes twice the time of one at every 8th;
- every frame decoded for the hare, and every crop. One window alone is no batch, so its crops are charged as single ones
  (``CROP_ALONE``, measured on an RTX 4070 only): ``hours_every_frame_most`` and ``hours_every_8``, the column the verdict and the
  scoreboard read. ``hours_every_frame_least`` has them at the speed of a batch. Crops around a place go in batches in both;
- a follower's crops go in batches, and its frames are decoded once more.

``--watched`` also writes what the live hare did (its looks, best candidate, crops) beside the counted ways' ``watched.json``, for
``two_stage_finds.py --called``. A window's crops count there ``CROP_ALONE`` times, as in the hours.

Usage: python -m training.experiments.hare.live_tiles --way WAY=FINDS[,FINDS] [--way ...] --paths OUT_DIRS --field FIELD.json
       --hare-margin 200 [--counted tiles-all.csv] --out FILE
       [--watched FILE [--counted-watched watched.json]]
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from training.experiments.hare import two_stage_finds as two

LOOKS = 13_500  # every 8th frame of 90 minutes


def row(way: str, docs: list[dict], receipt: dict, tiles: int, crops: int) -> dict:
    """``docs``: the finds files of the halves; ``tiles`` and ``crops``: a look over the whole field."""
    if any(d["candidates"] is None or d["whole_field_share"] and not d["whole"] for d in docs):  # fmt: skip
        raise SystemExit(f"refused: {way} did not leave the whole field to a second finder")  # fmt: skip
    frames = sum(d["looks"] for d in docs)
    looks, every = frames / 8, receipt["every"]
    a_frame = sum(d["crops_per_look"] * d["looks"] for d in docs) / frames
    asked, mend = receipt.get("asked") or {}, receipt.get("followed") or {}
    seen = sum(len(d["whole"]) for d in docs) + len(asked)
    chosen = two.choosings(way, receipt) * 8 / every
    players = receipt["players_every"] * every / 8
    after = mend.get("looks", 0) / looks
    rest = (
        8 * two.FILM_S
        + chosen * two.PATH_S
        + two.PLAYERS_S / players
        + tiles * seen / looks * two.TILE_S
        + len(asked) / looks * two.ASKED_S
        + after * two.AGAIN_S
        + mend.get("crops", 0) / looks * two.CROP_S
    )
    one_by_one = all(d["window_px"] for d in docs)
    batch = two.USED_S + a_frame * two.CROP_S
    alone = two.USED_S + a_frame * two.CROP_S * (two.CROP_ALONE if one_by_one else 1)
    least, most = (round(LOOKS * (rest + 8 * s) / 3600, 1) for s in (batch, alone))
    why: dict[str, int] = {}
    for d in docs:
        for reason, n in d["asked_by"].items():
            why[reason] = why.get(reason, 0) + n
    for v in asked.values():
        why[v["why"]] = why.get(v["why"], 0) + 1
    return {
        "way": way,
        "looks": round(looks),
        "tiles_mean": round(tiles * seen / looks, 3),
        "hare_share": round(8 * a_frame / crops, 4),
        "b_passes_per_1000_looks": round(1000 * seen / looks, 1),
        "b_passes_in_90_minutes": round(LOOKS * seen / looks),
        "asked_by": " ".join(
            f"{k.replace(' ', '-')}:{n}" for k, n in sorted(why.items())
        ),  # fmt: skip
        "crops_a_frame": round(a_frame, 2),
        "choosings": receipt["choosings"],
        "players_every": players,
        "asked_later": round(len(asked) / looks, 6),
        "followers": mend.get("followers", 0),
        "hours_every_8": most,
        "hours_every_frame_least": least,
        "hours_every_frame_most": most,
        "hare_ms_a_frame_least": round(1000 * batch, 1),
        "hare_ms_a_frame_most": round(1000 * alone, 1),
    }


def did(docs: list[dict]) -> dict:
    """What the live hare did, in the form of ``two_stage_finds.run_watch``."""
    out: dict = {"whole": [], "best": {}, "searched": {}, "crops": 0}
    for d in docs:
        out["whole"] += d["whole"]
        out["best"] |= d["best"]
        out["searched"] |= d["searched"]
        out["crops"] += d["crops_per_look"] * d["looks"] * (two.CROP_ALONE if d["window_px"] else 1)  # fmt: skip
    return out


def main(argv=None):
    from training.experiments.hare.field_score import crops_of  # noqa: PLC0415
    from training.experiments.hare.watch import CROP  # noqa: PLC0415

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--way", action="append", required=True, metavar="WAY=FINDS[,FINDS]")  # fmt: skip
    ap.add_argument("--paths", type=Path, required=True)
    ap.add_argument("--field", type=Path, required=True)
    ap.add_argument("--size", type=int, nargs=2, default=(7680, 2160))
    ap.add_argument("--hare-margin", type=float, default=100)
    ap.add_argument("--counted", type=Path)
    ap.add_argument("--watched", type=Path)
    ap.add_argument("--counted-watched", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    polygon = json.loads(a.field.read_bytes())["polygon"]
    crops = len(crops_of(a.size, CROP, np.asarray(polygon, np.float32), a.hare_margin))
    tiles = len(two.Grid(two.field_band_rect(polygon, *a.size)))
    rows = []
    if a.counted:
        with a.counted.open(newline="") as f:
            rows = [r for r in csv.DictReader(f) if (a.paths / r["way"]).exists()]
    watched = json.loads(a.counted_watched.read_bytes()) if a.counted_watched else {}
    watched = {w: d for w, d in watched.items() if (a.paths / w).exists()}
    for text in a.way:
        way, _, files = text.partition("=")
        docs = [json.loads(Path(p).read_bytes()) for p in files.split(",")]
        receipt = json.loads((a.paths / way / "cpu-receipt.json").read_bytes())
        rows.append(row(way, docs, receipt, tiles, crops))
        if way not in two.BASE:  # what is asked after the game stands in the receipt
            watched[way] = did(docs)
    names = list(dict.fromkeys(k for r in rows for k in r))
    with a.out.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=names, restval="")
        out.writeheader()
        out.writerows(rows)
    if a.watched:
        a.watched.write_text(json.dumps(watched))
    for r in rows:
        if "crops_a_frame" in r:
            print(f"{r['way']}: {r['crops_a_frame']} crops a frame, {r['b_passes_in_90_minutes']} looks of the second finder in 90 minutes ({r['asked_by']}), {r['hours_every_frame_least']} to {r['hours_every_frame_most']} h")  # fmt: skip


if __name__ == "__main__":
    main()
