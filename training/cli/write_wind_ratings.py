"""Write staged wind-rating records beside each game's video (``wind_ratings.jsonl``).

Dry run by default: lists every target and what would be appended. ``--write`` appends through
``game_sidecars.append_wind_rating`` (append-only) and first copies any existing sidecar to
``wind_ratings.jsonl.bak_<stamp>``. A record whose method, version and score already sit in the
sidecar is skipped, so a repeat run adds nothing.

Usage: python -m training.cli.write_wind_ratings STAGED.jsonl [--write]
"""

import argparse
import json
import shutil
import time
from pathlib import Path

from training.data_prep.game_sidecars import (
    WIND_FILE,
    append_wind_rating,
    read_wind_ratings,
)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("staged")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    todo = skipped = 0
    for line in Path(a.staged).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        game_dir, rec = Path(item["dir"]), item["record"]
        have = read_wind_ratings(game_dir)
        if any(
            (r["method"], r["version"], r.get("score"))
            == (rec["method"], rec["version"], rec.get("score"))
            for r in have
        ):
            skipped += 1
            continue
        todo += 1
        score = rec.get("score")
        print(
            f"{'WRITE' if a.write else 'would append'} {item['game_id']:60s} {rec['class']:10s} "
            f"score={score} -> {game_dir / WIND_FILE}"
        )
        if a.write:
            side = game_dir / WIND_FILE
            if side.exists():
                shutil.copy2(side, game_dir / f"{WIND_FILE}.bak_{stamp}")
            append_wind_rating(game_dir, rec, game_id=item["game_id"])
    print(
        f"{todo} to append, {skipped} already present"
        + ("" if a.write else " (dry run)")
    )


if __name__ == "__main__":
    main()
