"""Refuse a box-detector tile set that holds any game on any committed hold-out list.

    python -m training.experiments.hare.check_tiles TILES_DIR [--holdouts DIR] [--also GAME_ID]

The games come from the tile set's own records: the ``game_id`` of every image in each split's
``_annotations.coco.json``, and, separately, each image's file name. A game also counts as a hit when
it shares a date with a held-out game, so a second id for the same recording cannot slip through.
``--also`` adds one id to the held-out list, to show that the check does fail on a game that is there.
Exit 0 = clean, 1 = a hit, 2 = the records cannot be read as expected.
"""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

HOLDOUTS = Path(__file__).resolve().parents[2] / "holdouts"
DATE = re.compile(r"\d{4}[._]\d{2}[._]\d{2}")


def dates(text: str) -> set[str]:
    return {d.replace("_", ".") for d in DATE.findall(text)}


def held_out(folder: Path, also: str | None) -> dict[str, list[str]]:
    games: dict[str, list[str]] = {}
    files = sorted(folder.glob("*.json"))
    if not files:
        raise ValueError(f"no hold-out files in {folder}")
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        for game in data["games"] + data.get("unregistered", []):
            games.setdefault(game, []).append(path.name)
    if also:
        games.setdefault(also, []).append("--also")
    return games


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tiles", type=Path)
    p.add_argument("--holdouts", type=Path, default=HOLDOUTS)
    p.add_argument("--also")
    a = p.parse_args(argv)
    try:
        out = held_out(a.holdouts, a.also)
        splits = sorted(a.tiles.glob("*/_annotations.coco.json"))
        if not splits:
            raise ValueError(f"no split annotations under {a.tiles}")
        hits = []
        for path in splits:
            raw = path.read_bytes()
            images = json.loads(raw)["images"]
            games = Counter(im["game_id"] for im in images)
            split = path.parent.name
            print(
                f"{split}: {len(images)} images, {len(games)} games, "
                f"annotations sha256 {hashlib.sha256(raw).hexdigest()[:16]}"
            )
            for game, n in sorted(games.items()):
                print(f"  {n:6d}  {game}")
            for im in images:
                name = Path(im["file_name"]).name
                named = [g for g in out if g in name]
                if named or dates(name) & set().union(*map(dates, out)):
                    hits.append((split, "file name", named[0] if named else name))
            for game in games:
                same = [o for o in out if o == game or dates(o) & dates(game)]
                if same:
                    hits.append((split, "game_id", f"{game} ~ {same}"))
    except (OSError, ValueError, KeyError) as e:
        print(f"CANNOT CHECK: {e!r}")
        return 2
    print(f"held-out list: {len(out)} games from {a.holdouts}")
    for game, source in sorted(out.items()):
        print(f"  {game}  ({', '.join(source)})")
    if hits:
        print(f"HIT: {len(hits)} record(s)")
        for hit, n in Counter(hits).most_common(40):
            print(f"  {n:6d}  {hit}")
        return 1
    print("CLEAN: no held-out game, and no held-out date, in any image record or name")
    return 0


if __name__ == "__main__":
    sys.exit(main())
