"""Refuse a box-detector tile set that holds any game on any committed hold-out list.

    python -m training.experiments.hare.check_tiles TILES_DIR --registry FILE [--holdouts DIR] [--also ID]

The games come from the tile set's own records: the ``game_id`` of every image in each split's
``_annotations.coco.json`` where the builder wrote one, else the id at the start of its file name
(``<game id>_<frame>_<x>_<y>.jpg``). Every id must be in the game registry, so a name read wrongly
cannot pass. A game also counts as a hit when it shares a date with a held-out game, so a second id
for the same recording cannot slip through.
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
TILE = re.compile(r"(.+)_\d+_\d+_\d+\.(?:jpg|png)")


def registered(path: Path) -> set[str]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    games = data["games"] if isinstance(data, dict) and "games" in data else data
    games = games.values() if isinstance(games, dict) else games
    return {g["game_id"] for g in games}


def game_of(image: dict) -> str:
    name = Path(image["file_name"]).name
    match = TILE.fullmatch(name)
    named = match.group(1) if match else None
    if image.get("game_id") and named and image["game_id"] != named:
        raise ValueError(f"{name}: the record says {image['game_id']}")
    game = image.get("game_id") or named
    if not game:
        raise ValueError(f"no game id for {name}")
    return game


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
    p.add_argument("--registry", type=Path, required=True)
    a = p.parse_args(argv)
    try:
        out = held_out(a.holdouts, a.also)
        known = registered(a.registry)
        splits = sorted(a.tiles.glob("*/_annotations.coco.json"))
        if not splits:
            raise ValueError(f"no split annotations under {a.tiles}")
        hits = []
        for path in splits:
            raw = path.read_bytes()
            images = json.loads(raw)["images"]
            games = Counter(map(game_of, images))
            if not images or set(games) - known:
                raise ValueError(
                    f"{path}: empty, or ids not registered: {set(games) - known}"
                )
            split = path.parent.name
            print(
                f"{split}: {len(images)} images, {len(games)} games, "
                f"annotations sha256 {hashlib.sha256(raw).hexdigest()[:16]}"
            )
            for game, n in sorted(games.items()):
                print(f"  {n:6d}  {game}")
            for game in games:
                same = [o for o in out if o == game or dates(o) & dates(game)]
                if same:
                    hits.append((split, f"{game} ~ {same}"))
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
    print("CLEAN: no held-out game, and no held-out date, in any split")
    return 0


if __name__ == "__main__":
    sys.exit(main())
