"""Moments of a game drawn by a fixed rule, for a scoreboard that says how often the ball is really lost.

The marks we have were set where following was hard and cover about 2% of the play. They overstate how often a path is wrong,
and nothing says by how much, so they cannot be weighted back. A sample drawn by a rule that knows nothing of marks, finds and
paths gives the honest rate. With 100 moments of a game and 90% right the 95% interval is about 83 to 95%; with 300, 86 to 93%.

``--count`` frames of each game, uniform over its two halves (``game_state``), at least ``APART_S`` apart: frames are drawn one
after another, and one too near an earlier one is thrown away. The seed is ``SEED`` with the game's id, so a game's moments do
not depend on the other games. Only ``game.json`` is read. The list also holds the frame's segment and place in it. No picture
is made and nothing is judged here.

Usage: python -m training.experiments.hare.random_moments --games DIR [DIR ...] --out random_moments.json
"""

import argparse
import hashlib
import json
import random
from pathlib import Path

from training.data_prep.game_sidecars import active_play_ranges, seg_offsets

SEED = 20261226
APART_S = 10.0
COUNT = 100


def draw(ranges, fps: float, count: int, seed: str) -> list[int]:
    """``count`` frames of the half-open ``ranges``, in order."""
    rng = random.Random(seed)
    sizes = [b - a for a, b in ranges]
    kept: list[int] = []
    for _ in range(1000 * count):
        k = rng.randrange(sum(sizes))
        for (a, _b), size in zip(ranges, sizes, strict=True):
            if k < size:
                break
            k -= size
        if all(abs(a + k - t) >= APART_S * fps for t in kept):
            kept.append(a + k)
        if len(kept) == count:
            return sorted(kept)
    raise SystemExit(f"refused: no room for {count} moments {APART_S:g} s apart")


def moments(game: dict, count: int = COUNT) -> dict:
    offsets, segments = seg_offsets(game["segments"]), game["segments"]
    ranges = active_play_ranges(segments, game.get("game_state"))
    if not ranges or len(ranges) != 2:
        raise SystemExit(f"refused: {game['game_id']} has no two halves")
    frames = sum(int(s["frames"]) for s in segments)
    fps = frames / sum(int(s["frames"]) / float(s["fps"]) for s in segments)
    drawn = draw(ranges, fps, count, f"{SEED} {game['game_id']}")
    rows = []
    for t in drawn:
        seg = max((s for s in segments if offsets[s["seg"]] <= t), key=lambda s: offsets[s["seg"]])  # fmt: skip
        rows.append([t, seg["seg"], t - offsets[seg["seg"]]])
    return {"play": [list(r) for r in ranges], "fps": round(fps, 4), "moments": rows}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--games", type=Path, nargs="+", required=True, help="folders with a game.json")  # fmt: skip
    ap.add_argument("--count", type=int, default=COUNT)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    games = {}
    for folder in a.games:
        game = json.loads((folder / "game.json").read_bytes())
        games[game["game_id"]] = moments(game, a.count)
    text = json.dumps(games, sort_keys=True, separators=(",", ":"))
    doc = {"schema": "hare_random_moments/1", "seed": SEED, "apart_s": APART_S, "count": a.count}  # fmt: skip
    doc |= {"games_sha256": hashlib.sha256(text.encode()).hexdigest(), "games": games}
    a.out.write_text(json.dumps(doc) + "\n", newline="\n")
    print(f"{sum(len(g['moments']) for g in games.values())} moments of {len(games)} games, sha256 {doc['games_sha256']}")  # fmt: skip


if __name__ == "__main__":
    main()
