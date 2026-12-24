"""Compare tracks made clip by clip with tracks made over the game as one timeline.

usage: python -m training.player_tracks.game_compare --folders NEWEST OLDER \\
           --whole game-tracks.json --game-json game.json --output out.json

Both sides are measured the same way: the scorecard's named share of team track time
(``evaluate.numbers_and_pieces``), track pieces per numbered player over the game, players
of each team seen at once, and how long one number is on two tracks at once.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

STRIDE = 4  # as the scorecard counts a sample


def clip_tracks(folders, game):
    """Each clip's ``(tracks, fps)``, kit letters turned into colours."""
    out = {}
    for seg, segment in enumerate(game["segments"]):
        tag = f"seg{seg:02d}"
        for folder in folders:
            path = folder / f"{tag}-tracks.json"
            done = folder / "stats" / tag / "done.json"
            if path.exists() and done.exists():
                kit = json.loads(done.read_text(encoding="utf-8"))["kit"]
                tracks = json.loads(path.read_text(encoding="utf-8"))["tracks"]
                for t in tracks:
                    t["team"] = kit.get(t["team"])
                out[tag] = tracks, segment["fps"]
                break
    return out


def measure(groups, fps=19.48):
    """``groups``: lists of tracks whose ids are only unique within their list."""
    total = named = 0.0
    pieces = Counter()
    seen = defaultdict(Counter)  # team -> frame -> boxes
    worn = Counter()  # (team, number, frame) -> tracks carrying it
    for tracks in groups:
        for t in tracks:
            team, number = t.get("team"), t.get("number")
            if not team:
                continue
            seconds = len(t["frames"]) * STRIDE / fps
            total += seconds
            seen[team].update(t["frames"])
            if number:
                named += seconds
                pieces[team, number] += 1
                worn.update((team, number, f) for f in t["frames"])
    frames = sorted(set().union(*seen.values()))
    on_field = {}
    for team, count in seen.items():
        here = np.array([count.get(f, 0) for f in frames])
        on_field[team] = {
            "median": float(np.median(here)),
            "share_over_11": round(float(np.mean(here > 11)), 4),
        }
    twice = Counter()
    for (team, number, _), n in worn.items():
        if n > 1:
            twice[team, number] += 1
    counts = sorted(pieces.values())
    return {
        "tracks": sum(len(t) for t in groups),
        "minutes_tracked": round(total / 60, 1),
        "named_share": round(named / total, 3) if total else None,
        "numbered_players": len(pieces),
        "pieces_per_numbered_player": {
            "mean": round(float(np.mean(counts)), 2),
            "median": float(np.median(counts)),
        }
        if counts
        else None,
        "on_field": on_field,
        "same_number_at_once": {
            "players": len(twice),
            "frames": sum(twice.values()),
            "share_of_frames_with_any": round(
                len({f for (_, _, f), n in worn.items() if n > 1})
                / max(len(frames), 1),
                4,
            ),
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--folders", type=Path, nargs="+", required=True)
    parser.add_argument("--whole", type=Path, required=True)
    parser.add_argument("--game-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    game = json.loads(args.game_json.read_text(encoding="utf-8-sig"))
    clips = clip_tracks(args.folders, game)
    whole = json.loads(args.whole.read_text(encoding="utf-8"))
    for t in whole["tracks"]:
        t["team"] = whole["kit"].get(t["team"])
    result = {
        "clips_compared": sorted(clips),
        "per_clip": measure([tracks for tracks, _ in clips.values()]),
        "whole_game": measure([whole["tracks"]]),
    }
    args.output.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
