"""Save half times and a field outline that an AI read from the pictures, in the game's ``game.json``.

    python -m training.cli.save_ai_review --dir "F:/<team folder>/<game folder>" --answers ANSWERS.json

``ANSWERS.json`` names the game and has ``times``, ``outline`` or both, and says why they can be believed:

    {"game_id": "...", "note": "...", "evidence_frames": {"kickoff": [2040, 2080], ...},
     "times": {"kickoff": 2060, "half_start": 38165, "half_end": 45685, "end": 81485},
     "outline": [[x, y], ... ten points in upright picture coordinates: the near side from left to right,
                 then the far side from right to left]}

Times are frames of the whole recording. Both are saved with the source ``ai_review``, and the outline as
not verified, so nothing takes them for a person's answer. The note and the evidence frames of each are
kept in ``ai_review``. Only a missing answer, an unchecked outline given with a new game and an earlier
``ai_review`` are replaced; with anything else in place the whole request is refused. The old ``game.json``
is copied beside itself first.
"""

import argparse
import datetime as dt
import json
import os
import shutil
from pathlib import Path

from training.cli.add_game import write_json
from training.data_prep import game_use
from video_grouper.utils.locking import FileLock

SOURCE = "ai_review"
TIMES = ("kickoff", "half_start", "half_end", "end")
PHASES = ("pre_game", "first_half", "halftime", "second_half", "post_game")
# everything else may be a person's: older outlines do not all say so
REPLACEABLE_OUTLINES = {"given_unverified", SOURCE}


def place(segments: list[dict], frame: int) -> list:
    """``[segment, frame in it]`` of a frame of the whole recording."""
    inside = [s for s in segments if int(s["global_offset"]) <= frame]
    last = max(inside, key=lambda s: int(s["global_offset"]))
    return [last["seg"], frame - int(last["global_offset"])]


def phases(segments: list[dict], times: dict) -> list[dict]:
    total = sum(int(s["frames"]) for s in segments)
    if set(times) != set(TIMES) or any(type(times[k]) is not int for k in TIMES):
        raise SystemExit(f"refused: times must be whole frames for {', '.join(TIMES)}")
    edges = [0, *(times[k] for k in TIMES), total - 1]
    if any(b <= a for a, b in zip(edges, edges[1:], strict=False)):
        raise SystemExit("refused: the times are not in order inside the recording")
    return [
        {
            "phase": name,
            "start": place(segments, a),
            "end": place(segments, b),
            "source": SOURCE,
        }
        for name, a, b in zip(PHASES, edges, edges[1:], strict=False)
    ]


def checked_outline(points, segments: list[dict]) -> list[list[float]]:
    try:
        outline = [[round(float(x), 1), round(float(y), 1)] for x, y in points]
    except (TypeError, ValueError):
        outline = []
    if len(outline) != 10:
        raise SystemExit("refused: the outline is not a list of ten [x, y] points")
    width, height = segments[0]["w"], segments[0]["h"]
    if any(not (0 <= x <= width and 0 <= y <= height) for x, y in outline):
        raise SystemExit("refused: the field outline leaves the picture")
    near, far = outline[:5], outline[5:]
    if (
        near != sorted(near)
        or far != sorted(far, reverse=True)
        or sum(y for _, y in near) <= sum(y for _, y in far)
    ):
        raise SystemExit(
            "refused: the outline must have the near side from left to right, then the "
            "far side from right to left"
        )
    return outline


def apply(record: dict, answers: dict, today: str) -> dict:
    """The new record. Refuses to replace anything that may be a person's."""
    if answers.get("game_id") != record["game_id"]:
        raise SystemExit("refused: the answers are for another game")
    if not answers.get("note") or not answers.get("evidence_frames"):
        raise SystemExit("refused: say why the answers can be believed, and from what")
    if not answers.keys() & {"times", "outline"}:
        raise SystemExit("refused: there is nothing to save")
    segments, new = record["segments"], dict(record)
    basis = {
        "date": today,
        "note": answers["note"],
        "evidence_frames": answers["evidence_frames"],
    }
    reviews = dict(record.get(SOURCE) or {})
    if "times" in answers:
        found = {p.get("source") for p in record.get("game_state") or []}
        if found - {SOURCE}:
            raise SystemExit(f"refused: the game has times from {found}")
        new["game_state"] = phases(segments, answers["times"])
        reviews["times"] = basis
    if "outline" in answers:
        source = record.get("field_polygon_source")
        if record.get("field_polygon") and (
            source not in REPLACEABLE_OUTLINES
            or record.get("field_polygon_verified") is not False
        ):
            raise SystemExit(f"refused: the game has an outline from {source}")
        new |= {
            "field_polygon": checked_outline(answers["outline"], segments),
            "field_polygon_source": SOURCE,
            "field_polygon_verified": False,
        }
        new.pop("field_polygon_mean_score", None)  # it was the old outline's
        reviews["outline"] = basis
    new[SOURCE] = reviews
    return new


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--answers", type=Path, required=True)
    a = ap.parse_args(argv)
    target = Path(os.path.abspath(a.dir)) / "game.json"
    if not target.exists():
        raise SystemExit(f"refused: {target} does not exist")
    game_use.require(target)
    answers = json.loads(a.answers.read_text(encoding="utf-8"))
    now = dt.datetime.now()
    with FileLock(str(target), timeout=30):
        record = json.loads(target.read_text(encoding="utf-8"))
        new = apply(record, answers, now.date().isoformat())
        backup = target.with_name(f"game.json.bak_{SOURCE}_{now:%Y%m%d-%H%M%S-%f}")
        shutil.copy2(target, backup)
        write_json(target, new)
    print(
        json.dumps(
            {
                "game_id": new["game_id"],
                "saved": sorted(answers.keys() & {"times", "outline"}),
            }
        )
    )


if __name__ == "__main__":
    main()
