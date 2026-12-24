"""Save half times and a field outline that an AI read from the pictures, in the game's ``game.json``.

    python -m training.cli.save_ai_review --dir "F:/<team folder>/<game folder>" --answers ANSWERS.json

``ANSWERS.json`` names the game and has ``times``, ``outline`` or both, and says why they can be believed:

    {"game_id": "...", "note": "...", "evidence_frames": {"kickoff": [2040, 2080], ...},
     "times": {"kickoff": 2060, "half_start": 38165, "half_end": 45685, "end": 81485},
     "outline": [[x, y], ... ten points in upright picture coordinates]}

Times are frames of the whole recording. Both are saved with the source ``ai_review``, and the outline as
not verified, so nothing takes them for a person's answer. The note and the evidence frames are kept in
``ai_review``. What a person set is never replaced: if the game has times or an outline from a person, the
whole request is refused. The old ``game.json`` is copied beside itself first.
"""

import argparse
import datetime as dt
import json
import os
import shutil
from pathlib import Path

from training.cli.add_game import write_json
from video_grouper.utils.locking import FileLock

SOURCE = "ai_review"
TIMES = ("kickoff", "half_start", "half_end", "end")
PHASES = ("pre_game", "first_half", "halftime", "second_half", "post_game")
# times a person set, or that came from the whistle
KEEP_TIMES = {"human", "whistle"}
KEEP_OUTLINE = {"human", "human_field_edit"}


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
    return outline


def apply(record: dict, answers: dict, today: str) -> dict:
    """The new record. Refuses to replace anything a person set."""
    if answers.get("game_id") != record["game_id"]:
        raise SystemExit("refused: the answers are for another game")
    if not answers.get("note") or not answers.get("evidence_frames"):
        raise SystemExit("refused: say why the answers can be believed, and from what")
    if not answers.keys() & {"times", "outline"}:
        raise SystemExit("refused: there is nothing to save")
    segments, new = record["segments"], dict(record)
    if "times" in answers:
        sources = {p.get("source") for p in record.get("game_state") or []}
        if sources & KEEP_TIMES:
            raise SystemExit("refused: a person set this game's times")
        new["game_state"] = phases(segments, answers["times"])
    if "outline" in answers:
        if (
            record.get("field_polygon_verified")
            or record.get("field_polygon_source") in KEEP_OUTLINE
        ):
            raise SystemExit("refused: a person checked this game's outline")
        new |= {
            "field_polygon": checked_outline(answers["outline"], segments),
            "field_polygon_source": SOURCE,
            "field_polygon_verified": False,
        }
    new[SOURCE] = {
        "date": today,
        "saved": sorted(answers.keys() & {"times", "outline"}),
        "note": answers["note"],
        "evidence_frames": answers["evidence_frames"],
    }
    return new


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--answers", type=Path, required=True)
    a = ap.parse_args(argv)
    target = Path(os.path.abspath(a.dir)) / "game.json"
    if not target.exists():
        raise SystemExit(f"refused: {target} does not exist")
    answers = json.loads(a.answers.read_text(encoding="utf-8"))
    today = dt.date.today().isoformat()
    with FileLock(str(target), timeout=30):
        record = json.loads(target.read_text(encoding="utf-8"))
        new = apply(record, answers, today)
        backup = target.with_name(f"game.json.bak_{SOURCE}_{today}")
        if backup.exists():
            raise SystemExit(f"refused: {backup} exists; this was done today already")
        shutil.copy2(target, backup)
        write_json(target, new)
    print(json.dumps({"game_id": new["game_id"], "saved": new[SOURCE]["saved"]}))


if __name__ == "__main__":
    main()
