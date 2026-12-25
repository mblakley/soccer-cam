"""What people said about marked spots, kept for judging finders, and Detector B and the players at those moments.

``keep`` turns one answered swipe set into the committed file ``judged_near_feet.json``: the frames, the spots with
whose find each was, and what the person said of it. No pictures. A set in that file is for judging only:
``swipe_answers.py`` leaves it out of what goes into training.

``search`` looks at each of those frames with Detector B and with the product's player search (whole picture and tiles over
the far side), and says of every spot whether the path chooser would charge it for lying far from the players.

Every spot of ``judged_near_feet.json`` began as a find of the reference detector where the hare was unsure or looked
elsewhere (``near_feet.py``). So the file cannot say which finder is right more often in general.

Usage: python -m training.experiments.hare.judged_spots keep --set FOLDER --out training/experiments/hare/judged_near_feet.json
       run_judged_spots.ps1 runs ``search`` as a job.
"""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from training.experiments.hare.common import JUDGED

NEAR_Y = 1000  # where near_feet.py looked: this far down the picture, and on the field
SAME_PX = 30  # its limit for "the same spot"


def verdicts(answer: dict, item: dict) -> dict:
    """``{a or b: ball, spare, not_ball or unclear}``."""
    said, keys = answer["answer"], [k for k in ("a", "b") if k in item]
    if len(keys) == 1:
        if said not in ("ball", "spare", "not_ball", "skip"):
            raise SystemExit(f"refused: unknown answer {said!r} to {item['id']}")
        return {"a": "unclear" if said == "skip" else said}
    if said in ("neither", "skip"):
        return dict.fromkeys(keys, "not_ball" if said == "neither" else "unclear")
    if said not in keys:
        raise SystemExit(f"refused: unknown answer {said!r} to {item['id']}")
    other = "spare" if answer.get("other_is_ball") else "not_ball"
    return {k: "ball" if k == said else other for k in keys}


def keep(a) -> None:
    items = json.loads((a.set / "manifest.json").read_bytes())["items"]
    known = {i["id"]: i for i in items}
    answers = json.loads((a.set / "labels.json").read_bytes())
    if len({r["item"] for r in answers}) != len(answers) or len(answers) != len(items):
        raise SystemExit("refused: not every picture has one answer")
    rows = []
    for r in sorted(answers, key=lambda r: r["item"]):
        i = known[r["item"]]
        if any(r[k] != i[k] for k in ("game_id", "seg", "f")):
            raise SystemExit(f"refused: {r['item']} is about another frame")
        spots = [
            {"xy": i[k]["xy"], "find_of": i[k]["origin"], "score": i[k]["score"]}
            | {"is": v}
            for k, v in verdicts(r, i).items()
        ]
        row = {k: i[k] for k in ("game_id", "seg", "f", "why")}
        rows.append(row | {"spots": spots, "another_ball": bool(r.get("another_ball"))})
    lines = ",\n  ".join(json.dumps(r) for r in rows)
    a.out.write_text(
        f'{{"set": {json.dumps(a.set.name)}, "source": "human", "frames": [\n  {lines}\n]}}\n',
        newline="\n",
    )
    print(Counter(s["is"] for r in rows for s in r["spots"]), len(rows), "frames")


def search(a) -> None:
    from training.data_prep.game_sidecars import seg_offsets  # noqa: PLC0415
    from training.experiments.hare import run_version  # noqa: PLC0415
    from training.experiments.hare.common import sha256_bytes  # noqa: PLC0415
    from training.experiments.hare.field_score import (  # noqa: PLC0415
        edge_px,
        staged_frames,
    )
    from training.experiments.hare.lost_ball import charged  # noqa: PLC0415
    from video_grouper.inference.ball_detector import (  # noqa: PLC0415
        DetectorConfig,
        DetectorFrame,
        create_session,
    )
    from video_grouper.inference.detr_detector import DetrBoxDetector  # noqa: PLC0415
    from video_grouper.inference.experiment_framer import (  # noqa: PLC0415
        TrackConfig,
        infield_player_feet,
    )
    from video_grouper.inference.person_tiles import (  # noqa: PLC0415
        TiledPersonDetector,
    )

    version = run_version.capture(a)
    # the values of clip_framer.solve_clip_framer that decide the charge
    chooser = TrackConfig(
        angular_link=True,
        great_circle=True,
        play_zone_cost=2.5,
        play_lonely_deg=12.0,
        play_center_deg=30.0,
        play_zone_kth=4,
        play_zone_scale_by_field=True,
    )
    sessions = []
    for path, want in (
        (a.b_model, a.b_sha256),
        (a.person_model, a.person_sha256),
    ):
        if sha256_bytes(path.read_bytes()) != want.lower():
            raise SystemExit(f"refused: {path} is another model")
        sessions.append(create_session(path, use_gpu=True))
        if sessions[-1].get_providers()[0] != "CUDAExecutionProvider":
            raise SystemExit(f"refused: {path} did not open on the graphics chip")
    frames = json.loads(JUDGED.read_bytes())["frames"]
    games = {}
    for folder in a.game_dir:
        game = json.loads((folder / "game.json").read_bytes())
        games[game["game_id"]] = folder, game
    if missing := {r["game_id"] for r in frames} - games.keys():
        raise SystemExit(f"refused: no --game-dir for {sorted(missing)}")
    out = []
    for gid in sorted({r["game_id"] for r in frames}):
        folder, game = games[gid]
        offsets = seg_offsets(game["segments"])
        todo = {offsets[r["seg"]] + r["f"]: r for r in frames if r["game_id"] == gid}
        outline = np.asarray(game["field_polygon"], np.float32)
        rotation = int(game.get("video_rotation") or 0)
        done = 0
        for g, img in staged_frames(folder, game["segments"], todo, rotation, a.stage):
            h, w = img.shape[:2]
            detector = DetrBoxDetector(
                sessions[0], DetectorConfig(outline, w, h, video_rotation=rotation)
            )
            finds = [list(f[:3]) for f in detector.detect(DetectorFrame(img, g, 0.0))]
            finds.sort(key=lambda f: -f[2])
            boxes = TiledPersonDetector(sessions[1], outline, w, h).detect(img)
            scaled = np.asarray(boxes, float).reshape(-1, 4) / [w, h, w, h]
            near = [f for f in finds if f[1] >= NEAR_Y and edge_px(outline, f) >= 0]

            def charge(xy, boxes=boxes, size=(w, h), outline=outline):
                return charged(xy, boxes, size, outline, chooser)

            row = todo[g]
            spots = [s | {"charged": charge(s["xy"])} for s in row["spots"]]
            for s in spots:
                s["b_rank"] = next(
                    (
                        n
                        for n, f in enumerate(finds, 1)
                        if math.dist(f[:2], s["xy"]) <= SAME_PX
                    ),
                    None,
                )
            out.append(
                row
                | {
                    "spots": spots,
                    "players_on_the_field": len(
                        infield_player_feet([scaled], w, h, outline)[0]
                    ),
                    "b_best": finds[0] if finds else None,
                    "b_best_near": near[0] if near else None,
                    "b_best_charged": charge(finds[0][:2]) if finds else None,
                }
            )
            done += 1
        if done != len(todo):
            raise SystemExit(f"refused: {len(todo) - done} frames of {gid} not read")
        run_version.progress(f"{gid}: {done} frames")
    if a.require_clean:
        run_version.check_unchanged(version)
    report = {"version": version, "summary": summary(out), "frames": out}
    a.out.write_text(json.dumps(report, allow_nan=False))
    print(json.dumps(report["summary"], indent=1))


def summary(rows: list[dict]) -> dict:
    """How often each finder's best find was the ball, and what the charge hits."""

    def on(find, row) -> str:
        if find is None:
            return "none"
        near = [s["is"] for s in row["spots"] if math.dist(find[:2], s["xy"]) <= SAME_PX]  # fmt: skip
        return "ball" if "ball" in near else near[0] if near else "elsewhere"

    known = [r for r in rows if any(s["is"] == "ball" for s in r["spots"])]
    other = [r for r in rows if r not in known]
    hit = {
        kind: Counter(
            "charged" if s["charged"] else "not charged"
            for r in rows
            for s in r["spots"]
            if s["is"] == kind
        )
        for kind in ("ball", "not_ball")
    }
    return {
        "frames": len(rows),
        "frames_with_the_ball": len(known),
        "detector_b_best_there": Counter(on(r["b_best"], r) for r in known),
        "detector_b_best_near_there": Counter(on(r["b_best_near"], r) for r in known),
        "detector_b_best_where_the_spots_are_no_ball": Counter(
            on(r["b_best"], r) for r in other
        ),
        "spots": hit,
        "frames_with_twelve_players": sum(
            r["players_on_the_field"] >= 12 for r in rows
        ),  # fmt: skip
        "median_players": float(np.median([r["players_on_the_field"] for r in rows])),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="what", required=True)
    k = sub.add_parser("keep")
    k.add_argument("--set", type=Path, required=True)
    k.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("search")
    s.add_argument("--game-dir", type=Path, nargs="+", required=True)
    s.add_argument("--b-model", type=Path, required=True)
    s.add_argument("--b-sha256", required=True)
    s.add_argument("--person-model", type=Path, required=True)
    s.add_argument("--person-sha256", required=True)
    s.add_argument("--stage", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--require-clean", action="store_true")
    a = ap.parse_args(argv)
    if a.what == "search" and a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    {"keep": keep, "search": search}[a.what](a)


if __name__ == "__main__":
    main()
