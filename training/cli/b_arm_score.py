"""Score ball detectors on short windows around human-set rows: EXP-HYB-07's development read.

``frames`` lists the detected frames: every ``--stride``-th global frame within ``--half-s`` seconds
of each target row (the human-set ball rows of one game outside ``--exclude``, plus any extra rows
such as confirmed in-air rows), on each target's own grid, so every target frame is detected.
Each detector then runs ``b_person_rows --frames --person-tiles`` on that list, with the same
person model (``--frames`` comes with the label-frame rows change, ``feat/label-frame-rows``). The
game comes from ``game.json``; only the declared development games (Fairport 05.30 and 05.28) are scored.

``score`` reads each detector's rows. Per target, on its own window, it runs the framer's
unchanged path:
- stored rows to candidates;
- fixed responses removed (the framer's step, but it only marks a spot seen for over 60 s, so on a
  window of a few seconds it removes nothing: false rows and the track include fixed responses the
  framer would drop on a whole half, alike for every detector);
- B rows routed;
- feet from the person boxes;
- ``track_ball`` and ``ball_series`` with ``TrackConfig()`` defaults.
It then reads, at the target frame:

- ``det``: a candidate within the match radius max(40 px, 3 x expected diameter) of the row;
- ``trk``: the track's ball within that radius;
- ``false_rows``: candidates scoring at least 0.2 outside the radius;
- ``top_is_ball``: the best-scoring candidate is within the radius.

These are reported per detector for all rows, far (expected diameter under 14 px), near, the extra
rows, and the rows in ``--subset`` (for example the rows whose frame the detector trained on).
A detector's rows may come in chunks (``name=a.json+b.json``), merged after checking they share
everything but their frames. Every detector must cover every window frame, and all detectors must share the game file, outline,
person model and person boxes, or the score stops.

    python -m training.cli.b_arm_score frames --game-json game.json --labels ball_labels.jsonl \\
        --exclude 7416:13356 --extra flights.json --fps 19.7 --out windows.json
    python -m training.cli.b_arm_score score --windows windows.json \\
        --rows control=rows-control.json resized=rows-resized.json B=rows-B.json --out score.json
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from training.cli import clip_framer as cf
from training.cli.ball_box_measure import EXCLUDED
from video_grouper.inference.world_geometry import build_field_geometry

FAR_PX = 14.0
FALSE_SCORE = 0.2
# what every detector's rows must share: the scored difference is the ball detector alone
SHARED = ("person_sha256", "polygon_px", "width", "height", "video_rotation")
# ``training.world_model.ray_track.VARIANTS`` (imported lazily: it needs scipy)
RAY_VARIANTS = ("ground", "dome", "slice", "field-cut")
# the only games this development read may score (an allowlist: a game missing from every list is
# not thereby a development game)
SCOREABLE = ("heat__2026.05.30_vs_Fairport_away", "heat__2026.05.28_vs_Fairport_away")


def human_rows(game_json: dict, labels_path: Path, exclude) -> list[dict]:
    """Human-set visible ball rows as global frames, outside ``[exclude[0], exclude[1])``. The
    sidecar is append-only: the last human row of a segment frame is its verdict."""
    off = {s["seg"]: s["global_offset"] for s in game_json["segments"]}
    last = {}
    for line in labels_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if "seg" not in r or r.get("src", "human") != "human":
            continue
        last[(r["seg"], r["f"])] = r
    out = []
    for r in last.values():
        if r.get("a") != "ball" or not r.get("p"):
            continue
        g = off[r["seg"]] + r["f"]
        if exclude[0] <= g < exclude[1]:
            continue
        out.append(
            {
                "frame": int(g),
                "xy": [float(v) for v in r["p"]],
                "kind": "human",
                "set": (r.get("set") or "").split("__")[-1],
            }
        )
    return sorted(out, key=lambda t: t["frame"])


def window(frame: int, stride: int, k: int) -> list[int]:
    return [frame + stride * j for j in range(-k, k + 1)]


def cmd_frames(a) -> None:
    game_bytes = Path(a.game_json).read_bytes()
    game = json.loads(game_bytes)
    gid = game["game_id"]
    if gid not in SCOREABLE:
        why = EXCLUDED.get(gid, "not a declared development")
        raise SystemExit(f"{gid} is {why} game: never scored here")
    lo, hi = (int(v) for v in a.exclude.split(":"))
    targets = human_rows(game, Path(a.labels), (lo, hi))
    if a.extra:
        for r in json.loads(Path(a.extra).read_bytes()):
            targets.append(
                {
                    "frame": int(r["frame"]),
                    "xy": [float(r["x"]), float(r["y"])],
                    "kind": "extra",
                    "set": r.get("set", "extra"),
                }
            )
    k = int(round(a.half_s * a.fps / a.stride))
    frames = sorted(
        {f for t in targets for f in window(t["frame"], a.stride, k) if f >= 0}
    )
    out = {
        "game": gid,
        "game_json_sha256": hashlib.sha256(game_bytes).hexdigest(),
        "fps": a.fps,
        "stride": a.stride,
        "k": k,
        "exclude": [lo, hi],
        "labels_sha256": hashlib.sha256(Path(a.labels).read_bytes()).hexdigest(),
        "extra_sha256": hashlib.sha256(Path(a.extra).read_bytes()).hexdigest()
        if a.extra
        else None,
        "targets": targets,
        "frames": frames,
    }
    Path(a.out).write_text(json.dumps(out), encoding="utf-8")
    Path(a.frames_out).write_text(json.dumps(frames), encoding="utf-8")
    print(f"targets {len(targets)} frames {len(frames)} k {k}")


def score_detector(
    rows_doc: dict,
    win: dict,
    subset: set[int],
    ray_calibration=None,
    ray_variant: str = "slice",
) -> dict:
    """``ray_calibration``: a camera-calibration report; when given, the track comes from the
    ray-geometry state slice (``training.world_model.ray_track``, EXP-RAY-02) with the game's
    ``pose_ideal``, or from one of its parts (``ray_variant``, EXP-RAY-04), and everything else is
    unchanged."""
    w, h = rows_doc["width"], rows_doc["height"]
    poly = np.asarray(rows_doc["polygon_px"], np.float32).reshape(-1, 2)
    geo = build_field_geometry(poly)
    ray = None
    if ray_calibration:
        from training.world_model import ray_track  # noqa: PLC0415

        ray = ray_track.RayGround.from_calibration(
            ray_calibration, rows_doc["game"], w, h
        )
    at = {int(g): i for i, g in enumerate(rows_doc["frames"])}
    missing = [f for f in win["frames"] if f not in at]
    if missing:
        raise SystemExit(
            f"{len(missing)} window frames have no rows (first {missing[:5]})"
        )
    per = []
    for t in win["targets"]:
        frames = [f for f in window(t["frame"], win["stride"], win["k"]) if f >= 0]
        times = (np.asarray(frames, float) - t["frame"]) / win["fps"]
        rows = [cf.candidate_rows(rows_doc["balls"][at[f]], w, h) for f in frames]
        rows, _ = cf.remove_fixed(times, rows, h)
        rows, _ = cf.route(rows, None, geo, False)
        boxes = [rows_doc["player_boxes"][at[f]] for f in frames]
        cfg = cf.TrackConfig()
        if ray is None:
            feet = cf.feet_world(boxes, w, h, geo)
            choice, link = cf.track_ball(times, rows, geo, feet, cfg)
        else:
            feet = cf.feet_world(boxes, w, h, ray)
            choice, link = ray_track.track(ray_variant, times, rows, ray, feet, cfg)
        xy, _conf = cf.ball_series(times, rows, choice, link, geo, cfg)
        k0 = frames.index(t["frame"])
        p = np.asarray(t["xy"], float)
        d_exp = float(cf.expected_diameter(geo, p[None])[0])
        tol = max(40.0, 3 * d_exp)
        cand = np.asarray(rows[k0], float).reshape(-1, 3)
        dist = np.hypot(*(cand[:, :2] - p).T) if len(cand) else np.zeros(0)
        det = bool(len(cand)) and float(dist.min()) < tol
        trk = bool(np.all(np.isfinite(xy[k0])) and float(np.hypot(*(xy[k0] - p))) < tol)
        false_rows = (
            int(((cand[:, 2] >= FALSE_SCORE) & (dist >= tol)).sum()) if len(cand) else 0
        )
        top = bool(len(cand)) and float(dist[int(np.argmax(cand[:, 2]))]) < tol
        per.append(
            {
                "frame": t["frame"],
                "kind": t["kind"],
                "set": t["set"],
                "d_exp": round(d_exp, 2),
                "det": det,
                "trk": trk,
                "false_rows": false_rows,
                "top_is_ball": top,
                "in_subset": t["frame"] in subset,
            }
        )
    return {"rows_run": rows_doc.get("run"), "targets": per, "summary": summarise(per)}


def summarise(per: list[dict]) -> dict:
    groups = {
        "human": [r for r in per if r["kind"] == "human"],
        "human_far": [r for r in per if r["kind"] == "human" and r["d_exp"] < FAR_PX],
        "human_near": [r for r in per if r["kind"] == "human" and r["d_exp"] >= FAR_PX],
        "extra": [r for r in per if r["kind"] == "extra"],
        "human_subset": [r for r in per if r["kind"] == "human" and r["in_subset"]],
        "human_not_subset": [
            r for r in per if r["kind"] == "human" and not r["in_subset"]
        ],
    }
    return {
        name: {
            "rows": len(g),
            "det": sum(r["det"] for r in g),
            "trk": sum(r["trk"] for r in g),
            "top_is_ball": sum(r["top_is_ball"] for r in g),
            "false_rows_mean": round(float(np.mean([r["false_rows"] for r in g])), 3)
            if g
            else None,
        }
        for name, g in groups.items()
    }


def merge_rows(docs: list[dict]) -> dict:
    """One detector's rows from several ``b_person_rows`` runs over disjoint frame lists (chunks):
    every run must share the game file, models, outline and frame size."""
    keys = ("game", "game_json_sha256", "b_sha256", "width", "height") + SHARED
    first = docs[0]
    for d in docs[1:]:
        differ = [k for k in keys if d.get(k) != first.get(k)]
        if differ:
            raise SystemExit(f"row chunks differ in {differ}")
    merged = {k: first.get(k) for k in keys}
    for k in ("frames", "balls", "player_boxes"):
        merged[k] = [v for d in docs for v in d[k]]
    if len(set(merged["frames"])) != len(merged["frames"]):
        raise SystemExit("row chunks overlap")
    merged["run"] = [d.get("run") for d in docs]
    return merged


def cmd_score(a) -> None:
    win = json.loads(Path(a.windows).read_bytes())
    subset = set(json.loads(Path(a.subset).read_bytes())) if a.subset else set()
    out = {
        "windows_sha256": hashlib.sha256(Path(a.windows).read_bytes()).hexdigest(),
        "subset_sha256": hashlib.sha256(Path(a.subset).read_bytes()).hexdigest()
        if a.subset
        else None,
        "ray_calibration": {
            "file": Path(a.ray_calibration).name,
            "sha256": hashlib.sha256(Path(a.ray_calibration).read_bytes()).hexdigest(),
        }
        if a.ray_calibration
        else None,
        "ray_variant": a.ray_variant if a.ray_calibration else None,
        "detectors": {},
    }
    shared = None
    for spec in a.rows:
        name, paths = spec.split("=", 1)
        raws = [Path(p).read_bytes() for p in paths.split("+")]
        doc = merge_rows([json.loads(r) for r in raws])
        if doc["game"] != win["game"]:
            raise SystemExit(f"{name}: rows are for {doc['game']}, not {win['game']}")
        if doc["game_json_sha256"] != win["game_json_sha256"]:
            raise SystemExit(f"{name}: rows were made from another game.json")
        same = {k: doc[k] for k in SHARED}
        at = {int(g): i for i, g in enumerate(doc["frames"])}
        same["player_boxes"] = [
            doc["player_boxes"][at[f]] for f in win["frames"] if f in at
        ]
        if shared is None:
            shared = same
        elif same != shared:
            differ = sorted(k for k in same if same[k] != shared[k])
            raise SystemExit(f"{name}: {differ} differ from the first detector's")
        res = score_detector(doc, win, subset, a.ray_calibration, a.ray_variant)
        res["rows_sha256"] = [hashlib.sha256(r).hexdigest() for r in raws]
        out["detectors"][name] = res
        print(name, json.dumps(res["summary"]))
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("frames")
    f.add_argument("--game-json", required=True)
    f.add_argument("--labels", required=True)
    f.add_argument("--exclude", default="0:0", help="lo:hi global frames left out")
    f.add_argument("--extra", help="json list of {frame, x, y} rows scored apart")
    f.add_argument("--fps", type=float, required=True)
    f.add_argument("--stride", type=int, default=4)
    f.add_argument("--half-s", type=float, default=2.0)
    f.add_argument("--out", required=True)
    f.add_argument(
        "--frames-out", required=True, help="the frame list for b_person_rows --frames"
    )
    s = sub.add_parser("score")
    s.add_argument("--windows", required=True)
    s.add_argument(
        "--rows",
        nargs="+",
        required=True,
        help="name=rows.json, or name=a.json+b.json for one detector's row chunks",
    )
    s.add_argument("--subset", help="json list of target frames reported apart")
    s.add_argument(
        "--ray-calibration",
        help="camera-calibration report: track with the ray-geometry state slice (EXP-RAY-02)",
    )
    s.add_argument(
        "--ray-variant",
        default="slice",
        choices=RAY_VARIANTS,
        help="which part of the slice (EXP-RAY-04); used only with --ray-calibration",
    )
    s.add_argument("--out", required=True)
    a = p.parse_args()
    {"frames": cmd_frames, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
