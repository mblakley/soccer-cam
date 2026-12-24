"""Search the whole field at a steady rate and join the finds into one path for the camera.

``scan`` searches every ``--step``-th frame of both halves the way ``field_score`` searches marked frames,
and writes one JSON file per game. The search never looks at the marks; they are stored beside it for
``path`` to score with. ``path`` drops finds that never move (``ignore_still``), then picks the cheapest
route through what is left: a confident find is cheap, an impossible speed is dear, and a searched frame
may be passed over. Nothing is claimed for a passed-over frame; the camera would glide between finds.

``path`` reports how often a human mark lies within ``--half-view`` px sideways of the path. That stands in
for "the ball is in the picture" and is not a film score. The reference detector gets the same treatment.

Usage: python -m training.experiments.hare.field_path scan --game-dir DIR [DIR ...] --run RUN_DIR
       --stage DIR --out DIR --require-clean
       python -m training.experiments.hare.field_path path --scans DIR --out FILE --require-clean
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from training.data_prep.game_sidecars import label_verdicts, seg_offsets
from training.experiments.hare import run_version
from training.experiments.hare.common import (
    active_ranges,
    keep_active,
    refuse_role,
    verdict_tuples,
)
from training.experiments.hare.field_score import load_model, read_reference, search
from training.experiments.hare.follow import FPS
from training.experiments.hare.ignore_still import drop_still

SCHEMA = "hare_field_path/1"
BALL_M = 0.22
FAST = 15.0  # m/s; a ball rarely averages more between two searched frames
JUMP = 2.0  # the most a move can cost, so a wrong stretch can be left
SKIP = 1.0  # passing over one searched frame: never cheaper than a find that fits
REACH = 8  # searched frames a move may span before it costs a jump


def link(times, finds, fps: float, diameter) -> dict[int, tuple]:
    """The cheapest route: ``{t: (x, y, score)}`` for the frames it uses."""
    nodes = [(i, *p[:3]) for i, row in enumerate(finds) for p in row]
    if not nodes:
        return {}
    at, x, y, score = np.array(nodes, float).T
    seconds = np.asarray(times, float)[at.astype(int)] / fps
    metre = np.asarray(diameter(np.stack([x, y], 1)), float) / BALL_M
    cost, back = 1 - score + SKIP * at, np.full(len(nodes), -1)
    for i in np.unique(at):
        here = np.flatnonzero(at == i)
        earlier = np.flatnonzero((at < i) & (at >= i - REACH))
        old = np.flatnonzero(at < i)
        for n in here:
            if len(old):
                far = old[np.argmin(cost[old] - SKIP * at[old])]
                jump = cost[far] + JUMP + SKIP * (i - at[far] - 1)
                if jump + 1 - score[n] < cost[n]:
                    cost[n], back[n] = jump + 1 - score[n], far
            if len(earlier):
                metres = np.hypot(x[earlier] - x[n], y[earlier] - y[n]) / (
                    (metre[earlier] + metre[n]) / 2
                )
                speed = metres / (seconds[n] - seconds[earlier])
                total = (
                    cost[earlier]
                    + np.minimum(JUMP, (speed / FAST) ** 2)
                    + SKIP * (i - at[earlier] - 1)
                )
                k = int(np.argmin(total))
                if total[k] + 1 - score[n] < cost[n]:
                    cost[n], back[n] = total[k] + 1 - score[n], earlier[k]
    best = int(np.argmin(cost + SKIP * (len(times) - 1 - at)))
    route = {}
    while best >= 0:
        route[int(times[int(at[best])])] = tuple(
            float(v) for v in (x[best], y[best], score[best])
        )
        best = int(back[best])
    return dict(sorted(route.items()))


def near_marks(route: dict, marks: dict, near_y: float, half_view: float) -> dict:
    """Marks within ``half_view`` px sideways of the route, gliding between its points."""
    out = {}
    t = sorted(route)
    for name, part in (
        ("all", marks),
        ("near", {k: p for k, p in marks.items() if p[1] >= near_y}),
        ("far", {k: p for k, p in marks.items() if p[1] < near_y}),
    ):
        keys = sorted(part)
        x = (
            np.interp(keys, t, [route[k][0] for k in t])
            if t
            else np.full(len(keys), np.inf)
        )
        true = np.array([part[k][0] for k in keys])
        out[name] = {
            "marks": len(part),
            "in_view": int((np.abs(x - true) <= half_view).sum()),
        }
    return out


def scan(a) -> None:
    if a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    version = run_version.capture(a)
    games = [(d, json.loads((d / "game.json").read_bytes())) for d in a.game_dir]
    for _, gj in games:
        refuse_role(gj["game_id"], "test")
    session, digest = load_model(a)
    a.stage.mkdir(parents=True, exist_ok=True)
    a.out.mkdir(parents=True)
    for game_dir, gj in games:
        segments = sorted(gj["segments"], key=lambda s: int(s["global_offset"]))
        offsets, halves = seg_offsets(segments), active_ranges(gj)
        todo = [t for lo, hi in halves for t in range(lo + 2, hi - 2, a.step)]
        verdicts = verdict_tuples(label_verdicts(game_dir / "ball_labels.jsonl"))
        marks = {
            offsets[k[0]] + k[1]: v[1]
            for k, v in keep_active(verdicts, offsets, halves).items()
            if v[0] == "ball"
        }
        path = game_dir / a.reference
        reference = read_reference(path, offsets, todo) if path.exists() else None
        polygon = np.asarray(gj["field_polygon"], np.float32)
        rows, busy, start = [], 0.0, time.time()
        grid, found = search(a, game_dir, gj, segments, session, todo, polygon)
        for t, finds, seconds in found:
            busy += seconds
            rows.append(
                {
                    "t": t,
                    "hare": finds,
                    "reference": None if reference is None else reference[t],
                }
            )
            if len(rows) % 50 == 0:
                took = time.time() - start
                print(f"{len(rows)}/{len(todo)} {took:.0f}s", flush=True)
        lost = sorted(set(todo) - {r["t"] for r in rows})
        # a clip can end a frame or two early; more than that is a broken source
        if len(lost) > len(todo) / 100:
            raise SystemExit(f"refused: {len(lost)} of {len(todo)} not decoded")
        if a.require_clean:
            run_version.check_unchanged(version)
        doc = {
            "schema": SCHEMA,
            "game_id": gj["game_id"],
            "onnx_sha256": digest,
            "version": version,
            "size": [segments[0]["w"], segments[0]["h"]],
            "fps": float(segments[0].get("fps") or FPS),
            "not_decoded": lost,
            "field_polygon": gj["field_polygon"],
            "halves": halves,
            "crops_per_frame": len(grid),
            "search_seconds": busy,
            "elapsed_seconds": time.time() - start,
            "marks": sorted([t, *xy] for t, xy in marks.items()),
            "rows": rows,
        }
        (a.out / f"{gj['game_id']}.json").write_text(json.dumps(doc))
        print("DONE", gj["game_id"], len(rows), f"{busy:.0f}s searching", flush=True)


def path(a) -> None:
    from video_grouper.inference.world_geometry import (  # noqa: PLC0415
        build_field_geometry,
    )

    if a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    version = run_version.capture(a)
    games = {}
    for file in sorted(a.scans.glob("*.json")):
        d = json.loads(file.read_bytes())
        refuse_role(d["game_id"], "test")
        geometry = build_field_geometry(
            np.asarray(d["field_polygon"], np.float32), image_size=tuple(d["size"])
        )
        marks = {int(t): (x, y) for t, x, y in d["marks"]}
        games[d["game_id"]] = result = {}
        for who in ("hare", "reference"):
            if any(r[who] is None for r in d["rows"]):
                continue
            moving = drop_still(d["rows"], who, a.radius, a.gap, a.seen)
            times, routes = [r["t"] for r in d["rows"]], {}
            for name, finds in (
                ("best_find", None),
                ("best_moving_find", moving),
                ("path", moving),
            ):
                if name == "path":
                    routes[name] = {}
                    for lo, hi in d["halves"]:  # the ball does not cross half time
                        part = [i for i, t in enumerate(times) if lo <= t < hi]
                        routes[name] |= link(
                            [times[i] for i in part],
                            [finds[i] for i in part],
                            d["fps"],
                            geometry.expected_ball_diameter_px,
                        )
                else:
                    rows = [r[who] for r in d["rows"]] if finds is None else finds
                    routes[name] = {
                        t: f[0] for t, f in zip(times, rows, strict=True) if f
                    }
            result[who] = {
                name: near_marks(route, marks, a.near_y, a.half_view)
                for name, route in routes.items()
            }
            result[who]["route"] = [[t, *p] for t, p in routes["path"].items()]
            print(
                d["game_id"],
                who,
                {n: result[who][n]["all"] for n in routes},
                flush=True,
            )
    if not games:
        raise SystemExit(f"refused: no scans in {a.scans}")
    if a.require_clean:
        run_version.check_unchanged(version)
    a.out.write_text(json.dumps({"schema": SCHEMA, "version": version, "games": games}))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("scan")
    p.add_argument("--game-dir", type=Path, required=True, nargs="+")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--stage", type=Path, required=True)
    p.add_argument("--step", type=int, default=50)
    p.add_argument("--reference", default="autocam_detections.jsonl")
    p.add_argument("--margin", type=float, default=100)
    p.add_argument("--strips", action="store_true", help="as in field_score")
    p.add_argument("--provider", default="CPUExecutionProvider")
    p.add_argument("--threads", type=int, default=4)
    p.set_defaults(go=scan)
    p = sub.add_parser("path")
    p.add_argument("--scans", type=Path, required=True)
    p.add_argument("--radius", type=float, default=8)
    p.add_argument("--gap", type=int, default=600)
    p.add_argument("--seen", type=int, default=3)
    p.add_argument("--near-y", type=float, default=1000)
    p.add_argument("--half-view", type=float, default=1000)
    p.set_defaults(go=path)
    for p in sub.choices.values():
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--require-clean", action="store_true")
    a = ap.parse_args(argv)
    a.go(a)


if __name__ == "__main__":
    main()
