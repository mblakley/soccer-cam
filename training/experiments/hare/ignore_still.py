"""Rescore finished field scores without finds that never move, or without finds off the field.

A ball moves; a badge on a bag, a marker or a spare ball beside the field does not. A find is dropped
when at least ``--seen`` other marked frames, each ``--gap`` or more frames away, have a find of the same
detector within ``--radius`` px. The hare and the reference are treated alike. Only frames with a human
mark were scored, so this sees far fewer frames than a film would.

``--field-only`` drops every find outside the field outline instead, and leaves still finds on the field
alone: during play a ball at rest there is the game ball (DECISIONS 2026-12-24). Marks off the field then
cannot be found; read ``on_field``. It needs each game's folder (``--game-dir``) for the outline.

Reads the game files ``field_score`` wrote, and no video, model or label. Games are totalled
with the near line and tolerance they were scored with.

Usage: python -m training.experiments.hare.ignore_still --scores DIR --out DIR --require-clean
       [--field-only --game-dir DIR [DIR ...]]
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from training.experiments.hare import run_version
from training.experiments.hare.common import refuse_role, sha256_bytes
from training.experiments.hare.field_score import SCHEMA, edge_px, summarize


def drop_still(rows, who: str, radius: float, gap: int, seen: int) -> list[list]:
    """``who``'s finds for each row without those that recur in one place."""
    finds = [(r["t"], *p[:2]) for r in rows for p in r[who]]
    if not finds:
        return [[] for _ in rows]
    t, places = np.array([f[0] for f in finds]), np.array([f[1:] for f in finds], float)
    tree = cKDTree(places)
    close = iter(tree.query_ball_point(places, radius))
    kept = []
    for r in rows:
        kept.append([])
        for p in r[who]:
            others = t[next(close)]
            if len(np.unique(others[np.abs(others - r["t"]) >= gap])) < seen:
                kept[-1].append(p)
    return kept


def on_field(rows, who: str, polygon) -> list[list]:
    """``who``'s finds for each row that lie inside the field outline."""
    return [[p for p in r[who] if edge_px(polygon, p) >= 0] for r in rows]


def changes(before, after, who: str, tolerance: float) -> dict:
    """Marks whose best find became the ball, and those where it stopped being the ball."""

    def right(r):
        return bool(r[who]) and math.dist(r[who][0][:2], r["xy"]) <= tolerance

    pairs = [(right(b), right(a)) for b, a in zip(before, after, strict=True)]
    return {
        "fixed": sum(a and not b for b, a in pairs),
        "broken": sum(b and not a for b, a in pairs),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--radius", type=float, default=8)
    ap.add_argument("--gap", type=int, default=600)
    ap.add_argument("--seen", type=int, default=3)
    ap.add_argument("--field-only", action="store_true")
    ap.add_argument("--game-dir", type=Path, nargs="+", default=[])
    ap.add_argument("--require-clean", action="store_true")
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    version = run_version.capture(a)
    files = [p for p in sorted(a.scores.glob("*.json")) if p.name != "total.json"]
    docs = {p: json.loads(p.read_bytes()) for p in files}
    if not docs or any(d.get("schema") != SCHEMA for d in docs.values()):
        raise SystemExit(f"refused: {a.scores} does not hold only field scores")
    how = set()
    for d in docs.values():
        refuse_role(d["game_id"], "test")
        used = d["version"]["configs"]["arguments"]["value"]
        how.add((d["onnx_sha256"], used["near_y"], used["tolerance"]))
    if len(how) != 1:
        raise SystemExit("refused: these games were not scored the same way")
    digest, near_y, tolerance = how.pop()
    outlines = {}
    for folder in a.game_dir:
        gj = json.loads((folder / "game.json").read_bytes())
        outlines[gj["game_id"]] = np.asarray(gj["field_polygon"], np.float32)
    lacking = sorted({d["game_id"] for d in docs.values()} - outlines.keys())
    if a.field_only and lacking:
        raise SystemExit(f"refused: --game-dir is missing for {lacking}")
    who = [
        w
        for w in ("hare", "reference")
        if all(r.get(w) is not None for d in docs.values() for r in d["rows"])
    ]
    before, after, out = [], [], {}
    for path, d in docs.items():
        if a.field_only:
            kept = {w: on_field(d["rows"], w, outlines[d["game_id"]]) for w in who}
        else:
            kept = {w: drop_still(d["rows"], w, a.radius, a.gap, a.seen) for w in who}
        rows = [r | {w: kept[w][i] for w in who} for i, r in enumerate(d["rows"])]
        before += d["rows"]
        after += rows
        out[d["game_id"]] = {
            "game_id": d["game_id"],
            "scores_sha256": sha256_bytes(path.read_bytes()),
            "before": summarize(d["rows"], near_y, tolerance),
            "summary": summarize(rows, near_y, tolerance),
            "changes": {w: changes(d["rows"], rows, w, tolerance) for w in who},
        }
    out["total"] = {
        "games": sorted(out),
        "before": summarize(before, near_y, tolerance),
        "summary": summarize(after, near_y, tolerance),
        "changes": {w: changes(before, after, w, tolerance) for w in who},
    }
    if a.require_clean:
        run_version.check_unchanged(version)
    a.out.mkdir(parents=True)
    head = {"schema": "hare_ignore_still/1", "onnx_sha256": digest, "version": version}
    for name, doc in out.items():
        (a.out / f"{name}.json").write_text(json.dumps(head | doc))
        for part in ("all", "on_field"):
            s, b = doc["summary"][part], doc["before"][part]
            if s["marks"]:
                first = {w: (b[w]["first"], s[w]["first"]) for w in who}
                print(name, part, s["marks"], first)


if __name__ == "__main__":
    main()
