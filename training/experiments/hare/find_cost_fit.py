"""The weights of the graded cost of a find (``video_grouper/inference/find_cost.py``), and whether they beat the charge beside the field.

Signs, fit and pass were written down before any fit: EXPERIMENTS.md, 2026-12-25, "one graded cost for every find".

``signs``    catches what the path chooser is really given for a game and writes the signs of every find at the look nearest to each mark in
             play. The find nearest to the mark and within 60 px is the ball; others that close are left out, nobody said which it is.
``fit``      one weight a sign from the signs of one or more games. At a mark the tracker may take a find at its cost or none at the cost of
             a miss, each with the chance exp(-cost) over the sum. A passage of marks counts once. The weights are drawn towards today's
             cost without a charge (score 1, all else 0), with ``STRENGTH`` on signs of unit spread. The file says what it was fitted on,
             and ``clip_path --find-weights`` refuses a game that is in it. The form ``place`` has the signs of ``small``, but the score
             keeps its weight of today and only the place signs are fitted (EXPERIMENTS.md, 2026-12-26).
``verdict``  the eight conditions on games left out, added up.

Usage: python -m training.experiments.hare.find_cost_fit signs --marks marks.csv --fps N --game NAME --holdout training/holdouts/hare.json --out signs.json -- <arguments of clip_path>
       python -m training.experiments.hare.find_cost_fit fit --signs a.json b.json --form small --out weights.json
       python -m training.experiments.hare.find_cost_fit verdict --marks marks.csv --cases table.csv --game NAME=table.json [...] --out verdict.json
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from training.experiments.hare import run_version
from training.experiments.hare.alone_rule import chooser_input
from training.experiments.hare.common import holdout_lists, sha256_bytes
from training.experiments.hare.mark_finds import GAP_S, NEAR_PX
from video_grouper.inference import experiment_framer as framer
from video_grouper.inference.find_cost import SIGNS

SCHEMA = "hare_find_cost/1"
FORMS = {
    "small": ("score", "outside", "metres_out", "away_inside", "away_outside"),
    "place": ("score", "outside", "metres_out", "away_inside", "away_outside"),
    "full": SIGNS,
}
HELD = {"place": ("score",)}  # signs that keep the weight they start with
STRENGTH = 1.0
START = {"score": 1.0}
# marks right in play that the left-out games need together (zones of mark_finds)
NEEDED = {"50 px or more inside": 434, "0 to 50 px inside": 252, "outside": 135, "both ends": 60, "outside, far line": 69}  # fmt: skip
MARKS = {"50 px or more inside": 443, "0 to 50 px inside": 267, "outside": 164, "both ends": 69, "outside, far line": 83}  # fmt: skip


def at_marks(times, rows, signs, marks: list[dict], fps: float) -> list[dict]:
    """For every mark in play the signs of the finds at the nearest look, and which find is the ball (-1: none)."""
    frames = np.rint(np.asarray(times, float) * fps).astype(int)
    half = np.median(np.diff(frames)) / 2
    out, last, passage = [], None, -1
    for m in sorted(marks, key=lambda m: float(m["at_s"])):
        if m["in_play"] != "1":
            continue
        if last is None or float(m["at_s"]) - last > GAP_S:
            passage += 1
        last = float(m["at_s"])
        k = int(np.abs(frames - int(m["frame"])).argmin())
        if abs(frames[k] - int(m["frame"])) > half:
            raise SystemExit(f"refused: no look at the mark in frame {m['frame']}")
        r = np.asarray(rows[k], float).reshape(-1, 3)
        away = np.hypot(r[:, 0] - float(m["ball_x"]), r[:, 1] - float(m["ball_y"]))
        ball = int(away.argmin()) if len(r) and away.min() <= NEAR_PX else -1
        keep = [j for j in range(len(r)) if j == ball or away[j] > NEAR_PX]
        out.append(
            {"frame": int(m["frame"]), "passage": passage, "ball": keep.index(ball) if ball >= 0 else -1}
            | {"signs": np.asarray(signs[k])[keep].tolist()}
        )  # fmt: skip
    return out


def signs_of_game(a) -> dict:
    given = chooser_input(a.chooser, holdout_lists(a.holdout)[1])
    folder = Path(a.chooser[a.chooser.index("--game-dir") + 1])
    game = json.loads((folder / "game.json").read_bytes())["game_id"]
    cfg, size = given["cfg"], given["image_size"]
    angles = [framer.track_angles(r[:, :2] if len(r) else [], *size, cfg) for r in given["rows"]]  # fmt: skip
    cfg = framer.replace(cfg, find_link_m_s=a.link_m_s)
    signs = framer.signs_of_finds(
        given["times"],
        given["rows"],
        angles,
        given["player_angles"],
        given["geometry"],
        cfg,
        given["outline"],
        given["field_yaw_span_deg"],
    )
    with a.marks.open(newline="", encoding="utf-8") as f:
        marks = list(csv.DictReader(f))
    looks = at_marks(given["times"], given["rows"], signs, marks, a.fps)
    return {"game": game, "called": a.game, "names": list(SIGNS), "link_m_s": a.link_m_s, "miss_cost": cfg.miss_cost, "marks": looks}  # fmt: skip


def loss(w, looks, share, miss, start, spread):
    """The mean surprise at the right choice, and its slope."""
    total, slope = 0.0, np.zeros(len(w))
    for (x, ball), part in zip(looks, share, strict=True):
        u = np.r_[-(x @ w), -miss]
        p = np.exp(u - logsumexp(u))
        total -= part * (u[ball] - logsumexp(u))
        slope += part * ((x[ball] if ball < len(x) else 0.0) - p[:-1] @ x)
    pull = (w - start) * spread
    return total + STRENGTH / 2 * pull @ pull, slope + STRENGTH * pull * spread


def fit(docs: list[dict], form: str) -> dict:
    first = docs[0]
    for d in docs:
        if d["names"] != list(SIGNS) or any(d[k] != first[k] for k in ("link_m_s", "miss_cost")):  # fmt: skip
            raise SystemExit("refused: the signs were not made the same way")
    use = [SIGNS.index(s) for s in FORMS[form]]
    looks, passages = [], []
    for g, d in enumerate(docs):
        for m in d["marks"]:
            x = np.asarray(m["signs"], float).reshape(-1, len(SIGNS))[:, use]
            looks.append((x, m["ball"] if m["ball"] >= 0 else len(x)))
            passages.append((g, m["passage"]))
    share = [1 / passages.count(p) for p in passages]
    finds = np.concatenate([x for x, _ in looks])
    # a passage counts once here too, however many marks and finds it has
    each = np.concatenate([np.full(len(x), part / max(len(x), 1)) for (x, _), part in zip(looks, share, strict=True)])  # fmt: skip
    mean = np.average(finds, axis=0, weights=each)
    spread = np.sqrt(np.average((finds - mean) ** 2, axis=0, weights=each))
    start = np.array([START.get(SIGNS[i], 0.0) for i in use])
    held = HELD.get(form, ())
    bounds = [(w, w) if SIGNS[i] in held else (None, None) for i, w in zip(use, start, strict=True)]  # fmt: skip
    given = (looks, share, first["miss_cost"], start, spread)
    got = minimize(loss, start, args=given, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 2000, "ftol": 1e-12, "gtol": 1e-7})  # fmt: skip
    if not got.success:
        raise SystemExit(f"refused: the fit did not settle ({got.message})")
    weights = np.zeros(len(SIGNS))
    weights[use] = np.where(spread > 0, got.x, start)

    def right(w):  # the tracker's choice at a mark on its own, not the path
        return sum(int(np.argmin(np.r_[x @ w, first["miss_cost"]])) == b for x, b in looks)  # fmt: skip

    return {
        "form": form,
        "weights": dict(zip(SIGNS, np.round(weights, 4).tolist(), strict=True)),
        "link_m_s": first["link_m_s"],
        "fitted_on": [d["game"] for d in docs],
        "marks": len(looks),
        "passages": len(set(passages)),
        "strength": STRENGTH,
        "surprise": {"before": round(float(loss(start, *given)[0]), 3), "after": round(float(got.fun), 3)},
        "one look alone, right": {"before": right(start), "after": right(weights[use])},
    }  # fmt: skip


def read_weights(path, game: str) -> dict:
    """The tracker's settings from a file of ``fit``; refuses a game the weights were fitted on."""
    doc = json.loads(Path(path).read_bytes())
    if doc.get("schema") != SCHEMA or list(doc["weights"]) != list(SIGNS):
        raise SystemExit(f"refused: {path} holds no weights for these signs")
    if game in doc["fitted_on"]:
        raise SystemExit(f"refused: the weights were fitted on {game}")
    return {"find_weights": list(doc["weights"].values()), "find_link_m_s": doc["link_m_s"]}  # fmt: skip


def verdict(marks, columns: dict, cases: list[dict], before: str, after: str) -> dict:
    """``columns``: ``{game: columns of its table}``. Every condition as ``[holds, needed or before, after]``."""

    def right(rows, way):
        return sum(r[f"{way}_state"] == "right" for r in rows)

    play = [r for r in marks if r["where"] != "stopped"]
    zones = {z: [r for r in play if r["zone"] == z] for z in NEEDED}
    zones["outside"] = [r for r in play if r["zone"].startswith("outside")]
    zones["both ends"] = [r for r in play if r["zone"].endswith(" end")]
    if {z: len(r) for z, r in zones.items()} != MARKS:
        raise SystemExit("refused: these are not the marks the conditions were set on")
    together = {z: [right(rows, after) >= NEEDED[z], NEEDED[z], right(rows, after)] for z, rows in zones.items()}  # fmt: skip
    if {r["game"] for r in play} != columns.keys():
        raise SystemExit("refused: marks and tables are of different games")
    games = {}
    for game, c in columns.items():
        mine = [r for r in play if r["game"] == game]
        a, b = c[before], c[after]
        more = {"right in play": (right(mine, before), right(mine, after)),
                "in the picture, in play": tuple(x["play_only"]["marks"]["in_picture"] for x in (a, b))}  # fmt: skip
        less = {"over 5 s without a position": tuple(x["without_a_position"]["longer_than"]["5"] for x in (a, b)),
                "time on a wrong object, in play": tuple(x["play_only"]["time"]["wrong"] for x in (a, b))}  # fmt: skip
        games[game] = {k: [y >= x, x, y] for k, (x, y) in more.items()}
        games[game] |= {k: [y <= x, x, y] for k, (x, y) in less.items()}
    lost = [c["id"] for c in cases if c[f"{before} is"] == "right" and c[f"{after} is"] != "right"]  # fmt: skip
    told = {c["id"] for c in cases if c["kind"] == "judged-by-players"}
    stops = [i for i in lost if i not in told]
    points = [p for g in (together, *games.values()) for p in g.values()]
    return {
        "together": together,
        "before, together": {z: right(rows, before) for z, rows in zones.items()},
        "games": games,
        "cases_lost": stops,
        "cases_lost_for_information": [i for i in lost if i in told],
        "cases_won": [c["id"] for c in cases if c[f"{before} is"] != "right" and c[f"{after} is"] == "right"],
        "passes": all(p[0] for p in points) and not stops,
    }  # fmt: skip


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="what", required=True)
    s, f, v = (sub.add_parser(w) for w in ("signs", "fit", "verdict"))
    s.add_argument("--marks", type=Path, required=True)
    s.add_argument("--fps", type=float, required=True)
    s.add_argument("--game", required=True, help="what the marks call it")
    s.add_argument("--link-m-s", type=float, required=True)
    s.add_argument("--holdout", type=Path, required=True)
    s.add_argument("chooser", nargs="+", help="after --: the arguments of clip_path")
    f.add_argument("--signs", type=Path, nargs="+", required=True)
    f.add_argument("--form", choices=FORMS, required=True)
    v.add_argument("--marks", type=Path, required=True, help="marks.csv of mark_finds")
    v.add_argument("--cases", type=Path, required=True)
    v.add_argument("--game", nargs="+", required=True, metavar="NAME=TABLE")
    v.add_argument("--before", default="release-beside")
    v.add_argument("--after", required=True)
    for p in (s, f, v):
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--require-clean", action="store_true")
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    version = run_version.capture(a)
    if a.what == "signs":
        doc = signs_of_game(a)
        balls = sum(m["ball"] >= 0 for m in doc["marks"])
        said = f"{doc['game']}: {len(doc['marks'])} marks in play, the ball among the finds at {balls}"  # fmt: skip
    elif a.what == "fit":
        doc = fit([json.loads(p.read_bytes()) for p in a.signs], a.form)
        doc["signs_sha256"] = [sha256_bytes(p.read_bytes()) for p in a.signs]
        said = json.dumps(doc, indent=1)
    else:
        tables = dict(t.split("=") for t in a.game)
        columns = {n: json.loads(Path(p).read_bytes())["columns"] for n, p in tables.items()}  # fmt: skip
        with a.marks.open(newline="", encoding="utf-8") as m, a.cases.open(newline="", encoding="utf-8") as c:  # fmt: skip
            doc = verdict(list(csv.DictReader(m)), columns, list(csv.DictReader(c)), a.before, a.after)  # fmt: skip
        said = json.dumps(doc, indent=1)
    if a.require_clean:
        run_version.check_unchanged(version)
    a.out.write_text(json.dumps({"schema": SCHEMA, "version": version} | doc, indent=1, allow_nan=False))  # fmt: skip
    print(said)


if __name__ == "__main__":
    main()
