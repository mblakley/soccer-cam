"""The Hare's finds of a whole game scored again with two things its 256 px do not show, and written as finds files again.

Beside its own score a find is judged by where it lies (px inside or outside the field outline) and by "furniture": in what share of the
looks more than 10 s away the Hare has a find of 0.3 or more at the same place (15 px). A logistic fit with these three gives the
probability that the find is the ball. The weights were fitted on marks of other games; a weights file names the games it must not judge,
and such a game is refused here. Position and score are all it reads: no video, no players, no other finder.

``--form``   "whole game" counts looks before and after, for a path chosen after the recording; "earlier looks only" those before.
``--scale``  ``probability`` writes the probability itself. ``hare`` writes the same order on the Hare's own scale: over the whole game the
             find with the nth highest probability gets the nth highest score the Hare gave. The path chooser drops finds under 0.05 and
             weighs a score against a fixed price for a miss, so on the scale of probabilities it loses finds that are only ranked low.

Usage: python -m training.experiments.hare.rescore --game GAME_ID --hare hare-h1.json hare-h2.json --segments DIR --field field_polygon.json
           --weights weights.json [--form "whole game"] [--scale probability] --out FOLDER
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from training.experiments.hare.two_stage_finds import join

FORMS = ("whole game", "earlier looks only")
BLOCK = 200  # looks worked on at once
WORKERS = 4


def edge_px(outline, pts) -> np.ndarray:
    """Signed distance to the outline in px, positive inside (as cv2.pointPolygonTest on a float32 polygon)."""
    poly = np.asarray(outline, np.float32).astype(np.float64).reshape(-1, 2)
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    x, y = pts[:, 0], pts[:, 1]
    d = np.full(len(pts), np.inf)
    inside = np.zeros(len(pts), bool)
    for (ax, ay), (bx, by) in zip(poly, np.roll(poly, -1, axis=0), strict=True):
        vx, vy = bx - ax, by - ay
        t = np.clip(((x - ax) * vx + (y - ay) * vy) / (vx * vx + vy * vy), 0, 1)
        d = np.minimum(d, np.hypot(x - (ax + t * vx), y - (ay + t * vy)))
        if vy != 0:
            inside ^= ((ay > y) != (by > y)) & (x < ax + (y - ay) * vx / vy)
    return np.where(inside, d, -d)


def _flatten(finds):
    keys = sorted(finds, key=int)
    frames = np.array([int(k) for k in keys], np.int64)
    if len(frames) < 2 or np.any(np.diff(frames) <= 0):
        raise ValueError("at least two looks with distinct frames are needed")
    counts = np.array([len(finds[k]) for k in keys], np.int64)
    parts = [
        np.asarray(finds[k], np.float64).reshape(len(finds[k]), -1)[:, :3]
        for k in keys
        if len(finds[k])
    ]
    flat = np.concatenate(parts) if parts else np.zeros((0, 3))
    return keys, frames, counts, flat


def persistence(frames, counts, flat, fps, constants) -> tuple[np.ndarray, np.ndarray]:
    """For every find: the share of the looks more than far_s away (whole game), and of those more than far_s before
    (earlier looks only), in which the Hare has a find of ``sure`` or more within ``pers_px`` of this place."""
    r, far, sure = (
        float(constants["pers_px"]),
        float(constants["far_s"]) * fps,
        float(constants["sure"]),
    )
    start = np.concatenate([[0], np.cumsum(counts)])
    frame_of = np.repeat(frames, counts)
    xy = flat[:, :2]
    keep = flat[:, 2] >= sure
    s_xy, s_frame = xy[keep], frame_of[keep]  # in time order
    n = len(xy)
    whole, earlier = np.zeros(n), np.zeros(n)
    if len(s_xy):
        total = (
            cKDTree(s_xy)
            .query_ball_point(xy, r, return_length=True, workers=WORKERS)
            .astype(np.float64)
        )
        for a in range(0, len(frames), BLOCK):
            b = min(a + BLOCK, len(frames))
            q0, q1 = start[a], start[b]
            if q1 == q0:
                continue
            q, qf = xy[q0:q1], frame_of[q0:q1]
            lo = np.searchsorted(
                s_frame, frames[a] - far, side="left"
            )  # first sure find not before the block's reach
            hi = np.searchsorted(s_frame, frames[b - 1] + far, side="right")
            near_cnt, late_past = np.zeros(q1 - q0), np.zeros(q1 - q0)
            if hi > lo:
                pairs = cKDTree(q).sparse_distance_matrix(
                    cKDTree(s_xy[lo:hi]), r, output_type="ndarray"
                )
                df = s_frame[lo:hi][pairs["j"]] - qf[pairs["i"]]
                near_cnt = np.bincount(
                    pairs["i"][np.abs(df) <= far], minlength=q1 - q0
                ).astype(np.float64)
                late_past = np.bincount(
                    pairs["i"][df < -far], minlength=q1 - q0
                ).astype(np.float64)
            whole[q0:q1] = total[q0:q1] - near_cnt
            before = (
                cKDTree(s_xy[:lo]).query_ball_point(
                    q, r, return_length=True, workers=WORKERS
                )
                if lo
                else 0
            )
            earlier[q0:q1] = before + late_past
    n_far = len(frames) - (
        np.searchsorted(frames, frames + far, side="right")
        - np.searchsorted(frames, frames - far, side="left")
    )
    n_past = np.searchsorted(frames, frames - far, side="left")
    return whole / np.repeat(np.maximum(n_far, 1), counts), earlier / np.repeat(
        np.maximum(n_past, 1), counts
    )


def features(finds, outline, fps, constants) -> dict:
    """One flat array a column, the looks in frame order and the finds of a look in the order given: frame, x, y,
    score, edge (signed px to the outline), pers3_whole_game, pers3_earlier_looks_only (shares of looks).
    ``start[i]:start[i + 1]`` are the rows of look ``i`` of ``frames``; ``keys`` are the looks' keys in ``finds``."""
    keys, frames, counts, flat = _flatten(finds)
    edge = np.concatenate(
        [
            edge_px(outline, flat[a : a + 500_000, :2])
            for a in range(0, len(flat), 500_000)
        ]
        or [np.zeros(0)]
    )
    whole, earlier = persistence(frames, counts, flat, float(fps), constants)
    return {"keys": keys, "frames": frames, "start": np.concatenate([[0], np.cumsum(counts)]), "frame": np.repeat(frames, counts),
            "x": flat[:, 0], "y": flat[:, 1], "score": flat[:, 2], "edge": edge,
            "pers3_whole_game": whole, "pers3_earlier_looks_only": earlier}  # fmt: skip


def probability(feats, weights, form="whole game") -> tuple[np.ndarray, np.ndarray]:
    """``(p, X)``: the probability of every find of ``feats`` and the model's inputs (columns as weights["features"])."""
    w = _weights(weights)
    if form not in w["forms"]:
        raise ValueError(f"form must be one of {list(w['forms'])}")
    c, edge = w["constants"], feats["edge"]
    pers = feats[
        "pers3_whole_game" if form == "whole game" else "pers3_earlier_looks_only"
    ]
    s = np.clip(feats["score"], *c["score_clip"])
    cols = {
        "logit_score": np.log(s / (1 - s)),
        "edge_100": np.clip(edge, *c["edge_clip_px"]) / 100,
        "beside": (edge < -c["line_px"]).astype(np.float64),
        "on_outline": (np.abs(edge) <= c["line_px"]).astype(np.float64),
        "log_pers3": np.log(pers + c["pers_eps"]),
    }
    X = np.column_stack([cols[name] for name in w["features"]])
    f = w["forms"][form]
    z = ((X - np.asarray(f["mean"])) / np.asarray(f["scale"])) @ np.asarray(
        f["coef"]
    ) + f["intercept"]
    return 1 / (1 + np.exp(-z)), X


def _weights(weights) -> dict:
    return (
        weights if isinstance(weights, dict) else json.loads(Path(weights).read_bytes())
    )


def rescore_with_features(finds, outline, weights, fps, form="whole game"):
    """``(rescored, features)``: ``features`` as ``features()`` gives them, with the model's inputs ``X`` (columns
    ``names``) and the probability ``p`` of every find added."""
    w = _weights(weights)
    feats = features(finds, outline, fps, w["constants"])
    p, X = probability(feats, w, form)
    plist = p.tolist()
    out = {
        k: [[r[0], r[1], plist[a + i], *r[3:]] for i, r in enumerate(finds[k])]
        for k, a in zip(feats["keys"], feats["start"][:-1], strict=True)
    }
    return out, feats | {"X": X, "names": list(w["features"]), "p": p}


def rescore(finds, outline, weights, fps, form="whole game") -> dict:
    """``finds`` with each find's score replaced by the probability that it is the ball."""
    return rescore_with_features(finds, outline, weights, fps, form)[0]


def on_scale_of(new: np.ndarray, old: np.ndarray) -> np.ndarray:
    """The values of ``old`` in the order of ``new``: its highest goes to the highest of ``new``; of equals the higher ``old`` first."""
    out = np.empty(len(old))
    out[np.lexsort((-old, -new))] = np.sort(old)[::-1]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("--game", required=True)
    ap.add_argument("--hare", type=Path, nargs="+", required=True)
    ap.add_argument("--segments", type=Path, required=True)
    ap.add_argument("--field", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--form", choices=FORMS, default=FORMS[0])
    ap.add_argument("--scale", choices=("probability", "hare"), default="probability")
    ap.add_argument("--other-model", action="store_true", help="the weights were fitted on the finds of another Hare and are used as they are; written into the files")  # fmt: skip
    ap.add_argument("--every-nth", type=int, default=1, help="as if the Hare had searched at the first look of each half and every nth after it only; the others come out empty")  # fmt: skip
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if len({f.name for f in a.hare}) != len(a.hare):
        raise SystemExit("refused: two files have the same name")
    weights = json.loads(a.weights.read_bytes())
    docs = {f: json.loads(f.read_bytes()) for f in a.hare}
    made = {d.get("source_sha256") for d in docs.values()}
    if a.game in weights["MUST_NOT_BE_USED_TO_JUDGE"] or made != {a.game}:
        raise SystemExit(f"refused: finds of {made}, weights fitted on {weights['fitted_on']}, asked for {a.game}")  # fmt: skip
    models = {d["onnx_sha256"] for d in docs.values()}
    if len(models) != 1:
        raise SystemExit("refused: finds of two models")
    if (models != {weights["hare_onnx_sha256"]}) != a.other_model:
        raise SystemExit("refused: the weights were fitted on another model's finds, or on this one's though --other-model is given")  # fmt: skip
    finds, left_out = join(a.hare), []
    if a.every_nth != 1:
        from training.experiments.hare import two_stage_finds  # noqa: PLC0415

        there = set(two_stage_finds.every_nth(sorted(finds), a.every_nth))
        left_out = [t for t in finds if t not in there]
        finds = {t: finds[t] for t in finds if t in there}
    parts = json.loads((a.segments / "game.json").read_bytes())["segments"]
    fps = sum(s["frames"] for s in parts) / sum(s["frames"] / s["fps"] for s in parts)
    outline = json.loads(a.field.read_bytes())["polygon"]
    begun = time.monotonic()
    new, feats = rescore_with_features(finds, outline, weights, fps, a.form)
    if a.scale == "hare":
        scores = on_scale_of(feats["p"], feats["score"]).tolist()
        for i, t in enumerate(sorted(new)):
            for k, f in enumerate(new[t], start=feats["start"][i]):
                f[2] = scores[k]
    took = time.monotonic() - begun
    new |= {t: [] for t in left_out}
    top = np.maximum.reduceat(feats["p"], feats["start"][:-1])
    print(f"{a.game}: {len(finds)} looks, {len(feats['p'])} finds scored in {took:.0f} s; probability of 0.05 or more at {int((feats['p'] >= 0.05).sum())} finds, at none of {int((top < 0.05).sum())} looks")  # fmt: skip
    a.out.mkdir(parents=True)
    note = {"weights_sha256": hashlib.sha256(a.weights.read_bytes()).hexdigest(), "fitted_on": weights["fitted_on"], "form": a.form, "scale": a.scale, "every_nth": a.every_nth, "fitted_on_model": weights["hare_onnx_sha256"], "seconds": round(took, 1)}  # fmt: skip
    for f, doc in docs.items():
        frames = {t: new[int(t)] for t in doc["frames"]}
        (a.out / f.name).write_text(json.dumps(doc | {"rescored": note, "frames": frames}, allow_nan=False))  # fmt: skip


if __name__ == "__main__":
    main()
