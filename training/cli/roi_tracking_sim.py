"""What windowed ("smart") ball detection costs in accuracy, replayed over full-frame dumps.

The full-frame detector covers the whole 8K field band (60 box tiles or 4 heatmap band tiles)
on every sampled frame. The smart policy runs the detector on the full frame only on a rescan,
and in between only on a small window around the ball's predicted position. Both detector
families are local (a fully-convolutional heatmap, per-tile box detectors), so detecting
inside a window yields the full-frame candidates that lie inside it. That lets this tool replay
any policy over an existing full-frame candidate dump (``dump_game_candidates``, at the
production stride) with no GPU: per frame, keep only the candidates the policy's inference
would have produced, then score the production tracker (``track_ball``) over them against
human GT in meters, the same way ``eval_detector`` does (same in-field and size gates, nearest
sampled frame within the stride, far = expected apparent ball < 8 px).

Policy (causal: it decides each frame's window from past frames only):

* **scan** (full frame) when there is no track, every ``rescan`` sampled frames, and after a
  loss.
* **track**: a ``window`` x ``window`` source-px square centred on the constant-velocity
  prediction. The best in-window candidate scoring at least ``conf`` updates the track.
  ``max_miss`` sampled frames in a row without one is a loss, which triggers a scan on the
  next frame; meanwhile the prediction coasts.
* On a scan the track keeps its in-window pick unless a full-frame candidate beats it by more
  than ``switch_margin``, so a rescan doesn't hop onto a brighter static distractor.

Each policy's compute is reported as the share of sampled frames that were scans, which is
what ``device_bench`` per-tile timings turn into time per hour of video. Windowed heatmap
crops lose border context, which this approximation does not model (candidates within 16 px
of the window edge are dropped to stand in for it).

    python -m training.cli.roi_tracking_sim --dump-dir G:/.../fair0530_hn4s4 \
        --game-dir "F:/Heat_2012s/2026.05.30 - vs Fairport (away)" --out sim.jsonl
"""

from __future__ import annotations

import argparse
import itertools
import json
import pickle
from pathlib import Path

import numpy as np

EDGE_PX = 16.0
FAR_PX = 8.0
RADII = (5, 10, 15)


def load_dump(dump_dir: Path) -> tuple[dict[int, list], int]:
    meta = json.loads((dump_dir / "meta.json").read_text())
    cands: dict[int, list] = {}
    for p in meta["parts"]:
        with open(dump_dir / p, "rb") as fh:
            cands.update(pickle.load(fh))
    return cands, int(meta["params"]["stride"])


def gate(cands: dict[int, list], geom, *, thr=0.1, top_k=24, margin=120.0, ratio=3.0):
    """eval_detector's candidate gates: score floor, top-k, in-field support, size.

    Each frame's candidates go through the geometry in one batch."""
    from video_grouper.inference.ball_tracker import Candidate  # noqa: PLC0415

    out: dict[int, list] = {}
    for f, rows in cands.items():
        top = [
            r for r in sorted(rows, key=lambda r: -r[2])[:top_k] if float(r[2]) >= thr
        ]
        if not top:
            out[f] = []
            continue
        xy = np.asarray([(float(r[0]), float(r[1])) for r in top], float)
        sizes = [float(r[3]) if len(r) > 3 and r[3] is not None else None for r in top]
        support = geom.is_in_support(xy, margin_px=margin)
        need = [i for i, d in enumerate(sizes) if d is not None and support[i]]
        exp = np.zeros(len(top))
        if need:
            exp[need] = geom.expected_ball_diameter_px(xy[need])
        keep = []
        for i, r in enumerate(top):
            d = sizes[i]
            if not bool(support[i]):
                continue
            if d is not None and exp[i] > 0 and d > ratio * float(exp[i]):
                continue
            keep.append(
                Candidate(
                    x=float(xy[i, 0]), y=float(xy[i, 1]), score=float(r[2]), size_px=d
                )
            )
        out[f] = keep
    return out


def run_policy(
    ef,
    frames,
    stride,
    *,
    window,
    rescan,
    conf,
    max_miss,
    switch_margin,
    k=1,
    on_loss="any",
):
    """Replay one policy with up to ``k`` tracked hypotheses (one window each).

    Returns (visible candidates per frame, per-frame 'scan' flags, windows per frame)."""
    hyps: list[dict] = []
    since = 10**9
    prev_f = None
    vis_all, scans, nwin = [], [], []
    half = window / 2.0 - EDGE_PX

    def inside(c, p):
        return abs(c.x - p[0]) <= half and abs(c.y - p[1]) <= half

    lost = False
    for f in ef:
        steps = 1.0 if prev_f is None else (f - prev_f) / stride
        if (
            prev_f is not None and f - prev_f > 8 * stride
        ):  # active-play gap: start over
            hyps = []
        prev_f = f
        cs = frames[f]
        for h in hyps:
            h["pred"] = h["pos"] + h["vel"] * steps
        scan = not hyps or lost or since >= rescan
        if scan:
            since = 1
            vis = cs
        else:
            since += 1
            vis = [c for c in cs if any(inside(c, h["pred"]) for h in hyps)]
        lost = False
        used: set[int] = set()
        for h in hyps:
            loc = [c for c in vis if inside(c, h["pred"]) and id(c) not in used]
            best = max(loc, key=lambda c: c.score) if loc else None
            if best is not None and best.score >= conf:
                used.add(id(best))
                p = np.asarray([best.x, best.y], float)
                h["vel"] = 0.5 * h["vel"] + 0.5 * (p - h["pos"]) / max(steps, 1.0)
                h["pos"], h["miss"], h["score"] = p, 0, best.score
            else:
                h["pos"], h["miss"] = h["pred"], h["miss"] + 1
        before = len(hyps)
        hyps = [h for h in hyps if h["miss"] < max_miss]
        # "any": a dropped hypothesis forces a rescan next frame; "all": only an empty track
        # does (the interval rescan still refreshes the set)
        lost = len(hyps) < before if on_loss == "any" else not hyps
        if scan:
            # new hypotheses from the strongest full-frame candidates no window covers yet;
            # a candidate that beats the weakest track by switch_margin replaces it
            for c in sorted(cs, key=lambda c: -c.score):
                if c.score < conf or id(c) in used:
                    continue
                if any(inside(c, h["pos"]) for h in hyps):
                    continue
                h_new = {
                    "pos": np.asarray([c.x, c.y], float),
                    "vel": np.zeros(2),
                    "miss": 0,
                    "score": c.score,
                }
                if len(hyps) < k:
                    hyps.append(h_new)
                else:
                    wi = min(range(len(hyps)), key=lambda i: hyps[i]["score"])
                    if c.score > hyps[wi]["score"] + switch_margin:
                        hyps[wi] = h_new
                    else:
                        break
        vis_all.append(vis)
        scans.append(scan)
        nwin.append(0 if scan else len(hyps))
    return vis_all, scans, nwin


def score(ef, vis, stride, gaps, geom, balls, depth=None):
    from video_grouper.inference.ball_tracker import track_ball  # noqa: PLC0415

    track = track_ball(vis, geom, frame_gaps=gaps)
    fidx = {f: i for i, f in enumerate(ef)}
    efa = np.asarray(ef)
    rows = []
    for g, gt in balls.items():
        j = int(np.searchsorted(efa, g))
        near = min(
            (efa[k] for k in (j - 1, j) if 0 <= k < len(efa)),
            key=lambda f: abs(f - g),
            default=None,
        )
        if near is None or abs(near - g) > stride:
            continue
        i = fidx[int(near)]
        gw = geom.image_to_world(np.asarray([gt], float))[0]
        # a frame the tracker gives no estimate for is a miss, not a dropped truth point: the
        # denominator is the same for every arm on the same frames
        tw = (
            geom.image_to_world(np.asarray([track[i]], float))[0]
            if i in track
            else np.asarray([np.inf, np.inf])
        )
        size = float(geom.expected_ball_diameter_px(np.asarray([gt], float))[0])
        ce = None
        if vis[i]:
            cw = geom.image_to_world(np.asarray([(c.x, c.y) for c in vis[i]], float))
            ce = float(np.min(np.linalg.norm(cw - gw, axis=1)))
        dep = depth(gt) if depth else None
        rows.append((size, float(np.linalg.norm(tw - gw)), ce, dep))

    def hits(errs):
        """Shares for display; integer hit counts (``h<r>``) and ``n`` for every decision."""
        if not errs:
            return (
                {f"R{r}": None for r in RADII} | {f"h{r}": 0 for r in RADII} | {"n": 0}
            )
        e = np.asarray(errs)
        return (
            {f"R{r}": round(float((e <= r).mean()), 3) for r in RADII}
            | {f"h{r}": int((e <= r).sum()) for r in RADII}
            | {"n": len(e)}
        )

    bands = [
        ("all", rows),
        ("near", [r for r in rows if r[0] >= FAR_PX]),
        ("far", [r for r in rows if r[0] < FAR_PX]),
    ]
    if depth:
        # by field depth (0 = far line, 1 = near), thirds of the near-to-far line
        bands += [
            ("depth_near", [r for r in rows if r[3] >= 2 / 3]),
            ("depth_mid", [r for r in rows if 1 / 3 <= r[3] < 2 / 3]),
            ("depth_far", [r for r in rows if r[3] < 1 / 3]),
        ]
    res = {}
    for band, rr in bands:
        res[band] = {
            "track": hits([r[1] for r in rr]),
            "ceiling": hits([r[2] if r[2] is not None else 1e9 for r in rr]),
        }
    res["gt_total"] = len(balls)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dump-dir", required=True, help="dump_game_candidates output dir")
    ap.add_argument(
        "--game-dir", required=True, help="dir with game.json + ball_labels.jsonl"
    )
    ap.add_argument("--windows", type=int, nargs="+", default=[560, 1120, 1680])
    ap.add_argument("--rescans", type=int, nargs="+", default=[5, 10, 20, 40])
    ap.add_argument("--confs", type=float, nargs="+", default=[0.3, 0.5])
    ap.add_argument("--max-miss", type=int, nargs="+", default=[2])
    ap.add_argument(
        "--on-loss", nargs="+", default=["any", "all"], choices=("any", "all")
    )
    ap.add_argument(
        "--ks", type=int, nargs="+", default=[1, 3, 6], help="hypotheses (windows)"
    )
    ap.add_argument("--switch-margin", type=float, default=0.15)
    ap.add_argument(
        "--gt-pad",
        type=int,
        default=100,
        help="score only sampled frames within this many source frames of a GT label "
        "(keeps the tracker run short); the policy itself runs over the whole dump",
    )
    ap.add_argument("--out", default=None, help="append one JSON line per policy")
    ap.add_argument(
        "--no-full", action="store_true", help="skip the full-frame baseline row"
    )
    a = ap.parse_args()

    from training.data_prep import reference_label_dataset as dd  # noqa: PLC0415
    from video_grouper.inference.world_geometry import (
        build_field_geometry,  # noqa: PLC0415
    )

    gd = Path(a.game_dir)
    gj = json.loads((gd / "game.json").read_text(encoding="utf-8", errors="ignore"))
    geom = build_field_geometry(np.asarray(gj["field_polygon"], float))
    if not geom.valid:
        raise SystemExit("game geometry has no valid homography")
    # truth = a person's labels only (game files also hold model-sourced rows), through the
    # exclusion list like every other truth path (DECISIONS 2026-12-05 (g))
    ex = dd.TargetExclusions()
    offs = dd.seg_offsets(gj["segments"])
    balls, _ = dd.load_human_labels(
        gd / "ball_labels.jsonl",
        offs,
        src="human",
        exclusions=ex,
        game_id=gj["game_id"],
    )
    balls = ex.drop_final_labels(gj["game_id"], offs, balls)
    print(json.dumps({"exclusions": ex.summary()}), flush=True)
    if not balls:
        raise SystemExit("no human ball labels")
    raw, stride = load_dump(Path(a.dump_dir))
    frames = gate(raw, geom)
    ef = sorted(frames)
    lo, hi = ef[0], ef[-1]
    balls = {g: xy for g, xy in balls.items() if lo <= g <= hi}
    if not balls:
        raise SystemExit("no human GT inside the dump's frame range")
    gtf = np.asarray(sorted(balls))

    def near_gt(f):
        j = int(np.searchsorted(gtf, f))
        return any(
            0 <= k < len(gtf) and abs(gtf[k] - f) <= a.gt_pad for k in (j - 1, j)
        )

    keep = [i for i, f in enumerate(ef) if near_gt(f)]
    print(
        f"{gj['game_id']}: {len(ef)} sampled frames (stride {stride}), {len(balls)} GT, "
        f"{len(keep)} frames scored",
        flush=True,
    )

    def evaluate(name, vis, scans, params, nwin=None):
        sub_ef = [ef[i] for i in keep]
        sub_vis = [vis[i] for i in keep]
        gaps = [stride] + [sub_ef[i] - sub_ef[i - 1] for i in range(1, len(sub_ef))]
        res = score(sub_ef, sub_vis, stride, gaps, geom, balls)
        row = {
            "game": gj["game_id"],
            "policy": name,
            **params,
            "scan_frac": round(float(np.mean(scans)), 4),
            "scan_frac_scored": round(float(np.mean([scans[i] for i in keep])), 4),
            "windows_per_track_frame": round(
                float(np.mean([n for n, sc in zip(nwin, scans, strict=True) if not sc]))
                if nwin and not all(scans)
                else 0.0,
                3,
            ),
            **{
                f"{b}_{k}_R{r}": res[b][k][f"R{r}"]
                for b in ("all", "near", "far")
                for k in ("track", "ceiling")
                for r in RADII
            },
            "n_all": res["all"]["track"]["n"],
            "n_far": res["far"]["track"]["n"],
            "gt_total": res["gt_total"],
        }
        row["exclusions"] = ex.summary()  # the list this truth was read under
        print(json.dumps(row), flush=True)
        if a.out:
            with open(a.out, "a") as fh:
                fh.write(json.dumps(row) + "\n")

    if not a.no_full:
        evaluate("full", [frames[f] for f in ef], [True] * len(ef), {})
    for w, rs, cf, mm, k, ol in itertools.product(
        a.windows, a.rescans, a.confs, a.max_miss, a.ks, a.on_loss
    ):
        vis, scans, nwin = run_policy(
            ef,
            frames,
            stride,
            window=w,
            rescan=rs,
            conf=cf,
            max_miss=mm,
            switch_margin=a.switch_margin,
            k=k,
            on_loss=ol,
        )
        evaluate(
            "smart",
            vis,
            scans,
            {
                "window": w,
                "rescan": rs,
                "conf": cf,
                "max_miss": mm,
                "k": k,
                "on_loss": ol,
            },
            nwin,
        )


if __name__ == "__main__":
    main()
