"""Replay the LEARNED selector over a FULL-GAME candidate dump — the integration eval.

This is where the three 2026-07-06 threads meet: learned listwise emission
(EXP-BALL-29) x physical transitions (EXP-BALL-32) x aerial bridge/ballistic cone
(EXP-BALL-30/31) — over an entire game instead of label-span eval dumps (which are
too short to contain a flight, so they cannot exercise the aerial machinery).

Scores each config against the game's consolidated human labels (R15 by band +
run-structure continuity + raw-teleport count).

    python -m training.cli.replay_fullgame \
      --net G:/ballresearch/selector/selector_v4.pt \
      --fullgame-dir G:/ballresearch/selector/fullgame_heldout/heat__2026.05.31_vs_Spencerport_gold_2_away \
      --game-dir "F:/Heat_2012s/2026.05.31 - vs Spencerport gold 2 (away)" \
      --phys-sigma-px 0 5 --bridge-w 0 1
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

# Game dirs flagged eval-only: a substring match against the lowercased game dir, so
# "spencerport" flags EVERY Spencerport game (not only 05.31) and "2026.06.15" flags any game
# dated 2026.06.15 (Irondequoit 06.15). Spencerport 05.31 + Irondequoit 06.15 are the held-out
# eval games for the selector work (EXP-BALL-20 onward); before that, Irondequoit 06.15's
# human labels were training data in the 2026-06-26 recall run (EXP-BALL-14).
# "irondequoit" alone is NOT a held-out token — Irondequoit 06.04 is a legitimate
# training game.
HELD_OUT_TOKENS = ("spencerport", "2026.06.15")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True)
    ap.add_argument("--fullgame-dir", required=True)
    ap.add_argument("--game-dir", required=True)
    ap.add_argument("--emission-weight", type=float, default=1.0)
    ap.add_argument(
        "--alpha",
        type=float,
        default=0.0,
        help="hand-tuned detector-score emission term (hybrid with the learned prior)",
    )
    ap.add_argument(
        "--static-w",
        type=float,
        default=0.0,
        help="hand-tuned static-persistence emission term (hybrid)",
    )
    ap.add_argument("--miss-cost", type=float, default=0.9)
    ap.add_argument(
        "--oob-w",
        nargs="+",
        type=float,
        default=[0.0],
        help="out-of-bounds pin weights to sweep (0 = off)",
    )
    ap.add_argument("--pnone-scale", type=float, default=None)
    ap.add_argument("--bridge-w", nargs="+", type=float, default=[0.0, 1.0])
    ap.add_argument("--phys-sigma-px", nargs="+", type=float, default=[0.0, 5.0])
    ap.add_argument("--far-px", type=float, default=8.0)
    ap.add_argument("--out", default=None, help="also write a JSON report here")
    args = ap.parse_args()

    from training.cli.dump_game_candidates import load_fullgame_candidates
    from training.cli.sweep_tracker import continuity_line, track_continuity
    from training.data_prep import game_sidecars as dd
    from training.models.selector_net import load_selector, pack_frames, predict_probs
    from training.world_model.geometry import build_field_geometry
    from training.world_model.reranker import RerankConfig, kalman_smooth, rerank
    from training.world_model.selector_features import build_features
    from training.world_model.tbd import Candidate

    gd = Path(args.game_dir)
    ef, cands, _meta = load_fullgame_candidates(Path(args.fullgame_dir))
    gj = json.loads((gd / "game.json").read_text(encoding="utf-8", errors="ignore"))
    seg0 = next(s for s in gj["segments"] if s.get("frames"))
    geom = build_field_geometry(
        np.asarray(gj["field_polygon"], float),
        image_size=(int(seg0["w"]), int(seg0["h"])),
    )
    if not geom.valid:
        raise SystemExit("field polygon does not fit a valid homography")
    offs = dd.seg_offsets(gj["segments"])
    hb, _hn = (
        dd.load_human_labels(gd / "ball_labels.jsonl", offs)
        if (gd / "ball_labels.jsonl").exists()
        else ({}, set())
    )
    frames = [
        [Candidate(x=x, y=y, score=s, size_px=None) for (x, y, s, _z) in cands[g]]
        for g in ef
    ]
    gaps = [1] + [ef[i] - ef[i - 1] for i in range(1, len(ef))]

    net, keep = load_selector(args.net)
    feats = [x[:, keep] for x in build_features(frames, geom, ef=ef)]
    packed, mask = pack_frames(feats)
    probs = predict_probs(net, packed, mask)
    w = args.emission_weight
    priors = [
        w * -np.log(np.maximum(probs[i, : len(fr)], 1e-6)) if fr else np.zeros(0)
        for i, fr in enumerate(frames)
    ]
    mc_list = None
    if args.pnone_scale is not None:
        mc_list = [
            float(args.pnone_scale * w * -np.log(max(float(probs[i, -1]), 1e-6)))
            for i in range(len(frames))
        ]

    def wpt(p):
        return geom.image_to_world(np.asarray([p], float))[0]

    is_eval_only = any(t in str(gd).lower() for t in HELD_OUT_TOKENS)
    print(
        f"{gd.name}: {len(ef)} frames, {len(hb)} human labels"
        f"{' [HELD-OUT: eval-only]' if is_eval_only else ''}"
    )
    report = []
    base = replace(
        RerankConfig(),
        alpha=args.alpha,
        static_w=args.static_w,
        motion_w=0.0,
        miss_cost=args.miss_cost * w,
    )
    import itertools

    for phys, bw, ow in itertools.product(
        args.phys_sigma_px, args.bridge_w, args.oob_w
    ):
        if True:
            cfg = replace(base, phys_sigma_px=phys, bridge_w=bw, oob_w=ow)
            sel = rerank(
                frames,
                geom,
                frame_gaps=gaps,
                priors=priors,
                miss_costs=mc_list,
                config=cfg,
            )
            track = kalman_smooth(sel, geom)
            sk = sorted(sel)
            tele = sum(
                1
                for a, b in zip(sk, sk[1:], strict=False)
                if ef[b] - ef[a] <= 24
                and float(np.linalg.norm(wpt(sel[b]) - wpt(sel[a])))
                / max(ef[b] - ef[a], 1)
                > 2.5
            )
            ef_arr = np.asarray(ef, int)
            hits = {"near": [0, 0], "far": [0, 0]}
            for g, xy in hb.items():
                k = int(np.searchsorted(ef_arr, g))
                opts = [j for j in (k - 1, k) if 0 <= j < len(ef_arr)]
                i = min(opts, key=lambda j: abs(int(ef_arr[j]) - g))
                if abs(int(ef_arr[i]) - g) > 4 or i not in track:
                    continue
                size = float(geom.expected_ball_diameter_px(np.asarray([xy], float))[0])
                band = "far" if size < args.far_px else "near"
                hits[band][1] += 1
                if float(np.linalg.norm(wpt(track[i]) - wpt(xy))) <= 15.0:
                    hits[band][0] += 1
            cont = track_continuity(track, ef, hb, geom, stride=8)
            n_n, n_f = hits["near"], hits["far"]
            row = {
                "phys": phys,
                "bridge": bw,
                "near": n_n[0] / max(n_n[1], 1),
                "far": n_f[0] / max(n_f[1], 1),
                "teleports": tele,
                "miss_frames": len(ef) - len(sel),
                "continuity": cont,
            }
            report.append(row)
            print(
                f"  phys={phys} br={bw} oob={ow}: NEAR {row['near']:.3f} ({n_n[1]}) "
                f"FAR {row['far']:.3f} ({n_f[1]}) | teleports {tele} "
                f"miss {row['miss_frames']}"
            )
            print("      " + continuity_line(cont))
    if args.out:
        Path(args.out).write_text(json.dumps(report, default=str))


if __name__ == "__main__":
    main()
