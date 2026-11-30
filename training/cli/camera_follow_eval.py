"""Camera-follow evaluation: replay the shipped selection on a cached candidate
dump, plan camera arms on the resulting trajectory, and score each arm.

Two subcommands:

- ``trajectory``: a ``fullgame_candidates`` dump (``part_*.pkl`` + ``meta.json``)
  + the game's ``game.json`` + an exported selector (.npz) -> ``trajectory.json``
  through ``video_grouper.pipeline.steps.ball_select._run_selection`` — the code
  the product runs, not a research fork.
- ``score``: a trajectory + game dir (+ optional human ``ball_labels.jsonl``) ->
  for each named arm (planner/refinement preset): ground-truth-free motion
  metrics (:mod:`training.world_model.camera_motion`) and, with labels, the
  planned-view containment of the labeled ball per depth band (far < 8 px
  expected ball diameter, mid 8-15, near > 15), each compared with the base arm
  by events (gap-64 clusters of labeled frames): event sign test + event
  bootstrap 95% CI of the frame-weighted difference.

CPU only. Every guard hard-fails.
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np

EVENT_GAP = 64
FAR_MAX_PX = 8.0
NEAR_MIN_PX = 15.0
VIEW_ASPECT = 1080.0 / 1920.0
CAPTURE_PX = 600.0


def _fail(msg: str) -> None:
    raise SystemExit(f"camera_follow_eval: {msg}")


def _load_game(game_dir: Path) -> dict:
    p = game_dir / "game.json"
    if not p.exists():
        _fail(f"missing {p}")
    gj = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
    if not gj.get("field_polygon") or not gj.get("segments"):
        _fail(f"{p}: needs field_polygon and segments")
    s0 = gj["segments"][0]
    if "w" not in s0 or "h" not in s0:
        _fail(f"{p}: segments[0] has no w/h")
    return gj


# ---------------------------------------------------------------------------
# Arms (named presets; see training/docs/EXPERIMENTS.md for the pre-registration)
# ---------------------------------------------------------------------------

_FAST = {"pan_smoothing_min": 0.08, "pan_smoothing_max": 0.24, "pitch_smoothing": 0.10}

ARMS: dict[str, tuple[dict, dict]] = {
    # name: (PlannerConfig overrides, RefineConfig kwargs)
    "base": ({}, {}),
    "zp05": ({}, {"smooth_s": 0.5}),
    "fzp05": (_FAST, {"smooth_s": 0.5}),
    "fzp10": (_FAST, {"smooth_s": 1.0}),
    "fzp06": (_FAST, {"smooth_s": 0.6}),
    "fzp075": (_FAST, {"smooth_s": 0.75}),
    "dz10": ({"deadzone_frac": 0.10}, {}),
    "fdz10zp05": ({**_FAST, "deadzone_frac": 0.10}, {"smooth_s": 0.5}),
    "fzp05cap": (
        _FAST,
        {"smooth_s": 0.5, "max_pan_degps": 25.0, "max_pan_accel_degps2": 25.0},
    ),
    "fdz10zp05cap": (
        {**_FAST, "deadzone_frac": 0.10},
        {"smooth_s": 0.5, "max_pan_degps": 25.0, "max_pan_accel_degps2": 25.0},
    ),
}

# Idea 2/3 arms: name -> (PlannerConfig overrides, RefineConfig kwargs, extras).
# extras: "group" = GroupBlendConfig kwargs (player-group safety net);
# "spread" = margin multiplier on the group's 10-90% x extent for the zoom.
# They need --players (and the trajectory's .picked.json sidecar).
# All on top of the shipped offline planner (fzp10, EXP-CAM-01); compare to "fzp10".
_NOPARK = {"park_s": 1e6}
_SM = {"smooth_s": 1.0}
GROUP_ARMS: dict[str, tuple[dict, dict, dict]] = {
    "grp": (_FAST, _SM, {"group": {}}),
    "grp_p30": (_FAST, _SM, {"group": {"min_prob": 0.30}}),
    "grp_nopark": (_FAST, _SM, {"group": _NOPARK}),
    "keep90": ({**_FAST, "keep_ball_frac": 0.9}, _SM, {}),
    "wide10": ({**_FAST, "zoom_scale": 0.99}, _SM, {}),
    "spread": ({**_FAST, "keep_ball_frac": 0.9}, _SM, {"spread": 1.4}),
    "grp_spread": ({**_FAST, "keep_ball_frac": 0.9}, _SM, {"group": {}, "spread": 1.4}),
}


def plan_arm(
    name: str,
    traj: list,
    *,
    src_w: int,
    src_h: int,
    fps: float,
    depth01: list | None,
    picked: dict | None = None,
    group: tuple | None = None,
) -> list[tuple[float, float, float]]:
    from video_grouper.inference.camera_planner import (
        GroupBlendConfig,
        PlannerConfig,
        RefineConfig,
        blend_with_group,
        plan_camera,
        refine_camera_path,
    )

    if name in ARMS:
        pc, rc = ARMS[name]
        extras: dict = {}
    elif name in GROUP_ARMS:
        pc, rc, extras = GROUP_ARMS[name]
    else:
        _fail(f"unknown arm {name!r} (known: {', '.join([*ARMS, *GROUP_ARMS])})")
    aim, keep, spread = traj, None, None
    if extras and group is None:
        _fail(f"arm {name} needs --players")
    if "group" in extras:
        if picked is None:
            _fail(f"arm {name} needs the trajectory's .picked.json sidecar")
        aim, _w = blend_with_group(
            traj,
            picked,
            group[0],
            src_w=src_w,
            fps=fps,
            config=GroupBlendConfig(**extras["group"]),
        )
        keep = traj
    if "spread" in extras:
        k = extras["spread"]
        spread = [
            None if e is None else (e[1] - e[0]) * k * 180.0 / src_w for e in group[1]
        ]
    plan = plan_camera(
        aim,
        src_w=src_w,
        src_h=src_h,
        depth01=depth01,
        config=replace(PlannerConfig(), fps=fps, **pc),
        spread_hfov=spread,
        keep_xy=keep,
    )
    if rc:
        plan = refine_camera_path(plan, src_w=src_w, fps=fps, config=RefineConfig(**rc))
    return plan


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def cluster_events(frames, gap: int = EVENT_GAP) -> list[list[int]]:
    ev: list[list[int]] = []
    for f in sorted(frames):
        if ev and f - ev[-1][-1] <= gap:
            ev[-1].append(f)
        else:
            ev.append([f])
    return ev


def contains(bx, by, cx, cy, hfov, src_w) -> bool:
    hw = src_w * (hfov / 180.0) / 2.0
    return abs(bx - cx) <= hw and abs(by - cy) <= hw * VIEW_ASPECT


def gt_bands(balls: dict[int, tuple[float, float]], polygon) -> dict[int, str]:
    from video_grouper.inference.world_geometry import build_field_geometry

    geom = build_field_geometry(np.asarray(polygon, float))
    if not geom.valid:
        _fail("field polygon fits no valid geometry")
    gs = sorted(balls)
    d = geom.expected_ball_diameter_px(np.asarray([balls[g] for g in gs], float))
    return {
        g: ("far" if v < FAR_MAX_PX else "near" if v > NEAR_MIN_PX else "mid")
        for g, v in zip(gs, d, strict=True)
    }


def frame_hits(
    plan, balls, src_w, span: tuple[int, int], g0: int = 0
) -> dict[int, tuple[bool, bool]]:
    """frame -> (contained, captured@600) for every labeled ball frame inside
    ``span`` = [first, last] populated trajectory frame (``plan[i]`` is source
    frame ``g0 + i``)."""
    out = {}
    for g, (bx, by) in balls.items():
        i = g - g0
        if span[0] <= g <= span[1] and 0 <= i < len(plan):
            cx, cy, h = plan[i]
            out[g] = (contains(bx, by, cx, cy, h, src_w), abs(bx - cx) <= CAPTURE_PX)
    return out


def paired(
    base: dict[int, bool], arm: dict[int, bool], frames: list[int], seed: int = 7
) -> dict:
    """Arm minus base over ``frames``: frame-mean difference, event sign test,
    event-bootstrap 95% CI (2000 resamples)."""
    evs = cluster_events(frames)
    if not evs:
        return {"n_frames": 0, "n_events": 0}
    d_ev = np.asarray([sum(arm[f] - base[f] for f in e) for e in evs], float)
    n_ev = np.asarray([len(e) for e in evs], float)
    wins = int((d_ev > 0).sum())
    losses = int((d_ev < 0).sum())
    n = wins + losses
    p_sign = (
        min(1.0, 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n)
        if n
        else 1.0
    )
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(evs), size=(2000, len(evs)))
    boot = d_ev[idx].sum(1) / n_ev[idx].sum(1)
    ev_base = [np.mean([base[f] for f in e]) for e in evs]
    ev_arm = [np.mean([arm[f] for f in e]) for e in evs]
    return {
        "n_frames": int(n_ev.sum()),
        "n_events": len(evs),
        "base": float(np.mean([base[f] for f in frames])),
        "arm": float(np.mean([arm[f] for f in frames])),
        # event-mean (each event weighs the same): the EXP-OP-31/33 convention
        "base_ev": float(np.mean(ev_base)),
        "arm_ev": float(np.mean(ev_arm)),
        "delta_ev": float(np.mean(ev_arm) - np.mean(ev_base)),
        "delta": float(d_ev.sum() / n_ev.sum()),
        "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "ev_wins": wins,
        "ev_losses": losses,
        "p_sign": float(p_sign),
        # per-event (n_frames, base hits, arm hits) for pooling across games
        "events": [
            [len(e), int(sum(base[f] for f in e)), int(sum(arm[f] for f in e))]
            for e in evs
        ],
    }


def pool_events(events: list[list[int]], seed: int = 7) -> dict:
    """Pooled comparison from per-event ``[n, base_hits, arm_hits]`` rows
    (events from several games): event-mean difference, event sign test,
    event-bootstrap 95% CI of the event-mean difference."""
    if not events:
        return {"n_events": 0}
    e = np.asarray(events, float)
    b, a = e[:, 1] / e[:, 0], e[:, 2] / e[:, 0]
    d = a - b
    wins, losses = int((d > 1e-12).sum()), int((d < -1e-12).sum())
    n = wins + losses
    p = (
        min(1.0, 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n)
        if n
        else 1.0
    )
    idx = np.random.default_rng(seed).integers(0, len(d), size=(4000, len(d)))
    boot = d[idx].mean(1)
    return {
        "n_events": len(d),
        "n_frames": int(e[:, 0].sum()),
        "base_ev": float(b.mean()),
        "arm_ev": float(a.mean()),
        "delta_ev": float(d.mean()),
        "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "ev_wins": wins,
        "ev_losses": losses,
        "p_sign": float(p),
    }


def cmd_pool(args: argparse.Namespace) -> None:
    reps = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.reports]
    arms = [a for a in reps[0]["arms"] if all(a in r["arms"] for r in reps)]
    out: dict = {"games": [r["game"] for r in reps], "arms": {}}
    print(f"pooled over {len(reps)} games: {', '.join(out['games'])}")
    for a in arms:
        cells = {}
        for band in ("far", "mid", "near", "all"):
            for metric in ("contain", "capture600"):
                ev = [
                    row
                    for r in reps
                    if "bands" in r["arms"][a]
                    for row in r["arms"][a]["bands"][band][metric].get("events", [])
                ]
                cells[f"{band}.{metric}"] = pool_events(ev)
        mot = {
            k: [r["arms"][a]["motion"][k] for r in reps]
            for k in reps[0]["arms"][a]["motion"]
        }
        out["arms"][a] = {"pooled": cells, "motion": mot}
        line = []
        for band in ("far", "mid", "near"):
            c = cells[f"{band}.contain"]
            if c["n_events"]:
                line.append(
                    f"{band}({c['n_events']}) {c['arm_ev']:.3f} {c['delta_ev']:+.3f} "
                    f"{c['ev_wins']}/{c['ev_losses']} p={c['p_sign']:.3f} "
                    f"[{c['ci95'][0]:+.3f},{c['ci95'][1]:+.3f}]"
                )
        print(f"  {a:14s} " + " | ".join(line))
    Path(args.out).write_text(json.dumps(out, indent=1))


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------


def cmd_trajectory(args: argparse.Namespace) -> None:
    from training.cli.build_selector_labels import load_fullgame_candidates
    from video_grouper.pipeline.steps.ball_select import (
        BallSelectStepConfig,
        _run_selection,
    )

    fg, gd = Path(args.fullgame_dir), Path(args.game_dir)
    if not (fg / "meta.json").exists():
        _fail(f"{fg}: no meta.json (not a fullgame_candidates dump)")
    if not Path(args.selector).exists():
        _fail(f"missing selector {args.selector}")
    gj = _load_game(gd)
    ef, cands, _meta = load_fullgame_candidates(fg)
    if len(ef) < 2:
        _fail(f"{fg}: {len(ef)} frames")
    art = {
        "schema": "candidates/2",
        "src_w": int(gj["segments"][0]["w"]),
        "src_h": int(gj["segments"][0]["h"]),
        "frames": {
            str(g): [
                [
                    float(r[0]),
                    float(r[1]),
                    float(r[2]),
                    None if args.drop_size or not r[3] else float(r[3]),
                ]
                for r in cands[g]
            ]
            for g in ef
        },
    }
    overrides = dict(kv.split("=", 1) for kv in args.set or [])
    cfg = BallSelectStepConfig(**overrides)
    with tempfile.TemporaryDirectory(dir=args.tmp_dir) as td:
        cpath, ppath = Path(td) / "candidates.json", Path(td) / "polygon.json"
        cpath.write_text(json.dumps(art))
        ppath.write_text(json.dumps({"polygon": gj["field_polygon"]}))
        diag: dict = {}
        n = _run_selection(
            str(cpath), str(ppath), args.out, cfg, args.selector, diag=diag
        )
    side = Path(args.out).with_suffix(".picked.json")
    side.write_text(
        json.dumps({str(g): round(p, 4) for g, p in diag["picked"].items()})
    )
    print(f"trajectory {fg.name}: {len(ef)} dump frames -> {n} populated -> {args.out}")


def cmd_score(args: argparse.Namespace) -> None:
    from training.data_prep.reference_label_dataset import (
        load_human_labels,
        seg_offsets,
    )
    from training.world_model.camera_motion import motion_metrics

    gd = Path(args.game_dir)
    gj = _load_game(gd)
    src_w, src_h = int(gj["segments"][0]["w"]), int(gj["segments"][0]["h"])
    fps = float(args.fps or gj.get("fps") or gj["segments"][0].get("fps") or 0)
    if fps <= 0:
        _fail(f"{gd}: no fps in game.json (top level or segments[0]); pass --fps")
    raw = json.loads(Path(args.trajectory).read_text(encoding="utf-8"))
    traj = [tuple(p) if p is not None else None for p in raw]
    if sum(p is not None for p in traj) < 2:
        _fail(f"{args.trajectory}: fewer than 2 populated frames")
    poly = np.asarray(gj["field_polygon"], float)
    y_near, y_far = float(np.mean(poly[0:5, 1])), float(np.mean(poly[5:10, 1]))
    span = max(y_near - y_far, 1e-6)
    depth01 = [
        None if p is None else float(np.clip((p[1] - y_far) / span, 0, 1)) for p in traj
    ]
    balls: dict = {}
    bands: dict = {}
    if args.ball_labels:
        balls, _nv = load_human_labels(args.ball_labels, seg_offsets(gj["segments"]))
        if not balls:
            _fail(f"{args.ball_labels}: no ball labels map onto this game")
        bands = gt_bands(balls, gj["field_polygon"])
    picked = None
    side = Path(args.trajectory).with_suffix(".picked.json")
    if side.exists():
        picked = {
            int(g): float(p)
            for g, p in json.loads(side.read_text(encoding="utf-8")).items()
        }
    group = None
    if args.players:
        from video_grouper.inference.camera_planner import player_groups

        pj = json.loads(Path(args.players).read_text(encoding="utf-8"))
        if pj.get("schema") != "players/1":
            _fail(f"{args.players}: not a players/1 artifact")
        group = player_groups(
            {int(g): b for g, b in pj["frames"].items()},
            gj["field_polygon"],
            len(traj),
        )
        n_g = sum(c is not None for c in group[0])
        print(f"player groups: {n_g}/{len(traj)} frames covered")
    arms = args.arms or list(ARMS)
    if args.base not in arms:
        arms = [args.base, *arms]
    report: dict = {"game": gd.name, "fps": fps, "src_w": src_w, "arms": {}}
    hits: dict = {}
    plans: dict = {}
    for a in arms:
        plan = plan_arm(
            a,
            traj,
            src_w=src_w,
            src_h=src_h,
            fps=fps,
            depth01=depth01,
            picked=picked,
            group=group,
        )
        plans[a] = plan
        report["arms"][a] = {"motion": motion_metrics(plan, traj, src_w=src_w, fps=fps)}
        if balls:
            pop = [i for i, p in enumerate(traj) if p is not None]
            hits[a] = frame_hits(plan, balls, src_w, (pop[0], pop[-1]))
    if balls:
        covered = sorted(hits[args.base])
        for a in arms:
            per = {}
            for band in ("far", "mid", "near", "all"):
                fr = [g for g in covered if band == "all" or bands[g] == band]
                per[band] = {
                    "contain": paired(
                        {g: hits[args.base][g][0] for g in fr},
                        {g: hits[a][g][0] for g in fr},
                        fr,
                    ),
                    "capture600": paired(
                        {g: hits[args.base][g][1] for g in fr},
                        {g: hits[a][g][1] for g in fr},
                        fr,
                    ),
                }
            report["arms"][a]["bands"] = per
    if args.save_plans:
        from video_grouper.inference.camera_planner import save_camera_path

        sd = Path(args.save_plans)
        sd.mkdir(parents=True, exist_ok=True)
        for a, plan in plans.items():
            save_camera_path(
                sd / f"{gd.name}.{a}.campath.json",
                plan,
                g_start=0,
                src_w=src_w,
                src_h=src_h,
                fps=fps,
            )
    Path(args.out).write_text(json.dumps(report, indent=1))
    _print(report, args.base)


def _f(x, spec=".3f") -> str:
    return "-" if x is None else format(x, spec)


def _print(rep: dict, base: str) -> None:
    print(f"== {rep['game']}  ({rep['fps']:g} fps)")
    keys = (
        "vel_std",
        "acc_std",
        "acc_p95",
        "jerk_p95",
        "reversals_per_min",
        "idle_ratio",
        "zoom_rate_p95",
        "lag_s",
    )
    print(f"{'arm':14s} " + " ".join(f"{k[:10]:>10s}" for k in keys))
    for a, r in rep["arms"].items():
        m = r["motion"]
        print(f"{a:14s} " + " ".join(f"{_f(m[k], '.2f'):>10s}" for k in keys))
    if any("bands" in r for r in rep["arms"].values()):
        print(f"containment vs ball GT (arm - {base}; events w/l; 95% CI)")
        for a, r in rep["arms"].items():
            cells = []
            for b in ("far", "mid", "near"):
                c = r["bands"][b]["contain"]
                if not c.get("n_events"):
                    cells.append(f"{b}: -")
                    continue
                cells.append(
                    f"{b}({c['n_events']}ev/{c['n_frames']}f) ev {c['arm_ev']:.3f} "
                    f"{c['delta_ev']:+.3f} fr {c['arm']:.3f} {c['delta']:+.3f} "
                    f"{c['ev_wins']}/{c['ev_losses']} "
                    f"[{c['ci95'][0]:+.3f},{c['ci95'][1]:+.3f}]"
                )
            print(f"  {a:14s} " + " | ".join(cells))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="camera_follow_eval", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("trajectory", help="cached dump -> shipped selection")
    t.add_argument("--fullgame-dir", required=True)
    t.add_argument("--game-dir", required=True)
    t.add_argument("--selector", required=True, help="exported selector .npz")
    t.add_argument("--out", required=True)
    t.add_argument("--tmp-dir", default=None)
    t.add_argument(
        "--drop-size",
        action="store_true",
        help="drop the observed blob size from candidates (the July research "
        "replays ran without it; used only to reproduce their numbers)",
    )
    t.add_argument(
        "--set",
        action="append",
        metavar="KEY=VALUE",
        help="BallSelectStepConfig override (repeatable)",
    )
    t.set_defaults(fn=cmd_trajectory)
    s = sub.add_parser("score", help="plan arms on a trajectory and score them")
    s.add_argument("--trajectory", required=True)
    s.add_argument("--game-dir", required=True)
    s.add_argument("--ball-labels", default=None)
    s.add_argument("--arms", nargs="*", default=None)
    s.add_argument("--base", default="base")
    s.add_argument("--fps", type=float, default=None)
    s.add_argument("--save-plans", default=None, help="dir for campath artifacts")
    s.add_argument("--players", default=None, help="players/1 artifact (idea 2/3 arms)")
    s.add_argument("--out", required=True, help="report JSON")
    s.set_defaults(fn=cmd_score)
    p = sub.add_parser("pool", help="pool score reports across games")
    p.add_argument("--reports", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_pool)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
