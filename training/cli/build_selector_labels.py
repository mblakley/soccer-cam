"""Selection-level reference_labeling labels: which of OUR candidates is the game ball, per frame.

The prior reference_labeling trained the DETECTOR on reference_model positions — the component that was
already good enough. This builds supervision for the SELECTOR instead: run the validated
reference_model (AutoCam detections -> our ``track_ball``, human labels anchoring/overriding) over a
game, then snap each reference_model position onto OUR detector's candidate dump. Output, per dump
eval-frame: "candidate j is the game ball" / "none visible" / (skip = can't supervise).

Noise handling (reference_model errors cluster at its track-loss events):
- frames within ``--stability-k`` dump steps of a reference_model DISCONTINUITY (coverage gap or a
  world-space jump) are dropped;
- human ``ball`` frames get ``--gold-weight``; human ``not_visible`` frames label "none";
- frames where the reference_model exists but no candidate is within ``--snap-m`` are SKIPPED
  (our detector missed — that's a ceiling problem, not selection supervision);
- active-play gating via game.json ``game_state`` (warm-up/halftime reference_model noise).

    python -m training.cli.build_selector_labels \
      --dump G:/ballresearch/selector/cands_cleveland_hn2.pkl \
      --game-dir "F:/Flash_2013s/2026.05.09 - vs Cleveland Force SC White (home)" \
      --out G:/ballresearch/selector/sel_labels_cleveland.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np

# a person's label anchors the nearest grid frame within this many source frames
GOLD_TOL = 4


TRUTH_FILE = "ball_labels.jsonl"


def human_truth_record(game_dir) -> dict:
    """``{"file", "sha256"}`` of a game's human truth (its ``ball_labels.jsonl``; sha256 None
    when it has none), plus ``_bytes``, the bytes hashed, for the caller to parse. What
    selector labels record, and their consumers re-check."""
    p = Path(game_dir) / TRUTH_FILE
    if not p.is_file():
        return {"file": TRUTH_FILE, "sha256": None}
    raw = p.read_bytes()
    return {
        "file": TRUTH_FILE,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "_bytes": raw,
    }


def human_frames_off_grid(ef, balls, novis, play_ranges) -> list[int]:
    """Person-labelled frames in active play that the dump does not hold exactly (sorted):
    every ball frame and every not-visible frame, wherever it lies (one before the first ball
    click included), so no in-play verdict can be off the grid."""
    grid = {int(g) for g in ef}

    def in_play(g: int) -> bool:
        return any(lo <= g < hi for lo, hi in play_ranges) if play_ranges else True

    need = {int(g) for g in balls} | {int(g) for g in novis}
    return sorted(g for g in need if in_play(g) and g not in grid)


def snap_reference_model_to_candidates(
    ef: list[int],
    cands: dict[int, list[tuple]],
    reference_model: dict[int, tuple[float, float]],
    human_balls: dict[int, tuple[float, float]],
    human_novis: set[int],
    geom,
    play_ranges: list[tuple[int, int]],
    *,
    snap_m: float = 2.0,
    stability_k: int = 3,
    jump_m_per_frame: float = 12.0,
    gap_frames: int = 12,
    gold_weight: float = 20.0,
    interp_max_span: int = 8,
    gold_tol: int = GOLD_TOL,
) -> tuple[dict[int, tuple[int, float]], dict]:
    """Return ``({ef_index: (cand_index | -1 for none, weight)}, stats)``.

    Frames not in the mapping carry NO supervision (unknown). Discontinuity = reference_model
    coverage gap > ``gap_frames`` source frames, or world jump > ``jump_m_per_frame`` *
    frame-gap between consecutive reference_model frames; labels within ``stability_k`` dump
    steps of one are dropped (unless human-anchored — gold is exempt).

    The reference_model lives on the detection grid (the marathon ran ``--stride 4``, phase
    ``0 mod 4``) while the dump's ``ef`` grid is phased by the GT span start — the two
    grids need not intersect AT ALL (they didn't on Cleveland: 0/1501). So the reference_model
    position at ``g`` is linearly INTERPOLATED between its neighbouring reference_model frames
    when they bracket ``g`` within ``interp_max_span`` source frames (a ball moves
    <~0.7 m/frame, so a few frames of lerp stays well inside ``snap_m``).
    """
    stats = {
        "ball": 0,
        "none": 0,
        "gold": 0,
        "skip_unstable": 0,
        "skip_missed": 0,
        "skip_nocover": 0,
        "skip_outofplay": 0,
    }
    in_play = (
        (lambda g: any(lo <= g < hi for lo, hi in play_ranges))
        if play_ranges
        else (lambda g: True)
    )

    # reference_model discontinuities in GLOBAL frame space
    tg = sorted(set(reference_model))
    tw = (
        geom.image_to_world(np.asarray([reference_model[g] for g in tg], float))
        if tg
        else np.zeros((0, 2))
    )
    bad_globals: set[int] = set()
    for i in range(1, len(tg)):
        dg = tg[i] - tg[i - 1]
        jump = float(np.linalg.norm(tw[i] - tw[i - 1]))
        if dg > gap_frames or jump > jump_m_per_frame * dg:
            bad_globals.update((tg[i - 1], tg[i]))
    stride = int(np.median(np.diff(ef))) if len(ef) > 1 else 1
    pad = stability_k * stride

    # Human labels sit on ARBITRARY frames (Cleveland: all ≡4 mod 8 -> ZERO exact hits
    # on a stride-8 grid). Anchor each human label at its NEAREST grid frame within
    # ``gold_tol`` (a ball moves <~0.7 m/frame, so the human xy stays inside snap_m).
    ef_arr = np.asarray(ef, int)

    def nearest_grid(g_h: int) -> int | None:
        i = int(np.searchsorted(ef_arr, g_h))
        best, bd = None, gold_tol + 1
        for j in (i - 1, i):
            if 0 <= j < len(ef_arr):
                d = abs(int(ef_arr[j]) - g_h)
                if d < bd:
                    best, bd = int(ef_arr[j]), d
        return best if bd <= gold_tol else None

    gold_at: dict[int, tuple[float, float]] = {}
    _gold_src: dict[int, int] = {}
    for g_h, xy in human_balls.items():
        g = nearest_grid(g_h)
        if g is not None and (g not in gold_at or abs(g - g_h) < abs(g - _gold_src[g])):
            gold_at[g] = xy
            _gold_src[g] = g_h
    none_at: set[int] = set()
    for g_h in human_novis:
        g = nearest_grid(g_h)
        if g is not None and g not in gold_at:
            none_at.add(g)
    stats["human_labels"] = len(human_balls) + len(human_novis)
    stats["human_labels_anchored"] = sum(
        nearest_grid(g_h) is not None for g_h in [*human_balls, *human_novis]
    )

    tga = np.asarray(tg, int)
    tpx = np.asarray([reference_model[g] for g in tg], float).reshape(-1, 2)

    def reference_model_at(g: int) -> tuple[float, float] | None:
        """Reference_model position at global ``g``: exact frame, else lerp between the
        bracketing reference_model frames when they span <= interp_max_span frames."""
        if g in reference_model:
            return reference_model[g]
        if len(tga) < 2:
            return None
        hi = int(np.searchsorted(tga, g))
        if hi <= 0 or hi >= len(tga):
            return None
        lo = hi - 1
        span = int(tga[hi] - tga[lo])
        if span > interp_max_span:
            return None
        w = (g - int(tga[lo])) / span
        p = (1.0 - w) * tpx[lo] + w * tpx[hi]
        return (float(p[0]), float(p[1]))

    out: dict[int, tuple[int, float]] = {}
    for i, g in enumerate(ef):
        if not in_play(g):
            stats["skip_outofplay"] += 1
            continue
        gold = g in gold_at
        if g in none_at:
            out[i] = (-1, gold_weight)
            stats["none"] += 1
            continue
        # gold anchor: the human's xy is the target (authoritative over the reference_model)
        t_xy = gold_at[g] if gold else reference_model_at(g)
        if t_xy is None:
            stats["skip_nocover"] += 1
            continue
        if not gold and any(abs(g - b) <= pad for b in bad_globals):
            stats["skip_unstable"] += 1
            continue
        cs = cands.get(g, [])
        if not cs:
            stats["skip_missed"] += 1
            continue
        txy = geom.image_to_world(np.asarray([t_xy], float))[0]
        cw = geom.image_to_world(np.asarray([(c[0], c[1]) for c in cs], float))
        d = np.linalg.norm(cw - txy, axis=1)
        j = int(np.argmin(d))
        if float(d[j]) > snap_m:
            stats["skip_missed"] += 1
            continue
        out[i] = (j, gold_weight if gold else 1.0)
        stats["ball"] += 1
        if gold:
            stats["gold"] += 1
    return out, stats


def _dir_dump_sha256(p: Path) -> str:
    """A ``dump_game_candidates`` directory's fingerprint: sha256 over its meta.json and part
    files (name + content hash, sorted)."""
    rows = [
        f"{q.name}:{hashlib.sha256(q.read_bytes()).hexdigest()}"
        for q in [p / "meta.json", *sorted(p.glob("part_*.pkl"))]
    ]
    return hashlib.sha256("\n".join(rows).encode()).hexdigest()


def load_fullgame_candidates(
    fullgame_dir: Path, game_id: str | None = None
) -> tuple[list[int], dict, dict]:
    """Load a `dump_game_candidates` artifact -> (ef, cands, meta). Candidate rows are
    padded to the 4-tuple shape the snapper expects (size_px unknown -> None).

    Handles BOTH row formats: legacy 3-tuples ``(x, y, score)`` and current
    4-tuples ``(x, y, score, size_px)`` — newer dumps carry the observed blob
    diameter (candidates/2 schema). The 3-only unpack silently skipped
    heat__2026.05.07 in every multi-game eval and aborted the Pittsford
    camera-path plan (2026-07-23) before this fix.

    ``game_id`` (a consumer that trains or scores against a game's truth): the dump must be
    that game's by its own record (meta ``game_id``), and its parts exactly the parts it
    recorded, each by digest (read once, unpickled only after it matches), so another game's
    parts can never pass under a matching ``game_dir``. Dumps from before round 11 carry
    neither and are refused for such a consumer.
    """
    meta = json.loads((fullgame_dir / "meta.json").read_text(encoding="utf-8"))
    digests = meta.get("part_sha256")
    if game_id is not None:
        if meta.get("game_id") != game_id or not isinstance(digests, dict):
            raise SystemExit(
                f"{fullgame_dir}: a dump of game {meta.get('game_id')!r} (part digests "
                f"{'recorded' if isinstance(digests, dict) else 'not recorded'}), not "
                f"{game_id!r}; refusing (dumps from before round 11: re-dump)"
            )
        names = sorted(p.name for p in fullgame_dir.glob("part_*.pkl"))
        if names != sorted(digests):
            raise SystemExit(
                f"{fullgame_dir}: its parts {names} are not the ones it recorded "
                f"{sorted(digests)}; refusing"
            )
    cands: dict[int, list[tuple]] = {}
    for p in sorted(fullgame_dir.glob("part_*.pkl")):
        raw = p.read_bytes()
        if game_id is not None and hashlib.sha256(raw).hexdigest() != digests[p.name]:
            raise SystemExit(f"{p}: not the part its dump recorded (digest); refusing")
        for g, rows in pickle.loads(raw).items():
            cands[int(g)] = [
                (r[0], r[1], r[2], r[3] if len(r) > 3 else None) for r in rows
            ]
    return sorted(cands), cands, meta


def main() -> None:
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--dump", help="eval_detector --dump-cands pickle")
    src.add_argument(
        "--fullgame-dir", help="dump_game_candidates output dir (marathon artifact)"
    )
    ap.add_argument("--game-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--snap-m", type=float, default=2.0)
    ap.add_argument("--stability-k", type=int, default=3)
    ap.add_argument("--jump-m-per-frame", type=float, default=12.0)
    ap.add_argument("--gap-frames", type=int, default=12)
    ap.add_argument("--gold-weight", type=float, default=20.0)
    ap.add_argument("--conf-floor", type=float, default=0.06)
    ap.add_argument(
        "--human-only",
        action="store_true",
        help="the default (kept for existing scripts): supervise from human labels alone "
        "(src=human ball / not_visible rows), so every label is a person's",
    )
    ap.add_argument(
        "--allow-reference-track",
        action="store_true",
        help="also supervise from the reference tool's track. The labels are marked "
        "provenance NON_CLEAN and kill_test_selector refuses them (DECISIONS 2026-12-05 (g))",
    )
    args = ap.parse_args()
    if args.human_only and args.allow_reference_track:
        raise SystemExit("--human-only and --allow-reference-track are exclusive")
    human_only = not args.allow_reference_track

    from training.data_prep import reference_label_dataset as dd
    from training.world_model.geometry import build_field_geometry

    gd = Path(args.game_dir)
    gj_bytes = (gd / "game.json").read_bytes()  # one read: hashed and parsed
    gj = json.loads(gj_bytes.decode("utf-8", errors="ignore"))
    offs = dd.seg_offsets(gj["segments"])
    if human_only:
        # the strict resolver: both halves human-set and resolved, or refuse (the lenient one
        # dropped a half on an unknown segment, or kept every frame when neither resolved)
        from training.cli.clean_label_proposals import in_play_ranges

        play = in_play_ranges(gj, 0.0)
    else:
        play = dd.active_play_ranges(gj["segments"], gj.get("game_state"))

    if args.fullgame_dir:
        # hashed before and after the load: the digest is of the candidates used
        dump_hash = _dir_dump_sha256(Path(args.fullgame_dir))
        ef, cands_by_g, meta = load_fullgame_candidates(
            Path(args.fullgame_dir), gj["game_id"]
        )
        if _dir_dump_sha256(Path(args.fullgame_dir)) != dump_hash:
            raise SystemExit(
                f"{args.fullgame_dir}: changed while it was read; refusing"
            )
        # the candidates' checkpoint was trained under the CURRENT held-out list (round 12):
        # labels built from them train the selector
        dd.require_held_out_record(
            meta.get("ckpt_held_out_games_sha256"),
            f"dump {args.fullgame_dir}'s checkpoint",
        )
        dgj = Path(str(meta.get("game_dir") or "")) / "game.json"
        dgid = (
            json.loads(dgj.read_text(encoding="utf-8")).get("game_id")
            if dgj.is_file()
            else None
        )
        if dgid != gj["game_id"]:
            raise SystemExit(
                f"{args.fullgame_dir}: the dump is game {dgid!r}, --game-dir is "
                f"{gj['game_id']!r}; refusing"
            )
        d = {"ef": ef, "cands": cands_by_g, "polygon": gj["field_polygon"]}
        src_name = args.fullgame_dir
    elif human_only:
        from training.cli.selector_guard import read_dump

        # one read: the recorded hash describes exactly the candidates the labels index
        d, src_hash = read_dump(args.dump)
        # a training builder: a dump must carry the current exclusion record (no legacy path)
        dd.dump_truth(d, f"dump {args.dump}")
        src_name = args.dump
    else:
        # one read: the recorded digest is of the candidates these labels are built from
        raw = Path(args.dump).read_bytes()
        dump_hash = hashlib.sha256(raw).hexdigest()
        d = pickle.loads(raw)
        # a training builder: a dump must carry the current exclusion record (no legacy path)
        dd.dump_truth(d, f"dump {args.dump}")
        dd.require_held_out_record(
            d.get("ckpt_held_out_games_sha256"), f"dump {args.dump}'s checkpoint"
        )
        if d.get("game_id") != gj["game_id"]:
            raise SystemExit(
                f"{args.dump}: the dump is game {d.get('game_id')!r}, --game-dir is "
                f"{gj['game_id']!r}; refusing"
            )
        src_name = args.dump
    geom = build_field_geometry(np.asarray(d["polygon"], float))
    if not geom.valid:
        raise SystemExit("dump polygon does not fit a valid homography")

    # the committed exclusion list (DECISIONS 2026-12-05 (g)): dropped explicitly, recorded below
    excl = dd.TargetExclusions()
    # the human truth, read once: the digest recorded is of the bytes parsed (a consumer
    # refuses the labels once a verdict in it is corrected)
    truth = human_truth_record(gd)
    if truth["sha256"] is not None:
        import io  # noqa: PLC0415

        hb, hn = dd.load_human_labels(
            io.StringIO(truth.pop("_bytes").decode("utf-8"), newline=None),
            offs,
            src="human" if human_only else None,
            exclusions=excl,
            game_id=gj["game_id"],
        )
    else:
        excl.require_no_entries(gj["game_id"])
        hb, hn = {}, set()
    labels_digest = None
    if human_only:
        from training.cli import selector_guard as sg

        if sg.is_gate_game(str(gj.get("game_id", "")), str(gd), str(src_name)):
            raise SystemExit(
                f"{gj.get('game_id')}: a release-gate game is never trained on"
            )
        if args.fullgame_dir:
            raise SystemExit(
                "a human-only (CLEAN) build needs a --dump pickle (bound by hash); "
                "--fullgame-dir needs --allow-reference-track and is NON_CLEAN"
            )
        labels_digest = sg.human_labels_digest(hb, hn)
        # a dump that carries a current exclusion record (checked above) always names its game
        if d.get("game_id") != gj.get("game_id"):
            raise SystemExit(
                f"dump {args.dump} is of {d.get('game_id')!r}, not {gj.get('game_id')!r}"
            )
        # and by content: the dump's embedded GT balls must be exactly this game's person-made
        # ball labels (frames and coordinates), so labels edited since the dump are caught. The
        # list's own frames are set aside on both sides (TargetExclusions)
        listed = excl.listed_frames(offs)
        dump_balls = {
            int(g): (float(xy[0]), float(xy[1])) for g, xy in d.get("balls", {}).items()
        }
        n_listed_in_dump = sum(1 for g in dump_balls if g in listed)
        print(
            f"excluded targets ({excl.sha256[:12]}): {n_listed_in_dump} listed frame(s) in the "
            "dump's GT set aside for the identity check",
            flush=True,
        )
        if {g: xy for g, xy in dump_balls.items() if g not in listed} != {
            g: (float(x), float(y)) for g, (x, y) in hb.items() if g not in listed
        }:
            raise SystemExit(
                f"dump {args.dump}: its GT balls are not {gj.get('game_id')}'s person-made "
                "ball labels (a dump of another game, or the labels changed since the dump)"
            )
        # every person-made frame in active play must be ON the dump grid (no snapping to a
        # nearby frame)
        missing = sg.check_human_coverage(d["ef"], hb, hn, play)
        if missing:
            raise SystemExit(
                f"{len(missing)} human-labelled in-play frames are not in the dump "
                f"(first {missing[:5]}): rebuild the dump on exactly the labelled frames"
            )
        extra = sg.out_of_play_grid(d["ef"], play)
        if extra:
            raise SystemExit(
                f"{len(extra)} dump grid frames are out of play (first {extra[:5]}): they "
                "would feed in-play frames' window features; rebuild the dump"
            )
    if human_only:
        reference_model: dict[int, tuple[float, float]] = {}
    else:
        detections = dd.load_detections(gd / "autocam_detections.jsonl", offs)
        reference_model = dd.reference_model_track(
            detections,
            d["polygon"],
            geom=geom,
            human_balls=hb,
            human_novis=hn,
            conf_floor=args.conf_floor,
        )
        # with a listed verdict gone, the reference track must not supply that frame's label
        reference_model = excl.drop_final_labels(gj["game_id"], offs, reference_model)
    gold_tol = 0 if human_only else GOLD_TOL
    if human_only:
        missing = human_frames_off_grid(d["ef"], hb, hn, play)
        if missing:
            raise SystemExit(
                f"{gj['game_id']}: {len(missing)} person-labelled in-play frames are not on the "
                f"dump's frame grid (first {missing[:5]}); a human-only build keeps each label on "
                "its own frame, so rebuild the dump on exactly the labelled frames. Refusing."
            )
    labels, stats = snap_reference_model_to_candidates(
        d["ef"],
        d["cands"],
        reference_model,
        hb,
        hn,
        geom,
        play,
        snap_m=args.snap_m,
        stability_k=args.stability_k,
        jump_m_per_frame=args.jump_m_per_frame,
        gap_frames=args.gap_frames,
        gold_weight=args.gold_weight,
        gold_tol=gold_tol,
    )
    # whatever made it (an interpolated reference position, a nearby human label snapped onto
    # the grid), no label within GOLD_TOL of a listed frame survives: the listed verdict used
    # to anchor that grid frame, and its replacement must not ship (DECISIONS 2026-12-05 (g)).
    # The window stays GOLD_TOL even when the snap uses 0: wider only drops more, never fewer
    listed = excl.listed_frames(offs)
    near = {g + k for g in listed for k in range(-GOLD_TOL, GOLD_TOL + 1)}
    gone = [i for i in labels if int(d["ef"][i]) in near]
    for i in gone:
        print(
            f"EXCLUDED FRAME {gj['game_id']} g{int(d['ef'][i])} (selector label dropped)"
        )
        del labels[i]
    excl.final_dropped[gj["game_id"]] = excl.final_dropped.get(gj["game_id"], 0) + len(
        gone
    )
    # a human-only build has no reference track: with no ball target left (the dump's grid
    # missed the labelled frames, or no candidate sat on a person's point) it would ship an
    # empty CLEAN set (coverage is checked above; this catches a grid with no candidate on a
    # person's point).
    if human_only and not any(c >= 0 for c, _w in labels.values()):
        raise SystemExit(
            f"{gj['game_id']}: no ball target from {stats.get('human_labels', 0)} person "
            f"labels ({stats.get('human_labels_anchored', 0)} on the dump's frame grid); a "
            "human-only build needs a dump detected on the labelled frames. Refusing."
        )

    payload = {
        "schema": "selector_labels/1",
        "game_id": gj["game_id"],
        "dump": str(src_name),
        # the digest of the candidates read (one read): read_dump's for a human-only build,
        # the bytes (or the directory, before and after the load) otherwise
        "dump_sha256": src_hash if human_only else dump_hash,
        "dump_balls_sha256": sg.balls_digest(d["balls"]) if human_only else None,
        "human_labels_sha256": labels_digest if human_only else None,
        "game_dir": str(gd),
        # the game.json the labels were built against (segment offsets, active play): a
        # changed game.json refuses them in kill_test_selector (round 12)
        "game_json_sha256": hashlib.sha256(gj_bytes).hexdigest(),
        # the human truth rows they came from (kill_test_selector re-checks it)
        "human_truth": truth,
        "params": {
            "snap_m": args.snap_m,
            "stability_k": args.stability_k,
            "jump_m_per_frame": args.jump_m_per_frame,
            "gap_frames": args.gap_frames,
            "gold_weight": args.gold_weight,
            "conf_floor": args.conf_floor,
            "human_only": human_only,
            "gold_tol": gold_tol,
            "provenance": dd.CLEAN if human_only else dd.NON_CLEAN,
            "excluded_targets": excl.summary(),
        },
        "stats": stats,
        "labels": {str(i): [c, w] for i, (c, w) in sorted(labels.items())},
    }
    Path(args.out).write_text(json.dumps(payload))
    print(
        f"{gd.name}: reference_model {len(reference_model)} frames -> labels {len(labels)} "
        f"({stats['ball']} ball / {stats['none']} none / {stats['gold']} gold; "
        f"skipped unstable {stats['skip_unstable']}, detector-missed {stats['skip_missed']}, "
        f"no-reference-model {stats['skip_nocover']}, out-of-play {stats['skip_outofplay']})",
        flush=True,
    )


if __name__ == "__main__":
    main()
