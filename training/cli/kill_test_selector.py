"""Phase-1 KILL TEST for the learned game-ball selector (go/no-go for the A-bet).

Trains the listwise selector (context features only) on selection-level reference_labeling
labels from 1-2 TRAINING games' dumps, then evaluates on the HELD-OUT dumps:

  1. **learned-argmax** (no tracker): pick argmax P(candidate) per frame — compare to raw
     score-argmax (0.24 far / 0.30 near, EXP-BALL-22).
  2. **tracker replay**: plug ``-w*log p`` in as the rerank emission (``priors``; alpha=0,
     static_w=0 — those signals are inside the features) — compare SELECTED to the current
     0.61 far / 0.54 near and the AutoCam bar (0.845 / 0.978).

GO = learned argmax >= +0.15 absolute on far AND near, on BOTH held-out games, ceiling
unchanged (the candidate set is fixed by the dump, so the ceiling CANNOT move here — it is
printed as the reference bar). Feature-family knockouts (--knockouts) decide whether the
person-density head is justified next.

    python -m training.cli.kill_test_selector \
      --train "dumpA.pkl;labelsA.json" "dumpB.pkl;labelsB.json" \
      --eval cands_spc_hn2.pkl cands_iron_hn2.pkl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from dataclasses import replace
from pathlib import Path

import numpy as np


def game_id_of(game_dir: str) -> str | None:
    """The canonical game ID in ``game_dir``'s game.json, or None."""
    gj = Path(game_dir) / "game.json" if game_dir else None
    if gj is None or not gj.is_file():
        return None
    try:
        return json.loads(gj.read_text(encoding="utf-8")).get("game_id") or None
    except (OSError, ValueError):
        return None


def check_not_held_out(dump_path: str, game_dir: str, game_id: str = "") -> None:
    """Refuse a training pair whose game is held out (the gate games, Irondequoit 06.15:
    ``reference_label_dataset.HELD_OUT_GAMES``), by the canonical ID in its game dir's
    game.json, never by a token in a path. A game that cannot be resolved is refused too, and
    so is a pair whose recorded game id or paths name a release-gate game."""
    from training.cli.selector_guard import is_gate_game  # noqa: PLC0415
    from training.data_prep import reference_label_dataset as dd  # noqa: PLC0415

    if is_gate_game(dump_path, game_dir, game_id):
        raise SystemExit(
            f"RELEASE-GATE game in training set: {game_id or game_dir or dump_path}"
        )

    gid = game_id_of(game_dir)
    if gid is None:
        raise SystemExit(
            f"{dump_path}: its game cannot be resolved (no game.json with a game_id in "
            f"{game_dir!r}); refusing it as training data"
        )
    if gid in dd.HELD_OUT_GAMES:
        raise SystemExit(
            f"HELD-OUT game in training set ({gid}): {dump_path}; it is eval-only"
        )


def require_same_game_json(payload: dict, labels_path) -> None:
    """Selector labels train only against the game.json they were built from: its segment
    offsets place the human frames and its game state the active play. A changed (or
    unrecorded) game.json refuses them: rebuild the labels (round 12)."""
    import hashlib  # noqa: PLC0415

    rec = payload.get("game_json_sha256")
    gjp = Path(str(payload.get("game_dir") or "")) / "game.json"
    now = hashlib.sha256(gjp.read_bytes()).hexdigest() if gjp.is_file() else None
    if not rec or rec != now:
        raise SystemExit(
            f"selector labels {labels_path}: built against game.json {str(rec)[:16]!r}, "
            f"which is now {str(now)[:16]!r} (offsets or active play changed, or built "
            "before round 12); rebuild them"
        )


def require_same_human_truth(payload: dict, labels_path) -> None:
    """Selector labels train only while the human truth they came from is unchanged: the
    digest they recorded (build_selector_labels.human_truth_record) must be that of the
    game's truth now. After a verdict correction the old labels are refused (rebuild them)."""
    from training.cli.build_selector_labels import human_truth_record  # noqa: PLC0415

    rec = payload.get("human_truth")
    if not isinstance(rec, dict) or "sha256" not in rec:
        raise SystemExit(
            f"selector labels {labels_path}: no human_truth record (built before round 11); "
            "rebuild them"
        )
    now = human_truth_record(payload.get("game_dir", ""))
    if now["sha256"] != rec["sha256"]:
        raise SystemExit(
            f"selector labels {labels_path}: the game's human truth changed since they were "
            f"built ({str(rec['sha256'])[:16]} -> {str(now['sha256'])[:16]}; a verdict "
            "corrected?); rebuild them"
        )


def read_training_dump(dump_path: str, payload: dict) -> tuple[dict, str]:
    """A training pair's dump, from ONE read of its bytes, checked against its label file:
    the dump's own recorded ``game_id`` (never a path) is the label file's game, is not held
    out, and the dump's sha256 is the ``dump_sha256`` the label file was built from. A dump
    directory is refused (it cannot be bound by one read). Returns (dump, sha256)."""
    import hashlib  # noqa: PLC0415

    from training.data_prep import reference_label_dataset as dd  # noqa: PLC0415

    p = Path(dump_path)
    if p.is_dir():
        raise SystemExit(
            f"{dump_path}: a directory dump cannot be bound to its labels; train from a "
            "--dump-cands pickle"
        )
    raw = p.read_bytes()
    h = hashlib.sha256(raw).hexdigest()
    # the digest first: a file that is not the labels' dump is never unpickled
    if payload.get("dump_sha256") != h:
        raise SystemExit(
            f"{dump_path}: not the dump its labels were built from (dump_sha256 "
            f"{payload.get('dump_sha256')!r}, the dump is {h}); rebuild the labels"
        )
    d = pickle.loads(raw)
    gid = d.get("game_id") if isinstance(d, dict) else None
    if not gid:
        raise SystemExit(f"{dump_path}: the dump records no game_id; refusing it")
    if gid in dd.HELD_OUT_GAMES:
        raise SystemExit(f"HELD-OUT game dump ({gid}): {dump_path}; it is eval-only")
    # its candidates came from a checkpoint trained under the CURRENT held-out list (round
    # 12): labels built before the builder checked this are refused here too
    dd.require_held_out_record(
        d.get("ckpt_held_out_games_sha256"), f"training dump {dump_path}'s checkpoint"
    )
    if payload.get("game_id") != gid:
        raise SystemExit(
            f"{dump_path}: the dump is game {gid!r}, its labels are "
            f"{payload.get('game_id')!r}; refusing the pair"
        )
    return d, h


def split_train_pair(pair: str) -> tuple[str, str]:
    """Split a ``dump;labels`` CLI pair. The separator is ``;`` (never ``:``) because
    Windows paths contain drive colons — a ``:`` separator split inside ``G:\\...``."""
    if ";" not in pair:
        raise SystemExit(f"--train pair needs 'dump;labels' (got: {pair!r})")
    a, b = pair.split(";", 1)
    return a, b


def _load_dump(path, pre=None, size_unknown=False):
    """Load an ``eval_detector --dump-cands`` pickle OR a ``dump_game_candidates``
    output DIRECTORY (marathon artifact; polygon comes from the game.json its
    meta.json points at). ``pre``: the dump already read (and checked) from its bytes.
    ``size_unknown`` drops each candidate's blob size, as the product's ball_select does
    by default (select_use_blob_size=False): the selector then trains on what it sees."""
    from training.world_model.geometry import build_field_geometry
    from training.world_model.tbd import Candidate

    p = Path(path)
    if pre is not None:
        d = pre
    elif p.is_dir():
        from training.cli.build_selector_labels import load_fullgame_candidates

        ef, cands, meta = load_fullgame_candidates(p)
        gj = json.loads(
            (Path(meta["game_dir"]) / "game.json").read_text(
                encoding="utf-8", errors="ignore"
            )
        )
        d = {"ef": ef, "cands": cands, "polygon": gj["field_polygon"]}
    else:
        with open(path, "rb") as fh:
            d = pickle.load(fh)
    frames = [
        [
            Candidate(x=x, y=y, score=s, size_px=None if size_unknown else sz)
            for (x, y, s, sz) in d["cands"][f]
        ]
        for f in d["ef"]
    ]
    geom = build_field_geometry(np.asarray(d["polygon"], float))
    return d, frames, geom


def _features_packed(frames, geom, keep, ef):
    from training.models.selector_net import pack_frames
    from training.world_model.selector_features import build_features

    feats = build_features(frames, geom, ef=ef)
    feats = [x[:, keep] for x in feats]
    return pack_frames(feats)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--train",
        nargs="+",
        required=True,
        help="'dump.pkl;selector_labels.json' pairs (training games; ';' separator "
        "because Windows paths contain drive colons)",
    )
    ap.add_argument(
        "--eval", nargs="+", required=True, help="held-out dumps (contain GT)"
    )
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--knockouts",
        nargs="*",
        default=[],
        help="feature families to REMOVE (or 'sweep' = one run per family)",
    )
    ap.add_argument("--emission-weights", nargs="+", type=float, default=[1.0, 2.0])
    ap.add_argument("--miss-costs", nargs="+", type=float, default=[0.5, 0.9, 1.5])
    ap.add_argument(
        "--pnone-scales",
        nargs="*",
        type=float,
        default=[],
        help="ALSO replay with per-frame miss cost = scale * w * -log P(none) "
        "(the learned selector's none-head driving the miss state)",
    )
    ap.add_argument(
        "--bridge-w",
        nargs="+",
        type=float,
        default=[0.0],
        help="aerial-bridge weights to sweep (0 = legacy distance-blind re-entry)",
    )
    ap.add_argument(
        "--save-net",
        default=None,
        help="persist the FIRST run's trained net (+feature mask) for replay_fullgame",
    )
    ap.add_argument(
        "--depth-balance",
        type=float,
        default=0.0,
        help="inverse-frequency reweight POSITIVE samples across --depth-bands "
        "fixed bands of the labeled ball's CAMERA-INVARIANT FIELD DEPTH "
        "(world_y/field_width from the homography; 0=off, 1=full inverse-freq, "
        "0.5=mild). Fixes near-band selector UNDER-CONFIDENCE: near balls are "
        "scarce in the gold, so the selector's P(ball) stays below P(none) even "
        "when the ball is candidate #1 (near-ball stage autopsy 2026-07-20: 11 "
        "of 19 near misses were the Viterbi taking the miss-state over a rank-1 "
        "near ball). Up-weights the rare near band so it learns confidence there.",
    )
    ap.add_argument("--depth-bands", type=int, default=4)
    ap.add_argument(
        "--require-human-only",
        action="store_true",
        help="every label file must be bound to its dump (dump_sha256), name its game, and be "
        "built from person-made labels only (params.human_only); any mismatch aborts",
    )
    ap.add_argument(
        "--allowlist",
        default=None,
        help='json {"games": [...]}: the training set must be exactly these games, or these '
        "minus --exclude-game (a fold); requires --require-human-only",
    )
    ap.add_argument("--exclude-game", default=None, help="the fold's held-out game")
    ap.add_argument(
        "--size-unknown",
        action="store_true",
        help="drop candidate blob sizes in training and eval, matching the product's "
        "ball_select default (select_use_blob_size=False: the selector sees size unknown)",
    )
    from training.data_prep.reference_label_dataset import (  # noqa: PLC0415
        LEGACY_REFILTER_HELP,
    )

    ap.add_argument("--legacy-refilter", action="store_true", help=LEGACY_REFILTER_HELP)
    args = ap.parse_args()
    if (args.allowlist or args.exclude_game) and not args.require_human_only:
        raise SystemExit("--allowlist / --exclude-game need --require-human-only")
    if args.exclude_game and not args.allowlist:
        raise SystemExit("--exclude-game needs --allowlist")
    if args.legacy_refilter and args.save_net:
        # LEGACY is diagnostic only (DECISIONS 2026-12-05 (g), overnight decisions): a net
        # chosen on legacy-refiltered truth is a selectable output, so it is never written
        raise SystemExit(
            "--legacy-refilter is diagnostic only; refusing --save-net on a LEGACY run"
        )

    from training.cli.sweep_tracker import (
        _ceiling,
        _hits,
        _score,
        continuity_line,
        track_continuity,
    )
    from training.models.selector_net import predict_probs, train_selector
    from training.world_model.reranker import RerankConfig, kalman_smooth, rerank
    from training.world_model.selector_features import (
        FEATURE_FAMILIES,
        FEATURE_NAMES,
        feature_mask,
    )

    # --knockouts sweep [extra...] = one run per family, with [extra...] features
    # ALWAYS dropped (e.g. size_ratio when training dumps carry no sizes)
    if args.knockouts and args.knockouts[0] == "sweep":
        always = args.knockouts[1:]
        runs = [always, *[[*always, f] for f in FEATURE_FAMILIES]]
    elif args.knockouts:
        runs = [args.knockouts]
    else:
        runs = [[]]

    # ---- load training pairs once -------------------------------------------------
    from training.cli import selector_guard as sg

    train_sets = []
    train_ids: list[str] = []
    from training.data_prep import reference_label_dataset as dd  # noqa: PLC0415

    trained_on: dict[str, dict] = {}  # game -> the hashes of the bytes trained on
    eval_ctx: dict[
        str, tuple[dict, dict]
    ] = {}  # training dump hash -> (dump, label payload)
    trained_from: list[
        dict
    ] = []  # carried into --save-net: what the net was trained on
    for pair in args.train:
        dump_path, labels_path = split_train_pair(pair)
        # one read of the label file: the bytes checked, trained on and recorded are the same
        labels_raw = Path(labels_path).read_bytes()
        payload = json.loads(labels_raw.decode("utf-8"))
        check_not_held_out(
            dump_path,
            str(payload.get("game_dir", "")),
            str(payload.get("game_id") or ""),
        )
        # selector labels must be built against the CURRENT exclusion list (DECISIONS
        # 2026-12-05 (g)); labels from before it are refused, never reused
        dd.require_exclusion_record(
            (payload.get("params") or {}).get("excluded_targets"),
            f"selector labels {labels_path}",
        )
        # only a person's labels train a selectable selector (DECISIONS 2026-12-05 (g))
        dd.require_clean(
            (payload.get("params") or {}).get("provenance"),
            f"selector labels {labels_path}",
        )
        # a person's label is gold only on its own frame (gold_tol 0, prov5)
        if (payload.get("params") or {}).get("gold_tol") != 0:
            raise SystemExit(
                f"selector labels {labels_path}: gold_tol "
                f"{(payload.get('params') or {}).get('gold_tol')!r}, not 0; rebuild them"
            )
        # the labels' game (from its game.json) is the one they record, and the dump's own
        if game_id_of(str(payload.get("game_dir", ""))) != payload.get("game_id"):
            raise SystemExit(
                f"selector labels {labels_path}: game_dir's game.json is not the recorded "
                f"game {payload.get('game_id')!r}; rebuild them"
            )
        require_same_human_truth(payload, labels_path)
        require_same_game_json(payload, labels_path)
        # one read of the dump: the hash checked is the hash of the candidates trained on
        pre, _dump_sha = read_training_dump(dump_path, payload)
        if args.require_human_only:
            # a candidate dump made before the current exclusion list is never trained on
            dd.require_exclusion_record(
                pre.get("excluded_targets"), f"training dump {dump_path}"
            )
            probs = sg.check_label_payload(
                payload,
                dump_path,
                human_only=True,
                dump_hash=_dump_sha,
                dump_game_id=sg.dump_identity(pre, payload),
                labels_digest=sg.current_human_labels_digest(payload["game_dir"]),
            )
            eval_ctx[_dump_sha] = (pre, payload)
            if probs:
                raise SystemExit(f"REFUSED {labels_path}: " + "; ".join(probs))
            train_ids.append(payload["game_id"])
            trained_on[payload["game_id"]] = {
                "dump": str(dump_path),
                "dump_sha256": _dump_sha,
                "labels": str(labels_path),
                "labels_sha256": hashlib.sha256(labels_raw).hexdigest(),
            }
        d, frames, geom = _load_dump(dump_path, pre, args.size_unknown)
        lab = payload["labels"]
        train_sets.append((d, frames, geom, lab, dump_path))
        trained_from.append(
            {
                "labels": str(labels_path),
                "labels_sha256": hashlib.sha256(labels_raw).hexdigest(),
                "dump_sha256": payload.get("dump_sha256"),
                "game_id": payload.get("game_id"),
                "human_truth": payload["human_truth"],
                "excluded_targets": payload["params"]["excluded_targets"],
            }
        )
        print(f"train {dump_path}: {len(lab)} labeled frames")
    if args.allowlist:
        allow = json.loads(open(args.allowlist, encoding="utf-8").read())["games"]
        probs = sg.check_training_set(train_ids, allow, args.exclude_game)
        if probs:
            raise SystemExit("REFUSED training set: " + "; ".join(probs))
        print(
            f"training set = allowlist ({len(allow)})"
            + (f" minus {args.exclude_game}" if args.exclude_game else "")
            + f": {len(train_ids)} games"
        )
    # every held-out dump's truth is checked (exclusion record, or the opt-in legacy
    # re-filter) BEFORE any training or --save-net: a refused dump must not leave a net behind
    evals = []
    for p in args.eval:
        if not args.require_human_only:
            d, frames, geom = _load_dump(p, size_unknown=args.size_unknown)
            balls = dd.dump_truth(
                d, f"eval dump {p}", legacy_refilter=args.legacy_refilter
            )
            evals.append((p, d, frames, geom, balls))
            continue
        # a diagnostic eval is one of this run's own training dumps, checked by content on the
        # same bytes it is evaluated on (a renamed dump of any other game is refused); its GT
        # loses the excluded targets, with the count logged
        pre, h = sg.read_dump(p)
        if sg.is_gate_game(p) or h not in eval_ctx:
            raise SystemExit(
                f"REFUSED diagnostic eval {p}: not one of this run's training dumps"
            )
        _tr, payload = eval_ctx[h]
        gdir = Path(payload["game_dir"])
        gj = json.loads(
            (gdir / "game.json").read_text(encoding="utf-8", errors="ignore")
        )
        listed = dd.default_exclusions().listed_frames(dd.seg_offsets(gj["segments"]))
        ex = [g for g in pre.get("balls", {}) if g in listed]
        pre = {
            **pre,
            "balls": {g: xy for g, xy in pre["balls"].items() if g not in listed},
        }
        print(f"eval {p}: {len(ex)} listed (excluded) frame(s) dropped from its GT")
        d, frames, geom = _load_dump(p, pre, args.size_unknown)
        evals.append((p, d, frames, geom, pre["balls"]))

    def line(name, det, near, far):
        a, nr, fr = _hits(det), _hits(near), _hits(far)
        print(
            f"  {name:<32} ALL R15 {str(a['R15']):<6} NEAR {str(nr['R15']):<6} "
            f"FAR {str(fr['R15']):<6} | med {a['med']}"
        )

    for knock in runs:
        keep = feature_mask(knock)
        kept = [n for n, k in zip(FEATURE_NAMES, keep, strict=True) if k]
        print(f"\n=== run: knockout={knock or 'none'} ({len(kept)} features) ===")

        # CAMERA-INVARIANT FIELD DEPTH for depth-balancing (Mark 2026-07-21):
        # apparent ball size bakes in frame resolution AND camera placement,
        # both of which vary game to game, so neither a global nor per-game
        # apparent-size band is comparable. The physically correct axis is the
        # ball's FIELD POSITION: each game's homography (fit from its own polygon
        # in its own pixel coords — so "in-frame location relative to frame size"
        # is already handled) maps the ball pixel to world_y in [0, field_width_m],
        # near touchline = 0. Normalized field depth fd = world_y/field_width is
        # 0 (near-camera, large ball) .. 1 (far touchline, small ball) on EVERY
        # camera, so bands are pooled GLOBALLY and mean the same physical thing.
        # None for 'none-visible' rows — those keep their weight.
        fx, mx, lx, wx, dx = [], [], [], [], []
        for _d, frames, geom, lab, _p in train_sets:
            if not lab:
                print(f"WARNING: {_p} contributed 0 labels")
            feats, mask = _features_packed(frames, geom, keep, _d["ef"])
            top_k = feats.shape[1]
            fw = float(getattr(geom, "field_width_m", 0.0)) or 1.0
            for i_str, (cand, w) in lab.items():
                i = int(i_str)
                fx.append(feats[i])
                mx.append(mask[i])
                lx.append(top_k if cand < 0 else cand)
                wx.append(w)
                if cand >= 0:
                    c = frames[i][cand]
                    wy = float(geom.image_to_world(np.array([[c.x, c.y]]))[0][1])
                    dx.append(float(np.clip(wy / fw, 0.0, 1.0)))  # 0=near, 1=far
                else:
                    dx.append(None)
        if not fx:
            raise SystemExit(
                "NO training labels at all — check the label builder's stats "
                "(reference_model/dump frame-axis mismatch was the failure mode here once)"
            )
        feats = np.stack(fx)
        mask = np.stack(mx)
        labels = np.asarray(lx)
        weights = np.asarray(wx, np.float32)
        if args.depth_balance > 0:
            gd = np.array([d for d in dx if d is not None])
            if len(gd):
                # fixed bands over field depth [0, 1] (physical, camera-invariant
                # — global pooling is now correct). Up-weight the SPARSE bands;
                # near-camera balls (fd~0, the hard-selection cases from the
                # near-autopsy) are scarce and get the lift.
                edges = np.linspace(0.0, 1.0, args.depth_bands + 1)
                edges[0], edges[-1] = -np.inf, np.inf
                bof = np.clip(
                    np.searchsorted(
                        edges,
                        np.array([d if d is not None else -1 for d in dx]),
                        side="right",
                    )
                    - 1,
                    0,
                    args.depth_bands - 1,
                )
                pos_mask = np.array([d is not None for d in dx])
                counts = np.bincount(bof[pos_mask], minlength=args.depth_bands).astype(
                    float
                )
                ref = counts[counts > 0].mean()
                for k in range(len(dx)):
                    if dx[k] is not None and counts[bof[k]] > 0:
                        weights[k] *= float(
                            (ref / counts[bof[k]]) ** args.depth_balance
                        )
                print(
                    f"depth-balance^{args.depth_balance} FIELD-DEPTH: band counts "
                    f"{counts.astype(int).tolist()} (near..far), weight range "
                    f"[{weights.min():.2f}, {weights.max():.2f}]"
                )
        n_none = int((labels == feats.shape[1]).sum())
        print(f"training frames {len(feats)} (none={n_none}), F={feats.shape[2]}")

        net, hist = train_selector(
            feats, mask, labels, weights, epochs=args.epochs, seed=args.seed
        )
        print(
            f"trained: best val loss {hist['best']:.4f} @ {hist['epochs_run']} epochs, "
            f"T={float(net.temperature):.2f}"
        )
        if args.save_net and knock == runs[0]:
            from training.models.selector_net import save_selector

            save_selector(net, keep, args.save_net, provenance=trained_from)
            if args.require_human_only:
                # what this net was trained on, hashed from the bytes read (the runner's record)
                sg.write_json_atomic(
                    Path(str(args.save_net) + ".inputs.json"),
                    {
                        "games": trained_on,
                        "excluded_targets_sha256": dd.default_exclusions().sha256,
                        "exclude_game": args.exclude_game,
                        "size_unknown": bool(args.size_unknown),
                    },
                )
            print(f"saved net -> {args.save_net}")

        for path, d, frames, geom, balls in evals:
            ef, gaps = d["ef"], d["gaps"]
            far_px, stride = d["far_size_px"], d["stride"]
            print(f"\n--- held-out {path} ---")
            cd, cn, cf = _ceiling(frames, ef, balls, geom, far_px, stride)
            line("ceiling (fixed by dump)", cd, cn, cf)
            raw = {
                i: (max(fr, key=lambda c: c.score).x, max(fr, key=lambda c: c.score).y)
                for i, fr in enumerate(frames)
                if fr
            }
            line(
                "raw score-argmax",
                *_score(raw, frames, ef, balls, geom, far_px, stride),
            )

            efeats, emask = _features_packed(frames, geom, keep, ef)
            probs = predict_probs(net, efeats, emask)
            learned = {}
            for i, fr in enumerate(frames):
                if not fr:
                    continue
                j = int(np.argmax(probs[i, : len(fr)]))
                learned[i] = (fr[j].x, fr[j].y)
            line(
                "LEARNED argmax",
                *_score(learned, frames, ef, balls, geom, far_px, stride),
            )
            print(
                "      "
                + continuity_line(track_continuity(learned, ef, balls, geom, stride))
            )

            base = replace(RerankConfig(), alpha=0.0, static_w=0.0, motion_w=0.0)
            p_none = probs[:, -1]
            for w in args.emission_weights:
                priors = [
                    w * -np.log(np.maximum(probs[i, : len(fr)], 1e-6))
                    if fr
                    else np.zeros(0)
                    for i, fr in enumerate(frames)
                ]
                # miss variants: flat cost, and the learned none-head per frame
                variants: list[tuple[str, float | None, list[float] | None]] = [
                    (f"miss={mc}", mc, None) for mc in args.miss_costs
                ]
                for s in args.pnone_scales:
                    mc_list = [
                        float(s * w * -np.log(max(float(p_none[i]), 1e-6)))
                        for i in range(len(frames))
                    ]
                    variants.append((f"pnone*{s}", None, mc_list))
                for mlabel, mc, mc_list in variants:
                    for bw in args.bridge_w:
                        cfg = replace(
                            base,
                            miss_cost=(mc or 0.9) * w,
                            bridge_w=bw,
                        )
                        sel = rerank(
                            frames,
                            geom,
                            frame_gaps=gaps,
                            priors=priors,
                            miss_costs=mc_list,
                            config=cfg,
                        )
                        track = kalman_smooth(sel, geom)
                        line(
                            f"tracker w={w} {mlabel} br={bw}",
                            *_score(track, frames, ef, balls, geom, far_px, stride),
                        )
                        print(
                            "      "
                            + continuity_line(
                                track_continuity(track, ef, balls, geom, stride)
                            )
                        )


if __name__ == "__main__":
    main()
