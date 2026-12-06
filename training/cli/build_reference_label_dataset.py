"""Build the reference_labeling crop store for ``train_v4_heatmap``.

Per game: the reference_model track (existing tracker over AutoCam detections + human GT override, snapped to
the real detection) → dewarped 3-frame band crops + Gaussian **ball** targets, via the reused
``build_reference_label_games`` → ``build_heatmap_crops`` path. Hold-out (eval) games are excluded from the
store entirely; ``--val`` games go to the val split for checkpoint selection. Run on the box (F:
detections/videos are local)::

    python -m training.cli.build_reference_label_dataset --roots F:/Flash_2013s F:/Heat_2012s \
        --holdout heat__2026.05.31_vs_Spencerport_gold_2_away \
        --val flash__2026.05.09_vs_Cleveland_Force_SC_White_home \
        --out G:/ballresearch/reference_label/crops_v2 --max-games 12
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from training.data_prep import reference_label_dataset as dd


def game_config(
    vdir: Path,
    detections_dir: Path | None = None,
    human_src: str | None = None,
    gj_bytes: bytes | None = None,
) -> dict | None:
    """Build a ``build_reference_label_games`` config from a game's F: video dir, or None if unusable.

    ``detections_dir`` swaps the per-frame candidate source: ``<detections_dir>/<game_id>.jsonl``
    (same ``{seg,f,x,y,conf}`` schema) instead of the video's ``autocam_detections.jsonl``.
    ``human_src`` keeps only ball labels with that provenance."""
    try:
        raw = gj_bytes if gj_bytes is not None else (vdir / "game.json").read_bytes()
        gj = json.loads(raw.decode("utf-8", errors="ignore"))
    except Exception:  # noqa: BLE001
        return None
    dets = (
        detections_dir / f"{gj.get('game_id')}.jsonl"
        if detections_dir
        else vdir / "autocam_detections.jsonl"
    )
    if not gj.get("field_polygon") or not dets.exists():
        return None
    video = gj.get("combined_video")
    if not video or not Path(video).exists():
        video = None
        for cand in ("combined.mp4", "combined_rotated.mp4"):
            if (vdir / cand).exists():
                video = str(vdir / cand)
                break
        if not video:
            raws = sorted(vdir.glob("*-raw.mp4"))
            video = str(raws[0]) if raws else None
    if not video:
        return None
    # the video must be this game's own (a combined_video pointing into another game's
    # folder would train that game's frames under this id): recorded here, refused for any
    # game a run uses (require_own_videos); one unselected game does not stop discovery
    from training.data_prep.segment_decode import require_in_game_dir  # noqa: PLC0415

    try:
        require_in_game_dir(video, vdir, f"{vdir / 'game.json'} video")
        outside = None
    except SystemExit as e:
        outside = str(e)
    gc = {
        "game_dir": str(vdir),
        "game_id": gj["game_id"],
        "video": video,
        "segments": gj["segments"],
        "polygon": gj["field_polygon"],
        "detections": str(dets),
        "camera": gj.get("camera", "?"),
        "team": gj.get("team", "?"),
        "video_rotation": gj.get("video_rotation", 0),
        "game_state": gj.get("game_state"),
        "human_src": human_src,
        "game_json": gj,
        "video_outside": outside,
    }
    if (vdir / "ball_labels.jsonl").exists():
        gc["human_labels"] = str(vdir / "ball_labels.jsonl")
    return gc


def require_own_videos(cfgs) -> None:
    """Refuse when any game a run uses has a video outside its own folder (all named)."""
    bad = [c["video_outside"] for c in cfgs if c.get("video_outside")]
    if bad:
        raise SystemExit("; ".join(bad))


def find_configs(
    roots: list[str], detections_dir: Path | None = None, human_src: str | None = None
) -> list[dict]:
    by_id: dict[str, dict] = {}
    for r in roots:
        for gj in Path(r).glob("**/game.json"):
            c = game_config(gj.parent, detections_dir, human_src)
            if c and c["game_id"] not in by_id:
                by_id[c["game_id"]] = c
    return list(by_id.values())


def balance(cfgs: list[dict], n: int) -> list[dict]:
    """Interleave by camera so a capped set stays mixed Dahua/Reolink, GT-labeled games first."""
    cfgs = sorted(cfgs, key=lambda c: (("human_labels" not in c), c["game_id"]))
    cams: dict[str, list[dict]] = {}
    for c in cfgs:
        cams.setdefault(c["camera"], []).append(c)
    out, order = [], list(cams)
    while len(out) < n and any(cams[k] for k in order):
        for k in order:
            if cams[k]:
                out.append(cams[k].pop(0))
                if len(out) >= n:
                    break
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--holdout",
        nargs="*",
        default=[],
        help="game_ids excluded from the store (eval)",
    )
    ap.add_argument("--val", nargs="*", default=[], help="game_ids for the val split")
    ap.add_argument("--max-games", type=int, default=None)
    ap.add_argument(
        "--camera",
        default=None,
        help="restrict to one camera (e.g. reolink) — Reolink is the clean primary",
    )
    ap.add_argument(
        "--games",
        nargs="+",
        default=None,
        help="restrict to exactly these game_ids (twin builds: replicate a "
        "reference store's game set even after the registry has grown)",
    )
    ap.add_argument(
        "--base-stride",
        type=int,
        default=4,
        help="thin the (already stride-4) reference_model frames by this index step (16 ~ 1.5 Hz)",
    )
    ap.add_argument(
        "--max-per-game",
        type=int,
        default=None,
        help="hard cap on auto labels/game (uniform); bounds crop count for a fast first build",
    )
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--sigma", type=float, default=4.0)
    ap.add_argument("--target-width", type=int, default=None)
    ap.add_argument(
        "--normalize",
        action="store_true",
        help="per-camera target_width for a consistent ~8px ball across cameras "
        "(measured: reolink ~5120, dahua ~3900) — use for the mixed all-games build",
    )
    ap.add_argument(
        "--no-hwaccel",
        action="store_true",
        help="disable NVDEC hardware decode (default: on; ~3.3x faster on this box)",
    )
    ap.add_argument(
        "--stabilize",
        action="store_true",
        help="wind-align every band to the game's first frame before cropping "
        "(BandStabilizer; labels corrected by the per-frame shift — EXP-BALL-57)",
    )
    ap.add_argument(
        "--geo-channel",
        action="store_true",
        help="4-plane crops: channel 3 = expected ball diameter per pixel from "
        "the game polygon homography (gray3geo encoding, EXP-BALL-66). Hard "
        "error on any game whose polygon fails the geometry gate.",
    )
    ap.add_argument(
        "--detections-dir",
        default=None,
        help="per-frame candidates from <dir>/<game_id>.jsonl instead of each video's "
        "autocam_detections.jsonl (e.g. open-detector proposals: clean_label_proposals)",
    )
    ap.add_argument(
        "--human-src",
        default=None,
        help="keep only ball_labels rows with this src (e.g. human: drop model-sourced rows)",
    )
    ap.add_argument(
        "--direct-labels",
        action="store_true",
        help="the default (kept for existing scripts): --detections-dir files are "
        "already-linked labels (clean_label_proposals link --verdicts), used as-is",
    )
    ap.add_argument(
        "--allow-reference-track",
        action="store_true",
        help=dd.ALLOW_REFERENCE_TRACK_HELP,
    )
    ap.add_argument(
        "--mask-line-margin-balls",
        type=float,
        default=0.0,
        help="widen the detection mask on the near touchline and end lines by this many "
        "ball diameters (EXP-MASK-1); 0 = today's mask",
    )
    ap.add_argument(
        "--mask-clip-far-wedge",
        action="store_true",
        help="extend the end lines under the far-margin lift instead of rotating them (EXP-MASK-1)",
    )
    args = ap.parse_args()
    if args.direct_labels and args.allow_reference_track:
        raise SystemExit("--direct-labels and --allow-reference-track are exclusive")
    if not args.detections_dir and not args.allow_reference_track:
        raise SystemExit(
            "a human-only build reads linked labels from --detections-dir (clean_label_proposals "
            "link --verdicts); without it the build would use the reference tool's detections, "
            "which needs --allow-reference-track (output NON_CLEAN)"
        )

    # the held-out games always, by canonical ID, whatever --holdout names
    holdout, val = set(args.holdout) | set(dd.HELD_OUT_GAMES), set(args.val)
    det_dir = Path(args.detections_dir) if args.detections_dir else None
    cfgs = [
        c
        for c in find_configs(args.roots, det_dir, args.human_src)
        if c["game_id"] not in holdout
    ]
    if args.camera:
        cfgs = [c for c in cfgs if c.get("camera") == args.camera]
    if args.games:
        keep = set(args.games)
        cfgs = [c for c in cfgs if c["game_id"] in keep]
        missing = keep - {c["game_id"] for c in cfgs}
        if missing:
            raise SystemExit(f"--games not found in registry: {sorted(missing)}")
    if args.normalize:
        by_cam = {"reolink": 5120, "dahua": 3900}
        for c in cfgs:
            c["target_width"] = by_cam.get(c.get("camera"))
    if args.max_games:
        cfgs = balance(cfgs, args.max_games)
    for c in cfgs:
        c["split"] = "val" if c["game_id"] in val else "train"
    require_own_videos(
        cfgs
    )  # the games this run uses: each decodes only its own folder
    print(
        f"{len(cfgs)} games (holdout {len(holdout)}, val {len(val & {c['game_id'] for c in cfgs})}):",
        flush=True,
    )

    if Path(args.out).exists():  # before the long build, not after it
        raise SystemExit(
            f"{args.out} exists: a store is never changed after it is built; use a new --out"
        )
    import shutil  # noqa: PLC0415

    from training.data_prep import store_versions as sv
    from training.data_prep.heatmap_dataset import build_heatmap_crops

    # every file the build reads, by identity: hashed BEFORE any is read and again after the
    # build, and recorded so a trainer refuses the store once any of them changes
    def inputs_of(cs, blobs=None):
        """``blobs``: keeps the bytes hashed (game.json, detections, human labels), for the
        build to parse (sealed after this, it is all the build may read of them)."""
        paths = [dd.EXCLUDED_TARGETS_PATH]
        blobs = blobs if blobs is not None else sv.ReadOnce()
        for c in cs:
            gjp = Path(c["game_dir"]) / "game.json"
            # game.json read once: the bytes hashed must give the config discovery made
            # (the config carries the parsed game.json: the decoder never reopens it)
            gb = blobs.read(gjp)
            again = game_config(Path(c["game_dir"]), det_dir, args.human_src, gb)
            if again is None or any(c.get(k) != v for k, v in again.items()):
                raise SystemExit(
                    f"{gjp}: changed since the game was discovered; refusing the build"
                )
            blobs.read(c["detections"])
            paths += [gjp, c["detections"], c["video"]]
            # the per-segment clips it decodes (a game.json beside the video: parsed bytes kept)
            paths += sv.clip_input_paths(c["video"], blobs)
            if c.get("human_labels"):
                blobs.read(c["human_labels"])
                paths.append(c["human_labels"])
        return sv.file_inputs(paths, blobs=blobs)

    blobs = sv.ReadOnce()
    inputs = inputs_of(cfgs, blobs)
    blobs.seal()  # the build parses only what was hashed
    excl = dd.TargetExclusions()
    games = dd.build_reference_label_games(
        cfgs,
        base_stride=args.base_stride,
        max_per_game=args.max_per_game,
        report=True,
        exclusions=excl,
        allow_reference_track=args.allow_reference_track,
        blobs=blobs,
    )
    if not games:
        raise SystemExit("no games produced labels")
    val_ids = {g["game_id"] for g in games if g.get("split") == "val"}
    # a new store, built once: staged, then published; never written over (round 8)
    staging = sv.staging_for(args.out)
    prov = dd.NON_CLEAN if args.allow_reference_track else dd.CLEAN
    try:
        summary = build_heatmap_crops(
            games,
            staging,
            crop=args.crop,
            sigma=args.sigma,
            val_game_ids=val_ids,
            target_width=args.target_width,
            hwaccel=not args.no_hwaccel,
            stabilize=args.stabilize,
            geo_channel=args.geo_channel,
            mask_line_margin_balls=args.mask_line_margin_balls,
            mask_clip_far_wedge=args.mask_clip_far_wedge,
            excluded_targets=excl.summary(),
            provenance=prov,
        )
        built = json.loads((staging / "index.json").read_text())
        dd.require_store_exclusions(built, f"crop store {args.out} (as built)")
        sv.require_same_inputs(inputs, inputs_of(cfgs), f"crop store {args.out}")
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    sv.publish_store(
        staging,
        args.out,
        {
            "lineage": dd.CLEAN,
            "provenance": prov,
            "builder": "build_reference_label_dataset",
            "build_args": {
                k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
            },
            "inputs": inputs,
            "excluded_targets": excl.summary(),
        },
    )
    print("\nDATASET:", summary, flush=True)


if __name__ == "__main__":
    main()
