"""Release gate for the ball model: is the ball inside the rendered frame for >= 90% of active play?

The gate and how it is measured are recorded in ``training/docs/DECISIONS.md`` (2026-12-04).

``truth-set`` builds the truth: a time-uniform random sample of active-play frames (fixed seed),
written as a far-ball labeler set with whole-frame strips and NO hint, so a person places the
ball (or marks it not visible / out of play) on frames that nobody chose. Active play is the
human-set first and second halves from ``game.json`` (no kickoff guard: kickoff is play). A game
whose halves are not human-set is refused.

    python -m training.cli.render_gate truth-set \
      --game-dir "F:/Heat_2012s/2026.05.31 - vs Spencerport gold 2 (away)" --n 200

``half-clips`` writes one clip per active-play half for the product chain: the whole segments
that overlap the half, remuxed (no re-encode) into one file, so the clip's frame 0 is a segment's
``global_offset``. A ``<clip>.json`` sidecar records that offset and the frame count.

``score`` scores one model's broadcast on one game: each labelled ball (``ball`` or ``obscured``
with a position) is in frame when it falls inside the output image of the render step's own
per-frame view (``_frame_view`` + ``_project_maps`` with the default ``RenderStepConfig``) for
that frame's camera command. The camera path comes from the product chain
(``run_pipeline_chain --stop-after plan_camera``). Not-visible and out-of-play frames are
counted and not scored. ``pool`` combines per-game scores into the gate verdict.

    python -m training.cli.render_gate half-clips --game-dir <dir> --out-dir <dir>
    python -m training.cli.render_gate score --game-dir <dir> --truth-dir <set dir> \
      --work-dir <half 1 chain dir> <half 2 chain dir> --model <name> --out <score.json>
    python -m training.cli.render_gate pool <score.json> ...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from training.cli.clean_label_proposals import _write_strips, in_play_ranges, load_game

SET_TAG = "render_gate_truth"


def load_truth_set(
    truth_dir, game_id: str, segments: list[dict], gj: dict | None = None
) -> tuple[list[dict], dict]:
    """See :func:`read_truth_set`; the rows and the record only."""
    rows, record, _manifest = read_truth_set(truth_dir, game_id, segments, gj=gj)
    return rows, record


def read_truth_set(
    truth_dir, game_id: str, segments: list[dict], gj: dict | None = None
) -> tuple[list[dict], dict, dict]:
    """The one reader of a render-gate truth set, for every scorer (``cmd_score``,
    ``tile_policy_sim --truth-labels``). Each file is read once and its bytes hashed. Refused
    unless the manifest is this game's unhinted truth set; every row is a person's
    (``source: human``: a set with no hint holds nothing else), on one of the manifest's
    sampled frames, once per frame. Every sampled frame's ``seg``/``f`` must agree with the
    game's own ``segments`` (game.json), and the exclusion list is applied through those: a
    manifest cannot move a listed frame. Returns the rows (frame_idx as int) and the record a
    score must carry."""

    from training.data_prep import label_sets as dd

    truth = Path(truth_dir)
    mb = (truth / "manifest.json").read_bytes()
    manifest = json.loads(mb)
    require_truth_manifest(manifest, game_id, truth)
    lp = truth / "labels.json"  # written by the labeler on the first label
    if not lp.is_file():
        raise SystemExit(
            f"{truth.name}: no labels.json (nobody has labelled this set yet)"
        )
    lb = lp.read_bytes()
    rows = json.loads(lb)
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise SystemExit(f"{lp}: not a list of label rows (objects)")
    other = [r for r in rows if r.get("source") != "human"]
    if other:
        raise SystemExit(
            f"{truth.name}: {len(other)} row(s) are not a person's (source "
            f"{other[0].get('source')!r}); a truth set with no hint holds none, refusing"
        )
    sampled = {int(r["frame_idx"]) for r in manifest.get("frames", [])}
    excl = dd.TargetExclusions()
    kept = excl.filter_set_clicks(  # copies only: listed frames are dropped below
        manifest["set"], game_id, rows, dd.CALLER_APPLIES_FRAME_RULE
    )
    if len(kept) != len(rows):
        raise SystemExit(
            f"{truth.name}: {len(rows) - len(kept)} row(s) copy an excluded verdict; refusing"
        )
    out = [{**r, "frame_idx": int(r["frame_idx"])} for r in kept]
    outside = sorted(r["frame_idx"] for r in out if r["frame_idx"] not in sampled)
    if outside:
        raise SystemExit(
            f"{truth.name}: {len(outside)} row(s) on frames the manifest did not sample "
            f"(e.g. {outside[0]}); refusing"
        )
    # nothing on a listed frame is truth, whatever its point or time (the rule of
    # load_human_labels): the manifest gives each sampled frame's segment and local frame
    frames = manifest.get("frames", [])
    if any("seg" not in fr or "f" not in fr for fr in frames):
        raise SystemExit(
            f"{truth.name}: a sampled frame has no seg/f, so listed frames cannot be found; "
            "rebuild the truth set with render_gate truth-set"
        )
    offsets = dd.seg_offsets(segments)  # the game's mapping, never the manifest's
    bad = [
        fr
        for fr in frames
        if fr["seg"] not in offsets
        or int(fr["frame_idx"]) != offsets[fr["seg"]] + int(fr["f"])
    ]
    if bad:
        raise SystemExit(
            f"{truth.name}: {len(bad)} sampled frame(s) disagree with game.json's segments "
            f"(e.g. {bad[0]}); refusing"
        )
    listed = excl.listed_frames(offsets)
    on_listed = sorted(r["frame_idx"] for r in out if r["frame_idx"] in listed)
    out = [r for r in out if r["frame_idx"] not in listed]

    def _point(r) -> bool:
        if r.get("x") is None or r.get("y") is None:
            return False
        try:
            ok = math.isfinite(float(r["x"])) and math.isfinite(float(r["y"]))
        except (TypeError, ValueError):
            ok = False
        if not ok:
            raise SystemExit(
                f"{truth.name}: frame {r['frame_idx']} has a point that is not a finite "
                f"number ({r.get('x')!r}, {r.get('y')!r}); refusing"
            )
        return True

    scorable = sum(r.get("action") in SCORED_ACTIONS and _point(r) for r in out)
    if not scorable:
        raise SystemExit(
            f"{truth.name}: {len(out)} row(s), none scorable (a ball or obscured verdict with a "
            "point); a score from it would carry no truth"
        )
    # DECISIONS 2026-12-04: the sample is the score's denominator source, labelled in full;
    # not-visible and out-of-play verdicts are reported and not scored. The set is complete
    # when every sampled frame (less those the exclusion list removes) has a verdict.
    sampled = sorted({int(fr["frame_idx"]) for fr in frames})
    required = [g for g in sampled if g not in listed]
    # a frame is judged by a verdict: a ball/obscured point, not visible, or out of play. A
    # "none" row (distractors only, the game ball unjudged) or a ball with no point is not one
    have = {
        r["frame_idx"]
        for r in out
        if r.get("action") in ("not_visible", "out_of_play")
        or (r.get("action") in SCORED_ACTIONS and _point(r))
    }
    actions = [r.get("action") for r in out]
    record = {
        "truth_set": manifest["set"],
        "scorable_rows": scorable,
        "sampled_frames": len(sampled),
        "required_frames": len(required),
        "verdict_frames": len(have & set(required)),
        "complete": set(required) <= have,
        # the frames ARE the decision's sample: regenerated from game.json's active play with
        # the fixed seed, not taken from the manifest (round-6 review V2: any 200 frames
        # marked complete passed). None when the caller gave no game.json
        "release_sample": (None if gj is None else _is_release_sample(sampled, gj)),
        "not_visible_rows": actions.count("not_visible"),
        "out_of_play_rows": actions.count("out_of_play"),
        "listed_frame_rows_dropped": len(on_listed),
        "lineage": dd.CLEAN,
        "truth_manifest_sha256": hashlib.sha256(mb).hexdigest(),
        "truth_labels_sha256": hashlib.sha256(lb).hexdigest(),
        "excluded_targets": excl.summary(),
    }
    # the manifest parsed from the bytes hashed above: callers validate against this, never
    # a second read (checklist 3)
    return out, record, manifest


def require_truth_manifest(manifest: dict, game_id: str, where) -> None:
    """Score only against a release-gate truth set of this game, labelled with no hint:
    the manifest ``cmd_truth_set`` wrote (``set`` = ``<game_id>__render_gate_truth``,
    ``game_id``, ``hint_source`` ``none``). Any other set (a review set, one seeded from a
    model's hints, another game's) is refused."""
    want = {"set": f"{game_id}__{SET_TAG}", "game_id": game_id, "hint_source": "none"}
    bad = {k: manifest.get(k) for k, v in want.items() if manifest.get(k) != v}
    if bad:
        raise SystemExit(
            f"{where}: not this game's render-gate truth set ({bad}; expected {want}); "
            "refusing to score against it"
        )


def sample_frames(ranges: list[tuple[int, int]], n: int, seed: int) -> list[int]:
    """``n`` distinct frames drawn uniformly over the union of the inclusive ``ranges``."""
    sizes = np.asarray([hi - lo + 1 for lo, hi in ranges], dtype=np.int64)
    total = int(sizes.sum())
    if n > total:
        raise SystemExit(f"asked for {n} frames, active play has {total}")
    rng = np.random.default_rng(seed)
    picks = np.sort(rng.choice(total, size=n, replace=False))
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    out = []
    for p in picks:
        i = int(np.searchsorted(starts, p, side="right") - 1)
        out.append(int(ranges[i][0] + (p - starts[i])))
    return out


def cmd_truth_set(a) -> None:
    game_dir = Path(a.game_dir)
    gj = load_game(game_dir)
    segs = gj["segments"]
    ranges = in_play_ranges(gj, 0.0)
    frames = sample_frames(ranges, a.n, a.seed)
    inv = sorted((int(s["global_offset"]), s["seg"]) for s in segs)
    w, h = int(segs[0]["w"]), int(segs[0]["h"])
    set_id = f"{gj['game_id']}__{SET_TAG}"
    out = Path(a.out_root) / set_id
    if (out / "labels.json").exists():
        raise SystemExit(f"{out} already has labels; refusing to overwrite")
    recs = []
    for g in frames:
        i = max(k for k in range(len(inv)) if inv[k][0] <= g)
        recs.append(
            {
                "frame_idx": g,
                "file": f"f{g:06d}.jpg",
                "seg": inv[i][1],
                "f": g - inv[i][0],
                "seeded": False,
                "reason": "uniform",
                "crop_x0": 0,
                "crop_y0": 0,
                "crop_w": w,
                "crop_h": h,
                "context": [],
            }
        )
    _write_strips(game_dir, gj, out, recs, hwaccel=a.gpu_decode)
    manifest = {
        "set": set_id,
        "game_id": gj["game_id"],
        "clip": str(game_dir),
        "frame_basis": "game.json segments global_offset + f",
        "fps": gj.get("fps"),
        "src_w": w,
        "src_h": h,
        "crop_w": w,
        "crop_h": h,
        "full_frame": True,
        "view_w": w,
        "review_all": True,
        "criteria": f"release-gate truth: {a.n} frames uniform over active play "
        f"(human halves {ranges}), seed {a.seed}; no hint",
        "hint_source": "none",
        "polygon": gj["field_polygon"],
        "polygon_source": gj.get("field_polygon_source"),
        "priority": a.priority,
        "n_frames": len(recs),
        "frames": recs,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(
        f"{set_id}: {len(recs)} frames over {sum(hi - lo + 1 for lo, hi in ranges)} active-play frames -> {out}"
    )


GATE = 0.90
CLIP_META = "gate_clip.json"


def segments_for(segs: list[dict], lo: int, hi: int) -> list[dict]:
    """The segments (in order) that overlap the inclusive global range ``lo..hi``."""
    out = []
    for s in sorted(segs, key=lambda s: int(s["global_offset"])):
        a = int(s["global_offset"])
        b = a + int(s["frames"]) - 1
        if a <= hi and b >= lo:
            out.append(s)
    return out


def remux_concat(paths: list[Path], out: Path) -> int:
    """Concatenate the video streams of ``paths`` into ``out`` without re-encoding. Returns
    the packet count. Timestamps are shifted so they run on across files."""
    import av

    n = 0
    with av.open(str(out), "w") as oc:
        ostream = None
        shift = 0
        for p in paths:
            with av.open(str(p)) as ic:
                ist = ic.streams.video[0]
                if ostream is None:
                    ostream = oc.add_stream_from_template(ist)
                first = last = None
                dur = 0
                for pkt in ic.demux(ist):
                    if pkt.dts is None:
                        continue
                    if first is None:
                        first = pkt.dts
                    last = pkt.dts
                    dur = pkt.duration or dur
                    pkt.dts = pkt.dts - first + shift
                    if pkt.pts is not None:
                        pkt.pts = pkt.pts - first + shift
                    pkt.stream = ostream
                    oc.mux(pkt)
                    n += 1
                if first is not None:
                    shift += (last - first) + max(int(dur), 1)
    return n


def half_clip_metas(gj: dict) -> list[dict]:
    """Each half's gate-clip record as game.json defines it (the same fields and values
    cmd_half_clips writes): the in-play range, the segments overlapping it, the first one's
    offset and their total frame count."""
    out = []
    for k, (lo, hi) in enumerate(in_play_ranges(gj, 0.0), start=1):
        segs = segments_for(gj["segments"], lo, hi)
        out.append(
            {
                "game_id": gj["game_id"],
                "half": k,
                "play": [lo, hi],
                "g_offset": int(segs[0]["global_offset"]),
                "n_frames": sum(int(s["frames"]) for s in segs),
                "segments": [s["seg"] for s in segs],
            }
        )
    return out


def cmd_half_clips(a) -> None:
    game_dir = Path(a.game_dir)
    gj = load_game(game_dir)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for k, (lo, hi) in enumerate(in_play_ranges(gj, 0.0), start=1):
        segs = segments_for(gj["segments"], lo, hi)
        clip = out_dir / f"{gj['game_id']}__h{k}.mp4"
        expect = sum(int(s["frames"]) for s in segs)
        meta = {
            "game_id": gj["game_id"],
            "half": k,
            "play": [lo, hi],
            "g_offset": int(segs[0]["global_offset"]),
            "n_frames": expect,
            "segments": [s["seg"] for s in segs],
        }
        if not clip.exists():
            n = remux_concat([game_dir / f"{s['seg']}.mp4" for s in segs], clip)
            if n != expect:
                clip.unlink()
                raise SystemExit(f"{clip.name}: {n} packets, segments say {expect}")
        (out_dir / f"{clip.stem}.json").write_text(json.dumps(meta, indent=1))
        print(f"{clip.name}: {len(segs)} segments, frames {meta['g_offset']}+{expect}")


SCORED_ACTIONS = ("ball", "obscured")
# every class the far-label tool stores (annotation_server: ball, obscured, not_visible,
# out_of_play; none = only distractors marked, the ball unjudged)
KNOWN_ACTIONS = (*SCORED_ACTIONS, "not_visible", "out_of_play", "none")


def validate_truth_rows(labels: list[dict], manifest: dict) -> tuple[list[dict], dict]:
    """The truth rows a score may count: exactly one verdict per manifest frame. Identical
    repeats of a row are counted once; anything else is refused (SystemExit): two different
    verdicts on one frame, a frame not in the manifest, an unknown label class, a scored class
    with no point, or a row a person did not make. Returns ``(rows, summary)``."""
    in_manifest = {int(r["frame_idx"]) for r in manifest.get("frames", [])}
    by_frame: dict[int, dict] = {}
    problems: list[str] = []
    repeats = 0

    def verdict(r: dict) -> tuple:
        return (r.get("action"), r.get("x"), r.get("y"))

    for r in labels:
        try:
            g = int(r["frame_idx"])
        except (KeyError, TypeError, ValueError):
            problems.append(f"a row with no frame_idx: {r!r}"[:200])
            continue
        a = r.get("action")
        if g not in in_manifest:
            problems.append(f"frame {g} is not one of the manifest's frames")
        if a not in KNOWN_ACTIONS:
            problems.append(f"frame {g}: unknown label class {a!r}")
        elif a in SCORED_ACTIONS and (r.get("x") is None or r.get("y") is None):
            problems.append(f"frame {g}: {a} with no point")
        if r.get("source", "human") != "human":
            problems.append(
                f"frame {g}: source {r.get('source')!r}, not a person's verdict"
            )
        if g in by_frame:
            if verdict(by_frame[g]) != verdict(r):
                problems.append(
                    f"frame {g}: two different verdicts {verdict(by_frame[g])} and {verdict(r)}"
                )
            else:
                repeats += 1
            continue
        by_frame[g] = r
    if problems:
        raise SystemExit(
            f"truth rows refused ({len(problems)} problem(s)): "
            + "; ".join(problems[:10])
        )
    rows = [by_frame[g] for g in sorted(by_frame)]
    return rows, {
        "rows_read": len(labels),
        "frames": len(rows),
        "repeats_dropped": repeats,
    }


def labelled_frames(truth_dir: Path) -> int:
    """Labelled frames of a truth set, counted as ``score`` counts them (one verdict per
    manifest frame); 0 before the first label. Refused rows raise SystemExit."""
    lp = truth_dir / "labels.json"
    if not lp.exists():
        return 0
    rows, _s = validate_truth_rows(
        json.loads(lp.read_text(encoding="utf-8")),
        json.loads((truth_dir / "manifest.json").read_text(encoding="utf-8")),
    )
    return len(rows)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for ``k`` successes in ``n`` trials."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (float(mid - half), float(mid + half))


def output_border(map_x: np.ndarray, map_y: np.ndarray) -> np.ndarray:
    """The output image's outline in source pixels: its border pixels traced through the maps."""
    top = np.stack([map_x[0, :], map_y[0, :]], 1)
    right = np.stack([map_x[:, -1], map_y[:, -1]], 1)
    bottom = np.stack([map_x[-1, ::-1], map_y[-1, ::-1]], 1)
    left = np.stack([map_x[::-1, 0], map_y[::-1, 0]], 1)
    return np.concatenate([top, right, bottom, left]).astype(np.float32)


def point_in_output(map_x: np.ndarray, map_y: np.ndarray, x: float, y: float) -> bool:
    """Is source point ``(x, y)`` inside the rendered output image?"""
    import cv2

    border = output_border(map_x, map_y).reshape(-1, 1, 2)
    return cv2.pointPolygonTest(border, (float(x), float(y)), False) >= 0


def score_rows(rows: list[dict], view_for) -> dict:
    """Score labelled rows. ``view_for(frame_idx) -> (map_x, map_y)``."""
    counts = {"in": 0, "out": 0, "not_visible": 0, "out_of_play": 0, "unjudged": 0}
    frames = []
    for r in sorted(rows, key=lambda r: int(r["frame_idx"])):
        a = r.get("action")
        g = int(r["frame_idx"])
        if a in SCORED_ACTIONS and r.get("x") is not None and r.get("y") is not None:
            mx, my = view_for(g)
            ok = point_in_output(mx, my, float(r["x"]), float(r["y"]))
            counts["in" if ok else "out"] += 1
            frames.append({"g": g, "action": a, "in": bool(ok)})
        elif a in ("not_visible", "out_of_play"):
            counts[a] += 1
        else:
            counts["unjudged"] += 1
    n = counts["in"] + counts["out"]
    return {
        "counts": counts,
        "scored": n,
        "in_frame": counts["in"] / n if n else None,
        "wilson95": wilson(counts["in"], n),
        "frames": frames,
    }


def cmd_score_j2(a) -> None:
    from training.cli.j2_manifest import load_pins  # noqa: PLC0415

    pins = load_pins(Path(a.manifest).resolve(), a.manifest_sha)
    cmd_score(a, j2_pins=pins)


def cmd_score(a, *, j2_pins=None) -> None:
    from training.cli import gate_verdict as gv  # noqa: PLC0415
    from video_grouper.inference.field_geometry import field_lateral_yaw_extent
    from video_grouper.pipeline.steps.render import (
        RenderStepConfig,
        _command_for,
        _frame_view,
        _project_maps,
        _resolve_geometry,
    )

    model = a.model if j2_pins is None else "EXP-BALL-82 J2 B_selB"
    release = j2_pins is None and release_arm(model)
    game_dir, truth = Path(a.game_dir), Path(a.truth_dir)
    # every file the score is computed from is read ONCE and parsed from those bytes; their
    # digests must be the fingerprint's (round-7 review V2: game.json and the camera paths were
    # read separately from the fingerprint, so a replace-and-restore while scoring passed)
    read_sha: dict = {}
    gj_bytes = (game_dir / "game.json").read_bytes()
    read_sha["game_json_sha256"] = hashlib.sha256(gj_bytes).hexdigest()
    gj = json.loads(gj_bytes)
    if j2_pins is None:
        work_dirs = [Path(w) for w in a.work_dir]
    else:
        pin = j2_pins.get(gj["game_id"])
        if pin is None:
            raise SystemExit(f"{gj['game_id']}: no approved J2 placement")
        root = Path(a.replay_root) / pin.gpu / pin.gid
        work_dirs = [root / stem for stem in pin.stems()]
    segs = gj["segments"]
    src_w, src_h = int(segs[0]["w"]), int(segs[0]["h"])
    # Each chain ran on a half clip; its frame index is clip-local. The truth frames are
    # segment-global, so map through the clip's offset, and refuse unless the chain decoded
    # exactly the clip's segment frames.
    chains = []
    paths = {}
    halves_seen: list[int] = []
    for work in work_dirs:
        mb = (work / CLIP_META).read_bytes()
        db = (work / "detections.json").read_bytes()
        cb = (work / "camera_path.json").read_bytes()
        read_sha[work.name] = {
            "gate_clip_sha256": hashlib.sha256(mb).hexdigest(),
            "detections_sha256": hashlib.sha256(db).hexdigest(),
            "camera_path_sha256": hashlib.sha256(cb).hexdigest(),
        }
        meta = json.loads(mb)
        if meta["game_id"] != gj["game_id"]:
            raise SystemExit(f"{work} is a chain for {meta['game_id']}")
        # each half exactly once, in the work dir named for it (round-7 review V1: two dirs
        # whose records both claimed h1 were scored as the whole game)
        half_no = int(meta.get("half", 0))
        if work.name != f"{gj['game_id']}__h{half_no}":
            raise SystemExit(
                f"{work}: its clip record is half {half_no}, not the half its name says; "
                "refusing"
            )
        halves_seen.append(half_no)
        det = json.loads(db)
        if int(det["n_frames"]) != int(meta["n_frames"]):
            raise SystemExit(
                f"frame basis mismatch in {work}: chain decoded {det['n_frames']} frames, "
                f"its segments hold {meta['n_frames']}; refusing to score"
            )
        # the record must be the one game.json defines for its half: an edited offset with
        # the same game and frame count would map truth frames to the wrong chain frames
        # (Codex round 4 (3))
        want = {m["half"]: m for m in half_clip_metas(gj)}.get(int(meta.get("half", 0)))
        if want is None or {k: meta.get(k) for k in want} != want:
            raise SystemExit(
                f"{work / CLIP_META}: {meta} is not game.json's half record {want}; refusing"
            )
        chains.append((int(meta["g_offset"]), int(meta["n_frames"]), work))
        art = json.loads(cb)
        if not art.get("frames"):
            raise SystemExit(f"{work}: camera path has no commands")
        paths[work] = (art["frames"], int(art.get("g_start", 0)))
    want_halves = sorted(m["half"] for m in half_clip_metas(gj))
    if sorted(halves_seen) != want_halves:
        raise SystemExit(
            f"halves {sorted(halves_seen)} given; the game has {want_halves}, each exactly "
            "once; refusing"
        )
    labels, truth_record, manifest = read_truth_set(
        truth, gj["game_id"], gj["segments"], gj=gj
    )
    # one verdict per sampled frame, known classes, a point for every scored class: validated
    # against the manifest read_truth_set parsed from the bytes it hashed (one read)
    labels, truth_summary = validate_truth_rows(labels, manifest)
    # a release arm is scored only on the complete 200-frame sample (the rule is the code's,
    # never the caller's: Codex, "--min-labels 1" gave a 3/3 release PASS); --min-labels
    # applies to information arms only
    why = release_truth_problem(truth_record) if release else None
    if why:
        raise SystemExit(f"{truth.name}: release arm {model}: {why}; not scoring")
    if not release and truth_record["scorable_rows"] < a.min_labels:
        raise SystemExit(
            f"{truth.name}: {truth_record['scorable_rows']} scorable labels < --min-labels "
            f"{a.min_labels}; not scoring a partly labelled set"
        )
    # what this score was computed from, by content: each half's detector, selector,
    # detections and camera path (its chain_inputs.json, which must still match its outputs)
    # and the truth set; pool recomputes it and refuses a score whose inputs have changed
    if j2_pins is None:
        inputs = gv.score_inputs(truth, work_dirs, a.game_dir)
        if inputs is None:
            raise SystemExit(
                "a chain is unfinished, unbound (no chain_inputs.json) or no longer matches its "
                "recorded outputs/selector; refusing to score"
            )
        require_chains_of(model, inputs)
    else:
        from training.cli.j2_manifest import score_inputs  # noqa: PLC0415

        inputs = score_inputs(
            pin, work_dirs, read_sha["game_json_sha256"], truth_record
        )
    # the bytes parsed above are the bytes fingerprinted, and so is the truth read_truth_set
    # hashed while parsing it
    have = {"game_json_sha256": inputs.get("game_json_sha256")} | {
        name: {k: (inputs["halves"].get(name) or {}).get(k) for k in v}
        for name, v in read_sha.items()
        if name != "game_json_sha256"
    }
    if have != read_sha or (
        truth_record["truth_manifest_sha256"],
        truth_record["truth_labels_sha256"],
    ) != (inputs.get("truth_manifest_sha256"), inputs.get("labels_sha256")):
        raise SystemExit(
            "the files scored are not the fingerprinted ones (changed while scoring); refusing"
        )
    cfg = RenderStepConfig()
    out_w, out_h = cfg.render_output_width, cfg.render_output_height
    polygon = np.asarray(gj["field_polygon"], dtype=np.float32)
    geom = _resolve_geometry(src_w, src_h, cfg, polygon)
    yaw_min, yaw_max = field_lateral_yaw_extent(polygon, src_w, geom.src_hfov_deg)
    half = geom.src_hfov_deg / 2.0
    yaw_min = max(yaw_min - cfg.render_yaw_padding_deg, -half)
    yaw_max = min(yaw_max + cfg.render_yaw_padding_deg, half)

    def view_for(g: int):
        hit = [(off, work) for off, n, work in chains if off <= g < off + n]
        if not hit:
            raise SystemExit(f"truth frame {g} is in no chain's clip")
        off, work = hit[0]
        commands, g0 = paths[work]
        params, yaw = _frame_view(
            _command_for(commands, g0, g - off),
            geom,
            cfg,
            yaw_min,
            yaw_max,
            src_w,
            src_h,
            out_w,
            out_h,
        )
        return _project_maps(geom, cfg, params, yaw)

    res = score_rows(labels, view_for)
    res |= {
        "game_id": gj["game_id"],
        "model": model,
        "truth": truth_record,
        "truth_set": truth.name,
        "truth_rows": truth_summary,
        "min_labels": a.min_labels,
        "game_dir": str(game_dir.resolve()),
        "truth_dir": str(truth.resolve()),
        "work_dirs": [str(w.resolve()) for w in work_dirs],
        "inputs": inputs,
    }
    Path(a.out).write_text(json.dumps(res, indent=1))
    c = res["counts"]
    lo, hi = res["wilson95"]
    rate = res["in_frame"]
    print(
        f"{gj['game_id']} [{model}]: in frame {c['in']}/{res['scored']} "
        f"= {rate if rate is None else round(rate, 3)} (95% {lo:.3f}-{hi:.3f}); "
        f"not visible {c['not_visible']}, out of play {c['out_of_play']}, unjudged {c['unjudged']}"
    )


def require_poolable(scores: list[tuple[str, dict]]) -> None:
    """Pooled scores must each carry the truth record (``load_truth_set``) under the current
    exclusion list, one score per model and game, and every model on a game must have been
    scored against the same truth bytes: never an old score or a mix of truth revisions."""
    from training.data_prep import label_sets as dd

    seen: set[tuple[str, str]] = set()
    truth_of: dict[str, tuple] = {}
    for p, r in scores:
        t = r.get("truth")
        if not isinstance(t, dict) or not t.get("truth_labels_sha256"):
            raise SystemExit(
                f"{p}: no truth record (scored before it was recorded); re-score"
            )
        dd.require_exclusion_record(t.get("excluded_targets"), f"score {p}")
        if t.get("lineage") != dd.CLEAN or not isinstance(t.get("scorable_rows"), int):
            raise SystemExit(
                f"{p}: its truth record is from before lineage {dd.CLEAN} (no scorable_rows or "
                "listed-frame rule); re-score against the truth set"
            )
        key = (r["model"], r["game_id"])
        if key in seen:
            raise SystemExit(f"{p}: a second score of {key[0]} on {key[1]}")
        seen.add(key)
        # the whole truth identity, not only the label bytes: the manifest (its sampled
        # frames), the rows that score, the list it was read under
        ident = tuple(
            json.dumps(t.get(k), sort_keys=True)
            for k in (
                "truth_set",
                "truth_manifest_sha256",
                "truth_labels_sha256",
                "scorable_rows",
                "listed_frame_rows_dropped",
                "excluded_targets",
            )
        )
        if truth_of.setdefault(r["game_id"], ident) != ident:
            raise SystemExit(
                f"{p}: scored against another truth for {r['game_id']} (manifest, labels or "
                "list) than the other scores; re-score every model on the current truth"
            )
        if not r.get("scored"):
            raise SystemExit(f"{p}: no scored frame")
    # every model on the same games: a model scored only on easier games is not comparable
    games: dict[str, set[str]] = {}
    for _p, r in scores:
        games.setdefault(r["model"], set()).add(r["game_id"])
    every = set().union(*games.values()) if games else set()
    for model, gs in games.items():
        if gs != every:
            raise SystemExit(
                f"{model} has no score on {sorted(every - gs)}; pool every model on the same games"
            )


# only these arms are clean end to end and can pass (DECISIONS 2026-12-05 (b)); every other
# arm is scored for information only
# A_selA is information-only until A is retrained (DECISIONS, round-12 block, 2026-12-06)
RELEASE_ARMS = ("B_selB",)
# DECISIONS 2026-12-04: "200 frames per game drawn at random (fixed seed) from active play
# ... Not-visible and out-of-play frames are reported and not scored." A release arm is scored
# only on a 200-frame sample with a verdict on every frame (complete), over its ball frames;
# fixed here, not by the caller
RELEASE_SAMPLE = 200
# the fixed seed of that draw: the three gate games' truth sets were drawn with seed 0
# (`render_gate truth-set --n 200 --seed 0`, EXPERIMENTS; each manifest's criteria says so)
RELEASE_SEED = 0


def release_sample_frames(gj: dict) -> list[int]:
    """The release sample of a game: RELEASE_SAMPLE frames drawn with RELEASE_SEED, uniformly over
    active play (the human halves, no guard), exactly as ``truth-set`` draws it."""
    return sorted(sample_frames(in_play_ranges(gj, 0.0), RELEASE_SAMPLE, RELEASE_SEED))


def _is_release_sample(sampled: list[int], gj: dict) -> bool:
    """Whether ``sampled`` is the game's release sample; False when the game has none (halves
    not set by a person, or under RELEASE_SAMPLE frames of active play)."""
    try:
        return sampled == release_sample_frames(gj)
    except SystemExit:
        return False


def release_truth_problem(rec: dict) -> str | None:
    """Why a truth record cannot carry a release score (None when it can)."""
    if int(rec.get("sampled_frames") or 0) != RELEASE_SAMPLE:
        return f"a sample of {rec.get('sampled_frames')} frames, not {RELEASE_SAMPLE}"
    if rec.get("release_sample") is not True:
        return (
            f"its frames are not the fixed-seed sample (seed {RELEASE_SEED}) of this game's "
            "active play"
        )
    if not rec.get("complete"):
        return (
            f"{rec.get('verdict_frames')}/{rec.get('required_frames')} sampled frames have "
            "a verdict (the set is not complete)"
        )
    return None


# information-only arms whose names contain a release arm's (014c's zoom curve of B_selB):
# named here so they are scored, not refused as near-misses
INFO_ARMS = ("B_selB_z100", "B_selB_z110", "B_selB_z120")


def release_arm(model: str) -> bool:
    """True for a release arm; a name that contains one but is not exact is refused."""
    if model in RELEASE_ARMS:
        return True
    if model in INFO_ARMS:
        return False
    near = [a for a in RELEASE_ARMS if a.lower() in model.lower()]
    if near:
        raise SystemExit(
            f"{model!r} looks like release arm {near[0]} but is not named exactly; score it "
            f"as {near[0]}"
        )
    return False


def pool_verdict(model: str, games: set[str], rate: float) -> str:
    """PASS/FAIL only for a release arm pooled over exactly the three gate games; anything
    else is information, whatever its rate."""
    from training.cli.detr_arms import GATE_GAMES  # noqa: PLC0415

    if not release_arm(model):
        return "information only (not a release arm, DECISIONS 2026-12-05 (b) and the round-12 block)"
    if games != set(GATE_GAMES):
        return f"information only (pooled over {len(games)} of the {len(GATE_GAMES)} gate games)"
    return "PASS" if rate >= GATE else "FAIL"


def require_chains_of(model: str, inputs: dict) -> None:
    """Every half's chain must have been run for ``model`` (its chain_inputs.json names it):
    a score of one arm's chains under another arm's name is refused (Codex round 3 #4 pooled
    three B_heur chains as B_selB, 600/600 PASS)."""
    other = {
        n: h.get("chain_model")
        for n, h in inputs["halves"].items()
        if h.get("chain_model") != model
    }
    if other:
        raise SystemExit(f"chains {other} were not run for {model}; refusing")


def require_current(scores: list[tuple[str, dict]]) -> None:
    """Every score must still describe the current state: its truth record equal to the truth
    set read now, its chain inputs (detector, selector, detections, camera path, truth bytes)
    equal to those recomputed now, and a release arm scored on at least the release minimum.
    An old score, or one over replaced artifacts, is refused, never pooled."""
    from training.cli import gate_verdict as gv  # noqa: PLC0415

    for p, r in scores:
        td, wds, gd = r.get("truth_dir"), r.get("work_dirs"), r.get("game_dir")
        if not td or not wds or not gd or not isinstance(r.get("inputs"), dict):
            raise SystemExit(
                f"{p}: no truth dir, chain dirs, game dir or chain inputs recorded (scored "
                "before scores were bound to their chains); re-score"
            )
        gj = load_game(Path(gd))
        if gj["game_id"] != r["game_id"]:
            raise SystemExit(
                f"{p}: its game dir holds {gj['game_id']}, not {r['game_id']}"
            )
        _rows, now = load_truth_set(Path(td), r["game_id"], gj["segments"], gj=gj)
        if now != r.get("truth"):
            raise SystemExit(
                f"{p}: the truth set changed since this score ({td}); re-score"
            )
        cur = gv.score_inputs(Path(td), [Path(w) for w in wds], gd)
        if cur is not None:
            require_chains_of(r["model"], cur)
        if cur != r["inputs"]:
            why = (
                gv.describe_mismatch(r["inputs"], cur) if cur else "a chain is unbound"
            )
            raise SystemExit(
                f"{p}: chain inputs changed since this score ({why}); re-score"
            )
        why = release_truth_problem(r["truth"]) if release_arm(r["model"]) else None
        if why:
            raise SystemExit(f"{p}: release arm {r['model']}: {why}; refusing")


def cmd_pool(a) -> None:
    by_model: dict[str, list[dict]] = {}
    loaded = [(p, json.loads(Path(p).read_text(encoding="utf-8"))) for p in a.scores]
    require_poolable(loaded)
    require_current(loaded)
    for _p, r in loaded:
        by_model.setdefault(r["model"], []).append(r)
    for model, rs in by_model.items():
        k = sum(r["counts"]["in"] for r in rs)
        n = sum(r["scored"] for r in rs)
        lo, hi = wilson(k, n)
        rate = k / n if n else 0.0
        games = ", ".join(
            f"{r['game_id']} {r['counts']['in']}/{r['scored']}" for r in rs
        )
        verdict = pool_verdict(model, {r["game_id"] for r in rs}, rate)
        print(
            f"{model}: {k}/{n} = {rate:.3f} (95% {lo:.3f}-{hi:.3f}) {verdict} | {games}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    ts = sub.add_parser(
        "truth-set", help="time-uniform truth frames for a person to label"
    )
    ts.add_argument("--game-dir", required=True)
    ts.add_argument("--n", type=int, default=200)
    ts.add_argument("--seed", type=int, default=0)
    ts.add_argument("--out-root", default="D:/training_data/far_label")
    ts.add_argument("--priority", type=int, default=0)
    ts.add_argument(
        "--gpu-decode", action="store_true", help="hardware decode (default: CPU)"
    )
    ts.set_defaults(fn=cmd_truth_set)
    sc = sub.add_parser(
        "score", help="in-frame share of one model's broadcast on one game"
    )
    sc.add_argument("--game-dir", required=True)
    sc.add_argument(
        "--truth-dir", required=True, help="the game's render_gate_truth set dir"
    )
    sc.add_argument(
        "--work-dir",
        required=True,
        nargs="+",
        help="run_pipeline_chain work dirs, one per half clip (detections.json, "
        f"camera_path.json, {CLIP_META})",
    )
    sc.add_argument("--model", required=True, help="name for the report")
    sc.add_argument("--out", required=True)
    sc.add_argument("--min-labels", type=int, default=200)
    sc.set_defaults(fn=cmd_score)
    j2 = sub.add_parser("score-j2", help="score one approved J2 development game")
    j2.add_argument("--game-dir", required=True)
    j2.add_argument("--truth-dir", required=True)
    j2.add_argument("--replay-root", required=True)
    j2.add_argument("--manifest", required=True)
    j2.add_argument("--manifest-sha", required=True)
    j2.add_argument("--out", required=True)
    j2.add_argument("--min-labels", type=int, required=True)
    j2.set_defaults(fn=cmd_score_j2)
    hc = sub.add_parser("half-clips", help="one chain input clip per active-play half")
    hc.add_argument("--game-dir", required=True)
    hc.add_argument("--out-dir", required=True)
    hc.set_defaults(fn=cmd_half_clips)
    po = sub.add_parser("pool", help="pooled verdict per model over score files")
    po.add_argument("scores", nargs="+")
    po.set_defaults(fn=cmd_pool)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
