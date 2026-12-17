"""Ball-detect speed experiments (2026-12-17): where the step's time goes, and what cheaper
inference settings cost in ball-in-frame.

Three commands, each writing one JSON stamped with the code commit and model digests:

``profile``  runs the production ``ball_detect`` path (``_run_detection_with_session``) on one
             video and times every part per sample: B, Near, person, motion, and the main
             thread's wait for decoded frames. ``--decode-only`` times decoding alone.
``rows``     decodes the sampled frames of one cached dev-clip set from its segments and runs
             B, Near and person with variant settings (tile size and overlap, model file,
             person mode and stride, Near canvas width, hardware decode).
``score``    plans and scores the dev clip (ball-in-frame against the dense labels) from three
             ``rows`` files, and checks candidate parity against a reference ``rows`` run with
             the rule fixed on 2026-12-16 (S:/perf-dml-20261216/TOLERANCE.md).
"""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def provenance(models: dict) -> dict:
    try:
        commit = subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(REPO),
                    "status",
                    "--porcelain",
                    "--",
                    "video_grouper",
                    "training/cli",
                ],
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError):
        rev = REPO / "REVISION"
        commit, dirty = (rev.read_text().strip() if rev.exists() else "unknown"), None
    import onnxruntime as ort  # noqa: PLC0415

    return {
        "commit": commit,
        "dirty": dirty,
        "machine": __import__("platform").node(),
        "onnxruntime": ort.__version__,
        "models": {
            k: {"path": str(v), "sha256": sha256(v)} for k, v in models.items() if v
        },
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def open_session(path: Path, provider: str, graph: bool = False):
    """Same session the service opens: CUDA (optionally graph replay) or DirectML."""
    from video_grouper.inference.model_runtime import open_model  # noqa: PLC0415

    session = open_model(
        path, provider != "cpu", **({"graph_replay": True} if graph else {})
    )
    used = session.get_providers()[0]
    want = {
        "cuda": "CUDAExecutionProvider",
        "dml": "DmlExecutionProvider",
        "cpu": "CPUExecutionProvider",
    }[provider]
    if used != want:
        raise SystemExit(f"{path.name} opened on {used}, wanted {want}")
    return session


class Timer:
    def __init__(self):
        self.t = defaultdict(list)

    def wrap(self, cls, name, key, keep=lambda self, args, out: True):
        orig = getattr(cls, name)
        timer = self

        def timed(obj, *args, **kw):
            t0 = time.perf_counter()
            out = orig(obj, *args, **kw)
            if keep(obj, args, out):
                timer.t[key].append(time.perf_counter() - t0)
            return out

        setattr(cls, name, timed)


def summary(values) -> dict:
    a = np.asarray(values, float)
    if not len(a):
        return {"n": 0}
    return {
        "n": int(len(a)),
        "mean_ms": round(1000 * float(a.mean()), 1),
        "median_ms": round(1000 * float(np.median(a)), 1),
        "total_s": round(float(a.sum()), 2),
    }


# --------------------------------------------------------------------------- profile


def cmd_profile(a) -> None:
    from video_grouper.inference import ball_detector as BDT  # noqa: PLC0415
    from video_grouper.inference.detr_detector import DetrBoxDetector  # noqa: PLC0415
    from video_grouper.inference.near_detector import NearBallDetector  # noqa: PLC0415
    from video_grouper.inference.person_tiles import (
        TiledPersonDetector,  # noqa: PLC0415
    )
    from video_grouper.pipeline.steps import ball_detect as BD  # noqa: PLC0415

    polygon = BD._load_polygon(str(a.polygon))
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    res = {
        "video": str(a.video),
        "video_sha256": sha256(a.video),
        "provider": a.provider,
    }
    if a.decode_only:
        import av  # noqa: PLC0415

        from video_grouper.utils.video_rotation import refuse_rotated  # noqa: PLC0415

        threads = a.decode_threads or BDT.decode_thread_count()
        t0 = time.perf_counter()
        n = 0
        conv = []
        hw = (
            av.codec.hwaccel.HWAccel(
                device_type=a.hwaccel, allow_software_fallback=False
            )
            if a.hwaccel
            else None
        )
        with av.open(str(a.video), hwaccel=hw) if hw else av.open(str(a.video)) as c:
            s = c.streams.video[0]
            if hw is None:
                s.thread_type, s.thread_count = "AUTO", threads
            for i, f in enumerate(c.decode(s)):
                if i == 0:
                    refuse_rotated(f, str(a.video))
                if i % 4 == 0:
                    t1 = time.perf_counter()
                    f.to_ndarray(format="bgr24")
                    conv.append(time.perf_counter() - t1)
                n += 1
                if a.max_frames and n >= a.max_frames:
                    break
        wall = time.perf_counter() - t0
        res |= {
            "decode_only": True,
            "frames": n,
            "threads": threads,
            "hwaccel": a.hwaccel,
            "wall_s": round(wall, 2),
            "ms_per_sample": round(4000 * wall / n, 1),
            "bgr_convert": summary(conv),
            "provenance": provenance({}),
        }
        out.write_text(json.dumps(res, indent=1, default=str))
        print(json.dumps(res, default=str), flush=True)
        return

    timer = Timer()
    timer.wrap(
        DetrBoxDetector, "detect", "B", lambda o, args, r: o.cfg.sampled(args[0].index)
    )
    timer.wrap(NearBallDetector, "detect", "near")
    timer.wrap(TiledPersonDetector, "detect", "person")
    if a.motion:
        timer.wrap(BD.MotionEstimator, "consume", "motion")
    cfg = BD.BallDetectStepConfig(
        model_path=str(a.b_model),
        person_model_path=str(a.person_model),
        near_model_path=str(a.near_model),
        device="cuda:0",
        cuda_graph=a.provider == "cuda",
        detect_confidence=0.1,
        detect_frame_interval=4,
        person_tiles=True,
        observation_profile="production",
        shared_motion_strength="standard" if a.motion else None,
    )
    session = open_session(Path(a.b_model), a.provider, graph=cfg.cuda_graph)
    info = {
        "source": "path",
        "path": str(Path(a.b_model).resolve()),
        "sha256": sha256(a.b_model),
        "selector_sha256": None,
        "evidence_sha256": BD._evidence_digests(BD._evidence_models(cfg)),
    }
    t0 = time.perf_counter()
    n = BD._run_detection_with_session(
        str(a.video),
        str(out.with_suffix(".detections.json")),
        session,
        polygon,
        cfg,
        info,
        True,
        **({"shared_motion_path": out.with_suffix(".motion.json")} if a.motion else {}),
    )
    wall = time.perf_counter() - t0
    parts = {k: summary(v) for k, v in timer.t.items()}
    inferred = sum(sum(v) for k, v in timer.t.items() if k != "motion")
    res |= {
        "samples": n,
        "wall_s": round(wall, 1),
        "ms_per_sample": round(1000 * wall / n, 1),
        "parts": parts,
        "main_thread_other_ms_per_sample": round(1000 * (wall - inferred) / n, 1),
        "execution": info.get("execution"),
        "provenance": provenance(
            {"B": a.b_model, "near": a.near_model, "person": a.person_model}
        ),
    }
    out.write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, default=str), flush=True)


# --------------------------------------------------------------------------- rows


def near_rows(near, frame, N) -> list[list[float]]:
    """NearBallDetector.detect, keeping each row's box size: ``[x, y, score, w, h]`` in source
    px (the cached near-*.json row format). Rows and order are those of ``collect``."""
    canvas = near.canvas
    image = N.band_canvas(frame, canvas)
    blob = np.ascontiguousarray(image.transpose(2, 0, 1)[None], dtype=np.float32)
    (raw,) = near.session.run([near.output_name], {near.input_name: blob})
    raw = raw[0]
    kept = N.collect(raw, canvas)
    sx, sy = canvas.scale
    xy = raw[:, :2] / [sx, sy] + [0, canvas.band_rows[0]]
    out = []
    for x, y, score in kept:
        i = int(np.argmin(np.abs(xy[:, 0] - x) + np.abs(xy[:, 1] - y)))
        out.append([x, y, score, float(raw[i, 2] / sx), float(raw[i, 3] / sy)])
    return out


def cmd_rows(a) -> None:
    from training.data_prep.segment_decode import (
        iter_frames_from_segments,  # noqa: PLC0415
    )
    from video_grouper.inference import detr_detector as D  # noqa: PLC0415
    from video_grouper.inference import near_detector as N  # noqa: PLC0415
    from video_grouper.inference.ball_detector import (  # noqa: PLC0415
        DetectorConfig,
        DetectorFrame,
    )
    from video_grouper.inference.near_detector import (  # noqa: PLC0415
        CANVAS,
        NearBallDetector,
        NearCanvas,
    )
    from video_grouper.inference.person_tiles import (  # noqa: PLC0415
        PERSON_TILE,
        TiledPersonDetector,
        far_tiles,
        merge_person_tiles,
        tile_boxes,
    )
    from video_grouper.inference.phase_detector import persons  # noqa: PLC0415

    cached = json.loads(Path(a.cached_b).read_bytes())
    game = json.loads(
        Path(a.game_json or Path(a.segments_dir) / "game.json").read_bytes()
    )
    polygon = np.asarray(
        json.loads(Path(a.polygon).read_bytes())["polygon"]
        if a.polygon
        else game["field_polygon"],
        float,
    ).reshape(-1, 2)
    # A dev-clip b-*.json lists its frames; a production detections.json keys them.
    frames = sorted(int(f) for f in cached["frames"])
    if a.shard:  # k/n: the k-th of n contiguous chunks (parallel runs over one game)
        k, n = (int(v) for v in a.shard.split("/"))
        size = -(-len(frames) // n)
        frames = frames[k * size : (k + 1) * size]
    if a.max_samples:
        frames = frames[: a.max_samples]
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Tile geometry: the module constants are read by DetrBoxDetector at call time.
    D.TILE = a.tile
    D.TILE_OVERLAP = a.overlap
    b_session = open_session(
        Path(a.b_model), a.provider, graph=a.provider == "cuda" and not a.no_graph
    )
    sessions = {"B": b_session}
    if a.near_model:
        sessions["near"] = open_session(Path(a.near_model), a.provider)
    if a.person != "off":
        sessions["person"] = open_session(Path(a.person_model), a.provider)

    det = near = person = None
    T = defaultdict(list)
    rows_b, rows_n, people, decoded = {}, {}, {}, []
    rows_x: dict[int, dict] = {}
    extra: dict = {}
    last_people: list = []
    last_tiles: list = []
    far_origins: list = []
    t = time.perf_counter()
    for i, (g, bgr) in enumerate(
        iter_frames_from_segments(
            a.segments_dir,
            game["segments"],
            frames,
            int(game.get("video_rotation") or 0),
            hwaccel=a.hwaccel,
        )
    ):
        T["decode"].append(time.perf_counter() - t)
        H, W = bgr.shape[:2]
        if det is None:
            det = D.DetrBoxDetector(b_session, DetectorConfig(polygon, W, H, stride=1))
            det.origins = D.tile_origins(
                D.field_band_rect(polygon, W, H), a.tile, a.overlap
            )
            det._read_rect = (
                min(x for x, _ in det.origins),
                min(y for _, y in det.origins),
                max(x for x, _ in det.origins) + a.tile,
                max(y for _, y in det.origins) + a.tile,
            )
            if "near" in sessions:
                near = NearBallDetector(sessions["near"], (W, H), polygon)
                if a.near_width or a.near_full:
                    c = near.canvas
                    top, bottom = c.band_rows
                    if a.near_top is not None:
                        top = a.near_top
                    if a.near_full:  # the whole frame, downscaled
                        top, bottom = 0, H
                    a.near_width = a.near_width or N.CANVAS[0]
                    rw = min(W, a.near_width)
                    # The shipped canvas caps the width at 3840; the experiment lifts the cap.
                    N.CANVAS = (max(rw, N.CANVAS[0]), N.CANVAS[1])
                    near.canvas = NearCanvas(
                        (W, H),
                        (top, bottom),
                        (rw, max(1, round((bottom - top) * rw / W))),
                    )
                extra = {}
                for w in a.near_extra_widths:
                    # Same session, another whole-frame canvas width (one decode for both).
                    rw = min(W, w)
                    N.CANVAS = (max(rw, N.CANVAS[0]), N.CANVAS[1])
                    other = NearBallDetector(sessions["near"], (W, H), polygon)
                    other.canvas = NearCanvas(
                        (W, H), (0, H), (rw, max(1, round(H * rw / W)))
                    )
                    extra[w] = other
            if a.person == "tiles":
                person = TiledPersonDetector(sessions["person"], polygon, W, H)
            far_origins = far_tiles(polygon, W, H, PERSON_TILE)
        decoded.append(g)
        if not a.skip_b:
            t = time.perf_counter()
            rows_b[g] = [list(r) for r in det.detect(DetectorFrame(bgr, 0, 0.0))]
            T["B"].append(time.perf_counter() - t)
        if near is not None:
            t = time.perf_counter()
            rows_n[g] = near_rows(near, bgr, N)
            T["near"].append(time.perf_counter() - t)
            for w, other in extra.items():
                t = time.perf_counter()
                rows_x.setdefault(w, {})[g] = near_rows(other, bgr, N)
                T[f"near_{w}"].append(time.perf_counter() - t)
        if a.person != "off":
            t = time.perf_counter()
            if a.person == "hybrid":
                # Whole-frame pass every sample; far tiles every k-th sample, reused between.
                full = persons(bgr, sessions["person"])
                if i % a.tiles_every == 0:
                    last_tiles = tile_boxes(
                        bgr, sessions["person"], far_origins, PERSON_TILE
                    )
                last_people = [
                    list(map(float, b)) for b in merge_person_tiles(full, last_tiles)
                ]
                T["person"].append(time.perf_counter() - t)
            elif i % a.person_every == 0:
                if a.person == "tiles":
                    last_people = person.detect(bgr)
                else:
                    last_people = [
                        list(map(float, b)) for b in persons(bgr, sessions["person"])
                    ]
                T["person"].append(time.perf_counter() - t)
            else:
                T["person"].append(0.0)  # reused: counts as a free sample
            people[g] = last_people
        if (i + 1) % 50 == 0:
            print(
                json.dumps(
                    {
                        "done": i + 1,
                        "of": len(frames),
                        **{k: summary(v)["mean_ms"] for k, v in T.items()},
                    }
                ),
                flush=True,
            )
        t = time.perf_counter()
    if decoded != frames:
        raise SystemExit(f"decoded {len(decoded)} of {len(frames)} wanted frames")
    canvas = near.canvas if near is not None else None
    res = {
        "schema": "speed_rows/1",
        "set": Path(a.segments_dir).name,
        "variant": a.variant,
        "settings": {
            k: (str(v) if isinstance(v, Path) else v)
            for k, v in vars(a).items()
            if k != "func"
        },
        "width": W,
        "height": H,
        "polygon_px": polygon.tolist(),
        "tiles_per_sample": len(det.origins),
        "near_canvas": None
        if canvas is None
        else {
            "band_rows": canvas.band_rows,
            "content_size": canvas.content_size,
            "size": canvas.size,
            "default_width": CANVAS[0],
        },
        "timing": {k: summary(v) for k, v in T.items()},
        "timing_raw_ms": {k: [round(1000 * x, 2) for x in v] for k, v in T.items()},
        "frames": frames,
        "b": {str(k): v for k, v in rows_b.items()},
        "near": {str(k): v for k, v in rows_n.items()},
        "near_extra": {
            str(w): {
                "canvas": {
                    "band_rows": o.canvas.band_rows,
                    "content_size": o.canvas.content_size,
                    "size": o.canvas.size,
                },
                "rows": {str(k): v for k, v in rows_x.get(w, {}).items()},
            }
            for w, o in extra.items()
        },
        "people": {str(k): v for k, v in people.items()},
        "provenance": provenance(
            {"B": a.b_model, "near": a.near_model, "person": a.person_model}
        ),
    }
    out.write_text(json.dumps(res, default=str))
    print(
        json.dumps(
            {
                "variant": a.variant,
                "set": res["set"],
                "tiles": res["tiles_per_sample"],
                "timing": res["timing"],
            }
        ),
        flush=True,
    )


# --------------------------------------------------------------------------- score

DEV = (("p01", 71450, 72651), ("p02", 48153, 49354), ("p03", 22372, 23573))
LABELS = Path(
    r"C:\Users\markb\projects\_handoff\artifacts\framer\dense-label-sets-20261211\labels-backup"
)


def match(ref, new, floor=0.07, px=2.0, ds=0.02, dsize=None):
    """TOLERANCE.md rule on one frame's merged lists: unmatched strong reference rows, strong rows
    only in ``new``, and whether top-1 agrees (or the two best reference scores are within 0.02)."""
    used, miss = set(), 0
    for r in sorted(ref, key=lambda r: -r[2]):
        cand = [
            (np.hypot(r[0] - s[0], r[1] - s[1]), j)
            for j, s in enumerate(new)
            if j not in used
            and np.hypot(r[0] - s[0], r[1] - s[1]) <= px
            and abs(r[2] - s[2]) <= ds
            and (dsize is None or len(r) < 4 or abs(r[3] - s[3]) <= dsize)
        ]
        if cand:
            used.add(min(cand)[1])
        elif r[2] >= floor:
            miss += 1
    extra = sum(1 for j, s in enumerate(new) if j not in used and s[2] >= floor)
    top_ok = True
    if ref and new:
        rs = sorted(ref, key=lambda r: -r[2])
        a, b = rs[0], max(new, key=lambda r: r[2])
        tie = len(rs) > 1 and rs[0][2] - rs[1][2] <= 0.02
        top_ok = tie or np.hypot(a[0] - b[0], a[1] - b[1]) <= px
    return miss, extra, top_ok


def cmd_score(a) -> None:
    sys.path.insert(0, str(REPO))
    import inspect  # noqa: PLC0415

    from training.cli.b_person_rows import encode_candidates  # noqa: PLC0415
    from training.cli.framer_measure import RenderedView, ball_in_frame  # noqa: PLC0415
    from video_grouper.inference import near_detector as N  # noqa: PLC0415
    from video_grouper.inference.experiment_framer import (  # noqa: PLC0415
        config_from_overrides,
        plan_clip,
    )
    from video_grouper.inference.near_detector import NearCanvas  # noqa: PLC0415
    from video_grouper.pipeline.steps import clip_framer  # noqa: PLC0415

    src = inspect.getsource(clip_framer.solve_clip_framer)
    lit = src[src.index("config_from_overrides(\n") :]
    lit = lit[lit.index("{") :]
    d = 0
    for j, c in enumerate(lit):
        d += (c == "{") - (c == "}")
        if d == 0:
            break
    tc, pc = config_from_overrides(
        eval(lit[: j + 1])
    )  # same literal as dev.py (tile-replay)
    rows_dir = Path(a.rows_dir)
    tot = {"hit": 0, "n": 0}
    per = {}
    parity = defaultdict(lambda: {"frames": 0, "miss": 0, "extra": 0, "top_diff": 0})
    timing = defaultdict(list)
    prov = None
    filled: set[str] = set()
    for tag, g0, g1 in DEV:
        f = next(rows_dir.glob(f"*{tag}*.json"))
        r = json.loads(f.read_bytes())
        if a.fill:
            # Parts this run skipped come from the fill run (same frames, same code).
            base = json.loads(next(Path(a.fill).glob(f"*{tag}*.json")).read_bytes())
            assert base["frames"] == r["frames"], tag
            for part, key in (("b", "B"), ("near", "near"), ("people", "person")):
                if not r[part]:
                    r[part] = base[part]
                    r["timing_raw_ms"][key] = base["timing_raw_ms"][key]
                    if part == "near":
                        r["near_canvas"] = base["near_canvas"]
                    filled.add(part)
        prov = prov or r["provenance"]
        W, H = r["width"], r["height"]
        poly = np.asarray(r["polygon_px"], float)
        fr = r["frames"]
        for k, v in r["timing_raw_ms"].items():
            timing[k] += v
        balls = [
            encode_candidates(
                [tuple(x) for x in r["b"][str(g)]], poly.astype(np.float32), W, H
            ).tolist()
            for g in fr
        ]
        people = [
            (
                np.asarray(r["people"].get(str(g), []), float).reshape(-1, 4)
                / [W, H, W, H]
            ).tolist()
            for g in fr
        ]
        near = {str(g): [x[:3] for x in r["near"].get(str(g), [])] for g in fr}
        nc = r.get("near_canvas")
        if nc:
            N.CANVAS = (max(nc["content_size"][0], N.CANVAS[0]), N.CANVAS[1])
        canvas = (
            NearCanvas((W, H), tuple(nc["band_rows"]), tuple(nc["content_size"]))
            if nc
            else None
        )
        lab = [
            {
                "frame": int(x["frame_idx"]),
                "action": x["action"],
                "xy": [float(x["x"]), float(x["y"])],
            }
            for x in json.loads(
                next(LABELS.glob(f"*_{tag}_*.labels.json")).read_bytes()
            )
            if x.get("action") in ("ball", "obscured") and x.get("x") is not None
        ]
        obs = {
            "width": W,
            "height": H,
            "field": poly / [W, H],
            "frames": np.asarray(fr),
            "times": np.asarray(fr) / 20.0,
            "balls": balls,
            "player_boxes": people,
        }
        cmds, _, _ = plan_clip(
            obs,
            near,
            g0,
            g1,
            hybrid=True,
            track_cfg=tc,
            path_cfg=pc,
            field_size=clip_framer.field_size_for_clip({}, "11v11"),
            near_canvas=canvas,
            recover_camera_track=True,
        )
        rows = ball_in_frame(RenderedView(poly, W, H), cmds, g0, lab)["rows"]
        v = [x for x in rows if x["action"] == "ball"]
        hit = sum(x["in_frame"] for x in v)
        per[tag] = {
            "in_frame": hit,
            "labels": len(v),
            "missed": [x["frame"] for x in v if not x["in_frame"]],
        }
        tot["hit"] += hit
        tot["n"] += len(v)
        if a.reference:
            ref = json.loads(next(Path(a.reference).glob(f"*{tag}*.json")).read_bytes())
            for kind, dsize in (("b", 2.0), ("near", None)):
                for g in fr:
                    m, e, ok = match(
                        ref[kind].get(str(g), []), r[kind].get(str(g), []), dsize=dsize
                    )
                    p = parity[kind]
                    p["frames"] += 1
                    p["miss"] += m
                    p["extra"] += e
                    p["top_diff"] += not ok
        print(tag, per[tag]["in_frame"], "/", per[tag]["labels"], flush=True)
    res = {
        "rows_dir": str(rows_dir),
        "ball_in_frame": f"{tot['hit']}/{tot['n']}",
        "per_clip": per,
        "ms_per_sample": {k: round(float(np.mean(v)), 1) for k, v in timing.items()},
        "parity_vs": a.reference,
        "filled_from": a.fill,
        "filled_parts": sorted(filled),
        "parity": dict(parity),
        "rows_provenance": prov,
        "scorer_provenance": provenance({}),
    }
    Path(a.output).write_text(json.dumps(res, indent=1, default=str))
    print(
        json.dumps({k: res[k] for k in ("ball_in_frame", "ms_per_sample", "parity")}),
        flush=True,
    )


def rgb_consume(est, frame, index: int) -> None:
    """The earlier consume: whole-frame rgb24, then gray crops (no luma-plane path)."""
    from video_grouper.pipeline.steps import motion_analysis as M  # noqa: PLC0415

    luma_formats = M._LUMA_FIRST_FORMATS
    M._LUMA_FIRST_FORMATS = frozenset()
    try:
        est.consume(frame, index)
    finally:
        M._LUMA_FIRST_FORMATS = luma_formats


def cmd_motion(a) -> None:
    """Motion estimator cost and output on a clip: the shipped consume against cheaper inputs.

    Variants: ``prod`` (the earlier whole-frame rgb24, then gray crops), ``yplane`` (the shipped
    consume: the decoder's luma plane, cropped in place), ``light`` (the 0.5x strength). Each
    variant decodes the clip once; the report gives ms per frame and the largest difference of
    every frame's sampling_affine from ``prod``.
    """
    import av  # noqa: PLC0415

    from video_grouper.pipeline.steps import motion_analysis as M  # noqa: PLC0415

    polygon = np.asarray(
        json.loads(Path(a.polygon).read_bytes())["polygon"], np.float32
    ).reshape(-1, 2)
    results, affines = {}, {}
    for name in a.variants.split(","):
        strength = "light" if name.startswith("light") else "standard"
        est = M.MotionEstimator(
            polygon,
            M.MotionAnalysisConfig(stabilization_strength=strength),
            a.video,
            phase_workers=a.phase_workers,
        )
        consume = (
            (lambda f, i, e=est: rgb_consume(e, f, i))
            if name == "prod"
            else est.consume
        )
        times = []
        with av.open(a.video) as c:
            st = c.streams.video[0]
            st.thread_type = "AUTO"
            st.thread_count = a.decode_threads
            for i, frame in enumerate(c.decode(st)):
                t = time.perf_counter()
                consume(frame, i)
                times.append(time.perf_counter() - t)
        motion = est.finish("bench")
        est.close()
        aff = np.asarray([f.sampling_affine for f in motion.frames], float)
        affines[name] = aff
        results[name] = {"consume": summary(times)}
    ref = affines.get("prod")
    for name, aff in affines.items():
        if ref is not None and len(aff) == len(ref):
            d = np.abs(aff - ref)
            results[name]["max_abs_diff_vs_prod"] = {
                "tx_px": float(d[:, 0, 2].max()),
                "ty_px": float(d[:, 1, 2].max()),
                "linear": float(d[:, :, :2].max()),
            }
    out = {
        "video": a.video,
        "frames": len(ref) if ref is not None else None,
        "phase_workers": a.phase_workers,
        "variants": results,
        "provenance": provenance({}),
    }
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(results))


def cmd_motion_game(a) -> None:
    """A whole game through the shipped estimator, as analyze_motion runs it (decode threads and
    phase workers 3), with progress lines. The first --compare-frames frames also feed an
    estimator on the earlier rgb24 path, alternating which runs first, for a same-frame cost
    comparison. Writes the render-motion track to --output and a summary beside it."""
    import av  # noqa: PLC0415

    from video_grouper.pipeline.steps import motion_analysis as M  # noqa: PLC0415
    from video_grouper.pipeline.steps.render import _load_field  # noqa: PLC0415

    polygon = _load_field(str(a.polygon))
    cfg = M.MotionAnalysisConfig(stabilization_strength=a.strength)
    t0 = time.perf_counter()
    digest = sha256(a.video)
    print(f"sha256 {digest} in {time.perf_counter() - t0:.0f}s", flush=True)
    est = M.MotionEstimator(polygon, cfg, str(a.video), phase_workers=a.workers)
    twin = (
        M.MotionEstimator(polygon, cfg, str(a.video), phase_workers=a.workers)
        if a.compare_frames
        else None
    )
    shipped, earlier, paired = [], [], []
    formats = set()
    t0 = last = time.perf_counter()
    with av.open(str(a.video)) as media:
        stream = media.streams.video[0]
        stream.thread_type, stream.thread_count = "AUTO", a.workers
        est._set_geometry(stream.width, stream.height, stream.time_base)
        for index, frame in enumerate(media.decode(stream)):
            formats.add(frame.format.name)
            order = ("shipped", "earlier") if index % 2 else ("earlier", "shipped")
            for path in order if twin is not None else ("shipped",):
                t = time.perf_counter()
                if path == "shipped":
                    est.consume(frame, index)
                    shipped.append(time.perf_counter() - t)
                else:
                    rgb_consume(twin, frame, index)
                    earlier.append(time.perf_counter() - t)
            if twin is not None and index + 1 >= a.compare_frames:
                paired = [np.asarray(est.deltas), np.asarray(twin.deltas)]
                twin.close()
                twin = None
            if index % a.log_every == 0 and index:
                now = time.perf_counter()
                print(
                    f"frame {index} {a.log_every / (now - last):.2f} fps "
                    f"consume median {1000 * np.median(shipped[-a.log_every :]):.0f} ms "
                    f"elapsed {(now - t0) / 60:.1f} min",
                    flush=True,
                )
                last = now
    est.close()
    motion = est.finish(digest)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text(motion.model_dump_json(), encoding="utf-8")
    out = {
        "video": str(a.video),
        "video_sha256": digest,
        "frames": len(motion.frames),
        "pixel_formats": sorted(formats),
        "strength": a.strength,
        "workers": a.workers,
        "wall_min": round((time.perf_counter() - t0) / 60, 1),
        "consume_shipped_all": summary(shipped),
        "consume_shipped_compared": summary(shipped[: len(earlier)]),
        "consume_earlier_rgb_compared": summary(earlier),
        "compared_delta_max_abs": (
            np.abs(paired[0] - paired[1]).max(0).tolist() if paired else None
        ),
        "output_sha256": sha256(a.output),
        "provenance": provenance({}),
    }
    Path(str(a.output) + ".summary.json").write_text(
        json.dumps(out, indent=1, default=str)
    )
    print(json.dumps(out, default=str), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(required=True)
    q = sub.add_parser("profile")
    q.add_argument("--video", type=Path, required=True)
    q.add_argument("--polygon", type=Path, required=True)
    q.add_argument("--b-model", type=Path)
    q.add_argument("--near-model", type=Path)
    q.add_argument("--person-model", type=Path)
    q.add_argument("--provider", choices=("cuda", "dml", "cpu"), required=True)
    q.add_argument("--motion", action="store_true")
    q.add_argument("--decode-only", action="store_true")
    q.add_argument("--decode-threads", type=int, default=0)
    q.add_argument("--hwaccel", help="decode-only: d3d11va, cuda, ...")
    q.add_argument("--max-frames", type=int, default=0)
    q.add_argument("--output", type=Path, required=True)
    q.set_defaults(func=cmd_profile)
    q = sub.add_parser("rows")
    q.add_argument("--segments-dir", type=Path, required=True)
    q.add_argument(
        "--cached-b",
        type=Path,
        required=True,
        help="dev-clip b-*.json or detections.json: the sampled frames",
    )
    q.add_argument("--game-json", type=Path, help="default: <segments-dir>/game.json")
    q.add_argument(
        "--polygon", type=Path, help="field_polygon.json; default: game.json"
    )
    q.add_argument("--b-model", type=Path, required=True)
    q.add_argument("--near-model", type=Path)
    q.add_argument("--person-model", type=Path)
    q.add_argument("--provider", choices=("cuda", "dml", "cpu"), required=True)
    q.add_argument("--no-graph", action="store_true")
    q.add_argument("--tile", type=int, default=560)
    q.add_argument("--overlap", type=int, default=64)
    q.add_argument(
        "--person", choices=("tiles", "full", "hybrid", "off"), default="tiles"
    )
    q.add_argument(
        "--tiles-every", type=int, default=1, help="hybrid: far tiles every k-th sample"
    )
    q.add_argument("--person-every", type=int, default=1)
    q.add_argument("--near-width", type=int, default=0)
    q.add_argument("--near-top", type=int)
    q.add_argument("--near-full", action="store_true", help="Near on the whole frame")
    q.add_argument(
        "--shard", help="k/n: run only the k-th of n contiguous frame chunks"
    )
    q.add_argument(
        "--near-extra-widths",
        type=lambda v: [int(x) for x in v.split(",") if x],
        default=[],
        help="more whole-frame Near canvas widths, same decode",
    )
    q.add_argument("--hwaccel", action="store_true")
    q.add_argument("--skip-b", action="store_true", help="score fills B from --fill")
    q.add_argument("--max-samples", type=int, default=0)
    q.add_argument("--variant", required=True)
    q.add_argument("--output", type=Path, required=True)
    q.set_defaults(func=cmd_rows)
    q = sub.add_parser("motion")
    q.add_argument("--video", required=True)
    q.add_argument("--polygon", required=True)
    q.add_argument("--variants", default="prod,yplane,light")
    q.add_argument("--phase-workers", type=int, default=3)
    q.add_argument("--decode-threads", type=int, default=8)
    q.add_argument("--output", required=True)
    q.set_defaults(func=cmd_motion)
    q = sub.add_parser("motion-game")
    q.add_argument("--video", type=Path, required=True)
    q.add_argument("--polygon", type=Path, required=True)
    q.add_argument("--strength", default="standard")
    q.add_argument("--workers", type=int, default=3)
    q.add_argument("--compare-frames", type=int, default=600)
    q.add_argument("--log-every", type=int, default=1000)
    q.add_argument("--output", type=Path, required=True)
    q.set_defaults(func=cmd_motion_game)
    q = sub.add_parser("score")
    q.add_argument("--rows-dir", type=Path, required=True)
    q.add_argument("--reference", type=Path)
    q.add_argument("--fill", type=Path, help="rows dir supplying parts a run skipped")
    q.add_argument("--output", type=Path, required=True)
    q.set_defaults(func=cmd_score)
    a = p.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
