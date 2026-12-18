"""INT8 (ONNX Runtime static QDQ) copies of the far-ball B detector on a laptop GPU (2026-12-17).

``tiles``   real detector tiles for calibration and timing: for each sampled human ball label of the
            given tuning games, one 560-px tile holding the ball (at a random offset) and
            ``--others`` random tiles in the rows around it, resized to the model input exactly as
            DetrBoxDetector does. Saved as uint8 RGB (normalised at use).
``quant``   quant_pre_process + quantize_static (QDQ) on the tiles; variants by op types, activation
            type, calibration method and excluded-node regex.
``bench``   per-tile ms, fp32 against each INT8 copy, interleaved on one EP (dml, cpu); then
            full-frame parity on labelled frames of a held-out game: DetrBoxDetector fp32 on DirectML
            is the reference, each candidate is a (model, EP) pair. Reports the TOLERANCE.md rule
            (S:/perf-dml-20261216/TOLERANCE.md) and looser recall / score deltas.
"""

import argparse
import json
import random
import re
import time
from pathlib import Path

import cv2
import numpy as np

from training.cli.detect_speed_bench import match, open_session, provenance, sha256
from training.cli.xe_fixed_cost_bench import load_polygon, write

UNC = "//192.168.86.152/video"  # the server's video share (F:\ on the server)


def _game(labels_dir: Path):
    g = json.loads((labels_dir / "game.json").read_bytes())
    rows = [
        r
        for r in json.loads((labels_dir / "labels.json").read_bytes())["rows"]
        if r["action"] == "ball"
    ]
    vdir = Path(UNC) / Path(g["video_dir"]).relative_to(Path(g["video_dir"]).anchor)
    return g, rows, vdir


def _frames(labels_dir: Path, n: int, segs: int = 3):
    """``(label_row, bgr)`` for ``n`` ball labels, spread evenly over the labels of ``segs``
    segments taken evenly across the game (a frame-exact read demuxes its whole 5-min segment
    over the share, so the frames are kept to a few segments)."""
    from training.data_prep.segment_decode import (  # noqa: PLC0415
        iter_frames_from_segments,
    )

    g, rows, vdir = _game(labels_dir)
    assert int(g.get("video_rotation") or 0) == 0, "rotated game"
    seg_of = {}
    for s in g["segments"]:
        lo = int(s["global_offset"])
        for r in rows:
            if lo <= r["frame"] < lo + int(s["frames"]):
                seg_of.setdefault(s["seg"], []).append(r)
    busy = [k for k in seg_of if len(seg_of[k]) >= 6]
    keep = [busy[int(i)] for i in np.linspace(0, len(busy) - 1, min(segs, len(busy)))]
    pool = sorted((r for k in keep for r in seg_of[k]), key=lambda r: r["frame"])
    pick = [pool[int(i)] for i in np.linspace(0, len(pool) - 1, min(n, len(pool)))]
    by = {r["frame"]: r for r in pick}
    for gf, bgr in iter_frames_from_segments(vdir, g["segments"], by, 0, hwaccel=False):
        yield by[gf], bgr


def _input_spec(model: Path):
    from video_grouper.inference import detr_detector as D  # noqa: PLC0415

    s = open_session(model, "cpu")
    i = s.get_inputs()[0]
    h, w = int(i.shape[2]), int(i.shape[3])
    mean, std = D._normalisation(s)
    return (h, w), mean, std


def _blob(tile_u8, mean, std):
    x = (tile_u8.astype(np.float32) / 255.0 - mean) / std
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def cmd_tiles(a) -> None:
    from video_grouper.inference.detr_detector import TILE  # noqa: PLC0415

    (h, w), _, _ = _input_spec(a.model)
    rng = random.Random(a.seed)
    tiles, meta = [], []
    for d in a.games:
        for r, bgr in _frames(Path(d), a.frames_per_game, 2):
            H, W = bgr.shape[:2]
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            lx, ly = r["xy"]
            m = 40
            x = int(np.clip(lx - rng.randint(m, TILE - m), 0, W - TILE))
            y = int(np.clip(ly - rng.randint(m, TILE - m), 0, H - TILE))
            boxes = [(x, y, True)]
            for _ in range(a.others):
                oy = int(
                    np.clip(ly - TILE // 2 + rng.randint(-TILE, TILE), 0, H - TILE)
                )
                boxes.append((rng.randint(0, W - TILE), oy, False))
            for x, y, ball in boxes:
                t = rgb[y : y + TILE, x : x + TILE]
                tiles.append(cv2.resize(t, (w, h), interpolation=cv2.INTER_LINEAR))
                meta.append([Path(d).name, r["frame"], x, y, ball])
            print(f"{Path(d).name} frame {r['frame']} tiles {len(tiles)}", flush=True)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.output, tiles=np.stack(tiles), meta=np.asarray(meta, dtype=object))
    print(json.dumps({"output": a.output, "tiles": len(tiles), "input_hw": [h, w]}))


def cmd_quant(a) -> None:
    import onnx  # noqa: PLC0415
    from onnxruntime.quantization import (  # noqa: PLC0415
        CalibrationDataReader,
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import (  # noqa: PLC0415
        quant_pre_process,
    )

    _, mean, std = _input_spec(a.model)
    tiles = np.load(a.tiles, allow_pickle=True)["tiles"]
    name = onnx.load(str(a.model), load_external_data=False).graph.input[0].name

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.i = 0

        def get_next(self):
            if self.i >= len(tiles):
                return None
            self.i += 1
            return {name: _blob(tiles[self.i - 1], mean, std)}

    pre = Path(a.output).with_suffix(".pre.onnx")
    if not pre.exists():
        quant_pre_process(str(a.model), str(pre), skip_symbolic_shape=True)
    m = onnx.load(str(pre))
    nodes = list(m.graph.node)
    exclude = [n.name for n in nodes if a.exclude and re.search(a.exclude, n.name)]
    ops = None if a.ops == "all" else a.ops.split(",")
    # ORT raises "No data is collected" when the tile count is a multiple of the flush size.
    flush = 8
    while len(tiles) % flush == 0:
        flush += 1
    t = time.time()
    quantize_static(
        str(pre),
        str(a.output),
        Reader(),
        quant_format=QuantFormat.QDQ if a.format == "qdq" else QuantFormat.QOperator,
        op_types_to_quantize=ops,
        per_channel=a.per_channel,
        activation_type=QuantType.QUInt8 if a.act == "u8" else QuantType.QInt8,
        weight_type=QuantType.QInt8,
        nodes_to_exclude=exclude,
        calibrate_method={
            "minmax": CalibrationMethod.MinMax,
            "percentile": CalibrationMethod.Percentile,
            "entropy": CalibrationMethod.Entropy,
        }[a.calib],
        extra_options={"CalibMaxIntermediateOutputs": flush, "WeightSymmetric": True},
    )
    # quantize_static does not always carry custom metadata (normalisation lives there).
    src = onnx.load(str(a.model), load_external_data=False)
    out = onnx.load(str(a.output))
    have = {p.key for p in out.metadata_props}
    for p in src.metadata_props:
        if p.key not in have:
            out.metadata_props.add(key=p.key, value=p.value)
    onnx.save(out, str(a.output))
    print(
        json.dumps(
            {
                "output": a.output,
                "sha256": sha256(a.output),
                "ops": a.ops,
                "format": a.format,
                "act": a.act,
                "calib": a.calib,
                "per_channel": a.per_channel,
                "excluded_nodes": len(exclude),
                "quantize_s": round(time.time() - t, 1),
                "qdq_nodes": sum(n.op_type == "QuantizeLinear" for n in out.graph.node),
            }
        ),
        flush=True,
    )


def _per_tile(models, ep, tiles, n, warmup, mean, std):
    sess, failed = {}, {}
    for k, p in models.items():
        try:
            sess[k] = open_session(Path(p), ep)
        except Exception as e:  # noqa: BLE001 - e.g. DirectML refuses some QDQ graphs
            failed[k] = {"error": str(e)[-160:]}
    name = next(iter(sess.values())).get_inputs()[0].name
    times = {k: [] for k in sess}
    keys = list(sess)
    for i in range(n + warmup):
        blob = _blob(tiles[i % len(tiles)], mean, std)
        order = keys if i % 2 == 0 else keys[::-1]
        for k in order:
            t = time.perf_counter()
            sess[k].run(None, {name: blob})
            if i >= warmup:
                times[k].append(time.perf_counter() - t)
    return {
        k: {
            "n": len(v),
            "median_ms": round(1000 * float(np.median(v)), 1),
            "p10_ms": round(1000 * float(np.percentile(v, 10)), 1),
            "p90_ms": round(1000 * float(np.percentile(v, 90)), 1),
        }
        for k, v in times.items()
    } | failed


def _loose(ref, new, thr, px=4.0):
    """Recall of reference rows >= thr by any new row within px; |score delta| of those matches;
    new-only rows >= thr; top-1 within px."""
    hit, deltas = 0, []
    strong = [r for r in ref if r[2] >= thr]
    for r in strong:
        d = [(np.hypot(r[0] - s[0], r[1] - s[1]), s) for s in new]
        d = [x for x in d if x[0] <= px]
        if d:
            hit += 1
            deltas.append(abs(r[2] - min(d, key=lambda x: x[0])[1][2]))
    extra = sum(
        1
        for s in new
        if s[2] >= thr
        and not any(np.hypot(r[0] - s[0], r[1] - s[1]) <= px for r in ref)
    )
    return len(strong), hit, deltas, extra


def _clip_samples(video, n):
    """Every 4th frame of a local clip, as the fp16 test sampled it; no labels (xy None)."""
    import av  # noqa: PLC0415

    from video_grouper.utils.video_rotation import refuse_rotated  # noqa: PLC0415

    with av.open(video) as c:
        st = c.streams.video[0]
        st.thread_type = "AUTO"
        k = 0
        for i, f in enumerate(c.decode(st)):
            if i == 0:
                refuse_rotated(f, video)
            if i % 4 == 0:
                if k >= n:
                    return
                k += 1
                yield {"frame": i, "xy": None}, f.to_ndarray(format="bgr24")


def cmd_bench(a) -> None:
    import av  # noqa: PLC0415

    from video_grouper.inference import detr_detector as D  # noqa: PLC0415
    from video_grouper.inference.ball_detector import (  # noqa: PLC0415
        DetectorConfig,
        DetectorFrame,
    )

    (h, w), mean, std = _input_spec(a.fp32)
    tiles = np.load(a.tiles, allow_pickle=True)["tiles"]
    cands = dict(c.split("=") for c in a.int8.split(","))
    res = {
        "fp32": {"path": a.fp32, "sha256": sha256(a.fp32)},
        "int8": {k: {"path": p, "sha256": sha256(p)} for k, p in cands.items()},
        "tiles": {"path": a.tiles, "sha256": sha256(a.tiles)},
        "per_tile": {},
    }
    for ep, n in (("dml", a.tile_n_dml), ("cpu", a.tile_n_cpu)):
        if n:
            res["per_tile"][ep] = _per_tile(
                {"fp32": a.fp32} | cands, ep, tiles, n, 3, mean, std
            )
            print(json.dumps({ep: res["per_tile"][ep]}), flush=True)
    if a.parity_frames:
        if a.parity_video:
            with av.open(a.parity_video) as c:
                W, H = c.streams.video[0].width, c.streams.video[0].height
            source = _clip_samples(a.parity_video, a.parity_frames)
        else:
            g, _, _ = _game(Path(a.parity_game))
            W, H = g["segments"][0]["w"], g["segments"][0]["h"]
            source = _frames(Path(a.parity_game), a.parity_frames, 2)
        poly = load_polygon(a.polygon)
        dets = {}
        for key, path, ep in [("fp32@dml", a.fp32, "dml")] + [
            (f"{k}@{ep}", p, ep)
            for k, p in cands.items()
            for ep in a.parity_eps.split(",")
        ]:
            dets[key] = D.DetrBoxDetector(
                open_session(Path(path), ep), DetectorConfig(poly, W, H, stride=1)
            )
        thrs = [float(x) for x in a.thresholds.split(",")]
        acc = {
            k: {
                "frames": 0,
                "rule_miss": 0,
                "rule_extra": 0,
                "rule_top_diff": 0,
                "top1_within_4px": 0,
                "per_sample_s": [],
                "label_hit": {str(t): 0 for t in thrs},
                **{f"thr{t}": [0, 0, [], 0] for t in thrs},
            }
            for k in dets
        }
        cpu_limit = a.cpu_parity_frames
        for i, (r, bgr) in enumerate(source):
            out = {}
            for k, d in dets.items():
                if k.endswith("@cpu") and i >= cpu_limit:
                    continue
                t = time.perf_counter()
                out[k] = [list(x) for x in d.detect(DetectorFrame(bgr, 0, 0.0))]
                acc[k]["per_sample_s"].append(time.perf_counter() - t)
            ref = out["fp32@dml"]
            for k, new in out.items():
                A = acc[k]
                A["frames"] += 1
                for t in thrs:
                    A["label_hit"][str(t)] += any(
                        s[2] >= t
                        and (
                            r["xy"] is None
                            or np.hypot(s[0] - r["xy"][0], s[1] - r["xy"][1]) <= 20
                        )
                        for s in new
                    )
                if k == "fp32@dml":
                    continue
                m, e, ok = match(ref, new, dsize=2.0)
                A["rule_miss"] += m
                A["rule_extra"] += e
                A["rule_top_diff"] += not ok
                if ref and new:
                    a1, b1 = max(ref, key=lambda x: x[2]), max(new, key=lambda x: x[2])
                    A["top1_within_4px"] += np.hypot(a1[0] - b1[0], a1[1] - b1[1]) <= 4
                for t in thrs:
                    s, hit, dl, ex = _loose(ref, new, t)
                    T = A[f"thr{t}"]
                    T[0] += s
                    T[1] += hit
                    T[2] += dl
                    T[3] += ex
            print(
                json.dumps(
                    {"frame": r["frame"], **{k: len(v) for k, v in out.items()}}
                ),
                flush=True,
            )
        par = {}
        for k, A in acc.items():
            p = {
                "frames": A["frames"],
                "per_sample_s_median": round(float(np.median(A["per_sample_s"])), 2)
                if A["per_sample_s"]
                else None,
                "label_hit_within_20px": A["label_hit"],
            }
            if k != "fp32@dml":
                p |= {
                    "tolerance_rule": {
                        "miss": A["rule_miss"],
                        "extra": A["rule_extra"],
                        "top_diff": A["rule_top_diff"],
                        "passes": A["rule_miss"] + A["rule_extra"] + A["rule_top_diff"]
                        == 0,
                    },
                    "top1_within_4px": int(A["top1_within_4px"]),
                }
                for t in thrs:
                    s, hit, dl, ex = A[f"thr{t}"]
                    p[f"at_{t}"] = {
                        "ref_rows": s,
                        "recall_4px": round(hit / s, 4) if s else None,
                        "new_only_rows": ex,
                        "score_delta_median": round(float(np.median(dl)), 4)
                        if dl
                        else None,
                        "score_delta_p95": round(float(np.percentile(dl, 95)), 4)
                        if dl
                        else None,
                        "score_delta_max": round(float(max(dl)), 4) if dl else None,
                    }
            par[k] = p
        res["parity"] = {
            "source": a.parity_video or Path(a.parity_game).name,
            "label_hit_means": "candidate >= t (within 20 px of the label when labelled)",
            "results": par,
        }
    res["provenance"] = provenance({})
    write(a.output, res)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True)
    q = sub.add_parser("tiles")
    q.add_argument("--model", type=Path, required=True)
    q.add_argument("--games", nargs="+", required=True, help="tuning-labels game dirs")
    q.add_argument("--frames-per-game", type=int, default=17)
    q.add_argument("--others", type=int, default=3)
    q.add_argument("--seed", type=int, default=20261217)
    q.add_argument("--output", required=True)
    q.set_defaults(func=cmd_tiles)
    q = sub.add_parser("quant")
    q.add_argument("--model", type=Path, required=True)
    q.add_argument("--tiles", required=True)
    q.add_argument("--ops", default="all", help="all, or e.g. Conv,MatMul,Gemm")
    q.add_argument("--act", choices=("u8", "s8"), default="u8")
    q.add_argument(
        "--calib", choices=("minmax", "percentile", "entropy"), default="minmax"
    )
    q.add_argument("--per-channel", action="store_true")
    q.add_argument("--format", choices=("qdq", "qop"), default="qdq")
    q.add_argument("--exclude", default="", help="regex of node names kept fp32")
    q.add_argument("--output", required=True)
    q.set_defaults(func=cmd_quant)
    q = sub.add_parser("bench")
    q.add_argument("--fp32", required=True)
    q.add_argument("--int8", required=True, help="label=path,...")
    q.add_argument("--tiles", required=True)
    q.add_argument("--tile-n-dml", type=int, default=40)
    q.add_argument("--tile-n-cpu", type=int, default=20)
    q.add_argument("--parity-game", default="")
    q.add_argument("--parity-video", default="", help="local clip; every 4th frame")
    q.add_argument("--polygon", default="")
    q.add_argument("--parity-frames", type=int, default=0)
    q.add_argument("--parity-eps", default="dml")
    q.add_argument("--cpu-parity-frames", type=int, default=0)
    q.add_argument("--thresholds", default="0.07,0.3,0.5")
    q.add_argument("--output", required=True)
    q.set_defaults(func=cmd_bench)
    a = p.parse_args()
    if hasattr(
        __import__("ctypes"), "windll"
    ):  # BelowNormal: replay arms on this box win
        import ctypes  # noqa: PLC0415

        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), 0x4000)
    a.func(a)


if __name__ == "__main__":
    main()
