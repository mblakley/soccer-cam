"""Run the trained tile gate and small tile detector over a whole game, for the replay harness.

GPU job (ONNX Runtime CUDA on the exported fp32 ONNX files: the files that would ship). Frames are
indexed as the product indexes them (decode order from 0, ``ball_detector.inline_frames``); the
keys come from the game's own production ``detections.json`` so every score lines up with B's
replayed rows. Before anything is written, B itself is run on the first ``--check`` keys and its
merged rows must match ``detections.json`` (frame alignment and tile cut parity); otherwise the
job stops (exit 4).

Outputs in ``--out``:
- ``gate_scores.npz``: keys, tiles (origins), scores [key, tile] float32, at every key.
- ``small_rows.json``: {key: [[x, y, score, size, tile], ...]} per-tile rows before any merge, at
  the keys in ``--small-keys`` (default every other key: the stride-8 samples).
- ``manifest.json``: hashes of video head/tail, models, detections file, code.

Evaluation-only games are the intended input here; nothing from this job may be used to train.

Usage: python -m training.experiments.tile_gate.infer_games --video V --game-json G --detections D
       --gate gate.onnx --small small.onnx --b-model B.onnx --out DIR
"""

import argparse
import json
import time
from pathlib import Path

import av
import cv2
import numpy as np
import onnxruntime as ort

from training.experiments.tile_gate.build_dataset import b_tiles, git_sha
from training.experiments.tile_gate.common import (
    GATE_SIZE,
    SMALL_SIZE,
    TILE,
    band_tiles,
    cut_tile,
    decode_small,
    five_channels,
    jpeg,
    sha256_file,
    sha256_head_tail,
    unjpeg,
)
from video_grouper.inference.ball_detector import DetectorConfig
from video_grouper.inference.detr_detector import (
    MERGE_RADIUS,
    TOP_K,
    DetrBoxDetector,
    merge,
)
from video_grouper.inference.ort_cuda import create_ort_session
from video_grouper.inference.world_geometry import polygon_sha256
from video_grouper.utils.video_rotation import refuse_rotated


def batch_inputs(rgb, m2, p2, tiles, read_origin, size):
    xs, hw = [], []
    for o in tiles:
        a, th, tw = cut_tile(rgb, o, read_origin)
        b, _, _ = cut_tile(m2, o, read_origin)
        c, _, _ = cut_tile(p2, o, read_origin)
        xs.append(five_channels(a, b, c, size))
        hw.append((th, tw))
    return np.stack(xs), hw


def jpeg_trip(img, rgb: bool):
    """The training set's storage: JPEG q95 (RGB stored in BGR order), decoded back."""
    if rgb:
        return cv2.cvtColor(
            unjpeg(jpeg(cv2.cvtColor(img, cv2.COLOR_RGB2BGR)), False), cv2.COLOR_BGR2RGB
        )
    return unjpeg(jpeg(img), True)


def rows_match(mine, theirs, tol_px=1.5, tol_s=0.03) -> float:
    """Share of their rows (score >= 0.1) that one of mine matches."""
    t = [r for r in theirs if r[2] >= 0.1]
    if not t:
        return 1.0
    ok = sum(
        any(
            abs(m[0] - r[0]) <= tol_px
            and abs(m[1] - r[1]) <= tol_px
            and abs(m[2] - r[2]) <= tol_s
            for m in mine
        )
        for r in t
    )
    return ok / len(t)


def main():
    ap = argparse.ArgumentParser()
    for k in (
        "video",
        "game-json",
        "polygon",
        "detections",
        "gate",
        "b-model",
        "out",
    ):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument(
        "--small",
        default="",
        help="small detector ONNX (required unless --small-keys none)",
    )
    ap.add_argument(
        "--small-keys",
        default="even",
        help="'even' (every other detections key), 'all', or 'none'",
    )
    ap.add_argument("--check", type=int, default=12)
    ap.add_argument(
        "--provider",
        default="CUDAExecutionProvider",
        help="DmlExecutionProvider for a plumbing smoke test",
    )
    ap.add_argument(
        "--max-keys", type=int, default=0, help="plumbing smoke test: stop after N keys"
    )
    ap.add_argument("--chunk", type=int, default=128, help="tiles per ONNX call")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    gj = json.loads(Path(a.game_json).read_bytes())
    if int(gj.get("video_rotation", 0) or 0) != 0:
        raise SystemExit("refused: rotated game (this job does not rotate)")
    det_doc = json.loads(Path(a.detections).read_bytes())
    raw = det_doc["raw_candidate_frames"]
    keys = sorted(int(k) for k in raw)
    if a.max_keys:
        keys = keys[: a.max_keys]
    w, h = det_doc["src_w"], det_doc["src_h"]
    # The polygon B's replayed rows were made with (its sha is in the detections' input binding);
    # game.json's polygon can differ, and a different polygon is a different tile grid.
    polygon = np.asarray(json.loads(Path(a.polygon).read_bytes())["polygon"], float)
    bound = (det_doc.get("input_binding") or {}).get("polygon_sha256")
    if bound != polygon_sha256(polygon):
        raise SystemExit(
            f"refused: --polygon sha {polygon_sha256(polygon)} != detections' binding {bound}"
        )
    tiles = band_tiles(polygon, w, h)
    small_keys = set(
        keys[0::2] if a.small_keys == "even" else keys if a.small_keys == "all" else []
    )
    if small_keys and not a.small:
        raise SystemExit("--small is required unless --small-keys none")
    prov = [a.provider]
    gate = create_ort_session(ort, a.gate, providers=prov)
    small = create_ort_session(ort, a.small, providers=prov) if small_keys else None
    bsess = create_ort_session(ort, a.b_model, providers=prov)
    for s in (gate, small, bsess):
        if s is not None and s.get_providers()[0] != a.provider:
            raise SystemExit(f"refused: not on CUDA ({s.get_providers()})")
    det = DetrBoxDetector(bsess, DetectorConfig(polygon=polygon, src_w=w, src_h=h))
    if [tuple(o) for o in det.origins] != [tuple(o) for o in tiles]:
        raise SystemExit("tile grid differs from the product's")
    x0, y0, x1, y1 = det._read_rect
    # Frames read per key k: RGB of k, PyAV grey of max(k-2, 0) and of min(k+2, last frame).
    # The same clamp is the product rule at the ends of a video.
    rgb_need = set(keys)
    grey_need = {max(k - 2, 0) for k in keys} | {k + 2 for k in keys} | set(keys)
    scores = np.full((len(keys), len(tiles)), np.nan, np.float32)
    kidx = {k: i for i, k in enumerate(keys)}
    srows = {}
    rgbs, greys = {}, {}
    checked, jpeg_delta = [], []
    nk = len(keys)
    q = max(1, min(a.check, nk) // 3)
    check_keys = (
        set(keys[:q])
        | set(keys[nk // 2 : nk // 2 + q])
        | set(keys[max(0, nk - q - 1) : nk - 1])
    )
    c = av.open(a.video)
    st = c.streams.video[0]
    st.thread_type = "AUTO"
    if (st.codec_context.width, st.codec_context.height) != (w, h):
        raise SystemExit("video size differs from detections.json")
    t0 = time.time()
    pi = 0

    def run_key(k, p2_index):
        rgb = cv2.cvtColor(rgbs[k], cv2.COLOR_BGR2RGB)
        m2, p2 = greys[max(k - 2, 0)], greys[p2_index]
        if k in check_keys:
            # B parity (frame alignment, tile cut) and the gate's score change when the same tiles go
            # through the JPEG q95 round trip the training set used
            mine = merge([r for t in b_tiles(det, rgb) for r in t], MERGE_RADIUS, TOP_K)
            checked.append(rows_match(mine, [r for r in raw[str(k)] if r[4] == 0]))
            xr, _ = batch_inputs(rgb, m2, p2, tiles, (x0, y0), GATE_SIZE)
            xj, _ = batch_inputs(
                jpeg_trip(rgb, True),
                jpeg_trip(m2, False),
                jpeg_trip(p2, False),
                tiles,
                (x0, y0),
                GATE_SIZE,
            )
            sr = gate.run(["tile_score"], {"tiles": xr})[0]
            sj = gate.run(["tile_score"], {"tiles": xj})[0]
            jpeg_delta.extend(np.abs(sr - sj).tolist())
            if (
                len(checked) == 4 and np.mean(checked) < 0.9
            ):  # fail early on the first keys
                print(
                    "B parity per key",
                    checked,
                    "-> frame index or tile cut differs",
                    flush=True,
                )
                raise SystemExit(4)
        xg, _ = batch_inputs(rgb, m2, p2, tiles, (x0, y0), GATE_SIZE)
        scores[kidx[k]] = np.concatenate(
            [
                gate.run(["tile_score"], {"tiles": xg[i : i + a.chunk]})[0]
                for i in range(0, len(xg), a.chunk)
            ]
        )
        if k in small_keys:
            xs, hw = batch_inputs(rgb, m2, p2, tiles, (x0, y0), SMALL_SIZE)
            rows = []
            n = max(1, a.chunk // 4)
            for i in range(0, len(xs), n):
                hm, sz, of = small.run(
                    ["heat", "size", "offset"], {"tiles": xs[i : i + n]}
                )
                for j in range(len(hm)):
                    ti = i + j
                    th, tw = hw[ti]
                    ox, oy = tiles[ti]
                    rows += [
                        [
                            round(ox + x, 2),
                            round(oy + y, 2),
                            round(s, 4),
                            round(d, 2),
                            ti,
                        ]
                        for x, y, s, d in decode_small(hm[j, 0], sz[j, 0], of[j])
                        if x < tw and y < th
                    ]
            srows[str(k)] = rows

    def forget(upto):
        for dct in (rgbs, greys):
            for j in [j for j in dct if j < upto - 2]:
                del dct[j]

    last = -1
    for idx, fr in enumerate(c.decode(st)):
        last = idx
        if idx == 0:
            refuse_rotated(fr, a.video)
        if idx in rgb_need:
            rgbs[idx] = fr.to_ndarray(format="bgr24")[y0:y1, x0:x1]
        if idx in grey_need:
            greys[idx] = fr.to_ndarray(format="gray")[y0:y1, x0:x1]
        prev = fr
        while pi < len(keys) and idx >= keys[pi] + 2:
            run_key(keys[pi], keys[pi] + 2)
            pi += 1
            forget(keys[pi] if pi < len(keys) else idx)
            if pi % 500 == 0:
                print(
                    f"key {pi}/{len(keys)} frame {idx} {time.time() - t0:.0f}s",
                    flush=True,
                )
        if pi >= len(keys):
            break
    if last >= 0 and last not in greys:
        greys[last] = prev.to_ndarray(format="gray")[y0:y1, x0:x1]
    del prev
    c.close()
    while (
        pi < len(keys) and keys[pi] <= last
    ):  # the video ends before k+2: grey of the last frame
        k = keys[pi]
        run_key(k, max(j for j in greys if j <= min(k + 2, last)))
        pi += 1
    if pi < len(keys) or np.isnan(scores).any():
        raise SystemExit(f"only {pi} of {len(keys)} keys done (last frame {last})")
    print(
        "B parity per key (start/middle/end)",
        [round(v, 2) for v in checked],
        flush=True,
    )
    if len(checked) < len(check_keys) or np.mean(checked) < 0.9:
        print("B parity failed or incomplete: nothing written", flush=True)
        raise SystemExit(4)
    np.savez_compressed(
        out / "gate_scores.npz",
        keys=np.asarray(keys),
        tiles=np.asarray(tiles),
        scores=scores,
    )
    (out / "small_rows.json").write_text(json.dumps(srows))
    man = {
        "git": git_sha(),
        "code_sha256": {
            p.name: sha256_file(p) for p in sorted(Path(__file__).parent.glob("*.py"))
        },
        "game_id": gj.get("game_id"),
        "video": a.video,
        "video_sha256_head_tail_64MiB": sha256_head_tail(a.video),
        "detections_sha256": sha256_file(a.detections),
        "gate_onnx_sha256": sha256_file(a.gate),
        "small_onnx_sha256": sha256_file(a.small) if a.small else None,
        "b_model_sha256": sha256_file(a.b_model),
        "b_parity": checked,
        "b_parity_keys": sorted(check_keys),
        "gate_jpeg_roundtrip_abs_delta": {
            "median": float(np.median(jpeg_delta)),
            "p99": float(np.quantile(jpeg_delta, 0.99)),
            "max": float(np.max(jpeg_delta)),
            "tiles": len(jpeg_delta),
        },
        "keys": len(keys),
        "small_keys": len(small_keys),
        "tile": TILE,
        "seconds": round(time.time() - t0),
    }
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    print("done", json.dumps(man), flush=True)


if __name__ == "__main__":
    main()
