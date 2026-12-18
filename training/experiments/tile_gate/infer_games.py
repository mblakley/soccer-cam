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
    sha256_file,
    sha256_head_tail,
)
from video_grouper.inference.ball_detector import DetectorConfig
from video_grouper.inference.detr_detector import (
    MERGE_RADIUS,
    TOP_K,
    DetrBoxDetector,
    merge,
)
from video_grouper.inference.ort_cuda import create_ort_session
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
    for k in ("video", "game-json", "detections", "gate", "small", "b-model", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument(
        "--small-keys",
        default="even",
        help="'even' (every other detections key), 'all', or 'none'",
    )
    ap.add_argument("--check", type=int, default=12)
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
    w, h = det_doc["src_w"], det_doc["src_h"]
    polygon = np.asarray(gj["field_polygon"], float)
    tiles = band_tiles(polygon, w, h)
    small_keys = set(
        keys[0::2] if a.small_keys == "even" else keys if a.small_keys == "all" else []
    )
    prov = ["CUDAExecutionProvider"]
    gate = create_ort_session(ort, a.gate, providers=prov)
    small = create_ort_session(ort, a.small, providers=prov) if small_keys else None
    bsess = create_ort_session(ort, a.b_model, providers=prov)
    for s in (gate, small, bsess):
        if s is not None and s.get_providers()[0] != "CUDAExecutionProvider":
            raise SystemExit(f"refused: not on CUDA ({s.get_providers()})")
    det = DetrBoxDetector(bsess, DetectorConfig(polygon=polygon, src_w=w, src_h=h))
    if [tuple(o) for o in det.origins] != [tuple(o) for o in tiles]:
        raise SystemExit("tile grid differs from the product's")
    x0, y0, x1, y1 = det._read_rect
    need = {}
    for k in keys:
        for d in (-2, 0, 2):
            need[k + d] = need.get(k + d, 0) + 1
    scores = np.full((len(keys), len(tiles)), np.nan, np.float32)
    kidx = {k: i for i, k in enumerate(keys)}
    srows = {}
    bands = {}
    checked = []
    c = av.open(a.video)
    st = c.streams.video[0]
    st.thread_type = "AUTO"
    if (st.codec_context.width, st.codec_context.height) != (w, h):
        raise SystemExit("video size differs from detections.json")
    t0 = time.time()
    pending = list(keys)
    pi = 0
    for idx, fr in enumerate(c.decode(st)):
        if idx == 0:
            refuse_rotated(fr, a.video)
        if idx in need:
            bands[idx] = fr.to_ndarray(format="bgr24")[y0:y1, x0:x1]
        while pi < len(pending) and idx >= pending[pi] + 2:
            k = pending[pi]
            pi += 1
            if any(j not in bands for j in (k - 2, k, k + 2)):
                raise SystemExit(f"key {k}: frames missing (decode ended early?)")
            rgb = cv2.cvtColor(bands[k], cv2.COLOR_BGR2RGB)
            m2 = cv2.cvtColor(bands[k - 2], cv2.COLOR_BGR2GRAY)
            p2 = cv2.cvtColor(bands[k + 2], cv2.COLOR_BGR2GRAY)
            if len(checked) < a.check:
                mine = merge(
                    [r for t in b_tiles(det, rgb) for r in t], MERGE_RADIUS, TOP_K
                )
                theirs = [r for r in raw[str(k)] if r[4] == 0]
                checked.append(rows_match(mine, theirs))
                if len(checked) == a.check:
                    print(
                        "B parity per key", [round(v, 2) for v in checked], flush=True
                    )
                    if np.mean(checked) < 0.9:
                        print(
                            "B rows do not match detections.json: frame index or tile cut differs",
                            flush=True,
                        )
                        raise SystemExit(4)
            xg, _ = batch_inputs(rgb, m2, p2, tiles, (x0, y0), GATE_SIZE)
            sc = np.concatenate(
                [
                    gate.run(["tile_score"], {"tiles": xg[i : i + a.chunk]})[0]
                    for i in range(0, len(xg), a.chunk)
                ]
            )
            scores[kidx[k]] = sc
            if k in small_keys:
                xs, hw = batch_inputs(rgb, m2, p2, tiles, (x0, y0), SMALL_SIZE)
                rows = []
                for i in range(0, len(xs), a.chunk // 4):
                    hm, sz, of = small.run(
                        ["heat", "size", "offset"], {"tiles": xs[i : i + a.chunk // 4]}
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
            for d in (-2, 0, 2):
                need[k + d] -= 1
                if need[k + d] == 0:
                    bands.pop(k + d, None)
            if pi % 500 == 0:
                print(
                    f"key {pi}/{len(keys)} frame {idx} {time.time() - t0:.0f}s",
                    flush=True,
                )
        if pi >= len(pending):
            break
    c.close()
    if pi < len(pending) or np.isnan(scores).any():
        raise SystemExit(f"only {pi} of {len(pending)} keys done")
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
        "small_onnx_sha256": sha256_file(a.small),
        "b_model_sha256": sha256_file(a.b_model),
        "b_parity": checked,
        "keys": len(keys),
        "small_keys": len(small_keys),
        "tile": TILE,
        "seconds": round(time.time() - t0),
    }
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    print("done", json.dumps(man), flush=True)


if __name__ == "__main__":
    main()
