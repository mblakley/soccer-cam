"""Time the exported gate / small detector on an integrated GPU with DirectML (or any provider).

Reports, per model and batch size, the median ms per call and per tile after ``--warm`` calls, and
the CPU cost of building the five-channel input per tile. Random pixels: cost does not depend on
content for these fixed-shape convolutional graphs.

Usage: python -m training.experiments.tile_gate.xe_bench --onnx gate.onnx --kind gate [--batches 1 8 20 75]
"""

import argparse
import json
import time

import numpy as np
import onnxruntime as ort

from training.experiments.tile_gate.common import MODELS, TILE, five_channels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--kind", choices=tuple(MODELS), required=True)
    ap.add_argument("--provider", default="DmlExecutionProvider")
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 8, 20, 75])
    ap.add_argument("--calls", type=int, default=40)
    ap.add_argument("--warm", type=int, default=10)
    a = ap.parse_args()
    sess = ort.InferenceSession(a.onnx, providers=[a.provider])
    if sess.get_providers()[0] != a.provider:
        raise SystemExit(f"refused: running on {sess.get_providers()}")
    size = MODELS[a.kind]["size"]
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 255, (TILE, TILE, 3), np.uint8)
    g = rng.integers(0, 255, (TILE, TILE), np.uint8)
    t = []
    for _ in range(50):
        t0 = time.perf_counter()
        five_channels(rgb, g, g, size)
        t.append(time.perf_counter() - t0)
    res = {
        "onnx": a.onnx,
        "kind": a.kind,
        "provider": a.provider,
        "prep_ms_per_tile": 1e3 * float(np.median(t)),
        "runs": {},
    }
    out_names = [o.name for o in sess.get_outputs()]
    for b in a.batches:
        x = np.ascontiguousarray(np.stack([five_channels(rgb, g, g, size)] * b))
        times = []
        for i in range(a.warm + a.calls):
            t0 = time.perf_counter()
            sess.run(out_names, {"tiles": x})
            if i >= a.warm:
                times.append(time.perf_counter() - t0)
        ms = 1e3 * float(np.median(times))
        res["runs"][b] = {
            "ms_per_call": ms,
            "ms_per_tile": ms / b,
            "p90_ms_per_call": 1e3 * float(np.quantile(times, 0.9)),
        }
        print(b, res["runs"][b], flush=True)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
