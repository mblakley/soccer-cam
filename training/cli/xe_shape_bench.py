"""Speed-only shape probe for the B detector (rfdetr-small) on DirectML: batch size and input size.

``export``  an rfdetr-small with B's config (1 class) at a given resolution and batch, exported by
            rfdetr's own exporter as B was. Weights are untrained: per-tile time depends on the
            graph, not the weights, so these models are for timing only. The batch-1 @ 512 export
            must time like the real B to count as a stand-in.
``bench``   ms per tile for each model on one execution provider, with real tiles: random crops of a
            local clip resized to the model input. Modes: ``run`` (plain session.run), ``iobind``
            (input copied into a bound device buffer each call, outputs to host) and ``capture``
            (iobind plus DirectML graph capture), each skipped with its error if ORT refuses it.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np


def sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def cmd_export(a) -> None:
    import rfdetr  # noqa: PLC0415

    out = Path(a.output)
    tmp = out.parent / f"_{out.stem}"
    model = rfdetr.RFDETRSmall(
        resolution=a.res, device="cpu", num_classes=1, pretrain_weights=None
    )
    got = Path(
        model.export(output_dir=str(tmp), shape=(a.res, a.res), batch_size=a.batch)
    )
    src = got if got.suffix == ".onnx" else next(tmp.rglob("*.onnx"))
    src.replace(out)
    for p in sorted(tmp.rglob("*"), reverse=True):
        p.unlink() if p.is_file() else p.rmdir()
    tmp.rmdir()
    print(
        json.dumps(
            {"output": str(out), "res": a.res, "batch": a.batch, "sha256": sha256(out)}
        )
    )


def _tiles(video, n, seed=0):
    """``n`` random 512x512 crops from every 4th frame of a local clip (BGR)."""
    import av  # noqa: PLC0415

    from video_grouper.utils.video_rotation import refuse_rotated  # noqa: PLC0415

    rng = np.random.default_rng(seed)
    out = []
    with av.open(video) as c:
        st = c.streams.video[0]
        st.thread_type = "AUTO"
        for i, f in enumerate(c.decode(st)):
            if i == 0:
                refuse_rotated(f, video)
            if i % 4:
                continue
            img = f.to_ndarray(format="bgr24")
            y = int(rng.integers(0, img.shape[0] - 512))
            x = int(rng.integers(0, img.shape[1] - 512))
            out.append(img[y : y + 512, x : x + 512].copy())
            if len(out) >= n:
                return out
    return out


def _blob(tiles, res):
    import cv2  # noqa: PLC0415

    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    x = np.stack(
        [
            cv2.resize(t, (res, res), interpolation=cv2.INTER_LINEAR)[:, :, ::-1]
            for t in tiles
        ]
    ).astype(np.float32)
    x = (x / 255.0 - mean) / std
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


def _stats(ms, batch):
    ms = np.asarray(ms)
    return {
        "calls": len(ms),
        "ms_per_call": round(float(np.median(ms)), 1),
        "ms_per_tile": round(float(np.median(ms)) / batch, 1),
        "p10_per_tile": round(float(np.percentile(ms, 10)) / batch, 1),
        "p90_per_tile": round(float(np.percentile(ms, 90)) / batch, 1),
    }


def _time_mode(path, ep, mode, blobs, warmup):
    import onnxruntime as ort  # noqa: PLC0415

    so = ort.SessionOptions()
    so.log_severity_level = 3
    providers = ["DmlExecutionProvider"] if ep == "dml" else ["CPUExecutionProvider"]
    if mode == "capture":
        providers = [("DmlExecutionProvider", {"enable_graph_capture": "1"})]
        so.add_session_config_entry("ep.dml.enable_graph_capture", "1")
    sess = ort.InferenceSession(str(path), so, providers=providers)
    if ep == "dml" and sess.get_providers()[0] != "DmlExecutionProvider":
        raise RuntimeError(f"DML not active: {sess.get_providers()}")
    name = sess.get_inputs()[0].name
    outs = [o.name for o in sess.get_outputs()]
    ms = []
    if mode == "run":
        for i, x in enumerate(blobs):
            t = time.perf_counter()
            sess.run(None, {name: x})
            if i >= warmup:
                ms.append((time.perf_counter() - t) * 1000)
        return ms
    dev = "dml" if ep == "dml" else "cpu"
    buf = ort.OrtValue.ortvalue_from_numpy(blobs[0], dev, 0)
    io = sess.io_binding()
    io.bind_ortvalue_input(name, buf)
    for o in outs:
        io.bind_output(o, dev if mode == "capture" else "cpu")
    for i, x in enumerate(blobs):
        t = time.perf_counter()
        buf.update_inplace(x)
        sess.run_with_iobinding(io)
        res = io.copy_outputs_to_cpu()
        assert res[0].shape[0] == x.shape[0]
        if i >= warmup:
            ms.append((time.perf_counter() - t) * 1000)
    return ms


def cmd_bench(a) -> None:
    tiles = _tiles(a.video, a.tiles)
    res = {
        "video": a.video,
        "video_sha256": sha256(a.video),
        "ep": a.ep,
        "tiles": len(tiles),
        "results": {},
    }
    for spec in a.models.split(","):
        key, path, r, b = spec.split("=")[0], *spec.split("=")[1].split("@")
        r, b = int(r), int(b)
        n_calls = max(a.min_calls, a.tile_budget // b) + a.warmup
        blobs = [
            _blob([tiles[(k * b + j) % len(tiles)] for j in range(b)], r)
            for k in range(n_calls)
        ]
        row = {"model": path, "sha256": sha256(path), "res": r, "batch": b}
        for mode in a.modes.split(","):
            try:
                row[mode] = _stats(_time_mode(path, a.ep, mode, blobs, a.warmup), b)
            except Exception as e:  # noqa: BLE001 - record what ORT refuses and carry on
                row[mode] = {"error": str(e)[-200:]}
        res["results"][key] = row
        print(json.dumps({key: row}), flush=True)
    Path(a.output).write_text(json.dumps(res, indent=1))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("export")
    q.add_argument("--res", type=int, required=True)
    q.add_argument("--batch", type=int, default=1)
    q.add_argument("--output", required=True)
    q = sub.add_parser("bench")
    q.add_argument("--video", required=True, help="local clip")
    q.add_argument(
        "--models", required=True, help="key=path@res@batch,... (comma separated)"
    )
    q.add_argument("--ep", choices=("dml", "cpu"), default="dml")
    q.add_argument("--modes", default="run,iobind,capture")
    q.add_argument("--tiles", type=int, default=64)
    q.add_argument("--tile-budget", type=int, default=32, help="tiles timed per model")
    q.add_argument("--min-calls", type=int, default=6)
    q.add_argument("--warmup", type=int, default=3)
    q.add_argument("--output", required=True)
    a = p.parse_args()
    {"export": cmd_export, "bench": cmd_bench}[a.cmd](a)


if __name__ == "__main__":
    main()
