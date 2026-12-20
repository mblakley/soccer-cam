"""When the hare misses a labelled ball, does the tortoise (the slow full-field detector) find it?

Runs the box-query detector over the whole field on every labelled frame of the dataset's test
games, then joins that with each hare run's result on the same labels. "Found" means within
``--hit`` px of the human label: top-1 and any of the detector's candidates are both reported.
The detector's rows are saved, so the join can be repeated without decoding again.
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from training.data_prep.segment_decode import iter_frames_from_clip
from training.experiments.hare.common import decode_top, sha256_bytes
from training.experiments.hare.train import Crops, load_items
from video_grouper.inference.ball_detector import DetectorConfig, DetectorFrame
from video_grouper.inference.detr_detector import DetrBoxDetector


def detect_labels(root, items, spec_path, weights, stage, cache):
    import onnxruntime as ort  # noqa: PLC0415

    session = ort.InferenceSession(
        str(weights), providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise SystemExit("refused: the detector did not load on CUDA")
    games = {g["game_id"]: g for g in json.loads(spec_path.read_bytes())["games"]}
    rows = json.loads(cache.read_bytes()) if cache.exists() else {}
    for gid in sorted({it["game"] for it in items}):
        game_dir = Path(games[gid]["game_dir"])
        gj = json.loads((game_dir / "game.json").read_bytes())
        vrot = int(gj.get("video_rotation", 0) or 0)
        polygon = np.asarray(gj["field_polygon"], np.float32)
        detector = None
        for seg in sorted({it["seg"] for it in items if it["game"] == gid}):
            wanted = {
                it["f"]: it["f"]
                for it in items
                if it["game"] == gid and it["seg"] == seg and "ball_store" in it
                if it["ball_store"] is not None and f"{gid}|{seg}|{it['f']}" not in rows
            }
            if not wanted:
                continue
            clip, t0 = game_dir / f"{seg}.mp4", time.time()
            local = stage / clip.name
            shutil.copy2(clip, local)
            try:
                for f, img in iter_frames_from_clip(local, wanted, vrot, hwaccel=True):
                    if detector is None:
                        h, w = img.shape[:2]
                        detector = DetrBoxDetector(
                            session, DetectorConfig(polygon=polygon, src_w=w, src_h=h)
                        )
                    found = detector.detect(DetectorFrame(img, 0, 0.0))
                    rows[f"{gid}|{seg}|{f}"] = [[float(v) for v in c] for c in found]
            finally:
                local.unlink(missing_ok=True)
            cache.write_text(json.dumps(rows))
            done = sum(f"{gid}|{seg}|{f}" in rows for f in wanted)
            if done != len(wanted):
                raise SystemExit(f"{seg}: {done} of {len(wanted)} labelled frames read")
            print(f"{gid} {seg}: {done} frames, {time.time() - t0:.0f}s", flush=True)
    return rows


def hare_errors(root, run, items):
    import onnxruntime as ort  # noqa: PLC0415

    spec = json.loads((run / "manifest.json").read_bytes())["input"]
    session = ort.InferenceSession(
        str(run / "hare.onnx"), providers=["CPUExecutionProvider"]
    )
    errors = []
    loader = torch.utils.data.DataLoader(Crops(root, items, spec, False, 1234), 16)
    for x, *_, bc in loader:
        heat, offset, _ = session.run(
            ["heat", "offset", "ball_present"], {"crops": x.numpy()}
        )
        for k, ball in enumerate(bc.numpy()):
            px, py, _score = decode_top(heat[k, 0], offset[k])
            errors.append(float(np.hypot(px - ball[0], py - ball[1])))
    return errors


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--runs", required=True, nargs="+")
    ap.add_argument("--stage", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hit", type=float, default=15.0)
    a = ap.parse_args(argv)
    root, out, stage = Path(a.data), Path(a.out), Path(a.stage)
    out.mkdir(parents=True, exist_ok=True)
    stage.mkdir(parents=True, exist_ok=True)
    _, items = load_items(root, "test")
    rows = detect_labels(
        root, items, Path(a.spec), Path(a.weights), stage, out / "tortoise_rows.json"
    )
    result = {
        "weights_sha256": sha256_bytes(Path(a.weights).read_bytes()),
        "hit_px": a.hit,
    }
    for run in map(Path, a.runs):
        if not (run / "scores_test.json").exists():
            print(f"{run.name}: not finished, skipped", flush=True)
            continue
        table = {}
        for it, err in zip(items, hare_errors(root, run, items), strict=True):
            if it.get("ball_store") is None:
                continue
            x, y = (w + b for w, b in zip(it["window"], it["ball_store"], strict=True))
            cands = rows[f"{it['game']}|{it['seg']}|{it['f']}"]
            near = [np.hypot(c[0] - x, c[1] - y) <= a.hit for c in cands]
            best = max(range(len(cands)), key=lambda k: cands[k][2], default=None)
            c = table.setdefault(it["game"], np.zeros((2, 3), int))
            row = 0 if err <= a.hit else 1
            c[row] += [1, best is not None and bool(near[best]), any(near)]
        result[run.name] = {}
        for gid, c in table.items():
            n = int(c[:, 0].sum())
            entry = {
                "labels": n,
                "hare_hit": int(c[0, 0]),
                "tortoise_top1": int(c[:, 1].sum()),
                "tortoise_any": int(c[:, 2].sum()),
                "hare_missed": int(c[1, 0]),
                "tortoise_top1_on_hare_miss": int(c[1, 1]),
                "tortoise_any_on_hare_miss": int(c[1, 2]),
            }
            result[run.name][gid] = entry
            print(run.name, gid, entry, flush=True)
    (out / "tortoise.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
