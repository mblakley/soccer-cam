"""Build the tile dataset: detector B's per-tile rows on sampled frames, plus the tile pixels.

GPU job (CUDA B). For each game in the spec:

- refuse evaluation-only games and games that share a gate venue (``common.NOT_FOR_TRAINING``);
- refuse a game whose ``game.json`` ``video_rotation`` is not 0, and refuse a rotated stream
  (``refuse_rotated`` on the first decoded frame);
- draw ``windows`` start times uniformly in [5 %, 95 %] of the video (seeded by game id + seed),
  seek to each, decode sequentially, and take ``keys_per_window`` sample frames ``key_step`` frames
  apart (each needs its frames k-2 and k+2);
- at each sample frame run B exactly as the product does (``DetrBoxDetector._tile`` /
  ``_run_tile`` / ``decode``) on every tile of the production grid and keep each tile's own rows
  before the cross-tile merge (``tile_rows``), plus the merged rows the product would emit;
- store tile pixels (RGB of k, grey of k-2 and k+2, JPEG q95, zero padded like B) for: every tile of
  a ``val`` game; on a ``train`` game every tile with a row, and each other tile with probability
  ``empty_keep`` (its ``weight`` is 1 / empty_keep).

Output, under ``--out``: ``<game>/samples/<i>.npz`` (``rgb_<t>``, ``m2_<t>``, ``p2_<t>`` JPEG
bytes), ``<game>/rows.jsonl`` (one line per sample), ``<game>/DONE``, and ``manifest.json``.
A game with ``DONE`` is skipped on a re-run; a game without it is rebuilt from scratch.

Usage: python -m training.experiments.tile_gate.build_dataset --spec S.json --model B.onnx --out DIR
"""

import argparse
import json
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import av
import cv2
import numpy as np
import onnxruntime as ort

from training.experiments.tile_gate.common import (
    jpeg,
    refuse_excluded,
    save_npz,
    sha256_file,
    sha256_head_tail,
    sha256_json,
)
from video_grouper.inference.ball_detector import DetectorConfig
from video_grouper.inference.detr_detector import (
    MERGE_RADIUS,
    SCORE_FLOOR,
    TOP_K,
    DetrBoxDetector,
    decode,
    merge,
)
from video_grouper.inference.ort_cuda import create_ort_session
from video_grouper.utils.video_rotation import refuse_rotated


def git_sha() -> str:
    here = Path(__file__).resolve().parent
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(here), "rev-parse", "HEAD"], text=True
        ).strip()
        dirty = subprocess.check_output(
            ["git", "-C", str(here), "status", "--porcelain", "--", "."], text=True
        ).strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown (no git); see code_sha256"


def window_starts(
    game_id: str, seed: int, n: int, n_frames: int, span: int
) -> list[int]:
    rng = np.random.default_rng(int(sha256_json([game_id, seed])[:12], 16))
    lo, hi = int(0.05 * n_frames), int(0.95 * n_frames) - span
    if hi <= lo:
        raise SystemExit(f"refused: video too short ({n_frames} frames)")
    return sorted(int(v) for v in rng.integers(lo, hi, n))


def b_tiles(det: DetrBoxDetector, rgb: np.ndarray) -> list[list[tuple]]:
    """Per tile, B's own rows (source px) before the cross-tile merge; product code path."""
    out = []
    for origin in det.origins:
        blob, th, tw = det._tile(rgb, origin)
        o = det._run_tile(blob)
        out.append(
            [
                (origin[0] + cx, origin[1] + cy, s, d)
                for cx, cy, s, d in decode(o[0], o[1], 560, SCORE_FLOOR)
                if cx < tw and cy < th
            ]
        )
    return out


def build_game(g: dict, spec: dict, session, out: Path, stage: Path | None) -> dict:
    gid = g["game_id"]
    refuse_excluded(gid)
    gj = json.loads(Path(g["game_json"]).read_bytes())
    if gj.get("game_id") not in (None, gid):
        raise SystemExit(f"refused: game.json is for {gj.get('game_id')}, not {gid}")
    if int(gj.get("video_rotation", 0) or 0) != 0:
        raise SystemExit(
            f"refused: {gid} video_rotation={gj.get('video_rotation')} (this builder does not rotate)"
        )
    polygon = np.asarray(gj["field_polygon"], float)
    gdir = out / gid
    if (
        gdir / "DONE"
    ).exists():  # resume only what this same code, spec and model built
        done = json.loads((gdir / "DONE").read_bytes())
        if done.get("build_identity") != spec["_identity"]:
            raise SystemExit(
                f"refused: {gid} was built by different code/spec/model; use a new --out"
            )
        return done
    if gdir.exists():
        shutil.rmtree(gdir)
    (gdir / "samples").mkdir(parents=True)
    role = g["role"]
    assert role in ("train", "val"), role
    kpw, step = int(spec["keys_per_window"]), int(spec["key_step"])
    span = 2 + step * (kpw - 1) + 3
    rng = np.random.default_rng(int(sha256_json([gid, spec["seed"], "empty"])[:12], 16))

    key_pos = {2 + j * step for j in range(kpw)}
    grey_pos = {p + d for p in key_pos for d in (-2, 2)}
    assert not key_pos & grey_pos, "key_step must keep keys and their +-2 frames apart"
    video = g["video"]
    if stage is not None:  # pull-local-process-push: decode a local copy, not the share
        local = stage / f"{gid}{Path(video).suffix}"
        shutil.copy2(video, local)
        if local.stat().st_size != Path(video).stat().st_size:
            raise SystemExit(f"staging {video}: size mismatch")
        video = str(local)
    c = av.open(video)
    st = c.streams.video[0]
    st.thread_type = "AUTO"
    fps = float(st.average_rate)
    n_frames = st.frames or int(float(c.duration / av.time_base) * fps)
    w, h = st.codec_context.width, st.codec_context.height
    cfg = DetectorConfig(polygon=polygon, src_w=w, src_h=h)
    det = DetrBoxDetector(session, cfg)
    if session.get_providers()[0] != spec["_provider"]:
        raise SystemExit(
            f"refused: B is on {session.get_providers()}, asked for {spec['_provider']}"
        )
    x0, y0, x1, y1 = det._read_rect
    starts = window_starts(gid, int(spec["seed"]), int(g["windows"]), n_frames, span)
    rows_f = open(gdir / "rows.jsonl", "w")
    n_samples = n_stored = n_tiles = 0
    first = True
    t0 = time.time()
    for wi, s0 in enumerate(starts):
        c.seek(int(s0 / fps / st.time_base), stream=st, backward=True)
        buf = []
        for fr in c.decode(st):
            if first:
                refuse_rotated(fr, g["video"])
                first = False
            if fr.time is None:
                raise SystemExit(
                    f"{gid}: a frame without a timestamp (cannot keep +-2 spacing)"
                )
            if fr.time < s0 / fps - 0.5 / fps:
                continue
            j = len(buf)  # local position: keys need RGB, keys +-2 need grey only
            if j in key_pos:
                buf.append((fr.pts, fr.to_ndarray(format="bgr24")[y0:y1, x0:x1]))
            elif j in grey_pos:
                buf.append((fr.pts, fr.to_ndarray(format="gray")[y0:y1, x0:x1]))
            else:
                buf.append((fr.pts, None))
            if len(buf) >= span:
                break
        if len(buf) < span:
            raise SystemExit(
                f"window {wi} of {gid}: decoded {len(buf)} of {span} frames"
            )
        for j in range(kpw):
            k = 2 + j * step
            rgb = cv2.cvtColor(buf[k][1], cv2.COLOR_BGR2RGB)
            gm2, gp2 = (
                buf[k - 2][1],
                buf[k + 2][1],
            )  # PyAV 'gray' (swscale), as at inference
            per_tile = b_tiles(det, rgb)
            merged = merge([r for t in per_tile for r in t], MERGE_RADIUS, TOP_K)
            arrays, tiles = {}, []
            for ti, (origin, rows) in enumerate(
                zip(det.origins, per_tile, strict=True)
            ):
                has_row = bool(rows)
                keep = (
                    role == "val" or has_row or rng.random() < float(spec["empty_keep"])
                )
                weight = (
                    1.0
                    if (role == "val" or has_row)
                    else 1.0 / float(spec["empty_keep"])
                )
                if (
                    keep
                ):  # RGB is stored as a BGR JPEG (cv2 order); loaders convert back
                    ox, oy = origin[0] - x0, origin[1] - y0
                    for name, img in (("rgb", rgb), ("m2", gm2), ("p2", gp2)):
                        t = img[oy : oy + 560, ox : ox + 560]
                        if t.shape[0] < 560 or t.shape[1] < 560:
                            t = np.pad(
                                t,
                                [(0, 560 - t.shape[0]), (0, 560 - t.shape[1])]
                                + [(0, 0)] * (t.ndim - 2),
                            )
                        arrays[f"{name}_{ti}"] = jpeg(
                            t if name != "rgb" else cv2.cvtColor(t, cv2.COLOR_RGB2BGR)
                        )
                    n_stored += 1
                tiles.append(
                    {
                        "t": ti,
                        "origin": [int(origin[0]), int(origin[1])],
                        "stored": bool(keep),
                        "weight": weight if keep else 0.0,
                        "th": int(min(560, min(y1, h) - origin[1])),
                        "tw": int(min(560, min(x1, w) - origin[0])),
                        "rows": [[round(float(v), 3) for v in r] for r in rows],
                    }
                )
            n_tiles += len(tiles)
            save_npz(gdir / "samples" / f"{n_samples}.npz", arrays)
            pts = buf[k][0]
            rows_f.write(
                json.dumps(
                    {
                        "i": n_samples,
                        "window": wi,
                        "pts": int(pts),
                        "frame_approx_from_pts_do_not_join": round(
                            float(pts * st.time_base) * fps
                        ),
                        "tiles": tiles,
                        "merged": [[round(float(v), 3) for v in r] for r in merged],
                    }
                )
                + "\n"
            )
            n_samples += 1
        print(
            f"{gid} window {wi + 1}/{len(starts)} samples {n_samples} stored {n_stored}/{n_tiles} {time.time() - t0:.0f}s",
            flush=True,
        )
    rows_f.close()
    c.close()
    det.close()
    vsha = sha256_head_tail(video)
    if video != g["video"]:
        Path(video).unlink()
    info = {
        "game_id": gid,
        "role": role,
        "video": g["video"],
        "video_sha256_head_tail_64MiB": vsha,
        "polygon_sha256": sha256_json(gj["field_polygon"]),
        "src_size": [w, h],
        "fps": fps,
        "n_frames": n_frames,
        "samples": n_samples,
        "tiles": n_tiles,
        "stored_tiles": n_stored,
        "rows_jsonl_sha256": sha256_file(gdir / "rows.jsonl"),
        "seconds": round(time.time() - t0),
        "build_identity": spec["_identity"],
    }
    (gdir / "DONE").write_text(json.dumps(info, indent=1))
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument(
        "--model-sha256",
        required=True,
        help="expected sha256 of --model (refuses on mismatch)",
    )
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--stage",
        default="",
        help="local folder; each video is copied here, decoded, then deleted",
    )
    ap.add_argument(
        "--smoke-provider",
        default="",
        help="smoke test only: run B on this provider instead of CUDA",
    )
    a = ap.parse_args()
    out = Path(a.out).resolve()
    if len(out.parts) < 3:
        raise SystemExit(f"refused: output {out} is too close to a drive root")
    spec = json.loads(Path(a.spec).read_bytes())
    for g in spec["games"]:  # every refusal before any GPU work
        refuse_excluded(g["game_id"])
    msha = sha256_file(a.model)
    if msha != a.model_sha256:
        raise SystemExit(f"refused: model sha256 {msha} != expected {a.model_sha256}")
    out.mkdir(parents=True, exist_ok=True)
    stage = Path(a.stage).resolve() if a.stage else None
    if stage is not None:
        stage.mkdir(parents=True, exist_ok=True)
    provider = a.smoke_provider or "CUDAExecutionProvider"
    spec["_provider"] = provider
    code = {p.name: sha256_file(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    if not a.smoke_provider and git_sha().endswith("-dirty"):
        raise SystemExit(
            "refused: uncommitted changes in the tile_gate code (full builds run committed code)"
        )
    spec["_identity"] = sha256_json(
        [code, {k: v for k, v in spec.items() if k != "_identity"}, msha]
    )
    session = create_ort_session(ort, a.model, providers=[provider])
    manifest = {
        "schema": "tile_gate_dataset/1",
        "smoke": bool(a.smoke_provider),
        "git": git_sha(),
        "code_sha256": code,
        "spec": spec,
        "spec_sha256": sha256_json(spec),
        "model_sha256": msha,
        "b_floor": SCORE_FLOOR,
        "python": sys.version,
        "platform": platform.platform(),
        "onnxruntime": ort.__version__,
        "av": av.__version__,
        "cv2": cv2.__version__,
        "games": {},
    }
    for g in spec["games"]:
        manifest["games"][g["game_id"]] = build_game(g, spec, session, out, stage)
        (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print("done", flush=True)


if __name__ == "__main__":
    main()
