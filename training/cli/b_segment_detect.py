"""Run detector B over one half of a game, segment by segment, on game.json's global frame axis.

Production runs number frames on their own combined video, which need not match ``game.json``'s
segments (NY Rush 2025.05.17 and Buffalo Empire 2024.06.15 did not), so their labels cannot be
placed on decoded frames. This runs the product's own B detection
(``video_grouper.pipeline.steps.ball_detect._run_detection_with_session`` with
``BallDetectStepConfig``'s defaults: tiling, thresholds, top-K, box format) on each segment clip of
the half, with the sample phase chosen so the sampled frames are ``global % stride == 0``, and
writes the half in the layout ``training.data_prep.near_mid_dataset`` reads as a half run:

    <out>/<game_id>__h<n>/detections.json     candidates/2, frames keyed by GLOBAL frame
    <out>/<game_id>__h<n>/field_polygon.json  the game.json polygon the detector used
    <out>/<game_id>__h<n>/produced_on.json    game, game.json sha256, segments + sha256s, grid
                                              {g_offset: 0, stride, n_frames, play}, model, timing

Guards: the model file must match ``--model-sha256``; the game must not be rotated (``game.json``
``video_rotation``: the product's decoder refuses a display-rotation tag rather than ignore it, and
this keeps that rule); every segment must decode to exactly ``game.json``'s frame count, or the run
stops (the frame axis is the point of this tool); a half already written is refused. Each finished
segment is kept as ``seg_<name>.json`` so a stopped run resumes where it left off (removed once the
half is written); ``--max-segments`` (timing) writes under ``<out>/_partial``. Segments are
copied to a local work directory before decoding and deleted after.

Differences from a production run: no person or Near evidence passes (no ``people`` boxes), no
motion analysis, and one detector session per half instead of per game.

    python -m training.cli.b_segment_detect --registry F:/training_data/game_registry.json \\
      --game heat__2026.05.28_vs_Fairport_away --half 1 --model B.onnx --model-sha256 <sha> \\
      --stride 16 --out G:/.../bhalves --work G:/.../work [--max-segments 1]
"""

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from training.data_prep.game_sidecars import active_play_ranges


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8 * 1024**2):
            h.update(chunk)
    return h.hexdigest()


def game_home(registry: Path, game_id: str) -> Path:
    entries = json.loads(registry.read_bytes())
    match = [e for e in entries if e.get("game_id") == game_id]
    if len(match) != 1:
        raise SystemExit(f"{game_id}: {len(match)} registry entries")
    p = Path(match[0]["path"])
    return p if p.is_dir() else p.parent


def half_range(meta: dict, half: int) -> tuple[int, int]:
    """Global ``(lo, hi)`` (inclusive) of ``first_half`` / ``second_half`` in ``game_state``."""
    phase = ("first_half", "second_half")[half - 1]
    states = [p for p in meta.get("game_state") or [] if p.get("phase") == phase]
    if len(states) != 1:
        raise SystemExit(f"game.json has {len(states)} {phase} entries, not 1")
    ranges = active_play_ranges(meta["segments"], states)
    if len(ranges) != 1:
        raise SystemExit(f"game.json's {phase} does not resolve to its segments")
    return ranges[0]


def sample_phase(global_offset: int, stride: int) -> int:
    """The local sample phase that puts the samples of a segment at ``global % stride == 0``."""
    return (-global_offset) % stride


def segments_of(meta: dict, lo: int, hi: int) -> list[dict]:
    return [
        s
        for s in sorted(meta["segments"], key=lambda z: int(z["global_offset"]))
        if int(s["global_offset"]) <= hi
        and int(s["global_offset"]) + int(s["frames"]) > lo
    ]


def to_global(frames: dict, global_offset: int, lo: int, hi: int) -> dict[str, list]:
    """Segment-local candidate rows keyed by global frame, kept inside ``[lo, hi]``."""
    out = {}
    for k, rows in frames.items():
        g = int(k) + global_offset
        if lo <= g <= hi:
            out[str(g)] = rows
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--registry", required=True)
    ap.add_argument("--game", required=True)
    ap.add_argument("--half", type=int, choices=(1, 2), required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-sha256", required=True)
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument(
        "--max-segments", type=int, default=0, help="timing runs: stop after N segments"
    )
    a = ap.parse_args(argv)
    for flag in ("out", "work"):
        if str(getattr(a, flag)).upper().startswith("C:"):
            raise SystemExit(f"--{flag} must not be on C:")

    from video_grouper.inference.model_runtime import open_model  # noqa: PLC0415
    from video_grouper.pipeline.steps.ball_detect import (  # noqa: PLC0415
        BallDetectStepConfig,
        _run_detection_with_session,
    )

    model = Path(a.model).resolve()
    if model.name != "B.onnx":
        raise SystemExit(
            "the model file must be named B.onnx (the half-run reader checks it)"
        )
    model_sha = sha256_file(model)
    if model_sha != a.model_sha256:
        raise SystemExit(f"model sha256 {model_sha} is not the pinned {a.model_sha256}")
    home = game_home(Path(a.registry), a.game)
    gj = home / "game.json"
    meta = json.loads(gj.read_bytes())
    if int(meta.get("video_rotation") or 0) != 0:
        raise SystemExit(
            f"{a.game} is rotated ({meta['video_rotation']}): the product decoder refuses it"
        )
    polygon = np.asarray(meta["field_polygon"], dtype=np.float64)
    lo, hi = half_range(meta, a.half)
    segs = segments_of(meta, lo, hi)
    if a.max_segments:
        segs = segs[: a.max_segments]
    # A timing run is never left where the dataset builder looks for complete halves.
    dst = Path(a.out) / ("_partial" if a.max_segments else "") / f"{a.game}__h{a.half}"
    if (dst / "produced_on.json").exists():
        raise SystemExit(f"{dst} already holds a written half")
    dst.mkdir(parents=True, exist_ok=True)
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    use_gpu = a.device.startswith(("cuda", "gpu"))
    session = open_model(model, use_gpu)
    model_info = {"source": "path", "path": str(model), "sha256": model_sha}

    frames: dict[str, list] = {}
    seg_receipts, fps, size = [], None, None
    started = time.monotonic()
    print(
        f"{a.game} h{a.half}: frames {lo}-{hi}, {len(segs)} segments, stride {a.stride}",
        flush=True,
    )
    resume_key = {"model_sha256": model_sha, "stride": a.stride, "play": [lo, hi]}
    for s in segs:
        off, n = int(s["global_offset"]), int(s["frames"])
        raw = home / f"{s['seg']}.mp4"
        t0 = time.monotonic()
        done = dst / f"seg_{s['seg']}.json"
        if done.exists():
            seg = json.loads(done.read_bytes())
            if seg["key"] == resume_key and seg["receipt"]["global_offset"] == off:
                frames.update(seg["frames"])
                fps = fps or seg["fps"]
                if size not in (None, tuple(seg["size"])):
                    raise SystemExit(
                        f"{s['seg']}: frame size differs from earlier segments"
                    )
                size = tuple(seg["size"])
                seg_receipts.append(seg["receipt"])
                print(f"  {s['seg']}: reused its finished detections", flush=True)
                continue
        with tempfile.TemporaryDirectory(prefix="bseg-", dir=work) as tmp:
            clip = Path(tmp) / raw.name
            shutil.copy2(raw, clip)
            digest = sha256_file(clip)
            if clip.stat().st_size != raw.stat().st_size:
                raise OSError(f"incomplete copy of {raw}")
            cfg = BallDetectStepConfig(
                model_path=str(model),
                device=a.device,
                detect_frame_interval=a.stride,
                detect_frame_phase=sample_phase(off, a.stride),
            )
            out_json = Path(tmp) / "detections.json"
            _run_detection_with_session(
                str(clip),
                str(out_json),
                session,
                polygon,
                cfg,
                dict(model_info),
                use_gpu,
            )
            art = json.loads(out_json.read_bytes())
        if int(art["n_frames"]) != n:
            raise SystemExit(
                f"{s['seg']}: decoded {art['n_frames']} frames, game.json says {n}: frame axis off"
            )
        bad = [k for k in art["frames"] if (int(k) + off) % a.stride]
        if bad:
            raise SystemExit(f"{s['seg']}: samples off the global grid, e.g. {bad[:3]}")
        if size not in (None, (art["src_w"], art["src_h"])):
            raise SystemExit(f"{s['seg']}: frame size differs from earlier segments")
        size = (art["src_w"], art["src_h"])
        fps = fps or art["fps"]
        here = to_global(art["frames"], off, lo, hi)
        receipt = {"seg": s["seg"], "global_offset": off, "frames": n, "sha256": digest}
        tmp_done = done.with_suffix(".tmp")
        tmp_done.write_text(
            json.dumps(
                {
                    "key": resume_key,
                    "receipt": receipt,
                    "fps": fps,
                    "size": size,
                    "frames": here,
                }
            )
        )
        tmp_done.replace(done)
        frames.update(here)
        seg_receipts.append(receipt)
        print(
            f"  {s['seg']}: {len(art['frames'])} samples in {time.monotonic() - t0:.0f} s",
            flush=True,
        )
    total = sum(int(s["frames"]) for s in meta["segments"])
    detections = {
        "schema": "candidates/2",
        "stride": a.stride,
        "src_w": size[0],
        "src_h": size[1],
        "fps": fps,
        "n_frames": total,
        "frames": dict(sorted(frames.items(), key=lambda kv: int(kv[0]))),
        "model": model_info,
    }
    produced = {
        "game": a.game,
        "game_json_sha256": sha256_file(gj),
        "video_rotation": 0,
        "segments": seg_receipts,
        "grid": {
            "rule": f"global frames with index % {a.stride} == 0, game.json's axis",
            "stride": a.stride,
            "g_offset": 0,
            "n_frames": total,
            "play": [lo, hi],
        },
        "model_sha256": model_sha,
        "detector_config": "BallDetectStepConfig defaults (production)",
        "device": a.device,
        "seconds": round(time.monotonic() - started, 1),
        "partial": bool(a.max_segments),
    }
    for name, value in (
        ("field_polygon.json", {"polygon": polygon.tolist()}),
        ("detections.json", detections),
        ("produced_on.json", produced),
    ):
        tmp = dst / (name + ".tmp")
        tmp.write_text(json.dumps(value))
        tmp.replace(dst / name)
    for s in segs:
        (dst / f"seg_{s['seg']}.json").unlink(missing_ok=True)
    print(
        f"done: {len(frames)} samples in {produced['seconds']} s -> {dst}", flush=True
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
