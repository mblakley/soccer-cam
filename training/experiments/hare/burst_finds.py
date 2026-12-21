"""A reference model's finds from short bursts across many games, for extra training positions.

Per game, ``--bursts`` three-frame samples (t-8, t, t+8) are spread through the recording and the
full-field detector is run on them; ``reference_labels.keep`` then keeps the confident finds that
move consistently across the three. One ``hare_reference/1`` file per game; a game already written
is skipped, and a game that cannot be read is reported and left out.

``--games`` is a JSON list of ``{"game_id", "game_dir"}``. ``--holdout`` is required: a held game
is refused, and no find on or beside a held frame is written (a file written earlier is skipped;
``build_clips`` drops its held finds).
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np

from training.data_prep.game_sidecars import held_global_frames
from training.data_prep.holdout_args import add_holdout_args
from training.data_prep.segment_decode import iter_frames_from_clip
from training.experiments.hare import reference_labels
from training.experiments.hare.common import (
    load_hare_holdout,
    near_held,
    refuse_role,
    sha256_bytes,
)
from video_grouper.inference.ball_detector import DetectorConfig, DetectorFrame
from video_grouper.inference.detr_detector import DetrBoxDetector

STEP = 8  # frames between a burst's three samples


def burst_frames(segments, bursts: int) -> dict[str, list[int]]:
    """``{seg: [local frame, ..]}``: burst centres spread over the middle 80 % of the game."""
    total = sum(int(s["frames"]) for s in segments)
    centres = np.linspace(0.1 * total, 0.9 * total, bursts).astype(int)
    out: dict[str, list[int]] = {}
    start = 0
    for s in sorted(segments, key=lambda s: int(s["global_offset"])):
        n = int(s["frames"])
        for c in centres:
            f = int(c) - start
            if STEP <= f < n - STEP:
                out.setdefault(s["seg"], []).extend((f - STEP, f, f + STEP))
        start += n
    return out


def one_game(game, session, a, stage: Path, holdout) -> dict:
    game_dir = Path(game["game_dir"])
    gj_bytes = (game_dir / "game.json").read_bytes()
    gj = json.loads(gj_bytes)
    vrot = int(gj.get("video_rotation", 0) or 0)
    polygon = np.asarray(gj["field_polygon"], np.float32)
    offsets = {s["seg"]: int(s["global_offset"]) for s in gj["segments"]}
    wanted = burst_frames(gj["segments"], a.bursts)
    frames, detector, size = {}, None, None
    for seg, local in wanted.items():
        clip = stage / f"{seg}.mp4"
        shutil.copy2(game_dir / f"{seg}.mp4", clip)
        try:
            ids = {f: offsets[seg] + f for f in local}
            for t, img in iter_frames_from_clip(clip, ids, vrot, hwaccel=True):
                if detector is None:
                    size = (img.shape[1], img.shape[0])
                    detector = DetrBoxDetector(
                        session,
                        DetectorConfig(polygon=polygon, src_w=size[0], src_h=size[1]),
                    )
                found = detector.detect(DetectorFrame(img, 0, 0.0))
                frames[t] = [
                    [c[0] / size[0], c[1] / size[1], float(c[2])] for c in found
                ]
        finally:
            clip.unlink(missing_ok=True)
    if detector is None:
        raise ValueError("no frame could be read")
    detector.close()
    held = held_global_frames(holdout, game["game_id"], gj["segments"])
    found = reference_labels.keep(frames, size, a)
    kept = [f for f in found if not near_held(held, f[0])]
    return {
        "holdout": holdout.record(),
        "schema": "hare_reference/1",
        "game": game["game_id"],
        "game_json_sha256": sha256_bytes(gj_bytes),
        "frames_read": len(frames),
        "finds": kept,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--games", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", required=True)
    ap.add_argument("--bursts", type=int, default=200)
    add_holdout_args(ap)
    a = ap.parse_args(argv)
    holdout = load_hare_holdout(a)
    # the same rule as reference_labels, over one burst at a time
    a.score, a.link_score, a.max_gap, a.max_speed = 0.6, 0.3, STEP, 30
    a.min_speed, a.spacing, a.cap = 1.0, 2 * STEP, 1500
    import onnxruntime as ort  # noqa: PLC0415

    session = ort.InferenceSession(
        a.weights, providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise SystemExit("refused: the detector did not load on CUDA")
    out, stage = Path(a.out), Path(a.stage)
    out.mkdir(parents=True, exist_ok=True)
    stage.mkdir(parents=True, exist_ok=True)
    games = json.loads(Path(a.games).read_bytes())
    for g in games:
        # before any pixels are read
        refuse_role(g["game_id"], "train", holdout.games)
    done = 0
    for g in games:
        path = out / f"{g['game_id']}.reference.json"
        if path.exists():
            done += 1
            continue
        t0 = time.time()
        try:
            doc = one_game(g, session, a, stage, holdout)
        except Exception as exc:  # noqa: BLE001 - one unreadable game must not stop the rest
            print(f"{g['game_id']}: left out ({type(exc).__name__}: {exc})", flush=True)
            continue
        path.write_text(json.dumps(doc))
        done += 1
        print(
            f"{g['game_id']}: {doc['frames_read']} frames, {len(doc['finds'])} kept, "
            f"{time.time() - t0:.0f}s",
            flush=True,
        )
    if not done:
        raise SystemExit("refused: no game produced finds")


if __name__ == "__main__":
    main()
