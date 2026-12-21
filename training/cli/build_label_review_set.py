"""Build a far-label set from a list of frames of one game, for a person to click the ball by hand.

Every frame becomes a full-frame strip with no hint (the page marks it "no hint" and, with
``review_all``, asks for a verdict on it). The ``--radius`` frames either side of each one are
written as context frames, which is what the page's step keys read (``/static/far_ctx/<set>/``).
Frames are decoded like every other set (training.data_prep.segment_decode: raw segment clips,
game.json segment mapping and rotation), then moved into place once all of them decoded.

    python -m training.cli.build_label_review_set <game_id> <game_dir> <set_name> \\
        --frames 67380 68888 --sets D:/training_data/far_label \\
        --ctx <annotation server>/training/static/far_ctx --scratch G:/pipeline_work/test
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

QUALITY, CONTEXT_QUALITY = 90, 80


def plan_frames(frames, segments, radius: int):
    """``(wanted, where)``: every global frame to decode, and ``frame -> (seg, local frame)`` for
    the labelled ones. A frame outside every segment is an error; a neighbour that is not is dropped."""
    segs = sorted(segments, key=lambda s: int(s["global_offset"]))

    def local(g):
        for s in segs:
            f = g - int(s["global_offset"])
            if 0 <= f < int(s["frames"]):
                return s["seg"], f
        return None

    where = {}
    for t in sorted({int(t) for t in frames}):
        hit = local(t)
        if hit is None:
            raise SystemExit(f"frame {t} is not in any segment of game.json")
        where[t] = hit
    wanted = sorted(
        {
            g
            for t in where
            for g in range(t - radius, t + radius + 1)
            if g >= 0 and local(g) is not None
        }
    )
    return wanted, where


def make_manifest(
    set_name, game_id, game_dir, gj, gj_sha, where, size, criteria, priority
):
    w, h = size
    entries = [
        {
            "frame_idx": t,
            "file": f"f{t:06d}.jpg",
            "seg": seg,
            "f": f,
            "hint_x": None,
            "hint_y": None,
            "seeded": False,
            "band": "any",
            "reason": "review",
            "crop_x0": 0,
            "crop_y0": 0,
            "crop_w": w,
            "crop_h": h,
            "context": [],
        }
        for t, (seg, f) in sorted(where.items())
    ]
    return {
        "set": set_name,
        "game_id": game_id,
        "clip": str(game_dir),
        "game_json_sha256": gj_sha,
        "frame_basis": "game.json segments global_offset + f",
        "src_w": w,
        "src_h": h,
        "crop_w": w,
        "crop_h": h,
        "full_frame": True,
        "view_w": 2048,
        "review_all": True,
        "criteria": criteria,
        "hint_source": "none",
        "polygon": gj["field_polygon"],
        "priority": priority,
        "n_frames": len(entries),
        "frames": entries,
    }


def build(
    game_id,
    game_dir: Path,
    set_name: str,
    frames,
    sets: Path,
    ctx: Path,
    scratch: Path,
    radius: int = 10,
    criteria: str = "Click the game ball. Step with , and . to see it move; the click saves to the "
    "frame you opened. If it is hidden or not on the field, say so.",
    priority: int = 1,
    frame_iter=None,
):
    import cv2  # noqa: PLC0415

    if frame_iter is None:
        from training.data_prep.segment_decode import (  # noqa: PLC0415
            iter_frames_from_segments as frame_iter,
        )

    gj_bytes = (game_dir / "game.json").read_bytes()
    gj = json.loads(gj_bytes)
    if gj.get("exclude"):
        raise SystemExit(f"refused: {game_id} is excluded in game.json")
    wanted, where = plan_frames(frames, gj["segments"], radius)
    final, final_ctx = sets / set_name, ctx / set_name
    if (final / "labels.json").exists():
        raise SystemExit(f"refused: {set_name} already has answers")
    stage = scratch / f"label_review_{set_name}"
    shutil.rmtree(stage, ignore_errors=True)
    (stage / "strips").mkdir(parents=True)
    (stage / "ctx").mkdir()
    size, have = None, []
    try:
        for g, img in frame_iter(
            game_dir,
            gj["segments"],
            wanted,
            int(gj.get("video_rotation", 0) or 0),
            hwaccel=False,
        ):
            if g in where:
                size = (img.shape[1], img.shape[0])
                path, q = stage / "strips" / f"f{g:06d}.jpg", QUALITY
            else:
                path, q = stage / "ctx" / f"g{g:06d}.jpg", CONTEXT_QUALITY
            if not cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, q]):
                raise SystemExit(f"could not write frame {g}")
            have.append(g)
        missing = sorted(set(wanted) - set(have))
        if missing:
            raise SystemExit(f"decode missed {len(missing)} frames: {missing[:10]}")
        manifest = make_manifest(
            set_name,
            game_id,
            game_dir,
            gj,
            hashlib.sha256(gj_bytes).hexdigest(),
            where,
            size,
            criteria,
            priority,
        )
        # all frames decoded: publish. The manifest goes last (it is what lists the set) and the
        # context index last in its folder.
        (final / "strips").mkdir(parents=True, exist_ok=True)
        final_ctx.mkdir(parents=True, exist_ok=True)
        for p in sorted((stage / "strips").iterdir()):
            shutil.copy2(p, final / "strips" / p.name)
        for p in sorted((stage / "ctx").iterdir()):
            shutil.copy2(p, final_ctx / p.name)
        (final_ctx / "index.json").write_text(
            json.dumps(
                {
                    "set": set_name,
                    "radius": radius,
                    "frames": sorted(g for g in have if g not in where),
                }
            )
        )
        (final / "manifest.json").write_text(json.dumps(manifest))
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    n_ctx = len(have) - len(where)
    print(f"{set_name}: {len(where)} frames, {n_ctx} context", flush=True)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("game_id")
    p.add_argument("game_dir", type=Path)
    p.add_argument("set_name")
    p.add_argument("--frames", type=int, nargs="+", required=True)
    p.add_argument("--sets", type=Path, required=True)
    p.add_argument("--ctx", type=Path, required=True)
    p.add_argument("--scratch", type=Path, required=True)
    p.add_argument("--radius", type=int, default=10)
    p.add_argument("--priority", type=int, default=1)
    a = p.parse_args()
    build(
        a.game_id,
        a.game_dir,
        a.set_name,
        a.frames,
        a.sets,
        a.ctx,
        a.scratch,
        a.radius,
        priority=a.priority,
    )


if __name__ == "__main__":
    main()
