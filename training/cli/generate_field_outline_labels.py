"""Build the field-outline training set from human-set field polygons.

The canonical per-game field polygon lives in each game's ``game.json``
(``field_polygon``, 10 points in display space: 0-4 near sideline left->right,
5-9 far boundary right->left). This tool takes ONLY the polygons a person set
or confirmed (``field_polygon_source`` in :data:`HUMAN_LABEL_SOURCES`), samples
frames across each game's footage, and writes one JSON label per frame plus a
stored JPEG. The camera is fixed for a game, so the game's polygon labels every
frame of it.

Per-point score targets are visibility, not a model's confidence: ``1.0`` for a
point inside the frame and ``0.0`` for one the person placed outside it.

Frames where the camera is not in the game's labelled pose (setup,
teardown, re-aimed) are dropped by an image-similarity check (no model).

Excluded: games the registry excludes, raw ``camera__`` captures, rendered
(``processed``) videos, games whose polygon is marked excluded, and anything
that is not exactly 10 points.

Usage::

    # List what would be used (no frames written)
    python -m training.cli.generate_field_outline_labels \\
        --output-root F:/training_data/field_outline_human --dry-run

    # Build the set (+ one overlay PNG per game for visual QA)
    python -m training.cli.generate_field_outline_labels \\
        --output-root F:/training_data/field_outline_human \\
        --frames-per-game 30 --render-overlays
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import math
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from training.data_prep import game_use
from training.field_outline import (
    HUMAN_LABEL_SOURCES,
    LABEL_SCHEMA_VERSION,
    NO_FIELD_LABEL_SOURCE,
    NUM_KEYPOINTS,
)

logger = logging.getLogger(__name__)

DEFAULT_REGISTRY = Path("F:/training_data/game_registry.json")

# Frames are stored downscaled to this max width (aspect preserved). 1920 is
# ~2.5x the 768px training width — enough headroom for crop/zoom augmentation.
STORE_MAX_WIDTH = 1920
JPEG_QUALITY = 90

_VIDEO_EXTS = (".mp4", ".mov", ".mkv")

# A frame is kept only when the camera is in the game's labelled pose:
# structural similarity to the game's medoid frame (the frame most similar to
# all the others) of at least this. Setup/teardown frames (camera in hand,
# indoors, aimed elsewhere) score <= ~0.55; same-pose frames ~0.8-0.95.
POSE_MIN_SIMILARITY = 0.6


@dataclass
class HumanGame:
    game_id: str
    team: str
    venue: str
    video_dir: Path
    polygon: list[list[float]]  # 10 points, source pixels, display space
    label_source: str
    rotate_180: bool
    segments: list[dict]
    camera: str


def venue_key(game_id: str) -> str:
    """Placement key from a ``{team}__{date}_...`` game id.

    Home games share the team's home field, so they all map to ``home``.
    Other games map to the opponent/tournament text (the venue changes with
    it); same-field merges across different keys happen later by polygon IoU.
    """
    rest = game_id.split("__", 1)[-1]
    parts = rest.split("_", 1)
    tail = parts[1] if len(parts) > 1 else rest
    tail = tail.lower()
    # Recording-time and game-number suffixes name the same field.
    tail = re.sub(r"(_\d{1,2}\.\d{2}|_g\d+)$", "", tail)
    if tail.endswith("_home") or "_home_" in tail:
        return "home"
    return tail


def _camera_of(fmt: str | None, width: int | None) -> str:
    if width and width >= 7000:
        return "reolink"
    if fmt and "reolink" in fmt:
        return "reolink"
    if fmt and ("dahua" in fmt or "dav" in fmt):
        return "dahua"
    return "other"


def _exclusion(reg: dict, gj: dict) -> str | None:
    """Reason this game is not used, or ``None`` if it is."""
    if why := game_use.refusal(reg["game_id"], "train"):
        return why
    if reg["game_id"].startswith("camera__"):
        return "raw camera capture"
    if reg.get("exclude"):
        return "registry exclude"
    if reg.get("video_format") == "processed":
        return "rendered video"
    if str(gj.get("field_polygon_note", "")).lower().startswith("exclud"):
        return "polygon excluded"
    src = gj.get("field_polygon_source")
    if src not in HUMAN_LABEL_SOURCES:
        return f"not human-set ({src})"
    poly = gj.get("field_polygon") or []
    if len(poly) != NUM_KEYPOINTS:
        return f"{len(poly)}-point polygon"
    return None


def discover_human_games(registry: Path) -> tuple[list[HumanGame], list[tuple]]:
    """Return (usable games, [(game_id, reason)] for the rest)."""
    games: list[HumanGame] = []
    skipped: list[tuple] = []
    for reg in json.loads(registry.read_text(encoding="utf-8")):
        p = reg.get("path")
        if not p:
            skipped.append((reg["game_id"], "no path"))
            continue
        vd = Path(p)
        if vd.is_file():
            vd = vd.parent
        gjp = vd / "game.json"
        if not gjp.exists():
            skipped.append((reg["game_id"], "no game.json"))
            continue
        gj = json.loads(gjp.read_text(encoding="utf-8"))
        why = _exclusion(reg, gj)
        if why:
            skipped.append((reg["game_id"], why))
            continue
        segs = gj.get("segments") or []
        width = segs[len(segs) // 2].get("w") if segs else None
        games.append(
            HumanGame(
                game_id=reg["game_id"],
                team=reg.get("team") or reg["game_id"].split("__", 1)[0],
                venue=venue_key(reg["game_id"]),
                video_dir=vd,
                polygon=[[float(x), float(y)] for x, y in gj["field_polygon"]],
                label_source=gj["field_polygon_source"],
                rotate_180=gj.get("video_rotation") in (180, -180),
                segments=segs,
                camera=_camera_of(reg.get("video_format"), width),
            )
        )
    return games, skipped


def _segment_videos(game: HumanGame) -> list[Path]:
    """The game's footage files, in segment order."""
    out: list[Path] = []
    for s in game.segments:
        name = s.get("seg")
        if not name:
            continue
        for cand in (name + ".mp4", name + ".MP4"):
            if (game.video_dir / cand).exists():
                out.append(game.video_dir / cand)
                break
        else:
            hits = sorted(
                h
                for h in game.video_dir.glob(glob.escape(name) + "*")
                if h.suffix.lower() in _VIDEO_EXTS
            )
            if hits:
                out.append(hits[0])
    if not out:
        fallback = editor_fallback_footage(game.video_dir)
        if fallback is not None:
            out.append(fallback)
    return out


def editor_fallback_footage(video_dir: Path) -> Path | None:
    """The file the field editor shows when no segment file matches.

    Mirrors ``training.field_edit_v2._any_footage`` exactly (same glob, same
    order, same name filter), so frames come from the footage the person set
    the polygon on — a tournament folder can hold games on different fields.
    """
    import glob
    import os

    for cand in glob.glob(os.path.join(str(video_dir), "**", "*.mp4"), recursive=True):
        b = os.path.basename(cand).lower()
        if any(k in b for k in ("[f]", "_ch", "recm09", "raw", "combined")):
            return Path(cand)
    return None


def sample_frames(videos: list[Path], n_frames: int):
    """Yield ``(frame_bgr, video_name, t_sec)``, ~evenly spread over the videos."""
    import av  # local import keeps the module importable without PyAV

    if not videos:
        return
    game_use.require(list(videos), "train")
    per_video = max(1, math.ceil(n_frames / len(videos)))
    step = max(1, len(videos) // n_frames) if len(videos) > n_frames else 1
    emitted = 0
    for v in videos[::step]:
        if emitted >= n_frames:
            break
        try:
            container = av.open(str(v))
        except Exception as e:
            logger.warning("Cannot open %s: %s", v, e)
            continue
        try:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            if stream.duration is not None and stream.time_base is not None:
                duration = float(stream.duration * stream.time_base)
            elif container.duration is not None:
                duration = container.duration / av.time_base
            else:
                duration = 0.0
            fracs = [(i + 0.5) / per_video for i in range(per_video)]
            for f in fracs:
                if emitted >= n_frames:
                    break
                t_sec = duration * f
                try:
                    offset = int(t_sec / stream.time_base) if stream.time_base else 0
                    container.seek(offset, stream=stream, backward=True)
                    frame = next(container.decode(stream), None)
                except Exception as e:  # corrupt packet at this offset
                    logger.debug("Seek/decode failed at %.0fs in %s: %s", t_sec, v, e)
                    continue
                if frame is None:
                    continue
                emitted += 1
                yield frame.to_ndarray(format="bgr24"), v.name, t_sec
        finally:
            container.close()


def _store_frame(frame_bgr: np.ndarray, out_path: Path) -> tuple[int, int]:
    """Write a downscaled JPEG; return ``(stored_w, stored_h)``."""
    h, w = frame_bgr.shape[:2]
    if w > STORE_MAX_WIDTH:
        scale = STORE_MAX_WIDTH / w
        out = cv2.resize(frame_bgr, (STORE_MAX_WIDTH, round(h * scale)))
    else:
        out = frame_bgr
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), out, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return out.shape[1], out.shape[0]


def polygon_label(
    polygon: list[list[float]], width: int, height: int
) -> tuple[list[list[float]], list[float]]:
    """Normalize a source-pixel polygon; score = 1 inside the frame, else 0."""
    kpts, scores = [], []
    for x, y in polygon:
        nx, ny = x / width, y / height
        kpts.append([nx, ny])
        scores.append(1.0 if (0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0) else 0.0)
    return kpts, scores


def draw_overlay(frame_bgr: np.ndarray, kpts_norm: list[list[float]]) -> np.ndarray:
    img = frame_bgr.copy()
    h, w = img.shape[:2]
    pts = (np.array(kpts_norm) * [w, h]).astype(np.int32)
    cv2.polylines(img, [pts[:5]], False, (255, 128, 0), max(2, w // 600))
    cv2.polylines(img, [pts[5:]], False, (0, 215, 255), max(2, w // 600))
    for i, (px, py) in enumerate(pts):
        cv2.circle(img, (int(px), int(py)), max(4, w // 300), (0, 0, 255), -1)
        cv2.putText(
            img,
            str(i),
            (int(px) + 6, int(py) - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.6, w / 2000),
            (255, 255, 255),
            2,
        )
    return img


def _pose_feature(jpg: Path) -> np.ndarray:
    """Blurred gradient magnitude of a small grayscale copy, z-normalized."""
    g = cv2.cvtColor(cv2.imread(str(jpg)), cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (320, 160), interpolation=cv2.INTER_AREA).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
    m = cv2.GaussianBlur(np.hypot(gx, gy), (0, 0), 2.0)
    return ((m - m.mean()) / (m.std() + 1e-6)).ravel()


def pose_similarities(features: np.ndarray) -> np.ndarray:
    """Similarity of each frame to the medoid frame (rows = frames)."""
    sim = features @ features.T / features.shape[1]
    medoid = int(np.argmax(np.median(sim, axis=1)))
    return sim[medoid]


def drop_off_pose_frames(labels_dir: Path, frames_dir: Path) -> list[dict]:
    """Delete frames (and labels) not in the game's labelled camera pose."""
    jpgs = sorted(frames_dir.glob("*.jpg"))
    if len(jpgs) < 3:
        return []
    sims = pose_similarities(np.stack([_pose_feature(j) for j in jpgs]))
    dropped = []
    for jpg, sim in zip(jpgs, sims, strict=False):
        if sim < POSE_MIN_SIMILARITY:
            jpg.unlink()
            (labels_dir / f"{jpg.stem}.json").unlink(missing_ok=True)
            dropped.append({"frame": jpg.stem, "similarity": round(float(sim), 3)})
    return dropped


def _sample_stem(vname: str, t_sec: float, frames_dir: Path) -> str:
    """Name a sampled frame by video and second, unique within this build.

    Two samples of a short clip can fall in the same second; the later one
    gets a suffix instead of overwriting the earlier pair.
    """
    stem = f"{Path(vname).stem}_t{int(t_sec):06d}"
    k = 1
    unique = stem
    while (frames_dir / f"{unique}.jpg").exists():
        unique = f"{stem}_{k}"
        k += 1
    return unique


def _fresh_dirs(*dirs: Path) -> None:
    """Empty a game's output dirs so a rebuild never mixes in an older run's pairs."""
    for d in dirs:
        if d.exists():
            shutil.rmtree(d)


def process_game(game: HumanGame, args) -> dict:
    labels_dir = args.output_root / "labels" / game.game_id
    frames_dir = args.output_root / "frames" / game.game_id
    _fresh_dirs(labels_dir, frames_dir)
    videos = _segment_videos(game)
    if not videos:
        return {"game_id": game.game_id, "written": 0, "error": "no footage"}
    seg_w = game.segments[len(game.segments) // 2].get("w") if game.segments else None
    seg_h = game.segments[len(game.segments) // 2].get("h") if game.segments else None
    written = 0
    n_total = args.frames_per_game
    overlay_at = {0, n_total // 2, n_total - 1}  # first / middle / last frame
    for i, (frame_bgr, vname, t_sec) in enumerate(
        sample_frames(videos, args.frames_per_game)
    ):
        if game.rotate_180:
            frame_bgr = cv2.rotate(frame_bgr, cv2.ROTATE_180)
        h, w = frame_bgr.shape[:2]
        if seg_w and seg_h and (w, h) != (seg_w, seg_h):
            # The polygon was placed on a seg_w x seg_h frame; a different size
            # means it would be mis-scaled. Refuse rather than guess.
            return {
                "game_id": game.game_id,
                "written": written,
                "error": f"frame {w}x{h} != polygon space {seg_w}x{seg_h}",
            }
        kpts, scores = polygon_label(game.polygon, w, h)
        stem = _sample_stem(vname, t_sec, frames_dir)
        stored_w, stored_h = _store_frame(frame_bgr, frames_dir / f"{stem}.jpg")
        label = {
            "schema_version": LABEL_SCHEMA_VERSION,
            "game_id": game.game_id,
            "team": game.team,
            "venue": game.venue,
            "camera": game.camera,
            "source_video": vname,
            "timestamp_sec": round(t_sec, 2),
            "orig_w": w,
            "orig_h": h,
            "stored_w": stored_w,
            "stored_h": stored_h,
            "keypoints_norm": kpts,
            "scores": scores,
            "mean_score": round(sum(scores) / len(scores), 4),
            "gate_pass": True,
            "label_source": game.label_source,
            "created_at": time.time(),
        }
        labels_dir.mkdir(parents=True, exist_ok=True)
        (labels_dir / f"{stem}.json").write_text(json.dumps(label), encoding="utf-8")
        written += 1
        if args.render_overlays and (i in overlay_at or written == 1):
            ov = args.output_root / "overlays" / f"{game.game_id}__{stem}.jpg"
            ov.parent.mkdir(parents=True, exist_ok=True)
            img = draw_overlay(frame_bgr, kpts)
            scale = min(1.0, 1600 / img.shape[1])
            img = cv2.resize(img, None, fx=scale, fy=scale)
            cv2.imwrite(str(ov), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    dropped = drop_off_pose_frames(labels_dir, frames_dir)
    return {
        "game_id": game.game_id,
        "written": written - len(dropped),
        "dropped_off_pose": dropped,
    }


def process_negative(reg: dict, args) -> dict:
    """Write all-zero "no field" labels for a recording with no pitch in view."""
    game_use.require(reg["game_id"], "train")
    gid = reg["game_id"]
    vd = Path(reg["path"])
    if vd.is_file():  # one reviewed recording: never its neighbours
        videos = [vd]
    else:
        videos = sorted(p for p in vd.glob("*") if p.suffix.lower() in _VIDEO_EXTS)
    labels_dir = args.output_root / "labels" / gid
    frames_dir = args.output_root / "frames" / gid
    _fresh_dirs(labels_dir, frames_dir)
    written = 0
    for frame_bgr, vname, t_sec in sample_frames(videos, args.negative_frames):
        h, w = frame_bgr.shape[:2]
        stem = _sample_stem(vname, t_sec, frames_dir)
        stored_w, stored_h = _store_frame(frame_bgr, frames_dir / f"{stem}.jpg")
        label = {
            "schema_version": LABEL_SCHEMA_VERSION,
            "game_id": gid,
            "team": "none",
            "venue": venue_key(gid),
            "camera": _camera_of(reg.get("video_format"), w),
            "source_video": vname,
            "timestamp_sec": round(t_sec, 2),
            "orig_w": w,
            "orig_h": h,
            "stored_w": stored_w,
            "stored_h": stored_h,
            "keypoints_norm": [[0.0, 0.0]] * NUM_KEYPOINTS,
            "scores": [0.0] * NUM_KEYPOINTS,
            "mean_score": 0.0,
            "gate_pass": False,
            "label_source": NO_FIELD_LABEL_SOURCE,
            "created_at": time.time(),
        }
        labels_dir.mkdir(parents=True, exist_ok=True)
        (labels_dir / f"{stem}.json").write_text(json.dumps(label), encoding="utf-8")
        written += 1
    return {"game_id": gid, "written": written, "negative": True}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build field-outline labels from human-set game.json polygons"
    )
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--frames-per-game", type=int, default=30)
    parser.add_argument("--render-overlays", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--only", nargs="+", default=None, help="game ids to build")
    parser.add_argument(
        "--negative-games",
        nargs="*",
        default=[],
        help="registry ids of recordings with no pitch in view (reviewed by a person)",
    )
    parser.add_argument("--negative-frames", type=int, default=12)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    games, skipped = discover_human_games(args.registry)
    if args.only:
        unknown = set(args.only) - {g.game_id for g in games}
        if unknown:
            raise SystemExit(f"--only: not a usable human-set game: {sorted(unknown)}")
        games = [g for g in games if g.game_id in set(args.only)]
    for gid, why in skipped:
        logger.info("skip %-55s %s", gid, why)
    for g in games:
        logger.info(
            "use  %-55s %-16s team=%s venue=%s camera=%s rot180=%s",
            g.game_id,
            g.label_source,
            g.team,
            g.venue,
            g.camera,
            g.rotate_180,
        )
    logger.info("%d human-set games, %d skipped", len(games), len(skipped))
    if args.dry_run:
        return

    reg_by_id = {
        r["game_id"]: r for r in json.loads(args.registry.read_text(encoding="utf-8"))
    }
    bad_negatives = [g for g in args.negative_games if g not in reg_by_id]
    if bad_negatives:  # checked before anything on disk changes
        raise SystemExit(f"--negative-games: not in the registry: {bad_negatives}")

    args.output_root.mkdir(parents=True, exist_ok=True)
    if args.only is None:  # a full build: drop games this build no longer includes
        keep = {g.game_id for g in games} | set(args.negative_games)
        for sub in ("labels", "frames"):
            for d in (args.output_root / sub).glob("*"):
                if d.is_dir() and d.name not in keep:
                    logger.info("remove %s (not in this build)", d)
                    shutil.rmtree(d)
    results = []
    for g in games:
        r = process_game(g, args)
        logger.info("%s: %s", g.game_id, r)
        results.append(r)
    index = {
        "schema_version": LABEL_SCHEMA_VERSION,
        "label_sources": sorted(HUMAN_LABEL_SOURCES),
        "registry": str(args.registry),
        "frames_per_game": args.frames_per_game,
        "built_at": time.time(),
        "games": results,
        "skipped": [{"game_id": g, "reason": r} for g, r in skipped],
    }
    (args.output_root / "dataset_index.json").write_text(
        json.dumps(index, indent=2), encoding="utf-8"
    )
    for gid in args.negative_games:
        r = process_negative(reg_by_id[gid], args)
        logger.info("%s: %s", gid, r)
        results.append(r)
    index["games"] = results
    (args.output_root / "dataset_index.json").write_text(
        json.dumps(index, indent=2), encoding="utf-8"
    )
    for r in results:  # a requested game or recording that yielded nothing is a failure
        if not r.get("error") and r["written"] == 0:
            r["error"] = "no frames written"
    errors = [r for r in results if r.get("error")]
    total = sum(r["written"] for r in results)
    logger.info("Wrote %d frames for %d games", total, len(results))
    if errors:
        for r in errors:
            logger.error("%s: %s", r["game_id"], r["error"])
        raise SystemExit(f"{len(errors)} game(s) failed; see errors above")


if __name__ == "__main__":
    main()
