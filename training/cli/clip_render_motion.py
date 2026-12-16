"""Prepare source-clock stabilization for a clip rendered from camera segments."""

import argparse
import json
from hashlib import file_digest, sha256
from inspect import getfile
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, Self

import av
import cv2
import numpy as np
from pydantic import BaseModel, model_validator

from training.data_prep.segment_decode import clip_presentation_pts
from video_grouper.pipeline.steps.motion_analysis import (
    MotionAnalysisConfig,
    StabilizationStrength,
    analyze_motion,
)
from video_grouper.pipeline.steps.render_motion import Affine, RenderMotion
from video_grouper.utils.locking import FileLock


class SegmentMotion(BaseModel):
    """The rendered interval in one independently measured source segment."""

    name: str
    segment_start: int
    segment_frames: int
    start: int
    motion: RenderMotion

    @property
    def end(self) -> int:
        return self.start + len(self.motion.frames)


class ClipRenderMotion(BaseModel):
    format: Literal["clip_render_motion/1"] = "clip_render_motion/1"
    game_sha256: str
    strength: StabilizationStrength
    start: int
    end: int
    segments: list[SegmentMotion]

    @model_validator(mode="after")
    def validate_coverage(self) -> Self:
        cursor = self.start
        if cursor < 0 or self.end <= cursor or not self.segments:
            raise ValueError("clip motion: expected a nonempty source interval")
        first_track = self.segments[0].motion
        for segment in self.segments:
            track = segment.motion
            if (
                segment.start != cursor
                or segment.start < segment.segment_start
                or segment.end > segment.segment_start + segment.segment_frames
                or track.source_size != first_track.source_size
                or track.safe_inset != first_track.safe_inset
                or any(a.pts >= b.pts for a, b in pairwise(track.frames))
            ):
                raise ValueError(f"clip motion: invalid frames in {segment.name}")
            cursor = segment.end
        if cursor != self.end:
            raise ValueError("clip motion: corrections do not cover the whole clip")
        return self

    @property
    def safe_inset(self) -> tuple[int, int]:
        return self.segments[0].motion.safe_inset

    def sampling_for(self, global_frame: int) -> Affine:
        for segment in self.segments:
            if segment.start <= global_frame < segment.end:
                return segment.motion.frames[
                    global_frame - segment.start
                ].sampling_affine
        raise ValueError(
            f"clip motion: source frame {global_frame} is outside the track"
        )


def _segments_for(game: dict, start: int, end: int) -> list[dict]:
    if int(game.get("video_rotation") or 0) != 0:
        raise ValueError("clip motion: source must be unrotated")
    return [
        segment
        for segment in sorted(game["segments"], key=lambda row: row["global_offset"])
        if segment["global_offset"] < end
        and segment["global_offset"] + segment["frames"] > start
    ]


def _sha256(path: Path) -> str:
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def _validate_full_track(track, source, pts, tick, name):
    if (
        len(pts) != len(track.frames)
        or len(pts) != source["frames"]
        or track.source_size != (source["w"], source["h"])
        or track.safe_inset != (0, 0)
    ):
        raise ValueError(
            f"clip motion: source frame count or geometry differs for {name}"
        )
    for index, timestamp in enumerate(pts):
        track.sampling_for(index, timestamp, tick)


def _cache_namespace(game: dict, config: MotionAnalysisConfig) -> str:
    settings = {
        "schema": "full-source-motion/1",
        "estimator_sha256": _sha256(Path(getfile(analyze_motion))),
        "settings": config.model_dump(mode="json", exclude={"request_key"}),
        "polygon": game["field_polygon"],
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "pyav_libraries": av.library_versions,
    }
    return sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


def _cache_read(path: Path) -> RenderMotion | None:
    if not path.is_file():
        return None
    try:
        with FileLock(str(path), timeout=2):
            entry = json.loads(path.read_bytes())
            track = RenderMotion.model_validate(entry["track"])
            if entry["sha256"] == sha256(track.model_dump_json().encode()).hexdigest():
                return track
    except (FileNotFoundError, KeyError, TimeoutError, TypeError, ValueError):
        pass  # A busy or invalid cache entry can be measured again from the source.
    return None


def _cache_write(path: Path, track: RenderMotion) -> None:
    payload = track.model_dump_json()
    digest = sha256(payload.encode()).hexdigest()
    try:
        with FileLock(str(path), timeout=2):
            temporary = path.with_suffix(".tmp")
            try:
                temporary.write_text(
                    f'{{"sha256":"{digest}","track":{payload}}}', encoding="utf-8"
                )
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
    except TimeoutError:
        return  # Keep the verified track for this render even if the cache is busy.


def load_motion(
    path: Path | bytes,
    *,
    game: dict,
    game_sha256: str,
    start: int,
    end: int,
    segments_dir: Path | None = None,
) -> ClipRenderMotion:
    """Validate a prepared motion file or an already-read immutable snapshot."""
    data = path if isinstance(path, bytes) else path.read_bytes()
    clip = ClipRenderMotion.model_validate_json(data)
    if (clip.game_sha256, clip.start, clip.end) != (game_sha256, start, end):
        raise ValueError(
            "clip motion: game or source range differs from the prepared track"
        )
    source_segments = _segments_for(game, start, end)
    for measured, source in zip(clip.segments, source_segments, strict=True):
        name = f"{source['seg']}.mp4"
        if (
            (measured.name, measured.segment_start, measured.segment_frames)
            != (name, source["global_offset"], source["frames"])
            or measured.motion.source_size != (source["w"], source["h"])
            or measured.motion.safe_inset != (0, 0)
        ):
            raise ValueError(f"clip motion: source geometry or span differs for {name}")
        if segments_dir is not None and (
            _sha256(segments_dir / name) != measured.motion.input_sha256
        ):
            raise ValueError(f"clip motion: source SHA-256 mismatch for {name}")
    return clip


def prepare_motion(
    game_json: Path,
    segments_dir: Path,
    start: int,
    end: int,
    output: Path,
    config: MotionAnalysisConfig,
    media_receipt: Path | None = None,
    cache_dir: Path | None = None,
) -> ClipRenderMotion:
    game_bytes = game_json.read_bytes()
    game = json.loads(game_bytes)
    source_segments = _segments_for(game, start, end)
    if start < 0 or end <= start or not source_segments:
        raise ValueError("clip motion: expected a nonempty source interval")
    staged = None
    if media_receipt is not None:
        receipt = json.loads(media_receipt.read_bytes())
        staged = {
            row["name"]: row["sha256"].lower()
            for row in (
                receipt["source_media"] if isinstance(receipt, dict) else receipt
            )
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    namespace = _cache_namespace(game, config) if cache_dir is not None else None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
    measured = []
    with TemporaryDirectory(dir=output.parent) as scratch:
        field = Path(scratch) / "field.json"
        temporary = Path(scratch) / "clip-motion.json"
        field.write_text(
            json.dumps({"polygon": game["field_polygon"]}), encoding="utf-8"
        )
        for source in source_segments:
            name = f"{source['seg']}.mp4"
            video = segments_dir / name
            lo = source["global_offset"]
            hi = lo + source["frames"]
            expected = staged.get(name) if staged is not None else None
            if staged is not None and expected is None:
                raise ValueError(f"clip motion: missing staged SHA-256 for {name}")
            cache_path = None
            track = None
            if cache_dir is not None:
                expected = expected or _sha256(video)
                key = sha256(f"{namespace}:{expected}".encode()).hexdigest()
                cache_path = cache_dir / f"{key}.json"
                track = _cache_read(cache_path)
                if (
                    track is not None
                    and staged is not None
                    and _sha256(video) != expected
                ):
                    raise ValueError(
                        f"clip motion: staging SHA-256 mismatch for {name}"
                    )
            pts, tick = clip_presentation_pts(video)
            if track is not None:
                try:
                    if track.input_sha256 != expected:
                        raise ValueError(
                            f"clip motion: cached source SHA-256 differs for {name}"
                        )
                    _validate_full_track(track, source, pts, tick, name)
                except ValueError:
                    track = None
            if track is None:
                print(
                    f"Measuring {name} at {config.stabilization_strength}", flush=True
                )
                track = analyze_motion(video, field, config)
                if expected is not None and track.input_sha256 != expected:
                    raise ValueError(
                        f"clip motion: staging SHA-256 mismatch for {name}"
                    )
                _validate_full_track(track, source, pts, tick, name)
                if cache_path is not None:
                    _cache_write(cache_path, track)
            else:
                print(f"Reusing full-source motion for {name}", flush=True)
            first, after = max(start, lo), min(end, hi)
            measured.append(
                SegmentMotion(
                    name=name,
                    segment_start=lo,
                    segment_frames=source["frames"],
                    start=first,
                    motion=track.model_copy(
                        update={"frames": track.frames[first - lo : after - lo]},
                    ),
                )
            )
            print(
                f"Verified {after - first} corrections in [{first},{after})", flush=True
            )
        clip = ClipRenderMotion(
            game_sha256=sha256(game_bytes).hexdigest(),
            strength=config.stabilization_strength,
            start=start,
            end=end,
            segments=measured,
        )
        temporary.write_text(clip.model_dump_json(), encoding="utf-8")
        temporary.replace(output)
    return clip


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game-json", type=Path, required=True)
    parser.add_argument("--segments-dir", type=Path, required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--media-receipt", type=Path)
    parser.add_argument(
        "--cache-dir", type=Path, help="Reusable full-source motion tracks"
    )
    parser.add_argument(
        "--strength",
        choices=("light", "standard", "heavy", "extreme"),
        default="standard",
    )
    args = parser.parse_args()
    cv2.setNumThreads(2)
    prepare_motion(
        args.game_json,
        args.segments_dir,
        args.start,
        args.end,
        args.output,
        MotionAnalysisConfig(stabilization_strength=args.strength),
        args.media_receipt,
        args.cache_dir,
    )


if __name__ == "__main__":
    main()
