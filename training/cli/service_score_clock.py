"""Bind an ordinary Homegrown service render to original frames and human marks.

This tool demuxes packets for identity and clock verification. It never modifies
video or runs a second renderer. A score consumer can read the resulting JSON as
both the native frame map and its verified label input.
The active-play ranges come from the human-reviewed game manifest pinned by the
cohort, including frames with no sampled label near the start or end of play.
For an archived run, provide both local video paths and their SHA-256 pins
from the render receipt. The original service manifests remain unchanged.
A pinned render motion artifact can reconcile internal decode gaps outside
the reviewed match when the output retains both input clock endpoints.
"""

import argparse
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from hashlib import file_digest, sha256
from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath
from tempfile import TemporaryDirectory

from training.data_prep import game_use
from training.data_prep.game_sidecars import active_play_ranges
from video_grouper.pipeline.steps.render_motion import RenderMotion
from video_grouper.utils.ffmpeg_utils import av_open_read
from video_grouper.utils.video_rotation import normalize_rotation

SCHEMA = "homegrown-service-score-clock/1"


@dataclass(frozen=True)
class PacketClock:
    digest: str
    size: tuple[int, int]
    time_base: Fraction
    packets: list[tuple[int, str]]


def _stat(path: Path) -> tuple[int, int, int, int]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def _packet_clock(
    path: Path, *, original: bool = False, expected_sha256: str | None = None
) -> PacketClock:
    stamp = _stat(path)
    with path.open("rb") as source:
        digest = file_digest(source, "sha256").hexdigest()
    if expected_sha256 is not None and digest != expected_sha256.lower():
        raise ValueError(f"Media SHA-256 differs from the render receipt: {path.name}")
    # Original annotations index every original packet with a PTS, including
    # packets the MP4 edit list marks discard. A service video excludes those.
    with av_open_read(str(path)) as container:
        if len(container.streams.video) != 1:
            raise ValueError(f"Expected one video stream in {path.name}")
        video = container.streams.video[0]
        time_base, size = video.time_base, (video.width, video.height)
        packets = sorted(
            (packet.pts, sha256(bytes(packet)).hexdigest())
            for packet in container.demux(video)
            if packet.pts is not None and (original or not packet.is_discard)
        )
    if stamp != _stat(path):
        raise ValueError(f"Media changed during clock verification: {path.name}")
    if (
        not time_base
        or not packets
        or any(a[0] >= b[0] for a, b in zip(packets, packets[1:], strict=False))
    ):
        raise ValueError(f"Invalid native presentation clock in {path.name}")
    return PacketClock(digest, size, time_base, packets)


def _read_json(path: Path, expected: str | None = None):
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    if expected is not None and digest != expected.lower():
        raise ValueError(f"Manifest or marks digest mismatch: {path.name}")
    return json.loads(raw), digest


def _manifest_path(value: str, *, portable: bool) -> PurePath:
    if not portable:
        return Path(value).resolve()
    # The original drive or UNC path may be unavailable on the scoring host.
    # Verify its recorded identity without touching that filesystem.
    windows = PureWindowsPath(value)
    path = windows if windows.is_absolute() else PurePosixPath(value)
    if not path.is_absolute():
        raise ValueError(
            "Portable media requires absolute paths in the service manifest"
        )
    if ".." in path.parts:
        raise ValueError(
            "Portable media requires normalized paths in the service manifest"
        )
    return path


def _ticks(value: Fraction) -> list[int]:
    return [value.numerator, value.denominator]


def _reviewed_halves(game) -> tuple[tuple[int, int], tuple[int, int]]:
    segments = {segment["seg"]: segment for segment in game["segments"]}
    halves = []
    for name in ("first_half", "second_half"):
        phases = [
            phase
            for phase in game.get("game_state") or []
            if phase.get("phase") == name
        ]
        if len(phases) != 1 or phases[0].get("source") != "human":
            raise ValueError(
                f"Expected one human-reviewed {name} in the pinned game manifest"
            )
        phase = phases[0]
        for endpoint in ("start", "end"):
            coordinate = phase.get(endpoint)
            if not isinstance(coordinate, list) or len(coordinate) != 2:
                raise ValueError(f"Invalid reviewed {name} {endpoint}")
            segment, index = coordinate
            if (
                not isinstance(segment, str)
                or segment not in segments
                or type(index) is not int
                or not 0 <= index <= segments[segment]["frames"]
                or (endpoint == "start" and index == segments[segment]["frames"])
            ):
                raise ValueError(f"Invalid source frame at reviewed {name} {endpoint}")
        halves.append(phase)
    first, second = active_play_ranges(game["segments"], halves)
    if not 0 <= first[0] < first[1] <= second[0] < second[1]:
        raise ValueError("Human-reviewed active-play ranges are not ordered")
    return first, second


def _source_frames(game, segments_dir: Path, size):
    if normalize_rotation(game.get("video_rotation")):
        raise ValueError("Source orientation differs from unrotated Homegrown input")
    frames, sources = {}, {}
    for segment in sorted(game["segments"], key=lambda row: row["global_offset"]):
        name = segment["seg"]
        if name in sources or Path(name).name != name or "/" in name or "\\" in name:
            raise ValueError(f"Invalid or repeated source segment name: {name}")
        offset = segment["global_offset"]
        if type(offset) is not int or offset < 0 or segment.get("corrupt"):
            raise ValueError(f"Unusable source segment: {name}")
        clock = _packet_clock(segments_dir / f"{name}.mp4", original=True)
        if clock.size != (segment["w"], segment["h"]) or clock.size != size:
            raise ValueError(f"Original source geometry differs for {name}")
        if len(clock.packets) != segment["frames"]:
            raise ValueError(f"Original packet count differs for {name}")
        sources[name] = {
            "sha256": clock.digest,
            "global_offset": offset,
            "frames": len(clock.packets),
            "time_base": _ticks(clock.time_base),
        }
        for index, (pts, content) in enumerate(clock.packets):
            g = offset + index
            if g in frames:
                raise ValueError(f"Overlapping source ranges at original frame {g}")
            frames[g] = (name, index, pts, clock.time_base, content)
    return frames, sources


def _bind_frames(
    originals,
    trimmed: PacketClock,
    output: PacketClock,
    *,
    decoded_pts: list[int] | None = None,
    reviewed_span: tuple[int, int] | None = None,
):
    index = defaultdict(list)
    for g, source in originals.items():
        index[source[-1]].append(g)
    # A rare packet gives a short list of possible starts even when the first
    # encoded packet is identical in several recordings. Verify the whole run.
    wanted = [content for _, content in trimmed.packets]
    anchor = min(range(len(wanted)), key=lambda i: len(index[wanted[i]]))
    start = None
    for candidate in index[wanted[anchor]]:
        lo = candidate - anchor
        if all(
            lo + i in originals and originals[lo + i][-1] == content
            for i, content in enumerate(wanted)
        ):
            if start is not None:
                raise ValueError(
                    "Trimmed service input has ambiguous original packet identity"
                )
            start = lo
    if start is None:
        raise ValueError(
            "Trimmed service input does not match a contiguous original packet span"
        )
    packet_pts = [pts for pts, _ in trimmed.packets]
    if decoded_pts is None:
        decoded_pts = packet_pts
    selected = set(decoded_pts)
    if decoded_pts != [pts for pts in packet_pts if pts in selected]:
        raise ValueError("Render motion does not match the native input packet clock")
    if not decoded_pts or (decoded_pts[0], decoded_pts[-1]) != (
        packet_pts[0],
        packet_pts[-1],
    ):
        raise ValueError("The decoded clock must retain both input clock endpoints")
    if len(output.packets) != len(decoded_pts):
        raise ValueError("Service output changed the native video frame count")

    origin = (
        output.packets[0][0] * output.time_base - decoded_pts[0] * trimmed.time_base
    )
    frames, omitted = [], []
    previous_segment = None
    for i, (pts, _) in enumerate(trimmed.packets):
        g = start + i
        segment, local, source_pts, source_tick, content = originals[g]
        difference = pts * trimmed.time_base - source_pts * source_tick
        if segment != previous_segment:
            segment_origin = difference
            previous_segment = segment
        if abs(difference - segment_origin) > trimmed.time_base:
            raise ValueError(
                f"Trimmed input changed camera cadence at original frame {g}"
            )
        frame = {
            "g": g,
            "pts": pts,
            "source_segment": segment,
            "source_frame": local,
            "source_pts": source_pts,
            "source_time_base": _ticks(source_tick),
            "packet_sha256": content,
        }
        if pts not in selected:
            if reviewed_span is None or reviewed_span[0] <= g < reviewed_span[1]:
                raise ValueError(
                    f"Render motion omits a packet within the reviewed match at frame {g}"
                )
            omitted.append(frame)
            continue
        out_pts, _ = output.packets[len(frames)]
        if out_pts * output.time_base - pts * trimmed.time_base != origin:
            raise ValueError(f"Service output changed presentation timing at frame {i}")
        frames.append(frame | {"output_pts": out_pts})
    return frames, origin, omitted


def _bind_labels(game, sample, human, frames, size, h1, h2):
    if (
        sample["game_id"] != game["game_id"]
        or sample["set"] != f"{game['game_id']}__render_gate_truth"
        or sample["hint_source"] != "none"
        or sample["full_frame"] is not True
        or sample["n_frames"] != 200
        or (sample["src_w"], sample["src_h"]) != size
    ):
        raise ValueError("Expected this game's pinned uniform full-frame human sample")
    if not frames[0]["g"] <= h1[0] < h1[1] <= h2[0] < h2[1] <= frames[-1]["g"] + 1:
        raise ValueError(
            "The service video omits frames from the canonical reviewed active-play ranges"
        )
    by_g = {row["g"]: row for row in frames}
    marks = {row["frame_idx"]: row for row in human}
    sampled = {row["frame_idx"] for row in sample["frames"]}
    if (
        len(human) != 200
        or len(sample["frames"]) != 200
        or len(sampled) != 200
        or sampled != marks.keys()
    ):
        raise ValueError(
            "The truth set needs one distinct human verdict for each of 200 frames"
        )
    labels = []
    for row in sample["frames"]:
        g = row["frame_idx"]
        mapped, verdict = by_g.get(g), marks[g]
        action = verdict["action"]
        if (
            type(g) is not int
            or type(row["f"]) is not int
            or row["seeded"] is not False
            or row["reason"] != "uniform"
            or verdict["source"] != "human"
            or action not in {"ball", "obscured", "not_visible", "out_of_play"}
            or mapped is None
            or (row["seg"], row["f"])
            != (mapped["source_segment"], mapped["source_frame"])
            or not (h1[0] <= g < h1[1] or h2[0] <= g < h2[1])
        ):
            raise ValueError(
                f"Invalid or unmapped independent label at original frame {g}"
            )
        label = {"g": g, "state": action}
        if action in {"ball", "obscured"}:
            x, y = verdict["x"], verdict["y"]
            if (
                type(x) not in (int, float)
                or type(y) not in (int, float)
                or not (0 <= x < size[0] and 0 <= y < size[1])
            ):
                raise ValueError(
                    f"Independent ball position is outside original frame {g}"
                )
            label.update(x=x, y=y)
        labels.append(label)
    if not all(any(lo <= label["g"] < hi for label in labels) for lo, hi in (h1, h2)):
        raise ValueError("Independent labels must cover both active-play ranges")
    return sorted(labels, key=lambda row: row["g"])


def bind_service_clock(
    group: Path,
    game_path: Path,
    segments_dir: Path,
    sample_path: Path,
    human_path: Path,
    *,
    game_sha256: str,
    sample_sha256: str,
    human_sha256: str,
    input_video: Path | None = None,
    output_video: Path | None = None,
    input_sha256: str | None = None,
    output_sha256: str | None = None,
    render_motion: Path | None = None,
    render_motion_sha256: str | None = None,
    rule: str | None = None,
):
    """Validate and bind an isolated completed service render, never infer scores."""
    media = (input_video, output_video, input_sha256, output_sha256)
    portable = any(value is not None for value in media)
    if portable and any(value is None for value in media):
        raise ValueError(
            "Provide --input-video, --output-video, --input-sha256, and --output-sha256 together"
        )
    if (render_motion is None) != (render_motion_sha256 is None):
        raise ValueError("Provide --render-motion and --render-motion-sha256 together")
    for digest in (input_sha256, output_sha256, render_motion_sha256):
        if digest is not None and not re.fullmatch(r"[a-fA-F0-9]{64}", digest):
            raise ValueError(
                "A media or motion SHA-256 pin must be 64 hexadecimal digits"
            )

    state, state_sha = _read_json(group / "state.json")
    manifest, manifest_sha = _read_json(group / "pipeline_state.json")
    if state["status"] != "pipeline_complete" or not any(
        step["step_id"] == "render" and step["status"] == "complete"
        for step in manifest["steps"]
    ):
        raise ValueError("Homegrown service render has not completed")
    artifacts = manifest["artifacts"]
    recorded_input, recorded_output = (
        _manifest_path(artifacts[key], portable=portable)
        for key in ("input_path", "output_path")
    )
    if recorded_input != _manifest_path(manifest["input_path"], portable=portable):
        raise ValueError(
            "A rewritten video input requires an original-label spatial mapping"
        )
    if (
        recorded_output != _manifest_path(manifest["output_path"], portable=portable)
        or recorded_input == recorded_output
    ):
        raise ValueError("Service render output identity is invalid")

    if input_video is not None and output_video is not None:
        input_path, output_path = (
            input_video.resolve(strict=True),
            output_video.resolve(strict=True),
        )
        if input_path.samefile(output_path):
            raise ValueError("Portable input and output must be distinct media files")
    else:
        input_path, output_path = Path(recorded_input), Path(recorded_output)

    game, game_sha = _read_json(game_path, game_sha256)
    game_use.require(game["game_id"], "count", rule)
    h1, h2 = _reviewed_halves(game)
    sample, sample_sha = _read_json(sample_path, sample_sha256)
    human, marks_sha = _read_json(human_path, human_sha256)
    trimmed = _packet_clock(input_path, expected_sha256=input_sha256)
    output = _packet_clock(output_path, expected_sha256=output_sha256)
    originals, sources = _source_frames(game, segments_dir, trimmed.size)
    decoded_pts = motion_sha = None
    if render_motion is not None:
        recorded_motion = artifacts.get("render_motion_path")
        if not recorded_motion or not any(
            step["step_id"] == "motion_analysis" and step["status"] == "complete"
            for step in manifest["steps"]
        ):
            raise ValueError(
                "The service render has no completed native motion artifact"
            )
        motion_path = _manifest_path(recorded_motion, portable=portable)
        if portable:
            if render_motion.name != motion_path.name:
                raise ValueError(
                    "Motion artifact name differs from the service manifest"
                )
        elif render_motion.resolve(strict=True) != motion_path:
            raise ValueError("Motion artifact path differs from the service manifest")
        motion_doc, motion_sha = _read_json(render_motion, render_motion_sha256)
        motion = RenderMotion.model_validate(motion_doc)
        if (
            motion.input_sha256 != trimmed.digest
            or motion.source_size != trimmed.size
            or Fraction(*motion.time_base) != trimmed.time_base
        ):
            raise ValueError("Render motion differs from the verified native input")
        decoded_pts = [frame.pts for frame in motion.frames]
    frames, origin, omitted = _bind_frames(
        originals,
        trimmed,
        output,
        decoded_pts=decoded_pts,
        reviewed_span=(h1[0], h2[1]),
    )
    labels = _bind_labels(game, sample, human, frames, trimmed.size, h1, h2)
    report = {
        "schema": SCHEMA,
        "game_id": game["game_id"],
        "input_sha256": trimmed.digest,
        "output_sha256": output.digest,
        "time_base": _ticks(trimmed.time_base),
        "output_time_base": _ticks(output.time_base),
        "output_origin_offset": _ticks(origin),
        "source_size": list(trimmed.size),
        "halves": {"h1": list(h1), "h2": list(h2)},
        "sources": {
            "game_json_sha256": game_sha,
            "service_state_sha256": state_sha,
            "pipeline_manifest_sha256": manifest_sha,
            "truth_manifest_sha256": sample_sha,
            "truth_labels_sha256": marks_sha,
            "source_segments": sources,
        },
        "frames": frames,
        "labels": labels,
    }
    if motion_sha is not None:
        report["decoded_clock"] = {
            "render_motion_sha256": motion_sha,
            "omitted_nonplay_packets": omitted,
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "group",
        "game-json",
        "segments-dir",
        "sample",
        "human-labels",
        "output",
    ):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument(
        "--game-sha256", required=True, help="Pinned cohort game.json digest"
    )
    parser.add_argument("--sample-sha256", required=True)
    parser.add_argument("--human-sha256", required=True)
    parser.add_argument(
        "--input-video", type=Path, help="Local copy of the original service input"
    )
    parser.add_argument(
        "--output-video", type=Path, help="Local copy of the completed service output"
    )
    parser.add_argument(
        "--input-sha256", help="Service input SHA-256 from the render receipt"
    )
    parser.add_argument(
        "--output-sha256", help="Service output SHA-256 from the render receipt"
    )
    parser.add_argument(
        "--render-motion", type=Path, help="Motion artifact from the completed render"
    )
    parser.add_argument(
        "--render-motion-sha256", help="Motion artifact SHA-256 from the render receipt"
    )
    parser.add_argument(
        "--rule",
        help="The committed rule of this count; a game kept for counts needs it",
    )
    args = parser.parse_args()
    if args.output.suffix.lower() != ".json":
        parser.error("the clock report output must be a JSON file")
    if args.output.exists():
        existing, _ = _read_json(args.output)
        if not isinstance(existing, dict) or existing.get("schema") != SCHEMA:
            parser.error("the output path already contains a different artifact")
    report = bind_service_clock(
        args.group,
        args.game_json,
        args.segments_dir,
        args.sample,
        args.human_labels,
        game_sha256=args.game_sha256,
        sample_sha256=args.sample_sha256,
        human_sha256=args.human_sha256,
        input_video=args.input_video,
        output_video=args.output_video,
        input_sha256=args.input_sha256,
        output_sha256=args.output_sha256,
        render_motion=args.render_motion,
        render_motion_sha256=args.render_motion_sha256,
        rule=args.rule,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as scratch:
        temporary = Path(scratch) / "score-clock.json"
        temporary.write_text(
            json.dumps(report, allow_nan=False) + "\n", encoding="utf-8"
        )
        temporary.replace(args.output)


if __name__ == "__main__":
    main()
