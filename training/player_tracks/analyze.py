"""Local tracking and event estimates from SoccerCam detector rows."""

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import linear_sum_assignment

from training.player_tracks.camera import FieldCamera
from training.player_tracks.events import (
    assign_pass_flight,
    estimate_control,
    estimate_events,
    involvement,
    possession_time,
    propose_touches,
    summarize,
    time_rows,
    time_summary,
)

VERSION = "0.2.0"
KIT_NAMES = (
    "white",
    "navy",
    "black",
    "red",
    "green",
    "blue",
    "yellow",
    "orange",
    "purple",
)
KIT_THRESHOLDS = {
    "navy": (200, 265),
    "red": (344, 17),
    "green": (75, 171),
    "blue": (172, 268),
    "yellow": (42, 74),
    "orange": (15, 42),
    "purple": (267, 344),
}


@dataclass
class Player:
    box: np.ndarray
    foot: np.ndarray
    pitch: np.ndarray
    evidence: str | None
    track: int = 0

    @property
    def height(self):
        return float(self.box[3] - self.box[1])


@dataclass
class Track:
    player: Player
    time: float
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))
    team_votes: Counter = field(default_factory=Counter)

    @property
    def team(self):
        votes = self.team_votes.most_common()
        if votes and votes[0][1] >= 4 and votes[0][1] / self.team_votes.total() >= 0.77:
            return votes[0][0]
        return None

    def update(self, player, time):
        velocity = (player.foot - self.player.foot) / (time - self.time)
        self.velocity = self.velocity * 0.48 + velocity * 0.52
        self.time = time
        self.player = player
        if player.evidence:
            self.team_votes[player.evidence] += 1


def read_json(path):
    return json.loads(path.read_bytes())


def fingerprint(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--camera",
        type=Path,
        help="field_camera/1 file calibrated on this field; replaces the outline fit",
    )
    parser.add_argument(
        "--rows", type=Path, required=True, help="SoccerCam b_person_rows/1 JSON"
    )
    parser.add_argument(
        "--ball-track",
        type=Path,
        help="SoccerCam track.json. Rebuilds locally if omitted",
    )
    parser.add_argument(
        "--soccer-cam", type=Path, required=True, help="SoccerCam checkout"
    )
    parser.add_argument(
        "--game-json", type=Path, help="The game.json used to generate --rows"
    )
    parser.add_argument(
        "--segments-dir",
        type=Path,
        help="Original game segments for local jersey color measurement",
    )
    parser.add_argument(
        "--appearance",
        type=Path,
        help="Replay cached Flash-style box color measurements",
    )
    parser.add_argument(
        "--near",
        type=Path,
        help="Optional near-band detector rows for a new ball track",
    )
    parser.add_argument(
        "--framer-config",
        type=Path,
        help="Optional SoccerCam framer configuration JSON",
    )
    parser.add_argument(
        "--fps",
        type=float,
        required=True,
        help="Native global-frame time base when no timestamps are supplied",
    )
    parser.add_argument(
        "--start", type=int, required=True, help="First global frame, inclusive"
    )
    parser.add_argument(
        "--end", type=int, required=True, help="Last global frame, exclusive"
    )
    parser.add_argument(
        "--kits",
        choices=KIT_NAMES,
        nargs=2,
        metavar=("TEAM_A", "TEAM_B"),
        help="Distinct known jersey colors",
    )
    parser.add_argument(
        "--duration", type=float, help="Exact clip duration in seconds, if known"
    )
    parser.add_argument(
        "--stoppages",
        type=Path,
        help="Optional CSV of verified start_s,end_s stoppages relative to the clip",
    )
    parser.add_argument(
        "--tracks",
        type=Path,
        help="player_tracks/1 JSON; use its players and IDs instead of tracking here",
    )
    parser.add_argument(
        "--track-teams",
        nargs=2,
        metavar=("A=KIT", "B=KIT"),
        help="Kit name for each team letter in --tracks, e.g. A=white B=navy",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New directory for CSV, JSON and heatmap results",
    )
    args = parser.parse_args()
    if args.fps <= 0 or args.start < 0 or args.end <= args.start:
        parser.error("need a positive fps and an increasing nonnegative frame range")
    if args.duration is not None and args.duration <= 0:
        parser.error("--duration must be positive")
    if args.segments_dir and not args.game_json:
        parser.error("--segments-dir needs the matching --game-json")
    if args.segments_dir and args.appearance:
        parser.error("choose original segments or cached appearance")
    if args.kits and (
        len(set(args.kits)) != 2 or not (args.segments_dir or args.appearance)
    ):
        parser.error(
            "--kits needs two distinct colors and original segments or cached appearance"
        )
    if args.appearance and args.kits and set(args.kits) != {"white", "navy"}:
        parser.error("the Flash appearance cache only supports the white and navy pair")
    if args.tracks and not args.track_teams:
        parser.error("--tracks needs --track-teams")
    if args.ball_track and (args.near or args.framer_config):
        parser.error(
            "--near and --framer-config apply only when rebuilding the ball track"
        )
    return args


def validate_rows(rows, game_record, args):
    required = {
        "schema",
        "frames",
        "player_boxes",
        "balls",
        "width",
        "height",
        "polygon_px",
        "video_rotation",
    }
    if not required <= rows.keys() or rows["schema"] != "b_person_rows/1":
        raise ValueError("expected SoccerCam b_person_rows/1")
    frames = rows["frames"]
    if frames != sorted(set(frames)) or not (
        len(frames) == len(rows["player_boxes"]) == len(rows["balls"])
    ):
        raise ValueError(
            "detector frames must be unique, ordered and paired with both observation lists"
        )
    if rows["width"] <= 0 or rows["height"] <= 0:
        raise ValueError("invalid panorama dimensions")
    if game_record:
        if (
            rows.get("game") != game_record["game_id"]
            or rows.get("game_json_sha256") != fingerprint(args.game_json)
            or int(rows["video_rotation"])
            != int(game_record.get("video_rotation") or 0)
        ):
            raise ValueError(
                "game journal fingerprint or display orientation differs from detector rows"
            )


def load_ball(args, rows, field_size):
    if args.ball_track:
        path = read_json(args.ball_track)
    else:
        from training.cli.clip_framer import config_from_overrides, plan_clip

        width, height = rows["width"], rows["height"]
        obs = {
            "frames": rows["frames"],
            "times": np.asarray(rows["frames"]) / args.fps,
            "balls": rows["balls"],
            "player_boxes": rows["player_boxes"],
            "width": width,
            "height": height,
            "game": rows.get("game", ""),
            "field": (np.asarray(rows["polygon_px"]) / [width, height]).tolist(),
        }
        options = read_json(args.framer_config) if args.framer_config else {}
        configs = config_from_overrides(options)
        near = read_json(args.near)["rows"] if args.near else {}
        near = {
            key: [candidate[:3] for candidate in values] for key, values in near.items()
        }
        _, _, path = plan_clip(
            obs,
            near,
            args.start,
            args.end,
            hybrid=bool(args.near),
            track_cfg=configs[0],
            path_cfg=configs[1],
            field_size=field_size,
        )
    frames = path["frames"]
    if frames != sorted(set(frames)) or not (
        len(frames) == len(path["ball_xy"]) == len(path["confidence"])
    ):
        raise ValueError(
            "ball frames must be unique, ordered and paired with positions/confidence"
        )
    return {
        frame: (point, confidence)
        for frame, point, confidence in zip(
            frames, path["ball_xy"], path["confidence"], strict=True
        )
    }


def segment_clock(args, game, wanted):
    from training.data_prep.segment_decode import clip_presentation_pts

    elapsed = 0.0
    previous_end = args.start
    times = {}
    next_wanted = iter(wanted)
    frame = next(next_wanted, None)
    for segment in sorted(
        game["segments"], key=lambda item: int(item["global_offset"])
    ):
        offset = int(segment["global_offset"])
        low = max(offset, args.start)
        high = min(offset + int(segment["frames"]), args.end)
        if low >= high:
            continue
        path = args.segments_dir / f"{segment['seg']}.mp4"
        pts, time_base = clip_presentation_pts(path)
        lo = low - offset
        hi = high - offset
        if hi > len(pts) or lo < 0 or pts[lo:hi] != sorted(set(pts[lo:hi])):
            raise ValueError(f"invalid PTS map for {segment['seg']}")
        elapsed += (low - previous_end) / args.fps
        origin = pts[lo]
        while frame is not None and frame < high:
            if frame < low:
                raise ValueError(
                    f"global frame {frame} has no source presentation timestamp"
                )
            times[frame] = elapsed + float((pts[frame - offset] - origin) * time_base)
            frame = next(next_wanted, None)
        if hi < len(pts):
            elapsed += float((pts[hi] - origin) * time_base)
        else:
            elapsed += float((pts[hi - 1] - origin) * time_base) + 1 / float(
                segment.get("fps") or args.fps
            )
        previous_end = high
    if frame is not None:
        raise ValueError(f"global frame {frame} has no source presentation timestamp")
    return times, elapsed + (args.end - previous_end) / args.fps


def raw_rows(rows, indices, args, game_record, clock):
    width, height = rows["width"], rows["height"]
    factor = np.array([width, height, width, height])
    if args.appearance:
        appearance = read_json(args.appearance)
        if not np.allclose(appearance["polygon"], rows["polygon_px"]):
            raise ValueError("cached appearance belongs to a different field geometry")
        by_frame = {row["g"]: row for row in appearance["rows"]}
        first_frame = rows["frames"][indices[0]]
        time_origin = by_frame[first_frame]["t"] - (first_frame - args.start) / args.fps
        for index in indices:
            frame = rows["frames"][index]
            item = by_frame[frame]
            if args.kits:
                kit = [cache_kit(box) for box in item["box"]]
            else:
                kit = [None] * len(item["box"])
            yield (
                frame,
                item["t"] - time_origin,
                np.asarray(item["box"]).reshape(-1, 9)[:, :4],
                kit,
            )
        return
    if args.segments_dir:
        from training.data_prep.segment_decode import iter_frames_from_segments

        expected = [rows["frames"][index] for index in indices]
        decoded = iter_frames_from_segments(
            args.segments_dir,
            game_record["segments"],
            expected,
            rows["video_rotation"],
            hwaccel=False,
        )
        for index, (frame, bgr) in zip(indices, decoded, strict=True):
            if frame != rows["frames"][index] or bgr.shape[:2] != (height, width):
                raise ValueError(
                    f"source decode geometry or global frame mismatch at {frame}"
                )
            boxes = (
                np.asarray(rows["player_boxes"][index], dtype=float).reshape(-1, 4)
                * factor
            )
            kit = (
                [image_kit(bgr, box, args.kits) for box in boxes]
                if args.kits
                else [None] * len(boxes)
            )
            yield frame, clock[frame], boxes, kit
        return
    for index in indices:
        frame = rows["frames"][index]
        boxes = (
            np.asarray(rows["player_boxes"][index], dtype=float).reshape(-1, 4) * factor
        )
        yield frame, (frame - args.start) / args.fps, boxes, [None] * len(boxes)


def cache_kit(box):
    _, _, _, _, white, blue, green, dark, warm = box
    if white >= 0.28 and white > dark * 0.70 and white > blue * 0.9:
        return "white"
    if blue + dark >= 0.47 and white < 0.22 and green < 0.18 and warm < 0.24:
        return "navy"
    return None


def image_kit(bgr, box, choices):
    import cv2

    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    torso = bgr[
        max(0, int(y1 + 0.24 * height)) : max(0, int(y1 + 0.52 * height)),
        max(0, int(x1 + 0.30 * width)) : max(0, int(x1 + 0.70 * width)),
    ]
    if torso.size < 45:
        return None
    hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV).astype(float)
    hue = hsv[:, :, 0] * 2
    saturation = hsv[:, :, 1] / 255
    value = hsv[:, :, 2] / 255
    scores = {}
    for color in choices:
        if color == "white":
            mask = (saturation < 0.25) & (value > 0.53)
        elif color == "black":
            mask = value < 0.25
        else:
            low, high = KIT_THRESHOLDS[color]
            in_hue = (
                (hue >= low) & (hue <= high)
                if low <= high
                else (hue >= low) | (hue <= high)
            )
            mask = in_hue & (saturation > 0.33) & (value > 0.17)
            if color == "navy":
                mask = (mask & (value < 0.49)) | ((value < 0.27) & (saturation < 0.62))
            if color == "blue" and "navy" in choices:
                mask &= value >= 0.49
        scores[color] = float(mask.mean())
    best, runner = sorted(scores, key=scores.get, reverse=True)
    if scores[best] >= 0.34 and scores[best] - scores[runner] >= 0.20:
        return best
    return None


def iou(box, other):
    overlap = np.maximum(
        0, np.minimum(box[2:], other[2:]) - np.maximum(box[:2], other[:2])
    ).prod()
    total = np.prod(box[2:] - box[:2]) + np.prod(other[2:] - other[:2]) - overlap
    return overlap / total if total > 0 else 0


def players_on_pitch(boxes, labels, geometry, dimensions):
    foot = np.column_stack(((boxes[:, 0] + boxes[:, 2]) * 0.5, boxes[:, 3]))
    if len(foot) == 0:
        return []
    pitch = geometry.image_to_world(foot) / dimensions
    height = boxes[:, 3] - boxes[:, 1]
    width = boxes[:, 2] - boxes[:, 0]
    valid = (
        (height >= 24)
        & (width >= 8)
        & (width / np.maximum(height, 1) < 1.25)
        & (pitch >= -0.022).all(axis=1)
        & (pitch <= 1.022).all(axis=1)
    )
    selected = []
    for index in np.argsort(-height, kind="stable"):
        if valid[index] and all(
            iou(boxes[index], player.box) < 0.45 for player in selected
        ):
            selected.append(
                Player(boxes[index], foot[index], pitch[index], labels[index])
            )
    return selected


def assign(tracks, players, time):
    if not tracks or not players:
        return {}
    ids = list(tracks)
    cost = np.full((len(ids), len(players)), 1000.0)
    for i, track_id in enumerate(ids):
        state = tracks[track_id]
        prev = state.player
        seconds = time - state.time
        predicted = (
            prev.foot
            + np.clip(state.velocity, -4 * prev.height, 4 * prev.height) * seconds
        )
        for j, player in enumerate(players):
            if player.evidence and state.team and player.evidence != state.team:
                continue
            scale = max(25, 0.5 * (player.height + prev.height))
            distance = np.linalg.norm(predicted - player.foot) / scale
            size_change = abs(np.log(player.height / prev.height))
            if distance <= 0.48 + 2.1 * seconds and size_change <= 0.57:
                cost[i, j] = distance + 0.45 * size_change
    rows, cols = linear_sum_assignment(cost)
    return {int(j): ids[i] for i, j in zip(rows, cols, strict=True) if cost[i, j] < 2}


def tracked_players(args, geometry, dimensions):
    """``({frame: [Player]}, {track: team})`` from a player_tracks/1 file."""
    data = read_json(args.tracks)
    kit = dict(pair.split("=", 1) for pair in args.track_teams)
    players, teams = defaultdict(list), {}
    for track in data["tracks"]:
        team = kit.get(track["team"]) if track["team"] else None
        teams[track["id"]] = team
        boxes = np.asarray(track["boxes"], dtype=float)
        foot = np.column_stack(((boxes[:, 0] + boxes[:, 2]) * 0.5, boxes[:, 3]))
        pitch = geometry.image_to_world(foot) / dimensions
        for g, box, f, p in zip(track["frames"], boxes, foot, pitch, strict=True):
            players[g].append(Player(box, f, p, team, track["id"]))
    return players, teams


def track_here(boxes, labels, geometry, dimensions, time, active, all_tracks):
    """The original short-gap tracker; ``active`` and ``all_tracks`` update in place."""
    players = players_on_pitch(boxes, labels, geometry, dimensions)
    for key in [k for k, state in active.items() if time - state.time > 0.56]:
        del active[key]
    matches = assign(active, players, time)
    for index, player in enumerate(players):
        if index in matches:
            player.track = matches[index]
            active[player.track].update(player, time)
        else:
            player.track = len(all_tracks) + 1
            state = Track(player, time)
            if player.evidence:
                state.team_votes[player.evidence] = 1
            active[player.track] = all_tracks[player.track] = state
    return players


def build_frames(rows, indices, args, game, geometry, dimensions, ball, clock):
    frames, active, all_tracks = [], {}, {}
    given, given_teams = (
        tracked_players(args, geometry, dimensions) if args.tracks else (None, None)
    )
    previous_time = -np.inf
    for g, time, boxes, labels in raw_rows(rows, indices, args, game, clock):
        if time <= previous_time:
            raise ValueError(f"nonincreasing frame time at {g}")
        previous_time = time
        if given is not None:
            players = given.get(g, [])
        else:
            players = track_here(
                boxes, labels, geometry, dimensions, time, active, all_tracks
            )
        point, certainty = ball.get(g, (None, 0))
        measured = (
            np.asarray(point, dtype=float)
            if point is not None and certainty >= 0.999
            else None
        )
        if measured is not None and (
            measured.shape != (2,) or not np.isfinite(measured).all()
        ):
            raise ValueError(f"invalid ball location at frame {g}")
        ball_pitch = (
            geometry.image_to_world(measured[None, :])[0] / dimensions
            if measured is not None
            else None
        )
        frames.append(
            {
                "g": g,
                "time": time,
                "players": players,
                "ball": measured,
                "pitch": ball_pitch,
            }
        )
    if given_teams is not None:
        return frames, given_teams
    return frames, {track: state.team for track, state in all_tracks.items()}


def write_csv(path, rows, keys):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def write_report(path, game_id, frames, stats, possession, duration):
    height, width = 15, 25
    histograms = defaultdict(lambda: np.zeros((height, width)))
    step = float(np.median(np.diff([frame["time"] for frame in frames])))
    for before, after in zip(frames, frames[1:], strict=False):
        seconds = after["time"] - before["time"]
        if seconds > min(0.42, 1.55 * step):
            continue
        for player in before["players"]:
            x, y = np.clip(
                player.pitch * [width, height], 0, [width - 1, height - 1]
            ).astype(int)
            histograms[player.track][y, x] += seconds
    tracks = []
    for stat in sorted(stats, key=lambda row: -row["observed_seconds"]):
        heat = gaussian_filter(histograms[stat["track"]], sigma=0.72, mode="reflect")
        tracks.append(
            {**stat, "heat": np.rint(heat * 1000).astype(int).flatten().tolist()}
        )
    report = {
        "game": game_id or "SoccerCam clip",
        "duration": duration,
        "possession": possession,
        "tracks": tracks,
        "shape": [width, height],
        "max": max(1, max((max(track["heat"]) for track in tracks), default=0)),
    }
    template = (
        Path(__file__).with_name("report-template.html").read_text(encoding="utf-8-sig")
    )
    payload = json.dumps(report, separators=(",", ":")).replace("<", "\\u003c")
    path.write_text(template.replace("__DATA__", payload), encoding="utf-8")


def write_output(
    args,
    rows,
    frames,
    proposals,
    releases,
    stats,
    field_size,
    samples,
    possession,
    duration,
):
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(
        args.output / "touch_candidates.csv",
        proposals,
        (
            "frame",
            "seconds",
            "track",
            "alternative",
            "region",
            "motion",
            "strength",
            "score",
        ),
    )
    write_csv(
        args.output / "releases.csv",
        releases,
        (
            "frame",
            "seconds",
            "track",
            "team",
            "event",
            "outcome",
            "recipient",
            "reason",
        ),
    )
    write_csv(
        args.output / "player_stats.csv",
        stats,
        (
            "track",
            "team",
            "observed_seconds",
            "touch_candidates",
            "pass_attempts",
            "passes_completed",
            "passes_incomplete",
            "passes_unknown",
            "pass_completion_pct",
            "passes_received",
            "unclassified_releases",
            "possession_seconds",
        ),
    )
    state_keys = (
        "start_s",
        "end_s",
        "state",
        "team",
        "track",
        "contenders",
        "reason",
        "first_frame",
    )
    write_csv(args.output / "possession_samples.csv", time_rows(samples), state_keys)
    write_csv(
        args.output / "possession_intervals.csv",
        time_rows(samples, intervals=True),
        state_keys,
    )
    write_csv(
        args.output / "team_possession.csv",
        possession,
        ("state", "seconds", "percent_of_clip", "percent_of_categorized_play"),
    )
    causes = Counter()
    for start, end, state, _ in samples:
        causes[state.name, state.reason] += end - start
    write_csv(
        args.output / "state_evidence.csv",
        [
            {"state": state, "reason": reason, "seconds": round(seconds, 4)}
            for (state, reason), seconds in causes.most_common()
        ],
        ("state", "reason", "seconds"),
    )
    locations = []
    for frame in frames:
        for player in frame["players"]:
            locations.append(
                {
                    "frame": frame["g"],
                    "seconds": round(frame["time"], 3),
                    "track": player.track,
                    "pitch_x_pct": round(player.pitch[0] * 100, 3),
                    "pitch_y_pct": round(player.pitch[1] * 100, 3),
                }
            )
    write_csv(
        args.output / "player_positions.csv",
        locations,
        ("frame", "seconds", "track", "pitch_x_pct", "pitch_y_pct"),
    )
    files = {
        name: {"path": str(path.resolve()), "sha256": fingerprint(path)}
        for name in (
            "rows",
            "ball_track",
            "game_json",
            "appearance",
            "camera",
            "near",
            "framer_config",
            "stoppages",
        )
        if (path := getattr(args, name)) is not None
    }
    manifest = {
        "version": VERSION,
        "game": rows.get("game"),
        "input_files": files,
        "source_fps": args.fps,
        "sample_clock": "native_pts"
        if (args.segments_dir or args.appearance)
        else "nominal_fps",
        "frame_range": [args.start, args.end],
        "detector_model_sha256": {
            "ball": rows.get("b_sha256"),
            "person": rows.get("person_sha256"),
        },
        "detector_providers": rows.get("providers"),
        "kits": args.kits,
        "field_prior": field_size.source,
        "soccer_cam_checkout": str(args.soccer_cam.resolve()),
        "sampled_frames": len(frames),
        "measured_ball_frames": sum(frame["ball"] is not None for frame in frames),
        "duration_seconds": round(duration, 6),
        "tracks": len(stats),
        "team_possession": possession,
        "proposals": len(proposals),
        "releases": len(releases),
        "shots": None,
        "headers": None,
        "throw_ins": None,
        "unsupported_event_counts": "Requires separately validated goal or pose evidence",
    }
    (args.output / "run.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    write_report(
        args.output / "report.html",
        rows.get("game"),
        frames,
        stats,
        possession,
        duration,
    )
    return manifest


def load_stoppages(path, duration):
    if path is None:
        return []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        windows = [
            (float(row["start_s"]), float(row["end_s"]))
            for row in csv.DictReader(stream)
        ]
    if any(not 0 <= start < end <= duration for start, end in windows) or any(
        a[1] > b[0] for a, b in zip(windows, windows[1:], strict=False)
    ):
        raise ValueError("stoppages must be in clip time, sorted and non-overlapping")
    return windows


def main():
    args = arguments()
    if args.output.exists():
        raise FileExistsError("output already exists; use a new directory")
    sys.path.insert(0, str(args.soccer_cam.resolve()))
    from training.world_model.geometry import game_field_size
    from video_grouper.inference.world_geometry import build_field_geometry

    rows = read_json(args.rows)
    game = read_json(args.game_json) if args.game_json else None
    validate_rows(rows, game, args)
    field_size = game_field_size(rows.get("game", ""), game)
    dimensions = np.array([field_size.length_m, field_size.width_m])
    if args.camera:
        geometry = FieldCamera.load(args.camera)
        dimensions = np.array([geometry.length_m, geometry.width_m])
    else:
        geometry = build_field_geometry(
            np.asarray(rows["polygon_px"], dtype=np.float32),
            field_length_m=dimensions[0],
            field_width_m=dimensions[1],
            ball_diameter_m=field_size.ball_diameter_m,
            image_size=(rows["width"], rows["height"]),
        )
    if not geometry.valid:
        raise ValueError("field outline does not support pitch projection")
    indices = [
        i for i, frame in enumerate(rows["frames"]) if args.start <= frame < args.end
    ]
    if len(indices) < 5:
        raise ValueError("need at least five sampled frames")
    ball = load_ball(args, rows, field_size)
    if not {rows["frames"][i] for i in indices} <= ball.keys():
        raise ValueError(
            "ball path and person detections must share the requested frame grid"
        )
    wanted = [rows["frames"][i] for i in indices]
    clock, native_duration = (
        segment_clock(args, game, wanted) if args.segments_dir else ({}, None)
    )
    frames, teams = build_frames(
        rows, indices, args, game, geometry, dimensions, ball, clock
    )
    duration = (
        args.duration
        or native_duration
        or frames[-1]["time"] + (args.end - frames[-1]["g"]) / args.fps
    )
    if duration <= frames[-1]["time"]:
        raise ValueError("clip duration must be after the last sample")
    normal_step = float(np.median(np.diff([frame["time"] for frame in frames])))
    max_gap = min(0.42, 1.55 * normal_step)
    if normal_step > 0.28:
        raise ValueError("event detection needs at least 4 Hz aligned inputs")
    stoppages = load_stoppages(args.stoppages, duration)
    # A supplied dead-ball clock also gates event attribution.
    for frame in frames:
        if any(start <= frame["time"] < end for start, end in stoppages):
            frame["ball"] = frame["pitch"] = None
    for before, after in zip(frames, frames[1:], strict=False):
        before["stop_after"] = any(
            start < after["time"] and end > before["time"] for start, end in stoppages
        )
    control = estimate_control(frames, teams, max_gap)
    proposals = propose_touches(frames, max_gap)
    releases = estimate_events(frames, control, teams, max_gap)
    states = assign_pass_flight(control, releases)
    samples = possession_time(frames, states, duration, max_gap, stoppages)
    tracked, possession = time_summary(samples, args.kits)
    stats = summarize(frames, teams, proposals, releases, tracked, max_gap)
    public_events = [
        {
            key: value
            for key, value in event.items()
            if key not in {"start_sample", "end_sample"}
        }
        for event in releases
    ]
    manifest = write_output(
        args,
        rows,
        frames,
        proposals,
        public_events,
        stats,
        field_size,
        samples,
        possession,
        duration,
    )
    ranked, measured = involvement(
        frames, teams, proposals, public_events, dimensions, max_gap
    )
    write_csv(
        args.output / "involvement.csv", ranked, tuple(ranked[0]) if ranked else ()
    )
    manifest["involvement"] = {"measured_ball_seconds": measured, "reach_m": 3.0}
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
