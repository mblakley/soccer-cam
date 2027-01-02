"""Bind the shared clip framer to Homegrown's recording artifacts."""

from __future__ import annotations

import json
from hashlib import sha256
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from video_grouper.inference.camera_planner import save_camera_path
from video_grouper.inference.field_size import (
    FORMATS,
    FieldSize,
    ball_for_length,
)
from video_grouper.inference.near_detector import NearCanvas
from video_grouper.inference.world_geometry import polygon_sha256
from video_grouper.utils.atomic_json import write_json

PLANNED_CLIP_KEY = "clip_framer_camera_path"
SOURCE_HFOV_DEG = 180.0
# The view of the film. The closer one shows 32 m of field around the ball, far play at mid-height, play near the
# camera in the lower half with the players behind it in view, and nothing from outside the recording.
CLOSER_VIEW = {
    "view_width_m": 32.0,
    "lens_min_deg": 22.0,
    "lens_max_deg": 54.0,
    "max_blank": 0.0,
    "blank_margin_deg": 0.5,
    "tilt_aim": 0.0,
    "tilt_aim_near": -0.25,
    "tilt_dead_zone": 0.1,
}
WIDER_VIEW = {"view_width_m": 45.0, "lens_min_deg": 36.0}
# With fewer recorded pixels across the picture than this, the closer view is too soft.
MIN_PIXELS_ACROSS = 900


class ClipFramerSettings(BaseModel):
    select_clip_framer: bool | None = None
    # The size of the field. What a person said for the recording (pipeline/field_setup.py) comes first, then a
    # size kept with the outline, then the format. There is no default: a size is never assumed.
    select_field_size_m: dict[str, Any] | None = None
    select_framer_field_format: Literal["11v11", "9v9", "7v7", "small"] | None = None
    # The person chose to go on without a size: the field is taken as full size.
    select_without_field_size: bool = False
    select_framer_fps: float | None = Field(default=None, gt=0)
    select_framer_global_offset: int = Field(default=0, ge=0)
    select_framer_observation_start: int = Field(default=0, ge=0)
    select_framer_observation_end: int | None = Field(default=None, gt=0)
    select_framer_start: int = Field(default=0, ge=0)
    select_framer_end: int | None = Field(default=None, gt=0)
    select_framer_context_path: str | None = None
    select_framer_context_sha256: str | None = None
    # "auto" is the closer view when the recording has the pixels for it, else the wider one.
    select_framer_view: Literal["auto", "closer", "wider"] = "auto"
    # PathConfig values that replace those of the view, to compare framings. None keeps them.
    select_framer_path: dict[str, float] | None = None
    # A ball far from all players is doubted: "anywhere", or only when it is "beside_the_field". The second keeps
    # long and cleared balls that the first gives up.
    select_framer_doubt_far_balls: Literal["anywhere", "beside_the_field"] = "anywhere"
    # For the Hare pointer only: a weak find the track comes to afresh, or one outside the field without a strong
    # score, is taken up only if it is confirmed; until then the last place is kept.
    select_framer_confirm_finds: bool = False
    # Where the chosen track leaves the field and is found again at the same place, the camera stays there.
    select_framer_hold_exits: bool = False


def view_for_recording(view: str, width: int) -> dict:
    """The camera values of a view, for a recording ``width`` pixels wide."""
    across = CLOSER_VIEW["lens_min_deg"] / SOURCE_HFOV_DEG * width
    if view == "wider" or (view == "auto" and across < MIN_PIXELS_ACROSS):
        return WIDER_VIEW
    return CLOSER_VIEW


def field_size_for_clip(field: dict, settings: ClipFramerSettings) -> FieldSize:
    field_format = settings.select_framer_field_format
    measured = settings.select_field_size_m or field.get("field_size_m")
    if measured:
        ball_m = (
            FORMATS[field_format].ball_m
            if field_format
            else ball_for_length(float(measured["length"]))
        )
        size = FieldSize(
            float(measured["length"]),
            float(measured["width"]),
            str(measured.get("source") or "measured"),
            ball_diameter_m=float(measured.get("ball_diameter", ball_m)),
        )
        if (
            not np.isfinite([size.length_m, size.width_m, size.ball_diameter_m]).all()
            or min(size.length_m, size.width_m, size.ball_diameter_m) <= 0
        ):
            raise ValueError(
                "clip framer: field size and ball diameter must be positive and finite"
            )
        return size
    source = f"prior:{field_format}"
    if field_format is None:
        if not settings.select_without_field_size:
            raise ValueError("clip framer: the size of the field is not known")
        field_format, source = "11v11", "prior:11v11 (no size given)"
    prior = FORMATS[field_format]
    return FieldSize(*prior.nominal, source, prior.length, prior.width, prior.ball_m)


def _normalized_box(box: list[float], width: int, height: int) -> list[float]:
    x1, y1, x2, y2 = box[:4]
    return [x1 / width, y1 / height, x2 / width, y2 / height]


def _normalized_ball(row: list[float], width: int, height: int) -> list[float]:
    x, y, score = row[:3]
    size = row[3] if len(row) > 3 and row[3] is not None else 0.0
    # Both published B collectors saved normalized float32 top-12 evidence.
    return np.asarray([x / width, y / height, score, size, 0.0], np.float32).tolist()


def _observations(art: dict, field: dict, settings: ClipFramerSettings):
    width, height = int(art["src_w"]), int(art["src_h"])
    n_frames = int(art["n_frames"])
    fps = settings.select_framer_fps or float(art["fps"])
    if min(width, height, n_frames, fps) <= 0 or not np.isfinite(fps):
        raise ValueError(
            "clip framer: invalid source dimensions, frame count or frame rate"
        )
    start = settings.select_framer_start
    end = settings.select_framer_end or n_frames
    obs_start = settings.select_framer_observation_start
    obs_end = settings.select_framer_observation_end or n_frames
    if not 0 <= obs_start <= start < end <= obs_end <= n_frames:
        raise ValueError("clip framer: invalid camera window or observation context")
    people = art.get("people")
    if not people:
        raise ValueError("clip framer: matching tiled person observations are required")
    tagged = art.get("raw_candidate_frames")
    if tagged is not None and art.get("candidate_sources") != ["B", "Near"]:
        raise ValueError("clip framer: B and Near observations have no source identity")
    source_rows = tagged if tagged is not None else art["frames"]
    if source_rows.keys() != people.keys():
        raise ValueError(
            "clip framer: ball and player observations do not share a frame grid"
        )
    local = [
        int(g) for g in sorted(source_rows, key=int) if obs_start <= int(g) < obs_end
    ]
    if len(local) < 2 or min(np.diff(local)) <= 0:
        raise ValueError("clip framer: expected at least two distinct sampled frames")
    offset = settings.select_framer_global_offset
    frames = np.asarray(local) + offset
    balls, boxes, near = [], [], {}
    for i in local:
        key = str(i)
        rows = source_rows[key]
        b = rows if tagged is None else [row for row in rows if row[4] == 0]
        balls.append([_normalized_ball(row, width, height) for row in b[:12]])
        boxes.append([_normalized_box(box, width, height) for box in people[key]])
        if tagged is not None:
            near[str(i + offset)] = [row[:3] for row in rows if row[4] == 1]
    polygon = field.get("normalized_polygon")
    if polygon is None:
        polygon = np.asarray(field["polygon"], dtype=float) / [width, height]
    obs = {
        "width": width,
        "height": height,
        "frames": frames,
        "times": frames / fps,
        "field": polygon,
        "balls": balls,
        "player_boxes": boxes,
    }
    return obs, near, start, end, n_frames, fps


def _read_context(art: dict, field: dict, settings: ClipFramerSettings, obs: dict):
    """Load a pinned detector cache that covers play outside the edited clip."""
    path = settings.select_framer_context_path
    if path is None:
        raise ValueError("clip framer: expected a context cache path")
    raw = Path(path).read_bytes()
    digest = sha256(raw).hexdigest()
    if digest != (settings.select_framer_context_sha256 or "").lower():
        raise ValueError(
            "clip framer: cached wider observations do not match their digest"
        )
    context = json.loads(raw)
    header = {
        "schema": "clip-framer-context/1",
        "source_sha256": art["input_binding"]["video_sha256"],
        "field_sha256": polygon_sha256(np.asarray(field["polygon"], dtype=float)),
        "observation_profile": art.get("observation_profile"),
        "ball_model_sha256": art["model"]["sha256"],
        "person_model_sha256": art["model"]["evidence_sha256"]["person"],
        "near_checkpoint_sha256": art.get("near_checkpoint_sha256"),
    }
    if any(context.get(key) != value for key, value in header.items()):
        raise ValueError(
            "clip framer: wider observations belong to another source or model"
        )
    cached = context["observations"]
    if (cached["width"], cached["height"]) != (obs["width"], obs["height"]):
        raise ValueError(
            "clip framer: wider observations use different source dimensions"
        )
    frames = np.asarray(cached["frames"])
    times = np.asarray(cached["times"], dtype=float)
    if (
        not np.issubdtype(frames.dtype, np.integer)
        or frames.ndim != 1
        or times.shape != frames.shape
        or not len(frames)
        or np.any(np.diff(frames) <= 0)
        or np.any(np.diff(times) <= 0)
        or not np.isfinite(times).all()
        or len(cached["balls"]) != len(frames)
        or len(cached["player_boxes"]) != len(frames)
        or not np.isin(obs["frames"], frames).all()
    ):
        raise ValueError(
            "clip framer: invalid frame grid or incomplete clip observation context"
        )
    return cached | {"frames": frames, "times": times}, context["near"], digest


# A hole of the track no longer than this is bridged by a straight line between its finds.
FILL_BRIDGE_S = 1.0


def _bridged(track: dict, finds: dict, offset: int, length: int, fps: float):
    """``(length, 2)``: the places of ``track`` that are on a find, and the straight lines over short holes."""
    seen = []
    for frame, xy in zip(track["frames"], track["ball_xy"], strict=True):
        if xy is None:
            continue
        rows = finds[str(int(frame) - offset)]
        # the framer moves a find a little when it smooths; a bridged look has none near it
        if any(np.hypot(r[0] - xy[0], r[1] - xy[1]) <= 30 for r in rows):
            seen.append((int(frame), np.asarray(xy, float)))
    path = np.full((length, 2), np.nan)
    limit = round(FILL_BRIDGE_S * fps)
    for i, (t, xy) in enumerate(seen):
        path[t] = xy
        if i and t - seen[i - 1][0] <= limit:
            s, before = seen[i - 1]
            share = np.linspace(0, 1, t - s + 1)[:, None]
            path[s : t + 1] = (1 - share) * before + share * xy
    return path


def empty_places(
    track: dict, finds: dict, other: dict, other_finds: dict, offset: int, fps: float
) -> dict[int, tuple[float, float]]:
    """Where the ``other`` track is at the looks at which ``track`` has no place."""
    looks = [int(frame) for frame in track["frames"]]
    length = max(looks) + 1
    mine = _bridged(track, finds, offset, length, fps)
    theirs = _bridged(other, other_finds, offset, length, fps)
    return {
        t: (float(theirs[t][0]), float(theirs[t][1]))
        for t in looks
        if np.isnan(mine[t][0]) and not np.isnan(theirs[t][0])
    }


def solve_clip_framer(
    art: dict, field_path: str, trajectory_path: Path, settings: ClipFramerSettings
) -> Path:
    from video_grouper.inference.experiment_framer import (
        config_from_overrides,
        plan_clip,
    )

    field = json.loads(Path(field_path).read_bytes())
    obs, near, start, end, n_frames, fps = _observations(art, field, settings)
    context_sha256 = None
    if settings.select_framer_context_path:
        obs, near, context_sha256 = _read_context(art, field, settings, obs)
    reference = art.get("observation_profile") == "legacy_reference"
    view = WIDER_VIEW
    if not reference:  # that profile repeats an older result exactly
        view = view_for_recording(settings.select_framer_view, obs["width"])
    doubt = settings.select_framer_doubt_far_balls
    # The Hare pointer's finds were counted with the second form; it holds for them unless another is asked for.
    if (
        "hare" in art
        and "select_framer_doubt_far_balls" not in settings.model_fields_set
    ):
        doubt = "beside_the_field"
    only_beside = not reference and doubt == "beside_the_field"
    track_cfg, path_cfg = config_from_overrides(
        {
            "track": {
                "angular_link": True,
                "great_circle": True,
                "angular_scale_gaps_by_size": True,
                "play_zone_cost": 2.5,
                "play_lonely_deg": 12.0,
                "play_center_deg": 30.0,
                "play_zone_kth": 4,
                "play_zone_scale_by_field": True,
                "play_zone_detector_agreement": True,
                "play_only_beside": only_beside,
                "restart_deg_cost": 0.25,
                "fixed_tight_radius": 0.004,
                "fixed_tight_max_gap_s": 45.0,
                "fixed_wide_pass": False,
            },
            "path": {
                "lens_dead_zone_deg": 1.0,
                "lens_smooth": [2.0, 80.0, 800.0],
                "relax_caps_on_failure": True,
                **view,
                **(settings.select_framer_path or {}),
            },
        }
    )
    offset = settings.select_framer_global_offset
    options = {
        "hybrid": bool(near),
        "track_cfg": track_cfg,
        "path_cfg": path_cfg,
        "field_size": field_size_for_clip(field, settings),
        "near_canvas": NearCanvas.from_artifact(art, (obs["width"], obs["height"])),
        "recover_camera_track": not reference,
        "reference_projection": reference,
    }

    if settings.select_framer_hold_exits and "hare" in art:
        options["hold_exits"] = True

    if settings.select_framer_confirm_finds and "hare" in art:
        if "hare_finds_frames" not in art:
            raise ValueError(
                "clip framer: confirming finds needs the Hare's own finds in the candidates"
            )
        options["confirm"] = {
            int(frame) + offset: rows
            for frame, rows in art["hare_finds_frames"].items()
        }

    def plan(seen: dict, **more):
        return plan_clip(seen, near, start + offset, end + offset, **options, **more)

    commands, diagnostics, track = plan(obs)
    # The Hare pointer's "-fill" way: where the chosen track has no place, the track chosen from the small
    # model's own finds stands in, and the camera is planned from both.
    if alone := art.get("hare_alone_frames"):
        alone_obs = _observations(art | {"frames": alone}, field, settings)[0]
        other = plan(alone_obs)[2]
        places = empty_places(track, art["frames"], other, alone, offset, fps)
        if places:
            commands, diagnostics, track = plan(obs, put_in=places)
        diagnostics["filled_looks"] = len(places)
    if len(commands) != end - start:
        raise ValueError(
            "clip framer: solver did not cover the requested camera window"
        )
    if context_sha256:
        diagnostics["observation_context_sha256"] = context_sha256
    # Retain every actual source frame. Observational pre-roll and tail exist
    # so the tracker can see across the rendered interval's cut points.
    full_path = [commands[0]] * start + commands + [commands[-1]] * (n_frames - end)
    source_track = np.full((n_frames, 2), np.nan)
    indices = np.asarray(track["frames"]) - offset
    for i, xy in zip(indices, track["ball_xy"], strict=True):
        if xy is not None:
            source_track[i] = xy
    for a, b in pairwise(indices):
        if np.isfinite(source_track[[a, b]]).all():
            source_track[a:b] = np.linspace(
                source_track[a], source_track[b], num=b - a, endpoint=False
            )
    trajectory = [
        row.tolist() if np.isfinite(row).all() else None for row in source_track
    ]
    write_json(str(trajectory_path), trajectory)
    write_json(
        str(trajectory_path.with_name("clip-framer-diagnostics.json")), diagnostics
    )
    write_json(str(trajectory_path.with_name("clip-framer-track.json")), track)
    proposed = trajectory_path.with_name("clip-framer-camera-path.json")
    save_camera_path(
        proposed,
        full_path,
        g_start=0,
        src_w=obs["width"],
        src_h=obs["height"],
        fps=fps,
        center_precision=2 if reference else 1,
    )
    payload = json.loads(proposed.read_bytes())
    payload["experiment_projection"] = reference
    write_json(str(proposed), payload)
    return proposed
