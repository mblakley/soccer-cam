"""Plan a broadcast camera from recorded ball and player observations."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from training.data_prep import game_use
from training.world_model.geometry import game_field_size
from video_grouper.inference.camera_planner import save_camera_path
from video_grouper.inference.experiment_framer import (
    FLOOR,
    NEAR_PX,
    SRC_HFOV,
    PathConfig,
    Rows,
    TrackConfig,
    _diff,
    _l1_problem,
    angle_distance,
    ball_series,
    blank_bounds,
    camera_model_diameter,
    candidate_rows,
    config_from_overrides,
    corroborated_near_rows,
    expected_diameter,
    feet_world,
    infield_player_angles,
    l1_path,
    l1_path_chunked,
    players_center,
    remove_fixed,
    route,
    to_frames,
    track_angles,
    track_ball,
)
from video_grouper.inference.experiment_framer import (
    plan_clip as _plan_clip,
)
from video_grouper.inference.near_detector import NearCanvas

__all__ = [
    "FLOOR",
    "NEAR_PX",
    "SRC_HFOV",
    "PathConfig",
    "Rows",
    "TrackConfig",
    "_diff",
    "_l1_problem",
    "angle_distance",
    "ball_series",
    "blank_bounds",
    "camera_model_diameter",
    "candidate_rows",
    "config_from_overrides",
    "corroborated_near_rows",
    "expected_diameter",
    "feet_world",
    "infield_player_angles",
    "l1_path",
    "l1_path_chunked",
    "players_center",
    "remove_fixed",
    "route",
    "to_frames",
    "track_angles",
    "track_ball",
    "load_dense_half",
    "load_observations",
    "plan_clip",
]


def plan_clip(
    obs,
    near,
    g_start,
    g_end,
    *,
    hybrid=True,
    track_cfg=TrackConfig(),
    path_cfg=PathConfig(),
    field_size=None,
    override_rows=None,
    camera_model=None,
    near_canvas=None,
    recover_camera_track=False,
    reference_projection=False,
):
    """Resolve historical game metadata, then invoke the shared service engine."""
    return _plan_clip(
        obs,
        near,
        g_start,
        g_end,
        hybrid=hybrid,
        track_cfg=track_cfg,
        path_cfg=path_cfg,
        field_size=field_size
        if field_size is not None
        else game_field_size(obs.get("game", "")),
        override_rows=override_rows,
        camera_model=camera_model,
        near_canvas=near_canvas,
        recover_camera_track=recover_camera_track,
        reference_projection=reference_projection,
    )


def load_dense_half(half_dir, game_id):
    """Observations of a half from a dense acquisition: ``source.json``, ``result.json`` and
    contiguous ``blocks/frames-NNNNNN.npz`` (512 decoded frames each; ball and person rows
    on every ``stride``-th frame). Frames are global (``global_offset`` + clip frame)."""
    half_dir = Path(half_dir)
    src = json.loads((half_dir / "source.json").read_bytes())
    res = json.loads((half_dir / "result.json").read_bytes())
    if (
        src["time_base"] != "1/150000"
        or src["stride"] != 4
        or res["verified_source_sha"] != src["source_sha_expected"]
    ):
        raise ValueError("Unexpected dense acquisition receipt")
    width, height = src["dimensions"]
    pts, balls, boxes = [], [], []
    for block in sorted((half_dir / "blocks").glob("frames-*.npz")):
        if block.name != f"frames-{len(pts):06d}.npz":
            raise ValueError(f"Blocks are not contiguous at {block.name}")
        with np.load(block) as data:
            index = data["person_index"]
            if len(data["ball"]) != len(index) - 1 or index[-1] != len(data["people"]):
                raise ValueError(f"Malformed block {block.name}")
            pts.extend(data["pts"].tolist())
            balls.extend(data["ball"].tolist())
            people = data["people"] / [width, height, width, height]
            boxes.extend(
                people[a:b].tolist() for a, b in zip(index[:-1], index[1:], strict=True)
            )
    if (
        len(pts) != src["frames"]
        or len(balls) != res["updates"]
        or np.any(np.diff(pts) <= 0)
    ):
        raise ValueError("Incomplete dense acquisition")
    stride = src["stride"]
    frames = np.asarray([src["global_offset"] + stride * i for i in range(len(balls))])
    seconds = np.asarray(pts, dtype=float) / 150000
    return {
        "width": width,
        "height": height,
        "game": game_id,
        "frames": frames,
        "times": seconds[::stride][: len(balls)] - seconds[0],
        "frame_times": seconds - seconds[0],
        "global_offset": src["global_offset"],
        "balls": balls,
        "player_boxes": boxes,
        "field": (np.asarray(src["field"], dtype=float) / [width, height])
        .ravel()
        .tolist(),
    }


def load_observations(path):
    data = json.loads(Path(path).read_bytes())
    win = data["windows"][0]
    frames = np.asarray(win["frames"])
    times = (frames - frames[0]) * win["frame_step_s"] / max(1, frames[1] - frames[0])
    if "source_times" in win and len(win["source_times"]) >= frames[-1] - frames[0] + 1:
        st = np.asarray(win["source_times"])
        times = st[frames - frames[0]]
    return {
        "width": data["width"],
        "height": data["height"],
        "game": data["game"],
        "frames": frames,
        "times": times,
        "balls": win["balls"],
        "player_boxes": win["player_boxes"],
        "field": win["field"],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--observations", type=Path, help="observation json (windows[0])")
    src.add_argument(
        "--dense-half", type=Path, help="dense acquisition dir of one half"
    )
    p.add_argument("--game-id", default="")
    p.add_argument(
        "--game-json",
        type=Path,
        help="the game's game.json (or registry entry): its field_size_m, when recorded, "
        "is the field size; otherwise the age group's prior from --game-id",
    )
    p.add_argument(
        "--near", type=Path, help="near-band rows json {frame: [[x,y,score],...]}"
    )
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--end", type=int, required=True)
    p.add_argument("--arm", choices=("hybrid", "b"), default="hybrid")
    p.add_argument("--recover-camera-track", action="store_true")
    p.add_argument("--reference-projection", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--camera-calibration",
        type=Path,
        help="camera-calibration report json (its pose_ideal for --game-id): the camera "
        'model for path zoom_size_source "camera_model"',
    )
    p.add_argument(
        "--config",
        type=Path,
        help='json {"track": {...}, "path": {...}}: TrackConfig / PathConfig field overrides',
    )
    args = p.parse_args()
    if args.dense_half and not args.game_id:
        p.error("--dense-half needs --game-id (it names the game for its field size)")
    named = (args.game_id, args.dense_half, args.observations)
    game_use.require([what for what in named if what])
    track_cfg, path_cfg = config_from_overrides(
        json.loads(args.config.read_bytes()) if args.config else {}
    )
    obs = (
        load_dense_half(args.dense_half, args.game_id)
        if args.dense_half
        else load_observations(args.observations)
    )
    if obs.get("game"):
        game_use.require(obs["game"])
    near = near_canvas = None
    game_bytes = args.game_json.read_bytes() if args.game_json else None
    if args.arm == "hybrid":
        if args.near is None:
            p.error("--arm hybrid needs --near")
        artifact = json.loads(args.near.read_bytes())
        near = artifact["rows"]
        near_canvas = NearCanvas.from_artifact(artifact, (obs["width"], obs["height"]))
        if near_canvas is not None and (
            (obs.get("game") and artifact["game"] != obs["game"])
            or (
                game_bytes is not None
                and artifact["game_json_sha256"]
                != hashlib.sha256(game_bytes).hexdigest()
            )
        ):
            p.error("calibrated Near detections come from a different game record")
    record = json.loads(game_bytes) if game_bytes is not None else None
    camera_model = None
    if args.camera_calibration:
        from training.world_model.ray_track import RayGround  # noqa: PLC0415

        camera_model = RayGround.from_calibration(
            args.camera_calibration, obs.get("game", ""), obs["width"], obs["height"]
        ).model
    commands, diag, track = plan_clip(
        obs,
        near,
        args.start,
        args.end,
        hybrid=args.arm == "hybrid",
        track_cfg=track_cfg,
        path_cfg=path_cfg,
        field_size=game_field_size(obs.get("game", ""), record),
        camera_model=camera_model,
        near_canvas=near_canvas,
        recover_camera_track=args.recover_camera_track,
        reference_projection=args.reference_projection,
    )
    diag["config"] = {"track": asdict(track_cfg), "path": asdict(path_cfg)}
    if near_canvas is not None:
        diag["near_canvas"] = artifact["canvas"]
    args.output.mkdir(parents=True, exist_ok=True)
    save_camera_path(
        args.output / "camera_path.json",
        commands,
        g_start=args.start,
        src_w=obs["width"],
        src_h=obs["height"],
        fps=diag["fps"],
    )
    (args.output / "diagnostics.json").write_text(
        json.dumps(diag, indent=1), encoding="utf-8"
    )
    (args.output / "track.json").write_text(json.dumps(track), encoding="utf-8")
    print(json.dumps(diag), flush=True)


if __name__ == "__main__":
    main()
