"""Selection step — pick the game ball from the detector's candidates, per frame.

The champion selection stack (validated on held-out games against the viewport
benchmark): context features -> the learned listwise selector (calibrated
P(candidate) / P(none visible)) -> the physics Viterbi
(:func:`video_grouper.inference.ball_tracker.rerank`: static-persistence,
depth-aware measurement noise, aerial bridge, out-of-bounds pin) -> the
constant-velocity Kalman RTS smoother -> dense per-frame upsampling.

Reads the ``ball_detect`` step's candidates artifact (``candidates/2`` rows are
``(x, y, score, size_px)``; legacy ``candidates/1`` 3-tuples still accepted) +
the field polygon, writes ``trajectory.json`` (one ``[x, y]`` row per source
frame, ``null`` when the ball has no estimate — the same contract
``plan_camera`` consumes).
With no configured or embedded selector, use the in-field confidence heuristic.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import io
import json
import logging
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, BinaryIO, cast

import numpy as np

from video_grouper.inference.ball_selector import (
    build_features,
    load_selector,
    pack_frames,
    predict_probs,
)
from video_grouper.inference.ball_tracker import (
    Candidate,
    RerankConfig,
    bridge_aerial_gaps,
    kalman_smooth,
    rerank,
)
from video_grouper.inference.camera_planner import upsample_track
from video_grouper.inference.world_geometry import build_field_geometry, polygon_sha256
from video_grouper.pipeline import register_step
from video_grouper.pipeline.base import PipelineStep, StepContext
from video_grouper.pipeline.manifest import PipelineManifest
from video_grouper.pipeline.steps.clip_framer import (
    PLANNED_CLIP_KEY,
    ClipFramerSettings,
    solve_clip_framer,
)
from video_grouper.pipeline.steps.licensed_model import (
    acquire_licensed_model,
    embedded_selector,
    payload_key,
    selector_digest,
)
from video_grouper.pipeline.steps.render_motion import RenderMotion
from video_grouper.utils.atomic_json import write_json

logger = logging.getLogger(__name__)


def _run_hare_window(
    video_path: str,
    folder: Path,
    track_path: Path,
    polygon_path: str,
    offset: int,
    out_path: Path,
) -> None:
    """:func:`video_grouper.inference.hare_pointer.between` over the chosen path, on the video's own frames."""
    import av

    from video_grouper.inference import hare_pointer
    from video_grouper.inference.ball_detector import (
        chip_decoder,
        decode_thread_count,
        decoded_frames,
    )
    from video_grouper.inference.hare_search import HareSearch, read_manifest
    from video_grouper.inference.model_runtime import open_model

    spec, _ = read_manifest(folder)
    track = json.loads(track_path.read_bytes())
    path = {
        int(t) - offset: (float(xy[0]), float(xy[1]))
        for t, xy in zip(track["frames"], track["ball_xy"], strict=True)
        if xy is not None
    }
    polygon = np.asarray(
        json.loads(Path(polygon_path).read_bytes())["polygon"], np.float32
    )
    open_video = functools.partial(av.open, video_path)
    with contextlib.closing(open_video()) as box:
        stream = box.streams.video[0]
        width, height = stream.codec_context.width, stream.codec_context.height
        fps = float(stream.average_rate or 20)
    search = HareSearch(
        open_model(folder / "hare.onnx", True), spec, polygon, width, height
    )
    chip = chip_decoder(open_video)
    open_frames: Callable[..., Any] = open_video
    conversion, threads = {}, decode_thread_count()
    if chip is not None:
        _, to_bgr, open_frames = chip
        conversion, threads = {"to_bgr": to_bgr}, 0

    def frames(wanted):
        count = 0
        with contextlib.closing(
            decoded_frames(
                open_frames,
                wanted,
                fps,
                thread_count=threads,
                queue_frames=8,
                cpu_resume=open_video if chip else None,
                **conversion,
            )
        ) as reading:
            for frame in reading:
                if frame.bgr is not None:
                    yield count, frame.bgr
                count += 1
        return count

    found = hare_pointer.between(frames, search, path)
    write_json(
        str(out_path), {"frames": {str(t + offset): f for t, f in found.items()}}
    )
    logger.info("select: %d positions between looks", len(found))


class BallSelectStepConfig(ClipFramerSettings):
    # The exported listwise selector (selector_net_npz/1). The learned emission is
    # part of the champion stack. When this is unset, the selector shipped inside
    # the detector model that produced the candidates is used (see
    # _resolve_selector). With neither, use the in-field confidence heuristic.
    select_model_path: str | None = None
    # Champion replay config (held-out validated): learned emission + static
    # hybrid, physics transitions, aerial bridge, out-of-bounds pin.
    select_emission_weight: float = 1.0
    # A Hare model folder: after the clip framer has chosen the path, look once
    # halfway between every two looks, in one crop centred on it, and write the
    # finds to clip-framer-between.json. The path and the camera are not changed.
    select_hare_window_model_path: str | None = None
    select_pnone_scale: float = 1.0
    select_static_w: float = 2.0
    select_phys_sigma_px: float = 5.0
    select_bridge_w: float = 2.0
    select_oob_w: float = 2.0  # EXP-BALL-48: oob0 helped raw-selected but planned-viewport-vs-GT favors 2.0
    # Minimum candidate-pack width. The step auto-expands this to fit the actual
    # per-frame candidate count so it can never truncate candidates; it does NOT
    # affect feature normalization (that is pinned to the training top_k inside
    # build_features).
    select_top_k: int = 24
    # Dense-trajectory upsampling: interpolate between selected samples, but blank
    # gaps longer than this many source frames (play discontinuities).
    select_max_gap_frames: int = 24
    # Pass the detector's per-candidate blob size to the selector features and
    # tracker. OFF: the current selector was trained with size unknown (0), and
    # feeding real sizes measurably lowered ball containment on the labelled
    # games. Turn on only with a selector validated on sized candidates.
    select_use_blob_size: bool = False
    # Emit evidence-gated camera hints from pre-smoothing ball observations.
    select_continuity_recovery: bool = False


# ball_detect writes candidates/2; candidates/1 artifacts from older runs
# still on disk are read too (their rows simply carry no size).
_ACCEPTED_SCHEMAS = ("candidates/2", "candidates/1")


def _rows_to_candidates(rows: list, use_size: bool = False) -> list[Candidate]:
    """Artifact rows -> Candidates. candidates/2 rows are (x, y, score, size_px);
    legacy candidates/1 rows are (x, y, score). ``size_px`` is passed on only
    when ``use_size`` is set; otherwise it stays None, which is how the selector
    was trained and validated (its size feature reads 0 = unknown)."""
    out = []
    for row in rows:
        x, y, s = row[0], row[1], row[2]
        sz = float(row[3]) if use_size and len(row) > 3 and row[3] else None
        out.append(Candidate(x=float(x), y=float(y), score=float(s), size_px=sz))
    return out


def _read_candidates(detections_path: str) -> dict:
    with open(detections_path, encoding="utf-8") as f:
        art = json.load(f)
    if art.get("schema") not in _ACCEPTED_SCHEMAS:
        raise RuntimeError(
            f"select: {detections_path} is not a candidates/2 (or legacy "
            "candidates/1) artifact "
            f"(got {art.get('schema')!r}) — re-run ball_detect."
        )
    return art


def _reference_candidates(
    art: dict, field_path: str, motion_path: str, source_path: str
) -> dict:
    """Return a planning-space copy, keeping the detections file in raw pixels."""
    motion = RenderMotion.load(motion_path, source_path)
    with Path(field_path).open(encoding="utf-8") as field:
        polygon = np.asarray(json.load(field)["polygon"], dtype=np.float64)
    expected = {
        "video_sha256": motion.input_sha256,
        "polygon_sha256": polygon_sha256(polygon),
    }
    binding = art.get("input_binding") or {}
    if {key: binding.get(key) for key in expected} != expected:
        raise ValueError(
            "select: motion and raw detections use different source or field geometry"
        )
    if (art.get("src_w"), art.get("src_h")) != motion.source_size or art.get(
        "n_frames"
    ) != len(motion.frames):
        raise ValueError(
            "select: motion and raw detections disagree on source dimensions or frame count"
        )

    raw = None
    if "raw_candidate_frames" in art:
        from video_grouper.inference.continuity_recovery import attested_raw_frames

        raw = attested_raw_frames(art)
    frames: dict[str, list] = {}
    raw_frames: dict[str, list] = {}
    people = art.get("people")
    moved_people: dict[str, list] = {}
    alone = art.get("hare_alone_frames")
    moved_alone: dict[str, list] = {}
    small = art.get("hare_finds_frames")
    moved_small: dict[str, list] = {}
    for index, rows in art["frames"].items():
        g = int(index)
        if not 0 <= g < len(motion.frames):
            raise ValueError(
                f"select: raw detections refer to invalid source frame {g}"
            )
        moved: list = []
        frames[index] = moved
        groups = [(rows, moved)]
        if raw is not None:
            moved_raw: list = []
            raw_frames[index] = moved_raw
            groups.append((raw[index], moved_raw))
        if alone is not None:
            moved_alone[index] = []
            groups.append((alone[index], moved_alone[index]))
        if small is not None:
            moved_small[index] = []
            groups.append((small[index], moved_small[index]))
        boxes = people.get(index, []) if people is not None else []
        if people is not None:
            moved_people[index] = []
        if not boxes and not any(candidates for candidates, _ in groups):
            continue
        mapping = np.asarray(motion.frames[g].sampling_affine)
        inverse = np.linalg.inv(mapping[:, :2])
        size_scale = float(np.sqrt(np.linalg.det(inverse)))
        for candidates, output in groups:
            for row in candidates:
                x, y = (
                    inverse @ (np.asarray(row[:2]) - mapping[:, 2]) + motion.safe_inset
                )
                tail = list(row[2:])
                if len(tail) >= 2 and tail[1] is not None:
                    tail[1] *= size_scale
                output.append([float(x), float(y), *tail])
        for x1, y1, x2, y2 in boxes:
            corners = np.asarray([[x1, y1], [x1, y2], [x2, y1], [x2, y2]])
            mapped = (corners - mapping[:, 2]) @ inverse.T + motion.safe_inset
            moved_people[index].append([*mapped.min(axis=0), *mapped.max(axis=0)])
    referenced = art | {"frames": frames}
    if alone is not None:
        referenced["hare_alone_frames"] = moved_alone
    if small is not None:
        referenced["hare_finds_frames"] = moved_small
    if "raw_candidate_frames" in art:
        referenced["raw_candidate_frames"] = raw_frames if raw is not None else None
    if people is not None:
        referenced["people"] = moved_people
    return referenced


def _run_selection(
    art: dict,
    polygon_path: str,
    output_json_path: str,
    cfg: BallSelectStepConfig,
    selector: str | BinaryIO | None = None,
) -> int:
    """Select the ball per frame. ``selector`` (a path or an open .npz file)
    defaults to ``cfg.select_model_path``."""
    with open(polygon_path, encoding="utf-8") as f:
        polygon = np.asarray(json.load(f)["polygon"], float)
    by_g = {int(g): rows for g, rows in art["frames"].items()}
    ef = sorted(by_g)
    if not ef:
        raise RuntimeError("select: candidates artifact has no frames")
    frames = [_rows_to_candidates(by_g[g], cfg.select_use_blob_size) for g in ef]
    selector = selector if selector is not None else cfg.select_model_path
    n_frames = int(art.get("n_frames", ef[-1] + 1))
    selected: dict[int, tuple[float, float]] | None = (
        {} if cfg.select_continuity_recovery else None
    )
    if selector is None:
        logger.info("select: using in-field score heuristic")
        traj = _heuristic_trajectory(
            frames,
            ef,
            polygon,
            art["src_w"],
            cfg.select_max_gap_frames,
            n_frames,
            selected=selected,
        )
    else:
        logger.info("select: using learned selector")
        # The frame size of the polygon's pixel space (raw source pixels), which
        # the field geometry's panorama fallback needs.
        src_w, src_h = art.get("src_w"), art.get("src_h")
        traj = _learned_trajectory(
            frames,
            ef,
            polygon,
            cfg,
            selector,
            n_frames,
            image_size=(int(src_w), int(src_h)) if src_w and src_h else None,
            selected=selected,
        )
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(traj, f)
    if selected is not None:
        from video_grouper.inference.continuity_recovery import write_recovery

        write_recovery(
            Path(output_json_path).with_name("camera-recovery.json"),
            art=art,
            frames=ef,
            by_frame=by_g,
            selected=selected,
            polygon=polygon,
            trajectory_path=output_json_path,
            polygon_path=polygon_path,
            n_frames=n_frames,
        )
    return sum(1 for p in traj if p is not None)


def _heuristic_trajectory(
    frames: list[list[Candidate]],
    ef: list[int],
    polygon: np.ndarray,
    src_w: int,
    max_gap: int,
    n_frames: int,
    *,
    selected: dict[int, tuple[float, float]] | None = None,
) -> list[tuple[float, float] | None]:
    """Rank in-field scores >= 0.20. Add 0.08 within 3% of the source width of
    the last pick. Interpolate only consecutive picks within max_gap frames.
    A miss or long gap resets the proximity bonus.
    """
    import cv2

    contour = np.asarray(polygon, np.float32)
    traj: list[tuple[float, float] | None] = [None] * n_frames
    previous: Candidate | None = None
    prev_index = 0
    for index, (g, rows) in enumerate(zip(ef, frames, strict=True)):
        gap = g - prev_index
        if gap > max_gap:
            previous = None
        pick = None
        best = -1.0
        for candidate in rows:
            if (
                candidate.score < 0.20
                or cv2.pointPolygonTest(contour, (candidate.x, candidate.y), False) < 0
            ):
                continue
            score = candidate.score
            if (
                previous
                and np.hypot(candidate.x - previous.x, candidate.y - previous.y)
                <= 0.03 * src_w
            ):
                score += 0.08
            if score > best:
                best, pick = score, candidate
        if pick is not None:
            traj[g] = (pick.x, pick.y)
            if selected is not None:
                selected[index] = (pick.x, pick.y)
            if previous is not None:
                for i in range(prev_index + 1, g):
                    t = (i - prev_index) / gap
                    traj[i] = (
                        previous.x + t * (pick.x - previous.x),
                        previous.y + t * (pick.y - previous.y),
                    )
        previous, prev_index = pick, g
    return traj


def _learned_trajectory(
    frames: list[list[Candidate]],
    ef: list[int],
    polygon: np.ndarray,
    cfg: BallSelectStepConfig,
    selector: str | BinaryIO,
    n_frames: int,
    image_size: tuple[int, int] | None = None,
    *,
    selected: dict[int, tuple[float, float]] | None = None,
) -> list[tuple[float, float] | None]:
    geom = build_field_geometry(polygon, image_size=image_size)
    if not geom.valid:
        raise RuntimeError(
            "select: could not fit a field-plane homography from the polygon — "
            "selection runs in world meters and requires a valid 10-point field "
            "outline (fix field_detect's output)."
        )

    gaps = [1] + [ef[i] - ef[i - 1] for i in range(1, len(ef))]

    net = load_selector(selector)
    feats = [x[:, net.keep] for x in build_features(frames, geom, ef=ef)]
    # The pack width must fit EVERY frame's candidate count. If select_top_k is
    # below it, pack_frames silently TRUNCATES candidates while the priors below
    # are sliced by the full candidate count (len(fr)) -> a priors row shorter
    # than the frame's candidates, which misaligns / overruns the emission in
    # rerank. build_features' feature normalization is pinned to the TRAINING
    # top_k (its own default) and is deliberately independent of this packing
    # width, so expanding to fit here cannot perturb the learned features.
    pack_k = max(cfg.select_top_k, max((len(x) for x in feats), default=1))
    packed, mask = pack_frames(feats, top_k=pack_k)
    probs = predict_probs(net, packed, mask)
    w = cfg.select_emission_weight
    priors = [
        w * -np.log(np.maximum(probs[i, : len(fr)], 1e-6)) if fr else np.zeros(0)
        for i, fr in enumerate(frames)
    ]
    miss_costs = [
        float(cfg.select_pnone_scale * w * -np.log(max(float(probs[i, -1]), 1e-6)))
        for i in range(len(frames))
    ]
    rr_cfg = replace(
        RerankConfig(),
        alpha=0.0,
        static_w=cfg.select_static_w,
        motion_w=0.0,
        phys_sigma_px=cfg.select_phys_sigma_px,
        bridge_w=cfg.select_bridge_w,
        oob_w=cfg.select_oob_w,
    )
    sel = rerank(
        frames,
        geom,
        frame_gaps=gaps,
        priors=priors,
        miss_costs=miss_costs,
        config=rr_cfg,
    )
    if selected is not None:
        selected.update(sel)
    sel = bridge_aerial_gaps(sel, geom, frame_gaps=gaps, config=rr_cfg)
    track = kalman_smooth(sel, geom)

    # Dense per-source-frame trajectory from frame 0 (the plan_camera contract).
    return upsample_track(track, ef, 0, n_frames, max_gap=cfg.select_max_gap_frames)


class BallSelectStep(PipelineStep[BallSelectStepConfig]):
    name = "ball_select"
    config_model = BallSelectStepConfig
    consumes = ("detections_path",)
    produces = ("trajectory_path",)
    runtime = "service"
    requires = ("cv2",)
    resources = ()

    async def run(self, manifest: PipelineManifest, ctx: StepContext) -> bool:
        detections_path = cast(str, manifest.get("detections_path"))
        in_path = Path(cast(str, manifest.get("input_path")))
        trajectory_path = in_path.with_name("trajectory.json")
        polygon_path = manifest.get("field_polygon_path")
        if not polygon_path:
            raise RuntimeError(
                "select: field_polygon_path missing from the manifest — the "
                "selection physics run in world meters and require the "
                "field_detect step's polygon."
            )

        art = await asyncio.to_thread(_read_candidates, detections_path)
        if motion_path := manifest.get("render_motion_path"):
            if self.config.select_framer_context_path:
                raise ValueError(
                    "select: cached wider observations use the original, unstabilized source coordinates"
                )
            art = await asyncio.to_thread(
                _reference_candidates, art, polygon_path, motion_path, str(in_path)
            )
        use_clip_framer = self.config.select_clip_framer
        if use_clip_framer is None:
            use_clip_framer = (
                self.config.select_model_path is None
                and bool(art.get("people"))
                and (
                    art.get("detector_family") == "box_query"
                    or art.get("candidate_sources") == ["B", "Near"]
                )
            )
        if use_clip_framer:
            prepared = await asyncio.to_thread(
                solve_clip_framer,
                art,
                cast(str, polygon_path),
                trajectory_path,
                self.config,
            )
            manifest.put("trajectory_path", str(trajectory_path))
            manifest.put(PLANNED_CLIP_KEY, str(prepared))
            manifest.put(
                "clip_framer_diagnostics_path",
                str(prepared.with_name("clip-framer-diagnostics.json")),
            )
            manifest.put(
                "clip_framer_track_path",
                str(prepared.with_name("clip-framer-track.json")),
            )
            manifest.artifacts.pop("camera_recovery_path", None)
            if folder := self.config.select_hare_window_model_path:
                if manifest.get("render_motion_path"):
                    raise ValueError(
                        "select: the window between looks reads unstabilized video"
                    )
                between_path = prepared.with_name("clip-framer-between.json")
                await asyncio.to_thread(
                    _run_hare_window,
                    str(in_path),
                    Path(folder),
                    prepared.with_name("clip-framer-track.json"),
                    cast(str, polygon_path),
                    self.config.select_framer_global_offset,
                    between_path,
                )
                manifest.put("clip_framer_between_path", str(between_path))
            else:
                manifest.artifacts.pop("clip_framer_between_path", None)
            return True
        manifest.artifacts.pop(PLANNED_CLIP_KEY, None)
        manifest.artifacts.pop("clip_framer_diagnostics_path", None)
        manifest.artifacts.pop("clip_framer_track_path", None)
        populated = await asyncio.to_thread(
            _run_selection,
            art,
            cast(str, polygon_path),
            str(trajectory_path),
            self.config,
            await asyncio.to_thread(
                self._resolve_selector, art.get("model") or {}, ctx
            ),
        )
        logger.info(
            "select: wrote trajectory with %d populated frames to %s",
            populated,
            trajectory_path,
        )
        manifest.put("trajectory_path", str(trajectory_path))
        if self.config.select_continuity_recovery:
            manifest.put(
                "camera_recovery_path", str(in_path.with_name("camera-recovery.json"))
            )
        else:
            manifest.artifacts.pop("camera_recovery_path", None)
        return True

    def _resolve_selector(self, model: dict, ctx: StepContext) -> str | BinaryIO | None:
        """The selector to use: ``select_model_path`` if set, else the one shipped
        inside the detector model recorded in the candidates artifact.

        A licensed model's selector comes from memory when ``ball_detect`` ran in
        this process; otherwise (a restart from this step) the same model version
        is licensed again. It is never written to disk.
        """
        if self.config.select_model_path:
            return self.config.select_model_path
        source = model.get("source")
        data: bytes | None = None
        if source == "licensed" and model.get("has_selector") is not False:
            data = ctx.model_payloads.get(payload_key(model["key"], model["version"]))
            if data is None:
                data = self._relicense_selector(model, ctx)
        elif source == "path":
            if "selector_sha256" not in model:
                raise RuntimeError(
                    "select: local selector identity was not recorded. Run again from "
                    "ball_detect or set select_model_path explicitly."
                )
            digest = model["selector_sha256"]
            if digest is not None:
                data = ctx.model_payloads.get(f"sha256:{digest}")
                if data is None:
                    try:
                        data = _selector_from_model_file(model["path"])
                    except Exception as exc:
                        raise RuntimeError(
                            "select: cannot reopen the original local detector. Restore "
                            "the model or run again from ball_detect."
                        ) from exc
                if data is None or selector_digest(data) != digest:
                    raise RuntimeError(
                        "select: local selector changed. Restore the original model "
                        "or run again from ball_detect."
                    )
        return io.BytesIO(data) if data is not None else None

    def _relicense_selector(self, model: dict, ctx: StepContext) -> bytes | None:
        loaded = acquire_licensed_model(
            self.name,
            model["key"],
            model.get("channel"),
            model.get("pipeline_version"),
            ctx,
        )
        if loaded.version != model["version"]:
            raise RuntimeError(
                f"select: the candidates were made with model version "
                f"{model['version']}, but version {loaded.version} is current now. "
                "Run the recording again from ball_detect."
            )
        return embedded_selector(loaded.session)


def _selector_from_model_file(path: str) -> bytes | None:
    """Read the selector embedded in a local (plaintext) detector model."""
    from video_grouper.inference.model_runtime import open_model

    return embedded_selector(open_model(Path(path), use_gpu=False))


register_step(BallSelectStep.name, BallSelectStep, BallSelectStepConfig)
