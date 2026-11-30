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
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
from dataclasses import replace
from pathlib import Path
from typing import Any, BinaryIO, cast

import numpy as np
from pydantic import BaseModel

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
from video_grouper.inference.world_geometry import build_field_geometry
from video_grouper.pipeline import register_step
from video_grouper.pipeline.base import PipelineStep, StepContext
from video_grouper.pipeline.manifest import PipelineManifest
from video_grouper.pipeline.steps.licensed_model import (
    acquire_licensed_model,
    embedded_selector,
    payload_key,
)

logger = logging.getLogger(__name__)


class BallSelectStepConfig(BaseModel):
    # The exported listwise selector (selector_net_npz/1). The learned emission is
    # part of the champion stack. When this is unset, the selector shipped inside
    # the detector model that produced the candidates is used (see
    # _resolve_selector); running with no selector at all is a hard error, never
    # an unlearned fallback. A path set here always wins.
    select_model_path: str | None = None
    # Champion replay config (held-out validated): learned emission + static
    # hybrid, physics transitions, aerial bridge, out-of-bounds pin.
    select_emission_weight: float = 1.0
    select_pnone_scale: float = 1.0
    # Depression-conditioned far-hold: when the frame's top candidate is far
    # (small depression angle below the leveled horizon, from the camera
    # orientation the field polygon implies), the tracker holds it longer before
    # taking a miss — full select_pnone_far_scale at depr <= far_deg, ramping
    # linearly to select_pnone_scale at depr >= near_deg. Off while
    # near_deg <= far_deg (flat select_pnone_scale).
    select_pnone_far_scale: float = 1.0
    select_pnone_depr_far_deg: float = 0.0
    select_pnone_depr_near_deg: float = 0.0
    select_src_hfov_deg: float = 180.0  # stitched panorama span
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


def _miss_costs(
    frames: list[list[Candidate]],
    probs: np.ndarray,
    polygon: np.ndarray,
    art: dict,
    cfg: BallSelectStepConfig,
) -> list[float]:
    """Per-frame miss cost = scale * w * -log(p_none), with the scale raised
    toward ``select_pnone_far_scale`` when the top candidate is far (see
    ``BallSelectStepConfig.select_pnone_far_scale``)."""
    w = cfg.select_emission_weight
    base = [w * -np.log(max(float(probs[i, -1]), 1e-6)) for i in range(len(frames))]
    hold = (
        cfg.select_pnone_depr_near_deg > cfg.select_pnone_depr_far_deg
        and cfg.select_pnone_far_scale != cfg.select_pnone_scale
    )
    if not hold:
        return [float(cfg.select_pnone_scale * b) for b in base]
    from video_grouper.inference.cylindrical_view import (
        pixel_depression_deg,
        polygon_leveling_rotation,
    )

    src_w, src_h = art.get("src_w"), art.get("src_h")
    if not src_w or not src_h:
        raise RuntimeError(
            "select: the far-hold needs src_w/src_h in the candidates artifact — "
            "re-run ball_detect, or disable the hold "
            "(select_pnone_depr_near_deg <= select_pnone_depr_far_deg)."
        )
    src_w, src_h = int(src_w), int(src_h)
    r_cw = polygon_leveling_rotation(polygon, src_w, src_h, cfg.select_src_hfov_deg)
    if r_cw is None:
        raise RuntimeError(
            "select: could not derive the camera orientation from the field "
            "polygon for the far-hold — fix field_detect's output, or disable "
            "the hold (select_pnone_depr_near_deg <= select_pnone_depr_far_deg)."
        )
    span = cfg.select_pnone_depr_near_deg - cfg.select_pnone_depr_far_deg
    out = []
    for i, fr in enumerate(frames):
        scale = cfg.select_pnone_scale
        if fr:
            top = fr[int(np.argmax(probs[i, : len(fr)]))]
            depr = pixel_depression_deg(
                top.x, top.y, r_cw, src_w, src_h, cfg.select_src_hfov_deg
            )
            wf = min(max((cfg.select_pnone_depr_near_deg - depr) / span, 0.0), 1.0)
            scale += (cfg.select_pnone_far_scale - cfg.select_pnone_scale) * wf
        out.append(float(scale * base[i]))
    return out


def _run_selection(
    detections_path: str,
    polygon_path: str,
    output_json_path: str,
    cfg: BallSelectStepConfig,
    selector: str | BinaryIO | None = None,
    diag: dict | None = None,
) -> int:
    """Select the ball per frame. ``selector`` (a path or an open .npz file)
    defaults to ``cfg.select_model_path``. ``diag`` (evaluation only), when
    given, receives ``picked``: ``{source frame: selector probability of the
    candidate the tracker chose}`` for the frames the tracker held a real
    candidate (frames it coasted or bridged are absent)."""
    with open(detections_path, encoding="utf-8") as f:
        art = json.load(f)
    if art.get("schema") not in _ACCEPTED_SCHEMAS:
        raise RuntimeError(
            f"select: {detections_path} is not a candidates/2 (or legacy "
            "candidates/1) artifact "
            f"(got {art.get('schema')!r}) — re-run ball_detect."
        )
    with open(polygon_path, encoding="utf-8") as f:
        polygon = np.asarray(json.load(f)["polygon"], float)
    geom = build_field_geometry(polygon)
    if not geom.valid:
        raise RuntimeError(
            "select: could not fit a field-plane homography from the polygon — "
            "selection runs in world meters and requires a valid 10-point field "
            "outline (fix field_detect's output)."
        )

    by_g = {int(g): rows for g, rows in art["frames"].items()}
    ef = sorted(by_g)
    if not ef:
        raise RuntimeError("select: candidates artifact has no frames")
    frames = [_rows_to_candidates(by_g[g], cfg.select_use_blob_size) for g in ef]
    gaps = [1] + [ef[i] - ef[i - 1] for i in range(1, len(ef))]

    net = load_selector(selector if selector is not None else cfg.select_model_path)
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
    miss_costs = _miss_costs(frames, probs, polygon, art, cfg)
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
    if diag is not None:
        picked = {}
        for i, (x, y) in sel.items():
            fr = frames[i]
            if fr:
                j = int(np.argmin([(c.x - x) ** 2 + (c.y - y) ** 2 for c in fr]))
                picked[int(ef[i])] = float(probs[i, j])
        diag["picked"] = picked
    sel = bridge_aerial_gaps(sel, geom, frame_gaps=gaps, config=rr_cfg)
    track = kalman_smooth(sel, geom)

    # Dense per-source-frame trajectory from frame 0 (the plan_camera contract).
    g_end = int(ef[-1]) + 1
    traj = upsample_track(track, ef, 0, g_end, max_gap=cfg.select_max_gap_frames)
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(traj, f)
    return sum(1 for p in traj if p is not None)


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

        populated = await asyncio.to_thread(
            _run_selection,
            detections_path,
            cast(str, polygon_path),
            str(trajectory_path),
            self.config,
            await self._resolve_selector(detections_path, ctx),
        )
        logger.info(
            "select: wrote trajectory with %d populated frames to %s",
            populated,
            trajectory_path,
        )
        manifest.put("trajectory_path", str(trajectory_path))
        return True

    async def _resolve_selector(
        self, detections_path: str, ctx: StepContext
    ) -> str | BinaryIO:
        """The selector to use: ``select_model_path`` if set, else the one shipped
        inside the detector model recorded in the candidates artifact.

        A licensed model's selector comes from memory when ``ball_detect`` ran in
        this process; otherwise (a restart from this step) the same model version
        is licensed again. It is never written to disk.
        """
        if self.config.select_model_path:
            return self.config.select_model_path
        with open(detections_path, encoding="utf-8") as f:
            model = json.load(f).get("model") or {}
        source = model.get("source")
        data: bytes | None = None
        if source == "licensed":
            data = ctx.model_payloads.get(payload_key(model["key"], model["version"]))
            if data is None:
                data = await asyncio.to_thread(self._relicense_selector, model, ctx)
        elif source == "path":
            data = await asyncio.to_thread(_selector_from_model_file, model["path"])
        if data is None:
            raise RuntimeError(
                "select: no selector available. Set select_model_path to an "
                "exported selector (training.cli.export_ball_selector), or use a "
                "detector model that ships one."
            )
        return io.BytesIO(data)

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
    import onnxruntime as ort

    session: Any = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    return embedded_selector(session)


register_step(BallSelectStep.name, BallSelectStep, BallSelectStepConfig)
