"""Detection step — run the selected ball detector on the video.

Wraps :mod:`video_grouper.inference.ball_detector`. Reads ``input_path`` (+ the
``field_detect`` step's polygon), writes a ``candidates/2`` artifact next to it,
and records ``detections_path``. Detection is the expensive step, so it emits the
top-scoring candidates per sampled frame above a low score floor — game-ball
SELECTION happens cheaply downstream in the ``ball_select`` step, where it can be
re-tuned without re-running detection.

Model source — first match wins (same order as ``field_detect``):

- **Community / bring-your-own:** when ``model_path`` is set, load a plaintext
  .onnx from disk. No account required.
- **TTT-licensed:** when ``model_key`` is set, acquire a license from TTT,
  decrypt the artifact in memory, and run inference.
- **Public model (default):** when neither is set, download the openly
  published ball model (``public_model_url`` + pinned ``public_model_sha256``)
  once into ``<storage_path>/model_cache``, verify its SHA-256, and run it.
  Set ``public_model_url`` empty to turn it off.

For box-query models, ``person_model_path`` defaults to the bundled person
detector (``video_grouper/models/person.onnx``) when unset; set
``person_model_path = ""`` to disable person observations.

With the public ball model, a recording is searched the fast way
(``fast_search``, :mod:`video_grouper.inference.hare_pointer`): a small model that
comes with Soccer-Cam searches the whole field, and the ball model reads only
where that points. Where it cannot be used (:func:`_whole_field_reason`), or its
two readings of the recording differ, the ball model searches the whole field.

The artifact records where the model came from (``model``), so ``ball_select``
can find the selector that ships inside the same model version.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import logging
import os
import threading
import time
from collections.abc import Callable
from hashlib import file_digest, sha256
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
from pydantic import BaseModel, Field, field_validator

from video_grouper.inference import execution_report, hare_pointer

# Top-level import: pulls in onnxruntime. In a bundle without the inference
# stack (e.g. the tray bundle) importing this module fails, and register_steps'
# try/except simply omits the step — which is the intended behaviour.
from video_grouper.inference.ball_detector import (
    BoxFormat,
    CandidateRow,
    DetectorConfig,
    DetectorFrame,
    NativeFrameObserver,
    chip_decoder,
    decode_thread_count,
    decoded_frames,
    detect_video_candidates,
    inline_frames,
)
from video_grouper.inference.box_query_checkpoint import (
    BoxQueryCheckpointRequest,
    BoxQueryReplayInvalidated,
)
from video_grouper.inference.detection_progress import DetectionProgress
from video_grouper.inference.detr_detector import (
    DetrBoxDetector,
    is_box_query_model,
)
from video_grouper.inference.hare_mac import CUT_THREADS, open_on_mac
from video_grouper.inference.hare_search import (
    BATCH,
    MODEL_FILES,
    HareSearch,
    bundled_model,
    read_manifest,
)
from video_grouper.inference.hybrid_ball_routing import route_hybrid_rows
from video_grouper.inference.model_runtime import (
    device_identity,
    discard_placement,
    execution,
    measure_placement,
    open_model,
    placement_options,
)
from video_grouper.inference.near_detector import LEGACY_CANVAS, NearBallDetector
from video_grouper.inference.person_tiles import TiledPersonDetector
from video_grouper.inference.phase_detector import persons, resolve_person_model
from video_grouper.inference.world_geometry import build_field_geometry, polygon_sha256
from video_grouper.pipeline import register_step
from video_grouper.pipeline.base import PipelineStep, StepContext
from video_grouper.pipeline.manifest import PipelineManifest
from video_grouper.pipeline.steps.licensed_model import (
    acquire_licensed_model,
    embedded_selector,
    payload_key,
    selector_digest,
)
from video_grouper.pipeline.steps.motion_analysis import (
    MOTION_WORKERS,
    SHARED_MOTION_KEY,
    MotionAnalysisConfig,
    MotionEstimator,
    SharedMotion,
    StabilizationStrength,
)

logger = logging.getLogger(__name__)

# Licensed model key used when opting into a TTT-licensed ball model.
DEFAULT_MODEL_KEY = "ball_detection"

# The openly published ball model (GPL-3.0), pinned by sha256.
PUBLIC_MODEL_URL = (
    "https://github.com/mblakley/soccer-cam/releases/download/"
    "ball-detect-v1.0.0/ball_detect_v1.onnx"
)
PUBLIC_MODEL_SHA256 = "0207b0c170c69efb44c5a5179f52cf92db1bb3f7cc86777b816c4f0dadf8ce30"

# Frames the Hare way's decode thread may hold ahead of its models.
HARE_QUEUE_FRAMES = 16
# The fast way is chosen by itself only for the wide panorama it was measured on.
FAST_SEARCH_MIN_WIDTH = 7680
# The first reading's result, beside the detections until they are written.
FIRST_READING_FILE = ".fast-search-first-reading.npz"
# Beside a recording whose two readings differed: the file it was, so that a run
# stopped during the whole-field search does not try the fast way again.
READINGS_DIFFER_FILE = ".fast-search-readings-differ.json"


class BallDetectStepConfig(BaseModel):
    # First match wins: model_path, then model_key, then the public model.
    #   model_path: load a plaintext .onnx from disk (community / bring-your-own)
    #   model_key:  ask TTT for a license + encrypted artifact (requires sign-in)
    model_key: str | None = None
    model_path: str | None = None
    # The public model; set public_model_url to "" to disable it.
    public_model_url: str = PUBLIC_MODEL_URL
    public_model_sha256: str = PUBLIC_MODEL_SHA256
    # None uses the bundled person model for box-query detectors; "" disables it.
    person_model_path: str | None = None
    near_model_path: str | None = None
    # Search the fast way where it can be used, with the small model that comes
    # with Soccer-Cam. False always searches the whole field with the ball model,
    # which takes several times as long.
    fast_search: bool = True
    # Another small model (a folder with hare.onnx, manifest.json, scorer.json);
    # it is then used for every recording. The ball model reads only the tiles
    # the small model points at, at every 8th frame, and the recording is read
    # twice. ball_select's clip framer then chooses the path, doubting far balls
    # only beside the field unless select_framer_doubt_far_balls says otherwise.
    hare_model_path: str | None = None
    hare_way: Literal["b-hare2s-prev", "b-hare1s-prev-fill"] = "b-hare2s-prev"
    # Only for the Hare way: decode on a thread of its own, a few frames ahead
    # of the models (same pictures, so cached results stay good), which also
    # carries on with the processor if the chip fails midway; and run the Hare
    # model itself on the processor.
    hare_read_ahead: bool = True
    hare_on_processor: bool = False
    # Only for the Hare way: leave out the Hare's crops that lie wholly more
    # than 100 px beyond the field outline (fewer crops a look).
    hare_skip_far_crops: bool = False
    # Some archived acquisitions used only the full-frame person pass.
    person_tiles: bool = True
    observation_profile: Literal["production", "legacy_reference"] = "production"
    box_format: BoxFormat | None = None
    ball_class: int | None = None
    detect_channel: str | None = None  # canary / beta / stable
    detect_pipeline_version: str | None = None
    device: str = "cuda:0"
    cuda_graph: bool = False  # Opt in for a local, fixed-shape box-query model.
    resume_box_query: bool = False  # Reuse raw B rows after an interrupted pass.
    # SAVE FLOOR, not the working threshold: detection is the expensive step, so it
    # writes the raw top-K peaks above this low floor; selection re-weighs them
    # downstream where re-tuning is cheap.
    detect_confidence: float = 0.1
    # Inference runs every Nth source frame. Every frame is still decoded, but
    # only the frames the detector reads are converted to BGR: the heatmap
    # detector stacks each sampled frame with the 2 before it, so at stride 4
    # it reads 3 of every 4; a box detector reads 1. Stride 4 (0.2s @ 20fps),
    # not 8: at stride 8 a kicked/arcing ball travels ~2x as far between candidates,
    # widening the miss-gaps and coarsening the track (the aerial/near-ball failures).
    # ~2x detection cost, but detection is offline post-processing and the tracker
    # features are stride-invariant (meters-per-frame). Mark 2026-07-11.
    detect_frame_interval: int = 4
    # Local index modulo the stride. Original recordings start on phase zero.
    # An extracted clip can choose the phase that preserves its source grid.
    detect_frame_phase: int = Field(default=0, ge=0)
    detect_top_k: int = 24
    detect_min_distance: int = 3
    detect_tile_w: int = 2560
    detect_overlap: int = 256
    # Band geometry: far-side margin above the far touchline (airborne balls) and
    # the optional isotropic band width (cross-camera ball-size normalization;
    # None = native resolution).
    detect_far_margin: float = 400.0
    # Uniform tolerance around ALL field boundaries (end lines behind the goals +
    # dome above the far line) so out-of-play exits — corners popped behind the
    # goal, goal kicks arcing out the top — stay detectable and the OOB/aerial
    # physics can engage. 0 = legacy (far-touchline margin only).
    detect_boundary_margin: float = 0.0
    detect_target_width: int | None = None
    # Decoder frame threads for detection. 0 = automatic: decode ahead with 8
    # threads when inference runs on a GPU, serially on the CPU (where decoding
    # ahead slows the PC's other apps). N > 0 decodes ahead with N threads.
    decode_threads: int = Field(default=0, ge=0)
    # Decode on the graphics chip (d3d11va, Windows) when one is available and the
    # source is 8-bit 4:2:0. The detector sees the same pixels as a CPU decode;
    # otherwise frames are decoded on the CPU.
    hardware_decode: bool = True
    # The runner uses this to distinguish a new requested detector pass from a resume.
    reprocess_key: str | None = None
    reuse_raw_detections: bool = False
    shared_motion_strength: StabilizationStrength | None = None

    @field_validator("public_model_url", "public_model_sha256", mode="before")
    @classmethod
    def _none_is_empty(cls, value: object) -> object:
        # An explicit None is stored as "" so it survives a config save (which
        # drops None values) instead of reverting to the built-in default.
        return "" if value is None else value


def _load_polygon(path: str | None) -> np.ndarray | None:
    if not path:
        return None
    try:
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        logger.warning("detect: field polygon %s unusable (%s)", path, e)
        return None
    poly = payload.get("polygon")
    if not poly or len(poly) < 3:
        return None
    return np.asarray(poly, float)


#: Settings that change where or how fast detection runs, not what it finds.
_RUN_ONLY_SETTINGS = frozenset(
    {
        "reprocess_key",
        "reuse_raw_detections",
        "shared_motion_strength",
        "decode_threads",
        "hardware_decode",
        "device",
        "cuda_graph",
        "resume_box_query",
        "fast_search",  # which way ran shows in hare_model_path
        "hare_read_ahead",
    }
)


def _detector_sha256(cfg: BallDetectStepConfig) -> str:
    """Fingerprint the detection settings a cached result was made with."""
    settings = cfg.model_dump(mode="json", exclude=set(_RUN_ONLY_SETTINGS))
    for option in ("person_model_path", "near_model_path"):
        if settings[option] is None:
            del settings[option]
    if cfg.hare_model_path is None:
        for option in (
            "hare_model_path",
            "hare_way",
            "hare_on_processor",
            "hare_skip_far_crops",
        ):
            del settings[option]
    elif _uses_bundled_model(cfg):
        settings["hare_model_path"] = "bundled"  # wherever Soccer-Cam is installed
    if cfg.observation_profile == "production":
        del settings["observation_profile"]
    if cfg.detect_frame_phase == 0:
        del settings["detect_frame_phase"]
    if cfg.person_tiles or not cfg.person_model_path:
        del settings["person_tiles"]
    return sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


def _model_identity(info: Any) -> dict | None:
    """Which model made a set of candidates: a licensed model's key and
    version, or a local model file's SHA-256. None when that is unknown."""
    if not isinstance(info, dict):
        return None
    if info.get("source") == "licensed" and info.get("key") and info.get("version"):
        identity = {
            "source": "licensed",
            "key": info["key"],
            "version": info["version"],
        }
    elif info.get("source") in {"path", "public"} and info.get("sha256"):
        identity = {"source": info["source"], "sha256": info["sha256"]}
    else:
        return None
    if evidence := info.get("evidence_sha256"):
        identity["evidence_sha256"] = evidence
    if hare := info.get("hare_sha256"):
        identity["hare_sha256"] = hare
    return identity


def _uses_bundled_model(cfg: BallDetectStepConfig) -> bool:
    folder = bundled_model()
    return folder is not None and cfg.hare_model_path == str(folder)


def _video_facts(path: str) -> tuple[int, int, float | None, int]:
    """Width, height, frame rate (None if the file does not say) and about how many frames."""
    from video_grouper.pipeline.steps.render_video import open_render_source

    with open_render_source(path, False) as probe:
        stream = probe.streams.video[0]
        fps = float(stream.average_rate) if stream.average_rate else None
        frames = stream.frames or int(float(probe.duration or 0) / 1e6 * (fps or 0))
        return stream.codec_context.width, stream.codec_context.height, fps, frames


def _whole_field_reason(
    cfg: BallDetectStepConfig, session: Any, model_info: dict, video: Path
) -> str | None:
    """Why this recording cannot be searched the fast way by itself, or None."""
    if not cfg.fast_search:
        return "fast_search is off"
    if model_info.get("sha256") != PUBLIC_MODEL_SHA256:
        return "it was measured with the public ball model only"
    if not _is_box_query_session(session):
        return "the ball model is of another kind"
    if (
        cfg.near_model_path
        or cfg.observation_profile != "production"
        or cfg.detect_frame_phase
    ):
        return "the settings ask for the whole-field search"
    default = BallDetectStepConfig.model_fields["detect_frame_interval"].default
    if cfg.detect_frame_interval != default:
        return f"detect_frame_interval is set to {cfg.detect_frame_interval}"
    if "person" not in _evidence_models(cfg, default_person=True):
        return "there is no person model"
    folder = bundled_model()
    if folder is None:
        return "this copy of Soccer-Cam comes without the small model"
    try:
        read_manifest(folder)
        json.loads((folder / "scorer.json").read_bytes())
    except (OSError, KeyError, ValueError) as exc:
        return f"the small model cannot be used ({exc})"
    try:
        width, _, fps, _ = _video_facts(str(video))
    except Exception as exc:  # noqa: BLE001 - the whole-field search reports what is wrong with it
        return f"the recording's header cannot be read ({exc})"
    if fps is None:
        return "the recording does not say its frame rate"
    if width < FAST_SEARCH_MIN_WIDTH:
        return f"the recording is {width} pixels wide, under {FAST_SEARCH_MIN_WIDTH}"
    with contextlib.suppress(OSError, ValueError):
        differed = json.loads(video.with_name(READINGS_DIFFER_FILE).read_bytes())
        if differed == list(_file_stamp(os.stat(video))):
            return "its two readings differed before"
    return None


def _hare_digests(folder: Path) -> dict[str, str]:
    """The files of the Hare model folder: candidates are reused only from the same ones."""
    return {
        name: sha256((folder / name).read_bytes()).hexdigest() for name in MODEL_FILES
    }


def _matches_cached_input(
    detections: Path,
    source: Path,
    polygon: np.ndarray,
    cfg: BallDetectStepConfig,
    model_info: dict | None,
) -> bool:
    """Reuse candidates only from the same source bytes, field outline,
    detection settings and model version (*model_info*: the model this run
    opened); anything else is replaced by a normal detector run."""
    try:
        raw = json.loads(detections.read_bytes())
        if not isinstance(raw, dict) or raw.get("schema") not in {
            "candidates/1",
            "candidates/2",
        }:
            return False
        binding = raw.get("input_binding")
        if (
            not isinstance(binding, dict)
            or binding.get("polygon_sha256") != polygon_sha256(polygon)
            or binding.get("detector_sha256") != _detector_sha256(cfg)
            or not isinstance(raw.get("frames"), dict)
            or not raw["frames"]
        ):
            return False
        current = _model_identity(model_info)
        if current is None or _model_identity(raw.get("model")) != current:
            return False
        with source.open("rb") as media:
            return (
                binding.get("video_sha256") == file_digest(media, "sha256").hexdigest()
            )
    except (OSError, ValueError):
        return False


def _file_sha256(path: Path) -> str | None:
    try:
        with path.open("rb") as model:
            return file_digest(model, "sha256").hexdigest()
    except OSError:
        return None  # unknown: its candidates are never reused


def _is_box_query_session(session: Any) -> bool:
    if not (hasattr(session, "get_inputs") and hasattr(session, "get_outputs")):
        return False
    return is_box_query_model(session)


def _evidence_models(
    cfg: BallDetectStepConfig, *, default_person: bool = False
) -> dict[str, Path]:
    models: dict[str, Path] = {}
    if cfg.person_model_path is None:
        if default_person and (resolved := resolve_person_model()):
            models["person"] = Path(resolved).resolve()
    elif cfg.person_model_path:
        models["person"] = Path(cfg.person_model_path).resolve()
    if cfg.near_model_path:
        models["near"] = Path(cfg.near_model_path).resolve()
    return models


def _evidence_digests(models: dict[str, Path]) -> dict[str, str]:
    digests = {}
    for role, path in models.items():
        digest = _file_sha256(path)
        if digest is None:
            raise RuntimeError(
                f"detect: cannot read the configured {role} model {path}"
            )
        digests[role] = digest
    return digests


class _SampledEvidence:
    """Optional Near ball and tiled person observations from the same decoded frames."""

    def __init__(
        self,
        polygon: np.ndarray,
        models: dict[str, Path],
        use_gpu: bool,
        *,
        legacy_reference: bool = False,
        person_tiles: bool = True,
    ):
        self.polygon = polygon
        self.legacy_reference = legacy_reference
        self.person_tiles = person_tiles
        self.sessions = {
            role: open_model(path, use_gpu) for role, path in models.items()
        }
        self.person: TiledPersonDetector | None = None
        self.near: NearBallDetector | None = None
        self.people: dict[int, list[list[float]]] = {}
        self.people_pts: dict[int, int] = {}
        self.time_base: tuple[int, int] | None = None
        self.near_rows: dict[int, list[list[float]]] = {}

    def observe(self, frame: DetectorFrame) -> None:
        image = frame.bgr
        if image is None:
            raise RuntimeError("detect: a sampled evidence frame has no pixels")
        height, width = image.shape[:2]
        if "person" in self.sessions:
            if not self.people:
                self.time_base = frame.time_base
            session = self.sessions["person"]
            if self.person_tiles:
                if self.person is None:
                    self.person = TiledPersonDetector(
                        session, self.polygon, width, height
                    )
                boxes = self.person.detect(image)
            else:
                boxes = [list(map(float, box)) for box in persons(image, session)]
            self.people[frame.index] = boxes
            if frame.pts is not None and frame.time_base == self.time_base:
                self.people_pts[frame.index] = frame.pts
        if "near" in self.sessions:
            if self.near is None:
                self.near = NearBallDetector(
                    self.sessions["near"],
                    (width, height),
                    self.polygon,
                    legacy_reference=self.legacy_reference,
                )
            self.near_rows[frame.index] = self.near.detect(image)

    def add_to_artifact(self, artifact: dict, model_info: dict) -> None:
        if self.people:
            artifact["people"] = self.people
            artifact["person_tiles"] = self.person_tiles
            if self.time_base and self.people_pts.keys() == self.people.keys():
                artifact["time_base"] = self.time_base
                artifact["people_pts"] = self.people_pts
        if self.near_rows:
            assert self.near is not None
            artifact["near_checkpoint_sha256"] = self.near.checkpoint_sha256
            artifact["candidate_sources"] = ["B", "Near"]
            if model_info.get("sha256"):
                artifact["candidate_source_sha256"] = [
                    model_info["sha256"],
                    model_info["evidence_sha256"]["near"],
                ]
            canvas = self.near.canvas
            artifact["canvas"] = {
                "mode": "legacy" if canvas is LEGACY_CANVAS else "field_v1",
                "source_size": canvas.source_size,
                "band_rows": canvas.band_rows,
                "content_size": canvas.content_size,
                "size": canvas.size,
            }
            geometry = build_field_geometry(self.polygon, image_size=canvas.source_size)
            # The B collector used for the calibrated hybrid retains its first
            # twelve scores. Keep those original scores for independent votes.
            b_frames = {frame: rows[:12] for frame, rows in artifact["frames"].items()}
            artifact["raw_candidate_frames"] = {
                frame: [(*row, 0) for row in rows]
                + [(*row, None, 1) for row in self.near_rows[int(frame)]]
                for frame, rows in b_frames.items()
            }
            artifact["frames"] = {
                frame: route_hybrid_rows(
                    rows, self.near_rows[int(frame)], geometry, canvas
                )
                for frame, rows in b_frames.items()
            }


def _reference_b_rows(
    rows: list[CandidateRow], width: int, height: int
) -> list[CandidateRow]:
    """Round-trip the archived top-12 normalized float32 B rows to source pixels."""
    best = sorted(rows, key=lambda row: -row[2])[:12]
    size = np.asarray([width, height, 1.0, height])
    stored = (np.asarray(best, dtype=np.float64).reshape(-1, 4) / size).astype(
        np.float32
    )
    return [(x, y, score, box) for x, y, score, box in (stored * size).tolist()]


def _run_detection_with_session(
    video_path: str,
    output_json_path: str,
    session: Any,
    polygon: np.ndarray,
    cfg: BallDetectStepConfig,
    model_info: dict | None = None,
    use_gpu: bool = True,
    on_status: Callable[[dict], None] | None = None,
    *,
    shared_motion_path: Path | None = None,
    on_position: Callable[[int, int, int], None] | None = None,
) -> int:
    """Sync helper: detect against a pre-built session, write the candidates/2 artifact.

    Where the model runs is checked during the run, not only at the end. After
    the first inferred frame the session's profiling trace gives the provider of
    every node (``model_runtime.measure_placement``), so a GPU that was dropped, or that runs
    nothing, is reported minutes into a run that may take a day. Every 100th
    inferred frame and after the run the providers are checked again: a GPU
    provider that fails during the run is replaced by CPU. The first result and
    any change go to ``on_status``; the final one always does, and also goes into
    ``model_info["execution"]`` (and the artifact) with the measured
    ``seconds_per_detected_frame``.
    """
    if cfg.hare_model_path:
        return _run_hare_pointer(
            video_path,
            output_json_path,
            session,
            polygon,
            cfg,
            model_info,
            use_gpu,
            on_status,
            on_position,
        )
    placement: dict | None = None
    placement_checked = False
    reported: bool | None = None  # gpu_fallback as last sent to on_status
    legacy_reference = cfg.observation_profile == "legacy_reference"
    if legacy_reference and not is_box_query_model(session):
        raise ValueError("detect: legacy reference requires a box-query primary model")
    detector_polygon = np.asarray(polygon, np.float32) if legacy_reference else polygon
    evidence_models = _evidence_models(
        cfg, default_person=_is_box_query_session(session)
    )
    evidence = None
    if evidence_models:
        if "near" in evidence_models and not is_box_query_model(session):
            raise ValueError("detect: Near evidence requires a box-query primary model")
        digests = _evidence_digests(evidence_models)
        if model_info is None or model_info.get("evidence_sha256") != digests:
            raise RuntimeError(
                "detect: configured evidence models changed before inference"
            )
        evidence = _SampledEvidence(
            detector_polygon,
            evidence_models,
            use_gpu,
            legacy_reference=legacy_reference,
            person_tiles=cfg.person_tiles,
        )
    motion_cfg = MotionAnalysisConfig(
        stabilization_strength=cfg.shared_motion_strength or "standard",
        request_key=cfg.reprocess_key,
    )
    motion_polygon = np.asarray(polygon, dtype=np.float32)
    estimator = None
    if shared_motion_path is not None:
        try:
            estimator = MotionEstimator(
                motion_polygon, motion_cfg, video_path, phase_workers=MOTION_WORKERS
            )
        except ValueError as exc:
            logger.info("motion analysis: cannot share detection frames: %s", exc)

    def observe(frame, index: int) -> None:
        nonlocal estimator
        if estimator is None:
            return
        try:
            estimator.consume(frame, index)
        except ValueError as exc:
            # The detector supports estimated timestamps in damaged inputs.
            # Leave strict clock handling to the request's motion-analysis step.
            logger.info("motion analysis: cannot use shared source clock: %s", exc)
            estimator = None

    def placement_once() -> dict | None:
        nonlocal placement, placement_checked
        if not placement_checked:
            placement = measure_placement(session)
            placement_checked = True
        return placement

    def checkpoint_execution() -> dict | None:
        if not use_gpu:
            return {"device": "cpu"}
        return device_identity(session, placement_once())

    def progress(n_sampled: int, seconds: float) -> None:
        nonlocal reported
        if n_sampled == 1:
            placement_once()
        status = execution(session, use_gpu, placement)
        if status["providers"] is None or status["gpu_fallback"] == reported:
            return
        reported = status["gpu_fallback"]
        status["seconds_per_detected_frame"] = round(seconds, 3)
        _log_status(status)
        if on_status is not None:
            on_status(status)

    # Keep the original owner if invalid source timing disables observation.
    motion_estimator = estimator
    observer: NativeFrameObserver | None = observe if estimator is not None else None
    checkpoint = None
    if (
        cfg.resume_box_query
        and not legacy_reference
        and model_info is not None
        and model_info.get("source") == "path"
        and model_info.get("sha256")
    ):
        checkpoint = BoxQueryCheckpointRequest(
            Path(output_json_path).with_name(".box-query-checkpoints"),
            sha256(
                json.dumps([_detector_sha256(cfg), cfg.reprocess_key]).encode()
            ).hexdigest(),
            sha256(
                json.dumps(_model_identity(model_info), sort_keys=True).encode()
            ).hexdigest(),
            checkpoint_execution,
        )
    try:
        cands, info = detect_video_candidates(
            Path(video_path),
            session,
            detector_polygon,
            stride=cfg.detect_frame_interval,
            sample_phase=cfg.detect_frame_phase,
            box_format=cfg.box_format,
            ball_class=cfg.ball_class,
            top_k=cfg.detect_top_k,
            threshold=cfg.detect_confidence,
            min_distance=cfg.detect_min_distance,
            tile_w=cfg.detect_tile_w,
            overlap=cfg.detect_overlap,
            far_margin=cfg.detect_far_margin,
            boundary_margin=cfg.detect_boundary_margin,
            target_width=cfg.detect_target_width,
            decode_threads=cfg.decode_threads,
            hardware_decode=cfg.hardware_decode,
            bind_input=True,
            on_progress=progress,
            on_position=on_position,
            on_native_frame=observer,
            on_sampled_frame=evidence.observe if evidence is not None else None,
            box_query_checkpoint=checkpoint,
        )
    finally:
        if motion_estimator is not None:
            motion_estimator.close()
        measure_placement(session)  # ends profiling + deletes its trace if not read
    if legacy_reference:
        cands = {
            frame: _reference_b_rows(rows, info["src_w"], info["src_h"])
            for frame, rows in cands.items()
        }
    artifact = {
        # candidates/2: rows are (x, y, score, size_px) — size feeds the
        # tracker's size-continuity term + selector size features. ball_select
        # accepts candidates/1 3-tuples too (older artifacts on disk).
        "schema": "candidates/2",
        "stride": cfg.detect_frame_interval,
        "src_w": info["src_w"],
        "src_h": info["src_h"],
        "fps": info["fps"],
        "n_frames": info["n_frames"],
        # How much of the video's timing was estimated (damaged camera files).
        "timing": info["timing"],
        "frames": {str(g): rows for g, rows in sorted(cands.items())},
    }
    if legacy_reference or "near" in evidence_models:
        artifact["observation_profile"] = cfg.observation_profile
    if legacy_reference or cfg.detect_frame_phase:
        artifact["sample_phase"] = cfg.detect_frame_phase
    if family := info.get("detector_family"):
        artifact["detector_family"] = family
    if binding := info.get("input_binding"):
        if legacy_reference:
            # The acquisition uses the archive's float32 geometry. Bind the
            # result to the reviewed coordinates supplied by the field step.
            binding = binding | {"polygon_sha256": polygon_sha256(polygon)}
        artifact["input_binding"] = binding | {"detector_sha256": _detector_sha256(cfg)}
    if evidence is not None:
        assert model_info is not None
        evidence.add_to_artifact(artifact, model_info)
    status = execution(session, use_gpu, placement)
    status["seconds_per_detected_frame"] = info.get("seconds_per_detected_frame")
    if cfg.cuda_graph:
        status["cuda_graph_active"] = info.get("cuda_graph_active", False)
    if "box_query_replayed_samples" in info:
        status["box_query_replayed_samples"] = info["box_query_replayed_samples"]
        status["box_query_inferred_samples"] = (
            len(cands) - info["box_query_replayed_samples"]
        )
        status["seconds_per_sample_with_replay"] = info[
            "seconds_per_sample_with_replay"
        ]
    _log_status(status)
    if status["providers"] is not None:
        if model_info is not None:
            model_info["execution"] = status
        if on_status is not None:
            on_status(status)
    if model_info:
        artifact["model"] = model_info
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(artifact, f)
    if (
        estimator is not None
        and shared_motion_path is not None
        and (binding := info.get("input_binding"))
    ):
        motion = estimator.finish(binding["video_sha256"])
        if len(motion.frames) != info["n_frames"]:
            raise ValueError(
                "motion analysis: detector frame count differs from shared track"
            )
        SharedMotion(
            config=motion_cfg,
            polygon_sha256=polygon_sha256(motion_polygon),
            motion=motion,
        ).write(shared_motion_path)
    return len(cands)


def _run_hare_pointer(
    video_path: str,
    output_json_path: str,
    session: Any,
    polygon: np.ndarray,
    cfg: BallDetectStepConfig,
    model_info: dict | None,
    use_gpu: bool,
    on_status: Callable[[dict], None] | None,
    on_position: Callable[[int, int, int], None] | None,
) -> int:
    """:mod:`video_grouper.inference.hare_pointer` over one video, as a candidates/2 artifact."""
    import av

    if not is_box_query_model(session):
        raise ValueError("detect: the Hare pointer needs a box-query ball model")
    if cfg.near_model_path:
        raise ValueError("detect: the Hare pointer does not take a Near model")
    person_path = _evidence_models(cfg, default_person=True).get("person")
    if person_path is None:
        raise ValueError("detect: the Hare pointer needs the person model")
    folder = Path(cast(str, cfg.hare_model_path))
    spec, hare_sha256 = read_manifest(folder)
    scorer = (folder / "scorer.json").read_bytes()
    hare_gpu = use_gpu and not cfg.hare_on_processor
    batch, threads = BATCH, 1
    if on_mac := open_on_mac(folder, spec) if hare_gpu else None:
        hare_session, batch = on_mac
        threads = CUT_THREADS
    else:
        hare_session = open_model(folder / "hare.onnx", hare_gpu)
    person_session = open_model(person_path, use_gpu)

    width, height, fps, expected = _video_facts(video_path)
    if fps is None:
        raise ValueError("detect: the video does not say its frame rate")

    began = time.monotonic()
    with open(video_path, "rb") as video:  # the file's bytes: no third decode
        stamp = _file_stamp(os.fstat(video.fileno()))
        video_sha256 = file_digest(video, "sha256").hexdigest()
    hashed = time.monotonic()
    binding = {
        "video_sha256": video_sha256,
        "polygon_sha256": polygon_sha256(polygon),
        "detector_sha256": _detector_sha256(cfg),
    }
    first = hare_pointer.FirstReading(
        Path(output_json_path).with_name(FIRST_READING_FILE),
        json.dumps(
            [binding, hare_sha256, _file_sha256(person_path), cfg.reprocess_key]
        ),
    )
    readings: list[int] = []  # frames of each finished reading

    # The same decoder as the whole-field detector: the graphics chip when it
    # gives the CPU's pixels, else the CPU with frame threads.
    open_video = functools.partial(av.open, video_path)
    chip = chip_decoder(open_video) if cfg.hardware_decode else None
    open_frames: Callable[..., Any] = open_video
    decoder, conversion, threads = "software", {}, 0
    if chip is None:
        threads = cfg.decode_threads or decode_thread_count()
    else:
        decoder, hardware, open_frames = chip
        conversion = {"to_bgr": hardware}

    def pictures(wanted):
        """One item for every frame of one reading: its pixels if wanted, else None."""
        logger.info("detect: reading %d decodes with %s", len(readings) + 1, decoder)
        if cfg.hare_read_ahead:
            with contextlib.closing(
                decoded_frames(
                    open_frames,
                    wanted,
                    fps,
                    thread_count=threads,
                    queue_frames=HARE_QUEUE_FRAMES,
                    cpu_resume=open_video if chip else None,
                    **conversion,
                )
            ) as reader:
                for frame in reader:
                    yield frame.bgr
            return
        with contextlib.closing(open_frames()) as box:
            if threads:
                stream = box.streams.video[0]
                stream.thread_type = "AUTO"
                stream.thread_count = threads
            for frame in inline_frames(box, wanted, fps, **conversion):
                yield frame.bgr

    def frames(wanted):
        count = 0
        before = expected if readings or first.kept else 0
        with contextlib.closing(pictures(wanted)) as reading:
            for bgr in reading:
                if bgr is not None:
                    yield count, bgr
                count += 1
                if on_position is not None and count % 200 == 0:
                    done = before + count
                    on_position(done, max(2 * expected, done), 0)
        readings.append(count)
        return count

    # Players as the whole-field detector finds them: the far tiles too, unless
    # person_tiles is off.
    find_players: Callable[[np.ndarray], list] = (
        TiledPersonDetector(person_session, polygon, width, height).detect
        if cfg.person_tiles
        else functools.partial(persons, session=person_session)
    )

    detector = DetrBoxDetector(
        session, DetectorConfig(polygon, width, height, stride=hare_pointer.LOOK)
    )
    placement: list[dict | None] = []

    def measure_once() -> None:
        # As the whole-field detector does: after the first inference the trace
        # says where the nodes run, and profiling ends there.
        if not placement:
            placement.append(measure_placement(session))
            status = execution(session, use_gpu, placement[0])
            if status["gpu_fallback"]:
                _log_status(status)
                if on_status is not None:
                    on_status(status)

    search = HareSearch(
        hare_session,
        spec,
        polygon,
        width,
        height,
        cfg.hare_skip_far_crops,
        batch,
        threads,
    )
    try:
        found = hare_pointer.run(
            frames,
            search,
            find_players,
            detector,
            json.loads(scorer),
            fps,
            cfg.hare_way,
            measure_once,
            first,
        )
    except hare_pointer.ReadingsDiffer:
        first.discard()
        raise
    finally:
        search.close()
        detector.close()
        measure_placement(session)  # ends profiling + deletes its trace if not read
    logger.info(
        "detect: %s looked at %.2f tiles a look", cfg.hare_way, found["tiles_a_look"]
    )
    searched = time.monotonic()
    if _file_stamp(os.stat(video_path)) != stamp:
        first.discard()
        raise RuntimeError("detect: source changed during ball detection")
    seconds = {
        "first_reading": round(found["scored_s"] - hashed, 1),
        "second_reading": round(searched - found["scored_s"], 1),
        "hashing": round(hashed - began, 1),
    }
    artifact = {
        "schema": "candidates/2",
        "stride": hare_pointer.LOOK,
        "src_w": width,
        "src_h": height,
        "fps": fps,
        "n_frames": found["decoded"],
        "detector_family": "box_query",
        "frames": {str(t): rows for t, rows in found["frames"].items()},
        "people": {str(t): boxes for t, boxes in found["people"].items()},
        "person_tiles": cfg.person_tiles,
        "hare": {
            "way": cfg.hare_way,
            "sha256": hare_sha256,
            "scorer_sha256": sha256(scorer).hexdigest(),
            "tiles_a_look": found["tiles_a_look"],
            "seconds": seconds,
        },
    }
    status = execution(session, use_gpu, placement[0] if placement else None)
    _log_status(status)
    if status["providers"] is not None:
        if model_info is not None:
            model_info["execution"] = status
        if on_status is not None:
            on_status(status)
    # The small model's own finds, for a later choosing to confirm a find with.
    artifact["hare_finds_frames"] = {
        str(t): rows for t, rows in found["hare_finds"].items()
    }
    if "alone" in found:
        artifact["hare_alone_frames"] = {
            str(t): rows for t, rows in found["alone"].items()
        }
    # end to end, both readings and the hashing, for each look
    status["seconds_per_detected_frame"] = round(
        sum(seconds.values()) / len(found["frames"]), 3
    )
    logger.info("detect: %s took %s s", cfg.hare_way, seconds)
    artifact["input_binding"] = binding
    if model_info:
        artifact["model"] = model_info
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(artifact, f)
    first.discard()
    return len(found["frames"])


def _file_stamp(info: os.stat_result) -> tuple[int, int, int]:
    return info.st_ino, info.st_size, info.st_mtime_ns


def _log_status(status: dict) -> None:
    if status["gpu_fallback"]:
        logger.warning("detect: %s", status["warning"])
    elif status.get("placement"):
        logger.info(
            "detect: running on %s (nodes per provider %s)",
            status["providers"],
            status["placement"]["nodes"],
        )


# One alert per cause per service start (pipeline/step_process.py carries this set
# from one child process to the next): a service that processes many recordings on a
# machine whose GPU cannot run says so once, not once per game. A send that fails
# is forgotten, so a later run tries again.
_alerted: set[tuple] = set()
_alerted_lock = threading.Lock()


def _alert_key(status: dict) -> tuple:
    return (
        tuple(status.get("requested_gpu") or ()),
        tuple(status.get("providers") or ()),
        "placement" if "placement" in status and status.get("providers") else "",
    )


class BallDetectStep(PipelineStep[BallDetectStepConfig]):
    name = "ball_detect"
    config_model = BallDetectStepConfig
    consumes = ("input_path",)
    produces = ("detections_path",)
    runtime = "service"
    requires = ("onnxruntime", "cv2")
    resources = ("gpu",)

    async def run(self, manifest: PipelineManifest, ctx: StepContext) -> bool:
        cfg = self.config
        # input_path is the immutable source the runner binds before run().
        in_path = Path(cast(str, manifest.get("input_path")))
        polygon = _load_polygon(manifest.get("field_polygon_path"))
        if polygon is None:
            raise RuntimeError("detect: missing field polygon. Run field_detect first.")

        # The licensed loader always asks for an available GPU provider; where the
        # nodes run is only worth checking when a GPU was asked for.
        use_gpu = bool(
            (cfg.model_key and not cfg.model_path)
            or cfg.device.startswith(("cuda", "gpu"))
        )
        opts = placement_options() if use_gpu else None
        try:
            # Opened first even to reuse candidates: which model version runs now
            # is known only once it is opened, and only candidates from that same
            # version may be reused.
            session, model_info = await self._open_model(ctx, opts)
            whole_field = cfg
            if not cfg.hare_model_path:
                reason = await asyncio.to_thread(
                    _whole_field_reason, cfg, session, model_info, in_path
                )
                if reason is None:
                    cfg = cfg.model_copy(
                        update={"hare_model_path": str(bundled_model())}
                    )
                logger.info(
                    "detect: searching the %s",
                    f"whole field: {reason}" if reason else "fast way",
                )
            if evidence_models := _evidence_models(
                cfg, default_person=_is_box_query_session(session)
            ):
                model_info["evidence_sha256"] = await asyncio.to_thread(
                    _evidence_digests, evidence_models
                )
            if cfg.hare_model_path:
                model_info["hare_sha256"] = await asyncio.to_thread(
                    _hare_digests, Path(cfg.hare_model_path)
                )
            if cfg.reuse_raw_detections:
                detections = in_path.with_name("detections.json")
                # a whole-field result, from before the fast way or in its place,
                # serves as well
                ways = [(cfg, model_info)]
                if whole_field is not cfg:
                    plain = {k: v for k, v in model_info.items() if k != "hare_sha256"}
                    ways.append((whole_field, plain))
                if await asyncio.to_thread(
                    lambda: any(
                        _matches_cached_input(detections, in_path, polygon, way, info)
                        for way, info in ways
                    )
                ):
                    manifest.put("detections_path", str(detections))
                    logger.info(
                        "detect: reused raw candidates bound to %s", in_path.name
                    )
                    return True
                logger.info(
                    "detect: no candidates bound to the current source, field, "
                    "settings and model version; redetecting"
                )
            return await self._detect(
                manifest, ctx, in_path, polygon, use_gpu, session, model_info, cfg
            )
        except hare_pointer.ReadingsDiffer as exc:
            if self.config.hare_model_path:
                raise
            logger.warning("detect: searching the whole field instead: %s", exc)
            with contextlib.suppress(OSError):
                in_path.with_name(READINGS_DIFFER_FILE).write_text(
                    json.dumps(_file_stamp(os.stat(in_path))), encoding="utf-8"
                )
            fallback = {"fast_search": False, "reuse_raw_detections": False}
        except BoxQueryReplayInvalidated as exc:
            logger.info(
                "detect: restarting the full pass without checkpoint replay: %s", exc
            )
            fallback = {"resume_box_query": False, "reuse_raw_detections": False}
        finally:
            discard_placement(opts)
        del session
        fresh = self.config.model_copy(update=fallback)
        return await BallDetectStep(fresh).run(manifest, ctx)

    async def _detect(
        self,
        manifest: PipelineManifest,
        ctx: StepContext,
        in_path: Path,
        polygon: np.ndarray,
        use_gpu: bool,
        session: Any,
        model_info: dict,
        cfg: BallDetectStepConfig,
    ) -> bool:
        detections_path = in_path.with_name("detections.json")
        motion_path = (
            ctx.group_dir / "render-motion-detection.json"
            if cfg.shared_motion_strength is not None
            else None
        )

        loop = asyncio.get_running_loop()
        recording = ctx.group_dir.name

        def on_status(status: dict) -> None:
            # Runs in the detection thread.
            execution_report.record(ctx.storage_path, status, recording)
            if not status["gpu_fallback"] or ctx.notify is None:
                return
            key = _alert_key(status)
            with _alerted_lock:
                if key in _alerted:
                    return
                _alerted.add(key)
            asyncio.run_coroutine_threadsafe(
                _send_alert(ctx, status, recording, key), loop
            )

        with DetectionProgress(recording) as position:
            count = await asyncio.to_thread(
                _run_detection_with_session,
                str(in_path),
                str(detections_path),
                session,
                polygon,
                cfg,
                model_info,
                use_gpu,
                on_status,
                on_position=position.update,
                **({"shared_motion_path": motion_path} if motion_path else {}),
            )
        logger.info("detect: wrote %d candidate frames to %s", count, detections_path)
        manifest.put("detections_path", str(detections_path))
        if motion_path is not None and motion_path.is_file():
            manifest.put(SHARED_MOTION_KEY, str(motion_path))
        return True

    async def _open_model(self, ctx: StepContext, opts: Any = None) -> tuple[Any, dict]:
        """Pick the model source and open it -> (session, artifact ``model`` info).

        ``opts`` come from ``placement_options`` (``None`` = the runtime's defaults).
        """
        cfg = self.config
        if cfg.model_path:
            use_gpu = cfg.device.startswith(("cuda", "gpu"))
            path = Path(cfg.model_path).resolve()
            # Bind the checkpoint to the same self-contained bytes ORT opens.
            model = (
                await asyncio.to_thread(path.read_bytes)
                if cfg.resume_box_query
                else path
            )
            session = await asyncio.to_thread(
                open_model,
                model,
                use_gpu,
                options=opts,
                **({"graph_replay": True} if cfg.cuda_graph else {}),
            )
            selector = embedded_selector(session)
            digest = selector_digest(selector) if selector is not None else None
            model_sha = (
                sha256(model).hexdigest()
                if isinstance(model, bytes)
                else await asyncio.to_thread(_file_sha256, path)
            )
            if selector is not None:
                ctx.model_payloads[f"sha256:{digest}"] = selector
            return session, {
                "source": "path",
                "path": str(path),
                # The model file's version: candidates are reused only from it.
                "sha256": model_sha,
                "selector_sha256": digest,
            }

        if cfg.model_key:
            loaded = await asyncio.to_thread(
                acquire_licensed_model,
                self.name,
                cfg.model_key,
                cfg.detect_channel,
                cfg.detect_pipeline_version,
                ctx,
                opts,
            )

            selector = embedded_selector(loaded.session)
            if selector is not None:
                ctx.model_payloads[payload_key(cfg.model_key, loaded.version)] = (
                    selector
                )
            return loaded.session, {
                "source": "licensed",
                "has_selector": selector is not None,
                "key": cfg.model_key,
                "version": loaded.version,
                "channel": cfg.detect_channel,
                "pipeline_version": cfg.detect_pipeline_version,
            }

        path, model_sha = await self._fetch_public_model(ctx)
        use_gpu = cfg.device.startswith(("cuda", "gpu"))
        model = (
            await asyncio.to_thread(path.read_bytes) if cfg.resume_box_query else path
        )
        session = await asyncio.to_thread(
            open_model,
            model,
            use_gpu,
            options=opts,
            **({"graph_replay": True} if cfg.cuda_graph else {}),
        )
        selector = embedded_selector(session)
        digest = selector_digest(selector) if selector is not None else None
        if selector is not None:
            ctx.model_payloads[f"sha256:{digest}"] = selector
        return session, {
            "source": "public",
            "url": cfg.public_model_url,
            "sha256": model_sha,
            "selector_sha256": digest,
        }

    async def _fetch_public_model(self, ctx: StepContext) -> tuple[Path, str]:
        """The public model's cached path and sha256, downloading once."""
        from video_grouper.ball_tracking.model_cache import (
            ModelCache,
            cache_dir,
            fetch_public_model,
            normalize_sha256,
        )

        cfg = self.config
        url = cfg.public_model_url
        if not url:
            raise RuntimeError(
                "ball_detect: no ball model is configured. Set model_path to a "
                "local .onnx, set model_key for a licensed model, or set "
                "public_model_url."
            )
        sha = normalize_sha256(cfg.public_model_sha256)
        if sha is None:
            raise RuntimeError(
                "ball_detect: public_model_url needs public_model_sha256 (64 hex "
                "characters); an unpinned download is never loaded."
            )
        path = await asyncio.to_thread(
            fetch_public_model,
            url,
            sha,
            ModelCache(cache_dir(ctx.storage_path)),
            "public-ball",
        )
        logger.info("ball_detect: public model %s", sha[:12])
        return path, sha


async def _send_alert(
    ctx: StepContext, status: dict, recording: str, key: tuple
) -> None:
    """Tell the camera manager detection is on the CPU (best-effort). A send that
    fails is forgotten, so the next run with the same cause tries again."""
    assert ctx.notify is not None
    sent = False
    try:
        sent = bool(
            await ctx.notify(
                "Ball detection is running on the CPU",
                f"{recording}: {status['warning']} The dashboard shows the details.",
            )
        )
    except Exception as e:  # noqa: BLE001 - an alert must not fail detection
        logger.warning("detect: could not send the CPU fallback alert: %s", e)
    if not sent:
        with _alerted_lock:
            _alerted.discard(key)


register_step(BallDetectStep.name, BallDetectStep, BallDetectStepConfig)
