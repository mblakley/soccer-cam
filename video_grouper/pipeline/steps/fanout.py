"""``frame_fanout`` pipeline step: decode an expensive source ONCE and feed every decoded
frame, in memory, to N per-frame consumers (e.g. several render variants for a side-by-side
model comparison, or a detector + a render sharing one decode).

This is the in-memory complement to the file-based step handoff. The step's *boundary* stays
file-in / files-out — so the runner's resumability + output validation are unchanged — while
*inside* the step the costly decode is shared across consumers. Rendering one game three ways
(model A / model B / model C) is then a single ``frame_fanout`` with three ``render``
consumers: one HEVC decode instead of three.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, cast

from pydantic import BaseModel

if TYPE_CHECKING:
    from av.video.frame import VideoFrame

from video_grouper.pipeline import register_step
from video_grouper.pipeline.base import PipelineStep, StepContext
from video_grouper.pipeline.frame_consumer import FrameSourceInfo, create_frame_consumer
from video_grouper.pipeline.manifest import PipelineManifest
from video_grouper.utils.video_rotation import refuse_rotated

logger = logging.getLogger(__name__)


class ConsumerSpec(BaseModel):
    """One consumer in a fan-out: its registered ``type`` plus its raw config dict (validated
    by the consumer's own ``config_model`` when instantiated). Mirrors a pipeline ``StepSpec``."""

    type: str
    config: dict


class FanoutStepConfig(BaseModel):
    consumers: list[ConsumerSpec]


class FrameFanoutStep(PipelineStep[FanoutStepConfig]):
    """Single-decode, multi-consumer fan-out over one input video."""

    name = "frame_fanout"
    config_model = FanoutStepConfig
    runtime = "service"
    requires = ("av", "cv2")
    resources = ("ram_heavy",)

    def __init__(self, config: FanoutStepConfig):
        super().__init__(config)
        # Instantiate consumers now so consumes/produces can aggregate their artifact keys
        # (the runner reads step.consumes before running). A bad type/config raises here and
        # the runner reports it as a failed-to-construct step.
        self._consumers = [
            create_frame_consumer(c.type, c.config) for c in config.consumers
        ]

    # This step's consumes/produces are dynamic (aggregated from its consumers),
    # so it overrides the base's writeable class attribute with a read-only
    # property. mypy flags the writeable->property override, but it's the
    # intended design and read-only is correct here.
    @property
    def consumes(self) -> tuple[str, ...]:  # type: ignore[override]
        keys = ["input_path"]
        for c in self._consumers:
            keys.extend(c.consumes)
        return tuple(dict.fromkeys(keys))  # dedupe, order-preserving

    @property
    def produces(self) -> tuple[str, ...]:  # type: ignore[override]
        keys: list[str] = []
        for c in self._consumers:
            keys.extend(c.produces)
        return tuple(dict.fromkeys(keys))

    async def run(self, manifest: PipelineManifest, ctx: StepContext) -> bool:
        # input_path is the immutable source the runner binds before run().
        in_path = cast(str, manifest.get("input_path"))
        await asyncio.to_thread(self._run_sync, in_path, ctx, manifest)
        logger.info(
            "frame_fanout: %d consumer(s) rendered from one decode of %s",
            len(self._consumers),
            in_path,
        )
        return True

    def _run_sync(
        self, in_path: str, ctx: StepContext, manifest: PipelineManifest
    ) -> None:
        import av

        with av.open(in_path) as in_container:
            iv = in_container.streams.video[0]
            ia = next(iter(in_container.streams.audio), None)
            source = FrameSourceInfo(
                iv.width, iv.height, iv.average_rate, iv.time_base, audio=ia
            )
            for c in self._consumers:
                c.open(source, ctx, manifest)
            frame_idx = 0
            for packet in in_container.demux((iv, ia) if ia else (iv,)):
                if packet.stream is not iv:
                    if packet.dts is not None:
                        for c in self._consumers:
                            c.consume_audio(packet)
                    continue
                # Decoding the end-of-stream packet (dts None) flushes the
                # decoder's buffered frames, so it is not skipped.
                for frame in cast("list[VideoFrame]", packet.decode()):
                    refuse_rotated(frame, in_path)
                    rgb = frame.to_ndarray(format="rgb24")
                    for c in self._consumers:
                        c.consume(rgb, frame.pts, frame_idx)
                    frame_idx += 1
            for c in self._consumers:
                c.close(manifest)


register_step(FrameFanoutStep.name, FrameFanoutStep, FanoutStepConfig)
