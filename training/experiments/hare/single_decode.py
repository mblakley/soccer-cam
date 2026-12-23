"""One ordered source decode shared by field calibration, stabilization, tracking and rendering.

The caller owns the open PyAV container. Iterate on only one thread; keep it
open until the consumer has finished muxing audio. The ordinary source clock
is a packet index, built without decoding a picture.
"""

from collections import deque
from contextlib import closing
from dataclasses import dataclass
from itertools import islice
from time import perf_counter

import numpy as np

from video_grouper.inference.field_detector import (
    _infer_keypoints,
    aggregate_keypoints,
    build_field_polygon,
    create_field_session,
)
from video_grouper.pipeline.steps.motion_analysis import (
    MOTION_WORKERS,
    MotionAnalysisConfig,
    MotionEstimator,
    StreamingMotion,
)
from video_grouper.utils.video_rotation import refuse_rotated


@dataclass(slots=True)
class SharedPicture:
    native: object
    bgr: np.ndarray | None
    affine: tuple
    audio: list


class SingleDecode:
    """Run a startup calibration then yield the same source samples in native order.

    First item (-1, field) contains metadata. All subsequent items are
    (native frame index, SharedPicture). The last audio packets and the
    canonical motion artifact are available after consuming the iterator.
    Only frames divisible by bgr_step carry BGR pixels after calibration.
    """

    def __init__(
        self,
        container,
        path,
        packet_pts,
        tick,
        digest,
        field_model,
        *,
        strength="standard",
        bgr_step=1,
    ):
        if type(bgr_step) is not int or bgr_step < 1:
            raise ValueError("bgr_step must be a positive integer")
        self.bgr_step = bgr_step
        self.container = container
        self.path = str(path)
        self.pts = packet_pts
        self.tick = tick
        self.digest = digest
        self.field_model = field_model
        self.motion_config = MotionAnalysisConfig(stabilization_strength=strength)
        self.audio_tail = []
        self.motion = None
        self.started = False
        self.stats = {
            "decoded_video_frames": 0,
            "video_packets": 0,
            "bgr_conversions": 0,
            "audio_packets": 0,
            "peak_pending_motion": 0,
            "released_frames": 0,
            "motion_worker_s": 0.0,
            "decode_worker_s": 0.0,
            "bgr_worker_s": 0.0,
        }

    def _pictures(self):
        video = self.container.streams.video[0]
        video.thread_type = "AUTO"
        video.thread_count = 4
        audio = next(iter(self.container.streams.audio), None)
        streams = (video,) if audio is None else (video, audio)
        for packet in self.container.demux(*streams):
            if packet.stream is not video:
                if packet.dts is not None:
                    self.audio_tail.append(packet)
                    self.stats["audio_packets"] += 1
                continue
            self.stats["video_packets"] += int(
                bool(packet.size) and not packet.is_discard
            )
            at = perf_counter()
            frames = packet.decode()
            self.stats["decode_worker_s"] += perf_counter() - at
            for frame in frames:
                i = self.stats["decoded_video_frames"]
                if (
                    i >= len(self.pts)
                    or frame.pts != self.pts[i]
                    or frame.time_base != self.tick
                ):
                    raise ValueError(
                        f"Native frame {i} differs from the presentation clock"
                    )
                refuse_rotated(frame, self.path)
                self.stats["decoded_video_frames"] += 1
                audio_packets, self.audio_tail = self.audio_tail, []
                yield i, frame, audio_packets
        if self.stats["decoded_video_frames"] != len(self.pts):
            raise ValueError("Native decode ended before the packet clock")

    def _bgr(self, frame):
        at = perf_counter()
        bgr = frame.to_ndarray(format="bgr24")
        self.stats["bgr_worker_s"] += perf_counter() - at
        self.stats["bgr_conversions"] += 1
        return bgr

    def _calibrate(self, prefix):
        session = create_field_session(self.field_model, False)
        self.stats["field_providers"] = session.get_providers()
        if self.stats["field_providers"] != ["CPUExecutionProvider"]:
            raise ValueError("Expected a CPU field model")
        # Keep only calibration images the downstream sampler also needs.
        indices = np.linspace(
            0, len(prefix) - 1, min(12, len(prefix)), dtype=int
        ).tolist()
        self.stats["field_indices"] = indices
        bgr = {i: self._bgr(prefix[i][1]) for i in indices}
        points = aggregate_keypoints(
            [_infer_keypoints(bgr[i], session) for i in indices], 0.5, 1, True
        )
        confident = [kp for kp in points if kp[2] >= 0.5]
        polygon = build_field_polygon(points)
        if len(confident) < 6 or polygon is None or len(polygon) != 10:
            raise ValueError("Startup frames did not establish the field")
        return {
            "polygon": [[float(x), float(y)] for x, y in polygon],
            "source": "startup_model",
            "mean_score": round(
                float(sum(kp[2] for kp in confident) / len(confident)), 4
            ),
            "confident_keypoints": len(confident),
        }, {i: image for i, image in bgr.items() if i % self.bgr_step == 0}

    def __iter__(self):
        if self.started:
            raise RuntimeError("The native source may only be consumed once")
        self.started = True
        at = perf_counter()
        pictures = self._pictures()
        prefix = deque(islice(pictures, 56))
        if not prefix:
            raise ValueError("No decodable video")
        field, bgr = self._calibrate(prefix)
        self.stats["startup_with_calibration_s"] = perf_counter() - at
        yield -1, field
        poly = np.asarray(field["polygon"], dtype=np.float32)
        pending = deque()

        def release(i, affine):
            k, frame, audio = pending.popleft()
            if k != i:
                raise ValueError("Out of order stabilization")
            image = bgr.pop(i, None)
            if image is None and i % self.bgr_step == 0:
                image = self._bgr(frame)
            self.stats["released_frames"] += 1
            return i, SharedPicture(frame, image, affine, audio)

        def ordered():
            while prefix:
                yield prefix.popleft()
            yield from pictures

        with closing(
            MotionEstimator(
                poly,
                self.motion_config,
                self.path,
                phase_workers=MOTION_WORKERS,
                native_luma=True,
            )
        ) as estimator:
            streaming = StreamingMotion(estimator)
            for i, frame, audio in ordered():
                at = perf_counter()
                estimator.consume(frame, i)
                pending.append((i, frame, audio))
                self.stats["peak_pending_motion"] = max(
                    self.stats["peak_pending_motion"], len(pending)
                )
                ready = streaming.ready()
                self.stats["motion_worker_s"] += perf_counter() - at
                for k, affine in ready:
                    yield release(k, affine)
            at = perf_counter()
            self.motion = streaming.finish(self.digest)
            self.stats["motion_worker_s"] += perf_counter() - at
            for k, affine in streaming.ready():
                yield release(k, affine)
        expected_bgr = len(range(0, len(self.pts), self.bgr_step)) + sum(
            i % self.bgr_step != 0 for i in self.stats["field_indices"]
        )
        if (
            pending
            or bgr
            or self.stats["released_frames"] != len(self.pts)
            or self.stats["bgr_conversions"] != expected_bgr
        ):
            raise ValueError("Unconsumed or multiply converted native images")
