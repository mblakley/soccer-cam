"""Render delayed native frames with one demuxer owned by the caller.

Feed video and audio from one thread. Audio packets transfer ownership. Keep
the input container open until the writer has flushed and closed the MP4.
"""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import av
import numpy as np

from video_grouper.inference.field_geometry import field_lateral_yaw_extent
from video_grouper.pipeline.steps import render
from video_grouper.pipeline.steps.render_motion import source_coordinates
from video_grouper.pipeline.steps.render_video import (
    FRAMES_AHEAD,
    WARP_THREADS,
    add_render_stream,
    warp_yuv,
    yuv_planes,
)
from video_grouper.utils.video_rotation import refuse_rotated


class StreamOutput:
    """Production software projection, affine stabilization, no stitch correction."""

    def __init__(
        self,
        container,
        output_path,
        polygon,
        safe_inset,
        *,
        expected_frames=None,
        experiment_projection=False,
    ):
        self.path = Path(output_path)
        if self.path.exists():
            raise FileExistsError(self.path)
        if len(container.streams.video) != 1:
            raise ValueError("Need exactly one input video stream")
        video = container.streams.video[0]
        self.audio_in = next(iter(container.streams.audio), None)
        self.tick = video.time_base
        self.rate = video.average_rate
        self.size = (video.width, video.height)
        self.inset = tuple(safe_inset)
        self.expected = expected_frames
        if (
            not self.tick
            or self.tick <= 0
            or not all(
                0 <= 2 * v < n for v, n in zip(self.inset, self.size, strict=True)
            )
        ):
            raise ValueError("Invalid video clock or stabilization inset")
        cfg = self.cfg = render.RenderStepConfig(
            render_experiment_projection=experiment_projection,
            render_decoder="software",
            render_encoder="software",
            render_output_width=1920,
            render_output_height=1080,
        )
        self.out_size = (cfg.render_output_width, cfg.render_output_height)
        field = render._polygon_or_full_frame(
            np.asarray(polygon, np.float32), *self.size
        )
        geom = self.geom = render._resolve_geometry(*self.size, cfg, field)
        lo, hi = field_lateral_yaw_extent(field, video.width, geom.src_hfov_deg)
        half = geom.src_hfov_deg / 2
        self.yaw = (
            max(lo - cfg.render_yaw_padding_deg, -half),
            min(hi + cfg.render_yaw_padding_deg, half),
        )
        self.pending = deque()
        self.sound = deque()
        self.last_audio = self.last_video = None
        self.report = {
            "status": "new",
            "frames": 0,
            "video_packets": 0,
            "audio_packets": 0,
            "peak_pending_frames": 0,
            "peak_pending_audio": 0,
            "applied_frames": 0,
            "time_base": [self.tick.numerator, self.tick.denominator],
            "first_pts": None,
            "last_pts": None,
            "audio_passthrough": self.audio_in is not None,
        }

    def __enter__(self):
        if self.report["status"] != "new":
            raise RuntimeError("StreamOutput cannot be reused")
        with ExitStack() as stack:
            target = stack.enter_context(self.path.open("xb"))
            self.output = stack.enter_context(av.open(target, mode="w", format="mp4"))
            rate = self.cfg.render_video_bitrate
            self.encoder = add_render_stream(
                self.output,
                self.rate,
                self.tick,
                self.out_size,
                rate,
                render._parse_bitrate(rate),
                False,
            )
            if self.audio_in is not None:
                self.audio_out = self.output.add_stream_from_template(self.audio_in)
            self.pool = ThreadPoolExecutor(
                WARP_THREADS, thread_name_prefix="stream-warp"
            )
            stack.callback(self.pool.shutdown, cancel_futures=True)
            self.stack = stack.pop_all()
        self.report["status"] = "running"
        return self

    def _warp(self, frame, command, affine):
        params, yaw = render._frame_view(
            command, self.geom, self.cfg, *self.yaw, *self.size, *self.out_size
        )
        planes = yuv_planes(frame, self.out_size, writable=False)
        if planes is not None:
            mx, my = render._project_maps(self.geom, self.cfg, params, yaw)
            mx, my = source_coordinates(mx, my, self.inset, affine)
            picture = warp_yuv(planes, mx, my)
        else:
            rgb = render._warp_frame(
                frame.to_ndarray(format="rgb24"),
                self.geom,
                self.cfg,
                params,
                yaw,
                None,
                affine,
                self.inset,
            )
            picture = av.VideoFrame.from_ndarray(rgb, format="rgb24").reformat(
                format="yuv420p"
            )
        picture.pts = frame.pts
        picture.time_base = self.tick
        return picture

    def video(self, index, frame, command, affine, pts):
        r = self.report
        if r["status"] != "running" or index != r["frames"]:
            raise ValueError(f"Unexpected frame index {index}")
        if (
            pts is None
            or frame.pts != pts
            or frame.time_base != self.tick
            or (frame.width, frame.height) != self.size
            or (index and pts <= r["last_pts"])
        ):
            raise ValueError(f"Video identity or timing mismatch at {index}")
        refuse_rotated(frame)
        command = tuple(map(float, command))
        affine = np.array(affine, dtype=float, copy=True)
        if (
            len(command) != 3
            or not np.isfinite(command).all()
            or command[2] <= 0
            or affine.shape != (2, 3)
            or not np.isfinite(affine).all()
            or np.linalg.det(affine[:, :2]) <= 1e-6
        ):
            raise ValueError(f"Bad camera command or motion at {index}")
        if len(self.pending) >= FRAMES_AHEAD:
            self._encode_next()
        self.pending.append(self.pool.submit(self._warp, frame, command, affine))
        r["peak_pending_frames"] = max(r["peak_pending_frames"], len(self.pending))
        if not index:
            r["first_pts"] = int(pts)
        r["last_pts"] = int(pts)
        r["frames"] += 1

    def audio(self, packet):
        if self.report["status"] != "running" or packet.stream is not self.audio_in:
            raise ValueError("Unexpected audio stream")
        if not packet.size and packet.dts is None:
            return  # empty demux flush marker
        if packet.dts is None or packet.pts is None or not packet.time_base:
            raise ValueError("Audio packet missing timestamps")
        stamp = packet.dts * packet.time_base
        if self.last_audio is not None and stamp <= self.last_audio:
            raise ValueError("Non-increasing audio DTS")
        if len(self.sound) >= 16384:
            raise RuntimeError("Audio queue overflow. Check rolling camera progress")
        self.last_audio = stamp
        self.sound.append((stamp, packet))
        self.report["peak_pending_audio"] = max(
            self.report["peak_pending_audio"], len(self.sound)
        )
        self._mux_audio()

    def _mux_audio(self, flush=False):
        while self.sound and (
            flush
            or (self.last_video is not None and self.sound[0][0] <= self.last_video)
        ):
            _, packet = self.sound.popleft()
            packet.stream = self.audio_out
            self.output.mux(packet)
            self.report["audio_packets"] += 1

    def _mux_video(self, packets):
        for packet in packets:
            self.last_video = packet.dts * packet.time_base
            self._mux_audio()
            self.output.mux(packet)
            self.report["video_packets"] += 1

    def _encode_next(self):
        self._mux_video(self.encoder.encode(self.pending.popleft().result()))

    def __exit__(self, kind, error, traceback):
        r = self.report
        r["status"] = "failed"
        try:
            with self.stack:
                if error is not None:
                    r["error"] = str(error)
                    return False
                while self.pending:
                    self._encode_next()
                self._mux_video(self.encoder.encode())
                self._mux_audio(flush=True)
                if (
                    not r["frames"]
                    or r["frames"] != r["video_packets"]
                    or (self.expected is not None and r["frames"] != self.expected)
                ):
                    raise ValueError("Incomplete video output")
                if self.audio_in is not None and not r["audio_packets"]:
                    raise ValueError("No input audio packets supplied")
        except BaseException as exc:
            r["error"] = str(exc)
            raise
        finally:
            self.pending.clear()
            self.sound.clear()
        r["status"] = "complete"


class ParallelOutput:
    """Use inside the writer context. Only the producer calls submit/limit/finish.

    Transfer one held picture and its preceding packets on submit. Before
    accepting another picture call limit(capacity - pictures_held - 1).
    The underlying writer retains its existing bounded projection queue.
    """

    def __init__(self, writer):
        self.writer = writer
        self.stall_seconds = 0.0
        self.peak_pending = 0
        self._pending = deque()
        self._pool = None
        self._stopped = False

    @property
    def pending(self):
        return len(self._pending)

    def __enter__(self):
        if self._pool is not None or self._stopped:
            raise RuntimeError("Output queue cannot be reused")
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="hare-output")
        return self

    def _write(self, audio, frame):
        if self._stopped:
            return
        try:
            for packet in audio:
                self.writer.audio(packet)
            if frame is not None:
                self.writer.video(*frame)
            # Return nothing: completed futures must not own the picture.
        except BaseException:
            self._stopped = True  # Don't send any later pictures after a failed write.
            raise

    def limit(self, max_pending):
        """Collect all completed writes and wait until the requested bound holds."""
        if max_pending < 0:
            raise ValueError("Negative output queue capacity")
        while self._pending:
            job = self._pending[0]
            if not job.done() and len(self._pending) <= max_pending:
                break
            started = None if job.done() else perf_counter()
            try:
                job.result()
            finally:
                self._pending.popleft()
                if started is not None:
                    self.stall_seconds += perf_counter() - started

    def submit(self, index, native, command, affine, pts, audio):
        if self._pool is None:
            raise RuntimeError("Output queue is not active")
        self.limit(len(self._pending))
        frame = (index, native, command, affine, pts)
        self._pending.append(self._pool.submit(self._write, tuple(audio), frame))
        self.peak_pending = max(self.peak_pending, len(self._pending))

    def finish(self, audio_tail):
        if self._pool is None:
            raise RuntimeError("Output queue is not active")
        try:
            self.limit(0)
            if self._stopped:
                raise RuntimeError("Previous output failure")
            tail = tuple(audio_tail)
            if tail:
                self._pending.append(self._pool.submit(self._write, tail, None))
                self.limit(0)
        finally:
            self._close()

    def _close(self):
        self._stopped = True
        self._pool.shutdown(wait=True, cancel_futures=True)
        self._pool = None
        while self._pending:
            job = self._pending.popleft()
            if not job.cancelled():
                job.result()

    def __exit__(self, kind, error, traceback):
        if self._pool is not None:
            if error is None:
                self.finish(())
            else:
                self._close()
