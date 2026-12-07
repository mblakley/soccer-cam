import asyncio
import logging
import os
import shutil
from fractions import Fraction
from math import ceil

from .recording_timeline import (
    MediaSpan,
    read_media_spans,
    save_media_spans,
    trim_media_spans,
)


# ``av`` is loaded lazily via the proxy below. The tray PyInstaller
# bundle excludes PyAV (TRAY_EXCLUDES in SoccerCam.spec) to dodge an
# onnxruntime/PyQt6 MSVCP140.dll initialization conflict; any module
# that pulls this file shouldn't fail at import time just because the
# tray has no av installed. Functions reference ``av`` as a normal
# attribute access; the first such call triggers the import (Python
# caches the module afterwards).
class _LazyAv:
    _module = None

    def __getattr__(self, name):
        if _LazyAv._module is None:
            import av as _av_module

            _LazyAv._module = _av_module
        return getattr(_LazyAv._module, name)


av = _LazyAv()


logger = logging.getLogger(__name__)

# Default timeout for FFmpeg operations (30 minutes).
# Long videos (2+ hours of 180-degree footage) can take a while to process.
FFMPEG_TIMEOUT = 1800

# Per-I/O timeout passed to libav via PyAV's interrupt_callback. This is the
# only hang-protection that actually works for av.open — asyncio.wait_for on a
# thread can't kill the underlying C call since Python threads are unkillable.
AV_IO_TIMEOUT = 30.0
CLIP_VIDEO_TIME_BASE = Fraction(1, 90000)

# Audio/video sync guards for the combine step (see _combine_copy and
# detect_audio_video_gaps). Cameras occasionally drop audio for part of a
# recording (e.g. a Reolink mic glitch that ends the audio track ~12s before
# the video). Left alone, the combine packs each segment's audio contiguously
# while video gets a per-segment offset, so one short segment shifts every
# later segment's audio earlier than its video and the whole game drifts.
#
# _AUDIO_PAD_EPSILON_SECONDS: pad a segment's audio with silence once it is at
# least this much shorter than its own video. Small enough to correct real
# dropouts, large enough to ignore normal AAC framing slack (~0.06s/segment).
_AUDIO_PAD_EPSILON_SECONDS = 0.5
# AUDIO_GAP_WARN_THRESHOLD_SECONDS: surface an NTFY warning to the camera
# manager when this much game audio is missing — a genuinely lost stretch, not
# encoder framing. Padding still happens regardless; this only gates the alert.
AUDIO_GAP_WARN_THRESHOLD_SECONDS = 3.0

# Decode-probe tuning. PR #88 guarantees every downloaded segment is
# byte-complete (size == camera-reported), but a byte-complete file can still
# carry a corrupt HEVC region the camera wrote to its own SD card: it decodes
# fine for minutes, then avcodec_send_packet raises InvalidDataError and the
# rest of the segment is undecodable. A size check can't see this and a
# stream-copy combine can't either (a pure mux never calls the decoder, so the
# garbage packets get muxed straight through). Only forcing a real decode trips
# on it — see decode_probe / detect_video_decode_corruption below.
#
# DECODE_PROBE_WINDOW_SECONDS: how many seconds to actually decode per sampled
# window. Big enough to force avcodec_send_packet over a meaningful run of
# packets, small enough that probing a multi-hour recording stays a few seconds.
DECODE_PROBE_WINDOW_SECONDS = 3.0
# DECODE_PROBE_STEP_SECONDS: spacing between sampled windows when scanning a
# whole segment for the first decode failure. The 06.08 corruption sat ~287s
# into a 300s file, so a coarse sweep across the segment (not just first/mid/
# last) is what localizes the dead region cheaply.
DECODE_PROBE_STEP_SECONDS = 30.0

# numpy dtype (as a string) to allocate silence for each libav sample format.
_SILENCE_DTYPE = {
    "dbl": "float64",
    "dblp": "float64",
    "flt": "float32",
    "fltp": "float32",
    "s16": "int16",
    "s16p": "int16",
    "s32": "int32",
    "s32p": "int32",
    "u8": "uint8",
    "u8p": "uint8",
}

_EXT_TO_AV_FORMAT = {
    ".mp4": "mp4",
    ".m4v": "mp4",
    ".mov": "mp4",
    ".mkv": "matroska",
}


def _av_format_for(path: str) -> str | None:
    return _EXT_TO_AV_FORMAT.get(os.path.splitext(path)[1].lower())


def av_open_read(
    path: str,
    *,
    format: str | None = None,
    timeout: float = AV_IO_TIMEOUT,
    **kwargs,
):
    """Open a container for reading with a format hint and libav I/O timeout.

    Every read site in this codebase goes through here. The ``format`` hint
    skips libav's probe step, which has been observed to hang in the frozen
    Windows service on large inputs. The ``timeout`` routes through libav's
    interrupt_callback so a hung C-level read is actually interruptible —
    unlike ``asyncio.wait_for`` wrapping a thread, which can't kill the thread.
    """
    fmt = format if format is not None else _av_format_for(path)
    return av.open(path, format=fmt, timeout=timeout, **kwargs)


def av_open_write(
    path: str,
    *,
    format: str = "mp4",
    timeout: float = AV_IO_TIMEOUT,
    **kwargs,
):
    """Open a container for writing with an explicit format.

    Every write site in this codebase goes through here. PyInstaller-frozen
    bundles can't infer output format from the extension, so we always pass
    one explicitly (defaults to mp4, which covers every current call site).
    """
    return av.open(path, "w", format=format, timeout=timeout, **kwargs)


def is_decode_corruption_error(exc: BaseException) -> bool:
    """True if *exc* is a libav decode error (corrupt / undecodable bitstream).

    PyAV raises ``av.error.InvalidDataError`` (a subclass of ``FFmpegError``) from
    ``avcodec_send_packet`` when a stream-copied segment carries a region the camera
    wrote corrupt to its own SD card — a fault a size check and a stream-copy mux both
    ride straight through, and which only a real decode trips. The pipeline's decode
    steps (stitch/field/render/fanout) let it propagate; this classifier lets the
    runner tag the failure so the *reactive* recovery path (localize → keyframe-cut
    re-combine) fires ONLY when a decode step actually hit one, never proactively.
    """
    # InvalidDataError is a subclass of FFmpegError, so the base catches both; the
    # union spells out the headline case for the reader.
    return isinstance(exc, av.error.InvalidDataError | av.error.FFmpegError)


def _scaled_timeout(file_paths: list[str], base_timeout: int = FFMPEG_TIMEOUT) -> int:
    """Scale the FFmpeg timeout based on total input file size.

    Uses 30 seconds per MB with a floor of *base_timeout* so large
    multi-hour recordings don't hit an artificial limit.
    """
    total_bytes = 0
    for p in file_paths:
        try:
            total_bytes += os.path.getsize(p)
        except OSError:
            pass
    size_based = int(total_bytes / (1024 * 1024) * 30)
    return max(base_timeout, size_based)


def _cleanup_temp(path: str) -> None:
    """Remove a temp file, ignoring errors if it doesn't exist."""
    try:
        os.remove(path)
    except OSError:
        pass


async def _run_in_thread_with_timeout(func, *args, timeout=FFMPEG_TIMEOUT):
    """Run a synchronous function in a thread pool with a timeout.

    PyAV operations are synchronous C code. This wrapper runs them off the
    event loop. On timeout the caller gets TimeoutError but the C thread
    finishes in background (acceptable because timeouts rarely fire).
    """
    return await asyncio.wait_for(asyncio.to_thread(func, *args), timeout=timeout)


def get_default_date_format():
    return "%Y-%m-%d %H:%M:%S"


async def verify_ffmpeg_install() -> bool:
    """Verify that PyAV (bundled FFmpeg) is available."""
    try:
        return av.codec.Codec("h264", "r") is not None
    except Exception as e:
        logger.error(f"Error verifying FFmpeg/PyAV installation: {e}")
        return False


def _get_video_duration_sync(file_path: str) -> float | None:
    """Synchronous implementation: get video duration via av.open metadata."""
    with av_open_read(file_path) as container:
        if container.duration is not None:
            return container.duration / av.time_base
        # Fallback: check the first video stream's duration
        for stream in container.streams.video:
            if stream.duration is not None and stream.time_base is not None:
                return float(stream.duration * stream.time_base)
    return None


async def get_video_duration(file_path: str) -> float | None:
    """Get the duration of a video file using PyAV."""
    try:
        return await asyncio.to_thread(_get_video_duration_sync, file_path)
    except Exception as e:
        logger.error(f"Error getting video duration: {e}")
        return None


def _video_stream_timing_sync(file_path: str) -> tuple[float, float] | None:
    with av_open_read(file_path) as container:
        if container.streams.video:
            stream = container.streams.video[0]
            if stream.time_base is not None and stream.duration:
                return (
                    float((stream.start_time or 0) * stream.time_base),
                    float(stream.duration * stream.time_base),
                )
    return None


async def get_video_stream_timing(file_path: str) -> tuple[float, float] | None:
    """Read the video stream's presentation origin and duration in seconds."""
    try:
        return await asyncio.to_thread(_video_stream_timing_sync, file_path)
    except (OSError, av.error.FFmpegError) as exc:
        logger.warning("Could not read video timing for %s: %s", file_path, exc)
        return None


def _decode_window_sync(
    container, video_stream, start_sec: float, window_seconds: float
) -> None:
    """Decode ~``window_seconds`` of *video_stream* starting at *start_sec*.

    Seeks to the window start and decodes packets, which is where libav calls
    ``avcodec_send_packet`` — the exact call that raises on a corrupt HEVC
    packet that size-only validation can't see (demux alone never decodes, so
    it never trips). Raises ``av.error.FFmpegError`` / ``av.error.Invalid
    DataError`` on corruption; returns normally when the window decodes clean.
    """
    time_base = video_stream.time_base
    if start_sec > 0 and time_base:
        container.seek(int(start_sec / time_base), stream=video_stream)

    first_pts_sec = None
    for packet in container.demux(video_stream):
        for frame in packet.decode():
            if frame.pts is not None and time_base:
                frame_sec = float(frame.pts * time_base)
                if first_pts_sec is None:
                    first_pts_sec = frame_sec
                elif frame_sec - first_pts_sec >= window_seconds:
                    return


def _window_decodes_clean(
    container, video_stream, start_sec: float, window_seconds: float
) -> bool:
    """True if a ``window_seconds`` window from *start_sec* decodes without error."""
    try:
        _decode_window_sync(container, video_stream, start_sec, window_seconds)
        return True
    except (av.error.InvalidDataError, av.error.FFmpegError):
        return False


def _decode_probe_sync(file_path: str, window_seconds: float) -> float | None:
    """Synchronous implementation of :func:`decode_probe`.

    Two passes, so the whole file isn't re-decoded yet the cut point is precise:

    1. *Coarse sweep* — decode a window at 0, then every
       ``DECODE_PROBE_STEP_SECONDS``, then the tail, until one fails.
    2. *Refine* — walk forward in ``window_seconds`` steps from the last clean
       window to the failing one to localize the FIRST undecodable second.

    Returns ``None`` if every sampled window decodes cleanly, else the refined
    second where decoding first fails — the start of the undecodable region, so
    the combine cuts there and drops the dead tail (not a window-rounded
    over-cut that would leave bad packets straddling the join).
    """
    with av_open_read(file_path) as container:
        if not container.streams.video:
            logger.warning("DECODE_PROBE: no video stream in %s", file_path)
            return 0.0
        video_stream = container.streams.video[0]

        duration = None
        time_base = video_stream.time_base
        if video_stream.duration is not None and time_base:
            duration = float(video_stream.duration * time_base)
        elif container.duration is not None:
            duration = container.duration / av.time_base

        # Coarse sweep: 0, body @ STEP spacing, then the tail.
        window_starts = [0.0]
        if duration is not None and duration > window_seconds:
            t = DECODE_PROBE_STEP_SECONDS
            while t < duration - window_seconds:
                window_starts.append(t)
                t += DECODE_PROBE_STEP_SECONDS
            window_starts.append(max(0.0, duration - window_seconds))
        window_starts = sorted(set(window_starts))

        last_clean = 0.0
        coarse_fail = None
        for start_sec in window_starts:
            if _window_decodes_clean(
                container, video_stream, start_sec, window_seconds
            ):
                last_clean = start_sec + window_seconds
            else:
                coarse_fail = start_sec
                break

        if coarse_fail is None:
            return None

        # Refine: walk window-by-window from the last clean point up to the
        # coarse failure to find the first failing second precisely.
        refine = last_clean
        while refine < coarse_fail:
            if _window_decodes_clean(container, video_stream, refine, window_seconds):
                refine += window_seconds
            else:
                break

        first_bad = refine if refine <= coarse_fail else coarse_fail
        logger.warning(
            "DECODE_PROBE: %s first undecodable region near %.1fs",
            os.path.basename(file_path),
            first_bad,
        )
        return first_bad


async def decode_probe(
    file_path: str, window_seconds: float = DECODE_PROBE_WINDOW_SECONDS
) -> float | None:
    """Probe *file_path* for an undecodable region by forcing a real decode.

    Size checks can't see in-file corruption: a camera segment can download at
    EXACTLY the reported byte count (so PR #88's completeness check passes) yet
    carry a corrupt HEVC packet the camera wrote to its SD card, which explodes
    the decoder (``InvalidDataError`` from ``avcodec_send_packet``) only when
    something actually decodes the stream — combine/trim stream-copy never does,
    so the garbage rides straight through into the shipped video.

    This samples windows across the file and forces a decode over each, which is
    cheap (no full re-decode) but reliably trips on the bad packet.

    Returns ``None`` when every sampled window decodes cleanly, or the
    approximate second where the first decode failure starts (so the combine can
    cut from there). A missing-file / missing-stream case returns ``0.0`` (whole
    segment is unusable).
    """
    if not os.path.exists(file_path):
        logger.error("DECODE_PROBE: file not found: %s", file_path)
        return 0.0
    try:
        return await _run_in_thread_with_timeout(
            _decode_probe_sync, file_path, window_seconds, timeout=120
        )
    except (av.error.InvalidDataError, av.error.FFmpegError) as e:
        logger.warning(
            "DECODE_PROBE: %s failed decode probe: %s",
            os.path.basename(file_path),
            e,
        )
        return 0.0
    except TimeoutError:
        logger.error("DECODE_PROBE: timed out probing %s", os.path.basename(file_path))
        return None
    except Exception as e:
        logger.error(
            "DECODE_PROBE: unexpected error probing %s: %s",
            os.path.basename(file_path),
            e,
        )
        return None


async def verify_mp4_duration(
    dav_file: str, mp4_file: str, tolerance: float = 0.1
) -> bool:
    """Verify that the MP4 file duration matches the DAV file duration."""
    try:
        if not os.path.exists(dav_file) or not os.path.exists(mp4_file):
            return False

        dav_duration = await get_video_duration(dav_file)
        mp4_duration = await get_video_duration(mp4_file)

        if dav_duration is None or mp4_duration is None:
            return False

        duration_diff = abs(dav_duration - mp4_duration)
        return duration_diff <= (dav_duration * tolerance)

    except Exception as e:
        logger.error(f"Error verifying MP4 duration: {e}")
        return False


def _remux_dav_to_mp4_sync(file_path: str, output_path: str) -> str:
    """Synchronous implementation: remux DAV -> MP4 (video copy, AAC re-encode)."""
    with av_open_read(file_path) as input_container:
        with av_open_write(
            output_path, options={"movflags": "faststart"}
        ) as output_container:
            # Set up streams
            in_video_stream = None
            in_audio_stream = None
            out_video_stream = None
            out_audio_stream = None

            for stream in input_container.streams:
                if stream.type == "video" and in_video_stream is None:
                    in_video_stream = stream
                    out_video_stream = output_container.add_stream_from_template(
                        in_video_stream
                    )
                elif stream.type == "audio" and in_audio_stream is None:
                    in_audio_stream = stream
                    out_audio_stream = output_container.add_stream(
                        "aac", rate=in_audio_stream.rate or 44100
                    )
                    out_audio_stream.bit_rate = 192000

            if in_video_stream is None:
                raise ValueError(f"No video stream found in {file_path}")

            # Track first DTS per stream to normalize timestamps
            first_dts = {}

            # Demux and remux
            streams_to_demux = []
            if in_video_stream:
                streams_to_demux.append(in_video_stream)
            if in_audio_stream:
                streams_to_demux.append(in_audio_stream)

            for packet in input_container.demux(streams_to_demux):
                if packet.dts is None:
                    continue

                try:
                    if packet.stream == in_video_stream:
                        # Normalize DTS
                        if in_video_stream.index not in first_dts:
                            first_dts[in_video_stream.index] = packet.dts
                        packet.dts -= first_dts[in_video_stream.index]
                        packet.pts -= first_dts[in_video_stream.index]
                        if packet.dts < 0:
                            continue
                        packet.stream = out_video_stream
                        output_container.mux(packet)

                    elif packet.stream == in_audio_stream and out_audio_stream:
                        # Decode and re-encode audio to AAC
                        for frame in packet.decode():
                            frame.pts = None  # Let encoder set pts
                            for out_packet in out_audio_stream.encode(frame):
                                output_container.mux(out_packet)
                except (av.InvalidDataError, av.error.FFmpegError):
                    continue

            # Flush audio encoder
            if out_audio_stream:
                for out_packet in out_audio_stream.encode(None):
                    output_container.mux(out_packet)

    return output_path


async def async_convert_file(file_path: str) -> str | None:
    """Converts a video file to MP4 format using PyAV.

    Video stream is copied (no re-encoding), audio is re-encoded to AAC 192k.
    """
    if not os.path.exists(file_path):
        logger.error(f"Input file not found: {file_path}")
        return None

    base, ext = os.path.splitext(file_path)
    output_path = base + ".mp4" if ext.lower() == ".dav" else file_path + ".mp4"

    logger.info(
        f"Converting {os.path.basename(file_path)} to {os.path.basename(output_path)}"
    )

    try:
        await _run_in_thread_with_timeout(
            _remux_dav_to_mp4_sync, file_path, output_path
        )
        logger.info(
            f"Successfully converted {os.path.basename(file_path)} to {os.path.basename(output_path)}"
        )
        return output_path
    except TimeoutError:
        logger.error(
            f"Conversion timed out for {os.path.basename(file_path)} after {FFMPEG_TIMEOUT}s"
        )
        return None
    except Exception as e:
        logger.error(f"Failed to convert {os.path.basename(file_path)}: {e}")
        return None


def _is_frame_corrupt(image) -> bool:
    """Check if a decoded frame is corrupt (solid green, half-green, etc.)."""
    w, h = image.size

    # Check full frame and sub-regions (HEVC corruption often appears as a
    # solid-green right half while the left decodes partially).
    regions = [
        (0, 0, w, h),  # full frame
        (w // 2, 0, w, h),  # right half
        (0, h // 2, w, h),  # bottom half
    ]
    for box in regions:
        crop = image.crop(box)
        extrema = crop.getextrema()
        # If all RGB channels span < 10 values, the region is near-solid = corrupt
        if all((hi - lo) < 10 for lo, hi in extrema[:3]):
            return True
    return False


def _create_screenshot_sync(
    video_path: str,
    output_path: str,
    time_offset: str,
    max_dim: int | None = None,
    quality: int = 95,
) -> bool:
    """Synchronous implementation: extract a single frame as JPEG.

    For HEVC stream-copy files, seeking can land between keyframes and produce
    corrupt (green) frames.  Strategy: try the requested offset first, then
    fall back to progressively later positions until a clean frame is found.

    ``max_dim`` (longest-side pixels) and ``quality`` (1-100) let callers
    cap the output size — the NTFY notification path uses 1280/75 to stay
    under ntfy.sh's ~4 MB free-tier attachment cap. The default leaves
    full-resolution / quality-95 output unchanged for everything else.
    """
    # Parse time offset string (HH:MM:SS or seconds)
    try:
        parts = time_offset.split(":")
        if len(parts) == 3:
            seconds = int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
        elif len(parts) == 2:
            seconds = int(parts[0]) * 60 + float(parts[1])
        else:
            seconds = float(time_offset)
    except (ValueError, IndexError):
        seconds = 1.0

    with av_open_read(video_path) as container:
        stream = container.streams.video[0]
        duration = float(stream.duration * stream.time_base) if stream.duration else 0

        # Try several seek positions: requested offset, then 30s, 60s, 10% in, 25% in
        seek_targets = [seconds]
        for extra in [30, 60]:
            if extra not in seek_targets:
                seek_targets.append(extra)
        if duration > 0:
            for pct in [0.10, 0.25]:
                t = duration * pct
                if t not in seek_targets:
                    seek_targets.append(t)

        for seek_sec in seek_targets:
            if duration > 0 and seek_sec >= duration:
                continue

            target_pts = int(seek_sec / stream.time_base)
            container.seek(target_pts, stream=stream)

            # Decode up to 60 frames (~3s at 20fps) to find a clean one
            for i, frame in enumerate(container.decode(video=0)):
                if i >= 60:
                    break
                image = frame.to_image()
                if not _is_frame_corrupt(image):
                    if max_dim:
                        image.thumbnail(
                            (max_dim, max_dim),
                            resample=image.Resampling.LANCZOS
                            if hasattr(image, "Resampling")
                            else 1,
                        )
                    image.save(output_path, "JPEG", quality=quality, optimize=True)
                    return True

        # All attempts failed
        logger.warning(
            f"Could not find a non-corrupt frame in {os.path.basename(video_path)}"
        )
        return False


async def create_screenshot(
    video_path: str,
    output_path: str,
    time_offset: str = "00:00:01",
    max_dim: int | None = None,
    quality: int = 95,
) -> bool:
    """Creates a screenshot from a video file.

    Pass ``max_dim``/``quality`` to produce a smaller JPEG (NTFY
    notifications need to stay under ntfy.sh's free-tier attachment
    cap of ~4 MB; 4K Reolink panoramas at quality 95 routinely
    exceed that).
    """
    try:
        result = await _run_in_thread_with_timeout(
            _create_screenshot_sync,
            video_path,
            output_path,
            time_offset,
            max_dim,
            quality,
            timeout=60,
        )
        if result:
            logger.info(
                f"Successfully created screenshot for {os.path.basename(video_path)}"
            )
        return result
    except Exception as e:
        logger.error(
            f"Failed to create screenshot for {os.path.basename(video_path)}: {e}"
        )
        return False


def _trim_video_sync(
    input_path: str,
    output_path: str,
    start_offset: str,
    duration: str | None,
    timeline_bounds: list[float] | None = None,
) -> bool:
    """Synchronous implementation: trim video with stream copy."""
    # Parse start offset
    try:
        parts = start_offset.split(":")
        if len(parts) == 3:
            start_seconds = int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
        elif len(parts) == 2:
            start_seconds = int(parts[0]) * 60 + float(parts[1])
        else:
            start_seconds = float(start_offset)
    except (ValueError, IndexError):
        start_seconds = 0.0

    # Parse duration
    duration_seconds = None
    if duration:
        try:
            parts = duration.split(":")
            if len(parts) == 3:
                duration_seconds = (
                    int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
                )
            elif len(parts) == 2:
                duration_seconds = int(parts[0]) * 60 + float(parts[1])
            else:
                duration_seconds = float(duration)
        except (ValueError, IndexError):
            pass

    with av_open_read(input_path) as input_container:
        with av_open_write(
            output_path, options={"movflags": "faststart"}
        ) as output_container:
            # Create output streams as copies of input streams
            stream_map = {}
            for in_stream in input_container.streams:
                if in_stream.type in ("video", "audio"):
                    out_stream = output_container.add_stream_from_template(in_stream)
                    stream_map[in_stream] = out_stream

            if not stream_map:
                raise ValueError(f"No video/audio streams found in {input_path}")

            # Seek to start position
            video_stream = input_container.streams.video[0]
            target_pts = int(start_seconds / video_stream.time_base)
            input_container.seek(target_pts, stream=video_stream)

            # Track first DTS per stream for normalization
            first_dts = {}
            end_pts = None
            first_video_pts = None
            last_video_end = None

            if duration_seconds is not None:
                end_pts = int(
                    (start_seconds + duration_seconds) / video_stream.time_base
                )

            for packet in input_container.demux(list(stream_map.keys())):
                if packet.dts is None:
                    continue

                # Check if we've passed the end time
                if (
                    end_pts is not None
                    and packet.stream == video_stream
                    and packet.dts > end_pts
                ):
                    break

                try:
                    in_stream = packet.stream
                    out_stream = stream_map[in_stream]

                    # Normalize timestamps
                    if in_stream.index not in first_dts:
                        first_dts[in_stream.index] = packet.dts
                    source_pts = packet.pts
                    source_duration = packet.duration or 0
                    packet.dts -= first_dts[in_stream.index]
                    packet.pts -= first_dts[in_stream.index]
                    if packet.dts < 0:
                        continue

                    packet.stream = out_stream
                    output_container.mux(packet)
                    if in_stream == video_stream and source_pts is not None:
                        first_video_pts = (
                            source_pts
                            if first_video_pts is None
                            else min(first_video_pts, source_pts)
                        )
                        source_end = source_pts + source_duration
                        last_video_end = (
                            source_end
                            if last_video_end is None
                            else max(last_video_end, source_end)
                        )
                except (av.InvalidDataError, av.error.FFmpegError):
                    continue

            if (
                timeline_bounds is not None
                and first_video_pts is not None
                and last_video_end is not None
            ):
                origin = first_dts[video_stream.index]
                if origin <= first_video_pts < last_video_end:
                    timeline_bounds.extend(
                        float(i * video_stream.time_base)
                        for i in (origin, first_video_pts, last_video_end)
                    )

    return True


async def trim_video(
    input_path: str, output_path: str, start_offset: str, duration: str | None = None
) -> bool:
    """Trims a video file using stream copy via PyAV.

    Writes to a temp file first, then renames on success so a crash
    never leaves a partial MP4 at the final path.
    """
    logger.info(
        f"Trimming {os.path.basename(input_path)} to {os.path.basename(output_path)}"
    )
    temp_output = output_path + ".tmp"
    timeline_bounds: list[float] = []
    try:
        result = await _run_in_thread_with_timeout(
            _trim_video_sync,
            input_path,
            temp_output,
            start_offset,
            duration,
            timeline_bounds,
        )
        if result:
            os.replace(temp_output, output_path)
            if len(timeline_bounds) == 3:
                origin, start, end = timeline_bounds
                save_media_spans(
                    output_path,
                    trim_media_spans(read_media_spans(input_path), origin, start, end),
                )
            logger.info(
                f"Successfully trimmed {os.path.basename(input_path)} to {os.path.basename(output_path)}"
            )
        else:
            _cleanup_temp(temp_output)
        return result
    except TimeoutError:
        logger.error(f"Trim timed out after {FFMPEG_TIMEOUT}s")
        _cleanup_temp(temp_output)
        return False
    except Exception as e:
        logger.error(f"Error during trim: {e}")
        _cleanup_temp(temp_output)
        return False


def _encode_silence(
    out_audio_stream, output_container, template_frame, seconds: float
) -> None:
    """Encode ``seconds`` of silence into ``out_audio_stream`` and mux it.

    Silence frames are built in the same sample format / layout / rate as a
    previously-decoded real frame (``template_frame``) so the AAC encoder
    accepts them on the exact path it already accepted the camera audio —
    no resampling or layout surprises.
    """
    import numpy as np

    rate = template_frame.sample_rate
    if not rate or seconds <= 0:
        return
    fmt = template_frame.format
    layout = template_frame.layout
    dtype = _SILENCE_DTYPE.get(fmt.name, "float32")
    nchannels = len(layout.channels)
    total_samples = int(round(seconds * rate))
    chunk = 1024
    written = 0
    while written < total_samples:
        n = min(chunk, total_samples - written)
        if fmt.is_planar:
            arr = np.zeros((nchannels, n), dtype=dtype)
        else:
            arr = np.zeros((1, n * nchannels), dtype=dtype)
        silence = av.AudioFrame.from_ndarray(arr, format=fmt.name, layout=layout.name)
        silence.sample_rate = rate
        silence.pts = None
        for out_packet in out_audio_stream.encode(silence):
            output_container.mux(out_packet)
        written += n


def detect_audio_video_gaps(
    file_paths: list[str],
    threshold_seconds: float = AUDIO_GAP_WARN_THRESHOLD_SECONDS,
) -> list[dict]:
    """Return source segments whose audio length materially differs from video.

    Each entry is ``{"path", "video_seconds", "audio_seconds", "gap_seconds",
    "kind"}`` where ``gap_seconds`` is the absolute mismatch and ``kind`` is
    ``"short"`` (audio shorter than video) or ``"long"`` (audio longer). A
    segment with no audio stream reports the full video length as a short gap.

    This is the user-facing signal: ``_combine_copy`` pads short audio with
    silence and trims long audio so playback stays in sync, but the camera
    manager still wants to know a segment's audio didn't match its video
    (almost always a camera glitch).
    """
    gaps: list[dict] = []
    for path in file_paths:
        try:
            with av_open_read(path) as container:
                video = next((s for s in container.streams if s.type == "video"), None)
                audio = next((s for s in container.streams if s.type == "audio"), None)
                if video is None:
                    continue
                if video.duration:
                    video_seconds = float(video.duration * video.time_base)
                elif container.duration:
                    video_seconds = container.duration / 1_000_000
                else:
                    continue
                if audio is not None and audio.duration:
                    audio_seconds = float(audio.duration * audio.time_base)
                else:
                    audio_seconds = 0.0
                gap = video_seconds - audio_seconds
                if abs(gap) > threshold_seconds:
                    gaps.append(
                        {
                            "path": path,
                            "video_seconds": video_seconds,
                            "audio_seconds": audio_seconds,
                            "gap_seconds": abs(gap),
                            "kind": "short" if gap > 0 else "long",
                        }
                    )
        except Exception as exc:
            logger.warning(f"COMBINE: audio-gap probe failed for {path}: {exc}")
    return gaps


def _last_keyframe_pts_seconds(file_path: str, before_seconds: float) -> float | None:
    """Return the largest keyframe pts (in seconds) at or before *before_seconds*.

    A cheap metadata-only pass: demux the video stream without decoding and track
    the latest keyframe whose pts is <= *before_seconds*. The cut for a corrupt
    segment must land here so the muxed stream ends on a complete I-frame with no
    dangling P/B references — cutting at the raw corrupt second lands mid-GOP and
    leaves an incomplete access unit that ``avcodec_send_packet`` later rejects.

    Returns ``None`` if no keyframe exists at/before *before_seconds* (corruption
    in the very first GOP), in which case the caller must drop the segment's video
    entirely rather than emit a broken stream.
    """
    with av_open_read(file_path) as container:
        if not container.streams.video:
            return None
        video_stream = container.streams.video[0]
        time_base = video_stream.time_base
        if time_base is None:
            return None
        last_kf_pts: float | None = None
        for packet in container.demux(video_stream):
            if packet.pts is None or not packet.is_keyframe:
                continue
            pts_s = float(packet.pts * time_base)
            if pts_s <= before_seconds:
                if last_kf_pts is None or pts_s > last_kf_pts:
                    last_kf_pts = pts_s
            else:
                # Packets are demuxed in dts order; once a keyframe's pts passes
                # the threshold we could still see an earlier-pts keyframe (open
                # GOP reordering), so don't break — but the common case stops here.
                continue
        return last_kf_pts


def detect_video_decode_corruption(
    file_paths: list[str],
    window_seconds: float = DECODE_PROBE_WINDOW_SECONDS,
) -> list[dict]:
    """Return source segments that decode partway then hit a corrupt region.

    The sibling of :func:`detect_audio_video_gaps` for the case audio/video
    *duration* matching can't catch: the 06.08 segment decoded fine to 287.07s,
    then ``avcodec_send_packet`` raised and ~13s was undecodable, yet the
    container's *duration* still read the full 300s (the corrupt packets carry
    PTS), so the audio-gap detector saw nothing wrong. Only a decode probe trips
    on it.

    Each entry is ``{"path", "corrupt_start_seconds", "cut_seconds",
    "video_seconds", "lost_seconds"}`` where ``corrupt_start_seconds`` is where
    decoding first failed, ``cut_seconds`` is the keyframe-aligned point where the
    combine actually cuts the segment's video (the last GOP boundary at/before the
    corrupt second — ``None`` if no keyframe precedes it), ``video_seconds`` the
    segment's container duration, and ``lost_seconds`` the trailing span removed
    by the combine degrade path (measured from ``cut_seconds`` so it reflects the
    real, keyframe-aligned cut). ``_combine_copy`` consumes ``corrupt_start_seconds``
    to locate the same keyframe and drop the dead video region on a GOP boundary.

    This is an EXPENSIVE full decode-and-discard of every segment, so it is NOT run
    proactively. It is the *localize* half of the reactive recovery
    (:mod:`video_grouper.task_processors.corrupt_recovery`): it runs only after a
    pipeline decode step has already failed on a game, i.e. one already known to be
    corrupt. The recovery then re-combines with these cuts, flags ``video_loss``, and
    sends the NTFY warning, so a corrupt game isn't shipped as if perfect.
    """
    corruptions: list[dict] = []
    for path in file_paths:
        try:
            corrupt_start = _decode_probe_sync(path, window_seconds)
        except Exception as exc:
            logger.warning(f"COMBINE: decode probe failed for {path}: {exc}")
            continue
        if corrupt_start is None:
            continue
        video_seconds = corrupt_start
        try:
            dur = _get_video_duration_sync(path)
            if dur is not None:
                video_seconds = dur
        except Exception:
            pass
        # Keyframe-align the cut so lost_seconds reflects the real GOP-boundary
        # cut the combine will make, not the raw corrupt second.
        cut_seconds: float | None
        try:
            cut_seconds = _last_keyframe_pts_seconds(path, corrupt_start)
        except Exception as exc:
            logger.warning(f"COMBINE: keyframe scan failed for {path}: {exc}")
            cut_seconds = None
        # No keyframe at/before the corrupt point => first-GOP corruption; the
        # combine drops the whole segment's video, so the entire span is lost.
        effective_cut = cut_seconds if cut_seconds is not None else 0.0
        lost_seconds = max(0.0, video_seconds - effective_cut)
        corruptions.append(
            {
                "path": path,
                "corrupt_start_seconds": corrupt_start,
                "cut_seconds": cut_seconds,
                "video_seconds": video_seconds,
                "lost_seconds": lost_seconds,
            }
        )
    return corruptions


def _has_b_frames(stream) -> bool:
    try:
        return bool(stream.codec_context.has_b_frames)
    except AttributeError:
        return True  # unknown: don't cut


# How far back from a segment's end to look for the next segment's first packet.
# The Duo 3 overlaps 0.5-3.9 s at each one-minute roll.
_OVERLAP_SEARCH_SECONDS = 15.0


def _first_video_packet(path: str) -> bytes | None:
    """The bytes of a segment's first video packet, when it is a keyframe."""
    with av_open_read(path) as container:
        video = next((s for s in container.streams if s.type == "video"), None)
        if video is None:
            return None
        for packet in container.demux(video):
            if packet.dts is None or not packet.size:
                continue
            return bytes(packet) if packet.is_keyframe else None
    return None


def overlap_cut_seconds(previous: str, following: str) -> float | None:
    """Where *previous* should end so it doesn't repeat the start of *following*.

    The camera opens a new segment from its pre-record buffer, so the new file
    begins with a keyframe the previous file already holds, byte for byte, a few
    seconds before its end. Returns that packet's time in *previous* (seconds
    from its first packet, as the combine counts it), or None when there is no
    such packet: the segments don't overlap. An exact match, not a time
    estimate: camera file names are whole seconds and can be off by several.
    Only for video without B-frames, where cutting before a keyframe leaves
    every kept frame decodable.
    """
    try:
        target = _first_video_packet(following)
        if target is None:
            return None
        with av_open_read(previous) as container:
            video = next((s for s in container.streams if s.type == "video"), None)
            if video is None or not video.time_base or _has_b_frames(video):
                return None
            time_base = video.time_base
            first_dts = next(
                (p.dts for p in container.demux(video) if p.dts is not None), None
            )
            if first_dts is None:
                return None
            length = (
                float(video.duration * time_base)
                if video.duration
                else (container.duration or 0) / 1_000_000
            )
            look_from = max(0.0, length - _OVERLAP_SEARCH_SECONDS)
            container.seek(
                int(look_from / time_base) + first_dts,
                stream=video,
                backward=True,
                any_frame=False,
            )
            for packet in container.demux(video):
                if (
                    packet.pts is not None
                    and packet.is_keyframe
                    and packet.size == len(target)
                    and bytes(packet) == target
                ):
                    return float((packet.pts - first_dts) * time_base)
    except Exception as exc:  # noqa: BLE001 - a failed check never blocks the combine
        logger.warning(
            "COMBINE: could not compare %s with %s for overlap (not cut): %s",
            os.path.basename(previous),
            os.path.basename(following),
            exc,
        )
    return None


def overlap_cuts(file_paths: list[str]) -> dict[str, float]:
    """Seconds to keep of each segment whose end the next segment repeats."""
    cuts = {}
    for previous, following in zip(file_paths, file_paths[1:], strict=False):
        cut = overlap_cut_seconds(previous, following)
        if cut is not None and cut > 0:
            cuts[previous] = cut
    return cuts


def _combine_videos_sync(
    file_paths: list[str],
    output_path: str,
    camera_name: str | None = None,
    camera_type: str | None = None,
    corrupt_starts: dict[str, float] | None = None,
    timeline: list[MediaSpan] | None = None,
    keep_seconds: dict[str, float] | None = None,
) -> bool:
    """Synchronous implementation: concatenate multiple video files (video copy, AAC re-encode).

    Uses stream copy for video regardless of codec (H.264, HEVC, etc.) for speed.
    HEVC-to-H.264 transcoding is deferred to later pipeline stages (trim/autocam)
    where the video is shorter and transcoding is practical.

    ``corrupt_starts`` maps a segment path to the second where its video becomes
    undecodable (from :func:`detect_video_decode_corruption`). The combine cuts
    each such segment's video at that point so the dead region is dropped instead
    of muxed as garbage; the audio-align step then trims that segment's audio to
    the shortened video, keeping A/V in sync with the corrupt span removed.
    """
    if not file_paths:
        raise ValueError("No files to combine")

    with av_open_write(
        output_path, options={"movflags": "faststart"}
    ) as output_container:
        # Write camera metadata if available
        if camera_name:
            output_container.metadata["camera_name"] = camera_name
            if camera_type:
                output_container.metadata["camera_type"] = camera_type
                output_container.metadata["comment"] = (
                    f"Camera: {camera_name} ({camera_type})"
                )
            else:
                output_container.metadata["comment"] = f"Camera: {camera_name}"
        out_video_stream = None
        out_audio_stream = None

        # Probe the first file to set up output streams
        with av_open_read(file_paths[0]) as probe:
            for stream in probe.streams:
                if stream.type == "video" and out_video_stream is None:
                    out_video_stream = output_container.add_stream_from_template(stream)
                elif stream.type == "audio" and out_audio_stream is None:
                    out_audio_stream = output_container.add_stream(
                        "aac", rate=stream.rate or 44100
                    )
                    out_audio_stream.bit_rate = 192000

        if out_video_stream is None:
            raise ValueError("No video stream found in first input file")

        if keep_seconds is None:
            keep_seconds = overlap_cuts(file_paths)
        return _combine_copy(
            file_paths,
            output_container,
            out_video_stream,
            out_audio_stream,
            corrupt_starts or {},
            timeline,
            keep_seconds,
        )


def _combine_copy(
    file_paths: list[str],
    output_container,
    out_video_stream,
    out_audio_stream,
    corrupt_starts: dict[str, float] | None = None,
    timeline: list[MediaSpan] | None = None,
    keep_seconds: dict[str, float] | None = None,
) -> bool:
    """Concatenate files using stream copy (fast path for H.264 input).

    Video packets are stream-copied with a per-segment PTS offset. Audio is
    decoded and re-encoded contiguously, then — crucially — each segment's
    audio is topped up with silence to match that segment's own video duration
    before moving to the next file. Without that pad, a segment whose camera
    audio is short (e.g. the mic dropped for the last ~12s of a 5-minute file)
    would leave its audio track short while video advanced the full length, so
    every later segment's audio would land earlier than its video and the whole
    game would drift out of sync. Padding confines a camera audio gap to
    trailing silence inside the one bad segment.

    The mirror case is handled too: if a segment's audio overruns its video
    (audio longer than video), the excess audio is trimmed so it can't push
    later segments' audio ahead of their video. ``detect_audio_video_gaps``
    surfaces either condition to the user as an NTFY warning.

    ``corrupt_starts`` (path -> second) marks segments with an undecodable
    region (from :func:`detect_video_decode_corruption`). For such a segment we
    DEGRADE rather than mux garbage, and the cut is KEYFRAME-AWARE: we first scan
    the segment's video packets for the last keyframe (``packet.is_keyframe``)
    whose pts is at/before the corrupt second, then mux only video packets up to
    and including that keyframe's GOP. Cutting at the raw corrupt second would
    land mid-GOP and leave dangling P/B frames whose access unit is incomplete,
    so the muxed stream would still explode ``avcodec_send_packet`` on decode —
    the exact defect this guards against. Ending on a GOP boundary keeps the
    output fully decodable. If no keyframe precedes the corrupt second (corruption
    in the first GOP), the segment's video is dropped entirely rather than emit a
    broken stream. The per-segment audio target is shrunk to the keyframe cut too,
    so the existing audio-trim/pad logic re-aligns that segment's audio to its
    now-shorter video — A/V stays in sync with the corrupt region removed.

    ``keep_seconds`` (path -> seconds) keeps only the first that many seconds of
    a segment's video: up to the packet where the next segment begins (see
    :func:`overlap_cut_seconds`). The camera starts each segment a few seconds
    before it closes the previous one, so without the cut every roll repeats
    those seconds. Cutting the earlier segment's tail keeps each segment's
    ``source_offset`` at 0, and the next segment's span is marked ``continues``:
    it starts exactly where the previous one ends. It is applied only to a stream
    without B-frames, where dropping trailing frames leaves every kept frame
    decodable; the audio is trimmed to the cut like a corrupt segment's.
    """
    corrupt_starts = corrupt_starts or {}
    keep_seconds = keep_seconds or {}
    video_pts_offset = 0
    timeline_time_base = None
    mixed_time_bases = False
    # A decoded real frame, reused as the format/layout/rate template for any
    # silence we synthesize. Captured from the first segment that has audio.
    audio_template = None
    # The previous segment was cut where this one begins (a packet-exact join).
    joins_previous = False

    for file_path in file_paths:
        # If this segment was flagged corrupt, cut its video on a GOP boundary
        # (the last keyframe at/before the corrupt second) instead of muxing the
        # garbage that follows. A raw mid-GOP cut leaves an incomplete access
        # unit the decoder later rejects, so first resolve the keyframe pts.
        seg_corrupt_s = corrupt_starts.get(file_path)
        # Keyframe-aligned cut point (raw pts seconds) for a corrupt segment;
        # 0.0 when its video is dropped wholesale. Only meaningful when
        # ``seg_corrupt_s`` is not None.
        seg_cut_s: float = 0.0
        drop_segment_video = False
        if seg_corrupt_s is not None:
            last_kf_pts = _last_keyframe_pts_seconds(file_path, seg_corrupt_s)
            if last_kf_pts is None:
                # Corruption in the very first GOP: there is no clean keyframe to
                # end on, so dropping the whole segment's video is the only way to
                # avoid emitting a broken stream.
                drop_segment_video = True
                seg_cut_s = 0.0
                logger.error(
                    "COMBINE: %s is corrupt within its first GOP (no keyframe "
                    "at/before %.1fs); dropping this segment's video entirely",
                    os.path.basename(file_path),
                    seg_corrupt_s,
                )
            else:
                seg_cut_s = last_kf_pts
        with av_open_read(file_path) as input_container:
            in_video = None
            in_audio = None
            for stream in input_container.streams:
                if stream.type == "video" and in_video is None:
                    in_video = stream
                elif stream.type == "audio" and in_audio is None:
                    in_audio = stream

            streams_to_demux = []
            if in_video:
                streams_to_demux.append(in_video)
            if in_audio:
                streams_to_demux.append(in_audio)

            first_dts = {}
            max_video_pts = 0
            seg_audio_samples = 0
            seg_audio_rate = 0
            segment_start = None
            segment_end = None
            # Metadata video duration for this segment. Needed to trim
            # overrunning audio mid-stream, since the decode-accurate
            # ``max_video_pts`` isn't known until after the demux loop.
            seg_video_target_s = None
            if in_video is not None and in_video.duration:
                seg_video_target_s = float(in_video.duration * in_video.time_base)
            # A corrupt segment's metadata duration still reads the full length
            # (the bad packets carry PTS), so clamp the audio target to the
            # keyframe cut point — otherwise audio would be trimmed/padded to dead
            # video.
            if seg_corrupt_s is not None:
                seg_video_target_s = (
                    seg_cut_s
                    if seg_video_target_s is None
                    else min(seg_video_target_s, seg_cut_s)
                )
                if not drop_segment_video:
                    logger.warning(
                        "COMBINE: cutting corrupt video region in %s at GOP "
                        "boundary %.3fs (corruption first seen ~%.1fs; dropping "
                        "the undecodable tail)",
                        os.path.basename(file_path),
                        seg_cut_s,
                        seg_corrupt_s,
                    )

            # Seconds of this segment's video to keep (None: all of it).
            seg_keep_s = keep_seconds.get(file_path)
            # How far this segment's audio may run past its video before the
            # rest is dropped.
            seg_audio_slack_s = _AUDIO_PAD_EPSILON_SECONDS
            if seg_keep_s is not None and in_video is not None:
                if _has_b_frames(in_video):
                    logger.warning(
                        "COMBINE: not cutting the overlap at the end of %s: "
                        "its video has B-frames",
                        os.path.basename(file_path),
                    )
                    seg_keep_s = None
                elif seg_video_target_s is None or seg_keep_s < seg_video_target_s:
                    # The cut is inside this segment. Its audio stops at the cut
                    # too, with no slack: the next segment's audio already holds
                    # those seconds, and a slack at every roll would add up.
                    seg_video_target_s = seg_keep_s
                    seg_audio_slack_s = 0.0
            seg_keep_pts = (
                round(seg_keep_s / in_video.time_base)
                if seg_keep_s is not None
                and in_video is not None
                and in_video.time_base
                else None
            )
            dropped_overlap = 0

            for packet in input_container.demux(streams_to_demux):
                if packet.dts is None:
                    continue

                try:
                    if packet.stream == in_video:
                        # Cut the dead region on a GOP boundary BEFORE normalizing:
                        # ``seg_cut_s`` is the keyframe pts in *raw* seconds (same
                        # frame of reference as :func:`_last_keyframe_pts_seconds`),
                        # so compare the raw pts here. Drop this corrupt segment's
                        # video once its pts passes the keyframe cut, so the muxed
                        # stream ends on a complete I-frame (no dangling P/B
                        # references) and the garbage tail never lands in the
                        # output. ``drop_segment_video`` drops it wholesale when no
                        # clean keyframe precedes the corruption.
                        if drop_segment_video:
                            continue
                        if (
                            seg_corrupt_s is not None
                            and seg_cut_s is not None
                            and in_video.time_base
                            and packet.pts is not None
                            and float(packet.pts * in_video.time_base) > seg_cut_s
                        ):
                            continue

                        # Normalize and offset
                        if in_video.index not in first_dts:
                            first_dts[in_video.index] = packet.dts
                        packet.dts -= first_dts[in_video.index]
                        packet.pts -= first_dts[in_video.index]
                        if packet.dts < 0:
                            continue
                        # The next segment already holds this moment.
                        if seg_keep_pts is not None and packet.pts >= seg_keep_pts:
                            dropped_overlap += 1
                            continue

                        # Track max pts for offset calculation
                        if packet.pts is not None:
                            end_pts = packet.pts + (packet.duration or 0)
                            if end_pts > max_video_pts:
                                max_video_pts = end_pts

                        packet.dts += video_pts_offset
                        packet.pts += video_pts_offset
                        packet_pts = packet.pts
                        packet_end = packet_pts + (packet.duration or 0)
                        packet.stream = out_video_stream
                        output_container.mux(packet)
                        segment_start = (
                            packet_pts
                            if segment_start is None
                            else min(segment_start, packet_pts)
                        )
                        segment_end = (
                            packet_end
                            if segment_end is None
                            else max(segment_end, packet_end)
                        )

                    elif packet.stream == in_audio and out_audio_stream:
                        for frame in packet.decode():
                            if audio_template is None:
                                audio_template = frame
                            if frame.sample_rate:
                                seg_audio_rate = frame.sample_rate
                            # Trim: once this segment's audio already covers its
                            # video (plus tolerance), drop the rest so a too-long
                            # audio track can't push later segments' audio ahead
                            # of their video.
                            if (
                                seg_video_target_s is not None
                                and seg_audio_rate
                                and seg_audio_samples / seg_audio_rate
                                > seg_video_target_s + seg_audio_slack_s
                            ):
                                continue
                            seg_audio_samples += frame.samples
                            frame.pts = None
                            for out_packet in out_audio_stream.encode(frame):
                                output_container.mux(out_packet)
                except (av.InvalidDataError, av.error.FFmpegError):
                    continue

            if dropped_overlap:
                logger.info(
                    "COMBINE: cut %s at %.2fs, where the next segment begins "
                    "(%d overlapping frames left out)",
                    os.path.basename(file_path),
                    seg_keep_s,
                    dropped_overlap,
                )

            # Keep cumulative audio aligned with cumulative video: pad this
            # segment's audio with silence up to its own video duration. Only
            # acts on a meaningful shortfall (> epsilon) and only once we have a
            # template frame to synthesize silence from.
            if out_audio_stream is not None and in_video is not None and seg_audio_rate:
                seg_video_seconds = float(max_video_pts * in_video.time_base)
                seg_audio_seconds = seg_audio_samples / seg_audio_rate
                deficit = seg_video_seconds - seg_audio_seconds
                if deficit > _AUDIO_PAD_EPSILON_SECONDS and audio_template is not None:
                    logger.info(
                        "COMBINE: padding %.1fs of silence for %s "
                        "(audio %.1fs < video %.1fs)",
                        deficit,
                        os.path.basename(file_path),
                        seg_audio_seconds,
                        seg_video_seconds,
                    )
                    _encode_silence(
                        out_audio_stream, output_container, audio_template, deficit
                    )

            if timeline is not None and in_video is not None and in_video.time_base:
                time_base = in_video.time_base
                if timeline_time_base is None:
                    timeline_time_base = time_base
                mixed_time_bases |= timeline_time_base != time_base
                if (
                    segment_start is not None
                    and segment_end is not None
                    and segment_start < segment_end
                ):
                    span = MediaSpan(
                        file_name=os.path.basename(file_path),
                        source_offset=0.0,
                        video_start=float(segment_start * time_base),
                        duration=float((segment_end - segment_start) * time_base),
                    )
                    if joins_previous:
                        span["continues"] = True
                    timeline.append(span)
            joins_previous = dropped_overlap > 0
            video_pts_offset += max_video_pts

    if timeline is not None and mixed_time_bases:
        timeline.clear()

    # Flush audio encoder
    if out_audio_stream:
        for out_packet in out_audio_stream.encode(None):
            output_container.mux(out_packet)

    return True


async def combine_videos(
    file_paths: list[str],
    output_path: str,
    camera_name: str | None = None,
    camera_type: str | None = None,
    corrupt_starts: dict[str, float] | None = None,
    keep_seconds: dict[str, float] | None = None,
) -> bool:
    """Combines multiple video files into a single MP4 using PyAV.

    Writes to a temp file first, then renames on success so a crash
    never leaves a partial MP4 at the final path.

    Args:
        file_paths: List of input file paths to concatenate.
        output_path: Path for the combined output file.
        camera_name: Optional camera name to embed in MP4 metadata.
        camera_type: Optional camera type to embed in MP4 metadata.
        corrupt_starts: Optional map of segment path -> second where its video
            becomes undecodable (from :func:`detect_video_decode_corruption`).
            Each such segment's video is cut at that point so the dead region is
            dropped rather than muxed as garbage.
        keep_seconds: Optional map of segment path -> seconds of its video to
            keep. By default each segment is cut where the next one begins, when
            the next one repeats its end (:func:`overlap_cuts`).
    """
    logger.info(
        f"Combining {len(file_paths)} videos to {os.path.basename(output_path)}"
    )
    temp_output = output_path + ".tmp"
    timeout = _scaled_timeout(file_paths)
    timeline: list[MediaSpan] = []
    try:
        result = await _run_in_thread_with_timeout(
            _combine_videos_sync,
            file_paths,
            temp_output,
            camera_name,
            camera_type,
            corrupt_starts,
            timeline,
            keep_seconds,
            timeout=timeout,
        )
        if result:
            os.replace(temp_output, output_path)
            save_media_spans(output_path, timeline)
            logger.info(
                f"Successfully combined videos to {os.path.basename(output_path)}"
            )
        else:
            _cleanup_temp(temp_output)
        return result
    except TimeoutError:
        logger.error(f"Combine timed out after {timeout}s")
        _cleanup_temp(temp_output)
        return False
    except Exception as e:
        logger.error(f"Error during combine: {e}")
        _cleanup_temp(temp_output)
        return False


def _extract_clip_reencode_sync(
    input_path: str, start_sec: float, end_sec: float, output_path: str
) -> bool:
    """Decode from the preceding keyframe, then encode the requested range."""
    with av_open_read(input_path) as input_container:
        with av_open_write(output_path) as output_container:
            in_video = input_container.streams.video[0]
            in_audio = None
            for stream in input_container.streams:
                if stream.type == "audio":
                    in_audio = stream
                    break

            # Set up output video with libx264
            frame_rate = in_video.average_rate or in_video.base_rate or 30
            out_video = output_container.add_stream("libx264", rate=frame_rate)
            out_video.codec_context.time_base = CLIP_VIDEO_TIME_BASE
            out_video.width = in_video.width
            out_video.height = in_video.height
            out_video.pix_fmt = "yuv420p"
            out_video.options = {"preset": "fast", "crf": "18"}

            out_audio = None
            if in_audio:
                out_audio = output_container.add_stream(
                    "aac", rate=in_audio.rate or 44100
                )
                out_audio.bit_rate = 128000
            last_video_end = None
            video_done = False
            audio_done = in_audio is None

            # The game clock is relative to the first presented video frame.
            video_origin = (in_video.start_time or 0) * in_video.time_base
            range_start = video_origin + Fraction(str(start_sec))
            range_end = video_origin + Fraction(str(end_sec))
            target_pts = int(range_start / in_video.time_base)
            input_container.seek(target_pts, stream=in_video)

            streams_to_decode = [in_video]
            if in_audio:
                streams_to_decode.append(in_audio)

            for packet in input_container.demux(streams_to_decode):
                if packet.stream == in_video and not video_done:
                    for frame in packet.decode():
                        if frame.pts is None:
                            continue
                        frame_time = frame.pts * frame.time_base
                        if frame_time < range_start:
                            continue
                        if frame_time >= range_end:
                            video_done = True
                            break
                        frame_duration = (
                            frame.duration * frame.time_base
                            if frame.duration
                            else 1 / Fraction(frame_rate)
                        )
                        last_video_end = frame_time + frame_duration
                        frame.pts = round(
                            (frame_time - range_start) / CLIP_VIDEO_TIME_BASE
                        )
                        frame.time_base = CLIP_VIDEO_TIME_BASE
                        for out_packet in out_video.encode(frame):
                            output_container.mux(out_packet)
                elif packet.stream == in_audio and out_audio and not audio_done:
                    for frame in packet.decode():
                        if frame.pts is None:
                            continue
                        frame_start = frame.pts * frame.time_base
                        rate = frame.sample_rate
                        first = max(0, ceil((range_start - frame_start) * rate))
                        last = min(
                            frame.samples, ceil((range_end - frame_start) * rate)
                        )
                        audio_done = (
                            frame_start + Fraction(frame.samples, rate) >= range_end
                        )
                        if first >= last:
                            if audio_done:
                                break
                            continue
                        if first or last < frame.samples:
                            step = (
                                1
                                if frame.format.is_planar
                                else len(frame.layout.channels)
                            )
                            trimmed = frame.to_ndarray()[
                                :, first * step : last * step
                            ].copy()
                            frame = av.AudioFrame.from_ndarray(
                                trimmed,
                                format=frame.format.name,
                                layout=frame.layout.name,
                            )
                            frame.sample_rate = rate
                        frame.pts = round((frame_start - range_start) * rate) + first
                        frame.time_base = Fraction(1, rate)
                        for out_packet in out_audio.encode(frame):
                            output_container.mux(out_packet)
                        if audio_done:
                            break
                if video_done and audio_done:
                    break

            if last_video_end is None:
                raise ValueError("No video frames in the requested range")
            if not video_done and range_end - last_video_end > in_video.time_base:
                raise ValueError("The recording ends before the requested range")

            # Flush encoders
            for out_packet in out_video.encode(None):
                output_container.mux(out_packet)
            if out_audio:
                for out_packet in out_audio.encode(None):
                    output_container.mux(out_packet)

    return True


async def extract_clip(
    input_path: str,
    start_sec: float,
    end_sec: float,
    output_path: str,
    timeout: int = FFMPEG_TIMEOUT,
) -> str:
    """Extract a clip from a video file.

    Re-encodes to cut at the requested game-clock boundaries, even if they
    fall between keyframes.

    Returns:
        The output_path on success.

    Raises:
        RuntimeError: If extraction fails.
    """
    duration = end_sec - start_sec

    try:
        await _run_in_thread_with_timeout(
            _extract_clip_reencode_sync,
            input_path,
            start_sec,
            end_sec,
            output_path,
            timeout=timeout,
        )
    except Exception as exc:
        _cleanup_temp(output_path)
        raise RuntimeError(f"Clip extraction failed: {exc}") from exc

    logger.info(f"Extracted clip: {output_path} ({duration:.1f}s)")
    return output_path


def _compile_clips_sync(clip_paths: list[str], output_path: str) -> bool:
    """Synchronous implementation: concatenate clips with full re-encode."""
    with av_open_write(output_path) as output_container:
        out_video = None
        out_audio = None

        # Probe first clip for stream parameters
        with av_open_read(clip_paths[0]) as probe:
            in_video = probe.streams.video[0]
            in_audio = None
            for stream in probe.streams:
                if stream.type == "audio":
                    in_audio = stream
                    break

            frame_rate = in_video.average_rate or in_video.base_rate or 30
            out_video = output_container.add_stream("libx264", rate=frame_rate)
            out_video.codec_context.time_base = CLIP_VIDEO_TIME_BASE
            out_video.width = in_video.width
            out_video.height = in_video.height
            out_video.pix_fmt = "yuv420p"
            out_video.options = {"preset": "fast", "crf": "18"}

            if in_audio:
                out_audio = output_container.add_stream(
                    "aac", rate=in_audio.rate or 44100
                )
                out_audio.bit_rate = 128000

        # Assign the encoders a single timeline across every input clip.
        # Clearing PTS lets some PyAV builds encode every frame at timestamp zero.
        clip_offset = Fraction(0)
        for clip_path in clip_paths:
            with av_open_read(clip_path) as input_container:
                clip_video = input_container.streams.video[0]
                if not clip_video.duration:
                    raise ValueError("Clip is missing a video duration")
                streams_to_decode = [clip_video]
                if out_audio:
                    streams_to_decode.extend(list(input_container.streams.audio))

                clip_has_video = False
                for packet in input_container.demux(streams_to_decode):
                    frames = packet.decode()
                    if packet.stream.type == "video":
                        for frame in frames:
                            timestamp = frame.pts * frame.time_base + clip_offset
                            frame.pts = round(timestamp / CLIP_VIDEO_TIME_BASE)
                            frame.time_base = CLIP_VIDEO_TIME_BASE
                            clip_has_video = True
                            for out_packet in out_video.encode(frame):
                                output_container.mux(out_packet)
                    elif out_audio:
                        for frame in frames:
                            timestamp = frame.pts * frame.time_base + clip_offset
                            frame.pts = round(timestamp * frame.sample_rate)
                            frame.time_base = Fraction(1, frame.sample_rate)
                            for out_packet in out_audio.encode(frame):
                                output_container.mux(out_packet)

                if not clip_has_video:
                    raise ValueError(
                        f"No video frames in {os.path.basename(clip_path)}"
                    )
                # Extraction timestamps are relative to the requested interval.
                # Keep a leading gap in either stream and advance past both tracks.
                clip_offset += max(
                    ((stream.start_time or 0) + stream.duration) * stream.time_base
                    for stream in streams_to_decode
                    if stream.duration is not None
                )
        # Flush encoders
        for out_packet in out_video.encode(None):
            output_container.mux(out_packet)
        if out_audio:
            for out_packet in out_audio.encode(None):
                output_container.mux(out_packet)

    return True


async def compile_clips(
    clip_paths: list[str],
    output_path: str,
    timeout: int = FFMPEG_TIMEOUT,
) -> str:
    """Compile multiple clips into a single video file.

    Re-encodes to ensure consistent format across clips.

    Returns:
        The output_path on success.

    Raises:
        RuntimeError: If compilation fails.
        ValueError: If clip_paths is empty.
    """
    if not clip_paths:
        raise ValueError("No clips to compile")

    if len(clip_paths) == 1:
        shutil.copy2(clip_paths[0], output_path)
        logger.info(f"Single clip, copied to: {output_path}")
        return output_path

    try:
        await _run_in_thread_with_timeout(
            _compile_clips_sync, clip_paths, output_path, timeout=timeout
        )
    except Exception as e:
        raise RuntimeError(f"Clip compilation failed: {e}") from e

    logger.info(f"Compiled {len(clip_paths)} clips into: {output_path}")
    return output_path
