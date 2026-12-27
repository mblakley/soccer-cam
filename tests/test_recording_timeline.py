import pytest

from video_grouper.pipeline.base import StepContext
from video_grouper.pipeline.manifest import PipelineManifest
from video_grouper.pipeline.steps.render import RenderStep, RenderStepConfig
from video_grouper.pipeline.steps.stitch_correct import (
    StitchCorrectStep,
    StitchCorrectStepConfig,
)
from video_grouper.utils import settings_note
from video_grouper.utils.ffmpeg_utils import combine_videos, trim_video
from video_grouper.utils.recording_timeline import read_media_spans


@pytest.fixture(autouse=True)
def mock_ffmpeg():
    yield None


@pytest.fixture(autouse=True)
def mock_file_system():
    yield None


@pytest.mark.asyncio
async def test_trim_reports_the_muxed_keyframe_and_keeps_separate_source_spans(
    tmp_path,
):
    import av

    segments = [tmp_path / name for name in ("first.mp4", "next.mp4")]
    for path in segments:
        with av.open(str(path), "w") as output:
            stream = output.add_stream(
                "libx264", rate=10, options={"g": "20", "sc_threshold": "0", "bf": "2"}
            )
            stream.width = stream.height = 64
            stream.pix_fmt = "yuv420p"
            for level in range(16, 56):
                frame = av.VideoFrame(64, 64, "yuv420p")
                for plane in frame.planes:
                    plane.update(bytes([level]) * plane.buffer_size)
                for packet in stream.encode(frame):
                    output.mux(packet)
            for packet in stream.encode():
                output.mux(packet)

    combined = str(tmp_path / "combined.mp4")
    trimmed = str(tmp_path / "trimmed.mp4")
    note = settings_note._Note({"exposure_mode": "Auto"})
    settings_note._append(segments[0], settings_note._packet(note))
    assert await combine_videos(
        [str(path) for path in segments], combined, settings_note=True
    )
    assert await trim_video(combined, trimmed, "00:00:03", "00:00:07")
    first, second = read_media_spans(trimmed)
    assert (first["file_name"], second["file_name"]) == ("first.mp4", "next.mp4")
    # The actual cut begins on the two-second keyframe, before the requested cut.
    assert first["source_offset"] == pytest.approx(2.0)
    assert second["source_offset"] == 0
    with av.open(trimmed) as clip:
        positions = [float(f.pts * f.time_base) for f in clip.decode(video=0)]
    assert first["video_start"] == pytest.approx(positions[0])
    assert second["video_start"] == pytest.approx(positions[20])
    assert second["video_start"] + second["duration"] == pytest.approx(
        positions[-1] + 0.1
    )

    tracked = str(tmp_path / "tracked.mp4")
    camera_path = tmp_path / "camera_path.json"
    camera_path.write_text('{"frames": [[32, 32, 60]]}', encoding="utf-8")
    manifest = PipelineManifest.load_or_init(tmp_path, trimmed, tracked)
    manifest.put("camera_path_path", str(camera_path))
    profile = tmp_path / "stitch_profile.json"
    profile.write_text(
        '{"source_width": 64, "source_height": 64, "seam_x": 32, "dx_anchors": [[0, 1], [63, 2]]}',
        encoding="utf-8",
    )
    context = StepContext(group_dir=tmp_path, team_name=None, storage_path=tmp_path)
    stitch = StitchCorrectStep(
        StitchCorrectStepConfig(stitch_profile_path=str(profile))
    )
    assert await stitch.run(manifest, context)
    stitched = manifest.get("stitched_path")
    assert stitched
    assert read_media_spans(stitched) == [first, second]
    step = RenderStep(RenderStepConfig(render_output_width=64, render_output_height=64))
    assert await step.run(manifest, context)
    assert read_media_spans(tracked) == [first, second]
    for path in (combined, trimmed, stitched, tracked):
        assert settings_note._read(path) == note
    with av.open(tracked) as clip:
        tracked_positions = [float(f.pts * f.time_base) for f in clip.decode(video=0)]
    assert tracked_positions == pytest.approx(positions)
