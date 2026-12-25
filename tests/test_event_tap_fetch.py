"""Event-tap anchors for the phase detector come from the phase-hint port.

Tested against the interface (FakePhaseHintSource via ``fake_integrations``);
the TTT and Null implementations are tested in tests/integrations/phase_hints/.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import video_grouper.task_processors.phase_game_start as pgs
from video_grouper.integrations.phase_hints.sources.ttt import TTTPhaseHintSource
from video_grouper.models import DirectoryState, RecordingFile
from video_grouper.utils.recording_timeline import MediaSpan, save_media_spans

GROUP = "/tmp/2026.06.01-10.00.00"
ZONE = "America/New_York"


async def _fetch_event_tap_anchors(group, storage):
    return await pgs._fetch_event_tap_anchors(group, "none.mp4", storage, ZONE)


@pytest.mark.asyncio
async def test_no_hints_means_detector_only(fake_integrations):
    assert await _fetch_event_tap_anchors(GROUP, None) == {}
    assert fake_integrations.phase_hints.asked == ["2026.06.01-10.00.00"]


@pytest.mark.asyncio
async def test_taps_become_anchors(fake_integrations):
    fake_integrations.phase_hints.taps["2026.06.01-10.00.00"] = [
        {"anchor_type": "event_tap", "label": "kickoff", "video_time_seconds": 600.0},
        {"anchor_type": "event_tap", "label": "kickoff", "video_time_seconds": 604.0},
        {"anchor_type": "event_tap", "label": "game_end", "video_time_seconds": 6000.0},
    ]
    anchors = await _fetch_event_tap_anchors(GROUP, None)
    assert set(anchors) == {"kickoff", "end"}
    assert anchors["kickoff"].confidence == "high"  # 2 agreeing taps
    assert anchors["kickoff"].video_time == 602.0  # median of the cluster
    assert anchors["end"].confidence == "low"  # lone tap


@pytest.mark.asyncio
async def test_a_failing_hint_source_never_breaks_detection(fake_integrations):
    async def boom(group_dir):
        raise RuntimeError("network down")

    fake_integrations.phase_hints.event_taps = boom
    assert await _fetch_event_tap_anchors(GROUP, None) == {}


# What the camera lists: times of day without a time zone. The second file starts
# ten minutes after the first one ended.
LISTING = """
path=/one.mp4&startTime=2026-06-01 10:00:00&endTime=2026-06-01 10:20:00
path=/two.mp4&startTime=2026-06-01 10:30:00&endTime=2026-06-01 10:50:00
"""


@pytest.fixture
def tapped(tmp_path, monkeypatch, fake_integrations):
    """Game start of a recording with these taps on the server: what the detector gets."""

    async def run(*taps, timeline=True):
        group = tmp_path / "2026.06.01-10.00.00"
        group.mkdir()
        combined = group / "combined.mp4"
        combined.write_bytes(b"x")
        state = DirectoryState(str(group), str(tmp_path))
        for file in RecordingFile.from_response(LISTING):
            assert file.start_time.tzinfo is None
            await state.add_file(file.file_path, file)
        if timeline:
            save_media_spans(
                str(combined),
                [
                    MediaSpan(
                        file_name="one.mp4",
                        source_offset=0.0,
                        video_start=0.0,
                        duration=1201.5,
                    ),
                    MediaSpan(
                        file_name="two.mp4",
                        source_offset=0.0,
                        video_start=1201.5,
                        duration=1200.0,
                    ),
                ],
            )
        client = MagicMock()
        client.get_game_session_by_dir.return_value = {"id": "session"}
        client.get_sync_anchors.return_value = [
            {
                "anchor_type": "event_tap",
                "label": label,
                "device_timestamp": f"2026-06-01T{at}Z",
                "device_clock_offset_ms": ahead_ms,
                "video_time_seconds": None,
            }
            for label, at, ahead_ms in taps
        ]
        fake_integrations.phase_hints = TTTPhaseHintSource(client)
        given = {}

        async def detector(*args, anchors=None, **kwargs):
            given.update(anchors)

        monkeypatch.setattr(pgs, "_run_detector", detector)
        config = SimpleNamespace(
            processing=SimpleNamespace(game_start_method="phase_detection"),
            cameras=[SimpleNamespace(type="reolink")],
            app=SimpleNamespace(timezone=ZONE),
        )
        await pgs.maybe_resolve_phase_game_start(
            str(group), str(combined), config, str(tmp_path)
        )
        return {name: anchor.video_time for name, anchor in given.items()}

    return run


@pytest.mark.asyncio
async def test_a_tap_is_placed_by_the_cameras_time_zone(tapped):
    """10:05:01 at the camera, a second after the whistle."""
    assert await tapped(("kickoff", "14:05:01", None)) == {"kickoff": 300.0}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("at", "ahead_ms"), [("14:06:31", 90_000.0), ("14:03:31", -90_000.0)]
)
async def test_a_phone_whose_clock_is_off(tapped, at, ahead_ms):
    assert await tapped(("kickoff", at, ahead_ms)) == {"kickoff": 300.0}


@pytest.mark.asyncio
@pytest.mark.parametrize(("timeline", "second"), [(True, 1201.5), (False, 1200.0)])
async def test_a_hole_between_the_files_is_not_in_the_video(tapped, timeline, second):
    """With the video's exact timeline, and by the files' times without one."""
    found = await tapped(
        ("kickoff", "14:05:01", None),
        ("halftime_start", "14:25:00", None),  # nothing was recorded then
        ("halftime_end", "14:35:01", None),
        timeline=timeline,
    )
    assert found == {"kickoff": 300.0, "second_half": second + 300.0}
