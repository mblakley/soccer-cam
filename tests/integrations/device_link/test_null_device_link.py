"""NullDeviceLink (TTT off): always available; sends nothing, every camera
stays enabled (the reply says nothing), no commands or counters ever arrive."""

from types import SimpleNamespace

import pytest

from video_grouper.integrations.device_link import CheckInReply
from video_grouper.integrations.device_link.sources.null import NullDeviceLink
from video_grouper.integrations.registry import IntegrationContext


def test_always_available():
    ctx = IntegrationContext(SimpleNamespace(ttt=SimpleNamespace(enabled=False)), ".")
    assert isinstance(NullDeviceLink.from_context(ctx), NullDeviceLink)


@pytest.mark.asyncio
async def test_every_verb_is_a_no_op_and_the_reply_says_nothing():
    link = NullDeviceLink()
    assert await link.register({"ffmpeg": True}) is None
    reply = await link.check_in(120)
    assert reply == CheckInReply()
    assert reply.camera_enabled is None and reply.commands == []
    assert reply.work_version is None and reply.schedule_version is None
    assert reply.reached is False
    # No commands arrive with nobody on the other end; a report has nowhere to go.
    assert await link.acknowledge_command("cmd-1") == "refused"
    assert await link.complete_command("cmd-1", {"success": True}) == "refused"


def test_never_checks_in():
    # The processor then makes no call at all.
    assert NullDeviceLink().can_check_in is False


def test_does_not_register_cameras():
    # The processor then never asks the cameras to describe themselves.
    assert NullDeviceLink().registers_cameras is False


@pytest.mark.asyncio
async def test_stuck_downloads_go_nowhere():
    from video_grouper.integrations.device_link import StuckDownload

    stuck = StuckDownload(camera="front", group="2026.07.01-10.00.00", file_name="a")
    assert await NullDeviceLink().report_stuck_downloads([stuck]) is False
