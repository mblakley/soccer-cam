"""The first recording walkthrough shown after the setup wizard saves."""

from pathlib import Path

from video_grouper.utils.config import Config
from video_grouper.web import chrome
from video_grouper.web.youtube_connect import youtube_connection

_LOCAL_VIDEO = "Find your test video in the dated folder under your storage path. "


def _where_to_watch(config: Config) -> str:
    """Where the test video will turn up, given what uploading can do now."""
    storage = Path(config.storage.path)
    connected = (storage / "youtube" / "token.json").exists()
    if not config.youtube.enabled:
        connect = "" if connected else '<a href="/#youtube">connect YouTube</a> and '
        return (
            f"{_LOCAL_VIDEO}To upload future recordings, {connect}"
            'turn on YouTube uploads in <a href="/config">Settings</a>.'
        )
    if not connected:
        return (
            f'{_LOCAL_VIDEO}To upload it, <a href="/#youtube">connect YouTube</a> '
            "on Status."
        )
    youtube = youtube_connection(storage)
    if youtube["connected"] and not youtube["quota_project"]:
        return (
            "YouTube uploads are paused until you "
            '<a href="/auth/youtube/quota">set up your YouTube quota</a>. '
            "Once the upload finishes, open YouTube Studio to play your test video."
        )
    return "Open YouTube Studio once the upload finishes to play your test video."


def render_getting_started(config: Config) -> str:
    minutes = max(3, (config.recording.min_duration + 59) // 60 + 1)
    destination = _where_to_watch(config)

    steps = (
        (
            "disconnect",
            "Unplug from the home network",
            "A hand holding an unplugged Ethernet cable away from the router.",
            "Turn the camera power off, then unplug the cable that connects it to "
            "your home network. With a PoE injector, that is the cable from your "
            "network into the injector; leave the injector connected to the camera "
            "so it can still supply power. With a separate power adapter, it is the "
            "camera's network cable. Then wait until "
            '<a href="/#cameras" target="_blank" rel="noopener">Status</a> shows the '
            "camera as Not connected, which can take a minute or two. A recording "
            "that starts before then counts as footage from home and is skipped.",
        ),
        (
            "record",
            "Power on and record a test",
            "A two-lens camera on a pole aimed at someone rolling a soccer ball.",
            "Aim the camera at an open area and turn on its power. Roll a ball through "
            f"the camera's view and let it record for about {minutes} minutes.",
        ),
        (
            "reconnect",
            "Power off and reconnect",
            "The Ethernet cable plugged back into the router.",
            "Turn the camera power off. Plug the home network cable back in, then "
            "turn the camera power on again. Keep Soccer Cam running on your computer.",
        ),
        (
            "watch",
            "Watch it process",
            "A laptop ready to play a test video of someone rolling a soccer ball.",
            f"Open Status to follow the download and processing. {destination}",
        ),
    )
    cards = "".join(
        '<li class="panel">'
        f'<img src="/static/first-recording/{image}.webp" alt="{alt}" '
        'width="600" height="400">'
        f"<div><h2>{title}</h2><p>{description}</p></div></li>"
        for image, title, alt, description in steps
    )

    readiness = ""
    if not any(camera.enabled for camera in config.cameras):
        readiness = (
            '<p class="panel panel--accent">Before recording, '
            '<a href="/setup/camera?add=true">connect a camera in Setup</a>.</p>'
        )

    return chrome.page(
        "Getting started",
        '<main class="shell shell--narrow">'
        '<header class="page-header"><div><h1>Try your camera before game day</h1>'
        '<p class="lede">Make a short recording at home and follow it through '
        "Soccer Cam before you take the camera to the field.</p></div></header>"
        f"{readiness}"
        '<p class="panel">Before you start, check that a microSD card is in the '
        "camera and that it records as soon as it has power. For a Reolink camera "
        "on stock firmware, setup turns this on when you apply its camera "
        "settings. For a Dahua or EmpireTech camera, turn on recording at power-on "
        "in the camera's web page while it is still on your network.</p>"
        f'<ol class="first-recording-steps" role="list">{cards}</ol>'
        '<p><a class="btn" href="/#games">Open Status</a></p>'
        '<details class="panel"><summary>Recording waiting for game details?</summary>'
        "<p>If Status shows the recording as <code>combined</code> and no game was "
        "scheduled, open <code>match_info.ini</code> in the recording's dated folder, "
        "or create it there if it is missing. Set these values under "
        "<code>[MATCH]</code> so Soccer Cam can process the test from its first "
        "frame.</p>"
        "<pre>[MATCH]\nmy_team_name = Camera Test\nopponent_team_name = Practice\n"
        "location = Home\nstart_time_offset = 00:00</pre></details></main>",
        active="/setup",
        crumb="Getting started",
    )
