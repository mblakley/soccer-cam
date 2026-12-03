"""The first recording walkthrough shown after the setup wizard saves."""

from video_grouper.utils.config import Config
from video_grouper.web import chrome


def render_getting_started(config: Config) -> str:
    minutes = max(3, (config.recording.min_duration + 59) // 60 + 1)
    if config.youtube.enabled:
        destination = (
            "Open YouTube Studio once the upload finishes to play your test video."
        )
    else:
        destination = (
            "Find your test video in the dated folder under your storage path. "
            'To upload future recordings, <a href="/#youtube">connect YouTube</a>.'
        )

    steps = (
        (
            "disconnect",
            "Unplug from the home network",
            "A hand holding an unplugged Ethernet cable away from the router.",
            "With the camera powered off, unplug the cable that goes from your home "
            "network to the PoE injector. Leave the injector connected to the camera "
            "so it can still supply power.",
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
        f'{readiness}<ol class="first-recording-steps" role="list">{cards}</ol>'
        '<p><a class="btn" href="/#games">Open Status</a></p>'
        '<details class="panel"><summary>Recording waiting for game details?</summary>'
        "<p>If Status shows the recording as Combined and no game was scheduled, "
        "open <code>match_info.ini</code> in the recording's dated folder. Set the "
        "following values in the existing <code>[MATCH]</code> section so Soccer Cam "
        "can process the test from its first frame.</p>"
        "<pre>my_team_name = Camera Test\nopponent_team_name = Practice\n"
        "location = Home\nstart_time_offset = 00:00</pre></details></main>",
        active="/setup",
        crumb="Getting started",
    )
