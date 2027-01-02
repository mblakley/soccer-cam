"""Render every web page to static HTML and serve it, for design review.

Looking at the UI should not require a camera, a config file, or a running
pipeline. This renders each page with representative data and serves the lot
on a throwaway port:

    uv run python -m video_grouper.web.preview

Add ``--out DIR`` to write the files without serving, or ``--port N`` to pick
the port. Pages are rendered with auto-refresh stripped so they hold still
while you look at them.
"""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import shutil
import socketserver
import tempfile
import webbrowser
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from video_grouper.pipeline import field_outline
from video_grouper.utils.config import CameraConfig, Config
from video_grouper.web import (
    chrome,
    field_page,
    game_details,
    games_picker,
    outline_page,
    overview,
    waiting_page,
)
from video_grouper.web.setup.getting_started import render_getting_started

# Representative live state: one connected camera, work in flight, so the
# tally shows its recording state rather than an empty page's hairline.
_STATUS = {
    "cameras": [
        {"name": "Field cam", "ip": "192.168.1.50", "connected": True},
        {"name": "End line", "ip": "192.168.1.51", "connected": False},
    ],
    "queue_sizes": {"download": 2, "video": 0, "upload": 1},
}

# A download that keeps failing, as list_stuck_downloads reports it: the
# camera still lists it, so it was never abandoned, and it holds the watermark.
_STUCK = [
    {
        "group": "2026.08.22-09.30.00",
        "file_name": "RecM09_20260822_093000_101500_6D28808_2F4A1B20.mp4",
        "camera": "Field cam",
        "status": "download_failed",
        "start_time": "2026-08-22T09:30:00",
        "end_time": "2026-08-22T10:15:00",
        "failed_attempts": 6,
        # What a corrupt segment on the card looks like through the HTTP
        # fast path: the camera stops serving partway, every time.
        "last_error": "HTTP transfer stopped short: 412,090,368 of 786,432,000 bytes",
        "last_failed_at": "2026-08-23T07:41:12",
    }
]

# Two recordings that were on a camera before setup, one of them chosen.
_OLDER = {
    "Field cam": [
        {
            "path": f"/{day}.mp4",
            "startTime": f"{day} 10:00:00",
            "endTime": f"{day} 11:35:00",
            "size": 9_400_000_000,
            "status": status,
        }
        for day, status in (("2026-08-08", "queued"), ("2026-08-15", "available"))
    ]
}

# Games as _scan_games reports them: one finished, one whose pipeline failed
# partway (so the per-step badges and the retry button show).
_GAMES: list[dict[str, Any]] = [
    {
        "name": "2026.08.22-09.30.00",
        "status": "pipeline_failed",
        "error_message": None,
        "files_count": 4,
        "current_strength": None,
        "running": False,
        "pipeline_steps": [
            {"step_id": "stitch_correct", "status": "complete", "error": None},
            {"step_id": "field_detect", "status": "complete", "error": None},
            {
                "step_id": "ball_detect",
                "status": "failed",
                "error": "decode error at 00:41:12: invalid NAL unit",
            },
            {"step_id": "render", "status": "pending", "error": None},
        ],
    },
    {
        "name": "2026.08.16-10.00.00",
        "status": "complete",
        "error_message": None,
        "files_count": 6,
        "current_strength": "standard",
        "running": False,
        "pipeline_steps": [
            {"step_id": "autocam", "status": "complete", "error": None},
        ],
    },
]


class _CameraState:
    """The few fields the camera step reads off the wizard's session state."""

    camera_type = "reolink"
    camera_name = ""
    camera_ip = ""
    camera_username = "admin"
    camera_password = ""


def _sample_config() -> Config:
    """A Config with every section at its defaults."""
    sections: dict[str, Any] = {}
    for name, field in Config.model_fields.items():
        section_type = field.annotation
        if section_type is None:
            continue
        try:
            sections[name] = section_type()
        except ValidationError:
            # STORAGE requires a path; nothing else has a required field.
            sections[name] = section_type(path="C:/soccer-cam/data")
    return Config(**sections)


def _camera_settings_samples():
    """A stock-firmware camera's plan, then the outcome with one refusal."""
    from video_grouper.cameras.reolink_setup import RESERVE_ADVICE, GroupResult
    from video_grouper.web.setup import router as setup_router

    advice = RESERVE_ADVICE.format(ip="192.168.1.50", mac="ec:71:db:00:00:01")
    net = {
        "type": "Static",
        "ip": "192.168.1.50",
        "mask": "255.255.255.0",
        "gateway": "192.168.1.1",
        "dns1": "192.168.1.1",
        "mac": "ec:71:db:00:00:01",
    }
    plan = [
        GroupResult(
            "encoder",
            "would apply",
            "12288 kbps, 20 fps, keyframe every 2 s, High profile.",
        ),
        GroupResult(
            "recording",
            "would apply",
            "Records 168 of 168 hours a week, overwriting the oldest when the card is full.",
        ),
        GroupResult(
            "time",
            "already set",
            "Clock set from pool.ntp.org; UTC-5 standard time, daylight saving on.",
        ),
        GroupResult(
            "image",
            "would apply",
            "Outdoor-field profile: wide dynamic range on, colour always, saturation "
            "150, contrast 140, brightness 118, sharpness 145.",
        ),
        GroupResult(
            "network",
            "would apply",
            f"Keep 192.168.1.50 as this camera's fixed address. {advice}",
            after=net,
        ),
    ]
    done = [
        GroupResult("encoder", "applied", plan[0].summary),
        GroupResult(
            "recording",
            "applied",
            "Records 168 of 168 hours a week, overwriting the oldest when the card is full.",
        ),
        GroupResult("time", "already set", plan[2].summary),
        GroupResult(
            "image",
            "refused",
            plan[3].summary,
            detail='SetImage camera refused: code 1, rspCode -4, "param error"',
        ),
        GroupResult("network", "skipped", setup_router.NETWORK_LEFT_ALONE),
    ]
    return plan, done


def _tag_pages() -> dict[str, str]:
    from datetime import UTC, datetime

    from video_grouper.task_processors.tag_clip_processor import NOT_READY, Recording
    from video_grouper.utils.tag_file import Tag, TagFile
    from video_grouper.web import tag_clips

    at = datetime(2026, 8, 22, 14, 0, tzinfo=UTC)
    tags = [
        Tag("a" * 10, at, "Goal", "Sam", True),
        Tag("b" * 10, at, "Save", "", False),
        Tag("c" * 10, at, "", "Alex", False),
    ]
    end = datetime(2026, 8, 22, 11, 5)
    folder = r"D:\Soccer-Cam\2026.08.22-09.30.00\clips"
    return {
        "tags.html": tag_clips.render_open(),
        "tags-recording.html": tag_clips.render_recordings(
            "/tags/x",
            TagFile("vs Rovers", tags),
            [
                Recording("2026.08.22-09.30.00", end, 3, ""),
                Recording("2026.08.22-11.10.00", end, 1, NOT_READY),
            ],
        ),
        "tags-when.html": tag_clips.render_when("/tags/x", tags[0], 0, 3, 0),
        "tags-clips.html": tag_clips.render_clips(
            "/tags/x",
            [(tags[0], 761.0, False), (tags[1], 1502.0, False), (tags[2], 90.0, True)],
            1,
            folder,
            60.0,
            120.0,
        ),
        "tags-making.html": tag_clips.render_open("", 2, 1, folder),
    }


def render_all() -> dict[str, str]:
    """Return ``{filename: html}``: every served page, plus notable states
    and the four tally swatches. See ``_GROUPS`` for which is which."""
    from video_grouper.task_processors.update_check_processor import UpdateStatus
    from video_grouper.web import (
        auth_server,
        config_editor,
        stitch_calibration,
    )
    from video_grouper.web.setup import router as setup_router

    update_status = UpdateStatus(
        current_version="0.3.6",
        auto_update=False,
        source_url="https://api.github.com/repos/example/soccer-cam/releases/latest",
        source="default",
        next_check_at=0.0,
        last_check_at=1764766800.0,
        last_check_outcome="up to date",
    )
    needs = [
        overview.Need("A recording won't download.", "#downloads", "Show it"),
    ]
    dash = auth_server._fill_dashboard(
        {
            "OVERVIEW": overview.render(
                [
                    overview.camera([{"name": "Field cam", "connected": True}]),
                    overview.last_game(_GAMES, True, {}),
                    overview.needs_me(needs),
                ],
                needs,
            ),
            "AUTH_FLAGS_BANNER": "",
            "DETECTION_CPU_BANNER": "",
            "TEAM_GAME_NOTICE": "",
            "FLASH_BANNER": "",
            "AUTH_BLOCK": '<p><span class="status-dot on"></span>'
            "Signed in as coach@example.com</p>",
            "YOUTUBE_BLOCK": '<p class="muted">Connected. Uploads go to '
            "&ldquo;Rochester Flash 2013&rdquo;.</p>",
            "TRAY_BLOCK": '<p><span class="status-dot on"></span>'
            "Running &mdash; AutoCam parented.</p>",
            "UPDATES_BLOCK": auth_server._render_updates_section(update_status),
            "QUEUES_BLOCK": auth_server._render_queues_section(_STATUS),
            "CAMERAS_BLOCK": auth_server._render_cameras_section(_STATUS)
            + auth_server._render_older_recordings_link(_OLDER),
            "GAMES_LIST": overview.games_list(
                _GAMES, auth_server.GROUP_STATUS_LABELS, {}
            ),
            "GAMES_BLOCK": auth_server._render_games_section(_GAMES),
        },
        _STUCK,
    )

    recording_config = _sample_config()
    recording_config.cameras.append(
        CameraConfig(
            name="Field cam",
            type="reolink",
            device_ip="192.168.1.50",
            username="admin",
            password="",
        )
    )
    recording_config.youtube.enabled = True
    dashboard = chrome.page(
        "Status",
        dash,
        active="/",
        capture_state=auth_server._capture_state(_STATUS),
        extra_js=chrome.KEEP_OPEN_JS,
    )
    pages = {
        "dashboard.html": dashboard,
        "config.html": config_editor._render_page(_sample_config(), ""),
        "config-error.html": config_editor._render_page(
            _sample_config(),
            '<div class="banner banner--bad"><strong>Not saved. Please check:</strong>'
            "<ul><li>RECORDING.min_duration: must be a positive integer</li></ul>"
            "</div>",
        ),
        "setup.html": setup_router._page(
            "camera",
            "Camera",
            "Find the camera on your network, or enter it yourself.",
            setup_router._camera_body(_CameraState()),
        ),
        "setup-getting-started.html": render_getting_started(recording_config),
        # The live OAuth callback returns to the dashboard.
        "signed-in.html": dashboard,
        "sign-in-failed.html": auth_server._error_page(
            "The identity provider rejected the sign-in. Check that the "
            "provider is enabled for this deployment, then try again."
        ),
        # The seam tool needs no camera to render. Go through its own
        # renderer rather than the raw template, so no __BANNER__ placeholder
        # leaks into the preview. Its JS finds no live feed here, but the
        # layout is real.
        "stitch.html": stitch_calibration._render_page({"errors": []}),
        "older-recordings.html": auth_server._render_older_recordings_page(_OLDER),
        **_tag_pages(),
        "skip-download.html": auth_server._render_skip_confirm_page(_STUCK[0]),
    }

    # The camera step with cameras found. Only reachable for real when ONVIF
    # devices are on the same segment, so the found-state is stubbed here --
    # the stub replaces the network call, not the rendering, so the list, the
    # selection behaviour and the name suggestion are the real code paths.
    found = setup_router._page(
        "camera",
        "Camera",
        "Find the camera on your network, or enter it yourself.",
        setup_router._camera_body(_CameraState()),
    ).replace(
        "</body>",
        "<script>"
        "window.fetch = async (url) => ({ json: async () => ({ ok: true, devices: ["
        '{ip:"192.168.1.50",name:"RLC-810A",hardware:"RLC-810A",'
        'vendor:"Reolink",label:"Reolink RLC-810A"},'
        '{ip:"192.168.1.60",name:"IPC-HDW2431T",hardware:"",'
        'vendor:"Dahua",label:"Dahua IPC-HDW2431T"},'
        '{ip:"192.168.1.77",name:"",hardware:"",vendor:"",label:""}'
        "] }) });"
        'document.getElementById("scan-btn").click();'
        "</script></body>",
    )
    pages["setup-camera-found.html"] = found

    # The camera-settings step, as a plan and after Apply. The results are what
    # reolink_setup returns; only the camera is left out.
    plan, done = _camera_settings_samples()
    pages["setup-camera-settings.html"] = setup_router._page(
        "camera",
        "Camera settings",
        "Set the camera up for recording games.",
        setup_router._camera_settings_body(plan, plan=True),
    )
    pages["setup-camera-settings-done.html"] = setup_router._page(
        "camera",
        "Camera settings",
        "What the camera reports now.",
        setup_router._camera_settings_body(done, plan=False),
    )

    ready = [replace(r, status="already set") for r in plan]
    pages["setup-camera-settings-ready.html"] = setup_router._page(
        "camera",
        "Camera settings",
        "Set the camera up for recording games.",
        setup_router._camera_settings_body(ready, plan=True),
    )
    # Examples: this computer's own drives make no difference.
    pages["waiting-for-drive.html"] = waiting_page.render(
        Path("S:/Soccer-Cam"), connected=False
    )
    pages["waiting-for-access.html"] = waiting_page.render(
        Path("D:/Games"), connected=True
    )

    # The YouTube step: before connecting, the last step, and done.
    for name, connected, project in (
        ("setup-youtube.html", False, ""),
        ("setup-youtube-last-step.html", True, ""),
        ("setup-youtube-connected.html", True, "soccer-cam-example"),
    ):
        pages[name] = setup_router._page(
            "youtube",
            "YouTube uploads",
            "Upload your finished games to your own channel.",
            setup_router._render_publisher_youtube_body(
                {
                    "connected": connected,
                    "quota_project": project,
                    "no_channel": False,
                    "provisioning": False,
                },
                setup_router._render_youtube_body(False, False, nav=False),
            ),
        )

    pages["setup-tracking.html"] = setup_router._page(
        "tracking",
        "Ball tracking",
        "Make a video that follows the ball, beside the full-field one.",
        setup_router._tracking_body("homegrown", ""),
    )
    pages["setup-tracking-autocam.html"] = setup_router._page(
        "tracking",
        "Ball tracking",
        "Make a video that follows the ball, beside the full-field one.",
        setup_router._tracking_body(
            "autocam", "", setup_router.tracking_choice.autocam_problem("")
        ),
    )

    ttt_status = {"authenticated": True, "identity": "operator@example.test"}
    teams = {"team-1": "Northside U12", "team-2": "Northside U14"}
    pages["setup-team.html"] = setup_router._page(
        "ttt",
        "Team Tech Tools",
        "Link this camera to your team. Optional.",
        setup_router._render_ttt_body(ttt_status, teams, ""),
    )
    pages["recording-team.html"] = chrome.notice_page(
        "Soccer Cam",
        "Recording team",
        setup_router._render_ttt_body(
            ttt_status, teams, "team-2", manage=True, shared_team_ids=list(teams)
        ),
    )
    group = "2026.08.22-09.30.00"
    from video_grouper.web.auth_server import _scheduled_game_form

    details = {
        "my_team": "Northside U12",
        "opponent": "",
        "location": "Home",
        "kickoff": "",
    }
    morning = game_details.group_start(group)
    spans = [(morning, morning + timedelta(hours=3), 0.0)]
    pages["process-this-game.html"] = chrome.notice_page(
        "Soccer Cam",
        "Process this game",
        game_details.render_form(group, spans, details, ask_size=True),
        extra_css=games_picker.CSS,
        extra_js=games_picker.JS,
    )
    pages["several-games.html"] = chrome.notice_page(
        "Soccer Cam",
        "Process this game",
        game_details.render_form(
            group,
            spans,
            details
            | {
                "games": json.dumps(
                    [
                        {"opponent": "Lakeside", "start": 540, "end": 4800},
                        {"opponent": "Riverton", "start": 6000, "end": 10500},
                    ]
                )
            },
            ask_size=True,
        ),
        extra_css=games_picker.CSS,
        extra_js=games_picker.JS,
    )
    for name, answer, finished in (
        ("field-size.html", {}, False),
        ("field-size-finished.html", {"without_size": True}, True),
    ):
        pages[name] = chrome.notice_page(
            "Soccer Cam",
            "Field size",
            field_page.render_page(
                group, overview.when(group), answer, {}, finished=finished
            ),
        )
    for name, drawn in (("field-outline.html", True), ("field-draw.html", False)):
        pages[name] = outline_page.page(
            outline_page.render(
                group,
                field_outline.starting_outline(7680, 2160),
                (7680, 2160),
                drawn=drawn,
                finished=True,
            )
        )
    pages["choose-game.html"] = chrome.notice_page(
        "Soccer Cam",
        "Choose a game",
        f"<p>Recording <code>{group}</code></p>"
        + _scheduled_game_form(
            f"/recordings/{group}/game",
            [
                {
                    "ttt_team_id": team_id,
                    "game_id": f"game-{index}",
                    "team_name": team_name,
                    "opponent_name": opponent,
                    "start_time": "2026-08-22T09:45:00",
                    "location": "Elm Park",
                }
                for index, ((team_id, team_name), opponent) in enumerate(
                    zip(teams.items(), ("Riverside", "Westvale"), strict=True)
                )
            ],
        ),
    )

    # Tally states, so all four are reviewable side by side.
    for state in ("idle", "armed", "recording", "error"):
        pages[f"tally-{state}.html"] = chrome.page(
            f"Tally · {state}",
            f'<main class="shell shell--narrow"><section class="panel">'
            f"<h1>Tally: {state}</h1>"
            f'<p class="muted">The strip at the top of this page is in the '
            f"<code>{state}</code> state.</p></section></main>",
            capture_state=state,
        )
    return pages


#: How the index groups what it lists. Routes are real pages the orchestrator
#: serves; states are those same pages in a condition that is awkward to
#: reproduce on demand; swatches are not pages at all.
_GROUPS: list[tuple[str, str, list[tuple[str, str, str]]]] = [
    (
        "Routes",
        "Pages the orchestrator serves, at the paths it serves them on.",
        [
            ("dashboard.html", "Status", "/"),
            ("config.html", "Settings", "/config"),
            ("setup.html", "Setup wizard — camera step", "/setup/camera"),
            ("setup-tracking.html", "Setup wizard — ball tracking", "/setup/tracking"),
            ("setup-getting-started.html", "Getting started", "/setup/getting-started"),
            ("setup-team.html", "Setup wizard — recording team", "/setup/ttt"),
            ("recording-team.html", "Recording team settings", "/setup/ttt/team"),
            (
                "choose-game.html",
                "Choose a game",
                "/recordings/2026.08.22-09.30.00/game",
            ),
            ("older-recordings.html", "Older recordings", "/older-recordings"),
            ("stitch.html", "Line up the picture", "/stitch"),
            ("tags.html", "Clips from a tag file", "/tags"),
            ("signed-in.html", "Signed in", "after OAuth"),
        ],
    ),
    (
        "States",
        "The same pages in conditions that are awkward to reproduce for real.",
        [
            ("config-error.html", "Settings — validation failed", ""),
            ("sign-in-failed.html", "Sign-in failed", ""),
            ("setup-camera-found.html", "Camera step — cameras found", ""),
            ("setup-camera-settings.html", "Camera settings — what setup will set", ""),
            (
                "setup-camera-settings-done.html",
                "Camera settings — after Apply, one refused",
                "",
            ),
            ("setup-tracking-autocam.html", "Ball tracking — AutoCam missing", ""),
            ("skip-download.html", "Skip a failing download — confirm", ""),
            ("tags-recording.html", "Tag file — which recording", ""),
            ("tags-when.html", "Tag file — where it happened", ""),
            ("tags-clips.html", "Tag file — which clips", ""),
            ("tags-making.html", "Tag file — making the clips", ""),
        ],
    ),
    (
        "Tally swatches",
        "Not pages. One per capture state, so the four can be compared.",
        [
            ("tally-idle.html", "idle — asserts nothing", ""),
            ("tally-armed.html", "armed — cameras up, nothing in flight", ""),
            ("tally-recording.html", "recording — live, pulsing", ""),
            ("tally-error.html", "error — a camera is down", ""),
        ],
    ),
]


def _index(names: list[str]) -> str:
    listed = {n for _, _, items in _GROUPS for n, _, _ in items}
    sections = []
    for title, blurb, items in _GROUPS:
        rows = "".join(
            f'<li><a href="{f}">{label}</a>'
            + (f' <span class="faint mono">{path}</span>' if path else "")
            + "</li>"
            for f, label, path in items
            if f in names
        )
        sections.append(
            f'<section class="panel"><h2>{title}</h2>'
            f'<p class="hint">{blurb}</p>'
            f'<ul class="path-list">{rows}</ul></section>'
        )

    # Anything rendered but not grouped above still gets a home, so the index
    # cannot quietly under-report what was generated.
    rest = sorted(n for n in names if n not in listed and n != "index.html")
    if rest:
        rows = "".join(
            f'<li><a href="{n}">{n.removesuffix(".html")}</a></li>' for n in rest
        )
        sections.append(
            '<section class="panel"><h2>Ungrouped</h2>'
            f'<ul class="path-list">{rows}</ul></section>'
        )

    return chrome.page(
        "Preview",
        '<main class="shell shell--narrow">'
        '<div class="page-header"><div><h1>Page preview</h1>'
        '<p class="lede">Sample renders of the Soccer-Cam web UI, for design '
        "review. Static HTML with stand-in data &mdash; nothing here is live, "
        "and no camera, config or pipeline is involved. Not part of the "
        "shipped app.</p></div></div>" + "".join(sections) + "</main>",
    )


def write_to(out: Path) -> Path:
    """Render every page into ``out`` alongside the stylesheet."""
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(chrome.STATIC_DIR / "soccer-cam.css", out / "soccer-cam.css")
    shutil.copytree(
        chrome.STATIC_DIR / "first-recording",
        out / "first-recording",
        dirs_exist_ok=True,
    )
    shutil.copytree(chrome.STATIC_DIR / "fonts", out / "fonts", dirs_exist_ok=True)
    pages = render_all()
    pages["index.html"] = _index(list(pages))
    for name, html in pages.items():
        # Rewrite the absolute stylesheet path for file/static serving, and
        # drop auto-refresh so pages hold still while you look at them, and with
        # it the check that Soccer-Cam answers (nothing does here).
        html = html.replace(chrome.sheet_url(), "soccer-cam.css")
        html = html.replace("/static/first-recording/", "first-recording/")
        html = html.replace("/static/fonts/", "fonts/")
        html = html.replace('href="/#games"', 'href="dashboard.html#games"')
        html = html.replace(chrome.away(10), "").replace(chrome.away(), "")
        # Point the topbar at the rendered files so the preview is browsable
        # -- otherwise every page's nav 404s on a static server, which is
        # exactly where you notice it: on a phone.
        html = html.replace(
            '<a class="brand" href="/">', '<a class="brand" href="index.html">'
        )
        html = html.replace(
            '<a href="/" aria-current="page">',
            '<a href="dashboard.html" aria-current="page">',
        )
        html = html.replace(
            '<a href="/">Status</a>', '<a href="dashboard.html">Status</a>'
        )
        html = html.replace(
            '<a href="/config" aria-current="page">',
            '<a href="config.html" aria-current="page">',
        )
        html = html.replace(
            '<a href="/config">Settings</a>', '<a href="config.html">Settings</a>'
        )
        (out / name).write_text(html, encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, help="write here instead of serving")
    ap.add_argument("--port", type=int, default=8799)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args(argv)

    if args.out:
        print(f"Wrote {len(render_all()) + 1} pages to {write_to(args.out)}")
        return 0

    out = write_to(Path(tempfile.mkdtemp(prefix="soccer-cam-preview-")))
    handler = functools.partial(
        http.server.SimpleHTTPRequestHandler, directory=str(out)
    )
    with socketserver.TCPServer(("127.0.0.1", args.port), handler) as httpd:
        url = f"http://127.0.0.1:{args.port}/index.html"
        print(f"Preview at {url}   (Ctrl+C to stop)")
        if not args.no_browser:
            webbrowser.open(url)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
