"""The "Clips from a tag file" pages: open a file of tagged moments, pick the recording,
show where one tag happened, and make a clip of each.

What was opened stays in memory until the clips are queued; the file isn't kept.
"""

import asyncio
import html
import math
import secrets
import time
from dataclasses import dataclass, field

from fastapi import APIRouter, Form, HTTPException, Response, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

from video_grouper.task_processors.tag_clip_processor import (
    GameVideo,
    Recording,
    TagClipProcessor,
    megabytes,
)
from video_grouper.utils.disk_space import check_disk_space
from video_grouper.utils.ffmpeg_utils import stills
from video_grouper.utils.tag_file import (
    MAX_BYTES,
    Tag,
    TagFile,
    TagFileError,
    read_tag_file,
)
from video_grouper.web import chrome
from video_grouper.web.overview import when

TITLE = "Clips from a tag file"
#: Pictures are shown from this long before a tag until this long after it.
AROUND = 15.0
#: Seconds of work for a second of clip, measured on a busy laptop: 7680x2160 H.265
#: and 1920x1080 H.264.
WORK_FULL_FIELD, WORK_FOLLOWING = 3.0, 0.6
_KEEP_SECONDS = 2 * 3600
_KEEP_FILES = 4


@dataclass
class Opened:
    """A tag file someone is working with."""

    file: TagFile
    at: float = field(default_factory=time.monotonic)
    recording: str = ""
    shift: float = 0.0
    shown: tuple[int, int] | None = None  # the tag and range *pictures* are of
    pictures: list[tuple[float, bytes]] = field(default_factory=list)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


def _page(
    body: str, *, wide: bool = False, refresh: int | None = None, extra_js: str = ""
) -> str:
    return chrome.page(
        TITLE,
        f'<main class="shell{"" if wide else " shell--narrow"}">'
        f'<div class="page-header"><h1>{TITLE}</h1></div>{body}</main>',
        active="/",
        crumb=TITLE,
        refresh=refresh,
        extra_js=extra_js,
    )


def _count(number: int, what: str) -> str:
    return f"{number} {what}" if number == 1 else f"{number} {what}s"


def _named(tag: Tag) -> str:
    return html.escape(", ".join(filter(None, (tag.label or "Tag", tag.player))))


def _path(folder: str) -> str:
    return f'<code style="overflow-wrap:anywhere">{html.escape(folder)}</code>'


def _at(seconds: float) -> str:
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


def render_open(error: str = "", waiting: int = 0, failed: int = 0, folder="") -> str:
    progress = ""
    if folder:
        where = f"<p>Saved in {_path(str(folder))}</p>"
        if waiting:
            progress = (
                f"<h2>Making your clips</h2><p>{_count(waiting, 'clip')} to go. If a "
                "game is being processed, your clips start after that.</p>"
                + where.replace("Saved in", "Saving to")
            )
        else:
            progress = f"<h2>Your clips are ready</h2>{where}"
        if failed:
            progress += (
                f'<p class="warn">{_count(failed, "clip")} couldn&rsquo;t be made. '
                "Reopen the file to try again.</p>"
            )
        progress = f'<section class="panel" id="progress">{progress}</section>'
    warn = f'<p class="warn">{html.escape(error)}</p>' if error else ""
    return _page(
        f"{progress}"
        '<section class="panel"><p>Did someone tag the game in Moment Tagger? Open the '
        "file they sent you, and Soccer-Cam makes a clip for each tag. Everything stays "
        "on this computer.</p>"
        f'{warn}<form method="post" action="/tags" enctype="multipart/form-data">'
        '<label>Tag file <input type="file" name="file" required></label>'
        '<p class="btn-row"><button type="submit" class="btn">Open file</button>'
        '<a class="btn btn-ghost" href="/">Back to Status</a></p></form></section>',
        # Reloading the answer to a rejected file would send the file again.
        refresh=10 if waiting and not error else None,
    )


def _recording(path: str, recording: Recording, total: int, *, main: bool) -> str:
    title = f"{when(recording.name)} to {recording.end.hour % 12 or 12}:{recording.end:%M %p}"
    inside = (
        "All tags are"
        if recording.tags == total
        else f"{recording.tags} of the {total} tags {'is' if recording.tags == 1 else 'are'}"
    )
    if recording.problem:
        action = f'<p class="warn">{html.escape(recording.problem)}</p>'
    else:
        action = (
            f'<form method="post" action="{path}/recording">'
            f'<input type="hidden" name="name" value="{recording.name}">'
            f'<button type="submit" class="btn{"" if main else " btn-secondary"}">'
            "Use this recording</button></form>"
        )
    return f"<h2>{html.escape(title)}</h2><p>{inside} from this recording.</p>{action}"


def render_recordings(path: str, file: TagFile, found: list[Recording]) -> str:
    total = len(file.tags)
    game = f" for <strong>{html.escape(file.game)}</strong>" if file.game else ""
    intro = f"<p>This file has {_count(total, 'tag')}{game}.</p>"
    back = '<p><a class="btn btn-ghost" href="/tags">Open another file</a></p>'
    if not found:
        return _page(
            f'<section class="panel">{intro}<p>No recording here was made at that time.'
            f"</p>{back}</section>"
        )
    body = intro
    # Suggested when it holds most of the tags; otherwise all are offered alike.
    first = found[0] if found[0].tags * 2 > total else None
    others = found[1:] if first else found
    if first:
        body += f'<section class="panel">{_recording(path, first, total, main=True)}</section>'
    listed = "".join(
        f'<section class="panel">{_recording(path, r, total, main=False)}</section>'
        for r in others
    )
    if first and others:
        listed = (
            f"<details><summary>Choose another recording</summary>{listed}</details>"
        )
    return _page(body + listed + back)


_PICTURES_JS = """
(function () {
  const box = document.getElementById("pictures"), base = box.dataset.from;
  const picture = document.getElementById("picture"), slider = document.getElementById("slider");
  const note = document.getElementById("note"), at = document.getElementById("at");
  const here = document.getElementById("here");
  let times = [], kept = [];
  const show = () => { picture.src = kept[slider.value].src; at.value = times[slider.value]; };
  slider.addEventListener("input", show);
  document.addEventListener("keydown", (e) => {
    const step = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
    if (!step || e.target === slider || !times.length) return;
    e.preventDefault(); slider.value = Number(slider.value) + step; show();
  });
  fetch(base).then((r) => (r.ok ? r.json() : Promise.reject())).then((d) => {
    times = d.at;
    kept = times.map((_, i) => { const p = new Image(); p.src = base + "/" + i; return p; });
    slider.max = times.length - 1; slider.value = d.start;
    show(); note.hidden = true; box.hidden = false; here.disabled = false; slider.focus();
  }).catch(() => {
    note.textContent = "Soccer-Cam couldn't read the video here. Check another tag.";
  });
})();
"""


def render_when(path: str, tag: Tag, number: int, count: int, move: int) -> str:
    query = f"{path}/when?tag={number}&move="
    another = (
        f'<a class="btn btn-ghost" href="{path}/when?tag={(number + 1) % count}">'
        "Check another tag</a>"
        if count > 1
        else ""
    )
    return _page(
        f'<section class="panel"><h2>{_named(tag)}</h2>'
        "<p>Move the slider to where it happened. Soccer-Cam finds the other tags "
        "from there.</p>"
        '<p class="hint" id="note" role="status">Loading pictures of the game. This can '
        "take half a minute.</p>"
        f'<div id="pictures" data-from="{path}/pictures/{number}/{move}" hidden>'
        '<img id="picture" alt="The game at the chosen moment" style="width:100%">'
        '<input type="range" id="slider" min="0" value="0" style="width:100%" '
        'aria-label="Moment in the game">'
        '<p class="hint">You can also use the left and right arrow keys.</p></div>'
        f'<form method="post" action="{path}/when">'
        f'<input type="hidden" name="tag" value="{number}">'
        '<input type="hidden" name="at" id="at">'
        '<p class="btn-row"><button type="submit" class="btn" id="here" disabled>'
        f"It happened here</button>{another}</p></form>"
        '<p class="btn-row">Don&rsquo;t see it here? '
        f'<a class="btn btn-sm btn-secondary" href="{query}{move - 1}">Look earlier</a>'
        f'<a class="btn btn-sm btn-secondary" href="{query}{move + 1}">Look later</a></p>'
        "</section>",
        wide=True,
        extra_js=_PICTURES_JS,
    )


def render_clips(
    path: str,
    rows: list[tuple[Tag, float, bool]],
    outside: int,
    folder: str,
    seconds: float,
    work: float,
    error: str = "",
) -> str:
    """*rows*: each tag, where it is in the video, and whether its clip exists."""
    new = [r for r in rows if not r[2]]
    lines = "".join(
        "<tr><td>"
        + (
            f'<label><input type="checkbox" name="tag" value="{tag.code}" checked> '
            f"{_at(position)}</label>"
            if not there
            else _at(position)
        )
        + f"</td><td>{_named(tag)}</td></tr>"
        for tag, position, there in new
    )
    old = "".join(
        f"<tr><td>{_at(position)}</td><td>{_named(tag)}</td></tr>"
        for tag, position, there in rows
        if there
    )
    head = "<tr><th>Time in the video</th><th>Tag</th></tr>"
    body = f'<p class="warn">{html.escape(error)}</p>' if error else ""
    if new:
        size = megabytes(seconds)
        size_text = f"{size / 1000:.1f} GB" if size >= 1000 else f"{size:.0f} MB"
        body += (
            "<p>Each clip starts 15 seconds before the tag and ends 15 seconds after "
            "it.</p>"
            f'<form method="post" action="{path}/clips"><table>{head}{lines}</table>'
            f'<p class="hint">These clips take up to {size_text} and about '
            f"{_count(max(1, round(work / 60)), 'minute')}.</p>"
            '<p class="btn-row"><button type="submit" class="btn">Make clips</button>'
            f'<a class="btn btn-ghost" href="{path}/when">Back</a></p></form>'
        )
    if old:
        body += (
            "<h2>Already made</h2><p>These clips are already there. To make them "
            "again, delete them from the folder first:</p>"
            f"<p>{_path(folder)}</p><table>{head}{old}</table>"
        )
    if outside:
        body += (
            f'<p class="hint">{_count(outside, "tag")} '
            f"{'is' if outside == 1 else 'are'} outside the game&rsquo;s video.</p>"
        )
    if not new:
        body += f'<p class="btn-row"><a class="btn btn-ghost" href="{path}/when">Back</a></p>'
    return _page(f'<section class="panel">{body}</section>')


def _first_to_check(tag: Tag) -> int:
    """A goal is the easiest to recognize, then a highlight."""
    return 0 if tag.label.casefold() == "goal" else 1 if tag.highlight else 2


def build_router(clips: TagClipProcessor) -> APIRouter:
    router = APIRouter(prefix="/tags")
    opened: dict[str, Opened] = {}

    def _find(token: str) -> tuple[str, Opened]:
        found = opened.get(token)
        if found is None:
            raise Gone
        return f"/tags/{token}", found

    async def _video(work: Opened) -> GameVideo:
        video = await clips.video(work.recording) if work.recording else None
        if video is None:
            raise Gone
        return video

    def _to_check(video: GameVideo, work: Opened) -> list[tuple[Tag, float]]:
        placed = [(t, video.position(t)) for t in work.file.tags]
        return sorted(
            ((t, p) for t, p in placed if p is not None),
            key=lambda found: _first_to_check(found[0]),
        )

    def _progress(error: str = "") -> str:
        return render_open(error, clips.waiting(), clips.failed, clips.folder or "")

    @router.get("")
    def start() -> Response:
        return HTMLResponse(_progress())

    @router.post("")
    async def open_file(file: UploadFile) -> Response:
        try:
            read = read_tag_file(await file.read(MAX_BYTES + 1))
        except TagFileError as exc:
            return HTMLResponse(_progress(str(exc)), status_code=422)
        now = time.monotonic()
        for token in [t for t, o in opened.items() if now - o.at > _KEEP_SECONDS]:
            del opened[token]
        while len(opened) >= _KEEP_FILES:
            del opened[next(iter(opened))]
        token = secrets.token_urlsafe(12)
        opened[token] = Opened(read)
        return RedirectResponse(f"/tags/{token}", status_code=303)

    @router.get("/{token}")
    async def pick_recording(token: str) -> Response:
        path, work = _find(token)
        found = await asyncio.to_thread(clips.recordings, work.file.tags)
        return HTMLResponse(render_recordings(path, work.file, found))

    @router.post("/{token}/recording")
    async def use_recording(token: str, name: str = Form(...)) -> Response:
        path, work = _find(token)
        found = await asyncio.to_thread(clips.recordings, work.file.tags)
        if name not in [r.name for r in found if not r.problem]:
            return RedirectResponse(path, status_code=303)
        work.recording, work.shift, work.shown = name, 0.0, None
        return RedirectResponse(f"{path}/when", status_code=303)

    @router.get("/{token}/when")
    async def ask_when(token: str, tag: int = 0, move: int = 0) -> Response:
        path, work = _find(token)
        choices = _to_check(await _video(work), work)
        if not choices:
            return HTMLResponse(
                _page(
                    '<section class="panel"><p>These tags are outside the game&rsquo;s '
                    "video, so there is nothing to make clips from.</p>"
                    f'<p><a class="btn btn-ghost" href="{path}">Back</a></p></section>'
                )
            )
        number = tag % len(choices)
        return HTMLResponse(
            render_when(path, choices[number][0], number, len(choices), move)
        )

    @router.get("/{token}/pictures/{tag}/{move}")
    async def pictures(token: str, tag: int, move: int) -> Response:
        _, work = _find(token)
        video = await _video(work)
        choices = _to_check(video, work)
        if not 0 <= tag < len(choices):
            raise HTTPException(status_code=404)
        position = choices[tag][1]
        middle = position + move * 2 * AROUND
        length = video.timeline.video_duration
        start, end = max(0.0, middle - AROUND), min(length, middle + AROUND)
        if start >= end:
            raise HTTPException(status_code=404)
        async with work.lock:
            if work.shown != (tag, move):
                work.shown = None
                work.pictures = await stills(video.path, start, end)
                work.shown = (tag, move)
            times = [at for at, _ in work.pictures]
        if not times:
            raise HTTPException(status_code=404)
        nearest = min(range(len(times)), key=lambda i: abs(times[i] - middle))
        return JSONResponse({"at": times, "start": nearest})

    @router.get("/{token}/pictures/{tag}/{move}/{number}")
    def picture(token: str, tag: int, move: int, number: int) -> Response:
        _, work = _find(token)
        if work.shown != (tag, move) or not 0 <= number < len(work.pictures):
            raise HTTPException(status_code=404)
        return Response(work.pictures[number][1], media_type="image/jpeg")

    @router.post("/{token}/when")
    async def it_happened_here(
        token: str, tag: int = Form(...), at: float = Form(...)
    ) -> Response:
        path, work = _find(token)
        choices = _to_check(await _video(work), work)
        if not 0 <= tag < len(choices) or not math.isfinite(at):
            raise HTTPException(status_code=422)
        work.shift = max(-86400.0, min(86400.0, at - choices[tag][1]))
        return RedirectResponse(f"{path}/clips", status_code=303)

    async def _clips_page(path: str, work: Opened, error: str = "") -> Response:
        video = await _video(work)
        placed = [(t, video.position(t, work.shift)) for t in work.file.tags]
        rows = [
            (t, p, clips.has(t, work.recording)) for t, p in placed if p is not None
        ]
        spans = [clips.bounds(video, p) for _, p, there in rows if not there]
        seconds = sum(end - start for start, end in spans)
        return HTMLResponse(
            render_clips(
                path,
                rows,
                len(placed) - len(rows),
                str(clips.clips_folder(work.recording)),
                seconds,
                seconds * (WORK_FULL_FIELD if video.full_field else WORK_FOLLOWING),
                error,
            ),
            status_code=422 if error else 200,
        )

    @router.get("/{token}/clips")
    async def show_clips(token: str) -> Response:
        return await _clips_page(*_find(token))

    @router.post("/{token}/clips")
    async def make_clips(token: str, tag: list[str] = Form([])) -> Response:
        path, work = _find(token)
        chosen = [t for t in work.file.tags if t.code in tag]
        if not chosen:
            return await _clips_page(path, work, "Choose at least one tag.")
        needed = megabytes(2 * AROUND * len(chosen)) / 1000
        spare = clips.config.storage.min_free_gb
        if not check_disk_space(clips.storage_path, needed + spare)[0]:
            return await _clips_page(
                path,
                work,
                "There isn't enough free space on this drive for these clips.",
            )
        await clips.make(work.recording, await _video(work), chosen, work.shift)
        opened.pop(token, None)
        return RedirectResponse("/tags", status_code=303)

    return router


class Gone(Exception):
    """The opened file is forgotten (a restart), or its recording changed."""


def gone(*_: object) -> Response:
    return HTMLResponse(
        render_open("Open the file again to continue."), status_code=409
    )
