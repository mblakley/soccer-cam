"""The page that shows the field outline on a still of the recording, and lets someone
drag its corners. The model can be wrong and sure of itself, so the page never says how
sure it was."""

import html
import json
import logging
from collections.abc import Callable
from pathlib import Path

from fastapi import APIRouter, Body, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response

from video_grouper.models import DirectoryState
from video_grouper.pipeline import field_outline
from video_grouper.pipeline.field_outline import OutlineError
from video_grouper.pipeline.reprocess import make_video_again
from video_grouper.utils.video_rotation import RotatedVideoError
from video_grouper.web import chrome, overview, stills

logger = logging.getLogger(__name__)

#: The moments to look at, as a share of the video.
MOMENTS = (0.5, 0.3, 0.7, 0.15, 0.85)

NAMES = {
    0: "Near left corner",
    4: "Near right corner",
    5: "Far right corner",
    9: "Far left corner",
}

_CSS = """
.outline-scroll { overflow: auto; margin: 16px 0; border: 1px solid var(--color-border); }
.outline-pic { position: relative; width: 100%; }
.outline-pic img { display: block; width: 100%; }
.outline-pic svg { position: absolute; inset: 0; width: 100%; height: 100%; }
.outline-pic polygon { fill: none; stroke: #000; }
.outline-pic polygon + polygon { stroke: var(--color-accent); }
.outline-pic .grip { fill: transparent; }
.outline-pic .dot { fill: #fff; stroke: #000; pointer-events: none; }
.outline-pic g { cursor: move; touch-action: none; outline: none; }
.outline-pic g:focus .dot { fill: var(--color-accent); }
"""

_JS = """
(() => {
  const pic = document.querySelector('.outline-pic');
  const svg = pic.querySelector('svg'), img = pic.querySelector('img');
  const field = document.getElementById('outline');
  const W = +pic.dataset.width, H = +pic.dataset.height;
  const corners = [0, 4, 5, 9], first = JSON.parse(field.value);
  let points = JSON.parse(field.value), own = new Set(), zoom = 1, moment = 0;
  const lines = svg.querySelectorAll('polygon'), grips = svg.querySelectorAll('g');
  const wrong = document.getElementById('outline-wrong');

  function draw() {
    const px = W / pic.clientWidth;
    lines.forEach((line, i) => {
      line.setAttribute('points', points.map(p => p.join(',')).join(' '));
      line.style.strokeWidth = (i ? 2 : 5) * px;
    });
    grips.forEach((grip, i) => {
      const main = corners.includes(i);
      grip.setAttribute('transform', `translate(${points[i][0]} ${points[i][1]})`);
      grip.querySelector('.grip').setAttribute('r', (main ? 24 : 16) * px);
      grip.querySelector('.dot').setAttribute('r', (main ? 8 : 4) * px);
      grip.querySelector('.dot').style.strokeWidth = 2 * px;
    });
    field.value = JSON.stringify(points);
    const moved = field.value !== JSON.stringify(first);
    document.querySelectorAll('[data-when]').forEach(el => {
      el.hidden = (el.dataset.when === 'moved') !== moved && !pic.dataset.draw;
    });
  }

  // The lines between the corners bow in the picture: Soccer-Cam works them out.
  let asking = false, again = false;
  async function bend() {
    if (asking) { again = true; return; }
    asking = true;
    do {
      again = false;
      try {
        const answer = await fetch(location.pathname + '/corners', {
          method: 'POST', headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({corners: corners.map(i => points[i])}),
        });
        const found = await answer.json();
        wrong.textContent = found.error || '';
        if (found.outline) {
          found.outline.forEach((p, i) => {
            if (!corners.includes(i) && !own.has(i)) points[i] = p;
          });
          draw();
        }
      } catch (e) { wrong.textContent = "Soccer-Cam isn't responding. Check that it's running and try again."; }
    } while (again);
    asking = false;
  }

  function move(i, x, y) {
    points[i] = [Math.min(Math.max(x, 0), W - 1), Math.min(Math.max(y, 0), H - 1)]
      .map(v => Math.round(v * 10) / 10);
    draw();
    if (corners.includes(i)) bend(); else own.add(i);
  }

  grips.forEach((grip, i) => {
    grip.addEventListener('pointerdown', e => {
      e.preventDefault();
      grip.focus();
      grip.setPointerCapture(e.pointerId);
    });
    grip.addEventListener('pointermove', e => {
      if (!grip.hasPointerCapture(e.pointerId)) return;
      const box = svg.getBoundingClientRect();
      move(i, (e.clientX - box.left) / box.width * W, (e.clientY - box.top) / box.height * H);
    });
    grip.addEventListener('keydown', e => {
      const step = W / pic.clientWidth * (e.shiftKey ? 10 : 2);
      const way = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1]}[e.key];
      if (!way) return;
      e.preventDefault();
      move(i, points[i][0] + way[0] * step, points[i][1] + way[1] * step);
    });
  });
  document.getElementById('bigger').onclick = () => size(zoom * 2);
  document.getElementById('smaller').onclick = () => size(zoom / 2);
  function size(to) {
    const box = pic.parentElement, middle = (box.scrollLeft + box.clientWidth / 2) / pic.clientWidth;
    zoom = Math.min(Math.max(to, 1), 8);
    pic.style.width = zoom * 100 + '%';
    box.scrollLeft = middle * pic.clientWidth - box.clientWidth / 2;
    draw();
  }
  document.getElementById('moment').onclick = () => {
    moment = (moment + 1) % +pic.dataset.moments;
    img.src = location.pathname + '/still?moment=' + moment;
  };
  document.getElementById('undo').onclick = () => {
    points = first.map(p => [...p]); own.clear(); wrong.textContent = ''; draw();
  };
  new ResizeObserver(draw).observe(pic);
  draw();
})();
"""


def render(
    name: str,
    outline: field_outline.Outline,
    size: tuple[int, int],
    *,
    drawn: bool = True,
    finished: bool = False,
    error: str = "",
) -> str:
    """*drawn*: a field was found. *finished*: saving processes the game again."""
    path = f"/recordings/{name}/outline"
    grips = "".join(
        f'<g tabindex="0" role="button" aria-label="{NAMES.get(i, "Point on the line")}">'
        '<circle class="grip"/><circle class="dot"/></g>'
        for i in range(10)
    )
    again = (
        "Soccer-Cam will find the ball again with this outline, so it will take "
        "about as long as the first time."
        if finished
        else "Soccer-Cam will use this outline for this recording."
    )
    ask = (
        "<p>Does the line follow the edge of the field?</p>"
        if drawn
        else "<p>Soccer-Cam didn&rsquo;t find the field in this recording. Show it "
        "where the field is.</p>"
    )
    yes = (
        f'<form method="post" action="{path}/confirm" data-when="still">'
        '<button class="btn" type="submit">Yes, it does</button></form>'
        if drawn
        else ""
    )
    return (
        '<main class="shell"><section class="panel panel--accent">'
        f"<h1>Field outline</h1><p>Recorded {html.escape(overview.when(name))}.</p>{ask}"
        f"<p>{'If it doesn&rsquo;t, drag' if drawn else 'Drag'} the four big dots to the corners of "
        "the field you played on, and the lines follow. You can drag the small dots too. "
        "If a corner isn&rsquo;t in the picture, put its dot where the line leaves the "
        "picture.</p>"
        '<div class="row"><button class="btn btn-sm btn-secondary" id="bigger" '
        'type="button">Bigger</button><button class="btn btn-sm btn-secondary" '
        'id="smaller" type="button">Smaller</button><button class="btn btn-sm '
        'btn-secondary" id="moment" type="button">Another moment</button></div>'
        f'<div class="outline-scroll"><div class="outline-pic" data-width="{size[0]}" '
        f'data-height="{size[1]}" data-moments="{len(MOMENTS)}"'
        f"{'' if drawn else ' data-draw=1'}>"
        f'<img src="{path}/still" alt="A moment of the recording" '
        f'width="{size[0]}" height="{size[1]}" style="height: auto">'
        f'<svg viewBox="0 0 {size[0]} {size[1]}"><polygon/><polygon/>{grips}</svg>'
        "</div></div>"
        f'<p class="err" role="alert" id="outline-wrong">{html.escape(error)}</p>'
        f'<div class="row">{yes}'
        f'<form method="post" action="{path}" data-when="moved">'
        f'<input type="hidden" id="outline" name="outline" value="{json.dumps(outline)}">'
        f"<p>{again}</p>"
        f'<div class="row"><button class="btn" type="submit">'
        f"{'Save and process again' if finished else 'Save this outline'}</button>"
        '<button class="btn btn-ghost" type="button" id="undo">Undo my changes</button>'
        "</div></form>"
        '<a class="btn btn-ghost" href="/#games">Back to Status</a></div>'
        "</section></main>"
    )


def page(body: str) -> str:
    return chrome.page("Field outline", body, extra_css=_CSS, extra_js=_JS)


def build_router(
    storage: Path,
    recording: Callable[[str], Path],
    add_flash: Callable[[str, str], str],
) -> APIRouter:
    """*recording*: the folder of a name, or an HTTP error."""
    from video_grouper.pipeline.reprocess import REQUEUE_TERMINAL_STATUSES

    router = APIRouter()

    def opened(name: str) -> tuple[Path, Path, tuple[int, int]]:
        group = recording(name)
        video = field_outline.video_of(group)
        if video is None or not field_outline.state(group):
            raise HTTPException(
                409,
                "You can change the field outline once Soccer-Cam has looked for the "
                "field, while the video is still on the computer.",
            )
        return group, video, stills.video_size(video)

    def shown(
        name: str, outline: field_outline.Outline | None = None, error: str = ""
    ) -> Response:
        group, _, size = opened(name)
        found = field_outline.outline_of(group)
        status = DirectoryState(str(group), str(storage)).status
        return HTMLResponse(
            page(
                render(
                    name,
                    outline or found or field_outline.starting_outline(*size),
                    size,
                    drawn=found is not None,
                    finished=status in REQUEUE_TERMINAL_STATUSES,
                    error=error,
                )
            ),
            status_code=422 if error else 200,
        )

    @router.get("/recordings/{name}/outline")
    def look(name: str) -> Response:
        return shown(name)

    @router.get("/recordings/{name}/outline/still")
    def picture(name: str, moment: int = 0) -> Response:
        _, video, _ = opened(name)
        try:
            jpeg = stills.still(video, MOMENTS[moment % len(MOMENTS)])
        except RotatedVideoError as exc:
            raise HTTPException(415, str(exc)) from exc
        except (OSError, ValueError, StopIteration) as exc:
            logger.warning("outline: no still from %s: %s", video, exc)
            raise HTTPException(415, "No picture could be read there.") from exc
        return Response(
            jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"}
        )

    @router.post("/recordings/{name}/outline/corners")
    def between(name: str, body: dict = Body(...)) -> JSONResponse:
        """The whole outline for four corners."""
        _, _, size = opened(name)
        try:
            corners = field_outline.checked(body.get("corners"), *size, count=4)
            return JSONResponse({"outline": field_outline.from_corners(corners, *size)})
        except OutlineError as exc:
            return JSONResponse({"error": str(exc)})

    @router.post("/recordings/{name}/outline/confirm")
    def confirm(name: str) -> Response:
        group, _, _ = opened(name)
        if field_outline.outline_of(group) is None:
            return shown(name, error="Show Soccer-Cam where the field is first.")
        field_outline.confirm(group)
        token = add_flash("ok", "Thanks. Soccer-Cam will keep this field outline.")
        return RedirectResponse(f"/?flash={token}#games", status_code=303)

    @router.post("/recordings/{name}/outline")
    def save(name: str, outline: str = Form(...)) -> Response:
        group, _, size = opened(name)
        points = None
        try:
            try:
                points = field_outline.checked(json.loads(outline), *size)
            except ValueError as exc:
                raise OutlineError(
                    "The field outline isn't complete. Reload the page."
                ) from exc
            field_outline.check_shape(points, *size)
        except OutlineError as exc:
            return shown(name, points, str(exc))
        if field_outline.same_outline(points, field_outline.outline_of(group)):
            field_outline.confirm(group)
            token = add_flash(
                "ok", "The outline is the same as before, so the video stays as it is."
            )
            return RedirectResponse(f"/?flash={token}#games", status_code=303)
        field_outline.save(group, points, *size)
        again = make_video_again(group, requested_by="dashboard:outline")
        token = add_flash(
            "ok",
            "The field outline is saved. "
            + (
                "The game is being processed again."
                if again
                else "If Soccer-Cam is working on this game, it will finish the "
                "step it's on, then use the new outline."
            ),
        )
        return RedirectResponse(f"/?flash={token}#games", status_code=303)

    return router
