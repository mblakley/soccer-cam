"""The page shown while the service waits for its video folder.

The folder may be on a USB drive that is not plugged in. Until files can be saved
there the app cannot start, and without this the browser would only say that
nothing answers.
"""

import asyncio
import contextlib
import html
import logging
import threading
from collections.abc import Callable, Iterator
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from video_grouper.utils import video_folder
from video_grouper.web import chrome
from video_grouper.web.page_server import PageServer

logger = logging.getLogger(__name__)

# How long the page may take to close: longer than PageServer.stop needs.
CLOSE_SECONDS = 25

# Asks again every few seconds and shows what is there now: the real page (not a
# 503), or this one if its text changed. Between the two nothing answers.
_JS = """
(function () {
  let shown = null;
  setInterval(async () => {
    try {
      const answer = await fetch(location.href, { cache: "no-store" });
      const text = await answer.text();
      if (answer.status !== 503 || (shown !== null && text !== shown)) {
        location.reload();
      }
      shown = text;
    } catch (e) {}
  }, 5000);
})();
"""


STATUS_PATH = "/api/video-folder"


def status(folder: Path, problem: str) -> dict[str, str]:
    """What the tray asks for, here and in the running app: ``problem`` is "" when
    files can be saved in ``folder``."""
    missing = ""
    if problem and folder.drive.endswith(":") and not _is_there(folder.anchor):
        missing = folder.drive
    return {"folder": str(folder), "problem": problem, "missing_drive": missing}


def _is_there(anchor: str) -> bool:
    try:
        return Path(anchor).exists()
    except OSError:
        return False


def render(folder: Path, problem: str, *, connected: bool | None = None) -> str:
    """*connected*: whether the folder's drive is there, when not to be looked up."""
    if connected is None:
        connected = not folder.anchor or _is_there(folder.anchor)
    where = f"<code>{html.escape(str(folder))}</code>"
    goes_on = "<p>Soccer-Cam goes on by itself as soon as it can save there.</p>"
    if not connected:
        if folder.drive.endswith(":"):
            heading = "Plug in your drive"
            body = (
                f"<p>Your videos are saved in {where}. Plug in drive "
                f"<strong>{html.escape(folder.drive)}</strong>.</p>"
                "<p>To save somewhere else, click the Soccer-Cam icon by the clock "
                "and choose <strong>Video folder...</strong></p>"
            )
        else:
            heading = "Soccer-Cam can&#x27;t reach your video folder"
            body = (
                f"<p>Your videos are saved in {where}. Check that the computer "
                "or network drive it is on is switched on and connected.</p>"
            )
    else:
        heading = "Soccer-Cam can&#x27;t save videos"
        body = f"<p>{html.escape(video_folder.advice(folder, problem))}</p>"
    return chrome.notice_page(
        "Waiting for your drive", heading, body + goes_on, tone="bad", extra_js=_JS
    )


def create_app(folder: Callable[[], Path], problem: Callable[[], str]) -> FastAPI:
    """Every address but the tray's shows the page. It answers 503, so that nothing
    takes it for the real one."""
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.mount("/static", StaticFiles(directory=str(chrome.STATIC_DIR)), name="static")

    @app.get(STATUS_PATH)
    def video_folder_status() -> dict[str, str]:
        return status(folder(), problem())

    @app.get("/{path:path}", response_class=HTMLResponse)
    def waiting(path: str) -> HTMLResponse:
        return HTMLResponse(render(folder(), problem()), status_code=503)

    return app


@contextlib.contextmanager
def shown(
    folder: Callable[[], Path], problem: Callable[[], str], host: str, port: int
) -> Iterator[None]:
    """Serve the page from a thread of its own until the block ends; the port is
    free again then. A page that cannot be served is logged, never raised."""
    loop = asyncio.new_event_loop()
    done = asyncio.Event()

    async def serve() -> None:
        server = PageServer(create_app(folder, problem), host, port)
        await server.start()
        try:
            await done.wait()
        finally:
            await server.stop()

    def run() -> None:
        try:
            loop.run_until_complete(serve())
        except Exception:
            logger.exception("Could not show the page about the video folder")

    thread = threading.Thread(target=run, name="waiting-page", daemon=True)
    thread.start()
    try:
        yield
    finally:
        # The loop is closed only here, so this cannot meet a closed one.
        loop.call_soon_threadsafe(done.set)
        thread.join(CLOSE_SECONDS)
        if thread.is_alive():
            logger.error("The page about the video folder did not close")
        else:
            loop.close()
