"""Keep the service's web page open for as long as the service runs.

On Windows, asyncio closes a listening socket for good when one incoming
connection fails while it is being accepted (a browser that gives up at the wrong
moment is enough), and tells the web server nothing: it carries on with no door,
and the page stays gone until the service restarts. So the service asks its own
page for an answer every few seconds, and opens it again when none comes.
"""

import asyncio
import logging
import os
import socket
from typing import Any

import uvicorn

logger = logging.getLogger(__name__)


def page_host(configured: str) -> str:
    """The address the page listens on: the configured one, unless a container
    names another (docker-compose.yaml says why)."""
    return os.environ.get("SOCCER_CAM_PAGE_HOST") or configured


class PageServer:
    CHECK_SECONDS = 15.0
    ANSWER_SECONDS = 10.0
    # A refused connection is reopened at once. Silence may only be a busy
    # computer, so it has to last this many checks.
    SILENT_CHECKS = 3

    def __init__(self, app: Any, host: str, port: int):
        self._app = app
        self._host = host
        self._port = port
        self._socket: socket.socket | None = None
        self._server: uvicorn.Server | None = None
        self._serving: asyncio.Task | None = None
        self._watching: asyncio.Task | None = None
        self._silent = 0

    async def start(self) -> None:
        """Open the page and keep it open. A page that cannot be opened yet (its
        port is taken) is tried again at every check."""
        await self._open()
        self._watching = asyncio.create_task(self._watch())

    async def stop(self) -> None:
        if self._watching is not None:
            self._watching.cancel()
            await asyncio.gather(self._watching, return_exceptions=True)
        await self._close()

    async def _watch(self) -> None:
        while True:
            await asyncio.sleep(self.CHECK_SECONDS)
            try:
                problem = await self._problem()
                if problem:
                    logger.warning("The web page %s; opening it again", problem)
                    await self._close()
                    await self._open()
            except Exception:
                logger.exception("Could not check the web page")

    async def _problem(self) -> str | None:
        """Why the page needs opening again; None when it is fine."""
        if self._socket is None or self._serving is None:
            return "is not open"
        if self._serving.done():
            return "stopped"
        if self._socket.fileno() == -1:
            return "lost its listening socket"
        try:
            async with asyncio.timeout(self.ANSWER_SECONDS):
                await self._ask()
        except TimeoutError:
            self._silent += 1
            if self._silent < self.SILENT_CHECKS:
                return None
            return f"has not answered {self._silent} checks in a row"
        except OSError as exc:
            return f"cannot be reached ({exc})"
        self._silent = 0
        return None

    async def _ask(self) -> None:
        """Return once the page has sent anything back."""
        host = "127.0.0.1" if self._host in ("", "0.0.0.0") else self._host
        reader, writer = await asyncio.open_connection(host, self._port)
        try:
            writer.write(
                f"GET /static/soccer-cam.css HTTP/1.1\r\nHost: {host}:{self._port}\r\n"
                "Connection: close\r\n\r\n".encode()
            )
            await writer.drain()
            if not await reader.read(1):
                raise ConnectionError("it closed the connection without an answer")
        finally:
            writer.close()

    async def _open(self) -> None:
        self._silent = 0
        # The socket is made here to set SO_REUSEADDR. Windows otherwise refuses
        # the port until every earlier connection has left TIME_WAIT (30-240s),
        # so a restarted service would come up without its page.
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind((self._host, self._port))
            listener.listen(2048)
            listener.setblocking(False)
        except OSError as exc:
            listener.close()
            logger.error(
                "Could not open the web page on %s:%d: %s", self._host, self._port, exc
            )
            return
        config = uvicorn.Config(
            self._app,
            host=self._host,  # for uvicorn's own log lines; it uses the socket
            port=self._port,
            log_level="info",
            access_log=False,
            # Leave Python logging alone: uvicorn's default configuration names
            # its formatter by string, which does not resolve in the installed
            # program ("Unable to configure formatter 'default'").
            log_config=None,
            # A browser holding a connection open must not hold up a stop.
            timeout_graceful_shutdown=5,
        )
        # Kept here so it is not collected, and closed, while uvicorn uses it.
        self._socket = listener
        self._server = uvicorn.Server(config)
        self._serving = asyncio.create_task(self._server.serve(sockets=[listener]))
        logger.info("Web page open on http://%s:%d", self._host, self._port)

    async def _close(self) -> None:
        serving, self._serving = self._serving, None
        listener, self._socket = self._socket, None
        if self._server is not None:
            self._server.should_exit = True
        if serving is not None:
            # Longer than uvicorn's own limit above.
            done, _ = await asyncio.wait([serving], timeout=15)
            if not done:
                serving.cancel()
                await asyncio.wait([serving], timeout=5)
            elif not serving.cancelled() and serving.exception() is not None:
                logger.error("The web page had failed", exc_info=serving.exception())
        if listener is not None:
            listener.close()
