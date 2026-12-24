"""The service's page comes back by itself when its listening socket is gone."""

import asyncio
import functools
import socket
import sys
import time
import urllib.request
from pathlib import Path

import pytest

from video_grouper.utils.config import TTTConfig
from video_grouper.web.auth_server import create_app
from video_grouper.web.page_server import PageServer, page_host


def on_the_service_loop(test):
    """Run on the event loop the service has. conftest.py gives the other tests
    another one on Windows, without the fault."""

    @functools.wraps(test)
    def run(**fixtures):
        proactor = getattr(asyncio, "ProactorEventLoop", None)
        with asyncio.Runner(loop_factory=proactor) as runner:
            runner.run(test(**fixtures))

    return run


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def page(tmp_path):
    app = create_app(TTTConfig(enabled=False), str(tmp_path))
    page = PageServer(app, "127.0.0.1", _free_port())
    page.CHECK_SECONDS = 0.05
    page.url = f"http://127.0.0.1:{page._port}/static/soccer-cam.css"
    return page


async def _status(page):
    """The page's real answer (conftest.py replaces httpx for every test)."""

    def get():
        with urllib.request.urlopen(page.url, timeout=5) as response:
            return response.status

    return await asyncio.to_thread(get)


async def _comes_back(page):
    deadline = time.monotonic() + 20
    while True:
        try:
            assert await _status(page) == 200
            return
        except OSError:
            assert time.monotonic() < deadline, "the page stayed closed"
            await asyncio.sleep(0.05)


@pytest.mark.skipif(sys.platform != "win32", reason="only Windows' loop closes it")
@on_the_service_loop
async def test_a_closed_listening_socket_is_opened_again(page, caplog):
    await page.start()
    try:
        await _comes_back(page)
        closed = page._socket
        closed.close()  # what asyncio does after a failed accept
        while page._socket is None or page._socket is closed:
            await asyncio.sleep(0.01)
        await _comes_back(page)
        assert "lost its listening socket" in caplog.text
    finally:
        await page.stop()
    with pytest.raises(OSError):
        await _status(page)


@pytest.mark.skipif(sys.platform != "win32", reason="the Windows event loop")
@on_the_service_loop
async def test_a_failed_accept_is_recovered_from(page, monkeypatch):
    """The real fault: Windows' event loop closes the socket after one error."""
    loop = asyncio.get_running_loop()
    loop.set_exception_handler(lambda *_: None)
    await page.start()
    try:
        await _comes_back(page)
        first = page._socket
        real = loop._proactor.accept

        def fail_once(listener):
            monkeypatch.setattr(loop._proactor, "accept", real)
            raise OSError(64, "The specified network name is no longer available")

        monkeypatch.setattr(loop._proactor, "accept", fail_once)
        await _status(page)  # the next accept after this one fails
        while first.fileno() != -1:
            await asyncio.sleep(0.01)
        await _comes_back(page)
    finally:
        await page.stop()


@on_the_service_loop
async def test_a_stopped_server_is_started_again(page):
    await page.start()
    try:
        await _comes_back(page)
        page._server.should_exit = True
        await asyncio.wait([page._serving])
        await _comes_back(page)
    finally:
        await page.stop()


@on_the_service_loop
async def test_a_taken_port_is_tried_again(page):
    with socket.socket() as other:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            other.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        other.bind(("127.0.0.1", page._port))
        other.listen()
        await page.start()
        assert page._socket is None
    try:
        await _comes_back(page)
    finally:
        await page.stop()


@on_the_service_loop
async def test_a_page_that_answers_is_left_alone(page):
    await page.start()
    try:
        await _comes_back(page)
        first = page._socket
        await asyncio.sleep(0.5)
        assert page._socket is first
    finally:
        await page.stop()


@on_the_service_loop
async def test_silence_counts_only_when_it_lasts(page, monkeypatch):
    page.ANSWER_SECONDS = 0.01
    page.CHECK_SECONDS = 60
    await page.start()
    try:
        monkeypatch.setattr(page, "_ask", lambda: asyncio.sleep(1))
        assert [bool(await page._problem()) for _ in range(3)] == [False, False, True]
    finally:
        await page.stop()


def test_only_a_container_changes_where_the_page_listens(monkeypatch):
    monkeypatch.delenv("SOCCER_CAM_PAGE_HOST", raising=False)
    assert page_host("127.0.0.1") == "127.0.0.1"
    monkeypatch.setenv("SOCCER_CAM_PAGE_HOST", "0.0.0.0")
    assert page_host("127.0.0.1") == "0.0.0.0"


def test_compose_publishes_the_page_to_this_computer_only():
    compose = (Path(__file__).parents[2] / "docker-compose.yaml").read_text("utf-8")
    assert "SOCCER_CAM_PAGE_HOST=0.0.0.0" in compose
    assert '- "127.0.0.1:8765:8765"' in compose
