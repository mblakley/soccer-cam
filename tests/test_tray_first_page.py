"""The setup page is opened when the service answers, not before."""

import http.server
import socket
import threading
import time

import pytest

from video_grouper.tray import first_page


class _Page(http.server.BaseHTTPRequestHandler):
    status = 200

    def do_GET(self):
        self.send_response(self.status)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, *_):
        pass


@pytest.fixture
def opened(monkeypatch):
    opened = []
    monkeypatch.setattr(first_page.webbrowser, "open", opened.append)
    return opened


@pytest.fixture
def start_service():
    """Call it to start a page on the port the browser is to open."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    servers = []

    def start(handler=_Page):
        server = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
        servers.append(server)
        threading.Thread(target=server.serve_forever, daemon=True).start()

    start.url = f"http://127.0.0.1:{port}/setup/welcome"
    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def _until(condition):
    deadline = time.monotonic() + 30
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.01)


def _wait_for_page(start_service, tmp_path, **waits):
    thread = threading.Thread(
        target=first_page.open_when_ready,
        args=(start_service.url, tmp_path / "x" / "starting.html"),
        kwargs={"poll_seconds": 0.01, **waits},
        daemon=True,
    )
    thread.start()
    return thread


def test_the_browser_waits_for_the_service(
    start_service, opened, tmp_path, monkeypatch
):
    asked = threading.Event()
    real = first_page.answers

    def answers(url):
        try:
            return real(url)
        finally:
            asked.set()

    monkeypatch.setattr(first_page, "answers", answers)
    thread = _wait_for_page(start_service, tmp_path)
    assert asked.wait(30)
    assert opened == []
    start_service()
    thread.join(30)
    assert opened == [start_service.url]


def test_an_error_page_counts_as_an_answer(start_service, opened, tmp_path):
    class Broken(_Page):
        status = 500

    start_service(Broken)
    _wait_for_page(start_service, tmp_path).join(30)
    assert opened == [start_service.url]


def test_a_slow_start_is_explained_and_then_opened(start_service, opened, tmp_path):
    thread = _wait_for_page(start_service, tmp_path, wait_seconds=0)
    _until(lambda: opened)
    notice = tmp_path / "x" / "starting.html"
    assert opened == [notice.as_uri()]
    assert start_service.url in notice.read_text(encoding="utf-8")
    start_service()
    thread.join(30)
    assert opened == [notice.as_uri(), start_service.url]


def test_it_gives_up_in_the_end(start_service, opened, tmp_path):
    waits = {"wait_seconds": 0, "give_up_seconds": 0}
    _wait_for_page(start_service, tmp_path, **waits).join(30)
    assert start_service.url not in opened
