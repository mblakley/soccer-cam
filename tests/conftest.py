import gc
import importlib.machinery
import sys
from unittest.mock import AsyncMock, MagicMock, Mock, patch

# pytest-qt (loaded at plugin discovery) imports PyQt6, whose DLLs collide
# with onnxruntime-gpu's DLL load on Windows. Stub onnxruntime before any
# test module tries to import it — unit tests already mock InferenceSession.
# The stub needs a real __spec__: importlib.util.find_spec("onnxruntime")
# raises ValueError on a spec-less sys.modules entry.
_ort_stub = MagicMock()
_ort_stub.__spec__ = importlib.machinery.ModuleSpec("onnxruntime", loader=None)
sys.modules.setdefault("onnxruntime", _ort_stub)

# torch's first import probes DLL directories via os.path.exists; the autouse
# mock_file_system fixture patches os.path.exists globally, so a torch import
# that first happens INSIDE a test crashes (add_dll_directory on phantom
# paths). Import it here, while the real filesystem is still visible.
try:
    import torch  # noqa: F401
except ImportError:  # torch is an optional extra; tests skip without it
    pass

# cv2's lazy bootstrap walks config-file candidates with os.path.exists too —
# same phantom-path crash when its first import happens inside a test.
try:
    import cv2  # noqa: F401
except ImportError:
    pass

import asyncio  # noqa: E402
import configparser  # noqa: E402
import ipaddress  # noqa: E402
import socket  # noqa: E402
import tempfile  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402
import pytest_asyncio  # noqa: E402

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


def pytest_configure(config):
    """Generate comtypes' UIAutomation wrappers once, before xdist workers start.

    Importing pywinauto makes comtypes generate Python wrappers for
    UIAutomationCore.dll into the venv's ``comtypes/gen`` on first use. In a
    fresh venv, ``-n auto`` workers all import it at once and one imports a
    module another is still writing -> "ERROR collecting" + "Different tests
    were collected" (reproduced 2026-11-27: 1 in 3 fresh venvs). Workers carry
    ``workerinput``; the controller runs this before spawning them, so the
    cache already exists when they import.

    The import runs in a child process, and only when xdist will start workers:
    pywinauto (comtypes UI Automation COM objects, win32ui) loaded into the
    pytest process itself made it exit with an access violation (0xC0000005)
    after the tests passed -- 6 of 40 runs of the clip-delivery rehearsal on
    windows-latest, 0 of 40 with pywinauto kept out (diagnostic, 2026-12-04).
    """
    if sys.platform != "win32" or hasattr(config, "workerinput"):
        return
    if not config.getoption("numprocesses", default=None):
        return  # no workers to race: tests that need pywinauto import it themselves
    import subprocess

    try:
        subprocess.run(
            [sys.executable, "-c", "import pywinauto"],
            capture_output=True,
            timeout=300,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        pass  # optional / not importable here: nothing to warm


class NetworkBlocked(ConnectionError):
    """A test tried to reach another computer."""


# Every attempt since the last test ended, as (where to, the stack).
_network_attempts: list[tuple[str, str]] = []
_network_allowed = False


def _is_this_computer(host) -> bool:
    if isinstance(host, bytes):
        host = host.decode("ascii", "replace")
    if not host or host.lower() in ("localhost", socket.gethostname().lower()):
        return True
    try:
        address = ipaddress.ip_address(host.split("%")[0])
    except ValueError:
        return False
    return address.is_loopback or address.is_unspecified


def _guard_network(owner, name, host_of):
    """Make ``owner.name`` refuse any other computer. Sync and async clients of
    every library end up in one of these calls."""
    real = getattr(owner, name)

    def guarded(*args, **kwargs):
        host = host_of(args, kwargs)
        if not _network_allowed and not _is_this_computer(host):
            stack = "".join(traceback.format_stack(limit=25)[:-1])
            _network_attempts.append((f"{name} to {host}", stack))
            raise NetworkBlocked(
                f"Tests must not use the network ({name} to {host}). Give the code "
                "under test a stub instead."
            )
        return real(*args, **kwargs)

    setattr(owner, name, guarded)


def _host_in_address(args, kwargs):
    # (socket, ..., address); a Unix socket's address is a path.
    address = args[-1]
    return address[0] if isinstance(address, tuple) else None


# For the whole run, not per test: a thread a test left behind is caught too.
for _name in ("connect", "connect_ex", "sendto"):
    _guard_network(socket.socket, _name, _host_in_address)
# Windows' event loop connects without socket.connect.
if sys.platform == "win32":
    _guard_network(asyncio.ProactorEventLoop, "sock_connect", _host_in_address)
_guard_network(
    socket, "getaddrinfo", lambda args, kwargs: args[0] if args else kwargs.get("host")
)


@pytest.fixture(autouse=True)
def no_network(request):
    """Fail a test that tried to reach another computer, also when the code under
    test took the refusal for being offline. Only e2e and integration tests may."""
    global _network_allowed
    _network_allowed = any(
        request.node.get_closest_marker(name) for name in ("e2e", "integration")
    )
    _network_attempts.clear()
    yield
    _network_allowed = False
    if _network_attempts:
        (where, stack), count = _network_attempts[0], len(_network_attempts)
        _network_attempts.clear()
        pytest.fail(
            f"This test tried to use the network {count} time(s); first: {where}. "
            f"Give the code under test a stub instead.\n{stack}",
            pytrace=False,
        )


@pytest.fixture(autouse=True)
def no_waiting_for_the_disk(monkeypatch):
    """What a flush to the disk protects from, a power cut, no test makes. On a busy
    computer each one can take seconds."""
    monkeypatch.setattr("os.fsync", lambda fd: None)


@pytest.fixture
def fake_integrations():
    """Activate fake ports (what ``integrations.active()`` returns) for one test.

    For code that can't be handed a port -- tasks restored from a queue file,
    helpers given only ``config`` -- assert on what reached the fakes.
    """
    from types import SimpleNamespace

    from video_grouper import integrations
    from video_grouper.integrations.device_link.fake import FakeDeviceLink
    from video_grouper.integrations.entitlements.fake import FakeEntitlements
    from video_grouper.integrations.phase_hints.fake import FakePhaseHintSource
    from video_grouper.integrations.recordings.fake import FakeRecordingSink
    from video_grouper.integrations.registry import IntegrationContext
    from video_grouper.integrations.work.fake import FakeWorkSource

    previous = integrations._active
    fake = integrations.Integrations(
        entitlements=FakeEntitlements(),
        recordings=FakeRecordingSink(),
        work=FakeWorkSource(),
        phase_hints=FakePhaseHintSource(),
        device_link=FakeDeviceLink(),
        context=IntegrationContext(
            SimpleNamespace(ttt=SimpleNamespace(enabled=False)), "."
        ),
    )
    integrations.activate(fake)
    yield fake
    integrations._active = previous


def pytest_collection_finish(session):
    """Freeze everything alive once collection is done.

    Every module, fixture definition and collected test item exists by now
    and lives for the whole session. ``gc.freeze()`` moves them out of the
    collector's view, so the per-test ``gc.collect()`` below still collects
    every bit of garbage a test leaves -- all of it is created later -- but
    no longer re-walks ~150k import-time objects each time (~60-100 ms per
    test, over 2000 tests: a third of the serial run).
    """
    gc.collect()
    gc.freeze()


@pytest.fixture(autouse=True)
def cleanup_after_test():
    """Cleanup fixture that runs after every test."""
    yield
    # Force cleanup of any remaining resources
    gc.collect()

    # Close any remaining loggers
    try:
        from video_grouper.utils.logger import close_loggers

        close_loggers()
    except Exception:
        pass


def _make_mock_av_container(duration_us=100_000_000):
    """Create a mock av container that behaves like av.open(...)."""
    container = MagicMock()
    # Duration in microseconds (100s default)
    container.duration = duration_us
    # Streams
    video_stream = MagicMock()
    video_stream.type = "video"
    video_stream.duration = 100
    video_stream.time_base = 1
    video_stream.index = 0
    video_stream.rate = 30
    video_stream.average_rate = 30
    video_stream.width = 1920
    video_stream.height = 1080
    audio_stream = MagicMock()
    audio_stream.type = "audio"
    audio_stream.rate = 44100
    audio_stream.index = 1
    container.streams = MagicMock()
    container.streams.video = [video_stream]
    container.streams.audio = [audio_stream]
    container.streams.__iter__ = lambda self: iter([video_stream, audio_stream])
    container.demux.return_value = iter([])
    container.decode.return_value = iter([])
    return container


@pytest.fixture(autouse=True)
def mock_ffmpeg():
    """Mock PyAV (av.open) for all tests."""
    container = _make_mock_av_container()
    mock_open = MagicMock(return_value=container)
    container.__enter__ = MagicMock(return_value=container)
    container.__exit__ = MagicMock(return_value=False)
    with patch("av.open", mock_open):
        yield mock_open


@pytest.fixture(autouse=True)
def readable_full_field_videos(monkeypatch):
    """Upload tests hold placeholder bytes, not real videos, at their
    ``-raw.mp4`` paths: treat them as readable. A test of the probe itself
    calls ``monkeypatch.undo()``."""
    import video_grouper.task_processors.tasks.upload.youtube_upload_task as yt

    monkeypatch.setattr(yt, "_video_unreadable", lambda path: None)


@pytest.fixture(autouse=True)
def game_use_allows_made_up_games(request, tmp_path_factory):
    """Tests use made-up games that stand in no register, and never read the real one. Only what is
    made up is allowed: something that lies on this disk outside the temporary folder and this
    repository is refused. A test of the guard itself takes ``real_game_use_guard``.

    Not with ``monkeypatch``: asking for it here would start it before the mocks below and so undo it
    after them, and a test's own patch of ``av.open`` would then put the mock back for good."""
    if "real_game_use_guard" in request.fixturenames:
        yield
        return
    from training.data_prep import game_use

    temporary = (tempfile.gettempdir(), tmp_path_factory.getbasetemp())
    own = [Path(p).resolve() for p in (*temporary, Path(__file__).parents[1])]

    def made_up(what, use="develop", scope=None):
        for item in what if isinstance(what, list | tuple) else [what]:
            path = Path(str(item))
            try:
                path.stat()
            except (OSError, ValueError):
                continue
            if not any(path.resolve().is_relative_to(p) for p in own):
                return f"{item} is real: a test uses made-up recordings only"
        return None

    with (
        patch.object(game_use, "refusal", made_up),
        patch.object(game_use, "held_out", frozenset),
    ):
        yield


@pytest.fixture
def real_game_use_guard():
    """Leave the guard over the games kept for testing as it is."""


@pytest.fixture(autouse=True)
def mock_file_system():
    """Mock file system operations for all tests."""
    with (
        patch("os.path.exists") as mock_exists,
        patch("os.path.getsize") as mock_getsize,
        patch("os.makedirs") as mock_makedirs,
        patch("os.access") as mock_access,
    ):
        mock_exists.return_value = True
        mock_getsize.return_value = 1024 * 1024  # 1MB
        mock_makedirs.return_value = None
        mock_access.return_value = True

        yield {
            "exists": mock_exists,
            "getsize": mock_getsize,
            "makedirs": mock_makedirs,
            "access": mock_access,
        }


@pytest.fixture(autouse=True)
def mock_httpx():
    """Mock httpx client for all tests."""
    with patch("httpx.AsyncClient") as mock:
        client = AsyncMock()
        response = Mock()
        response.status_code = 200
        response.text = "object=123"
        response.headers = {"content-length": "1048576"}
        client.__aenter__.return_value.get.return_value = response
        mock.return_value = client
        yield mock


@pytest.fixture
def temp_storage():
    """Create a temporary storage directory for testing."""
    with tempfile.TemporaryDirectory() as temp_dir:
        yield temp_dir


@pytest.fixture
def mock_config(temp_storage):
    """Create a mock configuration object."""
    config = configparser.ConfigParser()
    config.add_section("STORAGE")
    config.set("STORAGE", "path", temp_storage)
    config.add_section("APP")
    config.set("APP", "check_interval_seconds", "1")
    config.add_section("CAMERA")
    config.set("CAMERA", "type", "dahua")
    config.set("CAMERA", "device_ip", "192.168.1.100")
    config.set("CAMERA", "username", "admin")
    config.set("CAMERA", "password", "password")
    config.add_section("YOUTUBE")
    config.set("YOUTUBE", "enabled", "true")
    config.add_section("PLAYMETRICS")
    config.set("PLAYMETRICS", "enabled", "true")
    config.set("PLAYMETRICS", "username", "test@example.com")
    config.set("PLAYMETRICS", "password", "testpassword")
    config.set("PLAYMETRICS", "team_id", "123456")
    config.set("PLAYMETRICS", "team_name", "Test Team")
    return config


@pytest_asyncio.fixture(scope="function")
async def cleanup_asyncio_tasks():
    """Automatically cancel all pending asyncio tasks at the end of each test."""
    # Run the test
    yield

    # Get all pending tasks
    try:
        # Check if we're in an event loop
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # No event loop running, nothing to clean up
            return

        current_task = asyncio.current_task()
        all_tasks = asyncio.all_tasks(loop)

        # Filter out the current task to avoid cancelling ourselves
        pending_tasks = [
            task for task in all_tasks if task != current_task and not task.done()
        ]

        if pending_tasks:
            # Cancel all pending tasks
            for task in pending_tasks:
                if not task.done():
                    task.cancel()

            # Wait for all tasks to complete (with cancellation)
            try:
                await asyncio.gather(*pending_tasks, return_exceptions=True)
            except Exception:
                # Ignore exceptions during cleanup
                pass

    except (RuntimeError, AttributeError):
        # Event loop might already be closed or no tasks available
        pass
