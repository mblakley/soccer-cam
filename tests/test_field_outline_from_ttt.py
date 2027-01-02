"""The field of a recording is shown in Team Tech Tools, and corrected there."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import av
import cv2
import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel

from tests.test_correct_field_outline import LOCAL, H, W, _field, _video
from tests.test_field_from_ttt import GROUP, SIZE, _take
from video_grouper import pipeline
from video_grouper.api_integrations.ttt_api import TTTApiClient, TTTApiError
from video_grouper.integrations.recordings.base import FieldLook
from video_grouper.integrations.recordings.fake import FakeRecordingSink
from video_grouper.integrations.recordings.sources.ttt import TTTRecordingSink
from video_grouper.pipeline import field_outline, field_review, field_setup
from video_grouper.pipeline.base import PipelineStep, StepContext, StepSpec
from video_grouper.pipeline.reprocess import make_video_again, read_reprocess_request
from video_grouper.pipeline.runner import PipelineRunner
from video_grouper.utils.config import TTTConfig
from video_grouper.web.auth_server import create_app

MOVED = _field(back=14.0)


@pytest.fixture(autouse=True)
def mock_file_system():
    """The real files: this is about what is saved where."""
    yield


@pytest.fixture(autouse=True)
def mock_ffmpeg():
    """A real, made-up video: the picture is made from it."""
    yield


@pytest.fixture
def sink(monkeypatch):
    """Where the field is shown, for the pages and for the requests."""
    sink = FakeRecordingSink()
    integrations = SimpleNamespace(recordings=sink)
    monkeypatch.setattr("video_grouper.integrations.active", lambda: integrations)
    monkeypatch.setattr("video_grouper.web.outline_page.active", lambda: integrations)
    return sink


def _recording(storage: Path, status: str = "complete", found: bool = True) -> Path:
    group = storage / GROUP
    group.mkdir()
    _video(group / "game.mp4")
    (group / "state.json").write_text(json.dumps({"status": status, "files": {}}))
    step = {
        "step_id": "field",
        "type": "field_detect",
        "status": "complete" if found else "failed",
    }
    if found:
        outline = group / "field_polygon.json"
        outline.write_text(json.dumps({"polygon": _field()}))
        step["produced"] = {"field_polygon_path": str(outline)}
    (group / "pipeline_state.json").write_text(
        json.dumps(
            {"version": 1, "input_path": str(group / "game.mp4"), "steps": [step]}
        )
    )
    return group


def _said(points, width: int = W, height: int = H) -> dict:
    return {"outline": {"points": points, "width": width, "height": height}}


def _status(group: Path) -> str:
    return json.loads((group / "state.json").read_text("utf-8"))["status"]


# ---- The picture ----------------------------------------------------------------


def test_whoever_moves_drops_out_of_the_picture(tmp_path):
    """A white square crosses a gray field, somewhere else in every picture of the video."""
    video = tmp_path / "game.mp4"
    with av.open(str(video), "w") as out:
        stream = out.add_stream("mpeg4", rate=10)
        stream.width, stream.height, stream.pix_fmt = 3200, 400, "yuv420p"
        stream.bit_rate = 8_000_000
        for i in range(60):
            picture = np.full((400, 3200, 3), 90, np.uint8)
            picture[300:304] = 200  # a line
            picture[100:180, i * 50 : i * 50 + 80] = 255
            frame = av.VideoFrame.from_ndarray(picture, format="bgr24")
            out.mux(stream.encode(frame))
        out.mux(stream.encode())
    made = cv2.imdecode(
        np.frombuffer(field_review.picture(video), np.uint8), cv2.IMREAD_COLOR
    )
    assert made.shape == (320, 2560, 3)
    assert abs(made[80:144].astype(int) - 90).max() < 25
    assert made[240:243].mean() > 150


def test_a_video_without_a_readable_moment_gives_no_picture(tmp_path):
    (tmp_path / "game.mp4").write_bytes(b"not a video")
    with pytest.raises(av.FFmpegError):
        field_review.picture(tmp_path / "game.mp4")


# ---- While the game is processed ------------------------------------------------


class _Cfg(BaseModel):
    model_config = {"extra": "allow"}


RUNS: list[str] = []


class Field(PipelineStep):
    name, config_model, runtime = "t_field", _Cfg, "service"
    found = True

    async def run(self, manifest, ctx):
        RUNS.append("field")
        if Field.found:
            path = Path(ctx.group_dir) / "field_polygon.json"
            path.write_text(json.dumps({"polygon": _field()}))
            manifest.put("field_polygon_path", str(path))
        return Field.found


class Ball(PipelineStep):
    name, config_model, runtime = "t_ball", _Cfg, "service"
    produces = ("output_path",)

    async def run(self, manifest, ctx):
        RUNS.append("ball")
        Path(manifest.get("output_path")).write_text("video")
        return True


@pytest.fixture
def steps(monkeypatch):
    monkeypatch.setattr(pipeline, "_STEP_REGISTRY", dict(pipeline._STEP_REGISTRY))
    pipeline.register_step("field_detect", Field, _Cfg)
    pipeline.register_step("t_ball", Ball, _Cfg)
    monkeypatch.setattr(Field, "found", True)
    RUNS.clear()
    return Field


def _new(storage: Path) -> Path:
    group = _recording(storage, "trimmed")
    (group / "pipeline_state.json").unlink()
    return group


async def _run(group: Path, sink):
    specs = [StepSpec("field", "field_detect", {}), StepSpec("ball", "t_ball", {})]
    ctx = StepContext(group_dir=group, team_name=None, storage_path=group.parent)
    runner = PipelineRunner(specs, recordings=sink)
    return await runner.run(str(group / "game.mp4"), str(group / "out.mp4"), ctx)


@pytest.mark.asyncio
async def test_the_field_is_shown_once_and_nothing_waits(tmp_path, steps, sink):
    group = _new(tmp_path)
    assert (await _run(group, sink)).ok
    assert RUNS == ["field", "ball"]
    ((look, picture),) = sink.fields
    assert look == FieldLook("check", _field(), W, H)
    assert picture[:2] == b"\xff\xd8"
    assert "wait_until" not in field_setup.read_answer(group)


@pytest.mark.asyncio
async def test_a_field_that_was_not_found_is_asked_for(tmp_path, steps, sink):
    group = _new(tmp_path)
    steps.found = False
    assert (await _run(group, sink)).status == "failed"
    ((look, picture),) = sink.fields
    assert (look.state, look.points, bool(picture)) == ("draw", None, True)


@pytest.mark.asyncio
async def test_a_team_that_checks_first_is_waited_for(
    tmp_path, steps, sink, monkeypatch
):
    group = _new(tmp_path)
    sink.field_wait = 7200
    for _ in range(2):  # looked at again later: still waiting, shown once
        result = await _run(group, sink)
        assert (result.status, result.awaiting_runtime) == ("awaiting", "field_check")
    assert (RUNS, len(sink.fields)) == (["field"], 1)

    now = field_review.time.time()
    monkeypatch.setattr(field_review.time, "time", lambda: now + 7201)
    assert (await _run(group, sink)).ok
    assert RUNS == ["field", "ball"]


@pytest.mark.asyncio
async def test_an_answer_ends_the_wait(tmp_path, steps, sink):
    group = _new(tmp_path)
    sink.field_wait = 7200
    assert (await _run(group, sink)).status == "awaiting"
    work = await _take(tmp_path, _said(_field()))
    assert len(work.called("complete")) == 1
    assert (await _run(group, sink)).ok
    assert RUNS == ["field", "ball"]


@pytest.mark.asyncio
async def test_a_new_picture_does_not_end_the_wait(tmp_path, steps, sink):
    group = _new(tmp_path)
    sink.field_wait = 7200
    assert (await _run(group, sink)).status == "awaiting"
    sink.field_wait = 0
    await _take(tmp_path, {"picture": True})
    assert (await _run(group, sink)).status == "awaiting"
    assert RUNS == ["field"]


@pytest.mark.asyncio
async def test_a_field_drawn_while_the_failed_step_is_shown_is_used(
    tmp_path, steps, sink, monkeypatch
):
    group = _new(tmp_path)
    steps.found = False

    async def draw(group_dir, look, picture):
        field_outline.set_outline(Path(group_dir), MOVED, W, H, requested_by="test")
        return 0

    monkeypatch.setattr(sink, "field", draw)
    result = await _run(group, sink)
    assert (result.status, result.awaiting_runtime) == ("awaiting", "new_answer")
    # It fails again with it: then that is the result, not another round.
    assert (await _run(group, sink)).status == "failed"


@pytest.mark.asyncio
async def test_a_stop_before_it_was_shown_does_not_skip_it(
    tmp_path, steps, sink, monkeypatch
):
    group = _new(tmp_path)
    sink.field_wait = 7200
    with monkeypatch.context() as stopped:
        stopped.setattr(field_review, "show", AsyncMock(side_effect=KeyboardInterrupt))
        with pytest.raises(KeyboardInterrupt):
            await _run(group, sink)
    assert (await _run(group, sink)).awaiting_runtime == "field_check"
    assert (RUNS, len(sink.fields)) == (["field"], 1)
    assert not field_review.still_to_show(group)


@pytest.mark.parametrize("answer", [None, RuntimeError("no answer")])
@pytest.mark.asyncio
async def test_a_game_is_processed_when_the_field_cannot_be_shown(
    tmp_path, steps, sink, monkeypatch, answer
):
    monkeypatch.setattr(
        sink, "field", AsyncMock(side_effect=[answer])
    )  # an exception in the list is raised
    assert (await _run(_new(tmp_path), sink)).ok


# ---- What someone says there ----------------------------------------------------


@pytest.mark.asyncio
async def test_agreeing_keeps_the_video_as_it_is(tmp_path, sink):
    group = _recording(tmp_path)
    work = await _take(tmp_path, _said(_field()))
    assert len(work.called("complete")) == 1
    assert (field_outline.state(group), _status(group)) == ("done", "complete")
    assert read_reprocess_request(group) is None
    ((look, picture),) = sink.fields
    assert (look.state, picture) == ("done", None)


@pytest.mark.asyncio
async def test_agreeing_with_a_dot_on_the_edge_of_the_picture_is_no_correction(
    tmp_path, sink
):
    group = _recording(tmp_path)
    found = _field()
    found[2][1] = float(H)
    (group / "field_polygon.json").write_text(json.dumps({"polygon": found}))
    await _take(tmp_path, _said(found))
    assert (field_outline.state(group), _status(group)) == ("done", "complete")


@pytest.mark.asyncio
async def test_a_size_is_kept_when_there_is_no_field_to_show_yet(tmp_path, sink):
    group = _recording(tmp_path)
    (group / "pipeline_state.json").unlink()
    work = await _take(tmp_path, {"size": SIZE, "picture": True})
    assert len(work.called("complete")) == 1
    assert field_setup.read_answer(group)["field_size_m"]["length"] == 68.58


@pytest.mark.asyncio
async def test_a_corrected_outline_makes_the_video_again(tmp_path, sink):
    group = _recording(tmp_path)
    for _ in range(2):  # the second time after a lost answer
        work = await _take(tmp_path, _said(MOVED))
        assert len(work.called("complete")) == 1
    assert field_outline.outline_of(group) == MOVED
    assert _status(group) == "pipeline_queued_reprocess"
    request = read_reprocess_request(group)
    assert request and request.replace_upload and request.requested_by == "ttt:someone"


@pytest.mark.asyncio
async def test_a_size_and_an_outline_can_come_together(tmp_path, sink):
    group = _recording(tmp_path)
    await _take(tmp_path, _said(MOVED) | {"size": SIZE})
    assert field_setup.read_answer(group)["field_size_m"]["length"] == 68.58
    assert field_outline.outline_of(group) == MOVED


@pytest.mark.parametrize(
    ("said", "why"),
    [
        (_said(_field(), W + 2), "Get a new picture"),
        (_said(_field()[:4]), "outline"),
        (_said([[0, 0]] * 10), ""),
        (_said(list(reversed(_field()))), ""),
        (_said([["a", 1], *_field()[1:]]), ""),
    ],
)
@pytest.mark.asyncio
async def test_an_outline_that_cannot_be_used_changes_nothing(
    tmp_path, sink, said, why
):
    """Nor does the size that came with it."""
    group = _recording(tmp_path)
    work = await _take(tmp_path, said | {"size": SIZE})
    (failed,) = work.called("fail")
    assert why in failed.args[0]
    assert (field_outline.state(group), _status(group)) == ("check", "complete")
    assert field_setup.read_answer(group) == {} and sink.fields == []


@pytest.mark.asyncio
async def test_a_new_picture_is_sent_when_asked(tmp_path, sink):
    group = _recording(tmp_path)
    field_outline.confirm(group)
    work = await _take(tmp_path, {"picture": True})
    assert len(work.called("complete")) == 1
    ((look, picture),) = sink.fields
    assert (look.state, look.asked, bool(picture)) == ("done", True, True)

    sink.field_wait = None  # it did not arrive
    work = await _take(tmp_path, {"picture": True})
    (failed,) = work.called("fail")
    assert "Try again" in failed.args[0]


@pytest.mark.asyncio
async def test_without_the_video_there_is_nothing_to_look_at(tmp_path, sink):
    group = _recording(tmp_path)
    (group / "game.mp4").unlink()
    for said in ({"picture": True}, _said(_field())):
        work = await _take(tmp_path, said)
        (failed,) = work.called("fail")
        assert "still on the computer" in failed.args[0]


def test_an_answer_on_the_page_here_is_told_there(tmp_path, sink):
    group = _recording(tmp_path)
    app = create_app(TTTConfig(), str(tmp_path))
    with TestClient(app, base_url=LOCAL, headers={"origin": LOCAL}) as client:
        client.post(
            f"/recordings/{GROUP}/outline",
            data={"outline": json.dumps(MOVED)},
            follow_redirects=False,
        )
    assert _status(group) == "pipeline_queued_reprocess"
    ((look, picture),) = sink.fields
    assert (look.state, look.points, picture) == ("done", MOVED, None)


def test_a_new_outline_never_replays_an_old_search_for_the_ball(tmp_path):
    """Also in a game that is being processed, which needs no new request."""
    group = _recording(tmp_path, "pipeline_queued_reprocess")
    (group / "reprocess_request.json").write_text(
        json.dumps({"stabilization_strength": "heavy", "skip_detect": True})
    )
    field_outline.set_outline(group, MOVED, W, H, requested_by="test")
    request = read_reprocess_request(group)
    assert request and request.skip_detect is False
    assert request.stabilization_strength == "heavy"
    assert make_video_again(group, requested_by="test") is False


# ---- To Team Tech Tools ---------------------------------------------------------


@pytest.fixture
def storage_server():
    """Takes one file the way the real storage does."""
    got: dict = {"status": 200}

    class Handler(BaseHTTPRequestHandler):
        def do_PUT(self):
            got["headers"] = dict(self.headers)
            got["body"] = self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(got["status"])
            self.end_headers()

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    got["url"] = f"http://127.0.0.1:{server.server_port}/fields/a.jpg?X-Signature=abc"
    yield got
    server.shutdown()
    server.server_close()


def _ttt(tmp_path: Path, answer) -> tuple[TTTRecordingSink, MagicMock, Path]:
    client = MagicMock()
    client.api_base_url = "http://127.0.0.1:24680"
    client.ensure_signed_in.return_value = True
    client.report_recording_field.side_effect = [answer, {"wait_seconds": 0}]
    group = tmp_path / GROUP
    group.mkdir()
    (group / "state.json").write_text(
        json.dumps({"status": "trimmed", "files": {}, "ttt_recording_id": "rec"})
    )
    return TTTRecordingSink(client, "cam", storage_path=str(tmp_path)), client, group


LOOK = FieldLook("check", _field(), W, H)


@pytest.mark.parametrize(("status", "wait"), [(200, 7200), (403, None)])
@pytest.mark.asyncio
async def test_the_picture_goes_to_the_address_it_gets_without_a_token(
    tmp_path, storage_server, status, wait, caplog
):
    """When it does not arrive nobody can answer, so nothing waits."""
    storage_server["status"] = status
    headers = {"Content-Type": "image/jpeg", "Content-Length": "4"}
    answer = {
        "upload_url": storage_server["url"],
        "upload_headers": headers,
        "wait_seconds": 7200,
    }
    sink, client, group = _ttt(tmp_path, answer)
    assert await sink.field(str(group), LOOK, lambda: b"jpeg") == wait
    call, *again = client.report_recording_field.call_args_list
    # It says so when the picture isn't there after all.
    assert [(c.kwargs["picture_bytes"], c.kwargs["asked"]) for c in again] == (
        [] if status == 200 else [(None, True)]
    )
    assert call.args == ("rec",)
    assert (call.kwargs["picture_bytes"], call.kwargs["asked"]) == (4, False)
    assert storage_server["body"] == b"jpeg"
    sent = {name.lower(): value for name, value in storage_server["headers"].items()}
    assert (sent["content-type"], sent["content-length"]) == ("image/jpeg", "4")
    assert "authorization" not in sent
    assert "X-Signature" not in caplog.text


@pytest.mark.parametrize(
    "answer",
    [
        {"upload_url": None, "upload_headers": {}, "wait_seconds": 0},
        TTTApiError("HTTP 404", 404),
    ],
)
@pytest.mark.asyncio
async def test_without_a_place_for_it_nothing_is_sent_or_waited_for(tmp_path, answer):
    sink, _client, group = _ttt(tmp_path, answer)
    assert await sink.field(str(group), LOOK, lambda: b"jpeg") is None


@pytest.mark.asyncio
async def test_a_file_that_cannot_be_read_does_not_stop_the_game(tmp_path, steps, sink):
    group = _new(tmp_path)
    (group / "field_setup.json").write_text("{")
    assert (await _run(group, sink)).status == "complete"
    assert RUNS == ["field", "ball"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "away", [TTTApiError("HTTP 503", 503), httpx.ConnectError("no network")]
)
async def test_someone_hears_of_a_missing_field_also_without_a_picture(
    tmp_path, monkeypatch, away
):
    """And when the first try gets no answer."""
    monkeypatch.setattr(
        "video_grouper.integrations.recordings.sources.ttt._FIELD_REPORT_PAUSES", (0,)
    )
    sink, client, group = _ttt(tmp_path, away)
    look = FieldLook("draw", None, W, H)
    picture = MagicMock(side_effect=ValueError("no picture"))
    assert await sink.field(str(group), look, picture) == 0
    assert client.report_recording_field.call_count == 2
    sent = client.report_recording_field.call_args.kwargs
    assert (sent["state"], sent["picture_bytes"], sent["asked"]) == (
        "draw",
        None,
        False,
    )


@pytest.mark.asyncio
async def test_a_recording_it_does_not_know_makes_no_picture(tmp_path):
    sink, client, group = _ttt(tmp_path, {})
    (group / "state.json").write_text(json.dumps({"status": "trimmed", "files": {}}))
    picture = MagicMock()
    assert await sink.field(str(group), LOOK, picture) is None
    picture.assert_not_called()
    client.report_recording_field.assert_not_called()


def test_the_report_has_the_form_the_api_takes(monkeypatch):
    client = TTTApiClient.__new__(TTTApiClient)
    client.api_base_url = "https://api.example.test"
    request = MagicMock(return_value={"wait_seconds": 0})
    monkeypatch.setattr(client, "_request", request)
    client.report_recording_field(
        "rec",
        state="draw",
        points=None,
        width=W,
        height=H,
        picture_bytes=4,
        asked=True,
    )
    assert request.call_args.args == (
        "PUT",
        "https://api.example.test/api/internal/camera-recordings/rec/field",
    )
    assert request.call_args.kwargs["json"] == {
        "state": "draw",
        "points": None,
        "width": W,
        "height": H,
        "picture_bytes": 4,
        "asked": True,
    }
