"""The field outline can be looked at, confirmed and corrected, for one recording."""

import json
from hashlib import sha256
from pathlib import Path

import av
import numpy as np
import pytest
from fastapi.testclient import TestClient

from video_grouper.inference.world_geometry import PanoramaProjection
from video_grouper.pipeline import field_outline, field_setup
from video_grouper.pipeline.base import StepSpec
from video_grouper.pipeline.field_outline import OutlineError
from video_grouper.pipeline.reprocess import read_reprocess_request
from video_grouper.pipeline.steps.field_detect import _load_calibration
from video_grouper.utils.config import TTTConfig
from video_grouper.web.auth_server import create_app

LOCAL = "http://localhost:8765"
GROUP = "2026.10.03-09.41.00"
W, H = 1920, 540


@pytest.fixture(autouse=True)
def mock_file_system():
    """The real files: this is about what is saved where."""
    yield


@pytest.fixture(autouse=True)
def mock_ffmpeg():
    """A real, made-up video: the page shows a picture of it."""
    yield


def _field(width: int = W, height: int = H, back: float = 12.0) -> list[list[float]]:
    """The ten points of a 95 x 60 m field seen by a level camera 5 m up, *back*
    meters behind the near line."""
    x = [0, 0.25, 0.5, 0.75, 1, 1, 0.75, 0.5, 0.25, 0]
    rays = [[95 * u - 47.5, 5.0, back + (60 if i > 4 else 0)] for i, u in enumerate(x)]
    points = PanoramaProjection(width, height).rays_to_pixels(np.asarray(rays))
    return points.round(1).tolist()


def _video(path: Path) -> None:
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=10)
        stream.width, stream.height, stream.pix_fmt = W, H, "yuv420p"
        for i in range(20):
            picture = np.full((H, W, 3), i * 10, np.uint8)
            frame = av.VideoFrame.from_ndarray(picture, format="bgr24")
            out.mux(stream.encode(frame))
        out.mux(stream.encode())


def _recording(
    storage: Path, status: str = "pipeline_complete", found: bool = True, **extra
) -> Path:
    group = storage / GROUP
    (group / "game").mkdir(parents=True)
    video = group / "game" / "game-raw.mp4"
    _video(video)
    (group / "state.json").write_text(json.dumps({"status": status, "files": {}}))
    step = {
        "step_id": "field_detect",
        "type": "field_detect",
        "status": "complete" if found else "failed",
    }
    if found:
        outline = video.with_name("field_polygon.json")
        outline.write_text(
            json.dumps({"polygon": _field(), "mean_score": 0.89, **extra})
        )
        step["produced"] = {"field_polygon_path": str(outline)}
    (group / "pipeline_state.json").write_text(
        json.dumps(
            {
                "version": 1,
                "input_path": str(video),
                "artifacts": {"input_path": str(group / "gone.mp4")},
                "steps": [step],
            }
        )
    )
    return group


@pytest.fixture
def client(tmp_path):
    app = create_app(TTTConfig(), str(tmp_path))
    with TestClient(app, base_url=LOCAL, headers={"origin": LOCAL}) as client:
        yield client


def _status(group: Path) -> str:
    return json.loads((group / "state.json").read_text("utf-8"))["status"]


def _send(client, points) -> object:
    return client.post(
        f"/recordings/{GROUP}/outline",
        data={"outline": json.dumps(points)},
        follow_redirects=False,
    )


# ---- The points -----------------------------------------------------------------


@pytest.mark.parametrize("back", [12.0, 20.0, 40.0])
def test_four_corners_give_the_points_between_them(back):
    field = _field(7680, 2160, back)
    corners = [field[i] for i in field_outline.CORNERS]
    outline = field_outline.from_corners(corners, 7680, 2160)
    assert np.abs(np.asarray(outline) - field).max() < 1.0


def test_the_near_line_bows_and_is_not_drawn_straight():
    outline = field_outline.starting_outline(7680, 2160)
    straight = (outline[0][1] + outline[4][1]) / 2
    assert outline[2][1] > straight + 50


def test_a_starting_outline_can_be_saved_as_it_is():
    field_outline.check_shape(field_outline.starting_outline(7680, 2160), 7680, 2160)


def test_corners_that_are_no_field_are_refused():
    with pytest.raises(OutlineError):
        field_outline.from_corners([[100, 100]] * 4, W, H)


def test_what_cannot_be_an_outline_is_refused():
    good = _field()
    swapped = good[5:] + good[:5]
    crossed = [*good[:5], *good[5:][::-1]]
    for bad in (swapped, crossed):
        with pytest.raises(OutlineError):
            field_outline.check_shape(bad, W, H)
    for broken in (good[:9], "x", [[0, float("nan")]] * 10, [[True, 1]] * 10, None):
        with pytest.raises(OutlineError):
            field_outline.checked(broken, W, H)
    assert field_outline.checked([[-50, 9999]] * 10, W, H)[0] == [0, H - 1]


# ---- What the pipeline gets -----------------------------------------------------


def test_a_corrected_outline_reaches_field_detect_for_this_recording_only(tmp_path):
    group = _recording(tmp_path)
    spec = StepSpec(
        "field_detect", "field_detect", {"field_calibration_path": "everyone.json"}
    )
    assert field_setup.with_answer(spec, group, tmp_path) == spec

    field_outline.save(group, _field(), W, H)

    config = field_setup.with_answer(spec, group, tmp_path).config
    saved = group / field_setup.OUTLINE_FILENAME
    assert config["field_calibration_path"] == str(saved)
    assert config["field_calibration_sha256"] == sha256(saved.read_bytes()).hexdigest()
    read = _load_calibration(
        group / "game" / "game-raw.mp4", saved, config["field_calibration_sha256"]
    )
    assert read["polygon"] == _field() and "field_size_m" not in read
    other = tmp_path / "2026.10.04-09.41.00"
    other.mkdir()
    assert field_setup.with_answer(spec, other, tmp_path) == spec


def test_a_size_kept_with_the_old_outline_stays(tmp_path):
    size = {"length": 30.0, "width": 20.0, "source": "measured"}
    group = _recording(tmp_path, field_size_m=size)
    for _ in range(2):
        field_outline.save(group, _field(), W, H)
        saved = json.loads((group / field_setup.OUTLINE_FILENAME).read_text("utf-8"))
        assert saved["field_size_m"] == size


# ---- The page -------------------------------------------------------------------


def test_the_outline_is_offered_however_sure_the_model_was(tmp_path, client):
    group = _recording(tmp_path)
    assert field_outline.state(group) == "check"
    assert "Check the field outline" in client.get("/").text
    page = client.get(f"/recordings/{GROUP}/outline").text
    assert "Does the line follow the edge of the field?" in page
    assert page.count("<script") == page.count("</script>")
    assert "<script>\n(() =>" in page.replace("<script>\n\n", "<script>\n")
    assert "0.89" not in page and "89" not in page.split("outline-wrong")[1][:200]

    client.post(f"/recordings/{GROUP}/outline/confirm")

    assert field_outline.state(group) == "done"
    assert "Check the field outline" not in client.get("/").text
    assert _status(group) == "pipeline_complete"


def test_another_outline_found_later_is_asked_about_again(tmp_path):
    group = _recording(tmp_path)
    field_outline.confirm(group)
    found = group / "game" / "field_polygon.json"
    found.write_text(json.dumps({"polygon": _field(back=14.0)}))
    assert field_outline.state(group) == "check"


def test_saving_a_corrected_outline_processes_the_game_again(tmp_path, client):
    group = _recording(tmp_path)
    moved = _field(back=14.0)
    assert _send(client, moved).status_code == 303
    assert field_outline.outline_of(group) == moved
    assert field_outline.state(group) == "done"
    assert _status(group) == "pipeline_queued_reprocess"


def test_saving_it_without_moving_a_dot_only_confirms_it(tmp_path, client):
    group = _recording(tmp_path)
    assert _send(client, _field()).status_code == 303
    assert field_outline.state(group) == "done"
    assert _status(group) == "pipeline_complete"


def test_an_outline_drawn_during_another_run_still_replaces_the_video(tmp_path, client):
    group = _recording(tmp_path, status="pipeline_queued_reprocess")
    state = json.loads((group / "state.json").read_text())
    state["uploaded_videos"] = {"processed": "old"}
    (group / "state.json").write_text(json.dumps(state))
    _send(client, _field(back=14.0))
    request = read_reprocess_request(group)
    assert request and request.replace_upload
    assert _status(group) == "pipeline_queued_reprocess"


def test_a_wrong_outline_comes_back_as_it_was_drawn(tmp_path, client):
    group = _recording(tmp_path)
    swapped = _field()[5:] + _field()[:5]
    sent = _send(client, swapped)
    assert sent.status_code == 422 and "nearest the camera" in sent.text
    assert json.dumps(swapped) in sent.text
    assert (
        client.post(f"/recordings/{GROUP}/outline", data={"outline": "{"}).status_code
        == 422
    )
    assert field_outline.state(group) == "check"
    assert _status(group) == "pipeline_complete"


def test_when_no_field_was_found_the_person_shows_it(tmp_path, client):
    group = _recording(tmp_path, status="pipeline_failed", found=False)
    assert "Show it the field" in client.get("/").text
    page = client.get(f"/recordings/{GROUP}/outline").text
    assert "find the field in this recording" in page
    assert "Yes, it does" not in page
    assert client.post(f"/recordings/{GROUP}/outline/confirm").status_code == 422
    assert _send(client, _field()).status_code == 303
    assert _status(group) == "pipeline_queued_reprocess"


def test_the_corners_answer_and_the_still(tmp_path, client):
    _recording(tmp_path)
    url = f"/recordings/{GROUP}/outline"
    corners = [_field()[i] for i in field_outline.CORNERS]
    answer = client.post(f"{url}/corners", json={"corners": corners}).json()
    assert np.abs(np.asarray(answer["outline"]) - _field()).max() < 1.0
    assert "error" in client.post(f"{url}/corners", json={"corners": [1]}).json()
    for moment in (0, 3, 99, -1):
        still = client.get(f"{url}/still", params={"moment": moment})
        assert still.headers["content-type"] == "image/jpeg"
        assert still.content.startswith(b"\xff\xd8")


def test_nothing_to_show_before_the_field_was_looked_for(tmp_path, client):
    group = _recording(tmp_path)
    (group / "pipeline_state.json").unlink()
    assert client.get(f"/recordings/{GROUP}/outline").status_code == 409
    assert client.get("/recordings/nope/outline").status_code == 400
