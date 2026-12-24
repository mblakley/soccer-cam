import json

import pytest
from fastapi.testclient import TestClient

import training.annotation_server as srv

URL = "/api/ball-pick/s/result"


@pytest.fixture
def pick_set(tmp_path, monkeypatch):
    monkeypatch.setattr(srv, "BALL_PICK_DIR", tmp_path)
    d = tmp_path / "s"
    (d / "images").mkdir(parents=True)
    (d / "images" / "k001-0.jpg").write_bytes(b"jpg")
    item = {
        "id": "k001",
        "caption": "game",
        "images": ["k001-0.jpg"],
        "center": 0,
        "a": {"at": [0.2, 0.5], "xy": [10.5, 20.0], "origin": "human"},
        "b": {"at": [0.8, 0.5], "xy": [90.0, 21.0], "origin": "detector"},
        "seg": "x",
        "f": 7,
    }
    (d / "manifest.json").write_text(json.dumps({"title": "t", "items": [item]}))
    return d, TestClient(srv.app)


def _rows(d):
    return json.loads((d / "labels.json").read_text())


def test_a_pick_is_stored_with_its_source_position_and_can_be_cleared(pick_set):
    d, c = pick_set
    body = {"item": "k001", "answer": "a", "other_is_ball": True}
    assert c.post(URL, json=body).status_code == 200
    (row,) = _rows(d)
    assert (row["seg"], row["f"]) == ("x", 7)
    assert (row["xy"], row["other_is_ball"], row["source"]) == (
        [10.5, 20.0],
        True,
        "human",
    )
    assert c.get("/api/ball-pick").json()[0]["labeled"] == 1
    c.post(URL, json={"item": "k001", "answer": ""})
    assert _rows(d) == []


@pytest.mark.parametrize("answer", ["neither", "skip"])
def test_an_answer_without_a_ball_stores_no_position(pick_set, answer):
    d, c = pick_set
    assert c.post(URL, json={"item": "k001", "answer": answer}).status_code == 200
    assert "xy" not in _rows(d)[0]


@pytest.mark.parametrize(
    "body",
    [
        {"item": "nope", "answer": "a"},
        {"item": "k001", "answer": "c"},
        {"item": "k001", "answer": ["a"]},
        {"item": "k001", "answer": "skip", "other_is_ball": True},
        {"item": "k001", "answer": "a", "other_is_ball": "yes"},
        {"item": "k001", "answer": "not_ball"},
        {"item": "k001", "answer": "a", "another_ball": True},
    ],
)
def test_malformed_answers_are_refused_and_nothing_is_written(pick_set, body):
    d, c = pick_set
    assert c.post(URL, json=body).status_code == 400
    assert not (d / "labels.json").exists()


@pytest.fixture
def one_spot(pick_set):
    d, c = pick_set
    doc = json.loads((d / "manifest.json").read_text())
    del doc["items"][0]["b"]
    (d / "manifest.json").write_text(json.dumps(doc))
    return d, c


@pytest.mark.parametrize("answer", ["ball", "spare", "not_ball", "skip"])
def test_one_spot_is_named_and_kept_as_a_spot_not_a_ball_position(one_spot, answer):
    d, c = one_spot
    (item,) = c.get("/api/ball-pick/s").json()["items"]
    assert item["a"] == {"at": [0.2, 0.5]} and "b" not in item
    body = {"item": "k001", "answer": answer, "another_ball": True}
    assert c.post(URL, json=body).status_code == 200
    (row,) = _rows(d)
    assert (row["answer"], row["spot"], row["another_ball"]) == (
        answer,
        [10.5, 20.0],
        True,
    )
    assert "xy" not in row and "other_is_ball" not in row


@pytest.mark.parametrize(
    "body",
    [
        {"item": "k001", "answer": "a"},
        {"item": "k001", "answer": "neither"},
        {"item": "k001", "answer": "ball", "another_ball": "yes"},
        {"item": "k001", "answer": "ball", "other_is_ball": True},
    ],
)
def test_answers_for_two_spots_are_refused_for_one(one_spot, body):
    d, c = one_spot
    assert c.post(URL, json=body).status_code == 400
    assert not (d / "labels.json").exists()


def test_the_browser_is_not_told_where_each_spot_came_from(pick_set):
    _, c = pick_set
    text = c.get("/api/ball-pick/s").text
    assert "origin" not in text and "detector" not in text
    assert json.loads(text)["items"][0]["a"] == {"at": [0.2, 0.5]}


def test_images_and_sets_cannot_escape_the_folder(pick_set):
    _, c = pick_set
    assert c.get("/api/ball-pick/s/image/k001-0.jpg").status_code == 200
    assert c.get("/api/ball-pick/s/image/..%5Cmanifest.json").status_code == 404
    assert c.get("/api/ball-pick/..%5Cs").status_code == 404


@pytest.mark.parametrize("name", ["", ".", "..", "a/b", "a\\b", "C:x", "C:.env"])
def test_a_drive_or_parent_name_is_refused(name):
    assert not srv._plain_name(name)
    assert srv._plain_name("k001-0.jpg")


def test_a_file_named_through_a_drive_is_not_served(pick_set, tmp_path, monkeypatch):
    _, c = pick_set
    (tmp_path / "secret.txt").write_text("x")
    monkeypatch.chdir(tmp_path)
    url = f"/api/ball-pick/s/image/{tmp_path.drive or 'C:'}secret.txt"
    assert c.get(url).status_code == 404
