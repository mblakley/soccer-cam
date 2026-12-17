import json

from fastapi.testclient import TestClient

import training.annotation_server as srv


def _set(tmp_path, monkeypatch):
    monkeypatch.setattr(srv, "PLAYER_LABEL_DIR", tmp_path)
    d = tmp_path / "s"
    (d / "images").mkdir(parents=True)
    (d / "images" / "p001-crops.jpg").write_bytes(b"jpg")
    items = [
        {"id": "p001", "kind": "pair", "a": [1, 2.0, 3.0], "b": [9, 4.0, 5.0]},
        {"id": "b001", "kind": "ball", "letters": {"1": [5, 6.0, 7.0]}},
    ]
    (d / "manifest.json").write_text(json.dumps({"title": "t", "items": items}))
    return d, TestClient(srv.app)


def test_answers_are_checked_stored_with_their_box_and_clearable(tmp_path, monkeypatch):
    d, c = _set(tmp_path, monkeypatch)
    url = "/api/player-label/s/result"
    assert c.post(url, json={"item": "p001", "answer": "same"}).status_code == 200
    assert c.post(url, json={"item": "p001", "answer": "loose"}).status_code == 400
    assert c.post(url, json={"item": "nope", "answer": "same"}).status_code == 400
    bad = {"item": "b001", "answer": "player", "letter": "2"}
    assert c.post(url, json=bad).status_code == 400
    good = {"item": "b001", "answer": "player", "letter": "1"}
    assert c.post(url, json=good).status_code == 200
    rows = {r["item"]: r for r in json.loads((d / "labels.json").read_text())}
    assert rows["p001"]["answer"] == "same"
    assert rows["b001"]["box"] == [5, 6.0, 7.0]
    assert c.get("/api/player-label").json()[0]["labeled"] == 2
    c.post(url, json={"item": "p001", "answer": ""})
    assert set(c.get("/api/player-label/s").json()["labels"]) == {"b001"}


def test_images_and_sets_cannot_escape_the_label_folder(tmp_path, monkeypatch):
    _, c = _set(tmp_path, monkeypatch)
    assert c.get("/api/player-label/s/image/p001-crops.jpg").status_code == 200
    assert c.get("/api/player-label/s/image/..%5Cmanifest.json").status_code == 404
    assert c.get("/api/player-label/..%5Cs").status_code == 404


def test_a_side_that_mixes_two_people_can_be_reported(tmp_path, monkeypatch):
    _, c = _set(tmp_path, monkeypatch)
    url = "/api/player-label/s/result"
    assert c.post(url, json={"item": "p001", "answer": "a_mixed"}).status_code == 200
    assert c.get("/api/player-label/s").json()["labels"]["p001"]["answer"] == "a_mixed"
    assert c.post(url, json={"item": "b001", "answer": "a_mixed"}).status_code == 400
    assert c.post(url, json={"item": "p001", "answer": "not_player"}).status_code == 200


def test_malformed_answers_are_refused_not_crashed(tmp_path, monkeypatch):
    _, c = _set(tmp_path, monkeypatch)
    url = "/api/player-label/s/result"
    assert c.post(url, json={"item": "p001", "answer": ["same"]}).status_code == 400
    odd = {"item": "b001", "answer": "player", "letter": ["1"]}
    assert c.post(url, json=odd).status_code == 400
