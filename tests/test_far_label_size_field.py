import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import training.annotation_server as srv
from training.cli.build_human_crops import negative_centre


def test_human_ball_size_is_stored_and_plain_clicks_are_marked_none(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(srv, "FAR_LABEL_DIR", tmp_path)
    d = tmp_path / "s"
    d.mkdir()
    (d / "manifest.json").write_text(json.dumps({"frames": []}))
    c = TestClient(srv.app)
    base = {"action": "ball", "x": 1.0, "y": 2.0}
    assert (
        c.post(
            "/api/far-label/s/result",
            json={**base, "frame_idx": 1, "d_px": 12.34, "size_source": "human"},
        ).status_code
        == 200
    )
    c.post(
        "/api/far-label/s/result", json={**base, "frame_idx": 2, "size_source": "none"}
    )
    c.post(
        "/api/far-label/s/result",
        json={**base, "frame_idx": 3, "d_px": -5, "size_source": "human"},
    )
    c.post("/api/far-label/s/result", json={**base, "frame_idx": 4})
    rows = (
        {
            r["frame_idx"]: r
            for r in json.loads((d / "labels.json").read_text()).values()
        }
        if isinstance(json.loads((d / "labels.json").read_text()), dict)
        else {r["frame_idx"]: r for r in json.loads((d / "labels.json").read_text())}
    )
    assert rows[1]["d_px"] == 12.3 and rows[1]["size_source"] == "human"
    assert rows[2]["size_source"] == "none" and "d_px" not in rows[2]
    assert "d_px" not in rows[3] and "size_source" not in rows[3]
    assert "d_px" not in rows[4] and "size_source" not in rows[4]


def test_visibility_is_optional_and_only_known_values_are_stored(tmp_path, monkeypatch):
    monkeypatch.setattr(srv, "FAR_LABEL_DIR", tmp_path)
    d = tmp_path / "s"
    d.mkdir()
    (d / "manifest.json").write_text(json.dumps({"frames": []}))
    c = TestClient(srv.app)
    base = {"action": "ball", "x": 1.0, "y": 2.0}
    for frame, extra in enumerate(
        ({"visibility": "barely"}, {}, {"visibility": "streaked"}), 1
    ):
        c.post("/api/far-label/s/result", json={**base, "frame_idx": frame, **extra})
    rows = {r["frame_idx"]: r for r in json.loads((d / "labels.json").read_text())}
    assert rows[1]["visibility"] == "barely"
    assert "visibility" not in rows[2] and "visibility" not in rows[3]


def test_a_drawn_size_keeps_how_it_was_drawn_and_a_dead_ball_keeps_its_place(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(srv, "FAR_LABEL_DIR", tmp_path)
    d = tmp_path / "s"
    d.mkdir()
    (d / "manifest.json").write_text(json.dumps({"frames": [], "marking": 2}))
    c = TestClient(srv.app)
    drawn = {"d_px": 9.5, "size_source": "human", "drag_px": 14.25, "zoom": 3.0}
    c.post(
        "/api/far-label/s/result",
        json={"frame_idx": 1, "action": "ball", "x": 1.0, "y": 2.0, **drawn},
    )
    c.post(
        "/api/far-label/s/result",
        json={"frame_idx": 2, "action": "out_of_play", "x": 5.0, "y": 6.0},
    )
    c.post(
        "/api/far-label/s/result",
        json={"frame_idx": 3, "action": "ball", "x": 1.0, "y": 2.0, "zoom": 3.0},
    )
    rows = {r["frame_idx"]: r for r in json.loads((d / "labels.json").read_text())}
    assert rows[1]["drag_px"] == 14.25 and rows[1]["zoom"] == 3.0
    assert rows[2]["action"] == "out_of_play" and (rows[2]["x"], rows[2]["y"]) == (5, 6)
    assert "zoom" not in rows[3] and "drag_px" not in rows[3]


@pytest.mark.parametrize("marking", [None, 1, "2", True, False])
def test_a_set_that_does_not_ask_for_it_takes_no_place_of_a_dead_ball(
    tmp_path, monkeypatch, marking
):
    monkeypatch.setattr(srv, "FAR_LABEL_DIR", tmp_path)
    d = tmp_path / "s"
    d.mkdir()
    manifest = {"frames": []} if marking is None else {"frames": [], "marking": marking}
    (d / "manifest.json").write_text(json.dumps(manifest))
    c = TestClient(srv.app)
    out = {"frame_idx": 2, "action": "out_of_play"}
    for place in ({"x": 5.0, "y": 6.0}, {"x": 0, "y": None}, {"y": 0.0}):
        r = c.post("/api/far-label/s/result", json={**out, **place})
        assert r.status_code == 400 and not (d / "labels.json").exists()
    # every answer there was before is taken as before
    r = c.post("/api/far-label/s/result", json={**out, "x": None, "y": None})
    assert r.status_code == 200
    hidden = {"frame_idx": 3, "action": "obscured", "x": 5.0, "y": 6.0}
    assert c.post("/api/far-label/s/result", json=hidden).status_code == 200
    rows = {r["frame_idx"]: r for r in json.loads((d / "labels.json").read_text())}
    assert rows[2]["x"] is None and rows[2]["y"] is None and rows[3]["x"] == 5.0


def test_a_clicked_dead_ball_does_not_move_the_negative_crop():
    hint = (10, 20)
    dead = {"action": "out_of_play", "x": 5.0, "y": 6.0}
    assert negative_centre(dead, hint) == (10, 20)
    assert negative_centre(dead, (None, None)) is None
    assert negative_centre({**dead, "action": "obscured"}, hint) == (5, 6)


# The page's keys and drags are script in a browser; these hold the rules that can be read from it.
_PAGE = (Path(__file__).parents[1] / "training/static/far-label.html").read_text(
    encoding="utf-8"
)


def test_the_out_of_play_key_saves_and_moves_on_as_before():
    assert (
        'getElementById("bOut").onclick=answer(()=>post("out_of_play",null,null));'
        in _PAGE
    )


def test_the_dead_ball_key_is_its_own_and_ignores_browser_shortcuts():
    assert (
        '(e.key==="p"||e.key==="P") && !e.repeat && !e.ctrlKey && !e.metaKey && !e.altKey'
        in _PAGE
    )


@pytest.mark.parametrize("button", ["bConfirm", "bNot", "bOut", "bObsc", "bDist"])
def test_no_answer_button_can_overwrite_while_the_page_waits_for_the_place(button):
    assert f'getElementById("{button}").onclick=answer(' in _PAGE


def test_only_a_set_that_asks_for_it_has_the_dead_ball_key_and_the_longer_drag():
    assert "function marking2(){ return M.marking===2; }" in _PAGE
    assert "function sizeMin(){ return marking2() ? 6 : 4; }" in _PAGE
    assert "if (!marking2() || !ready()) return;" in _PAGE
    for hidden in (
        'id="bPlace" class="warn" style="display:none"',
        'id="placeHint" style=',
    ):
        assert hidden in _PAGE


def test_a_page_open_by_a_permit_learns_how_its_set_is_marked():
    frames = [{"frame_idx": 1}]
    assert srv._blind({"frames": frames, "marking": 2})["marking"] == 2
    assert "marking" not in srv._blind({"frames": frames})
