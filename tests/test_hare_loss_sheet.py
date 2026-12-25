"""The costliest stretches off the ball, drawn with the ball, the path and the finds."""

import json

import cv2
import numpy as np
import pytest

from tests.test_hare_loss_causes import FIELD, SHA, write
from training.experiments.hare import common, loss_causes, loss_sheet

BALL, OTHER = [3000, 1500], [3700, 1390]
SIZE = (7680, 2160)


def test_the_longest_stretches_of_the_costliest_cause():
    rows = [{"cause": c, "first": i} for i, c in enumerate("abaa")]
    doc = {"by_cause": [{"what": "a"}, {"what": "b"}], "stretches": rows}
    assert [r["first"] for r in loss_sheet.chosen(doc, None, 2)] == [0, 2]
    assert [r["first"] for r in loss_sheet.chosen(doc, "b", 2)] == [1]
    with pytest.raises(SystemExit, match="no stretch is"):
        loss_sheet.chosen(doc, "c", 2)


def test_looks_run_from_before_the_stretch_to_after_it():
    looks = range(0, 400, 8)
    stretch = {"first": 100, "seconds": 5.0}
    got = loss_sheet.looks_of(stretch, looks, 20)
    assert (got[0], got[-1], len(got)) == (96, 200, 6)
    assert loss_sheet.looks_of({"first": 0, "seconds": 0.5}, looks, 20) == [0, 8, 16]


def test_the_view_holds_the_ball_and_the_path_inside_the_recording():
    for points in ([BALL, OTHER], [[10, 10]], [[100, 300], [7600, 2100]], [[7670, 2150]]):  # fmt: skip
        x, y, w, h = loss_sheet.view(points, SIZE)
        assert 0 <= x and 0 <= y and x + w <= SIZE[0] and y + h <= SIZE[1]
        assert w / h == pytest.approx(loss_sheet.WIDE / loss_sheet.HIGH, rel=0.01)
    x, y, w, h = loss_sheet.view([BALL, OTHER], SIZE)
    assert all(x < p[0] < x + w and y < p[1] < y + h for p in (BALL, OTHER))


def test_a_sheet_shows_what_the_chooser_had(mock_file_system, tmp_path, monkeypatch):
    looks = range(0, 201, 8)
    lost = [t for t in looks if 24 <= t <= 80]
    path = {t: OTHER if t in lost else BALL for t in looks}
    given = {t: [[*BALL, 0.4], [*OTHER, 0.9]] for t in looks}
    found = {t: [*rows, [3300, 1300, 0.7]] for t, rows in given.items()}
    way = write(tmp_path / "way", "degrees", path, given)
    samples = [{"frame": t, "state": "ball", "source_xy": BALL} for t in range(0, 201, 20)]  # fmt: skip
    marks, finds = tmp_path / "marks.json", tmp_path / "finds.json"
    marks.write_text(json.dumps({"provenance": {"source_sha256": SHA}, "samples": samples}))  # fmt: skip
    finds.write_text(json.dumps({"frames": {str(t): f for t, f in found.items()}}))
    people = tmp_path / "players.json"
    boxes = {str(t): [[100, 100, 150, 200]] for t in looks}
    people.write_text(json.dumps({"frames": {}, "people": boxes}))
    common_args = ["--work", str(way), "--marks", str(marks), "--finds", str(finds)]
    common_args += ["--play", "0:201"]
    causes = tmp_path / "causes.json"
    loss_causes.main([*common_args, "--players", str(people), "--out", str(causes)])

    game = tmp_path / "game"
    game.mkdir()
    segment = {"seg": "s0", "frames": 201, "global_offset": 0, "w": 7680, "h": 2160}
    held = sorted(common.HELD_OUT)[0]
    (tmp_path / "holdout.json").write_text(json.dumps({"sets": [], "games": [held]}))
    (tmp_path / "registry.json").write_text(json.dumps([{"game_id": held}]))
    monkeypatch.setattr(common, "HOLDOUT_FILE", tmp_path / "holdout.json")
    asked = []

    def frames(folder, segments, wanted, rotation, stage):
        asked.extend(sorted(wanted))
        for t in sorted(wanted):
            yield t, np.zeros((2160, 7680, 3), np.uint8)

    monkeypatch.setattr(loss_sheet, "staged_frames", frames)
    args = [*common_args, "--causes", str(causes), "--game-dir", str(game)]
    args += ["--stage", str(tmp_path / "stage"), "--out", str(tmp_path / "sheets")]
    args += ["--holdout", str(tmp_path / "holdout.json")]
    args += ["--registry", str(tmp_path / "registry.json")]
    args += ["--holdout-sets-dir", str(tmp_path / "sets")]
    doc = {"game_id": held, "segments": [segment], "field_polygon": FIELD}
    (game / "game.json").write_text(json.dumps(doc))
    with pytest.raises(SystemExit, match="held out"):
        loss_sheet.main(args)
    assert not asked
    (game / "game.json").write_text(json.dumps(doc | {"game_id": "practice"}))
    loss_sheet.main(args)
    (sheet,) = (tmp_path / "sheets").glob("*.jpg")
    picture = cv2.imread(str(sheet)).astype(int)
    assert picture.shape == (3 * 426, 2 * 960, 3) and len(asked) == 6
    for colour in (loss_sheet.GREEN, loss_sheet.RED, loss_sheet.YELLOW, loss_sheet.GREY):  # fmt: skip
        close = np.abs(picture - np.array(colour)).max(-1) < 60
        assert close.sum() > 50, colour
