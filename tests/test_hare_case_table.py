"""The table of test cases (training/experiments/hare/case_table.py), on a made-up game."""

import csv
import json

import numpy as np
import pytest

from training.experiments.hare import case_table as c

FPS, N, SIZE = 20.0, 8000, (7680, 2160)
FIELD = [[500, 400], [7200, 400], [7200, 1800], [500, 1800]]
MARKS = [(200, 1000), (300, 1000), (4000, 1000), (4100, 1000), (6000, 1000)]


@pytest.fixture(autouse=True)
def mock_ffmpeg():
    """This test needs none."""


@pytest.fixture(autouse=True)
def mock_file_system():
    """The files here are real."""


def path(out, name, place, commit="c" * 40):
    """``place(t)`` is the version's find at a look, or None."""
    work = out / name
    work.mkdir(parents=True)
    receipt = {"frame_count": N, "source_seconds": N / FPS, "source_sha256": "game"}
    receipt |= {"source_width": SIZE[0], "source_height": SIZE[1], "every": 4}
    receipt |= {"version": {"code": {"commit": commit}}}
    seen = [{"frame": t, "xy": place(t)} for t in range(0, N, 4) if place(t)]
    samples = [{"frame": t, "state": "ball", "source_xy": [3840, y]} for t, y in MARKS]
    camera = {"frames": [[3840, 1000, 40.0]] * N, "g_start": 0, "fps": FPS}
    for file, doc in (
        ("cpu-receipt.json", receipt),
        ("clip-framer-camera-path.json", camera),
        ("sightings.json", seen),
        ("marks.json", {"samples": samples}),
        ("field_polygon.json", {"polygon": FIELD}),
    ):
        (work / file).write_text(json.dumps(doc))


def write(file, rows):
    columns = ["id", "game", "kind", "start_s", "end_s", "truth", "seen"]
    columns += ["release@cccc", "other@cccc"]
    text = "# the limits\n# more limits\n" + ",".join(columns) + "\n"
    file.write_text(text + "".join(",".join(map(str, r)) + "\n" for r in rows))


def setup(tmp_path):
    out = tmp_path / "out"

    def release(
        t,
    ):  # beside the field for 15 s with the marks elsewhere, 6 s with nothing
        if 3900 <= t <= 4200:
            return [3840, 2100]
        return None if 6400 < t < 6520 else [3840, 1000]

    def other(
        t,
    ):  # beside the field where nobody marked, and nothing for 8 s in a new place
        if 5000 <= t <= 5240:
            return [3840, 2100]
        return None if 7000 < t < 7160 else [3840, 1000]

    path(out, "release", release)
    path(out, "other", other)
    halves = [["first_half", 0, N // 2], ["second_half", N // 2, N - 1]]
    game = {
        "game_id": "g",
        "segments": [{"seg": "a", "global_offset": 0, "frames": N, "fps": FPS}],
        "game_state": [
            {"phase": p, "start": ["a", s], "end": ["a", e]} for p, s, e in halves
        ],
    }
    (tmp_path / "game.json").write_text(json.dumps(game))
    seen = "nobody has looked"
    write(
        tmp_path / "cases.csv",
        [
            ["g-marks-0010.0", "g", "marks", 10.0, 15.0, "human marks", seen, "2/2", "2/2"],
            ["g-marks-0200.0", "g", "marks", 200.0, 205.0, "human marks", seen, "0/2", "2/2"],
            ["g-no-position-0320.0", "g", "no-position", 320.0, 326.0, "not confirmed: play", seen, "6 s", "0 s"],
            ["g-beside-0195.0", "g", "beside", 195.0, 210.0, "human marks", seen, "15 s", "0 s"],
            ["g-beside-0250.0", "g", "beside", 250.0, 262.0, "not confirmed: pictures", seen, "0 s", "12 s"],
            ["h-marks-0001.0", "h", "marks", 1.0, 2.0, "human marks", seen, "", ""],
        ],
    )  # fmt: skip
    return [
        "--cases", tmp_path / "cases.csv", "--game", f"g={out}={tmp_path / 'game.json'}",
        "--ways", "release", "other", "--expect", "cccc", "--out", tmp_path / "table",
    ]  # fmt: skip


def run(args):
    c.main([str(a) for a in args])


def test_every_case_gets_its_result_and_the_list_is_reproduced(tmp_path):
    args = setup(tmp_path)
    run(args)
    with (tmp_path / "table" / "table.csv").open(encoding="utf-8") as f:
        rows = {r["id"]: r for r in csv.DictReader(f)}
    assert len(rows) == 5  # the case of a game that was not asked for is left alone
    lost = rows["g-marks-0200.0"]
    assert (lost["release"], lost["release is"], lost["other is"]) == ("0/2", "wrong", "right")  # fmt: skip
    assert lost["other beside release"] == "better" and lost["seen"]
    alone = rows["g-beside-0250.0"]
    assert (alone["other"], alone["other is"]) == ("12 s", "not confirmed")
    assert alone["other beside release"] == "worse"
    with (tmp_path / "table" / "new.csv").open(encoding="utf-8") as f:
        assert list(csv.reader(f))[1:] == [["g", "other", "no-position", "350.0", "358.0"]]  # fmt: skip
    doc = json.loads((tmp_path / "table" / "summary.json").read_text())
    assert doc["differences"] == []
    assert doc["counts"]["g"]["beside"]["confirmed"] == 1
    with pytest.raises(SystemExit, match="exists"):  # a result is never overwritten
        run(args)


def test_marks_while_play_is_stopped_count_only_where_a_case_says_so(tmp_path, monkeypatch):  # fmt: skip
    args = setup(tmp_path)
    seen = "a second ball is kicked along the line"
    write(tmp_path / "cases.csv", [
        ["g-marks-0200.0", "g", "marks", 200.0, 205.0, "human marks", seen, "0/0", "0/0"],
        ["g-stopped-0200.0", "g", "marks-stopped", 199.0, 206.0, "human marks", seen, "0/2", "2/2"],
    ])  # fmt: skip
    monkeypatch.setattr(c, "in_play", lambda *a: ({}, {}))
    run(args)
    with (tmp_path / "table" / "table.csv").open(encoding="utf-8") as f:
        rows = {r["id"]: r for r in csv.DictReader(f)}
    assert rows["g-marks-0200.0"]["release is"] == "no verdict"
    line = rows["g-stopped-0200.0"]
    assert (line["release is"], line["other is"]) == ("wrong", "right")
    assert line["other beside release"] == "better"


def test_another_result_than_the_list_has_fails(tmp_path):
    args = setup(tmp_path)
    text = (tmp_path / "cases.csv").read_text().replace("0/2,2/2", "1/2,2/2")
    (tmp_path / "cases.csv").write_text(text)
    with pytest.raises(SystemExit, match="1 results"):
        run(args)
    doc = json.loads((tmp_path / "table" / "summary.json").read_text())
    assert doc["differences"] == ["g-marks-0200.0: release was 1/2 and is 0/2"]


def test_paths_of_different_code_are_not_one_version(tmp_path):
    args = setup(tmp_path)
    receipt = tmp_path / "out" / "other" / "cpu-receipt.json"
    receipt.write_text(receipt.read_text().replace("c" * 40, "d" * 40))
    with pytest.raises(SystemExit, match="different code"):
        run(args)


def test_a_list_must_be_whole(tmp_path):
    file = tmp_path / "cases.csv"
    row = ["a", "g", "marks", 1, 2, "human marks", "", "", ""]
    for rows, why in (([row, row], "more than one"), ([["a", "g", "other", *row[3:]]], "kind")):  # fmt: skip
        write(file, rows)
        with pytest.raises(SystemExit, match=why):
            c.read_cases(file)


def test_seconds_that_overlap_count_once():
    assert c.covered([(5, 9), (0, 6), (20, 21.5)]) == 10.5
    assert c.covered([]) == 0


def test_a_judged_place_asks_where_the_middle_of_the_picture_lies(monkeypatch):
    square = json.dumps([[3000, 500], [4500, 500], [4500, 1500], [3000, 1500]])
    case = {"kind": "judged", "frame": "7", "picture": square, "truth": "judged"}

    class View:
        def __init__(self, *_):
            pass

        def maps(self, command, t):
            assert t == 7
            x, y, _ = command
            return None, None, np.full((9, 16), x), np.full((9, 16), y)

    monkeypatch.setattr("training.cli.cohort_measure.RenderedView", View)

    def way(x, ball_only=False):
        return {"polygon": FIELD, "size": SIZE, "camera": [(x, 1000, 40.0)] * 8, "ball_only": ball_only}  # fmt: skip

    assert c.middle_in(way(3800), case) == "in"
    assert c.middle_in(way(5000), case) == "out"
    assert c.middle_in(way(3800, ball_only=True), case) == "no camera"
    assert [c.verdict(case, r) for r in ("in", "out", "no camera")] == ["right", "wrong", "no verdict"]  # fmt: skip
    assert c.against(case, "in", "out") == "better"
    listed = [case | {"id": "j", "release@abc": "in"}]
    assert c.differences(listed, {"j": {"release": "no camera"}}, "abc") == []
    assert len(c.differences(listed, {"j": {"release": "out"}}, "abc")) == 1


def test_a_judged_place_needs_its_moment_and_picture(tmp_path):
    file = tmp_path / "cases.csv"
    file.write_text("id,game,kind,start_s,end_s,truth,frame,picture\nj,g,judged,1,2,x,,\n")  # fmt: skip
    with pytest.raises(SystemExit, match="no moment"):
        c.read_cases(file)
