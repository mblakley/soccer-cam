"""The judges' test, the moments left to judge, and the count of the places where two cameras differ."""

import argparse
import csv
import json

import pytest

from training.experiments.hare import apart_answers as aa


@pytest.fixture(autouse=True)
def mock_ffmpeg():
    """No video tools are used here."""


@pytest.fixture(autouse=True)
def mock_file_system():
    """These tests write to a real temporary folder."""


def test_answers_are_read_strictly():
    got = aa.read_answers("a1, A, yes, no, a pass, then a shot\na2, can\u2019t tell, no, yes, dark", {"a1", "a2"})  # fmt: skip
    assert got["a1"] == ("A", "yes", "no", "a pass, then a shot")
    assert got["a2"][0] == "can't tell"
    good = "a2, A, no, no, x"
    for bad in ("a1, A, no, no, x", f"a1, C, no, no, x\n{good}", f"a1, A, can't tell, no, x\n{good}", f"{good}\n{good}"):  # fmt: skip
        with pytest.raises(SystemExit):
            aa.read_answers(bad, {"a1", "a2"})


GOOD = "q0, A, yes, no, x\nq1, B, no, no, x"
STRETCHES = {  # first, last: moments without marks and their seconds
    (0, 50): [(30, 4)],
    (100, 200): [(120, 4), (155, 4), (180, 4)],
    (300, 340): [(320, 2), (330, 2)],
}


def panel(tmp_path, said):
    """A mark's question in the stretch 0 to 50 of the new version and one of another version; moments in batches of their own."""
    private = tmp_path / "panel" / "private"
    private.mkdir(parents=True)
    base = {"game": "g", "ours": "new", "A": "new", "B": "release"}
    listed = [
        base | {"id": "q0", "set": "marked", "batch": 1, "first": 0, "last": 50, "at": 20, "seconds": 7},
        base | {"id": "q1", "set": "marked", "batch": 1, "first": 900, "last": 950, "at": 920, "seconds": 5, "ours": "other", "A": "other"},
    ]  # fmt: skip
    for (first, last), moments in STRETCHES.items():
        for at, seconds in moments:
            n = len(listed) - 2
            listed.append(base | {"id": f"u{n}", "set": "unmarked", "batch": 2 + n, "first": first, "last": last, "at": at, "seconds": seconds})  # fmt: skip
            folder = tmp_path / "panel" / "pictures" / f"batch{2 + n:02d}"
            folder.mkdir(parents=True)
            for k in range(10):
                (folder / f"u{n}-{k}.jpg").write_bytes(b"x")
    aa.write_csv(private / "list.csv", listed)
    aa.write_csv(private / "key.csv", [{"id": "q0", "truth": "new", "in_play": "1", "side": "near"}, {"id": "q1", "truth": "release", "in_play": "1", "side": "far"}])  # fmt: skip
    aa.write_csv(private / "known.csv", [{"game": "g", "ours": "new", "first": 0, "last": 50, "at": 12, "seconds": 3, "truth": "new", "in_play": "1", "marks": 1}])  # fmt: skip
    for judge, texts in said.items():
        (tmp_path / "answers" / judge).mkdir(parents=True)
        for name, text in texts.items():
            (tmp_path / "answers" / judge / f"{name}.txt").write_text(text)
    return {"panel": tmp_path / "panel", "answers": tmp_path / "answers"}


def test_places_and_seconds(tmp_path):
    opus = {
        "batch01": GOOD,
        "batch02": "u0, B, yes, no, x",  # beside the mark in 0 to 50
        "batch04": "u2, B, no, yes, far away",  # the middle of 100 to 200
        "batch05": "u3, A, yes, no, x",
    }
    given = panel(tmp_path, {"opus": opus, "sonnet": {"batch01": "q0, A, yes, no, x\nq1, can't tell, no, no, x"}})  # fmt: skip
    aa.score(argparse.Namespace(**given, by="opus", out=tmp_path / "out"))
    doc = json.loads((tmp_path / "out" / "score.json").read_bytes())
    assert doc["test"]["opus"]["right"] == [2, 2] and doc["test"]["opus"]["passed"]
    assert doc["test"]["sonnet"]["far"] == [0, 1] and not doc["test"]["sonnet"]["passed"]  # fmt: skip
    got = doc["together"]
    assert got["marks"]["places"] == 1 and got["marks"]["total"] == {"new": 1}
    assert got["judge"]["places"] == 2 and got["judge"]["total"] == {"release": 2}
    assert got["judge"]["ball seen: no"] == {"release": 1} and got["judge"]["stopped: yes"] == {"release": 1}  # fmt: skip
    # every stretch once, the mark before the judge; the third one is not judged
    assert got["all"]["places"] == 2 and got["all"]["total"] == {"new": 1, "release": 1}
    assert got["seconds"]["total"] == {"new": 3 + 6, "release": 4 + 6}
    assert got["seconds"]["mark"] == {"new": 3} and got["seconds not judged"] == 4
    assert got["mark and judge in one stretch"] == [0, 1]
    assert doc["g"] == got
    with (tmp_path / "out" / "places.csv").open(newline="") as f:
        lines = list(csv.DictReader(f))
    assert [p["answer"] for p in lines] == ["new", "release", ""]
    assert lines[1]["why"] == "far away"


def test_who_did_not_pass_answers_nothing(tmp_path):
    given = panel(tmp_path, {"opus": {"batch02": "u0, B, yes, no, x"}})
    with pytest.raises(SystemExit):
        aa.score(argparse.Namespace(**given, by="opus", out=tmp_path / "out"))


def test_the_rest_is_one_moment_a_stretch_then_the_long_ones(tmp_path):
    given = panel(tmp_path, {"opus": {"batch01": GOOD}})
    first = argparse.Namespace(**given, by="opus", to=tmp_path / "to", long=False)
    aa.rest(first)
    held = [p.name for p in (tmp_path / "to").glob("batch08/*.jpg")]
    assert {n[:2] for n in held} == {"u0", "u2", "u4"} and len(held) == 30
    with pytest.raises(SystemExit):
        aa.rest(first)  # the first ones are not answered
    (tmp_path / "answers" / "opus" / "batch08.txt").write_text("u0, A, yes, no, x\nu2, A, yes, no, x\nu4, A, yes, no, x")  # fmt: skip
    aa.rest(argparse.Namespace(**given, by="opus", to=tmp_path / "to", long=True))
    more = {p.name[:2] for n in (9, 10) for p in (tmp_path / "to").glob(f"batch{n:02d}/*.jpg")}  # fmt: skip
    assert more == {"u1", "u3"}  # the short stretch has no second moment
