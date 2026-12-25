"""What a swipe answer teaches, for one or two spots and several games; doubtful marks are not scored."""

import json
from pathlib import Path

import pytest

from training.experiments.hare import common, swipe_answers

HOLDOUT = Path(__file__).resolve().parents[1] / "training" / "holdouts" / "hare.json"
HELD = sorted(common.HELD_OUT)[0]
FIELD = [[400, 1100], [2300, 1350], [3840, 1450], [5400, 1350], [7280, 1100]]
FIELD += [[5300, 300], [4500, 200], [3840, 170], [3180, 200], [2400, 300]]
A, B = [3000.0, 1200.0], [3200.0, 1200.0]
ONE, TWO = {"a": {"xy": A}}, {"a": {"xy": A}, "b": {"xy": B}}


@pytest.fixture
def held(tmp_path, monkeypatch):
    """The arguments that name a hold-out list with one game."""
    (tmp_path / "holdout.json").write_text(json.dumps({"sets": [], "games": [HELD]}))
    (tmp_path / "registry.json").write_text(json.dumps([{"game_id": HELD}]))
    monkeypatch.setattr(common, "HOLDOUT_FILE", tmp_path / "holdout.json")
    args = ["--holdout", str(tmp_path / "holdout.json")]
    args += ["--registry", str(tmp_path / "registry.json")]
    return [*args, "--holdout-sets-dir", str(tmp_path / "sets")]


def said(item, answer, mark=None, **more):
    got, what = swipe_answers.meaning(
        {"answer": answer} | more, item | {"id": "k1"}, mark, lambda p: 30.0
    )
    return [(m["use"], m.get("xy")) for m in got], what


def test_a_chosen_spot_teaches_both_spots():
    # the frame has no mark: a new ball, and the other spot is not one
    assert said(TWO, "a")[0] == [("ball", A), ("not_ball", B)]
    assert said(TWO, "b", other_is_ball=True)[0] == [("ball", B), ("spare", A)]
    # the mark is there already
    assert said(TWO, "a", ("ball", [3004.0, 1203.0]))[0] == [("not_ball", B)]
    # the mark says otherwise: nobody is believed
    assert said(TWO, "a", ("ball", B)) == ([("leave_out", None)], "disputes the mark")
    assert said(TWO, "a", ("not_visible", None))[0] == [("leave_out", None)]
    for unclear in ("skip", "neither"):
        assert said(TWO, unclear)[0] == [("leave_out", None)]


def test_two_finds_on_one_ball_never_teach_that_it_is_none():
    item = {"a": {"xy": A}, "b": {"xy": [3020.0, 1210.0]}}
    assert said(item, "a")[0] == [("ball", A)]


def test_one_spot_is_judged_on_its_own():
    elsewhere = ("ball", B)
    assert said(ONE, "ball")[0] == [("ball", A)]
    assert said(ONE, "ball", elsewhere)[0] == [("leave_out", None)]
    assert said(ONE, "not_ball", elsewhere, another_ball=False)[0] == [("not_ball", A)]
    assert said(ONE, "not_ball", another_ball=True)[0] == [("unsure", A)]
    assert said(ONE, "skip", elsewhere)[0] == [("unsure", A)]
    assert said(ONE, "spare", elsewhere)[0] == [("spare", A)]
    for answer in ("not_ball", "skip", "spare"):  # of the marked place itself
        assert said(ONE, answer, ("ball", A))[0] == [("leave_out", None)]
    with pytest.raises(SystemExit, match="unknown answer"):
        said(ONE, "a")


def game(root, gid, marks):
    folder = root / gid
    folder.mkdir()
    segments = [
        {"seg": s, "frames": 100, "global_offset": 100 * i, "w": 7680, "h": 2160}
        for i, s in enumerate(("s0", "s1"))
    ]
    doc = {"game_id": gid, "segments": segments, "field_polygon": FIELD}
    (folder / "game.json").write_text(json.dumps(doc))
    rows = [
        {"seg": s, "f": f, "a": "ball", "p": p, "src": "human", "ts": "t"}
        for s, f, p in marks
    ]
    text = "".join(json.dumps(r) + "\n" for r in rows)
    (folder / "ball_labels.jsonl").write_text(text)
    return folder


def picks(root, name, *rows):
    """A set of ``(game, seg, f, item, answer)``."""
    folder = root / "picks" / name
    folder.mkdir(parents=True)
    items, answers = [], []
    for i, (gid, seg, f, item, answer) in enumerate(rows):
        where = {"game_id": gid, "seg": seg, "f": f}
        items.append(item | where | {"id": f"k{i}"})
        if answer:
            row = where | {"item": f"k{i}", "submitted_at": "2026-12-24T00:00:00"}
            answers.append(row | answer)
    (folder / "manifest.json").write_text(json.dumps({"items": items}))
    if answers:
        (folder / "labels.json").write_text(json.dumps(answers))


def test_every_set_is_read_and_split_by_game(
    mock_file_system, tmp_path, held, monkeypatch
):
    dirs = [game(tmp_path, "g1", [("s1", 5, A), ("s1", 9, B)])]
    dirs.append(game(tmp_path, "g2", []))
    picks(
        tmp_path,
        "one",
        ("g1", "s1", 5, TWO, {"answer": "skip"}),
        ("g2", "s0", 7, TWO, {"answer": "a", "other_is_ball": False}),
        ("g2", "s0", 8, ONE, None),  # not answered yet
    )
    picks(tmp_path, "two", ("g1", "s1", 9, ONE, {"answer": "not_ball"}))
    picks(tmp_path, "three", ("g9", "s0", 1, ONE, None))
    judged = json.loads(common.JUDGED.read_text())["set"]
    picks(tmp_path, judged, ("g9", "s0", 1, ONE, {"answer": "ball"}))  # not training
    listed = tmp_path / "doubtful.json"
    root = ["--root", str(tmp_path / "picks"), *held]
    swipe_answers.main(
        [*root, "--game-dir", *map(str, dirs), "--doubtful", str(listed)]
        + ["--out", str(tmp_path / "out")]
    )

    def read(name):
        return json.loads((tmp_path / "out" / name).read_text())

    g1 = {"game_id": "g1", "seg": "s1"}
    assert read("g1.answers.json") == [
        g1 | {"f": 5, "use": "leave_out"},
        g1 | {"f": 9, "use": "not_ball", "xy": A},
    ]
    assert not (tmp_path / "out" / "g1.balls.jsonl").exists()
    ball = read("g2.balls.jsonl")
    assert (ball["seg"], ball["f"], ball["p"], ball["src"]) == ("s0", 7, A, "human")
    assert json.loads(listed.read_text()) == {"g1": [["s1", 5, 105]]}

    monkeypatch.setattr(common, "DOUBTFUL", listed)
    marks = {("s1", 5): 1, ("s1", 9): 2}
    offsets = {"s0": 0, "s1": 100}
    assert common.without_doubtful(marks, "g1", offsets) == {("s1", 9): 2}
    assert common.without_doubtful(marks, "g2", offsets) == marks

    with pytest.raises(SystemExit, match="no --game-dir"):
        swipe_answers.main(
            [*root, "--game-dir", str(dirs[0]), "--out", str(tmp_path / "out2")]
        )


def test_answers_of_a_held_out_game_are_refused(mock_file_system, tmp_path, held):
    folder = game(tmp_path, HELD, [])
    picks(tmp_path, "one", (HELD, "s0", 7, ONE, {"answer": "ball"}))
    with pytest.raises(SystemExit, match="held out"):
        swipe_answers.main(
            ["--root", str(tmp_path / "picks"), "--game-dir", str(folder)]
            + [*held, "--out", str(tmp_path / "out")]
        )
    assert not (tmp_path / "out").exists()


def test_the_committed_list_is_of_practice_games_only():
    listed = json.loads(common.DOUBTFUL.read_text())
    games = json.loads(HOLDOUT.read_text())["games"]
    assert not set(listed) & (set(games) | common.NOT_FOR_HARE_TRAINING)
    assert all(len(row) == 3 for rows in listed.values() for row in rows)
