"""Which trained hare goes on, by the rule fixed before the training."""

import json

import pytest

from training.experiments.hare import arms_at_marks as am


@pytest.fixture(autouse=True)
def mock_ffmpeg():
    """No video tools are used here."""


@pytest.fixture(autouse=True)
def mock_file_system():
    """These tests write to a real temporary folder."""


BALL, OTHER = [100.0, 1500.0, 0.5], [900.0, 1500.0, 0.9]


def scores(folder, near, far):
    """``near`` and ``far`` name what the hare found at each mark: first, among or none."""
    finds = {"first": [BALL, OTHER], "among": [OTHER, BALL], "none": [OTHER]}
    rows = [{"t": t, "xy": [100, 1500], "hare": finds[h]} for t, h in enumerate(near)]
    for t, h in enumerate(far, 100):
        up = [[x, 500, s] for x, _, s in finds[h]]
        rows.append({"t": t, "xy": [100, 500], "hare": up})
    folder.mkdir()
    (folder / "g.json").write_text(json.dumps({"rows": rows}))
    (folder / "total.json").write_text(json.dumps({"games": ["g"]}))
    return folder


def marks(path, frames, out_of_play=()):
    rows = [f"{t},{int(t not in out_of_play)}" for t in frames]
    path.write_text("\n".join(["frame,in_play", *rows]) + "\n")
    return path


def run(tmp_path, *more, **arms):
    # two or three marks a side here, so one mark is a lead
    args = ["--near-band", "0", "--scores", *[f"{n}={d}" for n, d in arms.items()]]
    am.main([*args, "--out", str(tmp_path / "t.json"), *more])
    return json.loads((tmp_path / "t.json").read_text())


def test_the_best_near_the_camera_wins_if_it_holds_the_far_side(tmp_path):
    csv = marks(tmp_path / "m.csv", [0, 1, 2, 100, 101], out_of_play=[2])
    plain = scores(tmp_path / "p", ["first", "none", "first"], ["first", "first"])
    good = scores(tmp_path / "g", ["first", "first", "none"], ["first", "first"])
    lossy = scores(tmp_path / "l", ["first", "first", "first"], ["first", "among"])
    m = ["--marks", f"g={csv}"]
    doc = run(tmp_path, *m, plain=plain, good=good, lossy=lossy)
    assert doc["chosen"] == "good"
    near = doc["arms"]["good"]["g"]
    window = {"first in one window": 2, "wrong": 0}
    assert near["in play, near"] == {"marks": 2, "first": 2, "among": 0, "none": 0} | window | {"wrong": 2}  # fmt: skip
    assert near["all marks, near"] == {"marks": 3, "first": 2, "among": 0, "none": 1} | window | {"wrong": 3}  # fmt: skip
    assert run(tmp_path, *m, plain=plain, lossy=lossy)["chosen"] == "plain"


def test_a_full_tie_goes_to_the_faster_and_unknown_marks_are_counted(tmp_path):
    csv = marks(tmp_path / "m.csv", [0, 100])
    a = scores(tmp_path / "a", ["first", "first"], ["first"])
    b = scores(tmp_path / "b", ["first", "none"], ["first"])
    faster = ["--look-s", "plain=0.4", "other=0.5"]
    doc = run(tmp_path, "--marks", f"g={csv}", *faster, plain=b, other=a)
    assert doc["chosen"] == "plain" and doc["not_in_the_marks_table"] == 1
    same = ["--look-s", "plain=0.4", "other=0.4"]
    with pytest.raises(SystemExit, match="seconds a look"):
        run(tmp_path, "--marks", f"g={csv}", *same, plain=b, other=a)


def test_other_marks_or_games_are_refused(tmp_path):
    csv = marks(tmp_path / "m.csv", [0, 100])
    a = scores(tmp_path / "a", ["first"], ["first"])
    b = scores(tmp_path / "b", ["first", "none"], ["first"])
    with pytest.raises(SystemExit, match="other marks"):
        run(tmp_path, "--marks", f"g={csv}", plain=a, other=b)
    with pytest.raises(SystemExit, match="other games"):
        run(tmp_path, "--marks", f"h={csv}", plain=a)


def test_one_window_on_the_ball_leaves_only_the_rivals_beside_it(tmp_path):
    csv = marks(tmp_path / "m.csv", [0, 1, 2, 100])
    folder = scores(tmp_path / "p", ["among", "among", "none"], ["first"])
    doc = json.loads((folder / "g.json").read_text())
    doc["rows"][1]["hare"] = [[200.0, 1500.0, 0.9], BALL]  # a surer find 100 px away
    (folder / "g.json").write_text(json.dumps(doc))
    near = run(tmp_path, "--marks", f"g={csv}", plain=folder)["arms"]["plain"]["g"]
    assert near["in play, near"]["first"] == 0
    assert near["in play, near"]["first in one window"] == 1


def test_a_tie_near_the_camera_goes_to_the_better_far_side():
    def arms(**counts):
        part = lambda first, marks: {"first": first, "marks": marks}  # noqa: E731
        return {n: {"all games": {"in play, near": part(near, 235), "in play, far": part(far, 639)}} for n, (near, far) in counts.items()}  # fmt: skip

    four = {"plain": (131, 360), "sized": (138, 352), "level": (138, 366)}
    assert am.choose(arms(**four), 2.0) == "level"
    assert am.choose(arms(**four | {"level": (136, 366)}), 2.0) == "level"
    assert am.choose(arms(**four | {"level": (135, 366)}), 2.0) == "sized"
    # too weak on the far side: neither chosen nor the one the others are measured by
    assert am.choose(arms(**four, lossy=(150, 340)), 2.0) == "level"
    even = arms(**four | {"level": (137, 352)})
    with pytest.raises(SystemExit, match="look-s"):
        am.choose(even, 2.0)
    assert am.choose(even, 2.0, {"sized": 0.53, "level": 0.48}) == "level"


def test_one_wide_scoring_gives_the_table_of_the_narrow_one(tmp_path):
    outline = [[1000, 600], [3000, 600], [3000, 1800], [1000, 1800]]
    (tmp_path / "f.json").write_text(json.dumps({"polygon": outline}))
    # the best find lies 150 px left of the field
    for name, margin in (("wide", {"margin": 200}), ("old", {})):
        (tmp_path / name).mkdir()
        rows = [{"t": y, "xy": [2000, y], "hare": [[850, y, 0.9], [2000, y, 0.5]]} for y in (700, 1500)]  # fmt: skip
        (tmp_path / name / "g.json").write_text(json.dumps({"rows": rows}))
        (tmp_path / name / "total.json").write_text(json.dumps({"games": ["g"]} | margin))  # fmt: skip
    m = ["--marks", f"g={marks(tmp_path / 'm.csv', [700, 1500])}"]
    fields = ["--fields", f"g={tmp_path / 'f.json'}"]
    wide, old = tmp_path / "wide", tmp_path / "old"

    def first(doc, arm):
        near = doc["arms"][arm]["g"]["in play, near"]
        return doc["within_px"], near["first"], near["wrong"]

    assert first(run(tmp_path, *m, wide=wide), "wide") == (200, 0, 1)
    speed = [
        "--look-s",
        "wide=2",
        "old=1",
    ]  # the same finds are left, so the two are tied
    narrow = run(tmp_path, *m, *fields, *speed, "--within", "100", wide=wide, old=old)
    assert first(narrow, "wide") == first(narrow, "old") == (100, 1, 0)
    with pytest.raises(SystemExit, match="with margins"):
        run(tmp_path, *m, wide=wide, old=old)
    with pytest.raises(SystemExit, match="up to 100 px"):
        run(tmp_path, *m, *fields, "--within", "200", wide=wide, old=old)
    with pytest.raises(SystemExit, match="needs --fields"):
        run(tmp_path, *m, "--within", "100", wide=wide)


def test_the_pointer_line_counts_only_balls_the_second_finder_sees(tmp_path, capsys):
    outline = [[100, 400], [7300, 400], [7400, 1500], [50, 1500]]
    (tmp_path / "field.json").write_text(json.dumps({"polygon": outline}))
    ball, far_off = [3000.0, 900.0], [6000.0, 900.0]
    # frame 0: the ball is the second find; 8: the second finder does not see it; 16: the only find is elsewhere
    finds = {0: [[*far_off, 0.9], [*ball, 0.5]], 8: [[*ball, 0.5]], 16: [[*far_off, 0.2]]}  # fmt: skip
    rows = [{"t": t, "xy": ball, "hare": f} for t, f in finds.items()]
    (tmp_path / "s").mkdir()
    (tmp_path / "s" / "g.json").write_text(json.dumps({"rows": rows}))
    (tmp_path / "s" / "total.json").write_text(json.dumps({"games": ["g"]}))
    seen = {"0": [[*ball, 0.6, 20.0]], "8": [[*far_off, 0.6, 20.0]], "18": [[*ball, 0.3, 20.0]]}  # fmt: skip
    (tmp_path / "b.json").write_text(json.dumps({"frames": seen}))
    csv = marks(tmp_path / "m.csv", [0, 8, 16])
    ask = am.pointer([tmp_path / "b.json"], tmp_path / "field.json")
    got = am.read_arm(tmp_path / "s", {"g": am.read_play(csv)}, 1000, 30, {"g": ask})
    assert [m["second sees"] for m in got] == [True, False, True]
    assert [m["pointed 1"] for m in got] == [False, False, False]
    assert [m["pointed 3"] for m in got] == [True, False, False]
    assert [m["wrong"] for m in got] == [1, 0, 0]
    line = am.more(am.count(got))
    assert "wrong finds a mark 0.33; of 2 the second" in line and line.endswith("three 1")  # fmt: skip
    with pytest.raises(SystemExit, match="no saved look"):
        ask(40, ball, [])
    args = ["--scores", f"a={tmp_path / 's'}", "--marks", f"g={csv}", "--out", str(tmp_path / "t.json")]  # fmt: skip
    with pytest.raises(SystemExit, match="every game"):
        am.main([*args, "--second", f"g={tmp_path / 'b.json'}"])
