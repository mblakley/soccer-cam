"""A find's share of balls in place of its score (training/experiments/hare/price_finds.py), on made-up finds."""

import csv
import json

import numpy as np
import pytest

from training.experiments.hare import price_finds as pf

FIELD = [[200, 1200], [2500, 1400], [3700, 1400], [5400, 1350], [7400, 1200],
         [5800, 450], [4400, 350], [3700, 300], [3200, 330], [2300, 420]]  # fmt: skip
BALL = [3700.0, 900.0]


@pytest.fixture(autouse=True)
def mock_file_system():
    """The real file system, in place of the shared stand-in."""


def mark(t):
    return {"frame": str(t), "ball_x": "3700", "ball_y": "900"}


def test_the_nearest_find_is_the_ball_and_others_that_near_are_left_out():
    finds = {
        8: [[*BALL, 0.6], [3710.0, 900.0, 0.9], [5000.0, 900.0, 0.7]],
        16: [[3800.0, 900.0, 0.8], [5000.0, 900.0, 0.04]],  # none near enough
        24: [[*BALL, 0.5]],  # the mark is too late for it
    }
    got = pf.examples(finds, [mark(10), mark(16), mark(27)], [5.0, 5.0, 5.0])
    assert sorted(got) == [(0.6, True), (0.7, False), (0.8, False)]
    assert pf.examples({8: []}, [mark(8)], [5.0]) == []
    # a wider ball reaches farther
    assert (0.8, True) in pf.examples(finds, [mark(16)], [40.0])


def test_the_curve_is_found_again_and_keeps_the_order():
    rng = np.random.default_rng(0)
    scores = rng.uniform(0.05, 0.99, 20_000)
    ball = rng.random(20_000) < pf.share([-3.0, 1.8], scores)
    curve = pf.fit(list(zip(scores.tolist(), ball.tolist(), strict=True)))
    assert curve == pytest.approx([-3.0, 1.8], abs=0.15)
    rows = {8: [[float(k), 0.0, 0.04 + k / 30, 7.0] for k in range(20)]}
    new = pf.priced(rows, curve)[8]
    assert [f[0] for f in new] == list(range(19, 7, -1)) and new[0][3] == 7.0
    assert [f[2] for f in new] == sorted((f[2] for f in new), reverse=True)
    assert pf.priced({8: [[0.0, 0.0, 0.04]]}, curve) == {8: []}
    with pytest.raises(SystemExit, match="not the ball more often"):
        pf.fit([(0.9, False), (0.1, True)] * 50 + [(0.9, True), (0.1, False)])


def test_no_game_is_priced_by_its_own_curve(tmp_path, capsys):
    def game(name, model="m"):
        frames = {str(t): [[*BALL, 0.5 + t % 3 / 10], [5000.0, 900.0, 0.5], [2500.0, 900.0, 0.8]] for t in range(0, 80, 8)}  # fmt: skip
        doc = {"source_sha256": name, "onnx_sha256": model, "crops_per_look": 300, "frames": frames}  # fmt: skip
        (tmp_path / f"{name}.json").write_text(json.dumps(doc))
        return str(tmp_path / f"{name}.json")

    with (tmp_path / "marks.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "ball_x", "ball_y", "in_play"])
        for t in range(0, 80, 8):  # at some looks the ball is elsewhere
            w.writerow([t, *(BALL if t % 3 else (1500, 900)), 1])
    (tmp_path / "outline.json").write_text(json.dumps({"polygon": FIELD, "picture": [7680, 2160]}))  # fmt: skip
    curve = str(tmp_path / "curve.json")
    one, two, other = game("one"), game("two"), game("three", "another")
    pf.main(["fit", "--game", "one", "--hare", one, "--rows", str(tmp_path), "--out", curve])  # fmt: skip
    pf.main(["apply", "--game", "two", "--hare", two, "--curve", curve, "--out", str(tmp_path / "new")])  # fmt: skip
    doc = json.loads((tmp_path / "new" / "two.json").read_text())
    said = capsys.readouterr().out.splitlines()[-1]
    assert "10 looks priced by the curve of one" in said and "of 30 finds cost less than a miss" in said  # fmt: skip
    assert doc["crops_per_look"] == 300 and doc["priced"]["fitted_on"] == "one"
    assert all(0 < f[2] < 1 and len(rows) == 3 for rows in doc["frames"].values() for f in rows)  # fmt: skip
    for name, file in (("one", one), ("three", other), ("two", one)):
        with pytest.raises(SystemExit, match="refused"):
            pf.main(["apply", "--game", name, "--hare", file, "--curve", curve, "--out", str(tmp_path / "no")])  # fmt: skip
