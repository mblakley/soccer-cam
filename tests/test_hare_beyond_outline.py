"""What lies how far beyond the outline (training/experiments/hare/beyond_outline.py), on made-up finds."""

import json

import pytest

from training.experiments.hare import beyond_outline as bo

FIELD = [[100, 400], [7300, 400], [7400, 1500], [50, 1500]]


@pytest.fixture(autouse=True)
def mock_file_system():
    """The real file system, in place of the shared stand-in."""


def test_the_marks_beyond_a_limit_are_told_for_every_way(tmp_path, capsys):
    rows = ["in_play,ball_x,ball_y,b_state,b-hare-h_state"]
    # inside, 60 px out, 160 px out, and one that is not in play
    rows += ["1,3000,700,right,wrong", "1,3000,340,right,right", "1,3000,240,right,none", "0,3000,240,right,right"]  # fmt: skip
    (tmp_path / "marks.csv").write_text("\n".join(rows))
    (tmp_path / "outline.json").write_text(json.dumps({"polygon": FIELD}))
    bo.main(["--right", str(tmp_path)])
    said = capsys.readouterr().out
    assert "beyond 50 px: {'marks': 2, 'b': 2, 'b-hare-h': 1}" in said
    assert "beyond 150 px: {'marks': 1, 'b': 1, 'b-hare-h': 0}" in said
    assert "beyond 200 px: {'marks': 0, 'b': 0, 'b-hare-h': 0}" in said
    with pytest.raises(SystemExit, match="--right"):
        bo.main([])


def test_finds_and_marks_are_counted_by_how_far_out_they_lie():
    ball, spare = [3000.0, 390.0, 0.4], [4000.0, 330.0, 0.9]
    finds = {t: [ball, spare, [5000.0, 900.0, 0.2]] for t in range(0, 80, 8)}
    marks = [{"frame": f, "ball_x": "3000", "ball_y": "390"} for f in ("16", "26")]
    marks.append({"frame": "56", "ball_x": "3000", "ball_y": "700"})
    marks.append({"frame": "400", "ball_x": "3000", "ball_y": "700"})  # no look there
    got = bo.count(finds, marks, FIELD, [(0, 40), (48, 80)])
    assert got["looks"] == 9 and got["marks in play with a look"] == 3
    line, out, inside = (got["bands"][k] for k in ("0 to 25 px", "50 to 100 px", "inside"))  # fmt: skip
    assert (
        line["finds"] == out["finds"] == 9 and inside["finds"] == 0
    )  # 0.2 is below the floor
    # the ball itself is no wrong find, except at the mark that lies elsewhere
    assert (line["wrong finds"], out["wrong finds"], out["best find wrong"]) == (1, 3, 3)  # fmt: skip
    assert (line["marks"], line["marks listed"]) == (2, 2)
    assert (inside["marks"], inside["marks listed"]) == (1, 0)
