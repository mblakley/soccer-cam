"""The Hare's finds scored again by place and furniture (training/experiments/hare/rescore.py), on made-up finds."""

import json

import numpy as np
import pytest

from training.experiments.hare import rescore
from training.experiments.hare.field_score import edge_px

OUTLINE = [[200, 1200], [2500, 1400], [3700, 1400], [5400, 1350], [7400, 1200],
           [5800, 450], [4400, 350], [3700, 300], [3200, 330], [2300, 420]]  # fmt: skip
WEIGHTS = {
    "MUST_NOT_BE_USED_TO_JUDGE": ["seen"],
    "fitted_on": ["seen"],
    "hare_onnx_sha256": "m",
    "features": ["logit_score", "edge_100", "beside", "on_outline", "log_pers3"],
    "constants": {"pers_px": 15.0, "far_s": 10.0, "sure": 0.3, "line_px": 25.0, "edge_clip_px": [-200.0, 300.0], "score_clip": [0.0001, 0.9999], "pers_eps": 0.001},
    "forms": {f: {"mean": [0.0] * 5, "scale": [1.0] * 5, "coef": [1.0, 0.0, -1.0, 0.0, -1.0], "intercept": -6.0} for f in rescore.FORMS},
}  # fmt: skip
POST = [3000.0, 260.0]  # beside the field, found in every look


@pytest.fixture(autouse=True)
def mock_ffmpeg():
    """No video tools are used here."""


@pytest.fixture(autouse=True)
def mock_file_system():
    """These tests write to a real temporary folder."""


def finds():
    """100 looks of 0.4 s: a post at every look, a ball that rolls, and one that rests for 6 s."""
    out = {}
    for k in range(100):
        ball = [3500.0, 900.0] if 40 <= k < 55 else [1000.0 + 40 * k, 800.0]
        out[8 * k] = [[*POST, 0.8, 7.0], [*ball, 0.5, 9.0]]
    return out


def test_what_is_always_there_falls_behind_what_moves_or_rests():
    made = finds()
    new, feats = rescore.rescore_with_features(made, OUTLINE, WEIGHTS, 20.0)
    assert all(new[t][1][2] > new[t][0][2] for t in made)
    assert [f[:2] + f[3:] for f in new[80]] == [f[:2] + f[3:] for f in made[80]]
    assert made[80][0][2] == 0.8  # the finds given stay as they are
    whole = feats["pers3_whole_game"].reshape(100, 2)
    assert np.all(whole[:, 0] == 1) and np.all(whole[40:55, 1] == 0)
    # earlier looks only: at the start nothing is known yet
    early = feats["pers3_earlier_looks_only"].reshape(100, 2)[:, 0]
    assert np.all(early[:26] == 0) and np.all(early[26:] == 1)
    points = [f[:2] for f in made[80]] + [[200, 1200], [7600, 100], [3700, 1410]]
    want = [edge_px(np.asarray(OUTLINE, np.float32), p) for p in points]
    assert np.allclose(rescore.edge_px(OUTLINE, points), want, atol=1e-3)


def test_the_hares_scale_keeps_the_new_order_and_the_old_scores():
    old = np.array([0.9, 0.2, 0.5, 0.5])
    new = np.array([0.01, 0.3, 0.02, 0.02])
    assert rescore.on_scale_of(new, old).tolist() == [0.2, 0.9, 0.5, 0.5]


def test_looks_left_out_do_not_reach_the_scores_of_the_others(tmp_path):
    """With the Hare at every second look, what it would have seen between them changes nothing."""
    made = finds()
    changed = {t: r if t % 16 == 0 else [[1000.0 + t, 800.0, 0.9, 7.0]] for t, r in made.items()}  # fmt: skip
    (tmp_path / "game.json").write_text(json.dumps({"segments": [{"frames": 800, "fps": 20.0}]}))  # fmt: skip
    (tmp_path / "field.json").write_text(json.dumps({"polygon": OUTLINE}))
    (tmp_path / "w.json").write_text(json.dumps(WEIGHTS))

    def call(name, rows, *more):
        doc = {"source_sha256": "new", "onnx_sha256": "m", "frames": rows}
        (tmp_path / f"{name}.json").write_text(json.dumps(doc))
        rescore.main(["--game", "new", "--hare", str(tmp_path / f"{name}.json"), "--segments", str(tmp_path), "--field", str(tmp_path / "field.json"),
                      "--weights", str(tmp_path / "w.json"), "--out", str(tmp_path / f"out-{name}"), *more])  # fmt: skip
        return json.loads((tmp_path / f"out-{name}" / f"{name}.json").read_text())[
            "frames"
        ]

    one, two = (call(n, r, "--every-nth", "2") for n, r in (("one", made), ("two", changed)))  # fmt: skip
    assert one == two and list(one) == [str(t) for t in made]
    assert all(bool(rows) == (int(t) % 16 == 0) for t, rows in one.items())
    # with every look the scores do depend on them
    every = call("three", made), call("four", changed)
    assert any(every[0][str(t)] != every[1][str(t)] for t in range(0, 800, 16))


def test_files_come_out_as_they_went_in_and_a_seen_game_is_refused(tmp_path):
    made = finds()
    base = {"source_sha256": "new", "onnx_sha256": "m", "crops_per_look": 300}
    halves = {"h1": {t: r for t, r in made.items() if t < 400}, "h2": {t: r for t, r in made.items() if t >= 400}}  # fmt: skip
    for name, rows in halves.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(base | {"frames": rows}))
    (tmp_path / "game.json").write_text(json.dumps({"segments": [{"frames": 800, "fps": 20.0}]}))  # fmt: skip
    (tmp_path / "field.json").write_text(json.dumps({"polygon": OUTLINE}))
    (tmp_path / "w.json").write_text(json.dumps(WEIGHTS))

    def call(game, out, *more):
        rescore.main(["--game", game, "--hare", *(str(tmp_path / f"{h}.json") for h in halves), "--segments", str(tmp_path),
                      "--field", str(tmp_path / "field.json"), "--weights", str(tmp_path / "w.json"), "--out", str(tmp_path / out), *more])  # fmt: skip
        return {
            h: json.loads((tmp_path / out / f"{h}.json").read_text()) for h in halves
        }

    got = call("new", "p")
    want = rescore.rescore(made, OUTLINE, WEIGHTS, 20.0)
    assert {int(t): r for d in got.values() for t, r in d["frames"].items()} == want
    assert got["h1"]["crops_per_look"] == 300 and got["h1"]["rescored"]["form"] == "whole game"  # fmt: skip
    assert list(got["h2"]["frames"]) == [str(t) for t in halves["h2"]]
    kept = call("new", "s", "--scale", "hare")
    scores = sorted(f[2] for d in kept.values() for r in d["frames"].values() for f in r)  # fmt: skip
    assert scores == sorted(f[2] for r in made.values() for f in r)
    assert all(r[1][2] >= r[0][2] for d in kept.values() for r in d["frames"].values())
    # finds of another Hare only if that is said, and it is written down
    (tmp_path / "other.json").write_text(json.dumps(WEIGHTS | {"hare_onnx_sha256": "older"}))  # fmt: skip
    with pytest.raises(SystemExit, match="another model's finds"):
        call("new", "no", "--weights", str(tmp_path / "other.json"))
    with pytest.raises(SystemExit, match="though --other-model"):
        call("new", "no", "--other-model")
    moved = call("new", "o", "--weights", str(tmp_path / "other.json"), "--other-model")
    assert moved["h1"]["frames"] == got["h1"]["frames"]
    assert moved["h1"]["rescored"]["fitted_on_model"] == "older"
    for game in ("seen", "third"):
        with pytest.raises(SystemExit, match="refused"):
            call(game, "no")
    assert not (tmp_path / "no").exists()
