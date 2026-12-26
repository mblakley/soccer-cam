"""The fit of the graded cost and its verdict."""

import json

import numpy as np
import pytest

from training.experiments.hare import find_cost_fit as ff
from video_grouper.inference.find_cost import SIGNS


@pytest.fixture(autouse=True)
def mock_ffmpeg():
    """No video tools are used here."""


@pytest.fixture(autouse=True)
def mock_file_system():
    """These tests write to a real temporary folder."""


def one(**named):
    return [float(named.get(s, 0.0)) for s in SIGNS]


def game(name="a", n=30):
    """Outside the field the ball came from the field; the surer other thing did not."""
    marks = []
    for i in range(n):
        ball, bag = one(score=0.7, outside=1, came=1), one(score=0.1, outside=1)
        marks.append({"frame": i, "passage": i, "ball": 0, "signs": [ball, bag]})
        marks.append({"frame": i, "passage": n + i, "ball": -1, "signs": [bag]})
        marks.append({"frame": i, "passage": 2 * n + i, "ball": 0, "signs": [one(score=0.2)]})  # fmt: skip
    return {"game": name, "names": list(SIGNS), "link_m_s": 30.0, "miss_cost": 2.1, "marks": marks}  # fmt: skip


def test_the_fit_learns_where_a_thing_came_from():
    got = ff.fit([game()], "full")
    w = got["weights"]
    assert w["came"] < 0 < w["outside"] and got["fitted_on"] == ["a"]
    assert got["one look alone, right"]["after"] > got["one look alone, right"]["before"]  # fmt: skip
    assert got["surprise"]["after"] < got["surprise"]["before"]
    small = ff.fit([game()], "small")["weights"]
    assert small["came"] == 0 and small["still_outside"] == 0


def test_the_place_form_leaves_the_score_as_it_is():
    doc = game()
    small, place = (ff.fit([doc], f)["weights"] for f in ("small", "place"))
    assert small["score"] != 1.0 and place["score"] == 1.0
    assert place["outside"] != 0 and place["came"] == 0


def test_a_passage_counts_once():
    a, b = game(), game()
    for m in list(b["marks"]):
        if m["passage"] == 0:
            b["marks"] += [m] * 50
    one_w, two_w = ff.fit([a], "full")["weights"], ff.fit([b], "full")["weights"]
    assert all(abs(one_w[s] - two_w[s]) < 0.005 for s in SIGNS)


def test_the_slope_is_right():
    looks = [(np.array([[0.7, 1.0], [0.1, 1.0]]), 0), (np.array([[0.4, 0.0]]), 1)]
    given = looks, [1.0, 0.5], 2.1, np.array([1.0, 0.0]), np.array([0.3, 0.5])
    w = np.array([0.4, -0.2])
    slope = ff.loss(w, *given)[1]
    for i in range(2):
        d = np.eye(2)[i] * 1e-6
        rough = (ff.loss(w + d, *given)[0] - ff.loss(w - d, *given)[0]) / 2e-6
        assert abs(rough - slope[i]) < 1e-5


def test_signs_made_differently_are_refused():
    other = game("b") | {"link_m_s": 10.0}
    with pytest.raises(SystemExit, match="same way"):
        ff.fit([game(), other], "full")


def test_weights_do_not_go_on_a_game_they_were_fitted_on(tmp_path):
    f = tmp_path / "w.json"
    f.write_text(json.dumps({"schema": ff.SCHEMA} | ff.fit([game()], "small")))
    with pytest.raises(SystemExit, match="fitted on a"):
        ff.read_weights(f, "a")
    got = ff.read_weights(f, "b")
    assert len(got["find_weights"]) == len(SIGNS) and got["find_link_m_s"] == 30.0


def test_the_ball_is_the_nearest_find_and_its_neighbour_is_left_out():
    rows = [np.array([[100.0, 100.0, 0.5], [130.0, 100.0, 0.9], [900.0, 100.0, 0.8]]), np.zeros((0, 3))]  # fmt: skip
    signs = [np.arange(3 * len(SIGNS)).reshape(3, -1), np.zeros((0, len(SIGNS)))]
    marks = [{"frame": f, "at_s": f / 20, "in_play": p, "ball_x": "105", "ball_y": "100"} for f, p in ((1, "1"), (4, "1"), (0, "0"))]  # fmt: skip
    got = ff.at_marks([0.0, 0.2], rows, signs, marks, 20.0)
    assert [(m["ball"], len(m["signs"])) for m in got] == [(0, 2), (-1, 0)]
    assert got[0]["signs"][1][0] == 2 * len(SIGNS)
    assert got[0]["passage"] == got[1]["passage"] == 0
    with pytest.raises(SystemExit, match="no look"):
        ff.at_marks([0.0, 0.2], rows, signs, [marks[0] | {"frame": 9}], 20.0)


ZONES = {"50 px or more inside": 443, "0 to 50 px inside": 267, "outside, far line": 83, "outside, near line": 12, "outside, left end": 43, "outside, right end": 26}  # fmt: skip


def judged(right_ends=69, wrong_s=(5.0, 5.0), case="right"):
    marks = []
    for zone, n in ZONES.items():
        for i in range(n):
            ok = not zone.endswith(" end") or sum(m["zone"].endswith(" end") for m in marks) < right_ends  # fmt: skip
            marks.append({"game": "g", "where": "on the field", "zone": zone, "old_state": "right" if i < n - 10 else "wrong", "new_state": "right" if ok else "wrong"})  # fmt: skip

    def column(wrong):
        return {"play_only": {"marks": {"in_picture": 800}, "time": {"wrong": wrong}}, "without_a_position": {"longer_than": {"5": 3}}}  # fmt: skip

    columns = {"g": {"old": column(wrong_s[0]), "new": column(wrong_s[1])}}
    cases = [{"id": "c1", "kind": "judged", "old is": "right", "new is": case}, {"id": "c2", "kind": "judged-by-players", "old is": "right", "new is": "wrong"}]  # fmt: skip
    return ff.verdict(marks, columns, cases, "old", "new")


def test_the_verdict_needs_every_condition():
    good = judged()
    assert good["passes"] and good["cases_lost_for_information"] == ["c2"]
    ends = judged(right_ends=59)
    assert not ends["passes"] and ends["together"]["both ends"] == [False, 60, 59]
    assert not judged(wrong_s=(5.0, 5.1))["passes"]
    lost = judged(case="wrong")
    assert not lost["passes"] and lost["cases_lost"] == ["c1"]


def test_the_verdict_refuses_other_marks():
    with pytest.raises(SystemExit, match="not the marks"):
        ff.verdict([], {"g": {}}, [], "old", "new")
