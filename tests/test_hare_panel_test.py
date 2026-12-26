"""The panel test's draw and answers (training/experiments/hare/panel_test.py)."""

import json
import random
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from training.data_prep.game_sidecars import HoldOut
from training.experiments.hare import panel_test as p


@pytest.fixture(autouse=True)
def mock_ffmpeg():
    """This test needs none."""


@pytest.fixture(autouse=True)
def mock_file_system():
    """The files here are real."""


def moment(game, t, where, rest=2, passage=None):
    y = 1500 if where == "near" else 300
    spots = [(1000.0 + 200 * n, y, 0.5) for n in range(1, rest + 1)]
    return {"game": game, "t": t, "steps": [-8, -4, 0, 4, 8], "mark": (1000.0, y)} | {
        "rest": spots,
        "side": where,
        "kinds": ["pair", "neither"][: min(rest, 2)],
        "passage": passage or f"{game}#{t}",
    }


def test_finds_near_the_mark_or_each_other_do_not_count():
    finds = [(1030, 300, 0.9), (1100, 300, 0.8), (1130, 300, 0.7), (1200, 300, 0.6)]
    assert p.others((1000, 300), finds) == [(1100, 300, 0.8), (1200, 300, 0.6)]
    near = [(1090, 1500, 0.9), (1150, 1500, 0.8)]  # near spots lie further apart
    assert p.others((1000, 1500), near) == [(1150, 1500, 0.8)]


def test_two_rings_never_touch_and_hold_a_ball():
    for where in ("near", "far"):
        assert 2 * p.RING[where] < p.APART[where]
        assert p.CUT_PX[0] > 4 * p.RING[where]


def test_a_mark_beside_a_find_is_left_out():
    assert p.doubtful(
        (1000, 300), [(1048, 300, 0.4)]
    )  # outside the ring, too near for a second spot
    assert not p.doubtful((1000, 300), [(1048, 300, 0.4), (1010, 300, 0.3)])
    assert not p.doubtful((1000, 300), [(1100, 300, 0.9)])
    assert not p.doubtful((1000, 300), [])


def test_a_game_whose_marks_fit_another_time_is_left_out():
    good = {"set": "a", "+0": [50, 3.0], "+4": [40, 25.0]}
    late = {"set": "b", "+0": [52, 15.1], "+4": [54, 4.8]}
    few = {"set": "c", "+0": [6, 40.0], "+4": [5, 9.0]}
    assert not p.mistimed([good, few])
    assert p.mistimed([good, late])
    assert not p.mistimed([{"set": "d", "+0": [36, 46.7], "+4": [40, 33.9]}])


def test_the_ring_comes_from_the_two_places_whichever_is_the_mark():
    near, far = (5000.0, 1500.0), (5000.0, 900.0)
    assert p.ring_of(near, near) == 40 and p.ring_of(far, far) == 24
    assert p.ring_of(near, far) == p.ring_of(far, near) == 24


def test_trial_moments_and_their_ten_seconds_are_not_drawn(tmp_path):
    pool = [{"game": g, "t": t, "fps": 20.0} for g in "ab" for t in (0, 150, 400)]
    (tmp_path / "list.csv").write_text("id,game,frame\ndry001,a,0\n")
    seen = p.looked_at([tmp_path / "list.csv"])
    left = [(m["game"], m["t"]) for m in p.clear_of(pool, seen)]
    assert left == [("a", 400), ("b", 0), ("b", 150), ("b", 400)]


def test_a_cut_is_as_wide_as_sixteen_balls_within_limits():
    assert [p.cut_side(d) for d in (8, 20, 90)] == [208, 320, 624]


def test_marks_ten_seconds_apart_are_one_passage():
    assert p.passages([0, 200, 401, 1000], 20.0) == {0: 0, 200: 0, 401: 1, 1000: 2}


def test_the_draw_keeps_to_the_kinds_the_games_and_the_passages():
    pool = [moment(g, t, w) for g in "abcd" for t in range(40) for w in ("near", "far")]
    for m in pool:
        m["t"] += 1000 * (m["side"] == "far")
        m["passage"] = f"{m['game']}#{m['t'] // 4}"
    wanted = {("pair", "near"): 20, ("neither", "near"): 8, ("pair", "far"): 20}
    got = p.choose(pool, wanted, random.Random(1))
    assert Counter((m["kind"], m["side"]) for m in got) == wanted
    assert set(Counter(m["game"] for m in got if m["kind"] == "neither").values()) == {2}  # fmt: skip
    assert max(Counter(m["passage"] for m in got).values()) <= p.FROM_ONE
    assert len({(m["game"], m["t"]) for m in got}) == len(got)
    for m in got:
        spots = {"A": m["a"], "B": m["b"]}
        if m["kind"] == "pair":
            assert spots[m["key"]] == (*m["mark"], None)
        else:
            assert m["key"] == "neither" and None not in {v[2] for v in spots.values()}
    assert {m["key"] for m in got} == {"A", "B", "neither"}
    again = p.choose([dict(m) for m in pool], wanted, random.Random(1))
    assert [m["id"] for m in again] == [m["id"] for m in got] and again == got
    with pytest.raises(SystemExit, match="only"):
        p.choose(pool[:4], wanted, random.Random(1))


def test_a_picture_has_two_rows_of_five_and_a_ring_in_the_middle_one():
    frame = np.zeros((2160, 7680, 3), np.uint8)
    row = [p.cut(frame, (5, 2150), 24 * (k == 2)) for k in range(5)]  # over the edge
    img = p.picture({"A": row, "B": row})
    assert img.shape == (2 * (p.SHOWN + p.STRIP), 5 * p.SHOWN, 3)
    ringed = [bool(v.any()) for v in row]
    assert ringed == [False, False, True, False, False]


def test_answers_are_read_strictly():
    names = {"m001", "m002"}
    text = "m001.jpg, A\nm002.jpg, can\u2019t tell\n"
    assert p.read_answers(text, names) == {"m001": "A", "m002": "can't tell"}
    for bad in ("m001.jpg, A", "m001.jpg, A\nm002.jpg, maybe", text + "m003.jpg, B"):
        with pytest.raises(SystemExit):
            p.read_answers(bad, names)


def test_only_the_moments_where_two_differ_go_to_the_third(tmp_path):
    panel, answers = tmp_path / "panel", tmp_path / "answers"
    for b, names in (("batch01", ("m001", "m002")), ("batch02", ("m003",))):
        (panel / b).mkdir(parents=True)
        for n in names:
            (panel / b / f"{n}.jpg").write_bytes(n.encode())
    said = {"first": ["A", "B", "neither"], "second": ["A", "A", "neither"]}
    for model, (one, two, three) in said.items():
        (answers / model).mkdir(parents=True)
        (answers / model / "batch01.txt").write_text(f"m001.jpg, {one}\nm002.jpg, {two}")  # fmt: skip
        (answers / model / "batch02.txt").write_text(f"m003.jpg, {three}")
    a = SimpleNamespace(panel=panel, answers=answers, third=tmp_path / "third", out=tmp_path / "answers.csv")  # fmt: skip
    p.gather(a)
    assert [f.name for f in a.third.glob("*/*.jpg")] == ["m002.jpg"]
    assert (a.third / "batch01" / "m002.jpg").read_bytes() == b"m002"
    (answers / "third").mkdir()
    (answers / "third" / "batch01.txt").write_text("m002.jpg, A")
    p.gather(a)
    assert len(a.out.read_text().splitlines()) == 1 + 3 + 3 + 1


def test_the_hardest_moment_of_a_game_is_taken_first():
    pool = [moment(g, t, "near") for g in "ab" for t in range(5)]
    for m in pool:
        first, second = m["rest"]
        m["rest"] = [(*first[:2], 0.9 - m["t"] / 10), (*second[:2], 0.2 + m["t"] / 10)]
    pairs = p.choose(pool, {("pair", "near"): 4}, random.Random(3))
    assert {(m["game"], m["t"]) for m in pairs} == {
        (g, t) for g in "ab" for t in (0, 1)
    }
    both = p.choose(pool, {("neither", "near"): 2}, random.Random(3))
    assert {m["t"] for m in both} == {4}


def test_a_held_out_set_of_an_open_game_is_never_drawn(tmp_path, monkeypatch):
    gj = {
        "game_id": "heat__2026.01.01_vs_X_home",
        "segments": [{"seg": "s", "global_offset": 0, "frames": 900, "fps": 20.0, "w": 7680, "h": 2160}],
        "field_polygon": [[149.8, 1091.9], [2294.4, 1652.8], [3720.2, 1760.2], [5399.0, 1706.1], [7208.2, 1231.5]]
        + [[5331.7, 322.2], [4337.2, 161.1], [3696.2, 119.3], [3169.0, 137.2], [2282.4, 179.0]],
    }  # fmt: skip
    row = {"seg": "s", "a": "ball", "p": [4000.0, 600.0], "src": "human", "ts": "t"}
    rows = [row | {"f": 100, "set": "open"}, row | {"f": 200, "set": "held"}]
    finds = [{"seg": "s", "f": f, "x": 4300.0, "y": 600.0, "conf": 0.5} for f in (100, 200)]  # fmt: skip
    for name, lines in (("ball_labels.jsonl", rows), (p.REFERENCE, finds)):
        (tmp_path / name).write_text("\n".join(map(json.dumps, lines)) + "\n")
    monkeypatch.setattr(p, "active_ranges", lambda gj: [(0, 900)])
    held = HoldOut(sets=frozenset({"held"}))
    assert [m["t"] for m in p.moments(tmp_path, gj, HoldOut())] == [100, 200]
    got = p.moments(tmp_path, gj, held)
    assert [(m["t"], m["side"], m["kinds"]) for m in got] == [(100, "far", ["pair"])]
    at = got[0]["cuts"]  # by the place alone, for the mark and the find
    assert set(at) == {(4000.0, 600.0), (4300.0, 600.0)}
    assert all(p.CUT_PX[0] <= c <= p.CUT_PX[1] for c in at.values())
    assert [r["set"] for r in p.offs(tmp_path, gj, held)] == ["open"]
