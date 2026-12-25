"""Marks split by their place in the keyframe cycle and by the nearest player."""

import json
from fractions import Fraction

import av
import numpy as np
import pytest

from training.experiments.hare import clip_path
from training.experiments.hare import mark_groups as mg


@pytest.fixture
def mock_ffmpeg():
    """A real recording is written and read here."""


def film(path, frames, spacing):
    with av.open(str(path), "w") as out:
        s = out.add_stream("libx264", rate=20)
        s.width, s.height, s.pix_fmt = 64, 48, "yuv420p"
        s.time_base = Fraction(1, 20)
        s.codec_context.gop_size = spacing
        s.codec_context.max_b_frames = 0
        s.options = {"sc_threshold": "0"}
        for i in range(frames):
            picture = np.full((48, 64, 3), i * 3, np.uint8)
            out.mux(s.encode(av.VideoFrame.from_ndarray(picture, format="rgb24")))
        out.mux(s.encode())


def test_keyframes_and_the_distance_from_the_last_one(tmp_path, mock_file_system):
    clip = tmp_path / "a.mp4"
    film(clip, 50, 20)
    n, keys = mg.keyframes(clip)
    assert (n, keys) == (50, [0, 20, 40])
    assert [mg.position(t, keys) for t in (0, 19, 20, 45)] == [0, 19, 0, 5]
    mg.main(["clips", "--clips", str(clip), "--spacing", "20"])
    with pytest.raises(SystemExit, match="refused"):
        mg.main(["clips", "--clips", str(clip), "--spacing", "10"])


def test_a_find_on_the_ball_counts_as_first_only_when_it_is_the_best():
    finds = [[500, 500, 0.4], [100, 100, 0.9]]
    assert mg.judged(finds, [510, 500]) == {"found": True, "first": False, "score": 0.4}
    assert mg.judged(finds, [100, 110])["first"]
    assert mg.judged([], [0, 0]) == {"found": False, "first": False, "score": None}


def marks(game, at, right, count, start):
    return [
        {"game": game, "t": start + 400 * i, "at": at, "near": True, "first": i < right}
        for i in range(count)
    ]


def test_a_hard_game_that_is_only_marked_late_does_not_look_like_a_cycle_effect():
    easy = marks("a", 0, 36, 40, 0) + marks("a", 15, 9, 10, 100_000)
    hard = marks("b", 0, 1, 10, 0) + marks("b", 15, 4, 40, 100_000)
    assert mg.compared(easy + hard, "first")["early_less_late"] == pytest.approx(0)
    real = marks("a", 0, 36, 40, 0) + marks("a", 15, 12, 40, 100_000)
    got = mg.compared(real, "first")
    assert got["early_less_late"] == pytest.approx(0.6)
    assert 0.3 < got["low"] < 0.6 < got["high"] < 0.9


def test_beside_a_player():
    box = [[100, 100, 200, 300]]
    assert mg.beside([150, 299], box) == "inside"
    assert mg.beside([220, 310], box) == "close"
    assert mg.beside([240, 200], box) == "clear" == mg.beside([0, 0], [])


def test_finds_path_and_time_are_counted_by_the_nearest_player(
    tmp_path, mock_file_system
):
    def write(name, doc):
        (tmp_path / name).write_text(json.dumps(doc))
        return tmp_path / name

    sha = "a" * 64
    receipt = {"source_sha256": sha, "frame_count": 41, "source_seconds": 2.05}
    write("cpu-receipt.json", receipt | {"source_width": 7680, "source_height": 2160})
    looks = range(0, 41, 8)
    write(
        "hare-track-evidence.json",
        {"final": {str(t): [1000, 1200, "chosen"] for t in looks}},
    )
    ball = {0: [1000, 1200], 20: [1000, 1200], 40: [4000, 1200]}
    samples = [{"frame": t, "state": "ball", "source_xy": p} for t, p in ball.items()]
    samples.append({"frame": 30, "state": "not_visible", "source_xy": None})
    m = write("m.json", {"provenance": {"source_sha256": sha}, "samples": samples})
    f = write("f.json", {"frames": {str(t): [[1000, 1200, 0.8]] for t in looks}})
    boxes = [[3900, 1100, 4100, 1300]]
    p = write("p.json", {"frames": {}, "people": {str(t): boxes for t in looks}})
    rows, timed = mg.by_player(mg.read_clip(tmp_path, m, f, p))
    assert [(r["t"], r["group"], r["first"], r["path"]) for r in rows] == [
        (0, "clear", True, "right"),
        (20, "clear", None, "right"),  # no look at that very frame
        (40, "inside", False, "wrong"),
    ]
    got = mg.grouped(rows, timed.values())
    assert (got["clear"]["marks"], got["clear"]["at_a_look"]["marks"]) == (2, 1)
    assert (got["inside"]["path_wrong"], got["inside"]["path_right"]) == (1, 0)
    assert sum(g["seconds"] for g in got.values()) == pytest.approx(41 / 20)
    out = tmp_path / "report.json"
    one = [str(v) for v in ("--work", tmp_path, "--marks", m, "--finds", f)]
    mg.main(["players", *one, "--players", str(p), "--out", str(out)])
    assert json.loads(out.read_text())["all"]["clear"]["marks"] == 2
    steps = tmp_path / "steps.json"
    mg.main(["holders", *one, "--players", str(p), "--out", str(steps)])
    assert json.loads(steps.read_text())["together"]["all"]
    # corrected marks name their video in another place
    m = write("m.json", {"summary": {"clip": {"source_sha256": sha}}, "samples": samples})  # fmt: skip
    assert mg.by_player(mg.read_clip(tmp_path, m, f, p))[0] == rows
    m = write("m.json", {"summary": {}, "samples": samples})
    with pytest.raises(SystemExit, match="another video"):
        mg.read_clip(tmp_path, m, f, p)


ONE, TWO = [100, 100, 150, 250], [600, 100, 650, 250]


def test_a_step_between_two_players_is_blocked_unless_something_connects_them():
    path = {0: [125, 250], 8: [625, 250]}
    people = {0: [ONE, TWO], 4: [ONE, TWO], 8: [ONE, TWO]}
    assert mg.blocked(0, 8, path, {}, people)
    assert mg.blocked(0, 8, path, {4: [[380, 250, 0.1]]}, people)
    assert not mg.blocked(0, 8, path, {4: [[380, 250, 0.5]]}, people)  # a free ball
    assert mg.blocked(0, 8, path, {4: [[600, 250, 0.5]]}, people)  # at the other one
    touching = [160, 100, 210, 250]
    assert not mg.blocked(0, 8, {0: [125, 250], 8: [185, 250]}, {}, dict.fromkeys(people, [ONE, touching]))  # fmt: skip
    assert not mg.blocked(0, 8, {0: [125, 250], 8: [380, 250]}, {}, people)


def test_the_same_player_running_is_no_change_of_holder():
    people = {t: [[100 + 10 * t, 100, 150 + 10 * t, 250]] for t in (0, 4, 8)}
    assert not mg.blocked(0, 8, {0: [125, 250], 8: [205, 250]}, {}, people)


def test_blocked_steps_are_counted_by_what_they_lead_to():
    steps = [
        ("right", "right", True, False),
        ("right", "wrong", True, True),
        ("wrong", "wrong", True, True),
        ("wrong", "right", True, True),
        ("right", "wrong", False, False),
    ]
    got = mg.by_holder(steps)
    assert got["near"] == {
        "wrong_stretches": 1,
        "wrong_stretches_blocked": 1,
        "steps_to_the_right_ball": 2,
        "right_steps_blocked": 1,
        "returns_blocked": 1,
    }
    assert got["all"]["wrong_stretches"] == 2


def test_the_looks_can_start_later_in_the_cycle():
    finds = {t: [[0, 0, 0.5]] for t in range(0, 100, 4)}
    got, _ = clip_path.thin(finds, dict.fromkeys(finds, []), 20, 8)
    assert list(got) == ["8", "28", "48", "68", "88"]
