"""The passages come from the marks by a fixed rule, and always show a ball the new framing loses."""

import json

import av
import numpy as np
import pytest

from training.experiments.hare import compare_film

FPS = 10


@pytest.fixture
def mock_ffmpeg():
    """These tests read and write real videos."""


def mark(t, x, y):
    return {"frame": t, "state": "ball", "source_xy": [x, y]}


def clip(lost):
    """100 s: mid-field, far at 30 s, near at 60 s, a quick change of side at 80 s."""
    marks = []
    for s in range(100):
        y = 300 if 30 <= s < 40 else 1500 if 60 <= s < 70 else 700
        x = 6000 if 82 <= s < 90 else 1000
        marks.append(mark(s * FPS, x, y))
    return {"name": "a", "frames": 1000, "fps": FPS, "marks": marks, "lost": lost}


def test_each_kind_of_play_is_picked_once_without_overlap():
    got = compare_film.pick([clip([50, 330])], 10)
    assert [w["why"] for w in got] == [
        "ball lost",
        "far play",
        "near play",
        "fast change",
    ]
    assert got[0]["start"] <= 50 < got[0]["stop"]
    assert 250 <= got[1]["start"] <= 350 and 550 <= got[2]["start"] <= 650
    assert got[3]["start"] < 820 < got[3]["stop"]
    assert all(a["stop"] <= b["start"] for a, b in zip(got, got[1:], strict=False))


def test_the_marks_only_the_present_framing_shows_are_the_price(
    tmp_path, mock_file_system
):
    def path(framing, seen):
        rows = [{"frame": t, "in_frame": t in seen} for t in (0, 10, 20)]
        return {"framing": framing, "samples": rows}

    marks, view = tmp_path / "m.json", tmp_path / "v.json"
    rows = [mark(10, 1, 1), mark(0, 1, 1), {"frame": 5, "state": "not_visible"}]
    marks.write_text(json.dumps({"samples": rows}))
    paths = [path(None, {0, 10}), path("x", {0, 20})]
    view.write_text(json.dumps({"paths": paths}))
    balls, lost = compare_film.read_clip(marks, view, "x")
    assert [b["frame"] for b in balls] == [0, 10] and lost == [10]


def film(path, light, pictures=30):
    with av.open(str(path), "w") as dst:
        stream = dst.add_stream("libx264", rate=FPS)
        stream.width, stream.height, stream.pix_fmt = 320, 180, "yuv420p"
        for _ in range(pictures):
            view = np.full((180, 320, 3), light, np.uint8)
            dst.mux(stream.encode(av.VideoFrame.from_ndarray(view, "rgb24")))
        dst.mux(stream.encode())


def test_both_films_are_shown_with_the_present_one_above(tmp_path, mock_file_system):
    film(tmp_path / "now.mp4", 60)
    film(tmp_path / "new.mp4", 180)
    films = {"a": (tmp_path / "now.mp4", tmp_path / "new.mp4")}
    out = tmp_path / "both.mp4"
    passages = [{"clip": "a", "start": 5, "stop": 15, "why": "far play"}]
    size = (320, 180)
    assert compare_film.write(passages, films, ("Today", "New"), out, size) == 10
    with av.open(str(out)) as src:
        views = [f.to_ndarray(format="rgb24") for f in src.decode(video=0)]
    assert len(views) == 10 and views[0].shape == (360, 320, 3)
    assert abs(views[0][60:170].mean() - 60) < 6
    assert abs(views[0][240:].mean() - 180) < 6
    passages[0]["stop"] = 40
    with pytest.raises(SystemExit, match="too short"):
        compare_film.write(passages, films, ("Today", "New"), out, size)
