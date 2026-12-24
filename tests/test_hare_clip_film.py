"""The short film is the clip's own start, and never drawn from another video's path."""

import json

import av
import numpy as np
import pytest

from training.experiments.hare import clip_film


@pytest.fixture
def mock_ffmpeg():
    """These tests read and write real videos."""


def video(path, pictures):
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=20)
        stream.width, stream.height, stream.pix_fmt = 64, 64, "yuv420p"
        for i in range(pictures):
            image = np.full((64, 64, 3), i * 4, np.uint8)
            out.mux(stream.encode(av.VideoFrame.from_ndarray(image, "rgb24")))
        out.mux(stream.encode())


def test_the_first_seconds_are_kept_and_play(tmp_path, mock_file_system):
    video(tmp_path / "whole.mp4", 60)
    kept = clip_film.cut(tmp_path / "whole.mp4", tmp_path / "part.mp4", 2.0)
    with av.open(str(tmp_path / "part.mp4")) as src:
        shades = [f.to_ndarray(format="rgb24").mean() for f in src.decode(video=0)]
    assert len(shades) == kept and 38 <= kept <= 43
    assert shades[0] < 4 and shades == sorted(shades)


def test_a_path_of_another_video_is_refused(tmp_path, mock_file_system):
    (tmp_path / "clip.mp4").write_bytes(b"x")
    (tmp_path / "cpu-receipt.json").write_text(json.dumps({"source_sha256": "other"}))
    with pytest.raises(SystemExit, match="another video"):
        clip_film.main(
            ["--clip", str(tmp_path / "clip.mp4"), "--work", str(tmp_path)]
            + ["--out", str(tmp_path / "film.mp4")]
        )


def test_two_films_are_stacked_picture_by_picture(tmp_path, mock_file_system):
    video(tmp_path / "a.mp4", 20)
    video(tmp_path / "b.mp4", 20)
    out = tmp_path / "both.mp4"
    assert clip_film.stack(tmp_path / "a.mp4", tmp_path / "b.mp4", out, (64, 64)) == 20
    with av.open(str(out)) as src:
        last = [f.to_ndarray(format="rgb24") for f in src.decode(video=0)][-1]
    assert last.shape == (128, 64, 3)
    assert abs(last[:64].mean() - 76) < 5 and abs(last[64:].mean() - 76) < 5
    video(tmp_path / "short.mp4", 10)
    with pytest.raises(ValueError):
        clip_film.stack(tmp_path / "a.mp4", tmp_path / "short.mp4", out, (64, 64))
