"""Frame numbers find the right picture when the camera spaces frames unevenly."""

from fractions import Fraction

import av
import numpy as np
import pytest

from training.player_tracks.frames import frame_times, pictures


@pytest.fixture
def uneven(tmp_path, monkeypatch):
    """90 frames, each a flat grey of its own number, with gaps of 25 to 100 ms."""
    monkeypatch.setattr(av, "open", av.container.open)  # conftest mocks av.open
    path = tmp_path / "uneven.mp4"
    gaps = np.random.default_rng(1).choice([25, 50, 50, 100], 90)
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=20, options={"crf": "5", "g": "15"})
        stream.width, stream.height, stream.pix_fmt = 64, 64, "yuv420p"
        stream.time_base = stream.codec_context.time_base = Fraction(1, 1000)
        for n, pts in enumerate(np.cumsum(gaps)):
            image = np.full((64, 64, 3), 20 + 2 * n, np.uint8)
            frame = av.VideoFrame.from_ndarray(image, format="bgr24")
            frame.pts, frame.time_base = int(pts), Fraction(1, 1000)
            out.mux(stream.encode(frame))
        out.mux(stream.encode())
    return path


def shade(picture):
    return float(picture.to_ndarray(format="bgr24").mean())


def test_each_frame_number_gives_its_own_picture(uneven):
    with av.open(str(uneven)) as whole:
        shades = [shade(p) for p in whole.decode(video=0)]
    assert len(shades) == len(frame_times(uneven)) == 90
    assert min(np.diff(shades)) > 0.9  # neighbours can be told apart
    for n, picture in pictures(uneven, [3, 4, 9, 40, 41, 88], jump=10):
        assert shade(picture) == pytest.approx(shades[n], abs=0.4)


def test_a_frame_past_the_end_is_an_error(uneven):
    with pytest.raises(ValueError):
        list(pictures(uneven, [90]))
