"""Strict decoding refuses a clip whose frame count is not the one game.json declares."""

import numpy as np
import pytest

av = pytest.importorskip("av")

from training.data_prep import segment_decode as sd  # noqa: E402


# conftest mocks av.open and os.path.exists for every test; this module needs the real ones
@pytest.fixture(autouse=True)
def mock_ffmpeg():
    yield


@pytest.fixture(autouse=True)
def mock_file_system():
    yield


def _clip(path, n):
    with av.open(str(path), "w") as c:
        s = c.add_stream("mpeg4", rate=20)
        s.width, s.height, s.pix_fmt = 64, 48, "yuv420p"
        for i in range(n):
            img = np.full((48, 64, 3), i * 20, np.uint8)
            for pkt in s.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                c.mux(pkt)
        for pkt in s.encode():
            c.mux(pkt)


def test_strict_decode_refuses_a_frame_count_mismatch(tmp_path):
    _clip(tmp_path / "s0.mp4", 5)
    ok = [{"seg": "s0", "global_offset": 0, "frames": 5}]
    got = [
        g
        for g, _ in sd.iter_frames_from_segments(
            tmp_path, ok, [1, 3], 0, hwaccel=False, strict=True
        )
    ]
    assert got == [1, 3]
    bad = [{"seg": "s0", "global_offset": 0, "frames": 6}]
    with pytest.raises(
        sd.FrameCountMismatch, match="5 frames in the clip, game.json declares 6"
    ):
        list(
            sd.iter_frames_from_segments(
                tmp_path, bad, [1], 0, hwaccel=False, strict=True
            )
        )
    # non-strict callers keep the old behaviour
    assert [
        g for g, _ in sd.iter_frames_from_segments(tmp_path, bad, [1], 0, hwaccel=False)
    ] == [1]
