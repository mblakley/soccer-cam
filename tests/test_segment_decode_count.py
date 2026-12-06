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


def test_frame_counts_are_checked_for_every_game_before_refusing(tmp_path):
    from training.cli import detr_arms as da

    for g, n in (("a", 5), ("b", 4)):
        (tmp_path / g).mkdir()
        _clip(tmp_path / g / "s0.mp4", n)
    cfg = [
        {"game_id": g, "video": str(tmp_path / g / "x.mp4"),
         "segments": [{"seg": "s0", "global_offset": 0, "frames": 5}]}
        for g in ("a", "b")
    ]  # fmt: skip
    assert sd.segment_frame_counts(tmp_path / "a", cfg[0]["segments"]) == {"s0": 5}
    assert da.check_frame_counts(cfg[:1]) == {"a": {"s0": 5}}
    with pytest.raises(
        SystemExit, match="1 segments differ.*b/s0: clip 4, game.json 5"
    ):
        da.check_frame_counts(cfg)


def test_frame_counts_command_for_held_out_games(tmp_path, monkeypatch):
    import json
    import sys

    from training.cli import detr_arms as da

    (tmp_path / "g").mkdir()
    _clip(tmp_path / "g" / "s0.mp4", 5)
    gj = {"game_id": "g", "segments": [{"seg": "s0", "global_offset": 0, "frames": 5}]}
    (tmp_path / "g" / "game.json").write_text(json.dumps(gj))
    out = tmp_path / "fc.json"
    argv = ["x", "frame-counts", "--game-dirs", str(tmp_path / "g"), "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    da.main()
    assert json.loads(out.read_text())["games"] == {"g": {"s0": 5}}
