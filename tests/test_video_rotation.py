"""Orientation handling: PyAV ignores a video's display-rotation tag, so the crop builders must
apply it in memory. These cover the helper + the game.json fallback resolver."""

import json

import numpy as np

from training.data_prep.warped_dataset import (
    apply_display_rotation,
    resolve_video_rotation,
)


def _img():
    return np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)


def test_apply_180_flips_both_axes():
    img = _img()
    for rot in (180, -180):
        out = apply_display_rotation(img, rot)
        assert np.array_equal(out, img[::-1, ::-1]), f"rot={rot} should be a 180 flip"


def test_apply_zero_is_noop():
    img = _img()
    assert apply_display_rotation(img, 0) is img
    assert apply_display_rotation(img, None) is img
    import pytest

    from video_grouper.utils.video_rotation import RotatedVideoError

    with pytest.raises(
        RotatedVideoError
    ):  # 90/270 would swap W/H; never silently ignored
        apply_display_rotation(img, 90)


def test_resolve_explicit_nonzero_wins():
    assert resolve_video_rotation("/no/such/video.mp4", -180) == -180


def test_resolve_falls_back_to_game_json(tmp_path):
    (tmp_path / "game.json").write_text(json.dumps({"video_rotation": -180}))
    vid = tmp_path / "combined.mp4"
    vid.write_text("")
    # no explicit, and explicit 0 (falsy) both fall back to the canonical game.json value
    assert resolve_video_rotation(str(vid), None) == -180
    assert resolve_video_rotation(str(vid), 0) == -180


def test_resolve_default_zero_when_no_game_json(tmp_path):
    vid = tmp_path / "combined.mp4"
    vid.write_text("")
    assert resolve_video_rotation(str(vid), None) == 0


# --- the shared helper (video_grouper/utils/video_rotation.py) -------------------------------

import shutil  # noqa: E402
import subprocess  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import pytest  # noqa: E402

from video_grouper.utils.video_rotation import (  # noqa: E402
    RotatedVideoError,
    frame_rotation,
    probe_rotation,
    refuse_rotated,
)


def test_frame_rotation_normalizes_and_rejects_quarter_turns():
    assert frame_rotation(SimpleNamespace(rotation=0)) == 0
    assert frame_rotation(SimpleNamespace()) == 0  # no attribute: untagged
    assert frame_rotation(SimpleNamespace(rotation=-180)) == 180
    with pytest.raises(RotatedVideoError):
        frame_rotation(SimpleNamespace(rotation=90))


def test_refuse_rotated_message_is_actionable():
    refuse_rotated(SimpleNamespace(rotation=0), "a.mp4")  # untagged passes
    with pytest.raises(RotatedVideoError, match=r"a\.mp4.*Re-encode"):
        refuse_rotated(SimpleNamespace(rotation=-180), "a.mp4")


def test_inline_frames_refuse_a_tagged_stream():
    from video_grouper.inference.ball_detector import inline_frames

    frame = SimpleNamespace(rotation=-180, time=0.0, to_ndarray=lambda **k: None)
    container = SimpleNamespace(decode=lambda video=0: iter([frame]))
    with pytest.raises(RotatedVideoError):
        list(inline_frames(container, lambda i: False, 20.0))


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs the ffmpeg CLI")
def test_real_tagged_file_is_read_and_refused(tmp_path, monkeypatch):
    import av

    monkeypatch.setattr(
        av, "open", av.container.open
    )  # conftest mocks av.open for every test
    src, tagged = tmp_path / "up.mp4", tmp_path / "tag.mp4"
    run = lambda *a: subprocess.run(  # noqa: E731
        ["ffmpeg", "-v", "error", "-y", *a], check=True
    )
    run("-f", "lavfi", "-i", "testsrc=size=320x180:rate=5:duration=1", str(src))
    run("-display_rotation", "180", "-i", str(src), "-c", "copy", str(tagged))
    assert probe_rotation(src) == 0
    assert (
        probe_rotation(tagged) == 180
    )  # PyAV decodes it unrotated; the tag is the signal
    from video_grouper.inference.ball_detector import inline_frames

    with av.open(str(src)) as c:
        assert len(list(inline_frames(c, lambda i: False, 5.0))) == 5
    with av.open(str(tagged)) as c, pytest.raises(RotatedVideoError):
        list(inline_frames(c, lambda i: False, 5.0))
