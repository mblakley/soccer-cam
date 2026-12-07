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


# --- canonical game.json rotation vs the file tag (DECISIONS 2026-12-06) ---------------------

from video_grouper.utils.video_rotation import (  # noqa: E402
    effective_rotation,
    game_json_rotation,
)


def test_effective_rotation_canonical_decides_exactly_once():
    tagged = SimpleNamespace(rotation=-180)
    untagged = SimpleNamespace(rotation=0)
    assert effective_rotation(tagged, -180) == 180  # tag game: once, not 360
    assert effective_rotation(untagged, -180) == 180  # untagged upside-down game
    assert (
        effective_rotation(untagged, 0) == 0
    )  # baked/upright game, even if needs_flip
    assert effective_rotation(tagged, None) == 180  # no game.json: the file's tag
    assert effective_rotation(untagged, None) == 0
    with pytest.raises(RotatedVideoError):  # tag says rotate, game.json says upright
        effective_rotation(tagged, 0)


def test_game_json_rotation_reads_beside_the_file(tmp_path):
    vid = tmp_path / "seg.mp4"
    assert game_json_rotation(vid) is None
    (tmp_path / "game.json").write_text(json.dumps({"video_rotation": -180}))
    assert game_json_rotation(vid) == 180
    assert game_json_rotation(tmp_path) == 180
    (tmp_path / "game.json").write_text(json.dumps({"other": 1}))
    assert game_json_rotation(vid) is None


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs the ffmpeg CLI")
@pytest.mark.parametrize(
    "tagged,game_rot,expect_rotated",
    [
        (
            False,
            -180,
            True,
        ),  # untagged upside-down game (raw segments, video_rotation=-180)
        (True, -180, True),  # tag-method game: rotated once, not twice
        (False, 0, False),  # baked/upright game: nothing
        (True, None, True),  # no game.json: the file's tag
        (False, None, False),
    ],
)
def test_extract_frames_applies_rotation_once(
    tmp_path, monkeypatch, tagged, game_rot, expect_rotated
):
    import av
    import cv2

    from training.data_prep.extract_frames import extract_frames
    from training.data_prep.warped_dataset import resolve_video_rotation  # noqa: F401

    monkeypatch.setattr(av, "open", av.container.open)  # conftest mocks av.open
    base = tmp_path / "base.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
         "testsrc=size=320x180:rate=5:duration=1", "-c:v", "libx264", "-pix_fmt", "yuv420p",
         str(base)],
        check=True,
    )  # fmt: skip
    seg = tmp_path / "game" / "seg.mp4"
    seg.parent.mkdir()
    if tagged:
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-display_rotation", "180", "-i", str(base),
             "-c", "copy", str(seg)],
            check=True,
        )  # fmt: skip
    else:
        shutil.copy(base, seg)
    if game_rot is not None:
        (seg.parent / "game.json").write_text(json.dumps({"video_rotation": game_rot}))
    cap = cv2.VideoCapture(str(base))
    ok, stored = cap.read()
    assert ok
    out_dir = tmp_path / "out"
    n = extract_frames(
        seg, out_dir, frame_interval=1, video_rotation=game_json_rotation(seg)
    )
    assert n >= 1
    got = cv2.imread(str(sorted(out_dir.rglob("*.jpg"))[0]))
    want = stored[::-1, ::-1] if expect_rotated else stored
    other = stored if expect_rotated else stored[::-1, ::-1]
    err = lambda a, b: float(abs(a.astype(float) - b.astype(float)).mean())  # noqa: E731
    assert err(got, want) < err(got, other)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs the ffmpeg CLI")
@pytest.mark.parametrize(
    "tagged,game_rot,expect_rotated",
    [
        (False, -180, True),  # untagged upside-down game: tiles must come out upright
        (
            True,
            -180,
            True,
        ),  # tag-method game: rotated once (cv2 applies the tag), not twice
        (False, 0, False),  # upright game (registry needs_flip=True is ignored)
        (True, None, True),  # no game.json: the file's tag
    ],
)
def test_tile_task_applies_rotation_once(tmp_path, tagged, game_rot, expect_rotated):
    from unittest.mock import MagicMock

    import cv2
    import numpy as np

    from training.tasks.tile import _tile_segment_to_pack

    base = tmp_path / "base.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
         "testsrc=size=320x180:rate=5:duration=1", "-c:v", "libx264", "-pix_fmt", "yuv420p",
         str(base)],
        check=True,
    )  # fmt: skip
    seg = tmp_path / "seg.mp4"
    if tagged:
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-display_rotation", "180", "-i", str(base),
             "-c", "copy", str(seg)],
            check=True,
        )  # fmt: skip
    else:
        shutil.copy(base, seg)
    stored = cv2.VideoCapture(str(base)).read()[1]
    pack = tmp_path / "seg.pack"
    _tile_segment_to_pack(
        video_path=seg,
        segment="seg",
        pack_path=pack,
        manifest=MagicMock(),
        frame_interval=1,
        tile_cols=2,
        tile_rows=1,
        tile_size=64,
        video_rotation=game_rot,
        encode_threads=1,
        read_ahead=2,
        batch_frames=1,
    )
    first = pack.read_bytes().split(b"\xff\xd8\xff")[1]
    tile = cv2.imdecode(np.frombuffer(b"\xff\xd8\xff" + first, np.uint8), 1)
    h, w = stored.shape[:2]
    up = stored[::-1, ::-1]
    # the first tile sits at row 0, col 0 of whichever frame orientation was tiled
    want = (up if expect_rotated else stored)[:64, :64]
    other = (stored if expect_rotated else up)[:64, :64]
    err = lambda a, b: float(abs(a.astype(float) - b.astype(float)).mean())  # noqa: E731
    assert tile.shape[:2] == (64, 64) and (h, w) == (180, 320)
    assert err(tile, want) < err(tile, other)
