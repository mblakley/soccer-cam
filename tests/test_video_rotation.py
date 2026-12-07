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
import sys  # noqa: E402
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


class _FakeCap:
    """cv2 capture stand-in: reports ``meta`` as the tag; applies it only if ``honors_auto``."""

    def __init__(self, meta, honors_auto):
        import cv2

        self._cv2, self.meta, self.honors_auto, self.auto = cv2, meta, honors_auto, 0

    def set(self, prop, value):
        if prop == self._cv2.CAP_PROP_ORIENTATION_AUTO and self.honors_auto:
            self.auto = value
        return self.honors_auto

    def get(self, prop):
        if prop == self._cv2.CAP_PROP_ORIENTATION_AUTO:
            return self.auto
        if prop == self._cv2.CAP_PROP_ORIENTATION_META:
            return self.meta
        return 0


@pytest.mark.parametrize(
    "meta,honors_auto,canonical,expect",
    [
        (180, True, 180, 0),  # cv2 applied the tag: nothing left
        (180, False, 180, 180),  # auto OFF: cv2 reports the tag but did not apply it
        (180, False, None, 180),  # auto off, tag decides
        (180, True, None, 0),
        (0, True, 180, 180),  # untagged upside-down game
        (0, False, 180, 180),
        (0, True, 0, 0),
        (0, False, None, 0),
    ],
)
def test_cv2_extra_rotation_checks_that_auto_orientation_is_on(
    meta, honors_auto, canonical, expect
):
    from video_grouper.utils.video_rotation import cv2_extra_rotation

    assert cv2_extra_rotation(_FakeCap(meta, honors_auto), canonical) == expect


def test_cv2_extra_rotation_tag_conflicting_with_game_json_raises():
    from video_grouper.utils.video_rotation import (
        RotatedVideoError,
        cv2_extra_rotation,
    )

    with pytest.raises(RotatedVideoError):
        cv2_extra_rotation(_FakeCap(180, True), 0)


def test_resolve_canonical_rotation_game_json_wins_and_conflict_raises(tmp_path):
    from video_grouper.utils.video_rotation import (
        RotatedVideoError,
        resolve_canonical_rotation,
    )

    assert resolve_canonical_rotation(tmp_path, None) is None
    assert resolve_canonical_rotation(tmp_path, -180) == 180  # unreachable game.json
    (tmp_path / "game.json").write_text(json.dumps({"video_rotation": -180}))
    assert resolve_canonical_rotation(tmp_path, None) == 180
    assert resolve_canonical_rotation(tmp_path, 180) == 180
    with pytest.raises(RotatedVideoError):
        resolve_canonical_rotation(tmp_path, 0)  # payload disagrees, even with 0


def test_require_unrotated_game_refuses_rotated_and_unreadable(tmp_path):
    from video_grouper.utils.video_rotation import (
        RotatedVideoError,
        require_unrotated_game,
    )

    with pytest.raises(RotatedVideoError, match="tasks/tile.py"):
        require_unrotated_game(tmp_path, "tool")  # no game.json
    (tmp_path / "game.json").write_text("{not json")
    with pytest.raises(RotatedVideoError):
        require_unrotated_game(tmp_path, "tool")
    (tmp_path / "game.json").write_text(json.dumps({"video_rotation": -180}))
    with pytest.raises(RotatedVideoError, match="tasks/tile.py"):
        require_unrotated_game(tmp_path, "tool")
    (tmp_path / "game.json").write_text(json.dumps({"video_rotation": 0}))
    require_unrotated_game(tmp_path, "tool")
    require_unrotated_game(tmp_path / "seg.mp4", "tool")


def test_retired_tilers_refuse_rotated_games(tmp_path):
    from training.data_prep.mass_tile import tile_game
    from video_grouper.utils.video_rotation import RotatedVideoError

    (tmp_path / "game.json").write_text(json.dumps({"video_rotation": -180}))
    game = {"game_id": "g", "path": str(tmp_path)}
    with pytest.raises(RotatedVideoError, match="mass_tile.py"):
        tile_game(game, [tmp_path / "seg.mp4"], tmp_path / "tiles")


def test_check_pack_rotation():
    from video_grouper.utils.video_rotation import (
        RotatedVideoError,
        check_pack_rotation,
    )

    check_pack_rotation(None, 0, "g")  # old pack, upright game
    check_pack_rotation(None, None, "g")
    check_pack_rotation(180, -180, "g")
    check_pack_rotation(0, 0, "g")
    with pytest.raises(RotatedVideoError):
        check_pack_rotation(None, 180, "g")  # tiled before rotation was recorded
    with pytest.raises(RotatedVideoError):
        check_pack_rotation(0, 180, "g")
    with pytest.raises(RotatedVideoError):
        check_pack_rotation(180, 0, "g")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs the ffmpeg CLI")
def test_extract_frames_lets_a_rotation_conflict_propagate(tmp_path, monkeypatch):
    import av

    from training.data_prep.extract_frames import extract_frames
    from video_grouper.utils.video_rotation import RotatedVideoError

    monkeypatch.setattr(av, "open", av.container.open)  # conftest mocks av.open
    base = tmp_path / "base.mp4"
    seg = tmp_path / "seg.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
         "testsrc=size=320x180:rate=5:duration=1", "-c:v", "libx264", "-pix_fmt", "yuv420p",
         str(base)],
        check=True,
    )  # fmt: skip
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-display_rotation", "180", "-i", str(base),
         "-c", "copy", str(seg)],
        check=True,
    )  # fmt: skip
    with pytest.raises(RotatedVideoError):  # tag says 180, game.json says upright
        extract_frames(seg, tmp_path / "out", frame_interval=1, video_rotation=0)


class _Meta:
    def __init__(self, recorded):
        self.recorded = recorded

    def get_metadata(self, key):
        assert key == "tile_rotation"
        return self.recorded


@pytest.mark.parametrize(
    "recorded,game_json,ok",
    [
        (None, None, False),  # unreachable game.json, nothing recorded: refuse
        (None, {"video_rotation": 180}, False),
        (None, {"other": 1}, False),  # readable but rotation not confirmed 0
        (None, {"video_rotation": 0}, True),
        ("180", None, True),  # recorded rotation trusted when game.json is unreachable
        ("180", {"video_rotation": -180}, True),
        ("0", {"video_rotation": -180}, False),
    ],
)
def test_training_tile_rotation_rule(tmp_path, monkeypatch, recorded, game_json, ok):
    import training.tasks.io as io_mod
    from training.tasks.train import _check_tiles_rotation

    vdir = None
    if game_json is not None:
        vdir = tmp_path / "vid"
        vdir.mkdir()
        (vdir / "game.json").write_text(json.dumps(game_json))
    monkeypatch.setattr(
        io_mod,
        "TaskIO",
        lambda *a, **k: SimpleNamespace(video_path=lambda: vdir),
    )
    if ok:
        _check_tiles_rotation(_Meta(recorded), "g", tmp_path, "")
    else:
        with pytest.raises(RotatedVideoError):
            _check_tiles_rotation(_Meta(recorded), "g", tmp_path, "")


def test_retile_never_reads_an_old_cached_pack(tmp_path, monkeypatch):
    import training.tasks.io as io_mod
    from training.data_prep.game_manifest import GameManifest
    from training.tasks.tile import pack_name
    from training.tasks.train import _build_split

    assert pack_name("seg", 180) != pack_name("seg", None)  # new name per rotation
    server = tmp_path / "server"
    game = server / "g"
    (game / "tile_packs").mkdir(parents=True)
    new = pack_name("seg", 180)
    (game / "tile_packs" / new).write_bytes(b"NEWJPEG")
    with GameManifest(game) as m:
        m.conn.execute("INSERT INTO segments (segment) VALUES ('seg')")
        m.insert_tiles([("seg", 0, 0, 0)])
        m.update_pack_info("seg", 0, 0, 0, str(game / "tile_packs" / new), 0, 7)
        m.upsert_label("seg_frame_000000_r0_c0", 0, 0.5, 0.5, 0.1, 0.1)
        m.set_metadata("tile_rotation", "180")
        m.conn.commit()
    work = tmp_path / "work"
    stale = work / "g" / "tile_packs" / "seg.pack"  # cached by a pre-retile job
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"OLDJPEG")
    vdir = tmp_path / "vid"
    vdir.mkdir()
    (vdir / "game.json").write_text(json.dumps({"video_rotation": -180}))
    monkeypatch.setattr(
        io_mod, "TaskIO", lambda *a, **k: SimpleNamespace(video_path=lambda: vdir)
    )
    images, labels = tmp_path / "images", tmp_path / "labels"
    n = _build_split(
        game_ids=["g"],
        server_games_dir=server,
        images_dir=images,
        labels_dir=labels,
        local_work_dir=work,
    )
    assert n == 1
    assert (images / "g" / "seg_frame_000000_r0_c0.jpg").read_bytes() == b"NEWJPEG"


def test_missing_pack_refuses_the_split_and_leaves_nothing(tmp_path, monkeypatch):
    import training.tasks.io as io_mod
    from training.data_prep.game_manifest import GameManifest
    from training.tasks.tile import pack_name
    from training.tasks.train import _build_split

    server = tmp_path / "server"
    game = server / "g"
    (game / "tile_packs").mkdir(parents=True)
    name = pack_name("seg", 180)  # the rebuilt pack was never staged anywhere reachable
    with GameManifest(game) as m:
        m.conn.execute("INSERT INTO segments (segment) VALUES ('seg')")
        m.insert_tiles([("seg", 0, 0, 0)])
        m.update_pack_info("seg", 0, 0, 0, str(tmp_path / "gone" / name), 0, 7)
        m.upsert_label("seg_frame_000000_r0_c0", 0, 0.5, 0.5, 0.1, 0.1)
        m.set_metadata("tile_rotation", "180")
        m.conn.commit()
    vdir = tmp_path / "vid"
    vdir.mkdir()
    (vdir / "game.json").write_text(json.dumps({"video_rotation": -180}))
    monkeypatch.setattr(
        io_mod, "TaskIO", lambda *a, **k: SimpleNamespace(video_path=lambda: vdir)
    )

    def _nowhere(_pack_file):  # the archive lookup (its module needs ultralytics)
        raise FileNotFoundError(_pack_file)

    monkeypatch.setitem(
        sys.modules,
        "training.data_prep.manifest_dataset",
        SimpleNamespace(_resolve_pack_path=_nowhere),
    )
    images, labels = tmp_path / "images", tmp_path / "labels"
    stale = images / "g" / "stale.jpg"  # left by an earlier attempt
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"OLD")
    with pytest.raises(FileNotFoundError, match="seg.r180.pack"):
        _build_split(
            game_ids=["g"],
            server_games_dir=server,
            images_dir=images,
            labels_dir=labels,
            local_work_dir=tmp_path / "work",
        )
    assert not (images / "g").exists() and not (labels / "g").exists()

    # A labeled tile with no pack_file recorded at all is refused the same way.
    with GameManifest(game) as m:
        m.conn.execute("UPDATE tiles SET pack_file = NULL")
        m.conn.commit()
    with pytest.raises(ValueError, match=r"g.*seg_frame_000000_r0_c0.*no pack_file"):
        _build_split(
            game_ids=["g"],
            server_games_dir=server,
            images_dir=images,
            labels_dir=labels,
            local_work_dir=tmp_path / "work2",
        )
    assert not (images / "g").exists() and not (labels / "g").exists()


def _export_game(tmp_path, monkeypatch, *, source=None, pack_bytes=b"JPEGDATA"):
    """One game 'g' with one labeled tile whose pack is on the server share."""
    import training.tasks.io as io_mod
    from training.data_prep.game_manifest import GameManifest
    from training.tasks.tile import pack_name

    server = tmp_path / "server"
    game = server / "g"
    (game / "tile_packs").mkdir(parents=True)
    name = pack_name("seg", 180)
    (game / "tile_packs" / name).write_bytes(pack_bytes)
    with GameManifest(game) as m:
        m.conn.execute("INSERT INTO segments (segment) VALUES ('seg')")
        m.insert_tiles([("seg", 0, 0, 0)])
        m.update_pack_info(
            "seg", 0, 0, 0, str(game / "tile_packs" / name), 0, len(pack_bytes)
        )
        m.upsert_label("seg_frame_000000_r0_c0", 0, 0.5, 0.5, 0.1, 0.1, source=source)
        m.set_metadata("tile_rotation", "180")
        m.conn.commit()
    vdir = tmp_path / "vid"
    vdir.mkdir()
    (vdir / "game.json").write_text(json.dumps({"video_rotation": -180}))
    monkeypatch.setattr(
        io_mod, "TaskIO", lambda *a, **k: SimpleNamespace(video_path=lambda: vdir)
    )
    return {
        "game_ids": ["g"],
        "server_games_dir": server,
        "images_dir": tmp_path / "images",
        "labels_dir": tmp_path / "labels",
        "local_work_dir": tmp_path / "work",
    }


def test_undeletable_old_export_fails_the_split(tmp_path, monkeypatch):
    import shutil

    from training.tasks.train import _build_split

    kw = _export_game(tmp_path, monkeypatch)
    stale = kw["images_dir"] / "g" / "old_upside_down.jpg"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"OLD")
    real = shutil.rmtree

    def _locked(path, ignore_errors=False, **k):
        if ignore_errors:  # best-effort cleanup after a failure
            return None
        raise PermissionError(f"locked: {path}")

    monkeypatch.setattr(shutil, "rmtree", _locked)
    with pytest.raises(PermissionError, match="locked"):
        _build_split(**kw)
    monkeypatch.setattr(shutil, "rmtree", real)
    assert stale.exists()  # never silently trained on: the task failed instead


def test_game_without_manifest_does_not_keep_its_old_export(tmp_path, monkeypatch):
    from training.tasks.train import _build_split

    kw = _export_game(tmp_path, monkeypatch)
    (kw["server_games_dir"] / "g" / "manifest.db").unlink()
    stale = kw["images_dir"] / "g" / "old.jpg"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"OLD")
    old_label = kw["labels_dir"] / "g" / "old.txt"
    old_label.parent.mkdir(parents=True)
    old_label.write_text("0 0.5 0.5 0.1 0.1")
    assert _build_split(**kw) == 0
    assert not (kw["images_dir"] / "g").exists()
    assert not (kw["labels_dir"] / "g").exists()


def test_oversample_label_copy_failure_raises(tmp_path, monkeypatch):
    import shutil

    from training.tasks.train import _build_split

    kw = _export_game(tmp_path, monkeypatch, source="human_gap_review")  # 3x oversample
    real = shutil.copy2

    def _flaky(src, dst, **k):
        if "_dup" in str(dst):
            raise PermissionError("label copy denied")
        return real(src, dst, **k)

    monkeypatch.setattr(shutil, "copy2", _flaky)
    with pytest.raises(PermissionError, match="label copy denied"):
        _build_split(**kw)
    assert not (kw["images_dir"] / "g").exists()  # no unlabeled duplicate left behind


def test_unreadable_source_pack_at_staging_is_a_named_runtime_error(
    tmp_path, monkeypatch
):
    import shutil

    from training.tasks.train import _build_split

    kw = _export_game(tmp_path, monkeypatch)
    real = shutil.copy2

    def _denied(src, dst, **k):
        if str(dst).endswith(".pack"):
            raise PermissionError("pack denied")
        return real(src, dst, **k)

    monkeypatch.setattr(shutil, "copy2", _denied)
    with pytest.raises(RuntimeError, match=r"seg\.r180\.pack.*unreadable.*pack denied"):
        _build_split(**kw)
    assert not (kw["images_dir"] / "g").exists()


def _fake_av(monkeypatch, rotation):
    class _Container:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def decode(self, video=0):
            yield SimpleNamespace(rotation=rotation)

    monkeypatch.setitem(
        sys.modules, "av", SimpleNamespace(open=lambda _p: _Container())
    )


def _bseg_run():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "training/worker/fop/bseg_run.py"
    spec = importlib.util.spec_from_file_location("bseg_run_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("rotation", [180, -180, 90])
def test_bseg_run_refuses_a_tagged_stream_through_the_product_rule(
    monkeypatch, capsys, rotation
):
    _fake_av(monkeypatch, rotation)
    mod = _bseg_run()
    with pytest.raises(SystemExit) as e:
        mod.stream_rotation("seg.mp4", refuse=True)
    assert e.value.code == 3  # the queue contract's fail() exit code
    assert "FAIL:" in capsys.readouterr().out
    assert (
        mod.stream_rotation("seg.mp4") == rotation
    )  # recorded as before when not refusing


def test_bseg_run_accepts_an_untagged_stream(monkeypatch):
    _fake_av(monkeypatch, 0)
    assert _bseg_run().stream_rotation("seg.mp4", refuse=True) == 0
