"""A new game's record: counted frames, an unverified outline, and nothing overwritten."""

import json

import av
import numpy as np
import pytest

from training.cli import add_game
from training.data_prep import game_registry

NAME = "2026.07.11 - vs West Seneca (away)"
GAME = "heat__2026.07.11_vs_West_Seneca_away"
OUTLINE = [[1, 40], [8, 50], [30, 60], [50, 50], [62, 40]]
OUTLINE += [[50, 9], [40, 8], [30, 7], [20, 8], [10, 9]]


@pytest.fixture(autouse=True)
def mock_file_system():
    yield None


@pytest.fixture(autouse=True)
def mock_ffmpeg():
    yield None


def _video(path, frames, size=(64, 64)):
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=20)
        stream.width, stream.height, stream.pix_fmt = *size, "yuv420p"
        for i in range(frames):
            image = np.full((size[1], size[0], 3), i, np.uint8)
            out.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")))
        out.mux(stream.encode())


@pytest.fixture
def game(tmp_path):
    folder = tmp_path / NAME
    folder.mkdir()
    _video(folder / "RecM09_DST20260711_105644_a.mp4", 30)
    _video(folder / "RecM09_DST20260711_110144_b.mp4", 12)
    outline = tmp_path / "outline.json"
    outline.write_text(json.dumps(OUTLINE))
    registry = tmp_path / "registry.json"
    registry.write_text(json.dumps([{"game_id": "other", "path": "F:\\other"}]))
    args = ["--dir", str(folder), "--team", "heat", "--registry", str(registry)]
    return folder, registry, [*args, "--outline", str(outline)]


def test_a_new_game_is_counted_and_not_trainable(game):
    folder, registry, args = game
    before = registry.read_bytes()
    add_game.main(args)
    record = json.loads((folder / "game.json").read_text())
    assert record["game_id"] == GAME and record["total_frames"] == 42
    rows = [(s["frames"], s["global_offset"], s["fps"]) for s in record["segments"]]
    assert rows == [(30, 0, 20.0), (12, 30, 20.0)]
    assert record["trainable"] is False and record["game_state"] == []
    assert record["video_rotation"] == 0
    assert record["field_polygon"][0] == [1.0, 40.0]
    assert record["field_polygon_verified"] is False
    listed = json.loads(registry.read_text())
    assert [g["game_id"] for g in listed] == ["other", GAME]
    assert listed[1]["segments"] == sorted(p.name for p in folder.glob("*.mp4"))
    for row in (record, listed[1]):
        assert row["trainable"] is False and row["exclude"] is True
    assert "corrupt" not in record["segments"][0]
    assert registry.with_name(f"registry.json.bak_{GAME}").read_bytes() == before
    with pytest.raises(SystemExit, match="exists"):
        add_game.main(args)


@pytest.mark.parametrize("known", ["id", "path"])
def test_a_game_in_the_registry_is_refused(game, known):
    folder, registry, args = game
    line = {"game_id": GAME if known == "id" else "x", "path": str(folder)}
    registry.write_text(json.dumps([line]))
    with pytest.raises(SystemExit, match="in the registry"):
        add_game.main(args)
    assert not (folder / "game.json").exists()


def test_mixed_segments_write_nothing(game):
    folder, registry, args = game
    before = registry.read_bytes()
    _video(folder / "RecM09_DST20260711_110644_c.mp4", 5, (128, 64))
    with pytest.raises(SystemExit, match="differ"):
        add_game.main(args)
    assert not (folder / "game.json").exists() and registry.read_bytes() == before


def test_an_outline_without_ten_points_is_refused(game):
    folder, _, args = game
    (folder.parent / "outline.json").write_text(json.dumps(OUTLINE[:9]))
    with pytest.raises(SystemExit, match="ten"):
        add_game.main(args)


def test_a_folder_given_from_nearby_is_saved_in_full(game, monkeypatch):
    folder, registry, args = game
    monkeypatch.chdir(folder.parent)
    args[1] = NAME
    add_game.main(args)
    record = json.loads((folder / "game.json").read_text())
    assert record["video_dir"] == str(folder)
    assert json.loads(registry.read_text())[1]["path"] == str(folder)


def test_a_record_written_while_measuring_is_kept(game, monkeypatch):
    folder, registry, args = game
    before, measure = registry.read_bytes(), add_game.measure_segment

    def slow(path):
        (folder / "game.json").write_text("someone else's")
        return measure(path)

    monkeypatch.setattr(add_game, "measure_segment", slow)
    with pytest.raises(SystemExit, match="meanwhile"):
        add_game.main(args)
    assert (folder / "game.json").read_text() == "someone else's"
    assert registry.read_bytes() == before


def test_games_added_while_measuring_are_seen(game, monkeypatch):
    folder, registry, args = game
    measure = add_game.measure_segment

    def meanwhile(line):
        def slow(path):
            registry.write_text(json.dumps([line]))
            return measure(path)

        monkeypatch.setattr(add_game, "measure_segment", slow)

    meanwhile({"game_id": GAME, "path": "x"})
    with pytest.raises(SystemExit, match="added meanwhile"):
        add_game.main(args)
    assert not (folder / "game.json").exists()
    registry.write_text("[]")
    meanwhile({"game_id": "new", "path": "F:\\new"})
    add_game.main(args)
    assert [g["game_id"] for g in json.loads(registry.read_text())] == ["new", GAME]


def test_the_registry_is_locked_while_it_changes(game, monkeypatch):
    _, registry, args = game
    write, seen = add_game.write_json, []

    def watched(path, doc):
        seen.append(registry.with_name("registry.json.lock").exists())
        write(path, doc)

    monkeypatch.setattr(add_game, "write_json", watched)
    add_game.main(args)
    assert seen == [True]


def test_a_record_that_fails_halfway_is_removed(game, monkeypatch):
    folder, registry, args = game
    before = registry.read_bytes()

    def broken(_, out, **__):
        out.write("{")
        raise OSError("disk full")

    monkeypatch.setattr(add_game.json, "dump", broken)
    with pytest.raises(OSError, match="disk full"):
        add_game.main(args)
    assert not (folder / "game.json").exists() and registry.read_bytes() == before


def test_a_rebuild_keeps_an_excluded_game_excluded(tmp_path, monkeypatch):
    path = tmp_path / "registry.json"
    monkeypatch.setattr(game_registry, "REGISTRY_PATH", path)
    held = {"game_id": GAME, "exclude": True, "trainable": False}
    path.write_text(json.dumps([held | {"exclude_reason": "kept"}]))
    fresh = {"exclude": False, "trainable": True, "exclude_reason": None}
    game_registry.save_registry([{"game_id": g, **fresh} for g in (GAME, "other")])
    first, second = json.loads(path.read_text())
    assert first == held | {"exclude_reason": "kept"}
    assert second == {"game_id": "other", **fresh}


def test_the_files_own_rotation_tag_is_used(game, monkeypatch):
    folder, _, args = game
    monkeypatch.setattr(add_game, "frame_rotation", lambda _: 180)
    add_game.main(args)
    record = json.loads((folder / "game.json").read_text())
    assert record["video_rotation"] == -180 and record["orientation"] == "upside_down"


def test_an_outline_outside_the_picture_is_refused(game):
    folder, _, args = game
    (folder.parent / "outline.json").write_text(json.dumps([*OUTLINE[:9], [99, 9]]))
    with pytest.raises(SystemExit, match="leaves the picture"):
        add_game.main(args)


def test_a_registry_that_cannot_be_written_leaves_no_half_game(game, monkeypatch):
    folder, registry, args = game
    before = registry.read_bytes()

    def fail(*_):
        raise PermissionError("in use")

    monkeypatch.setattr(add_game, "write_json", fail)
    with pytest.raises(PermissionError):
        add_game.main(args)
    assert not (folder / "game.json").exists() and registry.read_bytes() == before


def test_rotation_can_be_given_but_not_against_the_file(game, monkeypatch):
    folder, _, args = game
    add_game.main([*args, "--rotation", "-180"])
    assert json.loads((folder / "game.json").read_text())["video_rotation"] == -180
    row = {"seg": "a", "frames": 5, "w": 64, "h": 64, "fps": 20.0, "rotation": -180}
    monkeypatch.setattr(add_game, "measure_segment", lambda _: dict(row))
    with pytest.raises(SystemExit, match="contradicts"):
        add_game.build_record(folder, "heat", None, 0)


def test_a_folder_name_without_a_date_is_refused(tmp_path, game):
    _, _, args = game
    other = tmp_path / "Some Game"
    other.mkdir()
    args[1] = str(other)
    with pytest.raises(SystemExit, match="naming rule"):
        add_game.main(args)


def test_a_folder_without_segments_is_refused(tmp_path, game):
    _, _, args = game
    other = tmp_path / "2026.07.12 - vs Another (away)"
    other.mkdir()
    _video(other / "combined.mp4", 5)
    args[1] = str(other)
    with pytest.raises(SystemExit, match="segments"):
        add_game.main(args)


def test_the_camera_settings_kept_with_the_recordings_go_in(game):
    folder, _, args = game
    one, two = sorted(p.name for p in folder.glob("*.mp4"))
    settings = {"version": 1, "source": "read_when_fetched", "blocks": {"Enc": {}}}
    files = {
        rf"D:\games\{NAME}\{one}": {"metadata": {"camera_settings": settings}},
        f"/games/{two}": {"metadata": {"camera_settings": dict(settings)}},
        "/games/other.mp4": {"metadata": None},
    }
    (folder / "state.json").write_text(json.dumps({"files": files}))
    add_game.main(args)
    record = json.loads((folder / "game.json").read_text())
    stems = [one.removesuffix(".mp4"), two.removesuffix(".mp4")]
    assert record["camera_settings"] == [{"segments": stems, **settings}]
