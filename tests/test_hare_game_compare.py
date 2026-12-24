"""The rules of the whole-game table, and the reference detector read like any other finder."""

import json

import pytest

from training.experiments.hare import clip_path, game_compare

SIZE = (7680, 2160)  # 1 degree is about 43 px
SEGMENT = {"frames": 100, "fps": 20.0, "w": 7680, "h": 2160}


def write(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc))


def test_positions_are_counted_by_how_far_off_they_are():
    marks = dict.fromkeys(range(5), [3840, 1000])
    at = {0: (3850, 1000), 1: (3950, 1000), 2: (4140, 1000), 3: (6000, 1000)}
    got = game_compare.count(at, marks, SIZE)
    assert got == {"marks": 5, "none": 1, "rough": 2, "gross": 1, "close": 1}


def test_the_better_count_of_the_reference_has_to_be_reached():
    def row(rough, gross=0):
        return {"marks": 100, "rough": rough, "gross": gross}

    counts = {"hare": row(80, 5), "b": row(85, 5), "reference": row(70)}
    counts["reference_best_find"] = row(81)
    got = game_compare.verdicts(counts, 90)
    assert got["detector_b"]["pass"] and got["picture"]["pass"]
    assert got["reference"] == {"needed": 81, "got": 80, "pass": False}
    counts["hare"]["gross"] = 6
    got = game_compare.verdicts(counts, 89)
    assert not got["detector_b"]["pass"] and not got["picture"]["pass"]


def game(folder, rotation=0):
    segments = [
        {"seg": s, "global_offset": 100 * i} | SEGMENT for i, s in enumerate("ab")
    ]
    write(folder / "game.json", {"segments": segments, "video_rotation": rotation})
    rows = [
        {"seg": "a", "f": 8, "x": 1.0, "y": 2.0, "conf": 0.1},
        {"seg": "a", "f": 8, "x": 3.0, "y": 4.0, "conf": 0.4},
        {"seg": "b", "f": 5, "x": 5.0, "y": 6.0, "conf": 0.2},
    ]
    path = folder / "finds.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_the_reference_is_read_on_the_games_frame_count(tmp_path, mock_file_system):
    path = game(tmp_path)
    got = clip_path.reference_finds(path, tmp_path, [8, 104, 40])
    # best first; a look may lie up to two frames beside the asked one
    assert got == {
        8: [[3.0, 4.0, 0.4], [1.0, 2.0, 0.1]],
        40: [],
        104: [[5.0, 6.0, 0.2]],
    }
    with pytest.raises(SystemExit, match="no find at"):
        clip_path.reference_finds(path, tmp_path, [40, 48, 104])
    game(tmp_path, -180)
    with pytest.raises(SystemExit, match="rotated"):
        clip_path.reference_finds(path, tmp_path, [8])


def test_the_table_is_written_from_the_finished_paths(tmp_path, mock_file_system):
    path = game(tmp_path)
    marks = [
        {"frame": 8, "state": "ball", "source_xy": [3.0, 4.0]},
        {"frame": 50, "state": "not_visible", "source_xy": None},
    ]
    receipt = {"frame_count": 200, "source_seconds": 10.0}
    receipt |= {"source_width": SIZE[0], "source_height": SIZE[1]}
    for finder in game_compare.FINDERS:
        out = tmp_path / "out" / finder
        write(out / "marks.json", {"samples": marks})
        write(out / "cpu-receipt.json", receipt)
        seen = [{"frame": t, "xy": [3.0, 4.0], "used": True} for t in (0, 16)]
        write(out / "sightings.json", seen)
    write(
        tmp_path / "view.json",
        {"paths": [{"work": "hare", "marks": 1, "in_picture": 1}]},
    )
    args = ["--game-dir", tmp_path, "--out-dirs", tmp_path / "out", "--reference", path]
    args += ["--view", tmp_path / "view.json", "--out", tmp_path / "c.json"]
    game_compare.main([str(v) for v in args])
    got = json.loads((tmp_path / "c.json").read_text())
    assert (
        got["counts"]["hare"]["close"]
        == got["counts"]["reference_best_find"]["close"]
        == 1
    )
    assert all(r["pass"] for r in got["rules"].values())
