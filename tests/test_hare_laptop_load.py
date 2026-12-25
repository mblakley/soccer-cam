"""The timing of the hare, Detector B's tiles and the film together: sums, and that nothing is left running."""

import argparse
import json
import sys

import pytest

from training.experiments.hare import laptop_load as ll


@pytest.fixture(autouse=True)
def mock_file_system():
    """Real files instead of the shared mock."""


def test_hours_count_looks_and_for_the_film_frames():
    assert ll.hours("hare", 100, 120) == pytest.approx(13500 * 1.2 / 3600)
    assert ll.hours("film", 1000, 100) == pytest.approx(3.0)
    assert ll.hours("b6", 0, 120) is None


def test_tiles_lie_inside_the_picture_and_differ():
    field = [[10, 300], [7600, 300], [7600, 2100], [10, 2100]]
    tiles = ll.tile_corners(field, (7680, 2160), 12)
    assert len(set(tiles)) == 12
    assert all(0 <= x <= 7680 - 512 and 0 <= y <= 2160 - 512 for x, y in tiles)


FAKE = """
import json, sys, time, pathlib
folder, part = pathlib.Path(sys.argv[sys.argv.index("--stage") + 1]), sys.argv[-1]
if part == "b12": sys.exit("no graphics chip")
(folder / (part + ".ready")).touch()
while not (folder / "go").exists(): time.sleep(0.01)
(folder / (part + ".json")).write_text(json.dumps({"done": 10, "seconds": 5.0}))
"""


def test_parts_start_together_and_a_failing_one_ends_the_run(tmp_path):
    pytest.importorskip("psutil")
    a = argparse.Namespace(stage=tmp_path, least_gb=0, stop_gb=0, seconds=1)
    command = [sys.executable, "-c", FAKE]
    good = ll.one_run(a, ("hare", "film"), command)
    assert good["parts"]["hare"]["seconds_each"] == 0.5
    assert good["parts"]["film"]["hours_for_90_minutes"] == pytest.approx(15)
    bad = ll.one_run(a, ("hare", "b12"), command)
    assert bad["failed"] == "a part failed"
    assert "no graphics chip" in bad["logs"]["b12"] and not bad["low_memory"]


def test_too_little_memory_during_a_run_ends_it(tmp_path):
    pytest.importorskip("psutil")
    a = argparse.Namespace(stage=tmp_path, least_gb=0, stop_gb=1e6, seconds=1)
    out = ll.one_run(a, ("hare",), [sys.executable, "-c", FAKE])
    assert out["low_memory"] and "GB of memory were free" in out["failed"]


def test_too_little_free_memory_is_refused_after_a_wait(tmp_path, monkeypatch):
    pytest.importorskip("psutil")
    monkeypatch.setattr(ll, "MEMORY_S", 0)
    a = argparse.Namespace(stage=tmp_path, least_gb=1e6, stop_gb=0, seconds=1)
    with pytest.raises(SystemExit, match="GB of memory"):
        ll.one_run(a, ("hare",), [])


def test_every_result_is_on_disk_before_the_next_run(tmp_path, monkeypatch):
    out, seen = tmp_path / "out.json", []

    def run(a, parts, command):
        seen.append(len(json.loads(out.read_bytes())["runs"]))
        if len(seen) == 3:
            raise SystemExit("refused: only 1.0 GB of memory are free")
        return {"together": list(parts)}

    monkeypatch.setattr(ll, "one_run", run)
    monkeypatch.setattr(ll, "PAUSE_S", 0)
    args = [f"--{n}={tmp_path / n}" for n in ("clip", "field", "hare", "detector-b")]
    with pytest.raises(SystemExit, match="GB of memory"):
        ll.main([*args, f"--stage={tmp_path / 'stage'}", f"--out={out}"])
    assert seen == [0, 1, 2]
    assert len(json.loads(out.read_bytes())["runs"]) == 2
