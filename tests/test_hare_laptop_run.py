"""The hours of 90 minutes from seconds a part."""

import json
import subprocess
import sys

from training.experiments.hare import laptop_run as lr


def test_each_part_is_charged_by_its_own_count():
    each = dict.fromkeys(lr.PARTS, 0.0) | {"overhead": 3600.0}
    assert lr.hours(each, {"tiles_a_look": 2}, film_s=0.0) == 1.0
    each = each | {"overhead": 0.0, "tiles": 1.0, "hare": 1.0, "choose": 1.0}
    assert lr.hours(each, {"tiles_a_look": 2}, film_s=0.0) == 13_500 * 4 / 3600
    halved = lr.hours(each, {"tiles_a_look": 2, "hare_share": 0.5, "passes": 2}, film_s=0.0)  # fmt: skip
    assert halved == 13_500 * 4.5 / 3600
    each = dict.fromkeys(lr.PARTS, 0.0) | {"decode": 1.0, "players": 1.0, "window": 1.0}
    assert lr.hours(each, {"tiles_a_look": 0, "windows": 100}, film_s=0.0) == (108_000 + 3375 + 100) / 3600  # fmt: skip


def test_crops_searches_and_kept_hours():
    each = dict.fromkeys(lr.PARTS, 0.0) | {"hare": 1.0, "players": 1.0}
    way = {"tiles_a_look": 0, "crops": 315, "searches": 13_500, "reread_h": 0.2}
    hours = lr.hours(each, way, film_s=0.0)
    assert abs(hours - (13_500 * 2.05 / 3600 + 0.2)) < 1e-9


def test_the_film_keeps_its_figure():
    assert lr.hours(dict.fromkeys(lr.PARTS, 0.0), {"tiles_a_look": 1}) > 1.2


def test_a_models_first_run_is_kept_apart():
    clock = lr.Clock()
    for part in ("hare", "hare", "decode"):
        clock.add(part, 0.0)
    assert clock.units["hare"] == 1 and clock.units["decode"] == 1
    assert list(clock.first) == ["hare"]


def test_the_runtime_is_chosen_before_anything_imports_onnx_runtime():
    # the choice does nothing once ONNX Runtime is imported, so it must run first
    code = """
import runpy, sys
from video_grouper.inference import runtime_select

def choose():
    print("loaded early" if "onnxruntime" in sys.modules else "in time")
    raise SystemExit(0)

runtime_select.select_onnx_runtime = choose
runpy.run_module("training.experiments.hare.laptop_run", run_name="__main__")
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)  # fmt: skip
    assert done.stdout.strip() == "in time"


def test_the_running_record_keeps_every_line(tmp_path):
    record = tmp_path / "progress.jsonl"
    lr.note(record, looks=50, **lr.memory())
    lr.note(record, looks=100, **lr.memory())
    rows = [json.loads(line) for line in record.read_text().splitlines()]
    assert [r["looks"] for r in rows] == [50, 100]
    assert rows[-1]["peak_gb"] >= rows[-1]["rss_gb"] > 0
