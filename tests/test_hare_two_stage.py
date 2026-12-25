"""Detector B on some tiles, counted from saved finds: its own check, and that the path chooser reads the files."""

import csv
import json

from training.experiments.hare import clip_path, two_stage_finds


def test_the_programs_own_check_holds():
    two_stage_finds.selftest()


def test_the_path_chooser_reads_the_finds_of_every_way(tmp_path):
    ball, other = [3000.0, 600.0, 0.6, 8.0], [6000.0, 1200.0, 0.9, 8.0]
    looks = {str(t): [ball, other] for t in (0, 8, 16)}
    hare = {t: [[3001.0, 601.0, 0.5, 8.0]] for t in looks}
    for name, frames in (("b", looks), ("hare", hare)):
        (tmp_path / f"{name}.json").write_text(json.dumps({"frames": frames}))
    outline = [[100, 400], [7300, 400], [7400, 1500], [50, 1500]]
    (tmp_path / "field.json").write_text(json.dumps({"polygon": outline}))
    args = ["--b", tmp_path / "b.json", "--hare", tmp_path / "hare.json"]
    args += ["--field", tmp_path / "field.json", "--top", 1, "--out", tmp_path / "out"]
    two_stage_finds.main([str(v) for v in args])
    finds, _ = clip_path.read_rows(tmp_path / "out" / "b-hare1.json")
    assert finds == {t: [ball] for t in (0, 8, 16)}
    with (tmp_path / "out" / "tiles.csv").open() as f:
        tiles = {r["way"]: float(r["tiles_mean"]) for r in csv.DictReader(f)}
    assert tiles["b-hare1"] == 1
    assert tiles["b"] == 45
