"""Crops searched many at a time find what they find one by one."""

import json

import cv2
import numpy as np
import pytest

from training.experiments.hare import look_speed
from training.experiments.hare.follow import HareModel


@pytest.fixture(autouse=True)
def mock_file_system():
    """These tests need the real file system."""


class Brightness:
    """Stands in for the model: the heat is how bright each 4 x 4 cell of the middle frame is."""

    def __init__(self):
        self.sizes = []

    def run(self, _names, feed):
        x = feed["crops"]
        self.sizes.append(len(x))
        heat = [
            cv2.resize(c[0] / 4 + 0.5, None, fx=0.25, fy=0.25, interpolation=3)
            for c in x
        ]
        return np.stack(heat)[:, None], np.zeros((len(x), 2, 64, 64), np.float32)


@pytest.fixture
def model(tmp_path):
    spec = {"offsets": [-2, 0, 2], "crop": 256, "diff": True, "colour_all": False, "pos": False}  # fmt: skip
    (tmp_path / "manifest.json").write_text(json.dumps({"input": spec}))
    m = HareModel(tmp_path, Brightness(), 5)
    rng = np.random.default_rng(1)
    for t in (0, 2, 4):
        m.add(t, rng.integers(0, 256, (400, 900, 3), dtype=np.uint8))
    return m


CENTRES = [(x, y) for y in (128, 272) for x in (10, 300, 480, 700, 890)]


@pytest.mark.parametrize("batch", [1, 4, 10, 32])
def test_many_crops_at_once_give_the_peaks_of_one_by_one(model, batch):
    one = []
    for c in CENTRES:
        model(2, c)
        one += model.last_candidate_peaks
    model.session.sizes.clear()
    got = model.many(2, CENTRES, batch)
    assert np.allclose(got, one, atol=1e-4) and len(one) > 100
    assert set(model.session.sizes) == {batch}  # the last one is filled up
    assert set(model.last_seconds) == {"input", "model", "answer"}


def test_crops_sized_to_the_ball_give_the_same_peaks_in_batches(model):
    model.spec["ball_px"] = 10.0
    sized = [(x, y, side) for (x, y), side in zip(CENTRES, (256, 300, 384, 256, 320) * 2, strict=True)]  # fmt: skip
    one = []
    for x, y, side in sized:
        model(2, (x, y), side)
        one += model.last_candidate_peaks
    assert np.allclose(model.many(2, sized, 4), one, atol=1e-3) and len(one) > 100
    with pytest.raises(ValueError, match="sized to the ball"):
        model.many(2, CENTRES, 4)


def test_no_batches_where_a_frame_is_missing_or_the_input_differs(model):
    assert model.many(4, CENTRES, 4) is None
    model.spec["extra"] = ["tophat"]
    with pytest.raises(ValueError, match="not made for batches"):
        model.many(2, CENTRES, 4)


def test_the_place_in_the_panorama_goes_into_batches_as_into_single_crops(model):
    model.spec["pos"] = True
    fed, run = [], model.session.run
    model.session.run = lambda names, feed: fed.append(feed["crops"].copy()) or run(names, feed)  # fmt: skip
    for c in CENTRES:
        model(2, c)
    one = np.concatenate(fed)
    fed.clear()
    model.many(2, CENTRES, 5)
    together = np.concatenate(fed)
    assert together.shape == one.shape and together.shape[1] == 9
    assert np.allclose(together, one, atol=1e-5)
    assert not np.allclose(one[0, 7:], one[1, 7:])  # two places, two inputs


def test_only_real_changes_are_counted():
    before = {"0": [[10, 10, 0.9], [50, 50, 0.3], [90, 90, 0.1]], "8": []}
    same = {"0": [[10.5, 10, 0.897], [50, 50, 0.3]], "8": []}
    assert look_speed.compare(before, same)["same"]
    swapped = {"0": [[50, 50, 0.95], [10, 10, 0.9]], "8": [[1, 1, 0.5]]}
    got = look_speed.compare(before, swapped)
    assert got["first_find_changed"] == 2 and got["finds_without_partner"] == 3
    with pytest.raises(SystemExit, match="same looks"):
        look_speed.compare(before, {"0": []})


def test_two_best_finds_turned_by_rounding_are_a_tie_and_no_change():
    before = {"0": [[10, 10, 0.64769], [90, 90, 0.64765]]}
    turned = {"0": [[90, 90, 0.64766], [10, 10, 0.64764]]}
    got = look_speed.compare(before, turned)
    assert got["same"] and got["first_finds_tied"] == 1 and not got["first_find_changed"]  # fmt: skip
    # the find that was the best is gone, or the new best was not there before
    for other in ([[90, 90, 0.64766]], [[50, 50, 0.65], [10, 10, 0.6477]]):
        got = look_speed.compare(before, {"0": other}, least=0)
        assert not got["same"] and got["first_find_changed"] == 1


def test_a_check_inside_a_run_stops_it(tmp_path):
    def run(name, frames, least="0.99", enough=6):
        docs = [{str(t): [[t, 1, 0.9], [t, 90, 0.06]] for t in range(0, 800, 360)}, frames]  # fmt: skip
        files = []
        for i, f in enumerate(docs):
            files.append(tmp_path / f"{name}{i}.json")
            doc = {"source_sha256": "a", "onnx_sha256": "b", "seconds_per_look": 1.0, "frames": f}  # fmt: skip
            files[-1].write_text(json.dumps(doc))
        rule = ["--score", "0.05", "--change", "0.01", "--least-share", least]
        rule += ["--least-finds", str(enough)]
        look_speed.main(["--finds", *map(str, files), "--out", str(tmp_path / f"{name}.json"), *rule])  # fmt: skip
        return json.loads((tmp_path / f"{name}.json").read_text())["rows"][1]

    every = {str(t): [[t, 1, 0.891], [t, 90, 0.06]] for t in range(0, 800, 8)}
    good = run("good", every)
    assert good["same"] and good["looks"] == 3 and good["finds"] == 12
    faint = every | {"360": [[360, 1, 0.9]]}  # one of the twelve has no partner
    with pytest.raises(SystemExit, match="do not find the same"):
        run("faint", faint)
    assert run("lax", faint, "0.9")["finds_without_partner"] == 1
    with pytest.raises(SystemExit, match="do not find the same"):
        run("best", every | {"0": [[0, 90, 0.06], [0, 1, 0.9]]}, "0")
    with pytest.raises(SystemExit, match="does not hold"):
        run("short", {"0": every["0"]})
    with pytest.raises(SystemExit, match="only 6 finds"):
        run("few", every, enough=7)  # equal, but it says too little


def test_the_first_file_is_the_reference(tmp_path):
    files = []
    for i, seconds in enumerate((1.6, 0.4)):
        doc = {"source_sha256": "a", "onnx_sha256": "b", "seconds_per_look": seconds, "frames": {"0": [[1, 1, 0.9]]}}  # fmt: skip
        files.append(tmp_path / f"f{i}.json")
        files[-1].write_text(json.dumps(doc))
    look_speed.main(["--finds", *map(str, files), "--out", str(tmp_path / "o.json")])
    rows = json.loads((tmp_path / "o.json").read_text())["rows"]
    assert rows[1]["same"] and rows[1]["times_faster"] == pytest.approx(4)
