"""The small model of the fast ball search on a Mac's chips, without a Mac or the model."""

from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from video_grouper.inference import hare_mac, hare_search, ort_cuda

CPU, COREML = "CPUExecutionProvider", "CoreMLExecutionProvider"
SPEC = {"offsets": [-2, 0, 2], "crop": 32, "diff": True}


def _answer(crops):
    """A stand-in model: its answer depends on every crop."""
    level = crops.mean((1, 2, 3), keepdims=True)
    heat = np.broadcast_to(level, (len(crops), 1, 8, 8)).astype(np.float32)
    return [heat, np.repeat(heat, 2, 1)]


def _runtime(monkeypatch, wrong=(), broken=(), source=b"model"):
    """An ONNX Runtime whose chips named in *wrong* answer badly and those in *broken* cannot run."""
    opened = []

    def session(path, options=None, *, providers):
        chip = "CPU" if providers == [CPU] else providers[0][1]["MLComputeUnits"]
        opened.append((Path(path).name, chip))
        if chip in broken:
            raise RuntimeError("cannot compile")

        def run(names, feed):
            heat, offset = _answer(feed["crops"])
            if chip in wrong:
                heat = heat.copy()
                heat[-1] += 0.1  # one crop of a batch is enough
            return [heat, offset]

        meta = {hare_mac.SOURCE_KEY: sha256(source).hexdigest()}
        return SimpleNamespace(
            run=run,
            chip=chip,
            get_modelmeta=lambda: SimpleNamespace(custom_metadata_map=meta),
        )

    fake = SimpleNamespace(
        __version__="1",
        get_available_providers=lambda: [COREML, CPU],
        InferenceSession=session,
        SessionOptions=lambda: SimpleNamespace(
            add_free_dimension_override_by_name=lambda name, size: None
        ),
    )
    monkeypatch.setitem(__import__("sys").modules, "onnxruntime", fake)
    monkeypatch.setattr(hare_mac, "sys", SimpleNamespace(platform="darwin"))
    return opened


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    monkeypatch.setattr(ort_cuda.platform, "mac_ver", lambda: ("27.0", (), ""))
    (tmp_path / "hare.onnx").write_bytes(b"model")
    (tmp_path / hare_mac.COPY_FILE).write_bytes(b"copy")
    return tmp_path


@pytest.mark.parametrize(
    ("faults", "chip", "batch"),
    [
        ({}, "CPUAndNeuralEngine", 32),
        ({"wrong": ["CPUAndNeuralEngine"]}, "CPUAndGPU", 8),
        ({"broken": ["CPUAndNeuralEngine"]}, "CPUAndGPU", 8),
        ({"source": b"another model"}, "CPUAndGPU", 8),
    ],
)
def test_the_first_chip_with_the_original_s_answers_is_used(
    folder, monkeypatch, faults, chip, batch
):
    _runtime(monkeypatch, **faults)
    session, takes = hare_mac.open_on_mac(folder, SPEC)
    assert (session.chip, takes) == (chip, batch)


def test_without_a_right_answer_or_a_mac_the_model_is_opened_as_elsewhere(
    folder, monkeypatch
):
    opened = _runtime(monkeypatch, wrong=["CPUAndNeuralEngine", "CPUAndGPU"])
    assert hare_mac.open_on_mac(folder, SPEC) is None
    assert len(opened) == 3
    (folder / hare_mac.COPY_FILE).unlink()  # a build without the copy
    opened.clear()
    assert hare_mac.open_on_mac(folder, SPEC) is None
    assert opened == [("hare.onnx", "CPU"), ("hare.onnx", "CPUAndGPU")]
    monkeypatch.setattr(hare_mac, "sys", SimpleNamespace(platform="win32"))
    opened.clear()
    assert hare_mac.open_on_mac(folder, SPEC) is None and not opened


def test_a_ball_is_drawn_in_every_crop():
    crops = hare_mac.drawn_balls(SPEC | {"crop": 256}, 4)
    assert crops.shape == (4, 7, 256, 256)
    assert (crops[:, 0].max((1, 2)) > 1.5).all()  # white on grass
    assert np.abs(crops[:, 4]).max() > 1  # and moving


def test_cutting_on_several_threads_gives_the_same_finds():
    size, polygon = (1024, 512), np.float32([[0, 0], [1024, 0], [1024, 512], [0, 512]])
    random = np.random.default_rng(1)
    pictures = {
        o: random.integers(0, 256, (512, 1024, 3), np.uint8) for o in SPEC["offsets"]
    }

    class Model:
        def run(self, names, feed):
            crops = feed["crops"]
            heat = np.abs(crops[:, :1, ::4, ::4]) / 2
            return [heat, np.abs(crops[:, 1:3, ::4, ::4]) / 2]

    found = []
    for batch, threads in ((8, 1), (8, 4), (5, 4), (64, 2)):
        search = hare_search.HareSearch(
            Model(), SPEC, polygon, *size, False, batch, threads
        )
        found += [search.search(pictures), search.search(pictures)]
        search.close()
    assert len(found[0]) > 20
    assert all(finds == found[0] for finds in found)
